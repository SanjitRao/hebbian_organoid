"""All-to-all spiking network with adaptive LIF neurons and three-factor plasticity.

    tau_m dV/dt = -(V - V_rest) + I_bg + g_exc - g_inh - w + exploration
    tau_w dw/dt = -w,        w += b at each excitatory spike
    P(spike in dt) = 1 - exp(-rho0 exp((V - V_th)/delta_u) dt)

Each neuron also has a dendritic compartment that low-passes spikes from the feedback
neurons. With feedback = "dendrite" its deviation from its own running mean is the neuron's
private third factor, so no global signal exists.

Optional, off by default:
  nmda_frac        a share f of each recurrent excitatory input decays with tau_nmda instead of
                   tau_syn_e: g_fast += (1-f) w, g_slow += f w tau_syn_e/tau_nmda, so the charge per
                   spike is the same. nmda_stim extends this to electrode-evoked input
                   (pulses mostly excite axons, which then release transmitter). No voltage dependence (magnesium block) is modelled.
  hetero_sd        membrane time constants vary log-normally between neurons, with mean tau_m
  slow_adapt_frac  some excitatory neurons adapt over 1-2 s; a constant drive offsets the extra
                   adaptation they have at the target rate
  stf_u            short-term facilitation of recurrent excitatory synapses (run_window_walk)
  elig_slow_mix    a second, slower eligibility trace shares the credit
  eta_inh          inhibitory synapses onto excitatory neurons learn to hold them near a target rate
                   (inh_target, or r_target if 0)
  fb_deadzone      small dendritic readings are ignored

Weight convention: W[post, pre]. Neurons 0..n_exc-1 are excitatory. Each neuron's outgoing
weights have a single sign (Dale's law), enforced by storing magnitudes. Only E->* weights
are plastic.
"""
import numpy as np
from numba import njit

RULES = {"rmax": 0, "cov": 1, "stdp": 2}


@njit(cache=True)
def seed_numba(seed):
    np.random.seed(seed)


@njit(cache=True, fastmath=True)
def run_window(n_ms, dt, ne, V, w_ad, ge, gi, ref, x_pre, x_post, r_slow, r_out,
               phase, rates, W, Win, B, dend, dend_sum, h_pre, h_post, h_xpost, p, rule,
               plastic, raster, explore, Vx):
    """Advance the tissue by n_ms steps in place. `p` is the packed parameter vector.

    `explore` is an exploratory current (mV) shared by each motor pool; Vx is the part of
    the membrane potential it causes. Rule "rmax" measures spikes against the probability
    expected WITHOUT exploration, so shared fluctuations enter the eligibility trace.
    """
    (tau_m, v_rest, v_reset, v_th, du, rho0, t_ref, tau_e, tau_i, tau_w, b_exc,
     i_bg, tau_pre, tau_post, tau_rate, tau_ro, tau_d) = p
    n = V.size
    nel = rates.size
    nfb = B.shape[0]                       # 0 when the dendritic pathway is unused
    de, di = np.exp(-dt / tau_e), np.exp(-dt / tau_i)
    dpre, dpost = np.exp(-dt / tau_pre), np.exp(-dt / tau_post)
    dout, dslow, dd = np.exp(-dt / tau_ro), np.exp(-dt / tau_rate), np.exp(-dt / tau_d)
    spk = np.zeros(n, dtype=np.bool_)
    for t in range(n_ms):
        for i in range(n):
            ge[i] *= de
            gi[i] *= di
        # Electrode pulses: regular trains whose rate encodes the state.
        for k in range(nel):
            phase[k] += rates[k] * dt * 1e-3
            if phase[k] >= 1.0:
                phase[k] -= 1.0
                for i in range(n):
                    ge[i] += Win[k, i]
        for i in range(n):
            drive = i_bg + ge[i] - gi[i] - w_ad[i] + explore[i]
            V[i] += dt / tau_m * (v_rest - V[i] + drive)
            Vx[i] += dt / tau_m * (explore[i] - Vx[i])
            w_ad[i] -= dt / tau_w * w_ad[i]
            prob = 0.0
            base = 0.0
            if ref[i] > 0:
                ref[i] -= dt
                V[i] = v_reset
                Vx[i] = 0.0
            else:
                h = rho0 * dt * np.exp(min((V[i] - v_th) / du, 8.0))
                prob = 1.0 - np.exp(-h)
                if plastic and rule == 0:
                    if Vx[i] == 0.0:
                        base = prob
                    else:
                        base = 1.0 - np.exp(
                            -rho0 * dt * np.exp(min((V[i] - Vx[i] - v_th) / du, 8.0)))
            s = np.random.random() < prob
            spk[i] = s
            if plastic:                    # postsynaptic factor of the Hebbian term
                if rule == 0:
                    h_post[t, i] = (1.0 if s else 0.0) - base
                elif rule == 1:
                    h_post[t, i] = (1.0 if s else 0.0) - r_slow[i] * dt * 1e-3
                else:
                    h_post[t, i] = 1.0 if s else 0.0
                h_xpost[t, i] = x_post[i]
            r_slow[i] = r_slow[i] * dslow + (1.0 - dslow) * (1000.0 / dt if s else 0.0)
            r_out[i] = r_out[i] * dout + (1.0 - dout) * (1000.0 / dt if s else 0.0)
        if plastic:
            for j in range(ne):
                h_pre[t, j] = x_pre[j]
        for i in range(n):
            x_pre[i] *= dpre
            x_post[i] *= dpost
            if spk[i]:
                x_pre[i] += 1.0
                x_post[i] += 1.0
                V[i] = v_reset
                ref[i] = t_ref
                if i < ne:
                    w_ad[i] += b_exc
                raster[t, i] = 1
        for j in range(n):
            if spk[j]:
                if j < ne:
                    for i in range(n):
                        ge[i] += W[i, j]
                else:
                    for i in range(n):
                        gi[i] += W[i, j]
        if nfb:
            for i in range(n):
                dend[i] *= dd
            for j in range(nfb):           # feedback neurons are excitatory 0..nfb-1
                if spk[j]:
                    for i in range(n):
                        dend[i] += B[j, i]
            for i in range(n):
                dend_sum[i] += dend[i]


@njit(cache=True, fastmath=True)
def run_window_varied(n_ms, dt, ne, V, w_ad, ge, gi, ref, x_pre, x_post, r_slow, r_out,
               phase, rates, W, Win, B, dend, dend_sum, h_pre, h_post, h_xpost, p, rule,
               plastic, raster, explore, Vx, gn, tau_m, tau_w, b_ad, bg, f_slow, d_slow, jump_slow, slow_stim):
    """run_window with per-neuron constants and slow excitatory synapses.

    A separate copy because any edit to run_window changes its rounding, and the published runs
    must replay exactly. With the options neutral the two agree to rounding (see the tests).
    """
    (v_rest, v_reset, v_th, du, rho0, t_ref, tau_e, tau_i, tau_pre, tau_post, tau_rate, tau_ro, tau_d) = p
    n = V.size
    nel = rates.size
    nfb = B.shape[0]                       # 0 when the dendritic pathway is unused
    de, di = np.exp(-dt / tau_e), np.exp(-dt / tau_i)
    dpre, dpost = np.exp(-dt / tau_pre), np.exp(-dt / tau_post)
    dout, dslow, dd = np.exp(-dt / tau_ro), np.exp(-dt / tau_rate), np.exp(-dt / tau_d)
    spk = np.zeros(n, dtype=np.bool_)
    for t in range(n_ms):
        for i in range(n):
            ge[i] *= de
            gi[i] *= di
        if f_slow > 0.0:
            for i in range(n):
                gn[i] *= d_slow
        # Electrode pulses: regular trains whose rate encodes the state.
        for k in range(nel):
            phase[k] += rates[k] * dt * 1e-3
            if phase[k] >= 1.0:
                phase[k] -= 1.0
                if slow_stim:
                    for i in range(n):
                        ge[i] += (1.0 - f_slow) * Win[k, i]
                        gn[i] += jump_slow * Win[k, i]
                else:
                    for i in range(n):
                        ge[i] += Win[k, i]
        for i in range(n):
            drive = bg[i] + ge[i] - gi[i] - w_ad[i] + explore[i]
            if f_slow > 0.0:
                drive += gn[i]
            V[i] += dt / tau_m[i] * (v_rest - V[i] + drive)
            Vx[i] += dt / tau_m[i] * (explore[i] - Vx[i])
            w_ad[i] -= dt / tau_w[i] * w_ad[i]
            prob = 0.0
            base = 0.0
            if ref[i] > 0:
                ref[i] -= dt
                V[i] = v_reset
                Vx[i] = 0.0
            else:
                h = rho0 * dt * np.exp(min((V[i] - v_th) / du, 8.0))
                prob = 1.0 - np.exp(-h)
                if plastic and rule == 0:
                    if Vx[i] == 0.0:
                        base = prob
                    else:
                        base = 1.0 - np.exp(
                            -rho0 * dt * np.exp(min((V[i] - Vx[i] - v_th) / du, 8.0)))
            s = np.random.random() < prob
            spk[i] = s
            if plastic:                    # postsynaptic factor of the Hebbian term
                if rule == 0:
                    h_post[t, i] = (1.0 if s else 0.0) - base
                elif rule == 1:
                    h_post[t, i] = (1.0 if s else 0.0) - r_slow[i] * dt * 1e-3
                else:
                    h_post[t, i] = 1.0 if s else 0.0
                h_xpost[t, i] = x_post[i]
            r_slow[i] = r_slow[i] * dslow + (1.0 - dslow) * (1000.0 / dt if s else 0.0)
            r_out[i] = r_out[i] * dout + (1.0 - dout) * (1000.0 / dt if s else 0.0)
        if plastic:
            for j in range(ne):
                h_pre[t, j] = x_pre[j]
        for i in range(n):
            x_pre[i] *= dpre
            x_post[i] *= dpost
            if spk[i]:
                x_pre[i] += 1.0
                x_post[i] += 1.0
                V[i] = v_reset
                ref[i] = t_ref
                if i < ne:
                    w_ad[i] += b_ad[i]
                raster[t, i] = 1
        for j in range(n):
            if spk[j]:
                if j < ne:
                    if f_slow > 0.0:
                        for i in range(n):
                            ge[i] += (1.0 - f_slow) * W[i, j]
                            gn[i] += jump_slow * W[i, j]
                    else:
                        for i in range(n):
                            ge[i] += W[i, j]
                else:
                    for i in range(n):
                        gi[i] += W[i, j]
        if nfb:
            for i in range(n):
                dend[i] *= dd
            for j in range(nfb):           # feedback neurons are excitatory 0..nfb-1
                if spk[j]:
                    for i in range(n):
                        dend[i] += B[j, i]
            for i in range(n):
                dend_sum[i] += dend[i]


@njit(cache=True, fastmath=True)
def run_window_walk(n_ms, dt, ne, V, w_ad, ge, gi, ref, x_pre, x_post, r_slow, r_out,
               phase, rates, W, Win, B, dend, dend_sum, h_pre, h_post, h_xpost, p, rule,
               plastic, raster, explore, Vx, gn, tau_m, tau_w, b_ad, bg, f_slow, d_slow, jump_slow, slow_stim,
               u, stf_u, d_fac, u_ref):
    """run_window_varied with short-term facilitation of recurrent excitatory synapses.

    Each excitatory neuron j has a release variable u_j that relaxes to stf_u with factor d_fac per
    step and rises by stf_u (1 - u_j) after each spike. A spike's efficacy is u_j / u_ref, where
    u_ref is u's mean at the target rate, so at that rate synapses act as without facilitation.
    """
    (v_rest, v_reset, v_th, du, rho0, t_ref, tau_e, tau_i, tau_pre, tau_post, tau_rate, tau_ro, tau_d) = p
    n = V.size
    nel = rates.size
    nfb = B.shape[0]                       # 0 when the dendritic pathway is unused
    de, di = np.exp(-dt / tau_e), np.exp(-dt / tau_i)
    dpre, dpost = np.exp(-dt / tau_pre), np.exp(-dt / tau_post)
    dout, dslow, dd = np.exp(-dt / tau_ro), np.exp(-dt / tau_rate), np.exp(-dt / tau_d)
    spk = np.zeros(n, dtype=np.bool_)
    for t in range(n_ms):
        for i in range(n):
            ge[i] *= de
            gi[i] *= di
        if f_slow > 0.0:
            for i in range(n):
                gn[i] *= d_slow
        for j in range(ne):
            u[j] = stf_u + (u[j] - stf_u) * d_fac
        # Electrode pulses: regular trains whose rate encodes the state.
        for k in range(nel):
            phase[k] += rates[k] * dt * 1e-3
            if phase[k] >= 1.0:
                phase[k] -= 1.0
                if slow_stim:
                    for i in range(n):
                        ge[i] += (1.0 - f_slow) * Win[k, i]
                        gn[i] += jump_slow * Win[k, i]
                else:
                    for i in range(n):
                        ge[i] += Win[k, i]
        for i in range(n):
            drive = bg[i] + ge[i] - gi[i] - w_ad[i] + explore[i]
            if f_slow > 0.0:
                drive += gn[i]
            V[i] += dt / tau_m[i] * (v_rest - V[i] + drive)
            Vx[i] += dt / tau_m[i] * (explore[i] - Vx[i])
            w_ad[i] -= dt / tau_w[i] * w_ad[i]
            prob = 0.0
            base = 0.0
            if ref[i] > 0:
                ref[i] -= dt
                V[i] = v_reset
                Vx[i] = 0.0
            else:
                h = rho0 * dt * np.exp(min((V[i] - v_th) / du, 8.0))
                prob = 1.0 - np.exp(-h)
                if plastic and rule == 0:
                    if Vx[i] == 0.0:
                        base = prob
                    else:
                        base = 1.0 - np.exp(
                            -rho0 * dt * np.exp(min((V[i] - Vx[i] - v_th) / du, 8.0)))
            s = np.random.random() < prob
            spk[i] = s
            if plastic:                    # postsynaptic factor of the Hebbian term
                if rule == 0:
                    h_post[t, i] = (1.0 if s else 0.0) - base
                elif rule == 1:
                    h_post[t, i] = (1.0 if s else 0.0) - r_slow[i] * dt * 1e-3
                else:
                    h_post[t, i] = 1.0 if s else 0.0
                h_xpost[t, i] = x_post[i]
            r_slow[i] = r_slow[i] * dslow + (1.0 - dslow) * (1000.0 / dt if s else 0.0)
            r_out[i] = r_out[i] * dout + (1.0 - dout) * (1000.0 / dt if s else 0.0)
        if plastic:
            for j in range(ne):
                h_pre[t, j] = x_pre[j]
        for i in range(n):
            x_pre[i] *= dpre
            x_post[i] *= dpost
            if spk[i]:
                x_pre[i] += 1.0
                x_post[i] += 1.0
                V[i] = v_reset
                ref[i] = t_ref
                if i < ne:
                    w_ad[i] += b_ad[i]
                raster[t, i] = 1
        for j in range(n):
            if spk[j]:
                if j < ne:
                    eff = u[j] / u_ref
                    if f_slow > 0.0:
                        for i in range(n):
                            ge[i] += eff * (1.0 - f_slow) * W[i, j]
                            gn[i] += eff * jump_slow * W[i, j]
                    else:
                        for i in range(n):
                            ge[i] += eff * W[i, j]
                    u[j] += stf_u * (1.0 - u[j])
                else:
                    for i in range(n):
                        gi[i] += W[i, j]
        if nfb:
            for i in range(n):
                dend[i] *= dd
            for j in range(nfb):           # feedback neurons are excitatory 0..nfb-1
                if spk[j]:
                    for i in range(n):
                        dend[i] += B[j, i]
            for i in range(n):
                dend_sum[i] += dend[i]


@njit(cache=True, fastmath=True)
def apply_update(W, W_slow, elig, ne, gain, w_max, homeo, r_slow, r_target, c_in, c_out, j0):
    """dW = gain[post] * eligibility, with homeostatic scaling, bounds and consolidation.

    Presynaptic neurons below j0 have no somatic synapses and are skipped."""
    n = W.shape[0]
    zero, wm = np.float32(0.0), np.float32(w_max)
    cin, cout = np.float32(c_in), np.float32(c_out)
    for i in range(n):
        scale = np.float32(1.0 + homeo * (r_target - r_slow[i]) / r_target)
        g = np.float32(gain[i])
        w, ws, e = W[i], W_slow[i], elig[i]
        for j in range(j0, ne):
            v = w[j] * scale + g * e[j]
            v = max(zero, min(wm, v))
            gap = v - ws[j]
            ws[j] += cin * gap
            w[j] = v - cout * gap
        if i < ne:                         # no self-connections
            w[i] = zero
            ws[i] = zero


@njit(cache=True, fastmath=True)
def decay_add(elig, dec, add):
    d = np.float32(dec)
    for i in range(elig.shape[0]):
        a, b = elig[i], add[i]
        for j in range(elig.shape[1]):
            a[j] = a[j] * d + b[j]


class Tissue:
    def __init__(self, cfg, n_electrodes, rng):
        self.cfg = cfg
        self.ne, self.n = cfg.n_exc, cfg.n_exc + cfg.n_inh
        n, ne = self.n, self.ne
        W = np.empty((n, n), dtype=np.float32)
        # Gamma-distributed magnitudes: every pair is connected, strengths are heterogeneous.
        W[:, :ne] = rng.gamma(4.0, cfg.w_exc / 4.0, (n, ne))
        W[:, ne:] = rng.gamma(4.0, cfg.w_inh / 4.0, (n, n - ne))
        np.fill_diagonal(W, 0.0)
        W[:, :ne] = np.minimum(W[:, :ne], cfg.w_max)
        # Feedback axons end on dendrites (matrix B below) and not on cell bodies.
        self.j0 = cfg.n_feedback if cfg.feedback == "dendrite" and not cfg.fb_to_soma else 0
        W[:, :self.j0] = 0.0
        self.W = W
        self.W_slow = W[:, :ne].copy()      # consolidated component
        self.elig = np.zeros((n, ne), dtype=np.float32)
        self.elig2 = np.zeros((n, ne) if cfg.elig_slow_mix > 0 else (0, 0), dtype=np.float32)
        if cfg.stf_u > 0:                   # mean release variable at the target rate
            rt = cfg.r_target * 1e-3 * cfg.tau_fac
            self.u_ref = cfg.stf_u * (1 + rt) / (1 + cfg.stf_u * rt)
        self.u = np.zeros(ne)
        self.params = tuple(float(v) for v in (
            cfg.tau_m, cfg.v_rest, cfg.v_reset, cfg.v_thresh, cfg.delta_u, cfg.rho0,
            cfg.t_ref, cfg.tau_syn_e, cfg.tau_syn_i, cfg.tau_w, cfg.b_exc,
            cfg.i_bg, cfg.tau_pre, cfg.tau_post,
            cfg.tau_rate, cfg.tau_readout, cfg.tau_dend))
        self.x_mean = np.full(ne, cfg.r_target * cfg.tau_pre * 1e-3, dtype=np.float32)
        self.phase = np.zeros(n_electrodes)
        self.r_slow = np.full(n, cfg.r_target)
        # Dendritic feedback synapses, fixed: random positive strengths of mean 1/n_fb.
        nfb = cfg.n_feedback if cfg.feedback == "dendrite" else 0
        self.B = rng.gamma(4.0, 0.25 / max(nfb, 1), (nfb, n)).astype(np.float64)
        self.d_mean = np.full(n, cfg.r_target * cfg.tau_dend * 1e-3)
        self.varied = cfg.nmda_frac > 0 or cfg.hetero_sd > 0 or cfg.slow_adapt_frac > 0 or cfg.stf_u > 0
        self._neuron_types()
        self.reset_state(rng)

    def _neuron_types(self):
        """Per-neuron constants. Their own random stream leaves everything else unchanged."""
        c, n, ne = self.cfg, self.n, self.ne
        rng = np.random.default_rng([c.seed, 77])
        tau_m, tau_w = np.full(n, c.tau_m), np.full(n, c.tau_w)
        self.b_ad, self.bg, self.w_rest = np.full(n, c.b_exc), np.full(n, c.i_bg), np.zeros(n)
        if c.hetero_sd > 0:
            tau_m = c.tau_m * np.exp(c.hetero_sd * rng.standard_normal(n) - c.hetero_sd ** 2 / 2)
            tau_m = np.clip(tau_m, 5.0, 100.0)
        if c.slow_adapt_frac > 0:
            idx = rng.permutation(ne)[: int(round(c.slow_adapt_frac * ne))]
            tau_w[idx] = c.tau_w_slow * rng.uniform(2 / 3, 4 / 3, idx.size)
            self.b_ad[idx] = c.b_slow
            per_hz = 1e-3 * (self.b_ad * tau_w)[idx]        # mean adaptation per Hz of firing
            self.w_rest[idx] = c.r_target * per_hz           # they start already adapted
            self.bg[idx] += c.r_target * (per_hz - 1e-3 * c.b_exc * c.tau_w)
        self.tau_m, self.tau_w = tau_m, tau_w

    def reset_state(self, rng):
        """Clear fast state between episodes. Weights and slow averages persist."""
        n, c = self.n, self.cfg
        self.V = rng.uniform(c.v_rest, c.v_thresh, n)
        self.w_ad, self.ge, self.gi = self.w_rest.copy(), np.zeros(n), np.zeros(n)
        self.gn = np.zeros(n)                # slow part of the excitatory input
        self.ref, self.r_out = np.zeros(n), np.zeros(n)
        self.Vx = np.zeros(n)
        self.dend = self.d_mean.copy()
        self.x_pre = np.zeros(n, dtype=np.float32)
        self.x_post = np.zeros(n, dtype=np.float32)
        self.elig[:] = 0.0
        self.elig2[:] = 0.0
        if c.stf_u > 0:
            self.u[:] = self.u_ref
        self.phase[:] = rng.random(self.phase.size)

    def run(self, rates, Win, n_ms, plastic, explore=None):
        """Run n_ms. Returns the raster. self.third holds each neuron's dendritic signal."""
        if explore is None:
            explore = np.zeros(self.n)
        c, ne = self.cfg, self.ne
        pre = np.zeros((n_ms, ne), dtype=np.float32)
        post, xpost = np.zeros((2, n_ms, self.n), dtype=np.float32)
        raster = np.zeros((n_ms, self.n), dtype=np.uint8)
        dsum = np.zeros(self.n)
        args = (n_ms, c.dt, ne, self.V, self.w_ad, self.ge, self.gi,
                self.ref, self.x_pre, self.x_post, self.r_slow, self.r_out, self.phase,
                rates, self.W, Win, self.B, self.dend, dsum, pre, post, xpost)
        rest = (RULES[c.rule], plastic, raster, explore, self.Vx)
        if c.stf_u > 0:
            run_window_walk(*args, self.params[1:9] + self.params[12:], *rest, self.gn, self.tau_m,
                            self.tau_w, self.b_ad, self.bg, c.nmda_frac, np.exp(-c.dt / c.tau_nmda),
                            c.nmda_frac * c.tau_syn_e / c.tau_nmda, c.nmda_stim,
                            self.u, c.stf_u, np.exp(-c.dt / c.tau_fac), self.u_ref)
        elif self.varied:
            run_window_varied(*args, self.params[1:9] + self.params[12:], *rest, self.gn, self.tau_m,
                              self.tau_w, self.b_ad, self.bg, c.nmda_frac, np.exp(-c.dt / c.tau_nmda),
                              c.nmda_frac * c.tau_syn_e / c.tau_nmda, c.nmda_stim)
        else:
            run_window(*args, self.params, *rest)
        if self.B.shape[0]:
            d = dsum / n_ms
            # relative change of dendritic drive, rescaled to the units of the trainer's signal
            self.third = (d / self.d_mean - 1.0) / c.fb_gain
            if c.fb_deadzone > 0:
                self.third = np.sign(self.third) * np.maximum(np.abs(self.third) - c.fb_deadzone, 0.0)
            if plastic:
                self.d_mean += n_ms * c.dt / c.tau_dmean * (d - self.d_mean)
        if plastic:
            # elig[post, pre] = low-pass of (pre trace) x (postsynaptic factor)
            x = pre - self.x_mean if c.center_pre else pre
            add = post.T @ x
            if c.rule == "stdp":    # post-before-pre depression
                add -= c.a_minus * (xpost.T @ raster[:, :ne].astype(np.float32))
            decay_add(self.elig, np.exp(-n_ms * c.dt / c.tau_elig), add)
            if c.elig_slow_mix > 0:
                decay_add(self.elig2, np.exp(-n_ms * c.dt / c.tau_elig_slow), add)
            if c.eta_inh > 0:
                # Vogels et al. (2011), averaged over the window: an inhibitory synapse onto an
                # excitatory neuron strengthens when that neuron fires above its target, weakens below.
                cnt = raster.sum(0).astype(np.float64)
                target = c.inh_target or c.r_target
                dW = c.eta_inh * np.outer(cnt[:ne] - target * n_ms * c.dt * 1e-3, cnt[ne:])
                self.W[:ne, ne:] = np.clip(self.W[:ne, ne:] + dW, 0.0, c.w_inh_max)
            k = np.float32(n_ms * c.dt / c.tau_rate)
            self.x_mean += k * (pre.mean(0) - self.x_mean)
        return raster

    def learn(self, modulator):
        """modulator: one number for all neurons, or one per postsynaptic neuron."""
        c = self.cfg
        gain = c.eta * np.broadcast_to(np.asarray(modulator, dtype=np.float64), (self.n,)).copy()
        elig = self.elig
        if c.elig_slow_mix > 0:
            m = np.float32(c.elig_slow_mix)
            elig = (1 - m) * self.elig + m * np.float32(c.tau_elig / c.tau_elig_slow) * self.elig2
        apply_update(self.W, self.W_slow, elig, self.ne, gain, c.w_max, c.eta_homeo,
                     self.r_slow, c.r_target, c.consol_in, c.consol_out, self.j0)
