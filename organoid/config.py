"""All parameters in one place. Units: ms, mV, Hz unless noted."""
from dataclasses import dataclass, asdict, replace


@dataclass(frozen=True)
class Config:
    seed: int = 0

    # --- tissue -----------------------------------------------------------
    n_exc: int = 320
    n_inh: int = 80
    dt: float = 1.0
    tau_m: float = 20.0          # membrane time constant
    v_rest: float = -65.0
    v_reset: float = -65.0
    v_thresh: float = -50.0      # soft threshold of the escape-noise process
    delta_u: float = 2.0         # threshold softness
    rho0: float = 0.05           # escape rate at threshold (1/ms)
    t_ref: float = 3.0
    tau_syn_e: float = 5.0
    tau_syn_i: float = 10.0
    tau_w: float = 150.0         # spike-frequency adaptation
    b_exc: float = 0.5           # adaptation jump per spike (mV), excitatory only
    nmda_frac: float = 0.0       # share of each recurrent excitatory input that is slow (0 = off)
    tau_nmda: float = 100.0      # its decay time; total charge per spike does not change
    nmda_stim: bool = False      # does electrode-evoked input have the same slow share?
    hetero_sd: float = 0.0       # log-s.d. of membrane time constants across neurons (0 = off)
    slow_adapt_frac: float = 0.0 # share of excitatory neurons with slow adaptation (0 = off)
    tau_w_slow: float = 1500.0   # their adaptation time, drawn within +-33%
    b_slow: float = 0.15         # their adaptation jump per spike (mV)
    stf_u: float = 0.0           # short-term facilitation: release probability at rest (0 = off)
    tau_fac: float = 1000.0      # its recovery time; efficacy is 1 at the target rate
    i_bg: float = 11.0           # tonic background depolarisation (mV)
    w_exc: float = 0.12          # mean initial E->* weight
    w_inh: float = 0.4           # mean initial I->* weight
    w_max: float = 1.5           # hard bound on E weights

    # --- roles of neurons ---------------------------------------------------
    layout: str = "mixed"        # "mixed": electrodes and motor pools overlap freely
                                 # "segregated": separate sensory, feedback and motor neurons
    n_sensory: int = 100         # segregated: neurons the sensory electrodes drive (25%)
    n_feedback: int = 100        # segregated: neurons the feedback electrode drives (25%)

    # --- how the training signal reaches synapses -----------------------------
    feedback: str = "global"     # "global": one number broadcast to all synapses
                                 # "dendrite": stimulation of feedback neurons -> dendrites
                                 # "soma": the same stimulation, ordinary synapses only
    fb_rate: float = 100.0       # baseline pulse rate of the feedback electrode (Hz)
    fb_gain: float = 4.0         # fractional rate change per unit of training signal
    fb_amp: float = 20.0         # its pulse amplitude (mV)
    fb_outcome_ms: int = 100     # stimulation after an episode, to deliver its outcome
    fb_to_soma: bool = False     # dendrite only: do feedback neurons also excite cell bodies?
    tau_dend: float = 20.0       # dendritic time constant
    tau_dmean: float = 10000.0   # running mean of dendritic drive
    soma_mod: float = 0.05       # soma only: constant third factor (no signal is read out)
    fb_deadzone: float = 0.0     # dendrite only: readings smaller than this are ignored (0 = off)
    local_gate: float = 0.0      # dendrite only: each neuron gates its own learning (exponent; 0 = off,
                                 # global gate used). Replaces the global gate when on.
    tau_local_gate: float = 5000.0  # control steps over which a neuron averages its squared readings

    # --- MEA --------------------------------------------------------------
    electrodes_per_var: int = 4  # tuned electrodes for each state variable
    coverage: float = 1.0        # fraction of neurons each electrode reaches
    stim_gain: float = 12.0      # pulse amplitude directly under an electrode (mV)
    field_radius: float = 0.1    # half-amplitude distance (culture width = 1)
    tuning_width: float = 0.7    # tuning-curve s.d. in units of electrode spacing
    stim_rate: float = 150.0     # peak pulse rate of an electrode (Hz)
    observe: str = "full"        # "full" = (x, xdot, th, thdot); "partial" = (x, th)

    # --- fixed readout ----------------------------------------------------
    n_motor: int = 160           # recorded E neurons per push direction
    tau_readout: float = 30.0
    readout_gain: float = 0.4    # fraction of max force per Hz of rate difference

    # --- task -------------------------------------------------------------
    task: str = "cartpole"       # a name in organoid/tasks.py, or "series" for your own data
    control_ms: int = 20
    force_max: float = 10.0
    max_steps: int = 500

    # --- plasticity -------------------------------------------------------
    rule: str = "rmax"           # "rmax" | "cov" | "stdp"
    modulator: str = "td"        # "td" | "reward" | "yoked" | "constant" | "none"
    eta: float = 0.2
    gate: float = 2.0            # plasticity scaled by (1 - recent performance)^gate
    consol_in: float = 1e-3      # per step: stable weight moves toward fast weight
    consol_out: float = 3e-3     # per step: fast weight relaxes toward stable weight
    tau_pre: float = 20.0        # presynaptic trace
    tau_post: float = 20.0       # postsynaptic trace (stdp only)
    a_minus: float = 1.05        # LTD/LTP ratio (stdp only)
    tau_elig: float = 50.0       # eligibility trace
    elig_slow_mix: float = 0.0   # share of a second, slower eligibility trace (0 = off)
    tau_elig_slow: float = 1000.0  # its decay time; scaled so a coincidence earns the same total credit
    eta_inh: float = 0.0         # inhibitory plasticity towards r_target (0 = off)
    w_inh_max: float = 1.6       # bound on inhibitory weights
    inh_target: float = 0.0      # rate (Hz) inhibitory plasticity holds neurons at (0 = r_target)
    tau_rate: float = 2000.0     # slow rate estimate (cov rule, homeostasis)
    r_target: float = 15.0       # homeostatic target rate (Hz)
    eta_homeo: float = 1e-4      # synaptic scaling strength per control step

    center_pre: bool = True      # subtract each presynaptic trace's slow mean
    explore_sd: float = 1.0      # shared exploratory current per motor pool (mV)
    explore_tau: float = 10.0    # its correlation time

    # --- trainer (scalar only) ---------------------------------------------
    gamma: float = 0.98
    gamma2: float = 0.995        # second critic with a longer horizon, about 4 s (0 = off)
    center_reward: float = 0.0   # per-step reward for being near the track centre
    eta_critic: float = 0.1
    lam: float = 0.8
    signal_rms: float = 0.0      # rescale the signal to this running size (0 = leave as it is)
    critic_warmup: int = 50      # episodes before the training signal is switched on

    def but(self, **kw):
        return replace(self, **kw)

    def dict(self):
        return asdict(self)
