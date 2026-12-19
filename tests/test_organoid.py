import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import organoid
from organoid import Config, Experiment
from organoid.cartpole import CartPole
from organoid.runs import load_run, train_run
from organoid.tasks import SETTINGS, TASKS, TimeSeries
from organoid.trainer import Critic

FAST = Config(seed=1, critic_warmup=0)


def test_cartpole_falls_without_force_and_is_controllable():
    env = CartPole(np.random.default_rng(0))
    done = False
    while not done:
        _, failed, done = env.step(0.0)
    assert failed and env.t < 200
    s, done = env.reset(), False
    while not done:   # linear feedback keeps it up: the task and force range are solvable
        s, failed, done = env.step(float(np.clip(np.dot([1.5, 2.5, 30, 5], s), -10, 10)))
    assert not failed


def test_all_to_all_without_self_connections():
    W = Experiment(FAST).tissue.W
    off = ~np.eye(len(W), dtype=bool)
    assert (W[off] > 0).all() and (np.diag(W) == 0).all()


def test_activity_is_physiological():
    e = Experiment(FAST)
    _, log = e.episode(learn=False, record=True)
    rate = log["raster"].mean() * 1000
    assert 2 < rate < 60


@pytest.mark.parametrize("rule", ["rmax", "cov", "stdp"])
def test_learning_changes_only_excitatory_weights_within_bounds(rule):
    e = Experiment(FAST.but(rule=rule))
    ne, W0 = e.cfg.n_exc, e.tissue.W.copy()
    e.train(10)
    W = e.tissue.W
    assert not np.allclose(W[:, :ne], W0[:, :ne])
    assert np.array_equal(W[:, ne:], W0[:, ne:])
    assert W[:, :ne].min() >= 0 and W[:, :ne].max() <= e.cfg.w_max
    assert (np.diag(W) == 0).all()


def test_interface_never_learns():
    e = Experiment(FAST)
    Win, right, gain = e.stim.Win.copy(), e.readout.right.copy(), e.readout.gain
    e.train(10)
    assert np.array_equal(Win, e.stim.Win)
    assert np.array_equal(right, e.readout.right) and gain == e.readout.gain


def test_no_plasticity_without_training_signal_or_in_evaluation():
    e = Experiment(FAST.but(modulator="none"))
    W0 = e.tissue.W.copy()
    e.train(5)
    assert np.array_equal(W0, e.tissue.W)
    e = Experiment(FAST)
    e.evaluate(5)
    assert np.array_equal(W0, e.tissue.W)


def test_exploration_is_credited():
    """With a shared push on one pool, that pool's eligibility must be positive."""
    e = Experiment(FAST.but(center_pre=False))
    t, s = e.tissue, e.env.reset()
    cur = np.zeros(t.n)
    cur[e.readout.right] = 5.0
    for _ in range(20):
        t.run(e.stim.stim(s), e.stim.Win, 20, True, cur)
    assert t.elig[e.readout.right].mean() > 5 * abs(t.elig[e.readout.left].mean())


def test_critic_learns_that_failure_is_bad():
    c = Critic(FAST)
    s = np.array([0, 0, 0.2, 1.0])
    for _ in range(200):
        c.start()
        c.td(s, s, True)
    assert abs(c.td(s, s, True, learn=False)) < 0.05


def test_reproducible_and_reloadable(tmp_path):
    a = train_run(FAST, tmp_path / "a", 500, 1, 2, verbose=False)
    b = train_run(FAST, tmp_path / "b", 500, 1, 2, verbose=False)
    assert a.history == b.history
    c = load_run(tmp_path / "a")
    ne = FAST.n_exc
    assert np.array_equal(c.tissue.W, a.tissue.W) and np.array_equal(c.stim.Win, a.stim.Win)
    assert np.array_equal(c.tissue.W_slow, a.tissue.W_slow) and c.tissue.W_slow.shape[1] == ne


SEG = FAST.but(layout="segregated", feedback="dendrite")


def test_segregated_populations_do_not_overlap():
    e = Experiment(SEG)
    c, Win = e.cfg, e.stim.Win
    sensory = np.flatnonzero(Win[:-1].sum(0))
    fb = np.flatnonzero(Win[-1])
    motor = np.concatenate([e.readout.left, e.readout.right])
    assert len(fb) == c.n_feedback and len(sensory) == c.n_sensory
    assert len(set(fb) | set(sensory) | set(motor)) == len(fb) + len(sensory) + len(motor)
    assert motor.max() < c.n_exc


def test_feedback_stimulation_reaches_dendrites_with_the_right_sign():
    e = Experiment(SEG)
    t = e.tissue
    for _ in range(1500):
        t.run(e.stim.stim(None, 0.0), e.stim.Win, 20, True)      # settle the running mean
    out = {}
    for sig in (-0.25, 0.25):
        third = []
        for _ in range(30):
            t.run(e.stim.stim(None, sig), e.stim.Win, 20, False)
            third.append(t.third.mean())
        out[sig] = np.mean(third[5:])
    assert out[-0.25] < -0.03 and out[0.25] > 0.03


def test_training_signal_is_not_used_directly_when_feedback_is_stimulated():
    e = Experiment(SEG)
    e.env.reset()
    t = e.tissue
    t.run(e.stim.stim(None, 0.0), e.stim.Win, 20, True)
    W = t.W.copy()
    e._learn(1e6, 1.0)      # an absurd signal must have no direct effect
    a = t.W.copy()
    t.W[:] = W
    assert np.abs(a - W).max() < 0.5


def test_saved_culture_still_balances():
    run = Path(__file__).resolve().parent.parent / "results" / "runs" / "feedback_s16"
    assert load_run(run).evaluate(10).mean() > 300


# --- the shared task interface ---

@pytest.mark.parametrize("name", ["tracking", "pong", "robot"])
def test_tasks_are_solvable_and_not_by_doing_nothing(name):
    score = {}
    for who, f in (("controller", TASKS[name].controller), ("nothing", lambda s: 0.0)):
        env, out = TASKS[name](np.random.default_rng(0)), []
        for _ in range(60):
            s, done = env.reset(), False
            assert len(s) == len(env.channels) == len(env.scale)
            while not done:
                s, _, _, done = env.advance(float(f(s)))
            out.append(env.score())
        score[who] = np.mean(out)
    assert score["controller"] > 5 * score["nothing"] and score["controller"] > 0.5 * env.score_range[1]


@pytest.mark.parametrize("name", ["tracking", "pong", "robot", "pulse_order"])
def test_every_task_trains_with_the_same_tissue(name):
    for extra in ({}, dict(layout="segregated", feedback="dendrite")):
        e = Experiment(Config(task=name, seed=1, **SETTINGS[name]).but(critic_warmup=0, **extra))
        W0 = e.tissue.W.copy()
        e.train(3)
        assert not np.array_equal(W0, e.tissue.W) and e.steps > 0
        assert np.array_equal(W0[:, e.cfg.n_exc:], e.tissue.W[:, e.cfg.n_exc:])


def test_pulse_order_leaves_no_trace_on_the_electrodes_before_a_delayed_answer():
    e = Experiment(Config(task="pulse_order", **SETTINGS["pulse_order"])).env
    late = e.X[e.delay >= 0][:, -e.respond:]
    assert (late == -1).all()
    assert abs(e.y.mean()) < 1e-9


def test_training_never_sees_the_held_out_data():
    r = np.random.default_rng(0)
    ts = TimeSeries(r, r.normal(size=(400, 2)), r.normal(size=400), "regress", max_steps=50)
    for ts.testing in (False, True):
        for _ in range(200):
            ts.reset()
            used = range(ts.i, ts.i + ts.length)
            assert set(used) <= set(ts.test_idx if ts.testing else ts.train_idx)
    a = TimeSeries(r, ts.raw["X"], ts.raw["y"], "regress")
    X2 = ts.raw["X"].copy(); X2[a.test_idx] += 100
    assert np.array_equal(a.mean, TimeSeries(r, X2, ts.raw["y"], "regress").mean)


def test_fit_learns_a_simple_signal_and_survives_saving(tmp_path):
    t = np.arange(4000) * 0.02
    X = np.c_[np.sin(3 * t), np.cos(2 * t)]
    net = organoid.fit(X, 5 + 2 * X[:, 0], steps=15_000, verbose=False)
    assert net.score() > net.before + 0.2
    p = net.predict(X[-300:])[:, 0]
    assert np.corrcoef(p, X[-300:, 0])[0, 1] > 0.6 and abs(p.mean() - 5) < 1.5
    net.save(tmp_path / "net")
    again = organoid.load(tmp_path / "net")
    assert np.array_equal(again.exp.tissue.W, net.exp.tissue.W)
    assert again.exp.readout.gain == net.exp.readout.gain


@pytest.mark.parametrize("shape,labels", [((60, 12, 3), 2), ((60, 12, 1), 4)])
def test_fit_accepts_labelled_trials(shape, labels):
    r = np.random.default_rng(0)
    y = np.array(["abcd"[i % labels] for i in range(shape[0])])
    net = organoid.fit(r.normal(size=shape), y, steps=300, verbose=False)
    assert net.exp.env.n_out == (1 if labels == 2 else labels)
    assert set(net.predict(r.normal(size=(5, *shape[1:])))) <= set(y)


def test_fit_explains_bad_input():
    with pytest.raises(ValueError, match="missing or infinite"):
        organoid.fit(np.array([1.0, np.nan] * 50), np.ones(100))
    with pytest.raises(ValueError, match="as many rows"):
        organoid.fit(np.ones((100, 2)), np.ones(50))
    with pytest.raises(ValueError, match="either y or forecast"):
        organoid.fit(np.ones(100))


# --- optional tissue properties, all off by default --------------------------------------

def test_slow_synapses_keep_the_charge_per_spike():
    c = FAST.but(nmda_frac=0.3)
    f = 1 - np.exp(-c.dt / np.array([c.tau_syn_e, c.tau_nmda]))        # sum of a decaying train = 1/f
    total = (1 - c.nmda_frac) / f[0] + c.nmda_frac * c.tau_syn_e / c.tau_nmda / f[1]
    assert total * f[0] == pytest.approx(1, abs=0.05)


@pytest.mark.parametrize("change", [dict(nmda_frac=0.3), dict(nmda_frac=0.3, nmda_stim=True), dict(hetero_sd=0.4), dict(slow_adapt_frac=0.5)])
def test_optional_tissue_runs_learns_and_stays_physiological(change):
    a, b = Experiment(FAST), Experiment(FAST.but(**change))
    assert np.array_equal(a.tissue.W, b.tissue.W) and np.array_equal(a.stim.Win, b.stim.Win)
    W0 = b.tissue.W.copy()
    b.train(5)
    _, log = b.episode(learn=False, record=True)
    assert np.isfinite(b.tissue.V).all() and not np.array_equal(W0, b.tissue.W)
    assert 2 < log["raster"].mean() * 1000 < 60


def test_slow_adaptation_outlasts_fast():
    t = Experiment(FAST.but(slow_adapt_frac=0.5)).tissue
    tau = t.tau_w[: t.ne]
    assert (tau > 900).mean() == pytest.approx(0.5) and (tau == t.cfg.tau_w).mean() == pytest.approx(0.5)


def test_both_tissue_loops_agree_when_the_options_are_neutral():
    a, b = Experiment(FAST), Experiment(FAST)
    b.tissue.varied = True
    for e in (a, b):
        organoid.network.seed_numba(3)
        rates = e.stim.stim(np.array([1.0, 0.5, 0.05, 0.2]))
        e.raster = e.tissue.run(rates, e.stim.Win, 100, True)
    assert np.array_equal(a.raster, b.raster) and a.raster.any()
    assert np.allclose(a.tissue.V, b.tissue.V) and np.allclose(a.tissue.elig, b.tissue.elig, atol=1e-5)


# --- walk (v3) options, all off by default ------------------------------------------------

SEG_STIM = dict(layout="segregated", eta=0.6, feedback="dendrite")


@pytest.mark.parametrize("change", [dict(elig_slow_mix=0.5), dict(stf_u=0.05), dict(eta_inh=1e-3),
                                    dict(SEG_STIM, fb_deadzone=0.03), dict(SEG_STIM, local_gate=1.0)])
def test_walk_options_run_learn_and_stay_physiological(change):
    b = Experiment(FAST.but(**change))
    W0 = b.tissue.W.copy()
    b.train(5)
    _, log = b.episode(learn=False, record=True)
    assert np.isfinite(b.tissue.V).all() and not np.array_equal(W0, b.tissue.W)
    assert 2 < log["raster"].mean() * 1000 < 60


def test_facilitation_loop_agrees_with_the_others_when_release_never_changes():
    a, b = Experiment(FAST.but(hetero_sd=1e-9)), Experiment(FAST.but(stf_u=1.0))   # u stays at 1 = u_ref
    for e in (a, b):
        organoid.network.seed_numba(3)
        e.raster = e.tissue.run(e.stim.stim(np.array([1.0, 0.5, 0.05, 0.2])), e.stim.Win, 100, True)
    assert np.array_equal(a.raster, b.raster) and a.raster.any()


def test_facilitation_rises_after_spikes_and_recovers():
    t = Experiment(FAST.but(stf_u=0.05)).tissue
    t.u[:] = t.cfg.stf_u
    t.run(np.zeros(t.phase.size), Experiment(FAST).stim.Win, 50, False)
    assert (t.u >= t.cfg.stf_u - 1e-12).all() and t.u.max() > t.cfg.stf_u


def test_inhibitory_plasticity_strengthens_inhibition_of_overactive_neurons():
    e = Experiment(FAST.but(eta_inh=1e-3, r_target=1.0))      # every neuron fires above a 1 Hz target
    W0 = e.tissue.W[: e.tissue.ne, e.tissue.ne:].copy()
    e.tissue.run(np.zeros(e.stim.Win.shape[0]), e.stim.Win, 200, True)
    assert e.tissue.W[: e.tissue.ne, e.tissue.ne:].sum() > W0.sum()
    assert (e.tissue.W[: e.tissue.ne, e.tissue.ne:] <= e.tissue.cfg.w_inh_max).all()


def test_inhibitory_plasticity_target_overrides_r_target():
    W = []
    for target in (1.0, 500.0):       # below every neuron's rate, then above it
        e = Experiment(FAST.but(eta_inh=1e-3, inh_target=target))
        W0 = e.tissue.W[: e.tissue.ne, e.tissue.ne:].sum()
        e.tissue.run(np.zeros(e.stim.Win.shape[0]), e.stim.Win, 200, True)
        W.append(e.tissue.W[: e.tissue.ne, e.tissue.ne:].sum() - W0)
    assert W[0] > 0 > W[1]


def test_dead_zone_silences_small_readings_only():
    e = Experiment(FAST.but(**SEG_STIM, fb_deadzone=0.05))
    e.tissue.run(np.zeros(e.stim.Win.shape[0]), e.stim.Win, 20, False)
    m = e.tissue.third
    assert (m == 0).any() and np.isfinite(m).all()


def test_local_gate_is_per_neuron_and_between_zero_and_one():
    e = Experiment(FAST.but(**SEG_STIM, local_gate=1.0))
    e.train(3)
    g = e._local_gate(e.tissue.third)
    assert g.shape == (e.tissue.n,) and (g >= 0).all() and (g <= 1 + 1e-9).all()


def test_padded_pulse_order_starts_silent():
    env = TASKS["pulse_order_padded"](np.random.default_rng(0))
    assert (env.X[:, 0] == env.X.min()).all()          # inputs are rescaled: silence is the minimum
