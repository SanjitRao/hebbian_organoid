import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from organoid import Config, Experiment
from organoid.cartpole import CartPole
from organoid.runs import load_run, train_run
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
