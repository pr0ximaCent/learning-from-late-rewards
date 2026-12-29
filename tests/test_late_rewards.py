import sys

import numpy as np
import pytest

from late_rewards import plot, simulate
from late_rewards.rules import RULES, Learner
from late_rewards.task import DelayedRewardTask


@pytest.mark.parametrize("delay", [0, 1, 7])
def test_every_outcome_arrives_exactly_delay_steps_later(delay):
    task = DelayedRewardTask(delay, n_agents=3, seed=1)
    rng = np.random.default_rng(0)
    sent, received = [], []
    for _ in range(60):
        cue, relevant = task.next_cues()
        reward, arrived, correct = task.act(cue, relevant, rng.integers(0, 3, 3))
        sent.append((relevant, correct))
        received.append((arrived, reward))
    for t in range(60):
        if t < delay:
            assert not received[t][0].any()
        else:
            assert np.array_equal(received[t][0], sent[t - delay][0])
            assert np.array_equal(received[t][1], sent[t - delay][1].astype(float))


def test_distractors_never_earn_a_reward():
    task = DelayedRewardTask(0, n_agents=50, p_relevant=0.0)
    cue, relevant = task.next_cues()
    reward, arrived, correct = task.act(cue, relevant, np.zeros(50, dtype=int))
    assert not relevant.any() and not arrived.any() and not correct.any() and reward.sum() == 0


def step(learner, x, relevant):
    """One step without an outcome."""
    learner.learn(x, np.array([relevant]), learner.choose(x), np.zeros(1), np.array([False]))


def test_gated_trace_ignores_distractors_and_plain_trace_does_not():
    for rule, remembers in (("gated", False), ("trace", True)):
        learner = Learner(rule, 1, 10, 3, delay=5)
        step(learner, np.ones((1, 10)), relevant=False)
        assert (np.abs(learner.trace).sum() > 0) == remembers


def test_trace_fades_with_the_chosen_time_constant():
    learner = Learner("gated", 1, 10, 3, delay=5, tau=4.0)
    step(learner, np.ones((1, 10)), relevant=True)
    start = np.abs(learner.trace).sum()
    for _ in range(4):
        step(learner, np.ones((1, 10)), relevant=False)
    assert np.abs(learner.trace).sum() == pytest.approx(start * np.exp(-1))


def test_cues_overlap_so_that_wrong_credit_can_do_harm():
    p = DelayedRewardTask(0, n_agents=1).patterns[0]
    overlap = np.abs(p @ p.T)[~np.eye(len(p), dtype=bool)]
    assert overlap.mean() > 0.1


def test_plain_and_gated_traces_behave_differently():
    plain, gated = (simulate.run(rule, delay=5, steps=1000, n_agents=10) for rule in ("trace", "gated"))
    assert not np.allclose(plain, gated)


@pytest.mark.parametrize("rule", RULES)
def test_every_rule_learns_without_a_delay(rule):
    assert simulate.run(rule, delay=0, steps=4000, n_agents=10, tau=1.0).mean() > 0.6  # chance is 0.33


def test_no_memory_fails_with_a_delay_and_the_oracle_does_not():
    assert simulate.run("immediate", delay=10, steps=4000, n_agents=20).mean() < 0.5
    assert simulate.run("oracle", delay=10, steps=4000, n_agents=20).mean() > 0.6


def test_same_seed_gives_the_same_result():
    a, b = (simulate.run("trace", 3, steps=300, n_agents=4, seed=7) for _ in range(2))
    assert np.array_equal(a, b)


def test_quick_run_writes_every_output(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["simulate", "--quick", "--out", str(tmp_path)])
    simulate.main()
    figures = plot.make_all(tmp_path)
    assert (figures / "delay.png").exists() and (figures / "tau_sweep.png").exists()
    assert "Gated trace" in (tmp_path / "table.md").read_text()
