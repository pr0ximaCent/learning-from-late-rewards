"""Run the delay experiment and the time-constant sweep.

    python -m late_rewards.simulate             # full experiment
    python -m late_rewards.simulate --quick     # short version, to check the setup
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .rules import RULES, Learner
from .task import DelayedRewardTask

DELAYS = (0, 1, 2, 5, 10, 20, 40, 80)
TAUS = (1, 3, 10, 30, 100)


def run(rule, delay, tau=10.0, steps=20000, n_agents=20, lr=0.3, seed=0):
    """Return one success rate per agent: correct relevant choices in the last 10% of steps."""
    task = DelayedRewardTask(delay, n_agents=n_agents, seed=seed)
    # A different stream from the task's, so choices and cues are independent.
    learner = Learner(rule, n_agents, task.patterns.shape[2], task.n_actions, delay, lr, tau, seed=seed + 10_000)
    hits, seen = np.zeros(n_agents), np.zeros(n_agents)
    for t in range(steps):
        cue, relevant = task.next_cues()
        x = task.inputs(cue)
        action = learner.choose(x)
        reward, arrived, correct = task.act(cue, relevant, action)
        learner.learn(x, relevant, action, reward, arrived)
        if t >= 0.9 * steps:
            hits += correct
            seen += relevant
    return hits / np.maximum(seen, 1)


def _save(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--agents", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.3)
    p.add_argument("--tau", type=float, default=10.0, help="trace time constant for the delay experiment")
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true", help="fewer steps, agents, delays and taus")
    args = p.parse_args()
    delays, taus = DELAYS, TAUS
    if args.quick:
        args.steps, args.agents, delays, taus = 1000, 5, (0, 5, 20), (3, 30)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rule in RULES:
        for delay in delays:
            scores = run(rule, delay, args.tau, args.steps, args.agents, args.lr)
            rows += [{"rule": rule, "delay": delay, "agent": i, "success": s} for i, s in enumerate(scores)]
            print(f"{rule:9s} delay {delay:3d}  success {scores.mean():.3f}", flush=True)
    _save(out / "delay.csv", rows)

    rows = []
    for rule in ("trace", "gated"):
        for tau in taus:
            for delay in delays:
                scores = run(rule, delay, tau, args.steps, args.agents, args.lr)
                rows.append({"rule": rule, "tau": tau, "delay": delay, "success": scores.mean()})
    _save(out / "tau_sweep.csv", rows)
    config = {k: v for k, v in vars(args).items() if k != "out"}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"saved results in {out}")


if __name__ == "__main__":
    main()
