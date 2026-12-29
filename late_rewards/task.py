"""A stream of cues in which only some matter, and rewards arrive late.

At every step the agent sees one cue and picks one action. A few cues are
relevant: each has one correct action, and choosing it earns a reward of 1.
The rest are distractors that never lead to an outcome. The outcome for a
relevant cue arrives `delay` steps later, while other cues keep coming.

Cues are random patterns over a small set of shared input units, so they
overlap. Learning about one cue therefore disturbs what is known about others.
Without this overlap, crediting a distractor by mistake would do no harm.
"""

import numpy as np


class DelayedRewardTask:
    """Runs many independent agents side by side (one per seed)."""

    def __init__(self, delay, n_agents=20, n_relevant=4, n_distractors=8, n_actions=3, n_inputs=10,
                 p_relevant=0.2, seed=0):
        if delay < 0:
            raise ValueError("delay must be 0 or more")
        self.delay, self.n_agents, self.p_relevant = delay, n_agents, p_relevant
        self.n_relevant, self.n_cues, self.n_actions = n_relevant, n_relevant + n_distractors, n_actions
        self.rng = np.random.default_rng(seed)
        self.correct = self.rng.integers(0, n_actions, (n_agents, n_relevant))
        patterns = self.rng.normal(size=(n_agents, self.n_cues, n_inputs))
        self.patterns = patterns / np.linalg.norm(patterns, axis=2, keepdims=True)
        # Ring buffers holding the outcomes that are still on their way.
        self._reward = np.zeros((delay + 1, n_agents))
        self._arrives = np.zeros((delay + 1, n_agents), dtype=bool)
        self._t = 0

    def next_cues(self):
        """Return (cue index, is it relevant) for every agent."""
        relevant = self.rng.random(self.n_agents) < self.p_relevant
        cue = np.where(
            relevant,
            self.rng.integers(0, self.n_relevant, self.n_agents),
            self.rng.integers(self.n_relevant, self.n_cues, self.n_agents),
        )
        return cue, relevant

    def inputs(self, cue):
        """The activity pattern each agent sees for its cue."""
        return self.patterns[np.arange(self.n_agents), cue]

    def act(self, cue, relevant, action):
        """Store this step's outcome and return the one arriving now.

        Returns (reward, arrived, was this step's action correct).
        """
        agents = np.arange(self.n_agents)
        correct = relevant & (action == self.correct[agents, np.minimum(cue, self.n_relevant - 1)])
        slot = self._t % (self.delay + 1)
        self._reward[slot], self._arrives[slot] = correct, relevant
        due = (self._t - self.delay) % (self.delay + 1)
        arrived = self._arrives[due] & (self._t >= self.delay)
        reward = np.where(arrived, self._reward[due], 0.0)
        self._t += 1
        return reward, arrived, correct
