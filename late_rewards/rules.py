"""Four ways to decide which synapses deserve credit for a late reward.

All four use the same three-factor update:

    weight change = learning rate x (reward - expected reward) x eligibility

The first two factors, input activity and output activity, set the eligibility.
The third, the reward surprise, plays the role of a dopamine signal. The rules
differ only in how eligibility is remembered while the reward is on its way:

immediate  no memory: only the current step is eligible
trace      every step leaves a trace that fades with time constant tau
gated      only relevant cues leave a trace (selective updating)
oracle     remembers exactly which step earned the reward (upper bound)
"""

import numpy as np

RULES = ("immediate", "trace", "gated", "oracle")


class Learner:
    """One layer of weights from input units to actions, for many agents at once."""

    def __init__(self, rule, n_agents, n_inputs, n_actions, delay, lr=0.3, tau=10.0, seed=0):
        if rule not in RULES:
            raise ValueError(f"unknown rule {rule!r}, choose from {RULES}")
        if tau <= 0:
            raise ValueError("tau must be positive")
        self.rule, self.lr, self.delay = rule, lr, delay
        self.decay = np.exp(-1.0 / tau)
        self.rng = np.random.default_rng(seed)
        self.weights = np.zeros((n_agents, n_actions, n_inputs))
        self.trace = np.zeros_like(self.weights)
        self.expected = np.zeros(n_agents)
        self._agents = np.arange(n_agents)
        self._past = np.zeros((delay + 1, *self.weights.shape)) if rule == "oracle" else None
        self._t = 0

    def choose(self, x):
        """Sample an action from a softmax over the summed input."""
        logits = np.einsum("nai,ni->na", self.weights, x)
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        action = (p.cumsum(1) < self.rng.random((len(p), 1))).sum(1).clip(max=p.shape[1] - 1)
        self._p = p
        return action

    def learn(self, x, relevant, action, reward, arrived):
        """Update eligibility, then the weights if an outcome has arrived."""
        post = -self._p.copy()
        post[self._agents, action] += 1.0
        now = post[:, :, None] * x[:, None, :]  # output activity x input activity

        if self.rule == "immediate":
            self.trace = now
        elif self.rule == "trace":
            self.trace = self.decay * self.trace + now
        elif self.rule == "gated":
            self.trace = self.decay * self.trace + now * relevant[:, None, None]
        else:
            self._past[self._t % (self.delay + 1)] = now
            self.trace = self._past[(self._t - self.delay) % (self.delay + 1)]

        surprise = np.where(arrived, reward - self.expected, 0.0)
        self.weights += self.lr * surprise[:, None, None] * self.trace
        self.expected += 0.05 * surprise
        self._t += 1
