# Learning From Late Rewards

**How long can a reward be delayed before a small network can no longer tell which choice earned it?**

![A choice, a delay full of other choices, and a late reward](assets/cover.png)

> **Status:** code complete and tested. The full experiment has not been run yet, so there are no results below.

## The question

You make a good choice now and the reward comes much later. In between, you make many other choices. Which one deserves the credit?

Brains face this all the time. One proposed answer is that an active synapse keeps a fading memory of its activity, called an **eligibility trace**. When a dopamine-like signal arrives later, it strengthens whatever is still eligible.

The picture above shows the problem. By the time the reward comes, the memory of the right choice has faded, and the fresher memories of irrelevant choices are stronger. This project measures when that breaks learning, and whether being **selective about what to remember** helps.

## The rule

```
weight change = learning rate × (reward − expected reward) × eligibility
```

This is a *three-factor* rule. Input activity and output activity set the eligibility, and the reward surprise is the third factor. The four versions differ only in how eligibility is remembered:

| Version | What stays eligible | Why it is here |
|---|---|---|
| **No memory** | Only the current step | Shows that memory is needed at all |
| **Plain trace** | Every step, fading over time | The standard idea |
| **Gated trace** | Only steps with a relevant cue, fading over time | Tests selective updating |
| **Oracle** | Exactly the step that earned the reward | The best possible case |

## The task

- One cue appears per step, and the network picks 1 of 3 actions.
- **4 cues are relevant.** Each has one correct action, worth a reward of 1.
- **8 cues are distractors.** They never lead to a reward.
- 1 step in 5 shows a relevant cue.
- **Cues overlap.** Each cue is a random pattern over the same 10 input units, so crediting a distractor by mistake disturbs what was learned about the relevant cues.
- The outcome arrives a fixed number of steps later, from 0 to 80, while new cues keep coming.

Guessing gets 33% right.

## Method

![Method](assets/method.png)

- **Network:** one layer of weights from 10 input units to 3 actions, starting at zero
- **Learning rate:** 0.3 for every rule and delay
- **Length:** 20,000 steps, scored on the last 10%
- **Repeats:** 20 independent agents per setting
- **Second experiment:** how fast the trace should fade, tested with time constants from 1 to 100 steps

## Results

Not run yet. After running the steps below, these files appear in `results/`:

| File | What it shows | What to look for |
|---|---|---|
| `table.md` | Success of each rule at each delay, ready to paste here | Where each rule drops towards 33% |
| `figures/delay.png` | Success against delay, one line per rule | The gap between the plain and gated trace |
| `figures/tau_sweep.png` | Success for every mix of delay and fading speed | Whether longer delays need slower fading |
| `delay.csv`, `tau_sweep.csv` | The raw numbers | |

The distance between **Oracle** and the traces is the price of not knowing which step earned the reward.

## How to run

### 1. Set up

Needs Python 3.10 or newer. Tested with Python 3.12.

```bash
git clone https://github.com/pr0ximaCent/learning-from-late-rewards.git
cd learning-from-late-rewards
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
```

No GPU and no dataset needed.

### 2. Check that it works

```bash
pytest
python -m late_rewards.simulate --quick
```

### 3. Run the experiment

```bash
python -m late_rewards.simulate
python -m late_rewards.plot             # writes the figures and the table
```

| Option | Default | Meaning |
|---|---|---|
| `--steps` | 20000 | Length of each run |
| `--agents` | 20 | Independent repeats |
| `--lr` | 0.3 | Learning rate |
| `--tau` | 10 | How many steps a trace lasts in the first experiment |

## Files

```
late_rewards/
  task.py       the stream of cues and the delayed outcomes
  rules.py      the network and the four eligibility rules (start here)
  simulate.py   runs both experiments, saves the numbers
  plot.py       figures and table
tests/          checks delays, fading, gating, overlap and learning
assets/         README images and the script that draws them
results/        created by the experiment
```

## Ideas for changing it

| Idea | Where |
|---|---|
| Add your own eligibility rule | `RULES` and `learn` in `rules.py`, then a name and color in `plot.py` |
| Let the network *learn* which cues to gate | Replace `relevant` in the gated branch of `learn` |
| Make the delay random instead of fixed | `act` in `task.py` |
| Change how much the cues overlap | `n_inputs` in `task.py`; more units means less overlap |
| Add more distractors or rarer relevant cues | The settings of `DelayedRewardTask` in `task.py` |
| Add a hidden layer or spiking neurons | `Learner` in `rules.py` |

## Limitations

- The gated rule is *told* which cues are relevant. A real brain would have to learn that, so this is a best case for gating.
- The network has one layer, so it does not test credit passing between layers.
- The delay is the same for every reward within a run.
- The learning rate is shared by all rules and delays, not tuned for each one.

## Data

None. Everything is simulated, and the same seed gives the same result.
