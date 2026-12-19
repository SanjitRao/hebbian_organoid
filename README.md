# Hebbian organoid

**Can a simulated brain culture learn to control things using only local Hebbian plasticity?**

This project simulates a small neural culture, 400 spiking neurons with all-to-all connections, in closed loop with a task: balancing a pole, tracking a target, playing Pong, steering a robot, or telling which of two pulses came last. Simulated electrodes stimulate the neurons with what the task shows. A fixed decoder turns their firing into an action. Neither the electrodes nor the decoder ever learns, so any improvement has to come from synapses changing inside the tissue.

You can also train it on your own time series with one call: `organoid.fit(X, y)`.

![The same simulated culture before and after training](docs/media/before_after.gif)

*The best of twelve trained cultures, before (left) and after (right) training. The blue arrow is the force the tissue chose.*

## Main findings

1. **It learns.** Feedback raised the time balanced from 21 to 316 steps of 20 ms, out of a possible 500 (mean of twelve random seeds not used for tuning).
2. **The timing of feedback is essential.** The same feedback signal shuffled in time taught nothing (26 steps).
3. **Feedback can arrive as electrical stimulation.** A signal delivered by stimulating a separate 25% of the neurons worked about as well as one broadcast to every synapse in the same tissue (149 and 136 steps). Dividing the tissue this way cost more than half the performance of the undivided version.
4. **Stimulation-trained tissue forgets at rest, and this can largely be prevented.** Ten minutes without stimulation erased what it had learned. Keeping the feedback electrode pulsing at its neutral rate preserved most of it.
5. **The task is not solved.** Most trained cultures keep the pole up but let the cart drift off the track.
6. **The same rule learns four other tasks.** With no change to the rule, the tissue learned target tracking, Pong, robot steering and pulse order, and beat shuffled feedback on every one, in both versions of the tissue.
7. **Memory is short.** The tissue tells which pulse came last almost perfectly when the pulses touch, but at chance once they are 100 ms apart. None of the small realistic changes tried so far extended this.
8. **Two realistic additions fix runaway firing.** Inhibitory synapses that learn doubled robot steering in the divided tissue, and ignoring small feedback readings rescued cart-pole with stimulated feedback (16 → 98 steps). See [v1, v2 and v3](#small-steps-toward-realism-v1--v2--v3).

This is a simulation. It shows what one set of plasticity rules can do, not how living organoids learn.

## How it works

![The closed loop: cart-pole, electrodes, tissue, readout and critic](paper/figures/schematic.png)

Every 20 ms the cart-pole state sets the pulse rates of 16 electrodes, the tissue runs, the decoder produces a force, and a critic reports whether things just got better or worse than expected.

### Neurons

Neurons are adaptive leaky integrate-and-fire units that spike at random, with a probability that rises with voltage. There are 320 excitatory and 80 inhibitory neurons.

```math
\tau_m\frac{dV_i}{dt}=-(V_i-V_{\mathrm{rest}})+I_{\mathrm{bg}}+g^E_i-g^I_i-a_i+\zeta_i,
\qquad
p_i=1-\exp\left[-\rho_0\,e^{(V_i-\vartheta)/\Delta_u}\,\Delta t\right]
```

Here $`g^E_i`$ and $`g^I_i`$ are excitatory and inhibitory input, $`a_i`$ is adaptation, and $`\zeta_i`$ is a small random push that lets the tissue try out different actions during training.

### Learning rule

Each synapse from an excitatory neuron keeps a short-lived memory of recent Hebbian coincidences, the eligibility trace $`e_{ij}`$. The feedback signal $`\delta`$ decides whether they are strengthened or weakened:

```math
\Delta W_{ij}=\eta\,h\,\delta\,e_{ij},
\qquad
e_{ij}\leftarrow e^{-T/\tau_e}\,e_{ij}+\sum_t\left(S_i-p_i^0\right)\left(x_j-\bar x_j\right)
```

- $`S_i-p_i^0`$: did the receiving neuron $`i`$ spike more than it would have without the random push?
- $`x_j-\bar x_j`$: was the sending neuron $`j`$ more active than usual?
- $`\eta`$ is the learning rate, and $`h`$ slows learning as performance improves.

Homeostatic scaling and a slow, stable component of each weight keep activity and memory steady.

### Feedback signal

The signal is a temporal-difference error, computed by an ordinary software critic $`v`$ that sees the cart-pole but never proposes an action:

```math
\delta=R+\gamma\,v(s')-v(s),\qquad R=-1\ \text{on failure, otherwise}\ 0
```

The model averages two such errors, with horizons of about 1 s and 4 s.

### Feedback by stimulation

Electrodes can stimulate neurons, but they cannot broadcast a number to every synapse. In a second version of the tissue, 100 neurons receive only sensory stimulation and a different 100 receive only feedback stimulation. The feedback neurons' spikes reach the dendrites of the others.

![Tissue divided into sensory, feedback and motor neurons](paper/figures/segregated.png)

Each neuron then replaces the broadcast $`\delta`$ with its own reading: how far its dendritic input $`D_i`$ is above or below its recent average.

```math
\mu_i=\frac{1}{g_F}\left(\frac{\langle D_i\rangle}{\bar D_i}-1\right),
\qquad
\Delta W_{ij}=\eta\,h\,\mu_i\,e_{ij}
```

All equations, with their justification and sources, are in [docs/methods.md](docs/methods.md).

## Results

### Learning curves

![Learning curves for the full model, a single critic and shuffled feedback](paper/figures/learning.png)

Thin lines are individual cultures and thick lines their mean. Learning is switched off while performance is measured.

### All conditions

![Performance after training in every condition](paper/figures/conditions.png)

| Condition | Steps balanced (mean ± SD) | Adjusted p |
|---|---|---|
| **Undivided tissue** | | *vs. full model* |
| Untrained | 21 ± 6 | < 0.01 |
| **Full model (broadcast feedback)** | **316 ± 106** | – |
| Feedback shuffled in time | 26 ± 7 | < 0.01 |
| Short-horizon critic only | 273 ± 126 | 0.18 |
| Each electrode reaches 25% of neurons | 217 ± 108 | 0.10 |
| Constant signal | 13 ± 5 | < 0.01 |
| Failure signal only | 13 ± 3 | < 0.01 |
| Covariance Hebbian rule | 77 ± 64 | < 0.01 |
| Pair STDP rule | 27 ± 7 | < 0.01 |
| **Divided tissue** | | *vs. stimulation* |
| Untrained | 24 ± 2 | < 0.01 |
| **Feedback by stimulation** | **149 ± 58** | – |
| Broadcast feedback | 136 ± 68 | 0.51 |
| Stimulation shuffled in time | 24 ± 7 | < 0.01 |
| Stimulation of cell bodies, no dendrites | 21 ± 2 | < 0.01 |

There are twelve seeds per condition. Tests are exact paired sign-flip tests, Holm-adjusted within each tissue. A large p value does not mean two conditions are equal: twelve seeds could miss a moderate difference.

### Feedback by stimulation

![Learning curves in the divided tissue](paper/figures/learning_seg.png)

![Feedback by stimulation next to the same stimulation shuffled in time](docs/media/stimulated_vs_shuffled.gif)

*The best stimulation-trained culture (left), and the same seed with its stimulation shuffled in time (right).*

### What the tissue learned

![Force against pole angle before and after training](paper/figures/policy.png)

Before training, the force had no consistent relation to the pole. Afterwards, every culture pushed toward the side the pole was leaning. With the full model, 19% of episodes then lasted the full 10 s, 75% ended with the cart at the edge of the track and 6% with the pole falling.

### Robustness and memory

![Performance under changed physics, neuron loss and rest](paper/figures/stress.png)

Why does the stimulation-trained tissue forget? With the feedback electrode silent, its neurons still fire now and then, and the tissue treats those spikes as a training signal. Blocking that signal, or keeping the electrode at its neutral rate, preserves most of the learning:

![Four versions of ten minutes of rest](paper/figures/rest.png)

## Other tasks

![Learning curves on the four other tasks](paper/figures/tasks_learning.png)

| Task | Untrained | Undivided tissue, broadcast feedback | Divided tissue, feedback by stimulation | Hand-written controller |
|---|---|---|---|---|
| Target tracking (share of time on target) | 0.11 | 0.73 | **0.83** | 0.98 |
| Pong (returns before a miss, max 10) | 0.3 | **5.2** | 2.1 | 9.8 |
| Robot steering (lights reached in 10 s) | 0.2 | **2.0** | 1.5 | 4.2 |
| Pulse order (share correct) | 0.49 | **0.74** | 0.61 | 1.00 |

Twelve seeds per condition (10-21), 150,000 steps each, settings tuned on seeds 100-102. In both tissues, on every task, real feedback beat the same feedback shuffled in time (Holm-adjusted p ≤ 0.02). The full table, with the constant-signal, raw-reward, covariance and STDP controls, is in [docs/tasks_table.md](docs/tasks_table.md).

| Target tracking | Pong |
|---|---|
| ![Tracking before and after training](results/videos_tracking/feedback_s16_before_after.gif) | ![Pong before and after training](results/videos_pong/feedback_s16_before_after.gif) |
| **Robot steering** | **Pulse order** |
| ![Robot before and after training](results/videos_robot/feedback_s12_before_after.gif) | ![Pulse order before and after training](results/videos_pulses/feedback_s12_before_after.gif) |

*The median culture of each task, before and after training. More videos, including shuffled-feedback controls and the divided tissue, are in `results/videos_<task>/`.*

What else these runs showed:

- **Stimulation-trained tissue forgets at rest on every control task** (tracking 0.83 → 0.21 after ten minutes), as it did on cart-pole. Broadcast-trained tissue does not, and pulse order is not forgotten by either.
- **Broadcast feedback in the divided tissue can run away.** On robot steering it drove firing to 41-91 Hz. Twelve further seeds (22-33) with stronger homeostasis brought it back to 16-19 Hz and it then learned (0.43 lights), but stimulation (1.13) and the undivided tissue (1.57) stayed well ahead.
- **Memory fades within about 40 ms.** Pulse order is answered correctly 94% of the time when the pulses touch, 54% at 40 ms and 49% at 100 ms.

![Accuracy against the silence between the pulses](paper/figures/tasks_memory.png)

## Small steps toward realism: v1 → v2 → v3

| Version | What it is |
|---|---|
| **v1** | the original organoid, as described above |
| **v2** ("crawl") | v1 plus learning that slows less as performance improves, a small reward for staying near the track centre (cart-pole only), and varied neurons |
| **v3** ("walk") | v2 plus **one** further change, each tested on its own |

Every change is a single setting, off by default. With all of them off, the simulation is bit-identical to v1.

### v2: crawl

Two problems stood out: the cart drifts, and memory is short. We tried the smallest changes that might help, all off by default ([docs/methods.md §15](docs/methods.md#15-optional-tissue-properties-crawl)):

- **for drift:** learning that slows less as performance improves, and a small reward for staying near the centre of the track;
- **for memory:** slow synapses, and varied neurons (different membrane time constants, and half the excitatory neurons adapting over about 1.5 s).

A rule fixed in advance picked one change for each on seeds 100-102. Twelve fresh seeds (22-33) then tested them:

![Crawl confirmation results](paper/figures/crawl.png)

| Change | Result | p (Holm) |
|---|---|---|
| Drift change on cart-pole | 271 → 301 steps balanced, 9 of 12 seeds better | 0.72 |
| Both changes on cart-pole | 271 → 313 steps, 9 of 12 seeds better | 0.72 |
| Memory change on pulse order | 0.740 → 0.759 correct, 9 of 12 seeds better | 0.017 |

- **Drift is not fixed.** Episodes still end at the rail about two-thirds of the time. Trained cultures push the wrong way in response to cart velocity, and the changes only make that smaller (−3.6 → −2.6).
- **The memory gain is small and comes from short silences.** Accuracy rose at 0 ms (0.94 → 0.97), and at 200 ms (0.49 → 0.58, all 12 seeds) but not at 100 ms (0.46 → 0.44). The 200 ms gain was a flaw in the trials, not memory: each episode begins by holding its first frame for 100 ms, and only in 200 ms trials was that frame already the first pulse, which therefore lasted 160 ms instead of 60. With a silent first frame added (v3 round below), the gain disappears: v1 and v2 are both at 0.46.
- **Shuffled feedback still teaches nothing** with the changes on (cart-pole 21 steps, pulse order 0.43).

Full numbers: [docs/crawl_table.md](docs/crawl_table.md).

### v3: walk

Five further changes, each aimed at one open problem ([docs/methods.md §16](docs/methods.md#16-optional-tissue-properties-walk)):

| v3 change | Problem it targets | Why it is plausible |
|---|---|---|
| Slow eligibility trace (part of it lasts 0.5 s) | cart drift: feedback about drift comes late | synaptic tags last seconds to minutes |
| Short-term facilitation | short memory | a leading model of working memory |
| Inhibitory plasticity | runaway firing | balances excitation and inhibition in cortex |
| Feedback dead zone (small readings ignored) | forgetting at rest with stimulated feedback | plasticity needs a threshold-crossing dendritic event |
| Per-neuron learning gate | the gate is global even with stimulated feedback | a neuron can only judge its own input |

Each was tuned on seeds 100-102 by a rule fixed in advance, then tested on twelve fresh seeds (34-45) against v2, with a shuffled-feedback control. Pulse order now starts with a silent frame, which removes the trial flaw described above.

![Walk confirmation results](paper/figures/walk.png)

| v3 change | Tested on | v2 → v3 | Seeds better | p (Holm) |
|---|---|---|---|---|
| **Feedback dead zone** | cart-pole, feedback by stimulation | **16 → 98 steps** (firing 43 → 19 Hz) | 12/12 | **0.001** |
| **Inhibitory plasticity** | robot steering, divided tissue, broadcast feedback | **0.21 → 0.44 lights** (peak firing 47 → 14 Hz) | 10/12 | **0.003** |
| Inhibitory plasticity | pulse order | 0.730 → 0.677 (worse) | 2/12 | 0.012 |
| Inhibitory plasticity | cart-pole | 309 → 253 steps | 3/12 | 0.20 |
| Slow eligibility trace | cart-pole | 309 → 272 steps | 5/12 | 0.21 |
| Short-term facilitation | pulse order | 0.730 → 0.735 | 8/12 | 1.0 |
| Short-term facilitation | cart-pole | 309 → 311 steps | 5/12 | 0.92 |
| Per-neuron gate | cart-pole, feedback by stimulation | 16 → 12.5 steps | 3/12 | 0.24 |

On the same seeds, v2 beat v1 on cart-pole (249 → 309 steps, 10 of 12 seeds, p = 0.038; full-length episodes 6% → 26%) but not on pulse order (0.725 → 0.730, p = 0.56).

- **v2 breaks the stimulated tissue.** With feedback by stimulation, v2 fires at 43-56 Hz and balances 16 steps. The follow-up below traces this to the varied neurons.
- **The dead zone works by stopping that runaway, not by protecting memory at rest.** It still forgets: 93 → 38 steps after ten minutes of rest. Large readings early in rest pass straight through it.
- **Inhibitory plasticity is a trade-off.** It fixes the runaway it was aimed at, but holds the undivided tissue at 13-14 Hz, below its 15 Hz target, and costs accuracy on pulse order. Raising the target did not help (follow-up below).
- **Drift and memory are still open.** The slow trace made the cart-velocity response worse, not better (−2.7 → −3.6). Facilitation left accuracy at 100 and 200 ms at chance.
- **Shuffled feedback still teaches nothing** with each change, except the per-neuron gate, which learns nothing either way.

Full numbers: [docs/walk_table.md](docs/walk_table.md).

### Follow-up: what breaks the stimulated tissue, and all walk fixes together

Same seeds (34-45). First, v1 with each v2 change added alone, on cart-pole with feedback by stimulation. Then a **combined v3**: v2 with inhibitory plasticity and the dead zone, the inhibitory target rate chosen from 15, 20 and 25 Hz on seeds 100-102.

![Walk follow-up results](paper/figures/walk_followup.png)

| Cart-pole, feedback by stimulation | Steps balanced | Firing rate | After 10 min rest | vs v1, p (Holm) |
|---|---|---|---|---|
| v1 | 188 | 20 Hz | 55 | – |
| v1 + slower learning gate | 186 | 21 Hz | 14 | 1.0 |
| v1 + centre reward | 197 | 21 Hz | 33 | 1.0 |
| **v1 + varied neurons** | **11** | **49 Hz** | 11 | **0.002** (0 of 12 seeds better) |
| v2 (all three) | 16 | 43 Hz | 12 | 0.002 |
| v3 dead zone | 98 | 19 Hz | 38 | |
| v3 combined | 37 | 13 Hz | 20 | |

- **The varied neurons break the stimulated tissue on their own.** The slower gate and the centre reward leave its score unchanged, although the slower gate makes it forget more at rest (55 → 14 steps, p = 0.056 unadjusted).
- **A higher inhibitory target made things worse.** On pulse order, accuracy fell from 0.68 at 15 Hz to 0.61 at 20 Hz and 0.51 at 25 Hz, so the rule kept 15 Hz. The cost of inhibitory plasticity on pulse order is not explained by its target rate.
- **The combined v3 is no better than its best part.** With feedback by stimulation it beats v2 (16 → 37 steps, p = 0.004) but loses to the dead zone alone (98 steps, 11 of 12 seeds worse): inhibitory plasticity damps the tissue to 13 Hz. Elsewhere it is exactly the single inhibitory-plasticity v3, because the dead zone only acts on stimulated feedback and 15 Hz is the default target. Those runs were reused instead of repeated, after 13 seeds run both ways gave identical scores.
- **In the stimulated tissue, plain v1 is still the best version tested.**

Full numbers: [docs/walk_followup_table.md](docs/walk_followup_table.md).

## Train it on your own data

```python
import numpy as np
import organoid

t = np.arange(20_000)
X = np.stack([np.sin(t / 25), np.cos(t / 40)], 1)     # [time, channels], one sample per 20 ms
y = np.sin(t / 25 + 0.5)                                 # what the organoid should output
net = organoid.fit(X, y, steps=50_000)                   # or organoid.fit(trials, labels), or fit(series, forecast=5)
net.report()                                             # held-out score, before and after, against simple baselines
net.save("my_organoid")
```

Any setting of [organoid/config.py](organoid/config.py) can be passed to `fit`, and `feedback="stimulation"` uses the divided tissue. To add a closed-loop task, subclass `Task` in [organoid/tasks.py](organoid/tasks.py).

## Try it

Developed on Python 3.9.

```bash
git clone https://github.com/SanjitRao/hebbian_organoid.git
cd hebbian_organoid
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests
```

Three trained cultures are included, so you can watch them straight away. Videos are saved to `results/videos`.

```bash
.venv/bin/python scripts/make_video.py --list                    # scores of the saved runs
.venv/bin/python scripts/make_video.py feedback_s16 --compare    # before and after training
```

Train your own, changing any setting in [organoid/config.py](organoid/config.py):

```bash
.venv/bin/python scripts/train.py --name demo --seed 0
.venv/bin/python scripts/train.py --name shuffled --seed 0 --set modulator=yoked
```

### Reproduce the results

```bash
.venv/bin/python scripts/run_experiments.py --workers 7                 # 144 runs: nearly 3 hours on an 8-core M1
.venv/bin/python scripts/stress_test.py feedback seg_stim --workers 7   # changed physics, neuron loss, rest
.venv/bin/python scripts/rest_test.py                                   # why rest erases stimulated learning
.venv/bin/python scripts/analyze.py                                     # figures, tables and statistics
.venv/bin/python scripts/build_overleaf.py                              # check the paper and zip it for Overleaf
```

Other tasks and the crawl changes:

```bash
.venv/bin/python scripts/run_tasks.py --workers 7           # 432 runs on four tasks: most of a day
.venv/bin/python scripts/stress_tasks.py --workers 7        # rest, neuron loss and changed physics
.venv/bin/python scripts/analyze_tasks.py
.venv/bin/python scripts/run_robot_followup.py --workers 7  # robot steering with stronger homeostasis
.venv/bin/python scripts/run_crawl.py --workers 7           # 135 runs: tune, choose, confirm
.venv/bin/python scripts/analyze_crawl.py
.venv/bin/python scripts/run_walk.py --workers 7            # 282 runs: v1, v2 and each v3 change; about a night
.venv/bin/python scripts/analyze_walk.py
.venv/bin/python scripts/run_walk_followup.py --workers 7   # 102 runs: what breaks the stimulated tissue; combined v3
.venv/bin/python scripts/analyze_walk_followup.py
.venv/bin/python scripts/make_task_videos.py                # needs the checkpoints from run_tasks.py
```

Checkpoints take about 2 GB and are not in the repository. The settings and scores of every run are, along with the summaries: [results/summary.json](results/summary.json), [results/tasks_summary.json](results/tasks_summary.json), [results/crawl_summary.json](results/crawl_summary.json), [results/walk_summary.json](results/walk_summary.json), [results/walk_followup_summary.json](results/walk_followup_summary.json) and the CSV files beside them.

## Project layout

| Path | Contents |
|---|---|
| [organoid/](organoid/) | the model: neurons and plasticity (`network.py`), electrodes and decoder (`mea.py`), critic (`trainer.py`), closed loop (`experiment.py`), tasks (`tasks.py`, `cartpole.py`), one-call training (`api.py`), settings (`config.py`) |
| [scripts/](scripts/) | see below |
| [tests/](tests/) | automated tests (`pytest tests`, about 4 minutes) |
| [docs/](docs/) | [methods.md](docs/methods.md): every equation, why it was chosen, and references; result tables for the [tasks](docs/tasks_table.md), the [crawl changes](docs/crawl_table.md) and the walk changes ([single](docs/walk_table.md), [follow-up](docs/walk_followup_table.md)) |
| [paper/](paper/) | LaTeX source of the cart-pole write-up, and all figures |
| [results/](results/) | measured scores, three trained cultures, and videos (`videos_<task>/`) |

| Scripts | |
|---|---|
| Cart-pole | `train.py` (one run), `run_experiments.py`, `stress_test.py`, `rest_test.py`, `analyze.py`, `make_video.py`, `connectivity.py`, `build_overleaf.py` |
| Other tasks | `tune_tasks.py`, `run_tasks.py`, `stress_tasks.py`, `run_robot_followup.py`, `analyze_tasks.py`, `make_task_videos.py` |
| Crawl changes (v2) | `drift_replay.py` (why the cart drifts), `screen_memory.py` (memory of untrained tissue), `run_crawl.py`, `analyze_crawl.py` |
| Walk changes (v3) | `run_walk.py`, `analyze_walk.py`, `run_walk_followup.py` (what breaks the stimulated tissue; all walk fixes together), `analyze_walk_followup.py` |

## Limitations

- The critic is conventional software that sees the full cart-pole state, so part of the system's competence lies outside the tissue.
- The gate that slows learning as performance improves is global, even when feedback is stimulated. A per-neuron version (v3) did not learn.
- All neurons in a motor pool share the same random push, which real tissue may not provide.
- Inhibitory synapses learn only in one optional v3 setting, and there are no conduction delays or dendritic spikes.
- The varied neurons of v2 make the stimulated tissue fire too much (about 50 Hz) and stop it learning.
- The alternative Hebbian rules were tuned less than the main one.
- Memory lasts under 100 ms, and trained cultures respond to cart velocity with the wrong sign.
- The robot follow-up was designed after seeing the main robot results, so it is exploratory.

## Next steps

Changes are added a few at a time, each off by default and tested on fresh seeds against shuffled feedback.

- **Walk (done, see above):** two of five changes helped on their target, and combining them did not help further.
- **Run (proposed, not started):** built on v2 without the varied neurons, which keeps most of v2's cart-pole gain without breaking the stimulated tissue. In order: (1) sparse wiring that depends on distance, with conduction delays; (2) clustered assemblies, for memory; (3) dendrites whose plateau events gate learning, for forgetting at rest; (4) two kinds of inhibitory cells, for runaway firing, then putting the varied neurons back; (5) a slow and a fast region, for cart drift.

## Related work

The project builds on reward-modulated Hebbian learning ([Legenstein et al., 2010](https://doi.org/10.1523/JNEUROSCI.4284-09.2010)), spiking actor–critic learning on cart-pole ([Frémaux et al., 2013](https://doi.org/10.1371/journal.pcbi.1003024)) and plasticity steered by dendritic input ([Payeur et al., 2021](https://doi.org/10.1038/s41593-021-00857-x)). It was motivated by living cultures trained on Pong ([Kagan et al., 2022](https://doi.org/10.1016/j.neuron.2022.09.001)) and organoids trained on cart-pole ([Robbins et al., 2026](https://doi.org/10.1016/j.celrep.2026.116984)). The full list is in [docs/methods.md](docs/methods.md#references).
