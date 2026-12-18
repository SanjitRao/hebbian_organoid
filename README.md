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
7. **Memory is short.** The tissue tells which pulse came last almost perfectly when the pulses touch, but at chance once they are 100 ms apart. Small realistic changes to the neurons did not extend this.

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

## Small steps toward realism ("crawl")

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
- **The memory gain is small and comes from short silences.** Accuracy rose at 0 ms (0.94 → 0.97), and at 200 ms (0.49 → 0.58, all 12 seeds) but not at 100 ms (0.46 → 0.44). The 200 ms gain is a flaw in the trials, not memory: each episode begins by holding its first frame for 100 ms, and only in 200 ms trials is that frame already the first pulse, which therefore lasts 160 ms instead of 60. A leading silent frame will fix this in the next round.
- **Shuffled feedback still teaches nothing** with the changes on (cart-pole 21 steps, pulse order 0.43).

Full numbers: [docs/crawl_table.md](docs/crawl_table.md).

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
.venv/bin/python scripts/make_task_videos.py                # needs the checkpoints from run_tasks.py
```

Checkpoints take about 2 GB and are not in the repository. The settings and scores of every run are, along with the summaries: [results/summary.json](results/summary.json), [results/tasks_summary.json](results/tasks_summary.json), [results/crawl_summary.json](results/crawl_summary.json) and the CSV files beside them.

## Project layout

| Path | Contents |
|---|---|
| [organoid/](organoid/) | the model: neurons and plasticity (`network.py`), electrodes and decoder (`mea.py`), critic (`trainer.py`), closed loop (`experiment.py`), tasks (`tasks.py`, `cartpole.py`), one-call training (`api.py`), settings (`config.py`) |
| [scripts/](scripts/) | see below |
| [tests/](tests/) | automated tests (`pytest tests`, about 4 minutes) |
| [docs/](docs/) | [methods.md](docs/methods.md): every equation, why it was chosen, and references; result tables for the [tasks](docs/tasks_table.md) and the [crawl changes](docs/crawl_table.md) |
| [paper/](paper/) | LaTeX source of the cart-pole write-up, and all figures |
| [results/](results/) | measured scores, three trained cultures, and videos (`videos_<task>/`) |

| Scripts | |
|---|---|
| Cart-pole | `train.py` (one run), `run_experiments.py`, `stress_test.py`, `rest_test.py`, `analyze.py`, `make_video.py`, `connectivity.py`, `build_overleaf.py` |
| Other tasks | `tune_tasks.py`, `run_tasks.py`, `stress_tasks.py`, `run_robot_followup.py`, `analyze_tasks.py`, `make_task_videos.py` |
| Crawl changes | `drift_replay.py` (why the cart drifts), `screen_memory.py` (memory of untrained tissue), `run_crawl.py`, `analyze_crawl.py` |

## Limitations

- The critic is conventional software that sees the full cart-pole state, so part of the system's competence lies outside the tissue.
- The gate that slows learning as performance improves is global, even when feedback is stimulated.
- All neurons in a motor pool share the same random push, which real tissue may not provide.
- Inhibitory synapses do not learn, and there are no conduction delays or dendritic spikes.
- The alternative Hebbian rules were tuned less than the main one.
- Memory lasts under 100 ms, and trained cultures respond to cart velocity with the wrong sign.
- The robot follow-up was designed after seeing the main robot results, so it is exploratory.

## Next steps

Changes are added a few at a time, each off by default and tested on fresh seeds against shuffled feedback.

- **Walk:** fix the credit given to slowly changing inputs such as cart velocity, which the current eligibility trace forgets within 50 ms; plasticity at inhibitory synapses; short-term synaptic facilitation; per-neuron learning gates.
- **Run:** conduction delays, sparse distance-dependent wiring, dendritic spikes, several cell types.

## Related work

The project builds on reward-modulated Hebbian learning ([Legenstein et al., 2010](https://doi.org/10.1523/JNEUROSCI.4284-09.2010)), spiking actor–critic learning on cart-pole ([Frémaux et al., 2013](https://doi.org/10.1371/journal.pcbi.1003024)) and plasticity steered by dendritic input ([Payeur et al., 2021](https://doi.org/10.1038/s41593-021-00857-x)). It was motivated by living cultures trained on Pong ([Kagan et al., 2022](https://doi.org/10.1016/j.neuron.2022.09.001)) and organoids trained on cart-pole ([Robbins et al., 2026](https://doi.org/10.1016/j.celrep.2026.116984)). The full list is in [docs/methods.md](docs/methods.md#references).
