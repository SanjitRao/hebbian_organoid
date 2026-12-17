# Hebbian organoid

**Can a simulated brain culture learn to balance a pole using only local Hebbian plasticity?**

This project simulates a small neural culture, 400 spiking neurons with all-to-all connections, in closed loop with a cart-pole. Simulated electrodes stimulate the neurons with the state of the cart and pole. A fixed decoder turns their firing into a push on the cart. Neither the electrodes nor the decoder ever learns, so any improvement has to come from synapses changing inside the tissue.

![The same simulated culture before and after training](docs/media/before_after.gif)

*The best of twelve trained cultures, before (left) and after (right) training. The blue arrow is the force the tissue chose.*

## Main findings

1. **It learns.** Feedback raised the time balanced from 21 to 316 steps of 20 ms, out of a possible 500 (mean of twelve random seeds not used for tuning).
2. **The timing of feedback is essential.** The same feedback signal shuffled in time taught nothing (26 steps).
3. **Feedback can arrive as electrical stimulation.** A signal delivered by stimulating a separate 25% of the neurons worked about as well as one broadcast to every synapse in the same tissue (149 and 136 steps). Dividing the tissue this way cost more than half the performance of the undivided version.
4. **Stimulation-trained tissue forgets at rest, and this can largely be prevented.** Ten minutes without stimulation erased what it had learned. Keeping the feedback electrode pulsing at its neutral rate preserved most of it.
5. **The task is not solved.** Most trained cultures keep the pole up but let the cart drift off the track.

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

The runs need about 1 GB of disk space. The measured scores are already included in [results/evals.csv](results/evals.csv), [results/stress.csv](results/stress.csv), [results/rest.csv](results/rest.csv) and [results/summary.json](results/summary.json).

## Project layout

| Path | Contents |
|---|---|
| [organoid/](organoid/) | the model: neurons and plasticity (`network.py`), electrodes and decoder (`mea.py`), critic (`trainer.py`), closed loop (`experiment.py`) |
| [scripts/](scripts/) | training, experiments, analysis and videos |
| [tests/](tests/) | automated tests |
| [docs/methods.md](docs/methods.md) | every equation, why it was chosen, and references |
| [paper/](paper/) | LaTeX source of the write-up, and the figures |
| [results/](results/) | measured scores and three trained cultures |

## Limitations

- The critic is conventional software that sees the full cart-pole state, so part of the system's competence lies outside the tissue.
- The gate that slows learning as performance improves is global, even when feedback is stimulated.
- All neurons in a motor pool share the same random push, which real tissue may not provide.
- Inhibitory synapses do not learn, and there are no conduction delays or dendritic spikes.
- The alternative Hebbian rules were tuned less than the main one.

## Related work

The project builds on reward-modulated Hebbian learning ([Legenstein et al., 2010](https://doi.org/10.1523/JNEUROSCI.4284-09.2010)), spiking actor–critic learning on cart-pole ([Frémaux et al., 2013](https://doi.org/10.1371/journal.pcbi.1003024)) and plasticity steered by dendritic input ([Payeur et al., 2021](https://doi.org/10.1038/s41593-021-00857-x)). It was motivated by living cultures trained on Pong ([Kagan et al., 2022](https://doi.org/10.1016/j.neuron.2022.09.001)) and organoids trained on cart-pole ([Robbins et al., 2026](https://doi.org/10.1016/j.celrep.2026.116984)). The full list is in [docs/methods.md](docs/methods.md#references).
