# The pipeline and its equations

Every equation below is what the code computes. Each entry gives the equation, what it means,
and why it was chosen. Numbers are the defaults in `organoid/config.py`; numbered references
are at the end. "Our choice" marks values that were set by hand or by tuning, not taken from a paper.

## Overview

A simulated culture of 400 spiking neurons controls a cart-pole in closed loop. Every
$`T = 20`$ ms: (1) the cart-pole state sets the pulse rates of 16 electrodes; (2) the culture
runs for 20 ms; (3) a fixed decoder turns the firing of two motor pools into a force; (4) the
cart-pole advances; (5) a critic that sees only the cart-pole state emits one number, which
multiplies every synapse's Hebbian trace to give its weight change. Section 11 describes a second
tissue, in which that number arrives only as stimulation of a separate group of neurons. The electrodes and the
decoder never change, so all improvement in control comes from synapses inside the culture.

Indices: $`i`$ postsynaptic neuron, $`j`$ presynaptic neuron, $`k`$ electrode, $`n`$ control step,
$`t`$ time in 1 ms steps.

## 1. Task: cart-pole

```math
\ddot\theta=\frac{g\sin\theta-\cos\theta\,\psi}{\ell\left(\frac43-\frac{m\cos^2\theta}{M+m}\right)},\qquad
\ddot x=\psi-\frac{m\ell\ddot\theta\cos\theta}{M+m},\qquad
\psi=\frac{F+m\ell\dot\theta^2\sin\theta}{M+m}
```

$`x`$ is cart position, $`\theta`$ pole angle from vertical, $`F`$ the applied force. $`g=9.8`$ m/s²,
cart mass $`M=1`$ kg, pole mass $`m=0.1`$ kg, pole half-length $`\ell=0.5`$ m, Euler steps of 20 ms.
A trial fails when $`|x|>2.4`$ m or $`|\theta|>12^\circ`$ and stops at 500 steps (10 s).

**Why.** It is the standard feedback-control benchmark [1]. The upright state is unstable, so no
fixed action works: the culture has to use its input continuously. It has also been used to
train spiking networks [2] and living cortical organoids [3], so results can be compared in kind.

## 2. Input: electrode stimulation

Each state variable $`s_v\in\{x,\dot x,\theta,\dot\theta\}`$ drives four electrodes with
preferred values $`c_k\in\{-1,-\frac13,\frac13,1\}`$:

```math
u_k=u_{\max}\exp\!\left(-\frac{(\tilde s_v-c_k)^2}{2\sigma^2}\right),\qquad
\tilde s_v=\mathrm{clip}(s_v/S_v,-1,1)
```

$`u_k`$ is a pulse rate ($`u_{\max}=150`$ Hz, $`\sigma=0.47`$, $`S=(2.4, 1.5, 0.12, 1.0)`$). Electrode $`k`$
emits a regular pulse train at that rate. A pulse reaches neuron $`i`$ with amplitude

```math
G_{ik}=\frac{G_0\,\xi_{ik}}{1+(d_{ik}/d_0)^2}\cdot\frac{m_{ik}}{c},\qquad
\xi_{ik}\sim\mathrm{Gamma}(4,\tfrac14),\quad m_{ik}\sim\mathrm{Bernoulli}(c)
```

where $`d_{ik}`$ is the electrode–neuron distance on a unit-square culture, $`G_0=12`$ mV, $`d_0=0.1`$,
and $`c`$ is the coverage (1 = every neuron).

**Why.** Rate coding through pulses is how a multi-electrode array can carry a time series. Overlapping
tuning curves are population coding, as used for spiking reinforcement learning in [2], and they let a
network approximate a nonlinear control law with additive input. The distance fall-off is a
simple stand-in for field spread around an electrode (our choice), and it matters: if all electrodes drove all
neurons alike, the culture could not tell them apart. Dividing by $`c`$ keeps
total drive equal, so full and partial coverage can be compared fairly.

## 3. Neuron: adaptive integrate-and-fire

```math
\tau_m\frac{dV_i}{dt}=-(V_i-V_{\mathrm{rest}})+I_{bg}+g^E_i-g^I_i-a_i+\zeta_i,\qquad
\tau_a\frac{da_i}{dt}=-a_i+b\,\tau_a\sum_f\delta(t-t_i^f)
```

After a spike, $`V\to V_{\mathrm{reset}}`$ for 3 ms. $`\tau_m=20`$ ms, $`V_{\mathrm{rest}}=V_{\mathrm{reset}}=-65`$ mV,
$`I_{bg}=11`$ mV, $`\tau_a=150`$ ms, $`b=0.5`$ mV (excitatory cells only). $`\zeta_i`$ is the exploratory
current of section 6. All currents are in mV (input resistance absorbed).

**Why.** This is an integrate-and-fire model with one adaptation current. What drives learning and
control here is spike *times*, not spike *shape*, so Hodgkin–Huxley detail would add cost without
changing the question; rate or phase models would remove the spikes that the Hebbian rule
needs. Adaptive integrate-and-fire models are an established description of cortical firing [4, 5].
Adaptation also limits runaway excitation in a recurrent network.

## 4. Spiking: escape noise

```math
p_i(t)=1-\exp\!\left[-\rho_0\,e^{(V_i(t)-\vartheta)/\Delta_u}\,\Delta t\right],\qquad
S_i(t)\sim\mathrm{Bernoulli}(p_i(t))
```

$`\vartheta=-50`$ mV, $`\Delta_u=2`$ mV, $`\rho_0=0.05`$ ms⁻¹, $`\Delta t=1`$ ms. $`S_i(t)\in\{0,1\}`$ marks a spike.

**Why.** Real neurons fire variably, and escape noise is a standard, tractable way to describe it
[5, 6]. It is also what makes learning possible: the probability of a spike is a smooth function of
voltage, so the effect of a weight on behaviour has a gradient that can be estimated from noise [7, 8].

## 5. Recurrent synapses

```math
g^E_i\leftarrow g^E_i e^{-\Delta t/\tau_E}+\sum_{j\in E}W_{ij}S_j+\sum_k G_{ik}P_k,\qquad
g^I_i\leftarrow g^I_i e^{-\Delta t/\tau_I}+\sum_{j\in I}W_{ij}S_j
```

$`P_k`$ marks electrode pulses; $`\tau_E=5`$ ms, $`\tau_I=10`$ ms. Every neuron connects to every
other ($`W_{ij}>0`$ initially for all $`i\ne j`$, $`W_{ii}=0`$), with Gamma-distributed
strengths of mean 0.12 mV (excitatory) and 0.4 mV (inhibitory). 320 neurons are excitatory, 80 inhibitory.

**Why.** All-to-all connectivity is the simplest network with cycles, and favours no pathway in advance. The 4:1 ratio
approximates cortex, and giving each neuron one sign is Dale's principle. Synapses are current-based rather than
conductance-based for simplicity. Inhibition is about three times stronger per synapse, roughly balancing
its smaller numbers.

## 6. Exploration

```math
\zeta_P^{(n+1)}=e^{-T/\tau_\zeta}\zeta_P^{(n)}+\sigma_\zeta\sqrt{1-e^{-2T/\tau_\zeta}}\;\mathcal N(0,1)
```

One Ornstein–Uhlenbeck value per motor pool $`P\in\{R,L\}`$, shared by that pool's 160 neurons and held
for 20 ms. $`\sigma_\zeta=1`$ mV, $`\tau_\zeta=10`$ ms. Off during evaluation.

**Why.** Trial-and-error learning needs variation that changes behaviour. The force averages 160
neurons, so one neuron's private noise barely moves the cart and gets almost no credit. Shared
noise moves the cart measurably. Learning from injected perturbations is established for spiking networks
[8]. In Hebbian models of motor-cortex learning, the neuron's own variability can play the same role [9]. Sharing it across a pool is our choice.
In pilots, slower exploration ($`\tau_\zeta=100`$ ms) with longer synaptic traces produced
weight changes pointing *away* from a known good controller, because the trace mixed the push
with the corrections that followed it. Fast exploration with short traces fixed this.

## 7. Readout

```math
\tau_r\frac{dr_i}{dt}=-r_i+\sum_f\delta(t-t_i^f),\qquad
F=F_{\max}\,\mathrm{clip}\big(\kappa(\langle r\rangle_R-\langle r\rangle_L),-1,1\big)
```

$`\tau_r=30`$ ms, $`F_{\max}=10`$ N, $`\kappa=0.4`$ per Hz. Pools $`R`$ and $`L`$ are random halves of the
excitatory cells.

**Why.** The central constraint of the project is that the readout must not learn; otherwise it could solve the task alone. Assigning cells to
the pools at random, before training, means that the tissue must reorganise to suit the decoder, as
animals do with a fixed brain–machine interface decoder [9].

## 8. Plasticity: a three-factor Hebbian rule

```math
\boxed{\;\Delta W_{ij}=\eta\,h\,\delta_n\,e_{ij}\;}\qquad
e_{ij}\leftarrow e^{-T/\tau_e}e_{ij}+\sum_{t\in n}\underbrace{\big(S_i(t)-p_i^0(t)\big)}_{\text{post}}\;\underbrace{\big(x_j(t)-\bar x_j\big)}_{\text{pre}}
```

```math
x_j\leftarrow x_je^{-\Delta t/\tau_x}+S_j,\qquad
p_i^0=p\big(V_i-V_i^\zeta\big),\qquad \tau_m\dot V_i^\zeta=-V_i^\zeta+\zeta_i
```

$`x_j`$ is a trace of recent presynaptic spikes ($`\tau_x=20`$ ms) and $`\bar x_j`$ its slow average (2 s).
$`p_i^0`$ is the firing probability the neuron would have had without exploration. $`e_{ij}`$ is the
eligibility trace ($`\tau_e=50`$ ms), $`\delta_n`$ the broadcast training signal (section 9),
$`\eta=0.2`$, and $`h`$ the gate of section 10. Only synapses *from* excitatory cells change.

**Why.** The trace is Hebbian: it grows when a presynaptic spike precedes an unexpected
postsynaptic one, in the causal order of spike-timing-dependent plasticity [10]. Two-factor Hebbian learning cannot
know whether the behaviour was good, so a third, global signal decides the sign [11, 12]. The trace
bridges the delay between action and outcome [12, 13].

The form has a derivation. For escape-noise neurons the gradient of the log-probability of a spike train is
approximately

```math
\frac{\partial\log P}{\partial W_{ij}}\approx\frac1{\Delta_u}\sum_t\big(S_i(t)-p_i(t)\big)\,\frac{\partial V_i(t)}{\partial W_{ij}},
```

and reward times this is a policy-gradient (REINFORCE) estimate [7, 14]. Our rule makes three changes.
It uses the spike trace $`x_j`$ in place of the exact postsynaptic potential. It replaces $`p_i`$ with
$`p_i^0`$, so that the shared push itself is credited: averaged over spikes the post factor is
$`p_i-p_i^0\approx p_i^0V_i^\zeta/\Delta_u`$, proportional to the perturbation. And it centres
$`x_j`$, so that steadily active inputs do not gain weight regardless of the state; in pilots, without
centring, firing rates rose and control collapsed. These changes mean the rule is motivated by
policy gradient but is not an exact gradient.

A biological caveat: the neuron must distinguish exploratory input from the rest of its input.

**Alternative rules tested.** Covariance: post factor $`S_i-\bar r_i\Delta t`$, which needs only the neuron's
own average rate. Pair STDP: $`e_{ij}\mathrel{+}=S_i(x_j-\bar x_j)-1.05\,y_iS_j`$, with $`y_i`$ a postsynaptic
trace of 20 ms. Both use the same training signal.

## 9. Training signal: two temporal-difference critics

```math
\delta^{(q)}_n=R_n+\gamma_q\,v_q(s_{n+1})-v_q(s_n),\qquad v_q(s)=\mathbf w_q^\top\boldsymbol\phi(s),\qquad
\delta_n=\tfrac12\big(\delta^{(1)}_n+\delta^{(2)}_n\big)
```

```math
\mathbf z_q\leftarrow\gamma_q\lambda\mathbf z_q+\boldsymbol\phi(s_n),\qquad
\mathbf w_q\leftarrow\mathbf w_q+\alpha\,\delta^{(q)}_n\frac{\mathbf z_q}{1+\lVert\boldsymbol\phi\rVert^2}
```

$`R_n=-1`$ at failure, otherwise 0; $`v_q=0`$ after failure. $`\boldsymbol\phi`$ has 15 terms: a constant, the
four scaled state variables, and their ten products. $`\gamma_1=0.98`$ and $`\gamma_2=0.995`$ (horizons of about
1 s and 4 s), $`\lambda=0.8`$, $`\alpha=0.1`$. The culture receives $`\delta_n`$ only after 50 warm-up episodes.

**Why.** Failure comes long after the mistake that caused it. A temporal-difference error [15]
says at every step whether things just became better or worse than expected, and it resembles
the activity of dopamine neurons [16]. Actor–critic learning with spiking neurons solved cart-pole in [2].
The pole falls fast and the cart drifts slowly, hence two horizons; dopamine neurons also encode prediction
errors over a range of time scales [19]. The long horizon helped in tuning, but its benefit was not
confirmed in the final runs (section 13).
Our critics are ordinary software, not spiking. They are a trainer standing outside the tissue, see the
state but no spikes or weights, and never suggest an action.

## 10. Keeping learning stable

**Gate.** $`h=(1-\bar L/500)^2`$, with $`\bar L`$ the mean length of the last 20 training episodes. Learning
slows as performance rises. *Why:* noise in the updates otherwise erases a good solution. Our choice.

**Homeostatic scaling.** $`W_{ij}\leftarrow W_{ij}\left[1+\eta_h(r^*-\bar r_i)/r^*\right]`$ each control step, with
$`r^*=15`$ Hz, $`\eta_h=10^{-4}`$. *Why:* Hebbian learning is unstable by itself. Multiplicative scaling
toward a target rate is observed in cortical cultures [17]. Without it, long pilot runs reached over 100 Hz.

**Consolidation.** Each weight has a stable partner $`W^s`$:
```math
W^s\leftarrow W^s+c_{in}(W-W^s),\qquad W\leftarrow W-c_{out}(W-W^s)
```
with $`c_{in}=10^{-3}`$, $`c_{out}=3\times10^{-3}`$ per step. A single change $`\Delta`$ settles at
$`\Delta\,c_{in}/(c_{in}+c_{out})=\Delta/4`$. *Why:* changes that point the same way accumulate while random ones
partly fade. Models with fast and slow synaptic states are a known answer to the conflict between learning quickly and
remembering [18].

**Bounds.** $`0\le W_{ij}\le1.5`$ mV: excitatory synapses cannot become inhibitory.

## 11. Feedback by stimulation: the segregated tissue

Of the 400 neurons, 100 receive the sensory electrodes, a separate 100 receive the feedback electrode,
120 form the two motor pools, and 80 are inhibitory. The feedback electrode pulses at

```math
u_F=u_F^0\,\mathrm{clip}(1+g_F\,\delta_{n-1},\,0,\,2)
```

The spikes of feedback neurons reach a dendrite on every neuron through fixed random synapses $`B_{ij}`$,
and each neuron compares that drive with its own recent average:

```math
D_i\leftarrow D_ie^{-\Delta t/\tau_D}+\sum_{j\in FB}B_{ij}S_j,\qquad
\mu_i=\frac1{g_F}\left(\frac{\langle D_i\rangle_n}{\bar D_i}-1\right),\qquad
\boxed{\;\Delta W_{ij}=\eta\,h\,\mu_i\,e_{ij}\;}
```

$`u_F^0=100`$ Hz, pulse amplitude 20 mV, $`g_F=4`$, $`\tau_D=20`$ ms, $`\bar D_i`$ over 10 s, $`\eta=0.6`$. After each
episode the stimulation continues for 100 ms so that the outcome is delivered.

**Why.** An electrode array can stimulate neurons but cannot broadcast a number to synapses. Dendritic input
that sets the sign of plasticity relative to a baseline is the idea behind burst-dependent plasticity [20];
we model the dendritic drive directly and do not simulate bursts. Feedback neurons make no synapses on cell bodies:
when they did, their spikes raised firing and the training signal together, and activity ran away.

**What is still not biological.** The critic computes $`\delta_n`$ in software, and the gate $`h`$ is global.

## 12. Controls and statistics

| Condition | Change | Question |
|---|---|---|
| Shuffled feedback | $`\delta_n`$ replaced by a random one of the run's own last 5000 values | Does the *timing* of feedback matter? |
| Short-horizon critic only | $`\delta_n=\delta_n^{(1)}`$ | Does the second critic help? |
| 25% coverage | $`c=0.25`$ | Must each electrode reach every neuron? |
| Constant signal | $`\delta_n=0.1`$ | Is Hebbian activity alone enough? |
| Failure signal only | $`\delta_n=R_n`$ | Is the critic needed? |
| Covariance / STDP | post factor changed; best of three settings each | Does the particular Hebbian rule matter? |
| Segregated: broadcast | same tissue, $`\delta_n`$ broadcast | Does stimulation match a global signal? |
| Segregated: shuffled | shuffled $`\delta_n`$ stimulated | Does the timing of stimulation matter? |
| Segregated: cell bodies only | no dendritic third factor | Are the dendrites needed? |

Each condition trains for 150,000 control steps (50 min of simulated time) on seeds 10–21; tuning used only seeds
100–103. Performance is the mean of 40 episodes with learning and exploration off. Comparisons use exact paired
sign-flip tests across seeds, Holm-adjusted within each family.

## 13. Results in brief

| Condition | Steps balanced (mean ± SD, 12 seeds) | Adjusted p |
|---|---|---|
| Untrained | 21 ± 6 | <0.01 |
| **Full model (broadcast)** | **316 ± 106** | – |
| Shuffled feedback | 26 ± 7 | <0.01 |
| Short-horizon critic only | 273 ± 126 | 0.18 |
| 25% electrode coverage | 217 ± 108 | 0.10 |
| Constant signal | 13 ± 5 | <0.01 |
| Failure signal only | 13 ± 3 | <0.01 |
| Covariance rule | 77 ± 64 | <0.01 |
| Pair STDP | 27 ± 7 | <0.01 |
| | | |
| Segregated, untrained | 24 ± 2 | <0.01 |
| **Segregated, stimulation via dendrites** | **149 ± 58** | – |
| Segregated, broadcast | 136 ± 68 | 0.51 |
| Segregated, shuffled stimulation | 24 ± 7 | <0.01 |
| Segregated, cell bodies only | 21 ± 2 | <0.01 |

In the full model, 75% of trained episodes end with the cart at the edge of the track, 6% with the pole falling,
and 19% last the full 10 s. Ten minutes of unstimulated rest erases learning in the stimulation-trained tissue
(160 → 21 steps) but not if the feedback electrode keeps pulsing at its neutral rate (136) or the third factor is
blocked (139). See the paper for interpretation and limitations.

## 14. Other tasks and your own data

Every task shares one interface (`organoid/tasks.py`): channels and their full-scale values, `reset()`,
`advance(u)` and `score()`. The tissue, electrodes, decoder, critic and plasticity rule are the same as
for cart-pole; per-task settings, tuned on seeds 100-102, are in `SETTINGS`.

| Task | Input channels | Output | Score of one episode |
|---|---|---|---|
| Target tracking | target relative to pointer, target velocity, pointer position and velocity | pointer velocity | share of time within 0.15 of the target |
| Pong | ball relative to paddle, ball velocity, ball distance, paddle position | paddle velocity | returns before the first miss (max 10) |
| Robot steering | two light sensors (±45°) and two distance sensors (±30°) | turning rate | lights reached in 10 s before a collision |
| Pulse order | two pulse channels | which pulse came last | correct or not; the pulses overlap or are 0, 40 or 100 ms apart |
| Your data (`TimeSeries`) | any `X[time, channels]` | `y` per sample, or one label per trial | 1 − error/variance, or accuracy |

`organoid.fit(X, y)` (`organoid/api.py`) trains on any time series in one call. Each sample lasts 20 ms of tissue
time; the last 25% of the data is held out for scoring.

Results with the same twelve seeds and controls as cart-pole are in `docs/tasks_table.md`. Twelve further seeds
(22-33) repeat robot steering with stronger homeostasis (`eta_homeo = 1e-3`), where broadcast feedback in
the divided tissue had driven activity out of range.

## 15. Optional tissue properties ("crawl")

All are off by default, and with them off the simulation is bit-identical to the version above. With any of
them on, `run_window_varied` replaces `run_window`.

**Slow synapses.** A share $`f`$ (`nmda_frac`) of each recurrent excitatory input decays with
$`\tau_N = 100`$ ms instead of $`\tau_E`$, scaled so the total charge per spike is unchanged:

```math
g^E_i \mathrel{+}= (1-f)\,w_{ij},\qquad g^N_i \mathrel{+}= f\,\frac{\tau_E}{\tau_N}\,w_{ij},\qquad
\tau_N\frac{dg^N_i}{dt}=-g^N_i
```

With `nmda_stim`, electrode-evoked input is split the same way.

**Varied neurons.** Membrane time constants are log-normal, $`\tau_{m,i}=\tau_m\,e^{\sigma z_i-\sigma^2/2}`$,
$`z_i\sim N(0,1)`$, clipped to 5-100 ms (`hetero_sd` $`=\sigma`$). A share of excitatory neurons
(`slow_adapt_frac`) adapts slowly: $`\tau_{w,i}`$ is drawn within ±33% of 1.5 s, with jump `b_slow`. These
neurons start each episode adapted to the target rate, and their background input is raised by the same amount,
so their resting rate is unchanged. The constants come from their own random stream (`[seed, 77]`).

**Cart drift.** `gate` sets how much learning slows as performance improves, $`h=(1-\bar P)^{\text{gate}}`$
(default 2). `center_reward` adds a per-step reward $`c\,(1-(x/X)^2)`$ for staying near the centre of the track.

**How the changes were chosen.** Each was tuned on seeds 100-102 on the task it targets (cart-pole for drift,
pulse order with silences of 0, 100 and 200 ms for memory). A rule fixed in advance picked the best mean score
among changes keeping the rate below 25 Hz (`results/crawl_choice.json`). The choices were then tested on seeds
22-33 with shuffled-feedback controls (`docs/crawl_table.md`).

## 16. Optional tissue properties ("walk")

Also off by default, with the same bit-identity guarantee. Versions: **v1** is the original organoid, **v2** the
crawl model (`gate=1`, `center_reward=0.005`, varied neurons), and each **v3** is v2 plus one of these.

**Slow eligibility trace** (`elig_slow_mix` $`=m`$, `tau_elig_slow` $`=\tau_s`$). A second trace $`e^s`$
collects the same coincidences but decays with $`\tau_s`$. Learning uses
$`(1-m)\,e+m\,(\tau_e/\tau_s)\,e^s`$, so a coincidence earns the same total credit, spread over a longer time.
Aim: credit for slowly changing inputs such as cart velocity. Motivation: synaptic tags that last seconds to
minutes [21].

**Short-term facilitation** (`stf_u` $`=U`$, `tau_fac` $`=\tau_F`$). Each excitatory neuron has a release
variable $`u_j`$ that relaxes to $`U`$ with time constant $`\tau_F`$ and jumps by $`U(1-u_j)`$ at each of its
spikes. Its synaptic input is scaled by $`u_j/u_{\mathrm{ref}}`$, where $`u_{\mathrm{ref}}`$ is the steady
value at the target rate, so the mean drive is unchanged. Aim: memory across silences [22].

**Inhibitory plasticity** (`eta_inh`, `inh_target` $`=r_I`$, default $`r_{\text{target}}`$, `w_inh_max`). Summed
over each 20 ms window of length $`T`$, with spike counts $`n`$:

```math
\Delta W_{ik}=\eta_I\,(n_i-r_I T)\,n_k,\qquad i\ \text{excitatory},\ k\ \text{inhibitory},\qquad
0\le W_{ik}\le w_{I,\max}
```

Aim: stop runaway firing [23].

**Feedback dead zone** (`fb_deadzone` $`=\theta`$, stimulated feedback only). The dendritic reading becomes
$`\mathrm{sign}(\mu_i)\max(|\mu_i|-\theta,0)`$. Aim: stop small fluctuations during rest acting as feedback.

**Per-neuron gate** (`local_gate` $`=k`$, stimulated feedback only). The global gate $`h`$ is replaced by
$`(\langle\mu_i^2\rangle/\max_t\langle\mu_i^2\rangle)^{k/2}`$, a running mean over `tau_local_gate` steps.
Aim: a gate each neuron could compute from its own input.

**How they were chosen.** Each was tuned on seeds 100-102 on its target task, picked by a fixed rule (best mean
score, rate below 25 Hz; for the dead zone, the score after 10 minutes of rest), and tested on seeds 34-45
against v2 and against shuffled feedback (`docs/walk_table.md`). Pulse order uses `pulse_order_padded`, which
begins with a silent frame so the 100 ms settling period no longer lengthens the first pulse.

## References

1. Barto, Sutton & Anderson (1983). IEEE Trans. Syst. Man Cybern. SMC-13(5):834–846. doi:10.1109/TSMC.1983.6313077
2. Frémaux, Sprekeler & Gerstner (2013). PLoS Comput. Biol. 9(4):e1003024. doi:10.1371/journal.pcbi.1003024
3. Robbins et al. (2026). Goal-directed learning in cortical organoids. Cell Reports 45(2):116984. doi:10.1016/j.celrep.2026.116984. *Only the abstract was read.*
4. Brette & Gerstner (2005). J. Neurophysiol. 94(5):3637–3642. doi:10.1152/jn.00686.2005
5. Gerstner, Kistler, Naud & Paninski (2014). Neuronal Dynamics. Cambridge Univ. Press. doi:10.1017/CBO9781107447615
6. Gerstner (2000). Neural Comput. 12(1):43–89. doi:10.1162/089976600300015899
7. Florian (2007). Neural Comput. 19(6):1468–1502. doi:10.1162/neco.2007.19.6.1468
8. Fiete & Seung (2006). Phys. Rev. Lett. 97:048104. doi:10.1103/PhysRevLett.97.048104
9. Legenstein, Chase, Schwartz & Maass (2010). J. Neurosci. 30(25):8400–8410. doi:10.1523/JNEUROSCI.4284-09.2010
10. Bi & Poo (1998). J. Neurosci. 18(24):10464–10472. doi:10.1523/JNEUROSCI.18-24-10464.1998
11. Kuśmierz, Isomura & Toyoizumi (2017). Curr. Opin. Neurobiol. 46:170–177. doi:10.1016/j.conb.2017.08.020
12. Frémaux & Gerstner (2016). Front. Neural Circuits 9:85. doi:10.3389/fncir.2015.00085
13. Izhikevich (2007). Cereb. Cortex 17(10):2443–2452. doi:10.1093/cercor/bhl152
14. Williams (1992). Mach. Learn. 8:229–256. doi:10.1007/BF00992696
15. Sutton (1988). Mach. Learn. 3:9–44. doi:10.1007/BF00115009
16. Schultz, Dayan & Montague (1997). Science 275:1593–1599. doi:10.1126/science.275.5306.1593
17. Turrigiano et al. (1998). Nature 391:892–896. doi:10.1038/36103
18. Fusi, Drew & Abbott (2005). Neuron 45(4):599–611. doi:10.1016/j.neuron.2005.02.001
19. Masset et al. (2025). Nature 642:682–690. doi:10.1038/s41586-025-08929-9
20. Payeur et al. (2021). Nat. Neurosci. 24(7):1010–1019. doi:10.1038/s41593-021-00857-x
21. Frey & Morris (1997). Nature 385:533–536. doi:10.1038/385533a0
22. Mongillo, Barak & Tsodyks (2008). Science 319:1543–1546. doi:10.1126/science.1150769
23. Vogels, Sprekeler, Zenke, Clopath & Gerstner (2011). Science 334:1569–1573. doi:10.1126/science.1211095
