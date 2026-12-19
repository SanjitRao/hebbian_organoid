# Walk changes (v3) against the crawl model (v2): confirmation on seeds 34-45

v1 = original organoid. v2 = crawl model (`gate=1`, `center_reward=0.005` on cart-pole, varied neurons). Each v3 is v2 plus ONE change, set on seeds 100-102 (`results/walk_choice.json`):

- **slow eligibility trace**: `{'elig_slow_mix': 0.5, 'tau_elig_slow': 500.0}` (target cartpole_mixed, chosen by final score)
- **short-term facilitation**: `{'stf_u': 0.05}` (target pulse_order_padded_mixed, chosen by final score)
- **inhibitory plasticity**: `{'eta_inh': 0.0003}` (target robot_segglobal, chosen by final score)
- **feedback dead zone**: `{'fb_deadzone': 0.06}` (target cartpole_segstim, chosen by score after rest)
- **per-neuron gate**: `{'local_gate': 1.0}` (target cartpole_segstim, chosen by final score)

## Cart-pole, undivided tissue (steps balanced)

| Condition | Score (mean ± SD) | Rate (Hz) | Peak rate (Hz) | Full episodes | Ended at rail | Cart-velocity slope (should be +) |
|---|---|---|---|---|---|---|
| v1 | 249 ± 99 | 16.4 | 16.5 | 6% | 78% | -4.15 |
| v2 | 309 ± 1.2e+02 | 17.2 | 17.4 | 26% | 65% | -2.69 |
| v3 slow eligibility trace | 272 ± 1.1e+02 | 16.3 | 16.3 | 11% | 74% | -3.62 |
| v3 short-term facilitation | 311 ± 1.5e+02 | 17.2 | 17.4 | 31% | 61% | -3.43 |
| v3 inhibitory plasticity | 253 ± 1.2e+02 | 14.3 | 15.0 | 11% | 66% | -2.12 |
| v3 slow eligibility trace, shuffled | 22.3 ± 7.5 | 17.1 | 17.1 | 0% | 0% | -0.97 |

## Pulse order, 0-200 ms silences (share correct)

| Condition | Score (mean ± SD) | Rate (Hz) | Peak rate (Hz) | during | 0 ms | 100 ms | 200 ms |
|---|---|---|---|---|---|---|---|
| v1 | 0.725 ± 0.035 | 17.4 | 17.6 | 0.95 | 0.93 | 0.47 | 0.46 |
| v2 | 0.73 ± 0.039 | 17.6 | 18.0 | 0.97 | 0.96 | 0.44 | 0.46 |
| v3 slow eligibility trace | 0.733 ± 0.038 | 16.7 | 16.8 | 0.98 | 0.98 | 0.43 | 0.45 |
| v3 short-term facilitation | 0.735 ± 0.058 | 17.9 | 18.3 | 0.95 | 0.95 | 0.46 | 0.49 |
| v3 inhibitory plasticity | 0.677 ± 0.048 | 12.8 | 15.2 | 0.84 | 0.85 | 0.46 | 0.46 |
| v3 short-term facilitation, shuffled | 0.468 ± 0.078 | 17.3 | 18.1 | 0.42 | 0.44 | 0.49 | 0.51 |

## Cart-pole, feedback by stimulation (steps balanced)

| Condition | Score (mean ± SD) | Rate (Hz) | Peak rate (Hz) | Before rest | After 10 min rest |
|---|---|---|---|---|---|
| v2 | 16 ± 7.7 | 42.7 | 55.5 | 15 | 12 |
| v3 feedback dead zone | 98.4 ± 83 | 19.4 | 19.5 | 93 | 38 |
| v3 per-neuron gate | 12.5 ± 5 | 46.8 | 56.6 | 13 | 12 |
| v3 feedback dead zone, shuffled | 25.2 ± 2.2 | 18.5 | 18.5 | – | – |
| v3 per-neuron gate, shuffled | 13.1 ± 4.6 | 38.6 | 42.1 | – | – |

## Robot, divided tissue, broadcast feedback (lights reached)

| Condition | Score (mean ± SD) | Rate (Hz) | Peak rate (Hz) |
|---|---|---|---|
| v2 | 0.21 ± 0.14 | 32.2 | 46.8 |
| v3 inhibitory plasticity | 0.444 ± 0.15 | 7.8 | 14.2 |
| v3 inhibitory plasticity, shuffled | 0.15 ± 0.06 | 8.9 | 15.4 |

## Tests on the final score (exact paired sign flip, Holm within family)

| Family | Comparison | Mean difference | Seeds better | p | p (Holm) |
|---|---|---|---|---|---|
| v3 vs v2: cartpole_mixed | v3 slow eligibility trace vs v2 | -37.2 | 5/12 | 0.106 | 0.212 |
| v3 vs v2: cartpole_mixed | v3 short-term facilitation vs v2 | +2.43 | 5/12 | 0.923 | 0.923 |
| v3 vs v2: cartpole_mixed | v3 inhibitory plasticity vs v2 | -55.9 | 3/12 | 0.065 | 0.196 |
| v3 vs v2: pulse_order_padded_mixed | v3 slow eligibility trace vs v2 | +0.00233 | 5/12 | 0.775 | 1.000 |
| v3 vs v2: pulse_order_padded_mixed | v3 short-term facilitation vs v2 | +0.005 | 8/12 | 0.609 | 1.000 |
| v3 vs v2: pulse_order_padded_mixed | v3 inhibitory plasticity vs v2 | -0.0537 | 2/12 | 0.004 | 0.012 |
| v3 vs v2: cartpole_segstim | v3 feedback dead zone vs v2 | +82.5 | 12/12 | 0.000 | 0.001 |
| v3 vs v2: cartpole_segstim | v3 per-neuron gate vs v2 | -3.49 | 3/12 | 0.235 | 0.235 |
| v3 vs v2: robot_segglobal | v3 inhibitory plasticity vs v2 | +0.233 | 10/12 | 0.003 | 0.003 |
| v2 vs v1 | v2 vs v1 | +59.9 | 10/12 | 0.019 | 0.038 |
| v2 vs v1 | v2 vs v1 | +0.00533 | 6/12 | 0.564 | 0.564 |
| v3 vs shuffled | v3 slow eligibility trace vs v3 slow eligibility trace, shuffled | +249 | 12/12 | 0.000 | 0.002 |
| v3 vs shuffled | v3 short-term facilitation vs v3 short-term facilitation, shuffled | +0.267 | 12/12 | 0.000 | 0.002 |
| v3 vs shuffled | v3 feedback dead zone vs v3 feedback dead zone, shuffled | +73.3 | 12/12 | 0.000 | 0.002 |
| v3 vs shuffled | v3 per-neuron gate vs v3 per-neuron gate, shuffled | -0.558 | 7/12 | 0.825 | 0.825 |
| v3 vs shuffled | v3 inhibitory plasticity vs v3 inhibitory plasticity, shuffled | +0.294 | 12/12 | 0.000 | 0.002 |

## Secondary measures (unadjusted)

| Task | Comparison | Mean difference | Seeds higher | p |
|---|---|---|---|---|
| cartpole_mixed | cart-velocity slope: v3 slow eligibility trace vs v2 | -0.929 | 1/12 | 0.006 |
| cartpole_mixed | share ending at the rail: v3 slow eligibility trace vs v2 | +0.0931 | 6/12 | 0.422 |
| cartpole_mixed | firing rate: v3 slow eligibility trace vs v2 | -0.924 | 0/12 | 0.000 |
| cartpole_mixed | cart-velocity slope: v3 short-term facilitation vs v2 | -0.736 | 2/12 | 0.044 |
| cartpole_mixed | share ending at the rail: v3 short-term facilitation vs v2 | -0.0417 | 5/12 | 0.592 |
| cartpole_mixed | firing rate: v3 short-term facilitation vs v2 | -0.0333 | 5/12 | 0.811 |
| cartpole_mixed | cart-velocity slope: v3 inhibitory plasticity vs v2 | +0.572 | 8/12 | 0.229 |
| cartpole_mixed | share ending at the rail: v3 inhibitory plasticity vs v2 | +0.00972 | 5/12 | 0.953 |
| cartpole_mixed | firing rate: v3 inhibitory plasticity vs v2 | -2.94 | 0/12 | 0.000 |
| cartpole_mixed | cart-velocity slope: v2 vs v1 | +1.46 | 12/12 | 0.000 |
| cartpole_mixed | share ending at the rail: v2 vs v1 | -0.132 | 4/12 | 0.328 |
| cartpole_mixed | firing rate: v2 vs v1 | +0.837 | 12/12 | 0.000 |
| pulse_order_padded_mixed | accuracy at -60 ms: v3 slow eligibility trace vs v2 | +0.0125 | 5/12 | 0.062 |
| pulse_order_padded_mixed | accuracy at 0 ms: v3 slow eligibility trace vs v2 | +0.013 | 9/12 | 0.056 |
| pulse_order_padded_mixed | accuracy at 100 ms: v3 slow eligibility trace vs v2 | -0.0124 | 5/12 | 0.306 |
| pulse_order_padded_mixed | accuracy at 200 ms: v3 slow eligibility trace vs v2 | -0.0136 | 4/12 | 0.308 |
| pulse_order_padded_mixed | firing rate: v3 slow eligibility trace vs v2 | -0.939 | 0/12 | 0.000 |
| pulse_order_padded_mixed | accuracy at -60 ms: v3 short-term facilitation vs v2 | -0.0157 | 0/12 | 0.031 |
| pulse_order_padded_mixed | accuracy at 0 ms: v3 short-term facilitation vs v2 | -0.0143 | 3/12 | 0.211 |
| pulse_order_padded_mixed | accuracy at 100 ms: v3 short-term facilitation vs v2 | +0.0197 | 8/12 | 0.086 |
| pulse_order_padded_mixed | accuracy at 200 ms: v3 short-term facilitation vs v2 | +0.0278 | 9/12 | 0.070 |
| pulse_order_padded_mixed | firing rate: v3 short-term facilitation vs v2 | +0.257 | 10/12 | 0.037 |
| pulse_order_padded_mixed | accuracy at -60 ms: v3 inhibitory plasticity vs v2 | -0.128 | 0/12 | 0.000 |
| pulse_order_padded_mixed | accuracy at 0 ms: v3 inhibitory plasticity vs v2 | -0.112 | 1/12 | 0.001 |
| pulse_order_padded_mixed | accuracy at 100 ms: v3 inhibitory plasticity vs v2 | +0.0192 | 9/12 | 0.075 |
| pulse_order_padded_mixed | accuracy at 200 ms: v3 inhibitory plasticity vs v2 | -0.00341 | 6/12 | 0.868 |
| pulse_order_padded_mixed | firing rate: v3 inhibitory plasticity vs v2 | -4.84 | 0/12 | 0.000 |
| pulse_order_padded_mixed | accuracy at -60 ms: v2 vs v1 | +0.017 | 9/12 | 0.012 |
| pulse_order_padded_mixed | accuracy at 0 ms: v2 vs v1 | +0.0332 | 10/12 | 0.004 |
| pulse_order_padded_mixed | accuracy at 100 ms: v2 vs v1 | -0.0265 | 2/12 | 0.048 |
| pulse_order_padded_mixed | accuracy at 200 ms: v2 vs v1 | +0.000975 | 5/12 | 0.938 |
| pulse_order_padded_mixed | firing rate: v2 vs v1 | +0.263 | 8/12 | 0.020 |
| cartpole_segstim | score after 10 min rest: v3 feedback dead zone vs v2 | +26.1 | 12/12 | 0.000 |
| cartpole_segstim | firing rate: v3 feedback dead zone vs v2 | -23.3 | 0/12 | 0.000 |
| cartpole_segstim | score after 10 min rest: v3 per-neuron gate vs v2 | -0.406 | 4/12 | 0.767 |
| cartpole_segstim | firing rate: v3 per-neuron gate vs v2 | +4.14 | 8/12 | 0.194 |
| robot_segglobal | firing rate: v3 inhibitory plasticity vs v2 | -24.4 | 0/12 | 0.000 |
