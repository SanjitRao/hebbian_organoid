# Walk follow-up: what breaks the stimulated tissue, and all walk fixes together (seeds 34-45)

v1 = original organoid. v2 = crawl model (`gate=1`, `center_reward=0.005`, varied neurons). **v3 combined** = v2 + inhibitory plasticity (`eta_inh=3e-4`) + feedback dead zone (`fb_deadzone=0.06`, acts only with stimulated feedback), with the inhibitory target rate set on seeds 100-102: **15 Hz** (`results/walk_followup_choice.json`; total ranks {'comb_t15': 0, 'comb_t20': 3, 'comb_t25': 3}).

With that target, and without stimulated feedback (where the dead zone does nothing), the combined v3 has exactly the settings of the walk run *v3 inhibitory plasticity*; on 13 seeds run both ways the scores were identical. Those runs are reused for: cartpole_mixed, pulse_order_padded_mixed, robot_segglobal.

## Which v2 change breaks the stimulated tissue? (cart-pole, feedback by stimulation)

| Condition | Steps balanced (mean ± SD) | Rate (Hz) | Peak rate (Hz) | Before rest | After 10 min rest |
|---|---|---|---|---|---|
| v1 | 187.5 ± 82.8 | 20.0 | 20.4 | 201 | 55 |
| v1 + slower gate | 186.4 ± 90.8 | 21.0 | 21.5 | 194 | 14 |
| v1 + centre reward | 197.4 ± 97.3 | 21.2 | 21.7 | 199 | 33 |
| v1 + varied neurons | 10.7 ± 2.1 | 49.2 | 57.4 | 11 | 11 |
| v2 (all three) | 16.0 ± 7.7 | 42.7 | 55.5 | 15 | 12 |

## Cart-pole, undivided tissue (steps balanced)

| Condition | Score (mean ± SD) | Rate (Hz) | Peak rate (Hz) |
|---|---|---|---|
| v2 | 308.8 ± 124.2 | 17.2 | 17.4 |
| v3 combined | 252.9 ± 123.3 | 14.3 | 15.0 |
| v3 combined, shuffled | 28.7 ± 11.2 | 14.7 | 15.2 |
| v3 slow eligibility trace | 271.6 ± 107.0 | 16.3 | 16.3 |
| v3 short-term facilitation | 311.2 ± 148.4 | 17.2 | 17.4 |
| v3 inhibitory plasticity | 252.9 ± 123.3 | 14.3 | 15.0 |

## Pulse order, 0-200 ms silences (share correct)

| Condition | Score (mean ± SD) | Rate (Hz) | Peak rate (Hz) |
|---|---|---|---|
| v2 | 0.730 ± 0.039 | 17.6 | 18.0 |
| v3 combined | 0.677 ± 0.048 | 12.8 | 15.2 |
| v3 slow eligibility trace | 0.733 ± 0.038 | 16.7 | 16.8 |
| v3 short-term facilitation | 0.735 ± 0.058 | 17.9 | 18.3 |
| v3 inhibitory plasticity | 0.677 ± 0.048 | 12.8 | 15.2 |

## Cart-pole, feedback by stimulation (steps balanced)

| Condition | Score (mean ± SD) | Rate (Hz) | Peak rate (Hz) |
|---|---|---|---|
| v2 | 16.0 ± 7.7 | 42.7 | 55.5 |
| v3 combined | 36.8 ± 14.9 | 13.4 | 17.3 |
| v3 combined, shuffled | 19.8 ± 2.8 | 15.4 | 16.5 |
| v3 feedback dead zone | 98.4 ± 82.6 | 19.4 | 19.5 |
| v3 per-neuron gate | 12.5 ± 5.0 | 46.8 | 56.6 |

## Robot, divided tissue, broadcast feedback (lights reached)

| Condition | Score (mean ± SD) | Rate (Hz) | Peak rate (Hz) |
|---|---|---|---|
| v2 | 0.210 ± 0.141 | 32.2 | 46.8 |
| v3 combined | 0.444 ± 0.148 | 7.8 | 14.2 |
| v3 inhibitory plasticity | 0.444 ± 0.148 | 7.8 | 14.2 |

## Tests on the final score (exact paired sign flip, Holm within family)

| Family | Group | Comparison | Mean difference | Seeds better | p | p (Holm) |
|---|---|---|---|---|---|---|
| diagnose (cart-pole, stimulation) | cartpole_segstim | v1 + slower gate vs v1 | -1.11 | 6/12 | 0.955 | 1.000 |
| diagnose (cart-pole, stimulation) | cartpole_segstim | v1 + centre reward vs v1 | +9.89 | 7/12 | 0.633 | 1.000 |
| diagnose (cart-pole, stimulation) | cartpole_segstim | v1 + varied neurons vs v1 | -177 | 0/12 | 0.000 | 0.002 |
| diagnose (cart-pole, stimulation) | cartpole_segstim | v2 vs v1 | -172 | 0/12 | 0.000 | 0.002 |
| combined v3 vs v2 | cartpole_mixed | v3 combined vs v2 | -55.9 | 3/12 | 0.065 | 0.065 |
| combined v3 vs v2 | pulse_order_padded_mixed | v3 combined vs v2 | -0.0537 | 2/12 | 0.004 | 0.009 |
| combined v3 vs v2 | cartpole_segstim | v3 combined vs v2 | +20.8 | 11/12 | 0.001 | 0.004 |
| combined v3 vs v2 | robot_segglobal | v3 combined vs v2 | +0.233 | 10/12 | 0.003 | 0.009 |
| combined v3 vs shuffled | cartpole_mixed | v3 combined vs v3 combined, shuffled | +224 | 12/12 | 0.000 | 0.001 |
| combined v3 vs shuffled | cartpole_segstim | v3 combined vs v3 combined, shuffled | +16.9 | 11/12 | 0.001 | 0.001 |

## Secondary measures (unadjusted)

| Group | Comparison | Mean difference | Seeds higher | p |
|---|---|---|---|---|
| cartpole_segstim | firing rate: v1 + slower gate vs v1 | +1.08 | 11/12 | 0.001 |
| cartpole_segstim | score after rest: v1 + slower gate vs v1 | -40.5 | 3/12 | 0.056 |
| cartpole_segstim | firing rate: v1 + centre reward vs v1 | +1.26 | 12/12 | 0.000 |
| cartpole_segstim | score after rest: v1 + centre reward vs v1 | -21.4 | 6/12 | 0.431 |
| cartpole_segstim | firing rate: v1 + varied neurons vs v1 | +29.3 | 12/12 | 0.000 |
| cartpole_segstim | score after rest: v1 + varied neurons vs v1 | -43.9 | 1/12 | 0.002 |
| cartpole_segstim | firing rate: v2 vs v1 | +22.7 | 12/12 | 0.000 |
| cartpole_segstim | score after rest: v2 vs v1 | -42.8 | 2/12 | 0.027 |
| cartpole_mixed | firing rate: v3 combined vs v2 | -2.94 | 0/12 | 0.000 |
| cartpole_mixed | score: v3 combined vs best single change (v3 short-term facilitation) | -58.3 | 4/12 | 0.160 |
| pulse_order_padded_mixed | firing rate: v3 combined vs v2 | -4.84 | 0/12 | 0.000 |
| pulse_order_padded_mixed | score: v3 combined vs best single change (v3 short-term facilitation) | -0.0587 | 1/12 | 0.001 |
| cartpole_segstim | firing rate: v3 combined vs v2 | -29.3 | 0/12 | 0.000 |
| cartpole_segstim | score: v3 combined vs best single change (v3 feedback dead zone) | -61.7 | 1/12 | 0.001 |
| robot_segglobal | firing rate: v3 combined vs v2 | -24.4 | 0/12 | 0.000 |
| robot_segglobal | score: v3 combined vs best single change (v3 inhibitory plasticity) | +0 | 0/12 | 1.000 |
| cartpole_segstim | score after rest: v3 combined vs v3_deadzone | -18.4 | 2/12 | 0.002 |
