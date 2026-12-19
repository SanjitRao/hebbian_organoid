# Crawl changes: confirmation on seeds 22-33

Chosen on seeds 100-102 (`results/crawl_choice.json`): drift change = `gate=1, center_reward=0.005`; memory change = `hetero_sd=0.4, slow_adapt_frac=0.5, b_slow=0.5` (varied neurons).

Version labels used from the walk round on: **Unchanged = v1** (the original organoid), **Both changes = v2** (the crawl model). On pulse order, v2 is the memory change, since the centre reward only acts on cart-pole.

## Cart-pole

| Condition | Steps balanced | Full episodes | Ended at rail | Cart-velocity slope (should be +) | Rate (Hz) |
|---|---|---|---|---|---|
| Unchanged | 271 | 13% | 72% | -3.64 | 16.2 |
| Drift change | 301 | 20% | 71% | -3.00 | 17.9 |
| Memory change | 269 | 11% | 66% | -3.46 | 16.0 |
| Both changes | 313 | 23% | 64% | -2.56 | 16.9 |
| Both, shuffled feedback | 21 | 0% | 0% | -1.07 | 18.8 |

## Pulse order with long silences

| Condition | Overall | during the pulse | 0 ms | 100 ms | 200 ms | Rate (Hz) |
|---|---|---|---|---|---|---|
| Unchanged | 0.740 | 0.98 | 0.94 | 0.46 | 0.49 | 17.1 |
| Memory change | 0.759 | 0.99 | 0.97 | 0.44 | 0.58 | 17.0 |
| Memory, shuffled feedback | 0.433 | 0.35 | 0.44 | 0.50 | 0.49 | 17.0 |

Caution: each episode first holds its opening frame for 100 ms. Only in the 200 ms trials is that frame already the first pulse, which then lasts 160 ms instead of 60, so accuracy at 200 ms is not a fair measure of memory.

**Correction (walk round, seeds 34-45).** The trials were rerun with a silent first frame (`pulse_order_padded`; see [walk_table.md](walk_table.md)). The 200 ms advantage then disappears: v2, which includes the memory change, is level with v1 at 200 ms (+0.001, 5 of 12 seeds, p = 0.94), and its overall gain is not significant (+0.005, p = 0.56). Read the significant memory result below as better accuracy while the pulses touch (-60 and 0 ms), not as longer memory. In both rounds accuracy at 100 ms was slightly lower with the change.

## Tests on the final score (exact paired sign flip, Holm within family)

| Family | Comparison | Mean difference | Seeds better | p | p (Holm) |
|---|---|---|---|---|---|
| cart drift | cartpole: drift vs unchanged | +30.583 | 9/12 | 0.338 | 0.724 |
| cart drift | cartpole: memory vs unchanged | -2.198 | 5/12 | 0.944 | 0.944 |
| cart drift | cartpole: both vs unchanged | +41.981 | 9/12 | 0.241 | 0.724 |
| cart drift | cartpole: both vs both_yoked | +292.146 | 12/12 | 0.000 | 0.002 |
| memory | pulse_order_long: memory vs unchanged | +0.019 | 9/12 | 0.017 | 0.017 |
| memory | pulse_order_long: memory vs memory_yoked | +0.326 | 12/12 | 0.000 | 0.001 |

## Secondary measures (unadjusted)

| Comparison | Mean difference | Seeds higher | p |
|---|---|---|---|
| cart-velocity slope, drift vs unchanged | +0.635 | 9/12 | 0.051 |
| rail endings, drift vs unchanged | -0.004 | 5/12 | 0.984 |
| cart-velocity slope, both vs unchanged | +1.083 | 10/12 | 0.009 |
| rail endings, both vs unchanged | -0.074 | 3/12 | 0.598 |
| accuracy at -60 ms, memory vs unchanged | +0.018 | 9/12 | 0.004 |
| accuracy at 0 ms, memory vs unchanged | +0.033 | 10/12 | 0.005 |
| accuracy at 100 ms, memory vs unchanged | -0.024 | 3/12 | 0.056 |
| accuracy at 200 ms, memory vs unchanged | +0.084 | 12/12 | 0.000 |
