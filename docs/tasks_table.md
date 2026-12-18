| Condition | Target tracking (share of time on target) | Pong (returns before a miss (max 10)) | Robot steering (lights reached in 10 s) | Pulse order (share of correct answers) |
|---|---|---|---|---|
| Doing nothing | 0.16 | 0.3 | 0.2 | 0.50 |
| Hand-written controller | 0.98 | 9.8 | 4.2 | 1.00 |
| **Undivided tissue** | | | | |
| Untrained | 0.11 ± 0.08 * | 0.3 ± 0.2 * | 0.2 ± 0.2 * | 0.49 ± 0.06 * |
| **Full model (broadcast)** | **0.73 ± 0.19** | **5.2 ± 1.8** | **2.0 ± 1.2** | **0.74 ± 0.03** |
| Shuffled feedback | 0.10 ± 0.07 * | 0.3 ± 0.1 * | 0.1 ± 0.1 * | 0.47 ± 0.07 * |
| Constant signal | 0.07 ± 0.10 * | 0.4 ± 0.2 * | 0.2 ± 0.1 * | 0.50 ± 0.04 * |
| Raw reward, no critic | 0.17 ± 0.13 * | 0.9 ± 0.7 * | 0.4 ± 0.2 * | 0.73 ± 0.03 |
| Covariance rule | 0.46 ± 0.24 * | 1.8 ± 1.1 * | 1.4 ± 0.7 | 0.77 ± 0.04 |
| Pair STDP rule | 0.02 ± 0.01 * | 0.4 ± 0.2 * | 0.2 ± 0.1 * | 0.55 ± 0.05 * |
| **Divided tissue** | | | | |
| Untrained | 0.13 ± 0.01 * | 0.3 ± 0.1 * | 0.2 ± 0.1 * | 0.50 ± 0.03 * |
| **Stimulation, via dendrites** | **0.83 ± 0.04** | **2.1 ± 0.9** | **1.5 ± 0.5** | **0.61 ± 0.04** |
| Stimulation, shuffled | 0.07 ± 0.04 * | 0.3 ± 0.1 * | 0.1 ± 0.1 * | 0.50 ± 0.03 * |
| Broadcast signal | 0.80 ± 0.07 | 0.5 ± 0.2 * | 0.2 ± 0.1 * | 0.51 ± 0.03 * |
