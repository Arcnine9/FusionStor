# BERT migration experiment tables

| Experiment | Policy | Offline peak (GiB) | Stall (ms) | Median (ms) | Mean±std (ms) | Reserved (MiB) | Status |
|---|---|---:|---:|---:|---:|---:|---|
| policy_comparison | Baseline (no swap) | -- | -- | 867.819 | 867.496±1.187 | 42264.0 | OK |
| policy_comparison | L0 AscendHook | 49.622 | 0.000 | 1085.974 | 1086.181±0.942 | 41668.0 | OK |
| policy_comparison | L1 Unlimited | 39.685 | 0.000 | 1690.274 | 1688.436±4.515 | 42072.0 | OK |
| policy_comparison | L2 Adaptive (44GB) | 49.622 | 376.834 | 1554.992 | 1554.155±2.625 | 41668.0 | OK |
| l2_target_sweep | L2 target=44GB | 49.622 | 376.834 | 1554.992 | 1554.155±2.625 | 41668.0 | OK |
