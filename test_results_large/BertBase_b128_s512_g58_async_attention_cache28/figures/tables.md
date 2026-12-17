# BERT migration experiment tables

| Experiment | Policy | Offline peak (GiB) | Stall (ms) | Median (ms) | Mean±std (ms) | Reserved (MiB) | Status |
|---|---|---:|---:|---:|---:|---:|---|
| policy_comparison | Baseline (no swap) | -- | -- | 868.330 | 867.972±1.238 | 42264.0 | OK |
| policy_comparison | L0 AscendHook | 49.622 | 0.000 | 1213.432 | 1262.329±85.709 | 38788.0 | OK |
| policy_comparison | L1 Unlimited | 39.685 | 0.000 | 1649.935 | 1649.737±1.492 | 37444.0 | OK |
| policy_comparison | L2 Adaptive (44GB) | 49.622 | 376.834 | 1553.403 | 1552.961±2.603 | 38212.0 | OK |
| l2_target_sweep | L2 target=44GB | 49.622 | 376.834 | 1553.403 | 1552.961±2.603 | 38212.0 | OK |
