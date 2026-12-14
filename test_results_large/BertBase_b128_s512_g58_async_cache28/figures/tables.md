# BERT migration experiment tables

| Experiment | Policy | Offline peak (GiB) | Stall (ms) | Median (ms) | Mean±std (ms) | Reserved (MiB) | Status |
|---|---|---:|---:|---:|---:|---:|---|
| policy_comparison | Baseline (no swap) | -- | -- | 868.077 | 868.171±1.955 | 42264.0 | OK |
| policy_comparison | L0 AscendHook | 49.622 | 0.000 | 1626.575 | 1626.639±8.026 | 39172.0 | OK |
| policy_comparison | L1 Unlimited | 39.872 | 0.000 | 1698.923 | 1699.328±6.301 | 40344.0 | OK |
| policy_comparison | L2 Adaptive (44GB) | 49.622 | 376.822 | 1515.691 | 1516.149±2.685 | 38788.0 | OK |
| l2_target_sweep | L2 target=28GB | 48.872 | 348.124 | 2168.859 | 2164.692±8.228 | 41668.0 | OK |
| l2_target_sweep | L2 target=36GB | 48.872 | 348.124 | 2168.829 | 2163.916±8.514 | 41476.0 | OK |
| l2_target_sweep | L2 target=40GB | 49.622 | 376.822 | 1951.146 | 1948.157±7.079 | 38788.0 | OK |
| l2_target_sweep | L2 target=44GB | 49.622 | 376.822 | 1515.691 | 1516.149±2.685 | 38788.0 | OK |
