# BERT migration experiment tables

| Experiment | Policy | Offline peak (GiB) | Stall (ms) | Median (ms) | Mean±std (ms) | Reserved (MiB) | Status |
|---|---|---:|---:|---:|---:|---:|---|
| policy_comparison | Baseline (no swap) | -- | -- | 867.505 | 867.935±1.191 | 42264.0 | OK |
| policy_comparison | L0 AscendHook | 49.622 | 0.000 | 1583.199 | 1584.212±4.808 | 40900.0 | OK |
| policy_comparison | L1 Unlimited | 39.872 | 0.000 | 1700.918 | 1699.556±4.653 | 43032.0 | OK |
| policy_comparison | L2 Adaptive (44GB) | 49.622 | 248.264 | 1288.062 | 1288.201±1.043 | 40900.0 | OK |
| l2_target_sweep | L2 target=28GB | 48.310 | 308.957 | 2011.698 | 2016.434±15.151 | 43780.0 | OK |
| l2_target_sweep | L2 target=32GB | 48.310 | 308.957 | 2003.531 | 2161.793±429.387 | 43588.0 | OK |
| l2_target_sweep | L2 target=36GB | 48.310 | 308.957 | 1794.631 | 1830.851±87.230 | 43204.0 | OK |
| l2_target_sweep | L2 target=40GB | 49.622 | 339.993 | 1957.111 | 1955.255±4.445 | 41668.0 | OK |
| l2_target_sweep | L2 target=44GB | 49.622 | 248.264 | 1288.062 | 1288.201±1.043 | 40900.0 | OK |
