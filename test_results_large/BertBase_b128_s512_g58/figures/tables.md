# BERT migration experiment tables

| Experiment | Policy | Offline peak (GiB) | Stall (ms) | Median (ms) | Mean±std (ms) | Reserved (MiB) | Status |
|---|---|---:|---:|---:|---:|---:|---|
| policy_comparison | Baseline (no swap) | -- | -- | 866.832 | 867.119±1.383 | 42264.0 | OK |
| policy_comparison | L0 AscendHook | 49.622 | 0.000 | 2364.183 | 2365.999±8.822 | 35736.0 | OK |
| policy_comparison | L1 Unlimited | 39.872 | 0.000 | 2542.316 | 2535.248±26.937 | 26196.0 | OK |
| policy_comparison | L2 Adaptive (40GB) | 49.622 | 376.832 | 2455.264 | 2467.538±19.817 | 36302.0 | OK |
| l2_target_sweep | L2 target=28GB | 49.622 | 344.312 | 2789.454 | 2787.063±28.386 | 37534.0 | OK |
| l2_target_sweep | L2 target=32GB | 49.622 | 344.312 | 2742.659 | 2739.804±26.795 | 37534.0 | OK |
| l2_target_sweep | L2 target=36GB | 49.622 | 344.312 | 2786.507 | 2785.655±26.596 | 37534.0 | OK |
| l2_target_sweep | L2 target=40GB | 49.622 | 376.832 | 2455.264 | 2467.538±19.817 | 36302.0 | OK |
| l2_target_sweep | L2 target=44GB | 49.622 | 376.832 | 2095.410 | 2100.772±9.205 | 36686.0 | OK |
