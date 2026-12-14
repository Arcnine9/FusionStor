# BERT 异步迁移显存阈值分析与优化报告

## 目标

在保留异步迁移性能优势的同时，降低 VMM Reserved，使其尽可能接近全同步的显存水平，并判断问题主要来自迁移过慢、计算过快，还是 allocator 缓存。

## 结论先行

**不是单一原因，而是“计算/迁移时序重叠 + VMM 缓存”共同作用。**

- 异步前向明显快于同步，说明 D2H 能被计算重叠；与此同时，D2H release 与 H2D restore 在不同 tensor 之间重叠，导致实际 allocated 增大。
- D2H 完成屏障有收益，说明部分卸载在恢复前确实尚未完成；但长测收益有限，不能解释全部问题。
- VMM 的物理 chunk 会在批次间保留，Reserved 随异步恢复缓慢累积。只调整迁移并发无法达到同步下限，必须同时控制缓存回收。

最终推荐 **L2 target=44GB + D2H 完成屏障 + Reserved=28GB 阈值回收**：

- 稳态耗时 **1515.691ms**，比全同步同配置快 **1.38×**；
- Reserved **38788MiB**，仅比全同步同配置的 36686MiB 高 **2102MiB（约 2.05GiB）**；
- 比未优化异步同配置的 40900MiB 低 **2112MiB**，保留异步加速的同时明显压低显存。

## 1. 同步与异步的实际差异

| 策略 | 模式 | 中位耗时 (ms) | 前向 (ms) | 反向 (ms) | 最大 Allocated (MiB) | 最大 Reserved (MiB) |
|---|---|---:|---:|---:|---:|---:|
| L1 UNLIMITED | 全同步 | 2542.316 | 1083.940 | 1453.910 | 25329.1 | 26196 |
| L1 UNLIMITED | 全异步 | 1700.918 | 259.690 | 1440.230 | 42225.1 | 43032 |
| L2 target=44GB | 全同步 | 2095.410 | 1066.600 | 1028.810 | 35879.1 | 36686 |
| L2 target=44GB | 全异步 | 1288.062 | 468.020 | 818.910 | 40094.6 | 40900 |

L1 的异步前向从 1083.94ms 降至 259.69ms，证明前向计算与卸载重叠很充分；反向仍约 1.44s，恢复和释放/分配重叠是主要问题之一。异步 allocated 与 Reserved 同时增大，因此不能简单归因于 VMM cache。

## 2. 各优化手段的判断与效果

### D2H 完成屏障

在首次 H2D 前等待本批次所有 D2H release 完成，避免不同 tensor 的释放和恢复同时占用显存。屏障累计等待约 13s/20 批次，证明恢复前确实有未完成卸载。

- 短测 L1 曾从 43GB 降至约 33GB，且耗时下降；
- 20 批次后 Reserved 仍为 42454MiB，接近未优化的 43032MiB。

**判断：卸载/恢复重叠真实存在，但不是唯一根因。**

### 恢复并发限制

将计划 H2D 并发限制为 0、4、8，未被允许的计划恢复在消费者 barrier 上按需执行：

- 0 并发显存下降明显，但反向等待最大，耗时约 2.22s；
- 4/8 并发改善有限，且不如 D2H 屏障；
- 全同步预取仍会在长测中累积 Reserved。

**判断：恢复过早是原因之一，但简单限流不是最优解。**

### 强制 empty_cache

每批次调用 `empty_cache` 虽可释放 VMM 空闲 segment，但开销会抵消异步收益；stock allocator 也表现出类似累积，不能通过简单换 allocator 解决。

### Reserved 阈值回收

采用以下策略：

1. 首次 H2D 前完成本批次所有 D2H release；
2. 每个批次结束检查 `memory_reserved`；
3. 只有超过 28GiB 才调用 `empty_cache`，避免每批次固定回收。

该方式将回收成本与显存压力绑定，是本轮最优折中。

## 3. 优化后 L2 目标线

| L2 离线目标 | 优化后耗时 (ms) | 优化后 Reserved (MiB) |
|---|---:|---:|
| 28GB | 2168.859 | 41668 |
| 36GB | 2168.829 | 41476 |
| 40GB | 1951.146 | 38788 |
| **44GB** | **1515.691** | **38788** |

44GB 仍是性能与显存最均衡的目标线。

## 4. 与同步、未优化异步的对比

| 策略 | 全同步耗时/Reserved | 未优化异步耗时/Reserved | 优化异步耗时/Reserved |
|---|---|---|---|
| L0 AscendHook | 2364.183ms / 35736MiB | 1583.199ms / 40900MiB | 1626.575ms / 39172MiB |
| L1 UNLIMITED | 2542.316ms / 26196MiB | 1700.918ms / 43032MiB | 1698.923ms / 40344MiB |
| L2 target=44GB | 2095.410ms / 36686MiB | 1288.062ms / 40900MiB | **1515.691ms / 38788MiB** |

L0 优化后显存降低 1728MiB，耗时仅增加约 2.7%；L1 降低 2688MiB，耗时基本持平；L2 target=44GB 降低 2112MiB，并继续显著快于同步。

## 5. 正确性

所有优化配置均完成 20 批次，无 OOM、NaN 或设备非法地址。与无迁移基线的逐步 loss 最大绝对误差不超过 `1.79e-07`。

## 6. 图表与复现

- `figures/fig1_bert_policy_comparison.pdf/.png`：优化后策略对照。
- `figures/fig2_bert_l2_target_tradeoff.pdf/.png`：优化后 L2 目标线。
- `figures/fig3_bert_step_time_curves.pdf/.png`：逐步耗时。
- `figures/fig4_bert_sync_async_comparison.pdf/.png`：全同步与优化异步对比。

```bash
source /home/user8/Ascend/ascend-toolkit/set_env.sh
/usr/bin/python tests/run_bert_study.py \
  --base /home/user8/FusionStor/test_results_large/BertBase_b128_s512_g58_async_cache28 \
  --policies baseline AscendHook UNLIMITED L2 \
  --policy-target 40 --l2-targets 28 36 40 44 \
  --batches 20 --batch-size 128 --device 2 \
  --drain-d2h-before-h2d --reserved-cache-target-gb 28
```

目前仍不能把异步 L1 的 Reserved 降到全同步 L1 的水平；其最低显存方案仍是全同步 L1。异步 L2 target=44GB 则已接近同步 L2 的显存，同时保留明显速度优势。
