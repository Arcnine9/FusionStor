# BERT-base 异步迁移性能与正确性报告

## 实验目的

在既有全同步 BERT 实验基础上，验证异步 NPU↔CPU 迁移是否能够：

1. 保持与无迁移基线一致的训练数值；
2. 降低全同步迁移的等待开销；
3. 分析异步执行对 VMM Reserved 的影响。

## 设置

- BERT-base：12 层、hidden=768、12 heads、intermediate=3072。
- 合成输入：batch=128、seq_len=512、CrossEntropyLoss。
- Ascend 910B3、VMM allocator、58GB 显存硬帽。
- 每组运行 20 批次，前 3 批次预热，统计稳态中位耗时和全批次峰值 Reserved。
- 候选仍为经过正确性验证的 FFN 输出；不在批次末调用 `empty_cache`。
- 异步目录：`test_results_large/BertBase_b128_s512_g58_async/`；同步目录：`test_results_large/BertBase_b128_s512_g58/`。

## 同步与异步主对照

| 策略 | 同步耗时 (ms) | 异步耗时 (ms) | 同步/异步加速比 | 异步 Reserved (MiB) |
|---|---:|---:|---:|---:|
| 无迁移 | 866.832 | 867.505 | 1.00× | 42264 |
| L0 AscendHook | 2364.183 | 1583.199 | **1.49×** | 40900 |
| L1 UNLIMITED | 2542.316 | 1700.918 | **1.49×** | 43032 |
| L2 target=44GB | 2095.410 | 1288.062 | **1.63×** | 40900 |

异步 L2 target=44GB 是全部迁移配置中最快的方案。它相比全同步同配置提速 1.63×，且 Reserved 比无迁移基线低 1364MiB（约 1.33GiB）。

## 异步 L2 目标线扫描

| 目标 | 稳态中位耗时 (ms) | 峰值 Reserved (MiB) |
|---|---:|---:|
| 28GB | 2011.698 | 43780 |
| 32GB | 2003.531 | 43588 |
| 36GB | 1794.631 | 43204 |
| 40GB | 1957.111 | 41668 |
| **44GB** | **1288.062** | 40900 |

所有异步配置均完成 20 批次，未出现 OOM、NaN 或设备非法地址。各配置与异步无迁移基线的逐步 loss 最大绝对误差不超过 `2.39e-07`。

## 结果分析

### 性能

异步 D2H/H2D 与计算重叠显著降低了迁移等待：L0、L1 均比全同步快约 1.49×，L2 target=44GB 快 1.63×。L2 的目标线选择和恢复调度在异步路径上仍然有效，44GB 是本轮最优点。

无迁移仍最快（约 0.87s），因此异步迁移的结论应是“明显降低迁移开销”，而不是“超过不需要迁移时的训练性能”。

### 显存

异步执行不会保留与全同步完全相同的 Reserved 曲线。VMM 会持有已释放的物理 chunk，异步恢复也会形成不同的分配重叠：

- L0 和 L2 target=44GB 的 Reserved 为 40900MiB，仍低于基线 42264MiB；
- L1 的 Reserved 为 43032MiB，比基线高 768MiB，虽然计算更快，但本轮不再具有显存优势；
- 同步 L1 的 26196MiB 仍是全部配置中的最低显存结果。

因此，异步模式更适合优先追求性能，同步模式更适合追求最大显存压缩。每批次强制 `empty_cache` 不是默认选择，因为其回收开销会抵消异步收益。

### 正确性

最终数据只使用已验证的 FFN 候选。producer 过滤、消费者 backward-pre 等待以及消费者事件完成后的 release 共同保证迁移时序。所有正式异步配置的 loss 误差低于浮点累加可接受范围，未通过屏蔽报错或删除失败批次获得结果。

## 图表

- `figures/fig1_bert_policy_comparison.pdf/.png`：异步主策略对照。
- `figures/fig2_bert_l2_target_tradeoff.pdf/.png`：异步 L2 目标线。
- `figures/fig3_bert_step_time_curves.pdf/.png`：异步逐步耗时。
- `figures/fig4_bert_sync_async_comparison.pdf/.png`：同步/异步直接对比。
- `figures/experiment_results.csv`、`tables.md`、`tables.tex`：汇总表。
- `online/*.jsonl`：原始逐步指标，包含同步和 cache 配置字段。

## 后续工作

- 减少 VMM 空闲物理 chunk 的跨批次保留，同时避免每批次全量 `empty_cache`。
- 扩大函数式计算图依赖，逐步覆盖 FFN 之外的注意力激活。
- 在更大 batch/序列长度上评估异步迁移能否使原本 OOM 的训练可运行。
