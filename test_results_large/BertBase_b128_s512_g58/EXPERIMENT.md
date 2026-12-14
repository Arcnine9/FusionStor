# BERT-base 向量迁移实验

## 实验设置

- 模型：HuggingFace BERT-base，12 层、hidden=768、12 heads、intermediate=3072，本地随机初始化。
- 输入：合成 token，`batch_size=128`、`seq_len=512`，二分类 CrossEntropyLoss。
- 硬件与运行时：Ascend 910B3（device 2）、VMM allocator、`memory_fraction=0.90625`（58GB 硬帽）。
- 对照：无迁移、L0 AscendHook、L1 UNLIMITED、L2（28/32/36/40/44GB，等待预算 20%）。
- 每组在线运行 20 批次，去除前 3 批次预热后统计稳态中位数；峰值取全 20 批次最大值。
- 迁移统一使用 `sync_mode=True`、`sync_release=True`，保证数值一致性；这些时间不是异步迁移性能。
- 候选仅限 FFN `intermediate.dense`、`intermediate_act_fn` 和 `output.dense` 输出，避免模块 hook 无法排序的 attention/残差函数式消费者。

## 主对照结果

| 策略 | 稳态中位耗时 (ms) | 峰值 Reserved (MiB) | Reserved 降低 | 相对基线耗时 |
|---|---:|---:|---:|---:|
| 无迁移 | 866.832 | 42264 | -- | 1.00× |
| L0 AscendHook | 2364.183 | 35736 | 15.45% | 2.73× |
| L1 UNLIMITED | 2542.316 | 26196 | 38.04% | 2.93× |
| L2 target=40GB | 2455.264 | 36302 | 14.13% | 2.83× |
| L2 target=44GB | 2095.410 | 36686 | 13.20% | 2.42× |

L1 的显存压缩最大，较基线减少 16068MiB（约 15.69GiB）。L2 target=44GB 是所有 L2 配置中耗时最低的方案；L0 的显存与 L2 target=40/44GB 接近，但 L2 target=44GB 更快。无迁移仍是整体性能最优方案，说明当前全同步迁移的主要收益是显存压缩，而非提速。

## L2 目标线扫描

| 离线目标 | 稳态中位耗时 (ms) | 峰值 Reserved (MiB) |
|---|---:|---:|
| 28GB | 2789.454 | 37534 |
| 32GB | 2742.659 | 37534 |
| 36GB | 2786.507 | 37534 |
| 40GB | 2455.264 | 36302 |
| 44GB | 2095.410 | 36686 |

所有配置均完成 20 批次，无 OOM、NaN 或设备非法地址。所有迁移配置与无迁移基线的逐步 loss 最大绝对误差不超过 `2.99e-07`。

## 图表与数据

- `figures/fig1_bert_policy_comparison.pdf/.png`：L0/L1/L2 主对照。
- `figures/fig2_bert_l2_target_tradeoff.pdf/.png`：L2 目标线扫描。
- `figures/fig3_bert_step_time_curves.pdf/.png`：逐批次耗时曲线。
- `figures/experiment_results.csv`、`tables.md`、`tables.tex`：汇总表。
- `online/*.jsonl`：原始逐步指标。
- `*/event/statistics/mem_estimate.config`：离线估计；其显存峰值高于在线实测，不能直接替代在线 Reserved。

复现命令见 `OnlineTrainer/ReadMe.md` 的“BERT 迁移实验”。
