# BERT L2 target / 同步等待预算敏感性实验

## 结论

- **最快且最优折中（17.5GB/s 标称链路网格）**：`target=44GB, wait=5%`，稳态中位耗时 **1164.031ms**，峰值 Reserved **37828MiB**。其迁移计划与 `wait=0%` 完全相同，二者应视为同一方案的重复运行，耗时范围为 1164.031–1205.025ms。
- **标称网格最低 Reserved**：`target=44GB, wait=20%`，**1556.408ms / 37636MiB**。
- **实测带宽重新生成计划后**：性能候选 `target=44GB, wait=0%` 达到 **1209.837ms / 37444MiB**，是本次全部运行中的最低 Reserved；但离线最低显存候选 `target=28GB, wait=50%` 实际为 **2712.965ms / 41668MiB**，显存反而很高。
- 因此，**不能仅靠离线指标保证选出在线最优参数**。可以用硬件实测带宽生成候选，并用“等待估计 + 迁移量”筛选性能锚点，但最终 target/wait 选择仍需少量在线校准。

## 实验设置

- BERT-base：12 层、hidden=768、12 heads、intermediate=3072；batch=128、seq_len=512。
- Ascend 910B3 device 2，VMM allocator，58GB 硬帽（`memory_fraction=0.90625`）。
- Q/K/V + FFN 安全候选，D2H drain，首次 H2D 前完成 D2H release，Reserved 超过 28GiB 才执行 cache 回收。
- 每组 20 批次，前 3 批次预热；表中耗时为后续批次中位数，Reserved/allocated 为全部 20 批次峰值。
- 标称网格使用 `CPU_PCIe_bandwidth_GBps=17.5`、`system_latency_us=45`。
- 无迁移基线为 **867.881ms / 42264MiB**。最快 L2 相对基线耗时为 1.341×，Reserved 降低 10.50%。

## 完整参数网格

所有 12 组均完成 20 批次，与基线逐步 loss 的最大绝对误差不超过 **2.384185791015625e-07**。

| Target (GB) | Wait | Median (ms) | Reserved (MiB) | Allocated (MiB) | Objective (ms·GiB) | Offline peak (MiB) | Offline stall (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 28 | 0% | 1755.867 | 39748 | 38941.3 | 68156.4 | 50813.2 | 0.000 |
| 28 | 5% | 2077.944 | 40324 | 39517.8 | 81827.2 | 50429.2 | 86.075 |
| 28 | 20% | 2170.193 | 40324 | 39517.8 | 85459.8 | 49277.2 | 346.716 |
| 28 | 50% | 2428.572 | 41476 | 40669.8 | 98366.7 | 46589.2 | 962.350 |
| 36 | 0% | 1726.605 | 38404 | 37596.8 | 64754.4 | 50813.2 | 0.000 |
| 36 | 5% | 2037.603 | 41092 | 40285.3 | 81766.8 | 50429.2 | 86.075 |
| 36 | 20% | 2134.776 | 40324 | 39517.8 | 84065.1 | 49277.2 | 345.505 |
| 36 | 50% | 2465.580 | 40900 | 40093.3 | 98478.7 | 46589.2 | 960.291 |
| 44 | 0% | 1205.025 | 38212 | 37405.3 | 44967.2 | 50813.2 | 0.000 |
| 44 | 5% | **1164.031** | 37828 | 37021.3 | **43000.9** | 50813.2 | 0.000 |
| 44 | 20% | 1556.408 | **37636** | 36829.3 | 57204.1 | 50813.2 | 376.834 |
| 44 | 50% | 1570.960 | 38980 | 38173.3 | 59800.8 | 50813.2 | 479.738 |

![L2 参数敏感性热力图](figures/fig1_l2_sensitivity_heatmap.png)

![L2 在线性能与显存折中](figures/fig2_l2_pareto.png)

## 参数敏感性分析

### target

`target` 不是在线 Reserved 硬帽。28GB 目标的在线 Reserved 反而达到 39748–41476MiB，44GB 目标则为 37636–38980MiB。更低的离线目标会选择更多或不同的迁移候选，但异步释放、恢复重叠和 VMM cache 会改变在线峰值，不能把目标值直接当成预期 Reserved。

性能上，44GB 目标明显优于 28/36GB：其零等待计划只迁移 18 个 tensor，而 28/36GB 零等待计划迁移 33 个 tensor。过多迁移即使离线估计 stall 为零，也会增加实际传输和恢复开销。

### extra_wait_budget_ratio

在 28GB 和 36GB 目标下，等待预算从 0 增至 50% 后耗时单调增加；离线 stall 从零增至约 960ms，趋势与在线耗时一致。44GB 的 0%/5% 生成相同零等待计划，因此 5% 不代表实际发生了 5% 同步等待，只是允许调度器使用等待预算。

等待预算增加并未稳定降低在线 Reserved。28GB 的 50% 方案离线峰值最低，但在线 Reserved 是 28GB 组内最高；44GB 的 20% 方案才是标称网格最低 Reserved。

### 相同计划的重复运行

| 相同计划 | 参数组合 | Median 范围 (ms) | Reserved 范围 (MiB) |
|---|---|---:|---:|
| SHA `f14d836c…` | 28/0%、36/0% | 1726.605–1755.867 | 38404–39748 |
| SHA `b2ddc93e…` | 44/0%、44/5% | 1164.031–1205.025 | 37828–38212 |

相同计划仍存在明显在线波动，尤其是 Reserved。选择最佳参数时应比较计划级结果和重复运行范围，不应把几毫秒或单个 VMM segment 的差异解释成参数本身的确定收益。

## 离线预测与在线一致性

对成功结果按迁移计划 SHA-256 去重后：

- 离线 stall / 在线 median 的 Spearman 相关系数为 **0.5427**，只有中等一致性；
- 离线 peak / 在线 Reserved 的 Spearman 相关系数为 **-0.8438**，呈明显反向关系；
- 只取最小离线 stall 会因多个零等待计划并列而选中 28/0%，并不是在线最优；
- 加入迁移量作为并列次级指标后，离线性能候选为 44/0%，与在线最快 44/5% **计划一致**；
- 离线显存候选为 36/50%（实测 2465.580ms/40900MiB），与在线最低 Reserved 不一致。

因此，离线 stall 更适合做性能候选的粗筛，离线 peak 不能直接用于在线 Reserved 排名。

## 实测硬件带宽验证

使用 `tests/npu_cpu_link_benchmark.py` 对 256MiB pinned 数据各做 5 次预热、20 次测量：

| 方向 | Median (ms) | Bandwidth (GB/s) |
|---|---:|---:|
| D2H | 13.798 | 19.455 |
| H2D | 12.479 | 21.511 |

调度器使用较慢方向的 **19.454551GB/s**，比标称 17.5GB/s 高 11.17%。用该带宽重新生成全部 12 组离线计划后，**12 组计划全部发生变化**，说明硬件参数确实会改变调度结果，不能只修改报告中的带宽数字。

随后在线验证两个离线候选：

| 实测带宽离线候选 | 角色 | Median (ms) | Reserved (MiB) | Allocated (MiB) | loss 最大误差 |
|---|---|---:|---:|---:|---:|
| 44/0% | 性能候选 | **1209.837** | **37444** | 36637.3 | 1.788e-07 |
| 28/50% | 显存候选 | 2712.965 | 41668 | 40861.8 | 1.788e-07 |

实测带宽方案进一步降低了 Reserved，但仍不是全网格最快方案。这再次说明：硬件感知离线分析可以给出强候选，却不能替代在线锚点校准。

结构化数据见 `hardware_validation.json`，原始结果位于 `hardware_19p454/`。

## 推荐选参流程

1. 用大张量 pinned D2H/H2D 实测链路带宽，将较慢方向填入 `CPU_PCIe_bandwidth_GBps`，并设置实际 `system_latency_us`。
2. 联合扫描 target 和 wait，不按单一参数独立调优；按迁移计划 SHA-256 去重。
3. 以“离线 stall 较小、并列时迁移量较小”选择性能锚点，以离线低 peak 选择显存锚点，再选少量折中候选。
4. 对这些锚点运行少量在线批次，校准实际 stall、Reserved 和 VMM cache 行为；相同计划按重复运行范围评估。
5. 最终配置至少运行 20 批次，检查 loss、OOM、NaN，并以稳态 median 和全运行 peak Reserved 做结论。

## VMM 连续运行注意事项

首轮无冷却的连续 VMM 进程实验多次出现 `PhyBlock Construct Failed`，部分运行只留下不完整 JSONL。相同历史计划单独复跑成功；加入每次运行前 30 秒冷却后，12 组均在第一次重试即完成。该现象与 VMM 进程连续退出/启动时的资源回收时序有关，不能把这些瞬态失败当成对应 L2 参数的确定 OOM。

所有首轮错误、部分 JSONL 和日志均以时间戳备份保留在 `online/`，没有删除或用于美化结果。正式表格只使用最终完整完成的 20 批次主 JSONL。

## 复现与产物

```bash
cd /home/user8/FusionStor/OnlineTrainer

/usr/bin/python tests/npu_cpu_link_benchmark.py \
  --device 2 --size-mb 256 \
  --output ../test_results_large/BertBase_b128_s512_g58_l2_sensitivity/npu_cpu_link.json

/usr/bin/python tests/bert_l2_sensitivity.py run \
  --base ../test_results_large/BertBase_b128_s512_g58_l2_sensitivity \
  --targets 28 36 44 --wait-ratios 0 0.05 0.2 0.5 \
  --cpu-bandwidth-gbps 17.5 --system-latency-us 45 \
  --batches 20 --device 2 --retries 3 --cooldown-seconds 30

/usr/bin/python tests/bert_l2_sensitivity.py plot \
  --base ../test_results_large/BertBase_b128_s512_g58_l2_sensitivity \
  --targets 28 36 44 --wait-ratios 0 0.05 0.2 0.5 --batches 20
```

- `figures/summary.json`：最优项、去重相关性、离线候选和重复计划波动；
- `figures/sensitivity_results.csv`、`tables.md`：完整网格；
- `figures/fig1_l2_sensitivity_heatmap.{pdf,png}`：耗时与 Reserved 热力图；
- `figures/fig2_l2_pareto.{pdf,png}`：在线性能/显存散点图；
- `hardware_validation.json`、`hardware_19p454/`：实测带宽离线重建与在线验证；
- `online/*.jsonl`：正式逐步数据，时间戳文件为首轮失败备份。
