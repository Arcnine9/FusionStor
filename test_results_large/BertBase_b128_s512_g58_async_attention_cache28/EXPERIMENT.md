# BERT 显存不足分析与 Q/K/V 扩展优化报告

## 问题定位

此前 BERT 迁移主要局限在 FFN 输出，显存降低不明显。对无迁移训练逐模块采样后，峰值出现在最后一层 `output.LayerNorm` 前向末端，约 40.7GiB，说明峰值由多层保存的激活共同形成，而不是某一个 FFN tensor 单独造成。

原方案存在三个限制：

1. **候选范围不足**：仅迁移 FFN，无法覆盖 attention 的 Q/K/V 激活。
2. **释放与恢复重叠**：异步 allocated 和 Reserved 同时升高，不能简单归因于 VMM cache。
3. **VMM 缓存累积**：即使候选和 barrier 正确，空闲物理 chunk 仍会在批次间保留。

## 优化内容

### 1. 将 Q/K/V 纳入迁移

Q/K/V 输出会经过 reshape/transpose，并被函数式 SDPA 消费，不能直接在生产模块后释放。新增 `harden_bert_migration_plan()`：

- D2H 延后到 `attention.output.dense` 前向完成后，确保 SDPA 已结束；
- H2D 的 barrier 放在 `attention.output.dense` 反向之前一个 hook，确保 SDPA backward 前已经恢复；
- `attention.output.dense` 本身仍不迁移，因为残差 Add 不在模块 hook 生命周期内。

这避免了此前的 `ViewShape overlap` 和错误数据恢复。

### 2. 修正视图与 storage 的归并

Q/K/V 的 reshape/view 会使原 tensor 对象销毁，但 storage 仍被视图使用。采样器现在为一个 storage 保存多个弱引用，只要仍有任意视图存活，就沿用同一 tensor ID；所有视图失效后才允许 allocator 地址复用生成新 ID。

### 3. D2H 完成屏障与 Reserved 阈值回收

首次 H2D 前完成本批次所有 D2H release，避免释放和恢复跨 tensor 重叠；批次末只在 Reserved 超过 28GiB 时调用 `empty_cache`，避免每批固定回收抵消异步收益。

## 实验结果

设置与此前一致：BERT-base、batch=128、seq_len=512、20 批次、58GB 硬帽、VMM，前 3 批次预热。

| 策略 | 全同步耗时/Reserved | FFN 异步耗时/Reserved | Q/K/V 异步耗时/Reserved | Q/K/V + 屏障/cache28 |
|---|---|---|---|---|
| L0 AscendHook | 2364.183ms / 35736MiB | 1583.199ms / 40900MiB | 1085.974ms / 41668MiB | **1213.432ms / 38788MiB** |
| L1 UNLIMITED | 2542.316ms / 26196MiB | 1700.918ms / 43032MiB | 1690.274ms / 42072MiB | **1649.935ms / 37444MiB** |
| L2 target=44GB | 2095.410ms / 36686MiB | 1288.062ms / 40900MiB | 1554.992ms / 41668MiB | **1553.403ms / 38212MiB** |
| 无迁移 | 约 868ms / 42264MiB | 同左 | 同左 | 同左 |

### L0：当前最优综合方案

- 相比原 FFN 异步快约 23%；
- 相比全同步快约 1.95×；
- Reserved 比原 FFN 异步低 2112MiB，比 Q/K/V 未回收方案低 2880MiB；
- 比无迁移基线低 3476MiB。

### L1：显存显著下降

- Reserved 从原 FFN 异步的 43032MiB 降至 37444MiB，降低 5588MiB；
- 比 Q/K/V 未回收方案再低 4628MiB；
- 耗时还从 1700.918ms 小幅降至 1649.935ms；
- 但全同步 L1 的 26196MiB 仍是最大显存压缩结果。

### L2 target=44GB：性能与显存最均衡

- 相比全同步快约 1.35×；
- Reserved 仅比全同步同配置高 1526MiB；
- 相比原 FFN 异步降低 2688MiB，耗时仅增加约 20%，仍显著快于全同步。

## 数值正确性

所有最终配置均完成 20 批次，无 OOM、NaN 或设备非法地址。与无迁移基线的逐步 loss 最大绝对误差不超过 `2.39e-07`。Q/K/V 全同步和正确 barrier 下的异步结果均与基线一致，未通过排除失败批次获得结论。

## 结论

显存不明显并不表示迁移机制无效，而是原候选没有覆盖足够多的激活，并且异步释放/恢复和 VMM 缓存抵消了收益。通过 Q/K/V 安全生命周期、视图归并、D2H 完成屏障和 Reserved 阈值回收，可以在保持吞吐的同时获得明显显存下降。

当前建议：

- **综合首选 L0**：1213.432ms / 38788MiB；
- **L2 折中**：1553.403ms / 38212MiB；
- **追求最低显存**：继续使用全同步 L1，而不是异步 L1。

图表位于 `figures/`，汇总对比图位于 `docs/exploration/assets/summary/`。
