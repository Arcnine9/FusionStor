# FusionStor：L2、自适应生命周期与 Transformer 迁移研究报告

> 覆盖范围：从 L2 自适应策略加入开始，到 TeraIO 风格语义协议、运行时同步修复、BERT 同步/异步迁移及 VMM 显存阈值优化。
>
> 证据口径：文中数字来自仓库内已验证 JSONL 和离线报告；静态代码事实与实测结果分开陈述。训练时间单位统一为 ms，Reserved 在表格中使用 MiB，部分图使用 GiB。除特别说明外，BERT 每组为 20 批次、前 3 批次预热、batch=128、seq_len=512、Ascend 910B3、58GB 硬帽、VMM。

## 一页结论与决策表

| 方向 | 已完成工作 | 实测结论 | 当前决策 | 下一步最小工作 |
|---|---|---|---|---|
| L2 自适应迁移 | 零等待优先、收益/等待比、动态预算、目标线扫描 | Inception 上最优迁移为 L2 target=56GB：1104.53ms/55080MiB；L1 显存最低但最慢 | 继续 | 在一个无迁移 OOM 的更大 batch 上验证可运行性 |
| TeraIO 风格协议 | `semantics.in`、producer、barrier、InMigrationInfo | 已接入完整 BERT 离线/在线流程；尚无独立协议消融实验 | 继续，但不单独宣称协议性能收益 | 用同一模型比较 AST 与 semantics 的计划一致性 |
| Transformer 全同步适配 | 通用采样、FFN 候选、安全释放 | 同步 L1 最低 26196MiB，显存降低 38.04% | 继续 | 先扩展函数式依赖，再扩大 attention 候选 |
| Transformer 异步性能 | 异步 D2H/H2D、逐 tensor 同步 | 异步 L2 target=44GB 达 1288.062ms，比同配置同步快 1.63× | 继续 | 保持同一计划做 100 批次稳定性验证 |
| 异步显存阈值优化 | Q/K/V 安全迁移、D2H 屏障、Reserved=28GiB 阈值回收 | L0 为 1213.432ms/38788MiB；L2 target=44GB 为 1553.403ms/38212MiB，仅比同步同配置高 1526MiB | 继续 | 记录 VMM 首个额外常驻 segment 的来源 |
| L2 参数敏感性与硬件选参 | 3 个 target × 4 个等待预算、计划去重、实测带宽重建 | 标称网格最快 1164.031ms/37828MiB；实测带宽方案 1209.837ms/37444MiB；离线 peak/在线 Reserved 为负相关 | 采用“离线候选 + 在线锚点” | 在更多模型上验证候选迁移规则 |

**总判断：** L2 已体现出候选选择和等待预算的价值；TeraIO 的协议设计提高了模型通用性；Transformer 上同时获得了最低同步显存和较快异步方案。无迁移仍是最快基线，迁移的目标是降低显存压力或使更大负载可运行，而不是无条件提速。

---

## 1. L2 自适应迁移与 Inception 实验

### 1.1 方向是什么

L2 位于两个极端之间：

- **L0 AscendHook**：只选择能被计算完全覆盖的迁移，优先避免等待；
- **L1 UNLIMITED**：尽量迁移更多向量，用更多传输和等待换取显存；
- **L2 Adaptive**：在目标显存阈值下，使用有限同步等待预算选择候选。

候选来自向量生命周期中的非活跃区间。每次提交迁移后，调度器重新计算当前显存曲线、链路排队和剩余预算。零等待候选优先；有等待候选按超阈值显存面积与等待时间之比排序。

```text
stall_i = d2h_stall_i + h2d_stall_i
score_i = pressure_area_i / (stall_i + 1us)
budget_us = extra_wait_budget_ratio × 整次迭代计算时间_us
```

实现与完整公式见 [L2_ADAPTIVE.md](../../OfflineReducer/docs/L2_ADAPTIVE.md)。

### 1.2 预期效果

待验证假设是：L2 能在不明显牺牲性能的情况下获得比 L0 更低的显存，并避免 L1 的无差别迁移开销。成立条件是生命周期和采样时间足够准确、候选确实处于非活跃区间，且在线 barrier 能执行离线计划。

### 1.3 实验结果

**InceptionV3，batch=512、299×299、58GB 上限，VMM、单 epoch。**

![Inception L0/L1/L2 对照](../../test_results_large/InceptionV3_b512_h299_g58/figures/fig1_policy_comparison.png)

图中基线为无迁移，左图是稳态中位训练时间，右图是峰值 Reserved。关键数据：

| 策略 | 中位耗时 (ms) | 峰值 Reserved (MiB) |
|---|---:|---:|
| 无迁移 | 1078.095 | 53608 |
| L0 AscendHook | 1181.657 | 54790 |
| L1 UNLIMITED | 1794.260 | 46912 |
| L2 target=54GB、20% wait | 1284.082 | 48134 |
| **L2 target=56GB、20% wait** | **1104.533** | 55080 |

![L2 目标线扫描](../../test_results_large/InceptionV3_b512_h299_g58/figures/fig2_l2_target_tradeoff.png)

目标线结果为：52GB=1222.512ms/54056MiB，54GB=1284.082ms/48134MiB，56GB=1104.533ms/55080MiB；58GB 直接生成的计划出现 OOM，说明离线可行不等于在线可行。

![L2 等待预算扫描](../../test_results_large/InceptionV3_b512_h299_g58/figures/fig3_wait_budget_tradeoff.png)

54GB 目标下，0%/5%/20%/50% 等待预算分别为 1189.842/1206.324/1284.082/1280.250ms，Reserved 分别为 50438/51994/48134/54518MiB。

### 1.4 结果反映的问题与分析

- L2 target=56GB 优于 L0 和其他 L2 目标线，支持“自适应候选选择有价值”这一判断。
- L1 的显存最低，但耗时最高，符合最大迁移覆盖的代价。
- L0 的 Reserved 高于该次无迁移基线，说明迁移系统的 allocator/cache 行为不能只用理论生命周期字节数解释。
- 目标线和等待预算不呈简单单调关系，候选集合、恢复位置和测量波动共同影响结果。
- 58GB 目标 OOM 是明确的计划可行性失败，不能纳入成功方案比较。

### 1.5 当前决策

**继续。** 当前证据覆盖的是“已有显存可容纳基线时的显存/性能折中”。下一步最小实验是在无迁移会 OOM 的更大 batch 上运行同一 L2 流程，验证迁移能否使训练可运行。

---

## 2. 从 TeraIO 学习并改造生命周期与迁移协议

### 2.1 方向是什么

原有离线流程依赖模型专用 AST，运行时又需要把离线 tensor ID、hook 和实际 storage 对应起来。这里借鉴的是 TeraIO 的协议和状态管理思想，而不是直接移植 CUDA/cuFile：

- `semantics.in`：记录 tensor 大小、实际使用 kernel、kernel 时间、全局 ID 和 loss 边界；
- `migration_plan.txt`：记录 launch hook、目标位置和 `barrier_end_time`；
- `InMigrationInfo`：按映射后的 tensor ID 记录目标、deadline、event/future 和活动状态；
- on-demand fallback：计划缺失时恢复，不能静默读取空 storage。

实现见 [SEMANTICS_AND_MIGRATION_PLAN.md](../../OfflineReducer/docs/SEMANTICS_AND_MIGRATION_PLAN.md)。

### 2.2 预期效果

待验证目标是提高模型通用性、降低模型专用解析成本，并让运行时能明确判断“迁移是否完成”，而不是仅靠 hook 顺序猜测。

### 2.3 当前证据

- `semantics_input_file` 已接入 OfflineReducer，复用原有 L0/L1/L2 调度；
- 每个 rank、iteration、microbatch 独立输出；
- `flag=1` 才参与实际生命周期；
- 全局向量可形成跨迭代 looped interval；
- BERT 的完整采样、离线和在线训练已使用该协议。

**为什么本节没有独立协议性能图：** 当前实验没有设置“同模型、同计划，仅切换协议实现”的对照，不能从端到端加速比反推协议本身带来性能收益。

### 2.4 分析与边界

协议使生命周期和在线执行接口更清晰，但模块 hook 仍不等价于完整算子依赖。保守的反向关联能延长生命周期，却不自动提供函数式消费者的精确位置。跨迭代区间也能被离线表达，但在线不安全时仍会拒绝迁移。

### 2.5 当前决策

**继续协议复用，不做性能宣称。** 下一步最小工作是用同一个模型分别走 AST 和 semantics 入口，比较 tensor 数、生灭位置和最终迁移计划是否一致。

---

## 3. Transformer/BERT 训练适配与全同步结果

### 3.1 方向是什么

该方向把统一协议应用到真实 Transformer 训练。完成的工作包括：

- 通用 leaf-module 整模型前反向采样；
- NPU Event 延迟到整步后统一同步；
- tensor 弱引用和独立 size 记录，避免采样器强引用抬高峰值；
- 反向保守关联前向输入/输出；
- producer 元数据，限制真实模块输出进入迁移；
- BERT FFN 安全候选白名单；
- backward-pre 恢复等待和事件完成后的末次释放。

### 3.2 预期效果

待验证目标是让 BERT 迁移在不改变训练语义的前提下降低 Reserved。只有候选生命周期正确、同步边界正确，显存收益才有意义。

### 3.3 实验结果

![BERT 全同步策略对照](../../test_results_large/BertBase_b128_s512_g58/figures/fig1_bert_policy_comparison.png)

| 策略 | 同步耗时 (ms) | 峰值 Reserved (MiB) | Reserved 降低 |
|---|---:|---:|---:|
| 无迁移 | 866.832 | 42264 | -- |
| L0 AscendHook | 2364.183 | 35736 | 15.45% |
| L1 UNLIMITED | 2542.316 | 26196 | **38.04%** |
| L2 target=40GB | 2455.264 | 36302 | 14.13% |
| L2 target=44GB | 2095.410 | 36686 | 13.20% |

![BERT 全同步 L2 目标线](../../test_results_large/BertBase_b128_s512_g58/figures/fig2_bert_l2_target_tradeoff.png)

### 3.4 结果反映的问题与分析

同步 L1 的 Reserved 比基线减少 16068MiB，说明 FFN 大激活确实有显著迁移价值。L2 target=44GB 在同步策略中最快，说明 L2 在 BERT 上也能改善折中。

但所有迁移都比无迁移慢，且同步开销较大。候选限制只覆盖 FFN，因此不能把结果外推为“所有 Transformer 激活都可迁移”。离线显存估计明显高于在线 Reserved，最终以在线 JSONL 为准。

### 3.5 当前决策

**继续，但保留 FFN 白名单。** 下一步最小工作是给一个小型 attention 模型补充 SDPA/Add/view 的函数式依赖，先验证正确性，再考虑扩大迁移范围。

---

## 4. 异步迁移性能优化

### 4.1 方向是什么

该方向保留同一批安全候选和离线计划，将 D2H/H2D 与计算重叠，目标是减少全同步路径中的等待，同时保持数值一致。

### 4.2 预期效果

若迁移开销主要来自串行等待，异步路径应比全同步更快；若出现 NaN、非法地址或 loss 分歧，则说明同步点或生命周期仍不完整，不能把速度提升视为有效结果。

### 4.3 实验结果

![BERT 异步策略对照](../../test_results_large/BertBase_b128_s512_g58_async/figures/fig1_bert_policy_comparison.png)

| 策略 | 同步耗时 (ms) | 异步耗时 (ms) | 同步/异步加速比 | 异步 Reserved (MiB) |
|---|---:|---:|---:|---:|
| L0 AscendHook | 2364.183 | 1583.199 | 1.49× | 40900 |
| L1 UNLIMITED | 2542.316 | 1700.918 | 1.49× | 43032 |
| **L2 target=44GB** | 2095.410 | **1288.062** | **1.63×** | 40900 |

![同步与异步耗时对比](../../test_results_large/BertBase_b128_s512_g58_async/figures/fig4_bert_sync_async_comparison.png)

![异步 L2 目标线](../../test_results_large/BertBase_b128_s512_g58_async/figures/fig2_bert_l2_target_tradeoff.png)

### 4.4 结果反映的问题与分析

异步 L2 target=44GB 是全部迁移配置中最快的方案，说明异步重叠确实降低了迁移开销。无迁移仍约 0.87s，所以结论不是“迁移超过无迁移性能”，而是“迁移开销明显下降”。

异步 L1 的 Reserved 为 43032MiB，比基线高 768MiB。这说明速度与显存并不同时免费改善，需要单独处理 VMM 缓存和分配重叠。

### 4.5 当前决策

**继续异步 L2。** 下一步最小实验是用同一 L2 target=44GB 计划运行 100 批次，确认性能和 Reserved 是否长期稳定。

---

## 5. 异步显存阈值问题与优化

### 5.1 方向是什么

目标是利用异步速度，同时尽量逼近同步显存下限，并判断问题来自迁移过慢、计算过快还是 allocator 缓存。

### 5.2 预期效果

若主要是卸载慢，完成 D2H 后应显著降低显存；若主要是恢复过早，限制 H2D 并发应有效；若主要是缓存，阈值触发回收应比每批强制回收更有性价比。

### 5.3 实验结果

![异步显存优化对照](assets/summary/fig05_async_memory_optimization.png)

三种模式的直接对比：

| 策略 | 全同步耗时/Reserved | FFN 异步耗时/Reserved | Q/K/V + 屏障/cache28 耗时/Reserved |
|---|---|---|---|
| L0 AscendHook | 2364.183ms / 35736MiB | 1583.199ms / 40900MiB | **1213.432ms / 38788MiB** |
| L1 UNLIMITED | 2542.316ms / 26196MiB | 1700.918ms / 43032MiB | **1649.935ms / 37444MiB** |
| L2 target=44GB | 2095.410ms / 36686MiB | 1288.062ms / 40900MiB | **1553.403ms / 38212MiB** |

最终采用“Q/K/V 安全生命周期 + 首次 H2D 前完成所有 D2H release + Reserved 超过 28GiB 才调用 `empty_cache`”。Q/K/V 的 D2H 延后到 attention.output.dense 前向完成后，H2D barrier 位于该模块反向之前一个 hook；attention.output.dense 自身仍不迁移。

![L1 Reserved 逐批次增长](assets/summary/fig06_l1_reserved_growth.png)

图中虚线 28GiB 是**配置回收阈值**，不是实测目标。绿色曲线的回落表明阈值回收确实生效，但 Reserved 仍会缓慢累积，不能声称完全达到同步 L1 下限。

### 5.4 结果反映的问题与分析

**结论是多种因素共同作用，而不是二选一：**

1. 异步前向明显更快，D2H 能被计算重叠；但释放和恢复在不同 tensor 上重叠，allocated 也会升高。
2. D2H 屏障短测有效，长测不足，说明卸载/恢复重叠存在但不是唯一根因。
3. 恢复并发 0/4/8 的实验不优于 D2H 屏障，简单限流不是最优解。
4. VMM 物理 chunk 保留使 Reserved 继续增长；阈值回收能抑制增长，每批全量回收又会牺牲异步性能。
5. stock allocator 也观察到类似问题，不能仅通过换 allocator 宣称解决。

L0 的优化结果为 1213.432ms/38788MiB，是当前综合首选；L2 target=44GB 为 1553.403ms/38212MiB，仅比全同步同配置高 1526MiB，是另一良好折中。

### 5.5 当前决策

**综合首选优化后的异步 L0；L2 target=44GB 作为备选折中，全同步 L1 保留为最低显存方案。** 下一步最小工作是记录首个额外常驻 VMM segment 的分配来源，而不是继续盲扫参数。

---

## 6. 正确性、失败点与证据边界

### 6.1 已修复的问题

- **L0 tensor379 NaN**：预取方向错误，修复 backward clamp 和 FWD 复用；
- **末次释放过早**：消费者事件完成后才能由 host resize；
- **恢复等待过晚**：等待前移到消费者 backward-pre；
- **不安全 Transformer 候选**：producer 过滤和 FFN 白名单避免 FlashAttention/Add 的非法地址；
- **采样器放大显存**：tensor 强引用改为弱引用并单独记录 size。

### 6.2 数值证据

![BERT 数值一致性](assets/summary/fig07_bert_loss_consistency.png)

该图是 20 批次内每个策略相对同目录无迁移基线的最大 `|loss - baseline|`，没有额外容差线。同步最大误差不超过 2.99e-07，异步不超过 2.39e-07，优化异步不超过 1.79e-07。

**证据限制：** 端到端 loss 一致只支持当前模型、输入和训练配置下的数值一致性，不能据此证明每个中间 tensor 均正确，也不能外推到其他模型。

### 6.3 尚未覆盖的范围

- 大规模结果以单 epoch 为主，VMM 第二 epoch 的 `aclrtUnmapMem` 已知问题不在本轮修复范围；
- 多 rank 当前只有 rank-local 语义和执行，不包含 ZeRO/FSDP；
- Transformer 候选目前覆盖 FFN 和 Q/K/V，attention.output.dense 与更广泛的函数式中间激活仍未覆盖；
- 离线时间和显存模型与真实执行仍有差异；
- 飞书导入未实际验证；本报告提供 Markdown 和单文件 HTML。

### 6.4 当前决策

**继续以真实训练验证为准。** 任何扩大候选或异步修改都必须重新检查 loss、OOM 和非法地址，不能只比较传输字节数。

---

## 7. 综合优先级与证据索引

1. **P0：长期稳定性**——异步 L2 target=44GB + drain + cache28 跑 100 批次。
2. **P1：真正显存收益场景**——在无迁移 OOM 的更大 batch/序列长度上验证可运行性。
3. **P1：VMM 归因**——记录首个额外常驻 segment，判断来自恢复重叠还是缓存保留。
4. **P2：模型通用性**——补齐函数式依赖，并做 AST 与 semantics 的计划一致性验证。

### 代码与分报告

- [L2 算法说明](../../OfflineReducer/docs/L2_ADAPTIVE.md)
- [语义与迁移协议](../../OfflineReducer/docs/SEMANTICS_AND_MIGRATION_PLAN.md)
- [L2/Transformer 技术报告](../L2_AND_TRANSFORMER_REPORT.md)
- [BERT 全同步实验](../../test_results_large/BertBase_b128_s512_g58/EXPERIMENT.md)
- [BERT 异步实验](../../test_results_large/BertBase_b128_s512_g58_async/EXPERIMENT.md)
- [BERT 异步显存优化实验](../../test_results_large/BertBase_b128_s512_g58_async_attention_cache28/EXPERIMENT.md)

### 原始数据与图片

- Inception：`test_results_large/InceptionV3_b512_h299_g58/`
- BERT 同步：`test_results_large/BertBase_b128_s512_g58/`
- BERT 异步：`test_results_large/BertBase_b128_s512_g58_async/`
- BERT 异步优化：`test_results_large/BertBase_b128_s512_g58_async_attention_cache28/`
- 新增汇总图：`docs/exploration/assets/summary/`
- 绘图脚本：`tools/plot_fusionstor_report.py`
- HTML 导出：`tools/export_fusionstor_report.py`


---

## 8. L2 target / 等待预算敏感性与硬件选参

### 8.1 方向与证据

为回答 L2 的 `GPU_memory_size_GB` 和 `extra_wait_budget_ratio` 如何共同影响在线效果，新增 3×4 参数网格。实验沿用 BERT-base、Q/K/V 安全计划、D2H drain、Reserved=28GiB 阈值回收、VMM 和 58GB 硬帽；每组完成 20 批次，前 3 批次预热，逐步 loss 最大误差为 2.39e-07。

| 方案 | Median (ms) | Reserved (MiB) | 证据定位 |
|---|---:|---:|---|
| 标称 17.5GB/s，44GB/5% | **1164.031** | 37828 | 全网格最快、最优折中 |
| 标称 17.5GB/s，44GB/20% | 1556.408 | 37636 | 标称网格最低 Reserved |
| 实测带宽，44GB/0% | 1209.837 | **37444** | 全部运行最低 Reserved |
| 实测带宽，28GB/50% | 2712.965 | 41668 | 离线显存候选反例 |

![BERT L2 target/wait 参数敏感性](../../test_results_large/BertBase_b128_s512_g58_l2_sensitivity/figures/fig1_l2_sensitivity_heatmap.png)

![BERT L2 在线 Pareto 视图](../../test_results_large/BertBase_b128_s512_g58_l2_sensitivity/figures/fig2_l2_pareto.png)

### 8.2 结果反映的问题

- target 不是在线 Reserved 硬帽：28GB 目标的 Reserved 高于 44GB 目标，低目标引入的迁移组合和 VMM 行为可能抵消生命周期字节收益。
- 等待预算增大不保证显存下降。28/36GB 下耗时随预算明显增加；44GB 的 0/5% 生成同一零等待计划，因此其差异属于重复运行波动。
- 相同计划的在线结果也不完全确定：28/0% 与 36/0% 的 Reserved 相差 1344MiB；44/0% 与 44/5% 的 median 相差约 41ms。参数比较必须保留计划哈希和重复范围。
- 去重 Spearman 中，离线 stall/在线时间为 0.5427，离线 peak/在线 Reserved 为 -0.8438。离线 peak 不仅数值不准确，排序方向也可能与在线 Reserved 相反。

### 8.3 当前选参决策

实测 256MiB pinned 通路 D2H/H2D 带宽为 19.455/21.511GB/s。按较慢方向 19.454551GB/s 重建离线网格后，12 个计划全部改变，证明硬件参数是实质调度输入。不过，实测带宽的性能候选达到 1209.837ms/37444MiB，显存候选却达到 2712.965ms/41668MiB，说明仍不能纯离线保证在线最优。

当前采用“**硬件实测 → 离线联合网格 → 计划去重 → 性能/显存/折中锚点 → 少量在线校准 → 20 批次验证**”流程。性能候选使用离线 stall，并以迁移量打破零等待并列；显存候选仍必须在线验证。VMM 批量运行默认进程间冷却 30 秒，首轮无冷却的瞬态 `PhyBlock` 失败及不完整数据均保留，不混入正式结果。

完整表格和复现命令见 [L2 参数敏感性实验](../../test_results_large/BertBase_b128_s512_g58_l2_sensitivity/EXPERIMENT.md)，结构化结论见 `figures/summary.json` 和 `hardware_validation.json`。
