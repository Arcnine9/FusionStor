# FusionStor L2 自适应迁移与 Transformer 训练适配报告

## 摘要

本阶段工作围绕三个目标展开：一是实现兼顾显存阈值与同步等待开销的 L2 自适应迁移策略；二是借鉴 TeraIO 的生命周期语义和迁移执行协议，降低 FusionStor 对具体模型解析器的依赖；三是将上述能力实际应用到 Transformer 训练，并完成 BERT-base 的离线分析、在线迁移和实验验证。

最终系统形成了以下完整链路：

```text
整模型训练采样
  → 统一 semantics.in 生命周期语义
  → OfflineReducer 生命周期/非活跃区间分析
  → L0/L1/L2 迁移计划
  → HookManager + InMigrationInfo 在线执行
  → 逐步显存、耗时和数值一致性验证
```

BERT-base（batch=128、seq_len=512）实验表明：全同步 L1 的显存压缩幅度最大，峰值 Reserved 从 42264MiB 降至 26196MiB，降低 38.04%。最新异步 L2 参数网格中，target=44GB、wait=5% 的最快方案为 1164.031ms/37828MiB；按实测 19.454551GB/s 带宽重建的 target=44GB、wait=0% 方案为 1209.837ms/37444MiB。所有最终迁移配置均完成 20 批次训练，未出现 NaN 或设备非法地址，与无迁移基线的逐步 loss 最大绝对误差不超过 2.99e-07；早期无冷却 VMM 瞬态失败已单独记录，不计入正式完成配置。

本报告同时覆盖全同步和异步结果：同步模式用于最大显存压缩，异步模式用于降低迁移等待开销。

---

## 1. L2 自适应迁移算法

### 1.1 设计目标

L0（AscendHook）只选择能够被计算完全覆盖的迁移，性能稳定但显存下降有限；L1（UNLIMITED）尽量迁移更多向量，显存收益高，却可能产生大量同步等待。L2 的目标是在给定显存阈值和可接受同步延迟预算时，自动选择收益更高的迁移集合：

- 显存峰值尽量不超过目标线；
- 优先选择零同步等待的迁移；
- 必须引入等待时，用有限预算换取更大的显存收益；
- 不能达到目标时明确报告未达标，而不是把方案宣称为最优。

实现位于 `OfflineReducer/src/analysis.cc`，配置说明见 `OfflineReducer/docs/L2_ADAPTIVE.md`。

### 1.2 候选区间与约束

调度器使用向量生命周期中的非活跃区间作为候选。每个候选记录：

- tensor ID 和大小；
- 非活跃区间的起止 kernel/hook；
- 区间持续时间；
- 是否跨迭代、是否为真实模块输出；
- 当前显存曲线和剩余 CPU 内存；
- 已占用的 D2H/H2D 链路容量。

当前 L2 只生成 NPU↔CPU 事件，不选择 SSD。跨迭代 looped interval、无法被在线 hook 安全捕获的向量以及配置禁止迁移的全局权重不会进入执行计划。

### 1.3 两类候选评估

#### 零等待候选

若原 L0 的带宽模型能够同时容纳 D2H 和 H2D，则该候选被视为 L0 兼容，估算同步等待为零。此类候选优先处理，并沿用超阈值显存收益排序，避免为达到相同显存目标引入不必要的延迟。

#### 有界等待候选

当零等待不可行时，L2 采用降级方案：

- D2H 在非活跃区间开始后的下一 hook 等待并释放；
- H2D 根据理想预取位置选择恢复点，同时满足 D2H 已完成、反向消费者方向及预取下界等约束；
- 分别计算 D2H/H2D 的排队传输时间与可用计算窗口之差，得到两端同步等待；
- 等待必须不超过当前剩余预算。

对候选 `i`，其核心指标可概括为：

```text
stall_i = d2h_stall_i + h2d_stall_i
score_i = pressure_area_i / (stall_i + 1us)
```

其中 `pressure_area_i` 是该候选在目标线以上可减少的“字节×微秒”显存面积。零等待候选优先；需要等待的候选按收益/等待比排序。

### 1.4 等待预算与动态重评估

总等待预算为：

```text
budget_us = extra_wait_budget_ratio × 整次迭代计算时间_us
```

每次提交一个迁移后，显存曲线、PCIe 排队情况和剩余预算都会变化，因此 L2 会重新评估所有未处理候选，而不是在开始时一次性静态排序。只有 `stall_i <= remaining_budget` 的候选才能被选中，提交后扣除其等待估计。

达到以下任一条件时停止：

- 显存曲线已满足目标；
- 没有可行候选；
- 剩余等待预算不足；
- 所有候选均已处理。

L2 保留已计分的预取位置，不再执行旧版只看单个 hook 的二次回移，避免把其他 hook 推过显存阈值。若最终 `peak_bytes > target_bytes`，说明该阈值/预算组合不可行，需要提高目标线或增加等待预算。

### 1.5 在线事件与执行约束

每个实际迁移的向量生成完整生命周期事件：

```text
register/extract
  → D2H launch
  → D2H barrier + 释放 NPU storage
  → H2D launch
  → H2D barrier + 消费者同步
  → 末次消费后 release
```

反向预取继续执行已有的 backward clamp，前向复用保留 FWD pre-forward launch/wait。运行时额外遵守：

- H2D/S2D 的 wait 放在消费者的 `register_full_backward_pre_hook`；
- launch 和末次 release 放在 backward post；
- release 前记录消费者事件，事件完成后才能由 host 执行 `resize_(0)`；
- 缺失计划时通过 `ensure_on_device()` 按需恢复，不能读取空 storage。

---

## 2. 从 TeraIO 获得的协议与运行时经验

### 2.1 统一生命周期语义

TeraIO 的 `semantics.in` 将模型结构和运行时生命周期分离。FusionStor 据此增加了统一语义入口，使离线分析不再必须先经过每种模型专用的 AST 构造流程。

当前文件包含：

- 全局 tensor ID 列表；
- tensor ID、字节数和实际使用位置；
- kernel 执行顺序及微秒级时间；
- loss kernel 索引；
- 可选 producer 元数据。

只有 `flag == 1` 的条目参与生命周期计算，其他 flag 保留为元数据，不凭空解释其含义。每个 rank、iteration、microbatch 独立输出，避免将多 rank 误合并成一条时间轴。全局向量可形成跨迭代 looped interval，但在线调度仍会拒绝不能安全执行的跨迭代迁移。

OfflineReducer 通过 `semantics_input_file` 读取该格式，继续复用已有的生命周期、非活跃区间、显存估计和 L0/L1/L2 调度实现。旧 AST 路径保持兼容。

### 2.2 带 barrier 的迁移计划

新增 `statistics/migration_plan.txt`，数值行格式为：

```text
<issued_hook> <tensor_id> <target:flag> <barrier_end_time>
```

其中 CPU、NPU、SSD 分别使用 `0:0`、`1:0`、`21:0`，并用注释行记录 register 和末次 release。每个 launch 都与同 tensor 的完成事件配对，要求 `barrier_end_time >= issued_hook`。

这使迁移不再只是“在某个 hook 发起拷贝”，而是明确表达“最迟在哪个消费者之前必须完成”。

### 2.3 InMigrationInfo 状态管理

参考 TeraIO 的迁移状态管理，OnlineTrainer 新增按离线 tensor ID 组织的 `InMigrationInfo`：

- 记录目标位置、deadline、优先级、event/future 和活动状态；
- 合并同方向的重复请求，避免重复拷贝；
- 方向冲突直接报错；
- 消费者在继续计算前等待对应迁移；
- 支持缺失计划时的 on-demand restore。

底层没有直接移植 TeraIO 的 CUDA/cuFile 实现。Ascend 上继续使用现有 pinned CPU buffer、NPU stream/event 和 NPU-NVMe 后端。

### 2.4 与 TeraIO 的主要区别

- TeraIO 更靠近算子注册/replay 和底层迁移调度；FusionStor 当前以 Python module hook 记录真实执行顺序，粒度主要是 layer/hookNode。
- FusionStor 不依赖 Megatron-LM，可接入 CNN、Transformer 和普通 PyTorch 模型。
- 多 rank 当前采用 rank-local 语义文件，没有实现 ZeRO/FSDP 或分布式通信调度。
- 生命周期采样允许保守近似，但在线迁移必须额外满足模块输出、函数式消费者和同步边界约束。

---

## 3. Transformer 训练适配工作

### 3.1 通用整模型采样

新增 `OnlineTrainer/pre_profiling/semantic_export.py`。其主要能力包括：

- 注册通用 leaf-module forward/backward hook，不再依赖 CNN `layers.config`；
- 在一次完整训练步骤中记录模块执行顺序、tensor 使用和 NPU Event 时间；
- Event 延迟到整步结束后统一同步，避免逐层孤立测量破坏性能和时间语义；
- 支持 rank、world size、iteration、microbatch 元数据；
- 支持 TransformerEncoder、HuggingFace BERT 及合成输入测试。

模块 hook 不能直接获得 autograd saved tensor 列表，因此反向记录保守地关联对应前向输入和输出，避免把反向仍需使用的激活误判为已死亡。

### 3.2 采样器自身显存优化

早期采样器使用强引用保存所有 tensor，导致激活和梯度无法按正常生命周期释放，人为抬高峰值。现改为：

- tensor 仅保存弱引用；
- 单独记录 storage size；
- 通过弱引用失效检测辅助识别 allocator 地址复用。

该修改使 BERT-base batch=128 的采样和训练能够完成，避免采样器自身成为显存瓶颈。

### 3.3 真实生产者与函数式消费者约束

仅记录“tensor 在哪些 kernel 被使用”不足以证明它能在某个模块输出 hook 被安全捕获。为此，loss 后增加：

```text
# producer <tensor_id> <kernel_id> <output_index>
```

OfflineReducer 只将真实模块输出纳入在线迁移，普通输入、函数式中间视图和梯度不会因首次使用位置而被误注册。

BERT 还包含模块 hook 无法完整排序的函数式路径：

- Q/K/V 之后直接执行函数式 SDPA/FlashAttention；
- attention 与 FFN 后存在残差 Add；
- 部分 tensor 的消费者并不是下一个 leaf module。

最终 BERT 迁移候选以已验证安全的 FFN 输出为基础：

- `intermediate.dense`；
- `intermediate.intermediate_act_fn`；
- `output.dense`。

在此基础上，Q/K/V 也可迁移，但必须由计划后处理显式调整时序：D2H 延后到 attention.output.dense 前向完成后，H2D barrier 位于该模块反向之前一个 hook。`attention.output.dense` 自身因残差 Add 仍不迁移。这样既扩大候选覆盖，又避免函数式 SDPA 读到空 storage。

### 3.4 运行时同步与数值修复

适配过程中修复了四类问题：

1. **末次释放过早**：仅对计算流调用 `wait_event` 不会让 host 立即获得完成状态，直接 `resize_(0)` 可能释放仍在使用的 storage。现改为记录消费者事件，完成后再释放。
2. **恢复等待过晚**：H2D/S2D 的等待从消费者的 backward post 前移到 backward-pre，确保反向计算读取前数据已恢复。
3. **不安全候选**：通过 producer 和 FFN 白名单排除无法证明生命周期的 tensor，解决 FlashAttention/Add 的 `ViewShape overlap` 和非法地址问题。
4. **视图重复编号**：Q/K/V reshape 后，弱引用列表将仍存活的视图归并到同一 storage，避免 tensor ID 被重复分配。

同步与异步实验必须分别验证。最终异步 Q/K/V 与全同步结果均与基线一致，不再排除异步结果。

### 3.5 基准与绘图工具

新增：

- `tests/bert_migration_benchmark.py`：BERT profile/offline/run；
- `tests/run_bert_study.py`：策略矩阵与目标线扫描；
- `tests/plot_bert_results.py`：PDF/PNG 图、CSV、Markdown 和 LaTeX 表格。

实验使用本地随机初始化的 HuggingFace BERT 和合成 token，不依赖外网模型或数据集。

---

## 4. 实验结果

### 4.1 实验设置

- BERT-base：12 层、hidden=768、12 heads、intermediate=3072；
- batch=128、seq_len=512，二分类 CrossEntropyLoss；
- Ascend 910B3、VMM allocator、58GB 显存硬帽；
- 每组运行 20 批次，前 3 批次预热，统计后续稳态中位数；
- L2 等待预算为迭代计算时间的 20%，扫描 28/32/36/40/44GB 目标线。

### 4.2 主策略对照

| 策略 | 稳态中位耗时 (ms) | 峰值 Reserved (MiB) | Reserved 降低 | 相对基线耗时 |
|---|---:|---:|---:|---:|
| 无迁移 | 866.832 | 42264 | -- | 1.00× |
| L0 AscendHook | 2364.183 | 35736 | 15.45% | 2.73× |
| L1 UNLIMITED | 2542.316 | 26196 | **38.04%** | 2.93× |
| L2 target=40GB | 2455.264 | 36302 | 14.13% | 2.83× |
| **L2 target=44GB** | **2095.410** | 36686 | 13.20% | **2.42×** |

### 4.3 L2 目标线扫描

| 离线目标 | 稳态中位耗时 (ms) | 峰值 Reserved (MiB) |
|---|---:|---:|
| 28GB | 2789.454 | 37534 |
| 32GB | 2742.659 | 37534 |
| 36GB | 2786.507 | 37534 |
| 40GB | 2455.264 | 36302 |
| 44GB | **2095.410** | 36686 |

图表位于 `test_results_large/BertBase_b128_s512_g58/figures/`，实验说明和原始 JSONL 位于同目录。

---

## 5. 结果分析

### 5.1 显存收益

L1 的显存优化最明显，较基线减少 16068MiB（约 15.69GiB），说明 FFN 中的大激活具有可观迁移价值。L0 和 L2 target=40/44GB 的显存处于 34.9–36.7GiB 区间，也能提供约 13%–15% 的峰值下降。

在当前全同步实现下，迁移的主要价值是降低显存，而不是提升训练速度。无迁移仍是整体性能最优方案。

### 5.2 L2 是否达到设计目标

L2 target=44GB 的耗时低于 L0、L1 以及其他 L2 目标线，说明“候选选择 + 有界等待 + 恢复位置调整”确实能够改善显存/性能折中，而不是简单复制 L0 或 L1。

目标线变化还表明：

- 更低目标不必然带来更低在线 Reserved；
- 候选集合具有离散性，28/32/36GB 的在线峰值相同；
- VMM caching、恢复区间和候选组合都会影响最终曲线；
- 44GB 在当前候选集合中形成了更好的传输/恢复组合。

因此，L2 的离线目标应理解为调度输入，而不是对在线 Reserved 的硬保证。

### 5.3 离线与在线数据的差异

多组离线估计峰值高于在线实测，且不同目标的离线峰值可能相同。原因包括：

- 采样采用保守的反向 tensor 关联；
- 函数式算子没有完整展开；
- 离线带宽/时间模型与真实 BERT 执行存在偏差；
- VMM 和 allocator 的实际 Reserved 行为不能仅由生命周期字节数推断。

因此，策略比较以在线 JSONL、实测 Reserved 和数值一致性为准；离线结果主要用于生成候选和估计等待预算。

### 5.4 正确性验证

最终所有策略及目标线均完成 20 批次，无 OOM、NaN 或设备非法地址。各迁移配置与基线的逐步 loss 最大绝对误差不超过 2.99e-07，说明当前候选过滤和同步边界能够维持训练语义。

### 5.5 异步迁移与 Q/K/V 显存优化

在 FFN 候选基础上，异步 L0、L1 的稳态耗时分别为 1583.199ms、1700.918ms，均比全同步快约 1.49×；异步 L2 target=44GB 为 1288.062ms，比同配置全同步快 1.63×。所有异步配置的逐步 loss 最大绝对误差不超过 2.39e-07。

异步 Reserved 与同步曲线不同：L0 和 L2 target=44GB 均为 40900MiB，仍低于基线；L1 为 43032MiB，高于基线 768MiB。原因是 VMM 空闲物理 chunk 保留以及异步恢复产生的分配重叠。因而异步模式适合优先降低迁移开销，全同步 L1 仍是最大显存压缩方案。

进一步将 Q/K/V 纳入迁移，并采用“首次 H2D 前完成所有 D2H release + Reserved 超过 28GiB 才回收”的组合策略后，得到当前更优结果：

| 策略 | Q/K/V + drain + cache28 耗时 | Q/K/V + drain + cache28 Reserved | 相对全同步 |
|---|---:|---:|---|
| L0 AscendHook | **1213.432ms** | 38788MiB | 快约 1.95× |
| L1 UNLIMITED | 1649.935ms | 37444MiB | 快约 1.54× |
| L2 target=44GB | 1553.403ms | 38212MiB | 快约 1.35× |

Q/K/V 的安全时序是 D2H 延后到 attention.output.dense 前向完成后，H2D barrier 位于该模块反向之前一个 hook；attention.output.dense 自身仍不迁移。L0 是当前综合首选；L2 target=44GB 仅比全同步同配置高 1526MiB。完整分析见 `test_results_large/BertBase_b128_s512_g58_async_attention_cache28/EXPERIMENT.md`。

---

## 6. 局限与后续工作

1. **VMM 缓存精细化管理**：阈值回收已有效，但异步 L1 仍高于同步 L1。需要进一步减少空闲物理 chunk 的跨批次保留，避免回收开销随调用次数增长。
2. **完整函数式依赖**：通过 FX、dispatcher 或算子级注册补充 SDPA、Add、view 等依赖，逐步扩大 FFN 之外的候选，而不是简单放开白名单。
3. **采样拟合**：使用现有 `export_step_reference.py` 和 `timing_fit.py` 校准 Transformer 时间模型，减少离线等待和显存估计偏差。
4. **更大规模收益验证**：当前基线可容纳 batch=128。后续应在无迁移无法容纳的 batch/序列长度上验证“能否训练”，并同时报告迁移开销。
5. **模型与分布式覆盖**：扩展 ViT、LLaMA 等注意力模型，并在多 rank 上验证独立语义采集与训练回放；当前不包含 ZeRO/FSDP 调度。
6. **显存指标**：除 Reserved 外，同步比较 allocated、实际 HBM 和 allocator cache，避免将缓存行为误判为生命周期误差。

---

## 7. 主要代码与数据索引

- L2 调度：`OfflineReducer/src/analysis.cc`
- L2 配置：`OfflineReducer/docs/L2_ADAPTIVE.md`
- 语义解析：`OfflineReducer/src/semantics.cc`
- 协议文档：`OfflineReducer/docs/SEMANTICS_AND_MIGRATION_PLAN.md`
- 通用采样：`OnlineTrainer/pre_profiling/semantic_export.py`
- 迁移状态：`OnlineTrainer/swap_manager/migration_state.py`
- Hook 与 SwapManager：`OnlineTrainer/swap_manager/hook.py`、`swapManager.py`
- BERT 基准：`OnlineTrainer/tests/bert_migration_benchmark.py`
- BERT 实验报告：`test_results_large/BertBase_b128_s512_g58/EXPERIMENT.md`
- 图表与表格：`test_results_large/BertBase_b128_s512_g58/figures/`


---

## 8. L2 target 与等待预算敏感性（2026-12-17）

### 8.1 实验设计与完整结果

在 BERT-base、Q/K/V + FFN 安全候选、D2H drain、Reserved=28GiB 阈值回收和 58GB 硬帽下，联合扫描 target=28/36/44GB 与 wait=0/5/20/50%。每组 20 批次、前 3 批次预热，全部逐步 loss 与基线一致，最大绝对误差不超过 2.39e-07。

| 参数 | 稳态 Median (ms) | 峰值 Reserved (MiB) | 结论 |
|---|---:|---:|---|
| 44GB / 5% | **1164.031** | 37828 | 标称网格最快、最优折中 |
| 44GB / 20% | 1556.408 | **37636** | 标称网格最低 Reserved |
| 28GB / 50% | 2428.572 | 41476 | 离线 peak 最低，但在线显存较高 |
| 36GB / 0% | 1726.605 | 38404 | 与 28GB/0% 计划相同 |

完整 12 组表格、图和原始 JSONL 位于 `test_results_large/BertBase_b128_s512_g58_l2_sensitivity/`。44GB/0% 与 44GB/5% 的计划完全相同，重复运行范围为 1164.031–1205.025ms、37828–38212MiB；因此最快标签是重复测量结果，不应解释成 5% 等待预算本身带来提速。

### 8.2 敏感性结论

- target 不是在线 Reserved 硬帽。更低的 28GB 目标会选择更多迁移，但其在线 Reserved 高于 44GB 目标。
- 在 28/36GB 下，提高等待预算基本单调增加耗时；在 44GB 下，0/5% 没使用额外等待，20/50% 才增加 stall。
- 更多等待预算不保证更低在线 Reserved。异步释放、H2D 恢复重叠和 VMM cache 会改变实际峰值。
- 相同计划的 Reserved 也可波动一个以上 VMM segment，最佳参数应按计划级结果和重复范围判断。

### 8.3 能否纯离线确定最佳参数

去重后的 Spearman 相关系数为：离线 stall/在线时间 **0.5427**，离线 peak/在线 Reserved **-0.8438**。只按最小 stall 会在多个零等待计划中误选 28/0%；加入迁移量作为并列次级指标后，性能候选 44/0% 与在线最快 44/5% 的计划一致。离线显存候选 36/50% 则与在线最低 Reserved 不一致。

实测 pinned 256MiB 通路为 D2H 19.455GB/s、H2D 21.511GB/s。使用较慢方向 19.454551GB/s 替代标称 17.5GB/s 后，12 个迁移计划全部改变：

| 实测带宽候选 | 在线 Median (ms) | 在线 Reserved (MiB) |
|---|---:|---:|
| 性能候选 44/0% | **1209.837** | **37444** |
| 显存候选 28/50% | 2712.965 | 41668 |

实测带宽方案取得本次全部运行中的最低 Reserved，但仍不是全网格最快方案。最终结论是：**硬件环境适合用于离线生成强候选，不能保证纯离线选出在线最优；必须保留少量在线锚点校准。**

推荐流程为：实测带宽和系统延迟 → 联合生成 target/wait 网格 → 计划哈希去重 → 选择性能/显存/折中锚点 → 少量在线校准 → 20 批次完整验证。VMM 批量实验每次进程启动前冷却 30 秒，避免连续退出/启动时的间歇 `PhyBlock Construct Failed` 被误判为参数 OOM。
