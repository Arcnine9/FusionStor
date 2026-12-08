以下是完整的 PPT 修改要求文档，可直接交给 AI agent 执行：

**说明**：本文档已结合 `/home/user8/FusionStor/OfflineReducer/src` 与 `/home/user8/FusionStor/OnlineTrainer/swap_manager` 的代码完成读取与校验，正文中所有“代码实现对应”表格均为可直接使用的结论，后续 PPT agent **无需再次读代码**，直接按本文档生成 PPT 内容即可。

```markdown
# FusionStor 开题报告 PPT 修改要求文档

## 一、整体脉络安排（已定，不修改第一部分）

```
第一部分：研究背景（不修改）
第二部分：研究动机（修改）
  ├─ 页1：国内外研究现状 —— 普遍迁移系统（DeepUM / G10 / TeraIO）
  ├─ 页2：国内外研究现状 —— 昇腾平台迁移系统（MindSpeed / ZeRO）
  ├─ 页3：昇腾实测结果 —— 现有方案性能对比
  ├─ 页4：观察一 —— 迁移对象错误
  ├─ 页5：观察二 —— 迁移机制固化
  ├─ 页6：观察三 —— 训练高度重复
  └─ 页7：从观察到设计 —— 三个必须回答的问题
第三部分：主要设计（重点修改）
  ├─ 页1：设计总览 —— 从观察到思路（含填补/优化标注）
  ├─ 页2：离线分析器 —— 编译器分析模型与流程（含流程图）
  ├─ 页3：离线分析器 —— 昇腾特化与预分析实现
  ├─ 页4：事件生成策略 —— L0/L1 设计思路与对比
  ├─ 页5：事件生成策略 —— L0 算法（Algorithm格式，含SSD/CPU）
  ├─ 页6：事件生成策略 —— L2 融合策略设计
  ├─ 页7：运行时引擎 —— 昇腾空缺与框架价值
  └─ 页8：运行时引擎 —— 异步并发与轻量化实现
第四部分：预期效果与展望（修改）
  ├─ 页1：性能对比（已有，微调）
  ├─ 页2：专利页（格式同步，留空给用户填）
  └─ 页3：后续工作与预期目标
```

---

## 二、第二部分修改要求（研究动机）

### 页1：国内外研究现状 —— 普遍迁移系统

**标题**：国内外研究现状：普遍迁移系统（2022年后）

**内容要求**：
三个系统按技术路线分类，每系统 3-4 句话：

| 系统 | 路线 | 核心机制 | 关键局限 |
|------|------|---------|---------|
| **DeepUM** (ASPLOS'23) | 页级透明迁移 | CUDA UM 页级预取预驱逐，基于内核执行历史预测 | 页级丧失张量语义，缺页阻塞，仅 CUDA |
| **G10** (MICRO'23) | 编译器离线调度 | 编译器分析张量生命周期，生成静态迁移指令，统一内存架构 | 模拟器实现，未真实硬件验证，依赖 NVIDIA UVM |
| **TeraIO** (arXiv'25) | 运行时张量迁移(LLM) | PyTorch 自动算子生成器插桩，生命周期感知，GDS 直传 SSD | LLM 专用，DNN 未验证，GDS 依赖 NVIDIA |

**底部总结句**：
> 现有工作均为 CUDA 生态：或页级透明迁移、或编译器静态调度、或 LLM 专用运行时插桩。昇腾 NPU 平台缺乏面向 DNN 的张量生命周期感知迁移系统。

---

### 页2：国内外研究现状 —— 昇腾平台迁移系统

**标题**：昇腾平台现有迁移方案

**内容要求**：
三个系统对比，突出"对象错误"和"机制固化"：

| 系统 | 迁移对象 | 机制特点 | 关键局限 |
|------|---------|---------|---------|
| **MindSpeed Recompute** | 所有中间激活值（全量重计算） | 反向时重算前向激活，固定策略 | 时间开销极大（ResNet152 ×6.1），无灵活控制 |
| **ZeRO-Offload** | 优化器状态+梯度 | 静态分区卸载到 CPU，强同步 | 忽略激活值，强同步阻塞，仅省 0.2%~2.1% 显存 |
| **ZeRO-Infinity** | 参数+梯度+激活检查点 | 异步但检查点级粗粒度 | 常见 DNN 无检查点机制不触发迁移，异步重叠效果差 |

**底部总结句**：
> 昇腾平台现有方案或迁移对象错误（忽略激活值），或机制固化（全做/全不做），或粒度过粗（检查点级）。需要以中间激活值为目标、具备自适应能力的张量级迁移方案。

---

### 页3：昇腾实测结果

**标题**：昇腾实测：现有方案对生命周期语义利用不足

**内容要求**：
保留原 PPT 柱状图数据，但增加逻辑衔接：

**实测结论**：
1. **迁移对象错误**：ZeRO 不迁激活值 → 仅省 0.2%~2.1% 显存
2. **迁移机制固化**：MindSpeed 固定全量迁移 → ResNet152 时间 ×6.1
3. **共性**：重叠效率低，吞吐开销大

**底部过渡句**：
> 这些实测数据表明，昇腾平台上现有方案在迁移对象和迁移机制上均存在明显局限。那么，是否存在更优的解决路径？我们从 DNN 训练的固有特性出发，提出以下三个观察。

---

### 页4-6：三个观察（保留原有内容，微调衔接）

**观察一**：张量生命周期的三类迁移模式（长 inactive / 多段短 inactive / 短生命周期）
**观察二**：迁移价值分布不均（高价值向量占比小但峰值贡献大）
**观察三**：DNN 训练高度重复（计算图静态、时序稳定、参数训前可得）

**注意**：观察页底部标注对应的问题（Q1/Q2/Q3），但不出现 G10。

---

### 页7：从观察到设计（新增/强化）

**标题**：从观察到设计：三个必须回答的问题

**内容**：

| 问题 | 回答 | 对应观察 |
|------|------|---------|
| **Q1：激活值能不能迁？** | 能。生命周期可预测，且非活跃张量占比大 | 观察一、三 |
| **Q2：激活值该迁哪些？** | 按迁移价值（大小 × 非活跃时间）精确定位 | 观察一、二 |
| **Q3：机制如何零成本适应计算？** | 离线分析生成策略，运行时仅做轻量触发 | 观察二、三 |

**底部过渡句**：
> 以下设计严格对应这三个问题：离线分析回答 Q1/Q3，多模式策略回答 Q2，事件驱动运行时回答 Q3。

---

## 三、第三部分修改要求（主要设计）—— 重点

### 页1：设计总览 —— 从观察到思路

**标题**：FusionStor 设计思路：离线分析、多模式策略与事件驱动

**内容要求**：

**1. 问题回顾**
- 观察一：现有方案迁移对象错误（激活值未迁）
- 观察二：现有方案机制固化（全做/全不做）
- 观察三：训练高度重复，全局可预测

**2. 设计启示**
> G10（MICRO'23）在 CUDA 上验证了"离线生命周期分析 + 智能调度"的可行性。但昇腾 910B 存在三个平台约束，无法直接移植：
> 1. **无 UVM 透明页迁移机制**（CANN 8.0.RC3 无成熟虚拟地址拼接）
> 2. **无成熟运行时自适应框架**（无 Capuchin 等价物，MindSpeed 仅面向 LLM）
> 3. **PCIe 带宽受限且波动**（NPU↔CPU 实测 ~17.5GB/s，需精确规划）

**3. 设计思路表格**

| 架构层 | 解决什么问题 | 设计选择 | 性质 |
|--------|-------------|---------|------|
| **离线分析器** | 昇腾无生命周期分析工具 | 编译器静态图 + 真实硬件时间采样 | **【填补空缺】** |
| **事件生成器** | 现有方案策略单一固化 | L0/L1 定义极端边界 → L2 智能融合 | **【优化】** |
| **运行时引擎** | 昇腾无异步迁移框架 | 算子 Hook + 显式异步拷贝 | **【填补空缺】** |

**4. 架构图（保留原图结构，但标注性质）**
- 离线预分析 ← 观察三：一次离线分析足够替代运行时搜索 【填补空缺】
- 事件列表生成 ← 观察二：按迁移价值编排迁移事件 【优化】
- 运行时 hook 调度 ← 观察一：层粒度的张量生命周期模式分析 【填补空缺】
- SwapManager ← 现有框架实验结论：缺乏足够灵活的异步迁移接口 【填补空缺】

---

### 页2：离线分析器 —— 编译器分析模型与流程（新增流程图）

**标题**：离线分析器：编译器驱动的张量生命周期获取

**内容要求**：

**核心论证（Why）**：
> 要在昇腾上精确调度迁移，必须先知道"每个激活值何时生、何时死、闲置多久"。但昇腾生态缺乏此类工具。我们借鉴编译器静态分析思想，通过解析 PyTorch 计算图获取张量依赖关系，结合真实硬件时间采样，生成精确的生命周期时间轴。

**流程图要求**：
PPT agent 直接使用已生成的 `/home/user8/FusionStor/PPT/fig_offline_analyzer_flowchart_v4.png` 作为第三部分页2 的流程图。该图基于 `OfflineReducer/src/main.cc`、`ast.cc`、`analysis.cc` 等代码整理，采用 11 步结构，**每个框内保留精炼标题 + 自然语言备注，不出现冗长函数名**。

以下 ASCII 示意图仅用于说明图中 11 个步骤的标题与备注：

```
左栏：编译与图构建
┌─────────────────────────────────┐
│  1. 模型信息输入                 │
│  读取结构化网络描述              │
│  获取层类型、连接关系与超参数    │
└─────────────────────────────────┘
           ↓
┌─────────────────────────────────┐
│  2. 词法与语法解析               │
│  Lex 拆分 token，Bison 按规则   │
│  生成抽象语法树 AST              │
└─────────────────────────────────┘
           ↓
┌─────────────────────────────────┐
│  3. AST 展开与层链构建           │
│  递归遍历 AST，普通算子直接建层  │
│  残差块展开并补齐 Add / ReLU     │
└─────────────────────────────────┘
           ↓
┌─────────────────────────────────┐
│  4. 层尺寸传播                   │
│  沿层链逐层推导输出形状          │
│  建立层间前后依赖关系            │
└─────────────────────────────────┘
           ↘
右栏：张量与生命周期分析
┌─────────────────────────────────┐
│  5. 张量创建与分类               │
│  为每层创建输入、输出、权重      │
│  梯度及临时工作张量              │
└─────────────────────────────────┘
           ↓
┌─────────────────────────────────┐
│  6. 昇腾算子映射                 │
│  将通用层映射为昇腾 kernel       │
│  补齐必要的格式转换              │
└─────────────────────────────────┘
           ↓
┌─────────────────────────────────┐
│  7. Hook 节点生成                │
│  识别可插桩层并分配编号          │
│  在 Loss 转折点区分前向与反向    │
└─────────────────────────────────┘
           ↓
┌─────────────────────────────────┐
│  8. 真实硬件时间采样             │
│  在 910B 上预执行                │
│  记录每个 Hook 边界的实际时间戳  │
└─────────────────────────────────┘
           ↓
┌─────────────────────────────────┐
│  9. 生命周期计算                 │
│  确定张量 birth / death          │
│  提取可被隐藏的非活跃区间        │
└─────────────────────────────────┘
           ↓
┌─────────────────────────────────┐
│  10. 张量角色标注               │
│  按张量在该层中的作用打标        │
│  输入 / 输出 / 权重 / 梯度等     │
└─────────────────────────────────┘
           ↓
┌─────────────────────────────────┐
│  11. 生命周期文件输出            │
│  输出张量生命周期、Hook 时间配置 │
│  及带 tag 的详细文件             │
└─────────────────────────────────┘
```

**各步骤详细说明**（不涉及具体函数名，说清楚内部做了什么）：

- **步骤1：模型信息输入**
  离线分析器并不直接读取 PyTorch 的 `.pt` 模型权重，而是读取一份已经结构化的网络描述文件。这份文件里包含网络中每一层的类型、层与层之间的连接关系、卷积核大小、输入输出通道数、步长、填充等超参数，以及模型中用户自定义模块（例如 ResNet 的 BasicBlock 或 Bottleneck）的定义。可以把它理解为一份“模型蓝图”，后续所有分析都基于这份蓝图展开。

- **步骤2：词法与语法解析**
  拿到模型描述后，首先做两遍经典编译器前处理。第一遍词法分析把整份文本拆成有意义的 token（比如层类型名、数字、括号、逗号等）；第二遍语法分析按照预定义的语法规则，把这些 token 组织成一棵抽象语法树。这棵树是有层次结构的：根节点代表整个模型，下面挂着一层层的算子节点，以及用户自定义模块节点。此时得到的是“代码层面”的模型结构，还没有展开成实际执行时的扁平层序列。

- **步骤3：AST 展开与层链构建**
  接下来递归遍历这棵语法树，把层次化的描述展开成一条扁平的前向计算层链。普通算子直接变成一个层节点；遇到用户自定义模块（如残差块），则把模块内部的子层按真实执行顺序依次铺平，并自动补上层与层之间的连接关系，例如残差相加、激活函数等辅助层。最终得到一条从输入到输出的有序层链，每个层都知道自己的前驱和后继，这就构成了后续张量生命周期分析所依赖的完整前向计算图。

- **步骤4：层尺寸传播**
  在得到层链之后，沿着这条链逐层推导每个层的输出张量形状。每个算子根据自身语义（如卷积的核大小、步长、填充，或全连接的输入输出维度）从输入形状计算出输出形状。这一步完成后，不仅每个层的输入输出尺寸确定下来，而且相邻层之间也建立了明确的前驱后继依赖关系，为后续张量创建和生命周期分析提供基础。

- **步骤5：张量创建与分类**
  尺寸确定后，为每个层创建它在训练过程中会涉及到的所有张量。除了最常见的输入、输出、权重之外，还包括前向和反向各自的梯度张量、批归一化层需要的统计量张量、dropout 需要的掩码张量，以及卷积等算子可能用到的临时工作空间。每个张量都被登记到全局张量列表中，并附带它所属的层信息。

- **步骤6：昇腾算子映射**
  把通用层描述转换为昇腾 910B 上的实际算子表示。例如卷积层映射为昇腾卷积算子，矩阵乘映射为昇腾矩阵乘算子，激活函数映射为昇腾激活算子等。由于昇腾硬件对数据格式有特定要求，矩阵乘等算子前后通常还需要插入格式转换算子。这一步最终生成昇腾 kernel 列表，并记录每个 kernel 的输入和输出张量依赖。

- **步骤7：Hook 节点生成**
  在 kernel 列表上识别出哪些层适合插桩，通常是卷积、批归一化、ReLU、池化、全连接、dropout 等常见层。为每个可插桩层分配一个编号，并在前向路径上为每个这样的层生成一个 Hook 节点。Loss 层是前向和反向的分界点，前向层数有多少个 Hook 节点，反向也会生成相同数量的 Hook 节点，因此总 Hook 节点数是前向层数的两倍。这些节点定义了运行时执行迁移事件的具体时机。

- **步骤8：真实硬件时间采样**
  在真实昇腾 910B 硬件上执行一次预分析。不是用编译器静态估算时间，而是真正跑一遍模型，记录每个 Hook 节点边界的实际起止时间戳。这样可以获得准确的算子执行时间和算子之间的间隙，从而精确判断哪些迁移操作可以被计算完全掩盖。

- **步骤9：生命周期计算**
  利用前面记录的 kernel 输入输出依赖关系，对每个张量做生命周期分析。首先找到它在整个前向加反向过程中第一次被使用的位置（birth）和最后一次被使用的位置（death）；然后在 birth 到 death 之间扫描，找出张量没有被任何计算使用的连续时间段，这些就是可以被迁移隐藏的非活跃区间。过短的区间以及完全落在单个 Hook 节点内部的区间会被过滤掉；再结合步骤 8 采样的真实时间戳，计算每个有效区间的起止时间和持续时长。

- **步骤10：张量角色标注**
  为每个张量打上它在层中所扮演角色的标签，例如输入张量、输出张量、权重张量、偏置张量、输入梯度、输出梯度、权重梯度、临时工作空间等。这些 tag 帮助后续策略快速筛选出需要迁移的激活值，并区分哪些张量绝对不能动（比如权重通常不迁移，中间激活才是迁移目标）。

- **步骤11：生命周期文件输出**
  最后把分析结果以固定格式落盘，供运行时引擎直接读取使用。主要输出包括：张量生命周期文件（每个张量的 ID、大小、birth、death、以及所有可隐藏区间）、Hook 节点时间配置文件（每个 hook 点的时间戳，用于把事件映射到真实执行时刻）、以及带 tag 的详细生命周期文件（标注每个张量在该层中的角色，如输入、输出、权重、梯度等）。

**代码实现对应（已读取，可直接使用）**：

| 流程步骤 | 实际文件 | 关键类/函数 | 功能摘要 |
|---------|---------|------------|---------|
| 1. 模型信息输入 | `OfflineReducer/src/main.cc` | `main()` 读取配置 | 读取 `nn_model_input_file`、`hook_profiling_file`、PCIe/SSD 带宽等参数 |
| 2. 词法与语法解析 | `OfflineReducer/src/scanner.l`、`parser.y` | `yyparse()` | Lex/Bison 生成 AST，节点类型包括 `Model` / `OperatorBlock` / `UserBlock` |
| 3. AST 展开与层链构建 | `OfflineReducer/src/ast.cc` | `Model::Analysis()` 等 | 将 AST 展开为 `forward_layers` 层链；`UserBlock` 自动插入 Add / ReLU 处理残差连接 |
| 4. 层尺寸传播 | `OfflineReducer/src/analysis.cc` | `layer_pre_pass_datasize()` | 沿层链传播 NCHW，建立 previous / next 层依赖 |
| 5. 张量创建与分类 | `OfflineReducer/src/analysis.cc` | `layer_first_pass_dataflow()` | 为每层创建 input / output / weight / d_input / d_output / d_weight / bias / workspace / mask 等张量 |
| 6. 昇腾算子映射 | `OfflineReducer/src/analysis.cc` | `layer_second_pass_scheduling_kernels_ascend()` | 将层映射为 `A_Conv2D` / `A_MatMulV2` / `A_BNTraining` / `A_Relu` 等昇腾 kernel（含格式转换） |
| 7. Hook 节点生成 | `OfflineReducer/src/analysis.cc` | `init_hook_nodes()` | 标记 Conv/BN/ReLU/Pool/Linear/Dropout/Add 等可 hook 层，分配 hook_id，生成 2N 个前向+反向 Hook_Node |
| 8. 真实硬件时间采样 | `OfflineReducer/src/analysis.cc` | `loadHookNodeTimes()` | 读取 `hookNode_time_table`：id 0 为起点，id 1..N 为前向，id N+1..2N 为反向 |
| 9. 生命周期计算 | `OfflineReducer/src/analysis.cc` | `tensor_first_pass_liveness_analysis()`、`tensor_second_pass_interval_formation()` | 计算 birth/death，提取可被迁移隐藏的 inactive intervals |
| 10. 张量角色标注 | `OfflineReducer/src/analysis.cc` | `Tensor::init_tag()` | 按 input / output / weight / d_input / d_output / d_weight / bias / d_bias / workspace 等角色打 tag |
| 11. 生命周期文件输出 | `OfflineReducer/src/analysis.cc` | `print_tensor_lifecycle()` 等 | 输出 `tensor_lifecycle.txt`、`hookNode_time.config`、`tensor_layer.config` |

**昇腾特化内容**（请在流程图中标注）：
- 昇腾算子映射：卷积/矩阵乘等层映射为昇腾 kernel，包含必要的格式转换算子
- Loss 转折点生成反向节点：以前向层数 N 生成 2N 个 Hook_Node（前向 N + 反向 N）
- 时间采样依赖真实 910B 执行，非编译器静态估算

---

### 页3：离线分析器 —— 昇腾特化与预分析实现

**标题**：离线分析器：昇腾 910B 真实硬件时间采样

**内容要求**：

**1. 为什么需要真实硬件采样？**
- 昇腾 CANN 编译器对算子执行时间的静态估算偏差大
- 矩阵乘算子加速比随数据规模变化（格式转换开销）
- PCIe 带宽实测 ~17.5GB/s，非理论值

**2. Pre-profiling 流程**
- 将大 DNN 训练流程拆分为算子级
- 在真实 910B 上执行，记录每个算子的实际执行时间戳
- 构建 `hookNode_time_table`，计算算子间隙与可隐藏传输窗口

**3. 输出数据**
- `tensor_lifecycle.txt`：张量 birth/death、非活跃时间列表
- `hookNode_time.config`：Hook 节点时间配置
- `B_max = 17.5 GB/s`, `latency = 45us`, `delta = 1`

**性质标注**：【填补空缺】—— 昇腾生态缺乏面向 DNN 训练的张量生命周期分析能力。

---

### 页4：事件生成策略 —— L0/L1 设计思路与对比

**标题**：事件生成策略：从单一目标到多模式边界定义

**内容要求**：

**问题**：现有方案都是单一固化策略
- MindSpeed：全量重计算/卸载，时间 ×6.1
- ZeRO：固定分区，强同步阻塞
- G10：单一目标（最大化重叠），仅验证于模拟器

**设计思路：先定义极端边界，再智能融合**

| 策略 | 定位 | 核心逻辑 | 场景 |
|------|------|---------|------|
| **L0 速度优先** | **极端边界 A** | 仅迁移"高价值且可被计算完全掩盖"的张量；offload 后采用**最早预取机制**，在不超过显存阈值的前提下尽早把张量预取回 GPU，最大化重叠并控制显存 | 吞吐敏感，追求零感知 |
| **L1 容量优先** | **极端边界 B** | 同步迁移，时间换空间，最大化显存降低 | 显存极度受限，追求大 batch |

**关键句**：
> L0 和 L1 不是"两种模式选一个"，而是**定义了优化问题的两个极端边界**。后续 L2 在此基础上，根据硬件阈值和 PCIe 带宽约束，自动求解最优组合。

**性质标注**：【优化】—— 在"已能获取生命周期"的基础上，解决"怎么迁最优"的策略问题。

---

### 页5：事件生成策略 —— L0 算法（Algorithm格式）

**标题**：L0 策略算法：带宽感知的贪心迁移调度

**内容要求**：

**算法输入输出**：
- 输入：张量列表 T（含大小 size、非活跃时间段 inactive_periods）、PCIe 带宽 B_max、系统延迟 latency、GPU 显存容量 GPU_cap、显存阈值 M
- 输出：迁移事件列表 Events（含 prefetch_time, offload_time, target_loc）

**算法核心逻辑**（标准 Algorithm 格式伪代码，已根据代码整理）：

```
Algorithm: L0_Speed_Priority_Scheduling
Input: Tensor set T, bandwidth B_max, latency l, GPU capacity C, memory threshold M
Output: Migration event list E

1.  for each tensor t in T:
2.      compute migration_value(t) = size(t) × min(inactive_duration(t), transfer_time(t))
3.  sort T by migration_value descending
4.
5.  for each tensor t in sorted T:
6.      if t can be fully overlapped with computation then
7.          target_loc ← select_destination(t, B_max)  // SSD or CPU
8.          schedule offload(t) at death(t)
9.          // 最早预取机制：在不影响显存阈值 M 的前提下，尽可能早地把 t 预取回 GPU
10.         earliest_feasible ← death(t) + transfer_time_offload(t) + l
11.         latest_prefetch ← birth(t) - transfer_time_prefetch(t) - l
12.         prefetch_time ← earliest_feasible
13.         while GPU_memory_at(prefetch_time) + size(t) > M and prefetch_time < latest_prefetch do
14.             prefetch_time ← next_hook_time_after(prefetch_time)
15.         end while
16.         if prefetch_time ≤ latest_prefetch then
17.             schedule prefetch(t) at prefetch_time
18.         end if
19.     end if
20. end for
21. return E
```

**关键补充说明**：
- **最早预取机制**：L0 的目标是在不增加时间开销的前提下尽量节省显存。传统做法在 `birth(t)` 前最后一刻才预取；我们改为在卸载完成后立即尝试预取，只要当前显存占用加上待预取张量大小不超过阈值 `M`，就立即发起预取。若某时刻会突破阈值，则向后推迟到下一个 Hook 边界再次尝试，直到既不突破阈值又能赶上 `birth(t)` 前完成预取为止。这一机制让更多迁移操作落在计算可掩盖的空隙内，同时保证显存始终可控。

**代码实现对应（已读取，可直接使用）**：

| 概念 | 实际代码 | 关键类/函数/常量 | 功能摘要 |
|------|---------|------------------|---------|
| L0 速度优先策略 | `OfflineReducer/src/analysis.cc` 中 Ours 路径 | `migration_policy_str == "OURS"` | 基于张量生命周期与 PCIe/SSD 带宽模型，仅选择可被计算完全掩盖的 interval 进行迁移；生成 `DataMovementHint` 事件 |
| L1 容量优先策略 | `OfflineReducer/src/analysis.cc` 中 Aggressive / Unlimited 路径 | `migration_policy_str == "AGGRESSIVE"` / `"MINDSPEED"` / `"UNLIMITED"` | 无视重叠约束或大幅降低重叠阈值，最大化显存卸载量；对应 MindSpeed 式全量重计算/卸载 |
| 迁移事件对象 | `OfflineReducer/src/simulationUtils.h`、`OfflineReducer/src/analysis.cc` | `DataMovementHint(PageLocation from, PageLocation to, int issued_time, Tensor* tensor)` | 每个事件描述一次张量位置转移：`IN_GPU` ↔ `IN_CPU` / `IN_SSD`，触发点为 Hook_Node time id |
| 事件类型 | `OfflineReducer/src/analysis.cc` | `pre_alloc`（GPU 预分配）、`pre_evict`（GPU→目标介质）、`pre_evictEnd`（目标介质停留）、`pre_fetchEnd`（GPU 预取完成） | 每个 hidden interval 可拆分为 offload（evict）和 prefetch（fetch）两个动作 |
| 目标介质选择 | `OfflineReducer/src/analysis.cc` | 根据 `B_max`（PCIe）、SSD 带宽、延迟、interval 长度判断 | 长 inactive interval / 大带宽压力走 SSD；短 interval / 低延迟敏感走 CPU |
| 模拟器策略 | `OfflineReducer/src/simulationUtils.h`、`OfflineReducer/src/simulationComponents.h` | `enum MigPolicy { DEEPUM, OURS }` | `OURS` 对应 FusionStor 自定义策略；`DEEPUM` 为对比基线 |

**注意**：算法需体现 SSD 和 CPU 内存的双目标选择逻辑；L0/L1/L2 为 PPT 概念抽象，实际代码中以 `OURS`/`AGGRESSIVE`/`UNLIMITED`/`DEEPUM` 等策略字符串和 `DataMovementHint` 事件列表实现。

---

### 页6：事件生成策略 —— L2 融合策略设计

**标题**：L2 自适应策略：极端边界的智能融合

**内容要求**：

**问题**：L0 和 L1 定义了边界，但真实训练需要自动权衡

**L2 设计**：
- **输入**：用户指定的显存阈值（如 24GB/16GB/14GB）
- **核心**：0/1 背包建模，在阈值约束下最小化时间开销
- **策略**：优先使用 L0 的贪心策略，当显存压力超过阈值时，逐步引入 L1 的同步迁移
- **动态调整**：根据实测 PCIe 带宽占用情况，动态选择 SSD 或 CPU 作为目标

**关键句**：
> L2 不是独立策略，而是**L0 和 L1 的融合提升**：在显存充足时接近 L0 的速度，在显存受限时接近 L1 的容量，根据硬件约束自动滑动。

**性质标注**：【优化】—— 面向真实硬件约束的智能权衡。

---

### 页7：运行时引擎 —— 昇腾空缺与框架价值

**标题**：运行时引擎：昇腾 NPU 原生的事件驱动异步迁移

**内容要求**：

**问题**：离线分析生成了精确事件列表，但昇腾没有执行引擎

**昇腾空缺**：
- **无 UVM 透明页迁移**：昇腾 `aclrtReserveMemAddress` 未成熟到可直接替代 PyTorch allocator，无法像 CUDA UVM 那样透明换页
- **无成熟运行时自适应框架**：无 Capuchin 等价物，MindSpeed 面向 LLM，ZeRO 为同步分区卸载
- **现有方案缺陷**：MindSpeed 重计算开销大，ZeRO 强同步阻塞，均不能利用张量生命周期做异步迁移

**FusionStor 运行时框架价值**：

| 价值维度 | 具体设计 | 优势 |
|---------|---------|------|
| **异步** | 在专用 `prefetch_stream` 上执行 `copy_(non_blocking=True)`，NPU 计算与 DMA 传输重叠 | 避免 ZeRO 式强同步 |
| **双介质支持** | `SwapTensor`（CPU 固定内存）与 `SwapTensorSSD`（NVMe）共存于同一 `SwapManager` | 低延迟/大容量可按场景选择 |
| **并发管理** | `EventPool` 复用 `torch.npu.Event`，prefetch 流记录事件、计算流等待事件 | 多迁移事件并发且同步轻量 |
| **轻量化** | `HookManager` 仅对必要 module 注册 forward/pre/backward hook，主训练流程不阻塞 | 低侵入性，易部署 |

**性质标注**：【填补空缺】—— 昇腾缺乏面向 DNN 训练的事件驱动异步迁移框架。

---

### 页8：运行时引擎 —— 异步并发与轻量化实现

**标题**：运行时引擎：SwapManager 与 Hook 调度机制

**内容要求**：

**1. SwapManager 架构**
- 双路径状态机：`SwapTensor` 管理 NPU↔CPU 固定内存，`SwapTensorSSD` 管理 NPU↔NVMe SSD
- 异步拷贝：所有 D2H/H2D/D2S/S2D 操作在独立 `prefetch_stream` 上通过 `copy_(non_blocking=True)` 或 SSD 后台线程完成
- EventPool：复用 `torch.npu.Event` 做 prefetch 流与计算流的轻量同步
- 张量级接口：`create_swap_tensor` / `create_swap_tensor_ssd` 以张量为粒度管理生命周期，贴合离线分析输出

**2. Hook 调度机制（基于 `prefetch.config` 中的事件类型）**
- **Forward pre-hook**：执行 `wait_d2h` / `wait_d2s`，等待上一轮 offload 完成并 `resize_(0)` 释放 NPU 显存
- **Forward hook**：执行 `extract` 捕获输出张量，并启动 `d2h` / `d2s` offload
- **Backward hook（先注册）**：执行 `wait_h2d` / `wait_s2d`，等待 prefetch 完成，确保反向计算前数据已回 NPU
- **Backward hook（后注册）**：执行 `h2d` / `s2d`，恢复显存并启动 prefetch
- 调度流程：前向提取并 offload → 等待释放显存 → 反向等待并 prefetch → 继续反向计算

**3. 与现有方案对比**

| 维度 | MindSpeed | ZeRO-Offload | FusionStor |
|------|-----------|-------------|-----------|
| 触发方式 | 固定重计算 | 强同步阻塞 | **事件列表异步触发** |
| 计算重叠 | 无（重计算占算力） | 无（同步阻塞） | **异步 DMA 重叠** |
| 侵入性 | 高（改模型/框架） | 中（改并行策略） | **低（仅 Hook）** |

**代码实现对应（已读取，可直接使用）**：

| 模块 | 实际文件 | 关键类/函数/事件 | 功能摘要 |
|------|---------|------------------|---------|
| SwapManager | `OnlineTrainer/swap_manager/swapManager.py` | `SwapTensor` | 管理 NPU↔CPU 固定内存：`launch_d2h` / `wait_d2h_and_release` / `launch_h2d` / `wait_h2d_finished` |
| SwapManager | `OnlineTrainer/swap_manager/swapManager.py` | `SwapTensorSSD` | 管理 NPU↔NVMe SSD：`launch_d2s` / `wait_d2s_and_release` / `launch_s2d` / `wait_s2d_finished` |
| SwapManager | `OnlineTrainer/swap_manager/swapManager.py` | `SwapManager`、`EventPool` | `create_swap_tensor[_ssd]` 创建迁移对象；`EventPool` 复用 `torch.npu.Event`；所有拷贝在独立 `prefetch_stream` 上执行 |
| NVMe Backend | `OnlineTrainer/swap_manager/npu_nvme_backend.py` | `NPUNVMEBackend` | 封装 public 分支 C API：`npu_nvme_init`、`npu_nvme_write_batch`、`npu_nvme_read_batch`；SSD 路径用 `ThreadPoolExecutor` 包装为异步 Future |
| Hook 调度 | `OnlineTrainer/swap_manager/hook.py` | `HookManager` | 根据 `prefetch.config` 自动注册 forward_pre_hook / forward_hook / full_backward_hook；按事件类型分发 `wait_d2h`/`d2h`/`wait_h2d`/`h2d` 或 SSD 对应事件 |
| 事件类型 | `OnlineTrainer/swap_manager/hook.py` | `extract` / `d2h` / `wait_d2h` / `h2d` / `wait_h2d` / `d2s` / `wait_d2s` / `s2d` / `wait_s2d` | 描述张量从 `In_gpu` → `In_cpu`/`In_ssd` → `In_gpu` 的状态转移，供 PPT 状态机图使用 |

---

## 四、第四部分修改要求

### 页1：性能对比（已有，微调）

保留原 PPT 柱状图，但增加标注：
- L0：+5.5% 时间，-11.7% 显存（ResNet152）
- L1：2.22× 时间，-33.0% 显存（ResNet152）
- 结论：L0 极小开销换显著节省；L1 显存压缩媲美 MindSpeed 且时间更优

---

### 页2：专利页（新增）

**标题**：科研成果与知识产权

**内容要求**：
- 预留空白区域，格式与 PPT 整体风格一致
- 标注："已申请专利：面向神经网络训练的生命周期感知异步张量迁移方法"
- 下方留空，供用户后续填写专利号、申请日期等信息

**格式要求**：
- 与 PPT 模板字体、颜色、布局保持一致
- 居中排版，留出 60% 页面空间供手写/后续编辑

---

页3：后续工作与预期目标
标题：后续工作与预期目标
内容要求：
一、策略完善与系统验证
[ ] 完成 L2 自适应融合事件生成策略的实现与测试
[ ] 补充 NVIDIA 显卡（CUDA）对比测试，验证跨平台适应性
[ ] 完善离线分析器对动态图（控制流）的支持
二、显存分配协同优化
[ ] 生命周期感知的 Pool 内静态地址规划
思路：受 STAlloc 时空规划思想启发，将离线分析获取的张量生命周期信息注入显存分配器，对迁移向量 Pool 进行静态地址规划，实现 Pool 内零碎片分配
平台约束：昇腾 910B 的 aclrtReserveMemAddress + aclrtMapMem 支持虚拟地址预留与按需映射，但需验证 2MB 对齐约束及 PyTorch 兼容性
验证路径：
VMM 最小原型：验证 aclrtReserveMemAddress + aclrtMapMem 在 910B 上可用，且 PyTorch tensor 可绑定 VMM 地址
Pool 静态规划：对典型迁移向量做离线偏移规划，连续运行多迭代验证碎片率
集成验证：对比加入静态规划前后的 OOM 点与碎片率
三、场景拓展与生态建设
[ ] 探索多卡训练场景下的分布式迁移调度
[ ] 发表相关学术论文 1 篇
[ ] 形成可开源的昇腾 DNN 训练显存优化工具包
[ ] 将生命周期分析与显存分配协同优化思想拓展至昇腾 LLM 训练场景

---

## 五、代码实现索引（已读取，PPT agent 可直接引用）

本文档中所有涉及代码的部分已完成读取并给出对应关系，后续 PPT agent **无需再读代码**，直接按以下索引和正文中的“代码实现对应”表格生成 PPT 内容即可。

| PPT 内容 | 实际代码来源 | 关键类/函数/文件 | 已提取到正文的位置 |
|---------|------------|------------------|------------------|
| 离线分析流程图 | `OfflineReducer/src` | `main.cc`、`ast.cc`、`analysis.cc`（`Model::Analysis`、`layer_*_pass_*`、`init_hook_nodes`、`tensor_*_pass_*`） | 第三部分页2「代码实现对应」 |
| 昇腾特化标注 | `OfflineReducer/src/analysis.cc` | `layer_second_pass_scheduling_kernels_ascend()`、`A_makeLoss`、2N Hook_Node 生成 | 第三部分页2「昇腾特化内容」 |
| L0 算法伪代码 | `OfflineReducer/src/analysis.cc`、`simulationUtils.h`、`simulationEvents.cc` | `DataMovementHint`、`enum MigPolicy { DEEPUM, OURS }`、`OURS`/`AGGRESSIVE`/`UNLIMITED` 策略 | 第三部分页5「代码实现对应」 |
| 事件类型与状态机 | `OnlineTrainer/swap_manager/hook.py`、`swapManager.py` | `extract` / `d2h` / `wait_d2h` / `h2d` / `wait_h2d` / `d2s` / `wait_d2s` / `s2d` / `wait_s2d` | 第三部分页8「代码实现对应」 |
| SwapManager 架构 | `OnlineTrainer/swap_manager/swapManager.py`、`npu_nvme_backend.py` | `SwapTensor`、`SwapTensorSSD`、`EventPool`、`SwapManager`、`NPUNVMEBackend` | 第三部分页8「代码实现对应」 |

---

## 六、交付物清单

| 交付物 | 位置 | 格式要求 |
|--------|------|---------|
| 离线分析流程图 | 第三部分页2 | 横向流程图，含 6 个步骤，标注昇腾特化 |
| L0 算法伪代码 | 第三部分页5 | 标准 Algorithm 环境，含输入输出和注释 |
| 专利页格式 | 第四部分页2 | 与 PPT 模板一致，留空 60% |
| 后续工作页 | 第四部分页3 | 分近期/中期/预期三级 |

---

以上修改要求请按页逐一执行，保持 PPT 整体风格一致。
```