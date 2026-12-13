# FusionStor 项目架构与关键知识

> 更新时间：2026-08-18
> 范围：/home/user8/FusionStor，功能相关仅 `OnlineTrainer/` 与 `OfflineReducer/`

---

## 1. 项目定位

FusionStor 是一个面向 **昇腾 NPU** 的 DNN 训练显存优化框架原型，核心思路是：
- **离线分析（OfflineReducer）**：在训练开始前，基于模型拓扑、张量生命周期、层时间预采样，计算 tensor 迁移调度方案（prefetch.config / mem_estimate.config）。
- **在线执行（OnlineTrainer）**：在真实 PyTorch 训练中通过 Module Hook 拦截各层输出，按离线方案把张量异步迁移到 CPU/SSD，降低 NPU 峰值显存。

目标：让大 batch / 大模型在显存受限的 NPU 上能跑起来，代价是迁移/预取带来的时间开销。

---

## 2. 目录结构

```
/home/user8/FusionStor/
├── OnlineTrainer/              # 在线训练 + 迁移执行
│   ├── train.py                # 主训练入口
│   ├── swap_manager/           # 张量迁移核心
│   │   ├── swapManager.py      # SwapTensor / SwapTensorSSD / SwapManager
│   │   ├── hook.py             # HookManager，按 prefetch.config 注册模块 hook
│   │   ├── module_transfer.py  # FX 转换：把函数式算子替换成可 hook 的 nn.Module
│   │   └── npu_nvme_backend.py # NPU-NVMe 后端封装（public 分支 API）
│   ├── pre_profiling/          # 层时间预采样
│   │   └── pre_profiling_v2.py # 测量每层前向/反向时间，输出 hook_profiling.txt
│   ├── mem_profiler.py         # batch 级显存采样
│   ├── ResNet_config.yaml      # ResNet 训练配置示例
│   ├── Inception_config.yaml   # InceptionV3 配置示例
│   └── tests/                  # 本体功能完成后的新增测试脚本（无需重点维护）
├── OfflineReducer/             # 离线分析器（G10 改进版）
│   ├── src/                    # C++ 源码，编译产物 gpg
│   ├── results/                # 历史分析结果
│   └── resources/              # 配置生成、批量运行脚本
├── find_bhw_for_memory.py      # 搜索满足显存阈值的 batch/height/width 组合
├── test_offline_migration.py   # 离线分析 + pre-profiling + 事件生成批量驱动
└── Test_DNNrepetition/         # 新增：DNN 训练重复性验证实验
```

---

## 3. 核心模块

### 3.1 OfflineReducer（离线分析器）

- **入口**：`OfflineReducer/src/gpg <config>`
- **输入**：
  - 模型拓扑（PyTorch trace 或手动定义）
  - 层时间：`hook_profiling.txt`，格式 `hook_id|fwd_us|bwd_us|module|type`
  - 系统参数：NPU 显存预算、CPU/SSD 带宽与延迟等
- **输出**：
  - `layers_end.config`：层信息
  - `tensors.config`：张量信息
  - `tensor_lifecycle.txt`：张量 birth/death
  - `prefetch.config`：迁移事件表（`Issued Time ... Tensor ... From ... To ... tag ...`）
  - `mem_estimate.config`：显存估算
- **关键能力**：
  - 张量生命周期分析（tensor vitality analysis）
  - 智能迁移调度：决定哪个 tensor 在何时迁移到 CPU/SSD，何时预取回 NPU
  - 策略：`AscendHook`（L0，只迁移能被计算掩盖的向量）、`UNLIMITED`（L1，最大压缩）、`L2`（自适应，按显存收益/同步等待比选择候选，并受 `extra_wait_budget_ratio` 总等待预算约束）等

### 3.2 OnlineTrainer（在线训练）

- **入口**：`train.py --config <yaml>`
- **支持的模型**：`ResNet18/34/50/101/152`、`InceptionV3`
- **数据**：默认 `torchvision.datasets.CIFAR10`
- **训练流程**：
  1. 加载配置、设置 NPU device
  2. 构建模型；若启用向量迁移，对 ResNet152/InceptionV3 做 FX 转换
  3. 可选 pre-profiling
  4. 实例化 `SwapManager` + `HookManager`
  5. 正常训练循环：zero_grad → forward → loss → backward → step
  6. 每 batch 结束调用 `swap_manager.clear()` 并同步 NPU

### 3.3 swap_manager

#### SwapTensor / SwapTensorSSD

- 单个 tensor 的迁移状态机：
  - CPU 路径：`init → d2h → host → h2d → device`
  - SSD 路径：`init → d2s → ssd → s2d → device`
- 使用 `torch.npu.Event` 做异步同步
- 释放显存通过 `tensor.data.untyped_storage().resize_(0)`
- 恢复时 `resize_(storage_size)` 并 copy_ 回数据

#### SwapManager

- 管理事件池 `EventPool`、后台 Stream、CPU buffer、SSD backend
- 对外提供 `swap_tensor`、`swap_tensor_ssd` 等接口
- `clear()` 在每 batch 结束时清理状态

#### HookManager

- 读取 `prefetch.config`，按时间顺序建立 `time → module_name` 映射
- 在 `OP_MAP` 匹配的模块上注册 forward hook / backward hook
- forward hook：执行 extract / d2h / d2s（把 tensor 迁出 NPU）
- pre_forward hook：执行 wait_d2h / wait_d2s（确保数据就绪）
- backward hook：执行 h2d / s2d（把 tensor 迁回 NPU）
- 区分 FWD/BWD：通过 `issued_time` 与探测得到的 `fwd_end_time` 分界

#### module_transfer

- 用 `torch.fx` 把 `F.relu`、`out+identity`、`F.max_pool2d` 等函数式算子替换为可 hook 的自定义 `nn.Module`（`ReLU`, `Add`, `Cat`, `MaxPool2d`, `AvgPool2d`）
- 这样 HookManager 才能在这些位置也插入迁移逻辑

### 3.4 pre_profiling

- 输入：`layers_end.config`
- 输出：`hook_profiling.txt`（供 OfflineReducer 用）、`module_profiling.txt`（详细调试）
- 做法：
  1. 探测阶段：注册 forward hook，跑一遍前向，建立 `hook_id → module_name` 映射
  2. 对每个 layer 单独创建虚拟输入，使用 `torch.npu.Event` 分离测量前向和纯反向时间（无参数层也测反向）
  3. 输出均值与原始样本；可用 `timing_fit.py` 做 median/MAD 异常值剔除，并按整步 profiler 时间校准

---

## 4. PyTorch NPU（昇腾）使用方法

环境已安装：
- `torch==2.1.0`
- `torch_npu==2.1.0.post8`
- CANN 版本 223
- 8 张 NPU 可用

### 4.1 常用 API

```python
import torch
import torch_npu

# 设置/查询 NPU
torch.npu.is_available()      # True
torch.npu.device_count()      # 8
torch.npu.set_device(0)       # 设置当前进程使用 npu:0
device = torch.device("npu:0")

# 同步与显存
torch_npu.npu.synchronize()
torch_npu.npu.empty_cache()
torch_npu.npu.set_per_process_memory_fraction(0.8, device=0)

# Stream 与 Event（用于异步迁移）
stream = torch.npu.Stream(device=0)
event = torch.npu.Event(enable_timing=True)
with torch.npu.stream(stream):
    event.record(stream)
torch.npu.current_stream().wait_event(event)

# 计时（NPU 是异步设备，必须用 Event 而不是 time.perf_counter）
start = torch.npu.Event(enable_timing=True)
end = torch.npu.Event(enable_timing=True)
start.record()
model(x)
end.record()
torch.npu.synchronize()
elapsed_ms = start.elapsed_time(end)
```

### 4.2 环境变量/启动

- 使用前通常需要 source CANN 环境：
  ```bash
  source /home/user8/Ascend/ascend-toolkit/set_env.sh
  ```
- `torch`/`torch_npu` 安装在系统 Python `/usr/local/lib64/python3.9/site-packages`，对应解释器 `/usr/bin/python`
- sudo 场景下仍用 `/usr/bin/python`，conda 环境找不到这些包

### 4.3 NPU 训练注意事项

1. **异步性**：kernel 提交后不会立即执行，测量时间必须用 `torch.npu.Event` 或显式 `synchronize()`
2. **确定性**：固定种子用 `torch.manual_seed(...)`，模型权重/输入初始化走 CPU RNG
3. **显存释放**：NPU 显存不会被 Python GC 自动回收，训练结束后调 `torch_npu.npu.empty_cache()`
4. **信号处理**：捕获 SIGINT 时同步并清理，避免设备异常

---

## 5. 关键流程

### 5.1 完整工作流（离线 + 在线）

```text
1. OfflineReducer 纯分析
   model trace + system config  →  layers_end.config / tensors.config / tensor_lifecycle.txt

2. OnlineTrainer pre_profiling
   layers_end.config  →  逐层测 fwd/bwd 时间  →  hook_profiling.txt

3. OfflineReducer 事件生成
   hook_profiling.txt + system config  →  prefetch.config / mem_estimate.config

4. 真实训练
   train.py + prefetch.config  →  HookManager 在线迁移  →  降低峰值显存
```

### 5.2 向量迁移（在线）数据流

```text
Forward: module 输出 tensor
         → forward hook: copy 到 CPU buffer (d2h) 或 SSD (d2s)
         → 可选 resize_(0) 释放 NPU storage

Backward: 该 tensor 被 backward 需要前
         → backward hook / pre_forward hook: 从 CPU/SSD 读回 (h2d/s2d)
         → 继续反向传播
         → 末次消费后按离线 release 事件立即 resize_(0)，不再保留到 batch 结束
```

核心约束：**必须在 tensor 被前向消费完之后、反向需要之前完成迁出/迁入**，否则破坏计算图。

---

## 6. 实验约定

- 新增实验统一放在 `/home/user8/FusionStor/Test_DNNrepetition/`，与本体代码解耦
- 本体功能完成后的测试脚本（`tests/`, `run_*.sh`）可视需求忽略
- 在 NPU 上跑实验时：
  - 使用 `/usr/bin/python`
  - source CANN 环境
  - 计时用 `torch.npu.Event(enable_timing=True)`
  - 固定 `torch.manual_seed` 保证可复现

---

## 7. 记忆锚点

- `npu-nvme` 仓库 public 分支产物在 `/home/user8/npu-nvme/install/`，`build_out/` 是指向 `install/` 的符号链接
- `swap_manager/npu_nvme_backend.py` 已适配 public 分支 API 前缀 `npu_nvme_*`
- `UNLIMITED` 策略追求最大显存压缩，`AscendHook` 策略保守
- 不要在前向仍需要 tensor 时 `resize_(0)`
- restore 必须写回原 tensor 对象，不能返回新 tensor（保持 grad_fn/version）

---

## 8. 统一语义入口（teraio-lifecycle）

新增一条与模型专用 AST 并行的流程：

```text
OnlineTrainer 整模型采样
  → <rank>/semantics.in + semantics.meta.json
  → OfflineReducer semantics_input_file
  → tensor_lifecycle.txt / prefetch.config / migration_plan.txt
  → HookManager + InMigrationInfo 在线执行
```

`semantics.in` 显式记录 tensor 大小、实际使用 kernel、kernel 时间和 loss 边界；只有 flag=1 参与生命周期。全局向量支持跨迭代 looped interval，多 rank 文件保持独立。`migration_plan.txt` 为 launch 增加 `barrier_end_time`，运行时合并重复迁移、在消费者前等待，并在计划缺失时按需恢复。旧模型解析和旧事件格式均保留。

详细协议见 `OfflineReducer/docs/SEMANTICS_AND_MIGRATION_PLAN.md`。
