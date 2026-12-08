# FusionStor 离线迁移调度批量测试脚本

## 1. 脚本位置

- 主脚本：`/home/user8/FusionStor/test_offline_migration.py`
- 说明文档：`/home/user8/FusionStor/test_offline_migration.md`

## 2. 功能概述

该脚本对多组 **batch size** 与 **输入分辨率** 自动生成配置文件，并顺序驱动以下三个阶段：

1. **OfflineReducer 纯分析**：生成层信息（`layers_end.config`、`tensors.config`、`tensor_lifecycle.txt`）。
2. **OnlineTrainer 预采样**：基于 `layers_end.config` 测量每层前向/反向时间，生成 `hook_profiling.txt`。
3. **OfflineReducer 事件生成**：加载 `hook_profiling.txt`，生成迁移事件表 `prefetch.config`、`mem_estimate.config`。

**共享机制**：同一个 `batch_size + 输入分辨率 + 显存预算` 下，不同 `policy`（如 `AscendHook` 和 `UNLIMITED`）会共享纯分析和 pre-profiling 结果，避免重复采样。

最后脚本会解析上述产物，统计迁移效果与显存阈值，输出 `summary.csv` 与 `summary.json`。

**注意**：脚本不启动真实训练。

## 3. 前置条件

- `OfflineReducer/src/gpg` 已编译（在 `OfflineReducer/src` 下执行 `make`）。
- OnlineTrainer 的 NPU 环境可用（用于 pre-profiling）。
- Python 3.7+，标准库即可（`argparse`, `csv`, `json`, `subprocess` 等）。

## 4. 快速开始

### 4.1 默认矩阵

```bash
cd /home/user8/FusionStor
python3 test_offline_migration.py
```

默认测试：

| 模型 | Batch Sizes | 分辨率 | 策略 |
|------|-------------|--------|------|
| ResNet152 | 64, 128, 256 | 224×224 | AscendHook, UNLIMITED |
| InceptionV3 | 64, 128, 256 | 299×299 | AscendHook, UNLIMITED |

### 4.2 仅生成配置（不执行）

```bash
python3 test_offline_migration.py --dry-run --models ResNet152 --batch-sizes 64 128
```

### 4.3 自定义数据规模

```bash
python3 test_offline_migration.py \
    --models ResNet152 \
    --batch-sizes 64 128 256 512 \
    --input-heights 224 299 \
    --input-widths 224 299 \
    --policies AscendHook UNLIMITED
```

### 4.4 仅跑离线分析（跳过 pre-profiling，复用已有 hook_profiling.txt）

```bash
python3 test_offline_migration.py \
    --models ResNet152 \
    --batch-sizes 128 \
    --skip-pre-profiling
```

此时脚本期望在每个组合的 `combo_dir/hook_profiling.txt` 找到预采样结果。

## 5. 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--models` | `ResNet152 InceptionV3` | 测试模型列表 |
| `--batch-sizes` | `64 128 256` | batch size 列表 |
| `--input-heights` | 模型默认值 | 输入高度列表；为空则使用模型默认 |
| `--input-widths` | 模型默认值 | 输入宽度列表；为空则使用模型默认 |
| `--policies` | `AscendHook UNLIMITED` | 迁移策略列表 |
| `--gpu-memory-gb` | `12` | GPU/NPU 显存预算列表 (GB) |
| `--device` | `7` | pre-profiling 使用的 NPU 设备号 |
| `--python` | `sys.executable` | 执行 pre-profiling 的 Python 解释器 |
| `--pre-profiling-runs` | `1` | 正式测量次数 |
| `--pre-profiling-warmup` | `1` | 预热次数 |
| `--gpg-timeout` | `1800` | gpg 单阶段超时（秒） |
| `--pre-profiling-timeout` | `3600` | pre-profiling 超时（秒） |
| `--output-dir` | `test_results_offline_migration` | 结果输出目录 |
| `--skip-pre-profiling` | False | 跳过 pre-profiling，复用已有 hook_profiling.txt |
| `--dry-run` | False | 仅生成配置文件，不执行 gpg/pre-profiling |

## 6. 输出目录结构

同一个 `batch_size + 输入分辨率 + 显存预算`（scale）下的不同 `policy` 会**共享**纯分析和 pre-profiling 结果。

```text
test_results_offline_migration/
├── args.json
├── summary.csv
├── summary.json
└── <model>/
    └── b<batch>_h<H>_w<W>_g<gpu_gb>/          # scale 目录，按模型/规模组织
        ├── offline_pure.config               # 纯分析配置（共享）
        ├── pure/                             # 纯分析输出（共享）
        │   ├── statistics/
        │   │   ├── layers_end.config
        │   │   ├── tensors.config
        │   │   └── ...
        │   └── tensor_lifecycle.txt
        ├── pre_profiling/                    # pre-profiling 输出（共享）
        │   ├── layers.config                 # 拷贝自 pure/statistics/layers_end.config
        │   ├── hook_profiling.txt
        │   └── module_profiling.txt
        └── <policy>/                         # 策略目录，每个策略独立
            ├── offline_event.config          # 事件生成配置
            └── event/                        # 事件生成输出
                ├── statistics/
                │   ├── prefetch.config
                │   ├── mem_estimate.config
                │   └── ...
                └── tensor_lifecycle.txt
```

## 7. 汇总指标说明

`summary.csv` / `summary.json` 包含以下字段：

- **model / batch_size / input_H / input_W / policy / gpu_memory_gb**：测试配置。
- **total_tensors / total_tensor_gb**：张量总数与总大小（GB）。
- **weight_tensors / weight_tensor_bytes / non_weight_tensors / non_weight_tensor_bytes**：权重与非权重张量统计。
- **lifecycle_tensors / total_hidden_intervals / total_hidden_duration_us**：有隐藏间隔的张量数、隐藏间隔总数、总隐藏时长。
- **total_fwd_time_us / total_bwd_time_us / total_hook_time_us**：pre-profiling 得到的总前向/反向/总时间。
- **total_global_gb**：全局张量总大小（来自 mem_estimate.config）。
- **target_gpu_gb / peak_gpu_gb / min_gpu_bytes**：目标显存、峰值显存、最低显存。
- **hooks_exceeding_target**：超过目标显存的 Hook 点数量。
- **memory_reduction_ratio**：`(1 - peak_gpu / total_global)`，反映离线分析预计的峰值显存降低比例。
- **total_events / unique_tensors_migrated**：迁移事件总数、涉及的不同张量数。
- **event_counts 中的事件类型**：
  - `extract`：Not_Known → In_gpu
  - `d2h`：In_gpu → In_cpu
  - `wait_d2h`：In_cpu → In_cpu
  - `h2d`：In_cpu → In_gpu
  - `wait_h2d`：In_gpu → In_gpu（preceded by h2d）
  - `d2s`：In_gpu → In_ssd
  - `wait_d2s`：In_ssd → In_ssd
  - `s2d`：In_ssd → In_gpu
  - `wait_s2d`：In_gpu → In_gpu（preceded by s2d）

## 8. 故障排查

### 8.1 gpg 阶段失败

如果 `OfflineReducer/src/gpg` 解析模型文件时崩溃，脚本会记录错误并继续下一个组合。常见原因：

- 模型拓扑文件格式不兼容当前 `gpg` 版本。
- 输入分辨率或 batch size 导致内存不足。

可先用 `--dry-run` 检查生成的 `.config` 是否正确。

### 8.2 pre-profiling 阶段失败

- 确认 NPU 可用：`npu-smi info`。
- 确认 Python 解释器能导入 `torch_npu`：
  ```bash
  /usr/bin/python -c "import torch; import torch_npu; print(torch.npu.is_available())"
  ```
- 若使用非默认解释器，通过 `--python` 指定。

### 8.3 跳过 pre-profiling 时事件生成失败

确保 `--skip-pre-profiling` 对应的 scale 目录下存在：

```text
test_results_offline_migration/<model>/b<batch>_h<H>_w<W>_g<gpu_gb>/pre_profiling/hook_profiling.txt
```

格式为：

```text
hook_id|fwd_time_us|bwd_time_us|module_name|layer_type
```

## 9. 扩展建议

- 增加更多模型：在 `MODEL_SPECS` 字典中添加模型规格。
- 自定义系统参数：修改 `CONFIG_TEMPLATE` 中的带宽、延迟、SSD 参数。
- 增加策略：在 `--policies` 参数中传入 OfflineReducer 支持的策略名（如 `AGGRESSIVE`、`DEEPUM` 等）。
