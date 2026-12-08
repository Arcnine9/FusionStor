# 寻找适合目标显存的 bhw 设置

## 脚本位置

- 主脚本：`/home/user8/FusionStor/find_bhw_for_memory.py`
- 说明文档：`/home/user8/FusionStor/find_bhw_for_memory.md`

## 功能概述

对给定模型，在 `batch_size / height / width` 网格中自动搜索，找到满足以下条件的设置：

- **优化前**总显存需求（`total_global_gb`）**略高于**目标阈值（说明不迁移会 OOM）
- **优化后**峰值显存（`peak_gpu_gb`）**略低于**目标阈值（说明迁移后刚好能装下）

默认使用 `UNLIMITED` 策略以追求最大显存压缩。

## 关于 GPU 显存阈值的设置

> 不需要把 `GPU_memory_size_GB` 设成 0。

- `GPU_memory_size_GB=0` 不是合理配置，可能导致离线分析器行为异常或除零。
- 如果目标是 **最大显存压缩**，应该选择策略 `UNLIMITED`，并把 `GPU_memory_size_GB` 设成实际可用显存（例如 54GB）。`UNLIMITED` 会忽略时间约束、尽可能多地把张量卸载出去。
- `AscendHook` 是保守策略，只卸载能被计算完全覆盖的迁移，压缩幅度通常小于 `UNLIMITED`。

本脚本会把 `--target-gb` 同时作为：
- 离线分析配置里的 `GPU_memory_size_GB`
- 搜索评分的目标阈值

## 快速开始

### 示例：为 ResNet152 在 54GB 阈值下搜索

```bash
cd /home/user8/FusionStor
python3 find_bhw_for_memory.py \
    --model ResNet152 \
    --target-gb 54 \
    --batch-sizes 64 128 256 512 \
    --input-heights 224 256 \
    --input-widths 224 256
```

### 示例：为 InceptionV3 在 54GB 阈值下搜索

```bash
python3 find_bhw_for_memory.py \
    --model InceptionV3 \
    --target-gb 54 \
    --batch-sizes 64 128 256 \
    --input-heights 299 384 \
    --input-widths 299 384
```

## 搜索流程

对每个候选 `(batch, height, width)`：

1. **纯分析（快速筛选）**：运行 `gpg` 纯分析模式，得到张量总规模。
   - 如果总规模远小于目标阈值，直接跳过（不需要迁移也能装下）。
   - 否则进入下一步。
2. **Pre-profiling**：基于 `layers_end.config` 测量每层时间，生成 `hook_profiling.txt`。
   - 同 scale 的多个策略会共享此结果。
3. **事件生成**：运行 `gpg` 事件生成模式（默认 `UNLIMITED`），得到 `prefetch.config` 和 `mem_estimate.config`。
4. **评分**：按以下规则打分：
   - 硬性约束：`total_global_gb > target_gb` 且 `peak_gpu_gb < target_gb`
   - 越接近阈值越好（优化前略高、优化后略低）

## 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | 必填 | `ResNet152` 或 `InceptionV3` |
| `--target-gb` | 必填 | 目标 GPU 显存阈值（GB），例如 54 |
| `--batch-sizes` | `64 128 256` | batch size 搜索空间 |
| `--input-heights` | 模型默认值 | 输入高度搜索空间 |
| `--input-widths` | 模型默认值 | 输入宽度搜索空间 |
| `--policies` | `UNLIMITED` | 迁移策略列表 |
| `--device` | `7` | pre-profiling 使用的 NPU 设备号 |
| `--python` | `sys.executable` | 执行 pre-profiling 的 Python 解释器 |
| `--pre-profiling-runs` | `1` | 正式测量次数 |
| `--pre-profiling-warmup` | `1` | 预热次数 |
| `--gpg-timeout` | `1800` | gpg 单阶段超时（秒） |
| `--pre-profiling-timeout` | `3600` | pre-profiling 超时（秒） |
| `--output-dir` | `test_results_find_bhw_<model>_<target_gb>` | 结果输出目录 |
| `--top-k` | `10` | 输出评分最高的前 K 个候选 |
| `--no-filter` | False | 禁用快速筛选，对所有候选都跑完整流程 |

## 输出目录结构

```text
test_results_find_bhw_ResNet152_54/
├── args.json
├── find_bhw_results.csv
├── find_bhw_results.json
└── ResNet152/
    └── b<batch>_h<H>_w<W>_g54/
        ├── pure/                          # 纯分析输出
        ├── pre_profiling/                 # pre-profiling 输出
        └── UNLIMITED/
            └── event/                     # 事件生成输出
```

## 结果说明

`find_bhw_results.csv` 按评分排序，主要字段：

- `rank`：排名
- `batch_size / input_H / input_W`：候选设置
- `total_global_gb`：优化前总显存需求
- `peak_gpu_gb`：优化后峰值显存
- `target_gpu_gb`：目标显存阈值
- `memory_reduction_gb`：显存压缩量（GB）
- `memory_reduction_ratio`：显存压缩比例
- `total_events`：迁移事件总数
- `unique_tensors_migrated`：迁移张量数

## 使用建议

1. **先大范围粗搜**：用较大的 batch 步长、较少的分辨率，快速定位可行区间。
2. **再小范围精搜**：在可行区间附近加密 batch 和分辨率。
3. **多策略对比**：把 `--policies UNLIMITED AscendHook` 都加上，看保守策略是否也能满足目标。
4. **注意时间成本**：pre-profiling 是每个候选最耗时的部分。默认的快速筛选会跳过总显存远小于阈值的候选，显著减少 NPU 占用时间。如需对所有候选完整评估，加 `--no-filter`。
