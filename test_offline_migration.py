#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
FusionStor 离线迁移调度批量测试脚本

自动化完成以下流程：
1. 对多组 batch size / 输入分辨率 / 策略自动生成 OfflineReducer 配置。
2. 纯分析模式生成层信息（layers_end.config 等）。
3. OnlineTrainer pre-profiling 生成 hook_profiling.txt。
4. OfflineReducer 事件生成模式生成 prefetch.config / mem_estimate.config。
5. 解析上述产物，统计迁移效果与显存阈值，输出 CSV/JSON 汇总。

不包含真实训练执行。
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# --------------------------- 路径常量 ---------------------------
FUSIONSTOR_ROOT = Path(__file__).resolve().parent
OFFLINE_REDUCER = FUSIONSTOR_ROOT / "OfflineReducer"
ONLINE_TRAINER = FUSIONSTOR_ROOT / "OnlineTrainer"
PRE_PROFILING_DIR = ONLINE_TRAINER / "pre_profiling"
GPG = OFFLINE_REDUCER / "src" / "gpg"

# --------------------------- 模型规格 ---------------------------
MODEL_SPECS = {
    "ResNet152": {
        "family_flag": "is_resnet",
        "model_file": OFFLINE_REDUCER / "data" / "ResNet" / "model_info_ResNet152.txt",
        "pre_profiling_model": "resnet152",
        "default_H": 224,
        "default_W": 224,
    },
    "InceptionV3": {
        "family_flag": "is_inception",
        "model_file": OFFLINE_REDUCER / "data" / "Inception" / "Inceptionv3.txt",
        "pre_profiling_model": "inception_v3",
        "default_H": 299,
        "default_W": 299,
    },
}

# --------------------------- OfflineReducer 配置模板 ---------------------------
CONFIG_TEMPLATE = """output_folder           {output_folder}
is_simulation           1

batch_size              {batch_size}
input_H                 {input_H}
input_W                 {input_W}
num_threads             128
{family_flag}           1

nn_model_input_file     {model_file}
stat_output_file        sim_result
is_UVM                  1
use_prefetch            1
eviction_policy         LRU

pure_analysis_mode      {pure_analysis_mode}

{hook_profiling_block}

migration_policy        {migration_policy}
can_offload_global_weight 0
can_get_unknown_tensor  0

system_latency_us       45
CPU_PCIe_bandwidth_GBps 17.5
CPU_memory_line_GB      128

GPU_memory_size_GB      {gpu_memory_gb}
GPU_frequency_GHz       1.0
GPU_PCIe_bandwidth_GBps 17.5
GPU_malloc_uspB         0.0000005
GPU_free_uspB           0

SSD_PCIe_bandwidth_GBps 3.2
SSD_read_latency_us     12
SSD_write_latency_us    16
SSD_latency_us          20

PCIe_latency_us         3
PCIe_batch_size_page    64

delta_parameter         1
extra_wait_budget_ratio {extra_wait_budget_ratio}
"""


# --------------------------- 数据结构 ---------------------------
@dataclass
class StageResult:
    name: str
    success: bool
    duration_sec: float = 0.0
    error: str = ""


@dataclass
class CombinationResult:
    model: str
    batch_size: int
    input_H: int
    input_W: int
    policy: str
    gpu_memory_gb: int
    stages: List[StageResult] = field(default_factory=list)

    # 张量规模
    total_tensors: int = 0
    total_tensor_bytes: int = 0
    weight_tensors: int = 0
    weight_tensor_bytes: int = 0
    non_weight_tensors: int = 0
    non_weight_tensor_bytes: int = 0

    # 生命周期
    lifecycle_tensors: int = 0
    total_hidden_intervals: int = 0
    total_hidden_duration_us: float = 0.0

    # 预采样
    total_fwd_time_us: float = 0.0
    total_bwd_time_us: float = 0.0
    total_hook_time_us: float = 0.0

    # 显存阈值
    total_global_bytes: int = 0
    target_gpu_bytes: int = 0
    peak_gpu_bytes: int = 0          # 迁移后峰值（来自 mem_estimate）
    baseline_peak_bytes: int = 0     # 仅预分配/释放、无迁移时的峰值（作为比较基线）
    natural_peak_bytes: int = 0      # 无迁移时的自然峰值（来自 tensor_lifecycle）
    min_gpu_bytes: int = 0
    hooks_exceeding_target: int = 0
    estimated_stall_us: float = 0.0
    wait_budget_us: float = 0.0
    max_single_stall_us: float = 0.0
    stalled_tensors: int = 0

    # 迁移事件
    total_events: int = 0
    event_counts: Dict[str, int] = field(default_factory=dict)
    unique_tensors_migrated: int = 0

    # 剪枝
    pruned: bool = False
    prune_reason: str = ""

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["peak_gpu_gb"] = round(self.peak_gpu_bytes / (1024 ** 3), 4)
        d["natural_peak_gb"] = round(self.natural_peak_bytes / (1024 ** 3), 4)
        d["target_gpu_gb"] = round(self.target_gpu_bytes / (1024 ** 3), 4)
        d["total_global_gb"] = round(self.total_global_bytes / (1024 ** 3), 4)
        d["total_tensor_gb"] = round(self.total_tensor_bytes / (1024 ** 3), 4)
        # 真正的显存峰值降低：基线（仅预分配/释放） -> 迁移后
        # 基线峰值：让 GPU_memory_size_GB 极大，使得分析器只跑第一阶段、不生成迁移事件
        d["baseline_peak_gb"] = round(self.baseline_peak_bytes / (1024 ** 3), 4)
        d["original_peak_gb"] = d["baseline_peak_gb"]
        d["migrated_peak_gb"] = d["peak_gpu_gb"]
        d["peak_reduction_gb"] = round(
            (self.baseline_peak_bytes - self.peak_gpu_bytes) / (1024 ** 3), 4
        )
        d["peak_reduction_ratio"] = (
            round(1 - self.peak_gpu_bytes / self.baseline_peak_bytes, 4)
            if self.baseline_peak_bytes > 0 else 0.0
        )
        d["pruned"] = self.pruned
        d["prune_reason"] = self.prune_reason
        # 兼容旧字段
        d["memory_reduction_ratio"] = (
            round(1 - self.peak_gpu_bytes / self.total_global_bytes, 4)
            if self.total_global_bytes > 0 else 0.0
        )
        return d


# --------------------------- 工具函数 ---------------------------
def run_command(cmd: List[str], cwd: Path, timeout: Optional[int] = None,
                env: Optional[dict] = None, stdin=None) -> Tuple[int, str, str, float]:
    """运行外部命令，返回 (returncode, stdout, stderr, duration_sec)。"""
    import time
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            stdin=stdin,
        )
    except subprocess.TimeoutExpired as e:
        duration = time.perf_counter() - start
        return -1, e.stdout or "", e.stderr or "", duration
    duration = time.perf_counter() - start
    return proc.returncode, proc.stdout, proc.stderr, duration


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


# --------------------------- 解析函数 ---------------------------
def parse_tensors_config(path: Path) -> Dict[str, int]:
    """解析 tensors.config，返回张量规模统计。"""
    stats = {
        "total_tensors": 0,
        "total_tensor_bytes": 0,
        "weight_tensors": 0,
        "weight_tensor_bytes": 0,
        "non_weight_tensors": 0,
        "non_weight_tensor_bytes": 0,
    }
    if not path.exists():
        return stats

    size_re = re.compile(r"Size in byte:\s*(\d+)")
    weight_re = re.compile(r"Is weight \(global\)\?:\s*(\d+)")

    for line in path.read_text(encoding="utf-8").splitlines():
        size_m = size_re.search(line)
        weight_m = weight_re.search(line)
        if not size_m:
            continue
        size = int(size_m.group(1))
        is_weight = bool(weight_m and weight_m.group(1) == "1")
        stats["total_tensors"] += 1
        stats["total_tensor_bytes"] += size
        if is_weight:
            stats["weight_tensors"] += 1
            stats["weight_tensor_bytes"] += size
        else:
            stats["non_weight_tensors"] += 1
            stats["non_weight_tensor_bytes"] += size
    return stats


def parse_tensor_lifecycle(path: Path) -> Dict[str, float]:
    """解析 tensor_lifecycle.txt，返回生命周期统计。"""
    stats = {
        "lifecycle_tensors": 0,
        "total_hidden_intervals": 0,
        "total_hidden_duration_us": 0.0,
    }
    if not path.exists():
        return stats

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            hidden_num = int(parts[4])
        except ValueError:
            continue
        stats["lifecycle_tensors"] += 1
        stats["total_hidden_intervals"] += hidden_num
        # 解析 (start,end,duration) 元组
        for m in re.finditer(r"\(\s*\d+\s*,\s*\d+\s*,\s*([0-9.eE+-]+)\s*\)", line):
            try:
                dur = float(m.group(1))
                stats["total_hidden_duration_us"] += dur
            except ValueError:
                pass
    return stats


def parse_mem_estimate(path: Path) -> Dict[str, int]:
    """解析 mem_estimate.config，返回显存阈值统计。

    mem_estimate.config 包含两段显存曲线：
    1. pre-deallocation 后的曲线（基线，无迁移）：以 Hill mem 为峰值；
    2. First-time Offloading 后的曲线（有迁移）：以该段 HookID 最大值为峰值。
    """
    stats = {
        "total_global_bytes": 0,
        "target_gpu_bytes": 0,
        "baseline_peak_bytes": 0,  # 仅预分配/释放、无迁移时的峰值
        "peak_gpu_bytes": 0,       # 迁移后的峰值
        "min_gpu_bytes": 0,
        "hooks_exceeding_target": 0,
        "estimated_stall_us": 0.0,
        "wait_budget_us": 0.0,
        "max_single_stall_us": 0.0,
        "stalled_tensors": 0,
    }
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, OSError):
        return stats

    section = "preamble"
    baseline_values: List[int] = []
    migrated_values: List[int] = []

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        if line.startswith("[L2-SUMMARY]"):
            values = dict(re.findall(r"(\w+)=([0-9.eE+-]+)", line))
            for key in ("estimated_stall_us", "max_single_stall_us"):
                if key in values:
                    stats[key] = float(values[key])
            if "budget_us" in values:
                stats["wait_budget_us"] = float(values["budget_us"])
            if "stalled_tensors" in values:
                stats["stalled_tensors"] = int(float(values["stalled_tensors"]))
            continue

        if "Total global tensor size is:" in line:
            m = re.search(r"(\d+)\s*bytes", line)
            if m:
                stats["total_global_bytes"] = int(m.group(1))
            continue

        if "Target GPU memory line is:" in line:
            m = re.search(r"(\d+)\s*bytes", line)
            if m:
                stats["target_gpu_bytes"] = int(m.group(1))
            continue

        if "After pre-deallocation" in line:
            section = "pre_dealloc"
            continue

        if "Hill index is:" in line and section == "pre_dealloc":
            m = re.search(r"Hill mem is:\s*(\d+)", line)
            if m:
                stats["baseline_peak_bytes"] = int(m.group(1))
            continue

        if "After First-time Offloading" in line:
            section = "offloading"
            continue

        if "BW Estimation" in line:
            section = "bw_estimation"
            continue

        m = re.match(r"HookID\s*\d+:\s*(\d+)", line)
        if not m:
            continue
        val = int(m.group(1))
        if section == "pre_dealloc":
            baseline_values.append(val)
        elif section == "offloading":
            migrated_values.append(val)

    # Hill mem 是最权威的基线峰值；若解析失败则用第一段 HookID 最大值兜底
    if stats["baseline_peak_bytes"] == 0 and baseline_values:
        stats["baseline_peak_bytes"] = max(baseline_values)

    if migrated_values:
        stats["peak_gpu_bytes"] = max(migrated_values)
        stats["min_gpu_bytes"] = min(migrated_values)
        target = stats["target_gpu_bytes"]
        if target > 0:
            stats["hooks_exceeding_target"] = sum(1 for v in migrated_values if v > target)
    return stats


def parse_prefetch_config(path: Path) -> Dict:
    """解析 prefetch.config，返回迁移事件统计。

    通过追踪每个 tensor 的状态机，区分 wait_d2h/wait_d2s/wait_h2d/wait_s2d。
    """
    stats = {
        "total_events": 0,
        "event_counts": {},
        "unique_tensors_migrated": 0,
    }
    if not path.exists():
        return stats

    tensor_ids = set()
    tensor_state: Dict[int, str] = {}  # tensor_id -> 上一个位置状态

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(
            r"Issued Time:\s*\d+\s+Tensor:\s*(\d+)\s+From:\s*(\w+),\s*To:\s*(\w+)",
            line,
        )
        if not m:
            continue
        tensor_id = int(m.group(1))
        from_loc = m.group(2)
        to_loc = m.group(3)

        tensor_ids.add(tensor_id)
        stats["total_events"] += 1

        # 状态机推断具体事件类型
        key = classify_prefetch_event(from_loc, to_loc, tensor_state.get(tensor_id))
        tensor_state[tensor_id] = to_loc
        stats["event_counts"][key] = stats["event_counts"].get(key, 0) + 1

    stats["unique_tensors_migrated"] = len(tensor_ids)
    return stats


def classify_prefetch_event(from_loc: str, to_loc: str, prev_state: Optional[str]) -> str:
    """根据 From/To 和上一个状态推断事件类型。"""
    if from_loc == "Not_Known" and to_loc == "In_gpu":
        return "extract"
    if from_loc == "In_gpu" and to_loc == "In_cpu":
        return "d2h"
    if from_loc == "In_cpu" and to_loc == "In_cpu":
        return "wait_d2h"
    if from_loc == "In_cpu" and to_loc == "In_gpu":
        return "h2d"
    if from_loc == "In_gpu" and to_loc == "In_ssd":
        return "d2s"
    if from_loc == "In_ssd" and to_loc == "In_ssd":
        return "wait_d2s"
    if from_loc == "In_ssd" and to_loc == "In_gpu":
        return "s2d"
    if from_loc == "In_gpu" and to_loc == "Not_present":
        return "release"
    if from_loc == "In_gpu" and to_loc == "In_gpu":
        # 同位于 GPU 的 wait，需根据上一步判断是 wait_h2d 还是 wait_s2d
        if prev_state == "In_ssd":
            return "wait_s2d"
        return "wait_h2d"
    # 兜底：直接返回 From/To 描述
    return f"{from_loc}_to_{to_loc}"


def compute_target_gpu_bytes(gpu_memory_gb: int) -> int:
    """根据 OfflineReducer 规则计算目标显存阈值（GPU_memory_size_GB * 0.99）。"""
    return int(gpu_memory_gb * 0.99 * (1024 ** 3))


def compute_natural_peak_from_lifecycle(path: Path) -> int:
    """
    根据 tensor_lifecycle.txt 计算无迁移时的自然显存峰值。
    每个 tensor 在 [birth_kid, death_kid] 区间内占用显存，通过 sweep line 求最大并发量。
    """
    if not path.exists():
        return 0

    events = []  # (kid, delta_bytes)
    max_kid = 0

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            size = int(parts[1])
            birth = int(parts[2])
            death = int(parts[3])
        except ValueError:
            continue

        if birth >= 0:
            events.append((birth, size))
            if birth > max_kid:
                max_kid = birth
        # death == -1 表示一直存活到结束，不添加释放事件
        if death >= 0:
            # death_kid 是最后占用的 kid，因此从 death_kid + 1 开始释放
            release_kid = death + 1
            events.append((release_kid, -size))
            if release_kid > max_kid:
                max_kid = release_kid

    if not events:
        return 0

    events.sort(key=lambda x: x[0])
    current = 0
    peak = 0
    for _, delta in events:
        current += delta
        if current > peak:
            peak = current

    return peak


def parse_hook_profiling(path: Path) -> Dict[str, float]:
    """解析 hook_profiling.txt，返回总前向/反向时间。"""
    stats = {"total_fwd_time_us": 0.0, "total_bwd_time_us": 0.0}
    if not path.exists():
        return stats

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("|")
        if len(parts) < 4:
            continue
        try:
            fwd = float(parts[1])
            bwd = float(parts[2])
        except ValueError:
            continue
        stats["total_fwd_time_us"] += fwd
        stats["total_bwd_time_us"] += bwd
    return stats


# --------------------------- 核心流程 ---------------------------
def generate_offline_config(
    config_path: Path,
    output_folder: Path,
    model: str,
    batch_size: int,
    input_H: int,
    input_W: int,
    policy: str,
    gpu_memory_gb: int,
    pure_analysis: bool,
    hook_profiling_file: Optional[Path] = None,
    extra_wait_budget_ratio: float = 0.05,
) -> Path:
    """生成 OfflineReducer 的配置文件。"""
    spec = MODEL_SPECS[model]

    ensure_dir(output_folder)

    if pure_analysis:
        hook_profiling_block = "# pure_analysis_mode: no hook profiling required"
    else:
        hook_profiling_block = (
            f"hook_profiling_file     {hook_profiling_file}\n"
            f"use_hook_profiling      1"
        )

    content = CONFIG_TEMPLATE.format(
        output_folder=str(output_folder),
        batch_size=batch_size,
        input_H=input_H,
        input_W=input_W,
        family_flag=spec["family_flag"],
        model_file=str(spec["model_file"]),
        pure_analysis_mode=1 if pure_analysis else 0,
        hook_profiling_block=hook_profiling_block,
        migration_policy=policy,
        gpu_memory_gb=gpu_memory_gb,
        extra_wait_budget_ratio=extra_wait_budget_ratio,
    )
    write_file(config_path, content)
    return config_path


def run_offline_stage(config_path: Path, gpg_timeout: int) -> StageResult:
    """调用 gpg 执行 OfflineReducer 某一阶段。"""
    import time
    start = time.perf_counter()
    if not GPG.exists():
        return StageResult(
            name="offline_gpg",
            success=False,
            error=f"gpg not found: {GPG}",
        )

    cmd = [str(GPG), str(config_path)]
    model_file = None
    for line in config_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "nn_model_input_file":
            model_file = Path(parts[1])
            break
    if model_file is None:
        return StageResult(name="offline_gpg", success=False,
                           error=f"nn_model_input_file missing in {config_path}")
    if not model_file.is_absolute():
        model_file = (OFFLINE_REDUCER / "src" / model_file).resolve()
    # gpg only opens nn_model_input_file itself when stdin is a TTY. Always
    # provide the model explicitly so batch/CI execution cannot parse an empty
    # stdin and crash in the parser.
    with model_file.open("r", encoding="utf-8") as model_input:
        rc, stdout, stderr, duration = run_command(
            cmd, cwd=OFFLINE_REDUCER / "src", timeout=gpg_timeout, stdin=model_input
        )
    success = rc == 0
    error = ""
    if not success:
        error = f"returncode={rc}\nstdout tail:\n{stdout[-2000:]}\nstderr tail:\n{stderr[-2000:]}"

    return StageResult(
        name="offline_gpg",
        success=success,
        duration_sec=duration,
        error=error,
    )


def run_pre_profiling_stage(
    layers_config: Path,
    model: str,
    output_dir: Path,
    python: str,
    device: int,
    runs: int,
    warmup: int,
    pre_timeout: int,
) -> StageResult:
    """调用 pre_profiling_v2.py 生成 hook_profiling.txt。"""
    import time
    start = time.perf_counter()
    spec = MODEL_SPECS[model]
    script = PRE_PROFILING_DIR / "pre_profiling_v2.py"

    if not script.exists():
        return StageResult(
            name="pre_profiling",
            success=False,
            error=f"pre_profiling_v2.py not found: {script}",
        )

    ensure_dir(output_dir)
    module_profiling = output_dir / "module_profiling.txt"
    hook_profiling = output_dir / "hook_profiling.txt"

    cmd = [
        python,
        str(script),
        str(layers_config),
        "--model", spec["pre_profiling_model"],
        "--device", str(device),
        "--runs", str(runs),
        "--warmup", str(warmup),
        "--output", str(module_profiling),
        "--hook-output", str(hook_profiling),
    ]

    rc, stdout, stderr, duration = run_command(
        cmd, cwd=output_dir, timeout=pre_timeout
    )
    success = rc == 0 and hook_profiling.exists()
    error = ""
    if not success:
        error = f"returncode={rc}\nstdout tail:\n{stdout[-2000:]}\nstderr tail:\n{stderr[-2000:]}"

    return StageResult(
        name="pre_profiling",
        success=success,
        duration_sec=duration,
        error=error,
    )


def run_combination(
    model: str,
    batch_size: int,
    input_H: int,
    input_W: int,
    policy: str,
    gpu_memory_gb: int,
    args,
) -> CombinationResult:
    """执行一个规模×策略组合的完整三阶段流程。"""
    import time
    result = CombinationResult(
        model=model,
        batch_size=batch_size,
        input_H=input_H,
        input_W=input_W,
        policy=policy,
        gpu_memory_gb=gpu_memory_gb,
    )

    scale_desc = f"b{batch_size}_h{input_H}_w{input_W}_g{gpu_memory_gb}"
    scale_dir = (Path(args.output_dir) / model / scale_desc).resolve()
    policy_dir = (scale_dir / policy).resolve()
    ensure_dir(policy_dir)
    print(f"\n{'='*70}")
    print(f"[Combo] {model} | {scale_desc} | policy={policy}")
    print(f"[Combo] Scale dir : {scale_dir}")
    print(f"[Combo] Policy dir: {policy_dir}")
    print(f"{'='*70}")

    # 共享目录
    pure_output = scale_dir / "pure"
    layers_end = pure_output / "statistics" / "layers_end.config"
    tensors_config = pure_output / "statistics" / "tensors.config"
    lifecycle_file = pure_output / "tensor_lifecycle.txt"
    pre_profiling_dir = scale_dir / "pre_profiling"
    hook_profiling = pre_profiling_dir / "hook_profiling.txt"

    # ---------------- Stage 1: Offline 纯分析（按 scale 共享） ----------------
    if layers_end.exists():
        print("[Stage 1/3] OfflineReducer pure analysis [REUSED]")
        result.stages.append(StageResult(name="offline_pure", success=True, error="reused"))
    else:
        print("[Stage 1/3] OfflineReducer pure analysis ...")
        pure_config = generate_offline_config(
            config_path=scale_dir / "offline_pure.config",
            output_folder=pure_output,
            model=model,
            batch_size=batch_size,
            input_H=input_H,
            input_W=input_W,
            policy=policy,
            gpu_memory_gb=gpu_memory_gb,
            pure_analysis=True,
        )

        if args.dry_run:
            print(f"[DryRun] Config written: {pure_config}")
        else:
            stage1 = run_offline_stage(pure_config, gpg_timeout=args.gpg_timeout)
            result.stages.append(stage1)
            print(f"[Stage 1/3] {'OK' if stage1.success else 'FAIL'} ({stage1.duration_sec:.2f}s)")
            if not stage1.success:
                print(stage1.error)
                return result

    if not args.dry_run and not layers_end.exists():
        # 兼容旧版结构：尝试从 policy 子目录拷贝纯分析产物
        fallback_pure_files = list(scale_dir.glob("*/pure/statistics/layers_end.config"))
        if fallback_pure_files:
            src_pure = fallback_pure_files[0].parent.parent
            ensure_dir(pure_output)
            for item in src_pure.rglob("*"):
                if item.is_file():
                    dst = pure_output / item.relative_to(src_pure)
                    ensure_dir(dst.parent)
                    shutil.copy(str(item), str(dst))
            print(f"[COMPAT] Copied existing pure output from {src_pure} to {pure_output}")
        else:
            err = StageResult(
                name="check_layers_end",
                success=False,
                error=f"layers_end.config not found: {layers_end}",
            )
            result.stages.append(err)
            print(err.error)
            return result

    # 解析纯分析产物
    if not args.dry_run:
        tensor_stats = parse_tensors_config(tensors_config)
        lifecycle_stats = parse_tensor_lifecycle(lifecycle_file)
        for k, v in {**tensor_stats, **lifecycle_stats}.items():
            setattr(result, k, v)
        # 计算无迁移时的自然显存峰值
        result.natural_peak_bytes = compute_natural_peak_from_lifecycle(lifecycle_file)
        result.target_gpu_bytes = compute_target_gpu_bytes(gpu_memory_gb)

    # ---------------- 剪枝：自然峰值远超目标阈值则跳过本 scale/policy ----------------
    if (
        not args.dry_run
        and args.prune_factor > 0
        and result.target_gpu_bytes > 0
        and result.natural_peak_bytes > result.target_gpu_bytes * args.prune_factor
    ):
        ratio = result.natural_peak_bytes / result.target_gpu_bytes
        result.pruned = True
        result.prune_reason = (
            f"natural_peak {ratio:.2f}x target (> {args.prune_factor}), "
            "skip pre-profiling and event generation"
        )
        print(f"[PRUNE] {scale_desc} | {policy}: {result.prune_reason}")
        ensure_dir(policy_dir)
        (policy_dir / "pruned.txt").write_text(result.prune_reason, encoding="utf-8")
        result.stages.append(StageResult(name="pre_profiling", success=True, error="pruned"))
        result.stages.append(StageResult(name="offline_event", success=True, error="pruned"))
        return result

    # ---------------- Stage 2: Pre-profiling（按 scale 共享） ----------------
    # 兼容旧版结构：如果共享位置没有 hook_profiling.txt，尝试从 policy 子目录拷贝
    if not args.dry_run and not hook_profiling.exists():
        fallback_hooks = [policy_dir / "hook_profiling.txt", *list(scale_dir.glob("*/hook_profiling.txt"))]
        for fp in fallback_hooks:
            if fp.exists():
                ensure_dir(pre_profiling_dir)
                shutil.copy(str(fp), str(hook_profiling))
                print(f"[COMPAT] Migrated existing hook_profiling.txt from {fp} to {hook_profiling}")
                break

    if args.dry_run:
        pass  # dry-run 只在下面生成 event config 时打印
    elif args.skip_pre_profiling:
        print("[Stage 2/3] Skip pre-profiling (use existing hook_profiling.txt)")
        if not hook_profiling.exists():
            err = StageResult(
                name="pre_profiling",
                success=False,
                error=f"--skip-pre-profiling set but {hook_profiling} not found",
            )
            result.stages.append(err)
            print(err.error)
            return result
        result.stages.append(StageResult(name="pre_profiling", success=True, error="skipped"))
    elif hook_profiling.exists():
        print("[Stage 2/3] OnlineTrainer pre-profiling [REUSED]")
        result.stages.append(StageResult(name="pre_profiling", success=True, error="reused"))
    else:
        print("[Stage 2/3] OnlineTrainer pre-profiling ...")
        ensure_dir(pre_profiling_dir)
        local_layers_config = pre_profiling_dir / "layers.config"
        shutil.copy(str(layers_end), str(local_layers_config))
        stage2 = run_pre_profiling_stage(
            layers_config=local_layers_config,
            model=model,
            output_dir=pre_profiling_dir,
            python=args.python,
            device=args.device,
            runs=args.pre_profiling_runs,
            warmup=args.pre_profiling_warmup,
            pre_timeout=args.pre_profiling_timeout,
        )
        result.stages.append(stage2)
        print(f"[Stage 2/3] {'OK' if stage2.success else 'FAIL'} ({stage2.duration_sec:.2f}s)")
        if not stage2.success:
            print(stage2.error)
            return result

    if not args.dry_run:
        # 兼容旧版结构：如果共享位置没有 hook_profiling.txt，尝试从 policy 子目录拷贝
        if not hook_profiling.exists():
            fallback_paths = [
                policy_dir / "hook_profiling.txt",
                *list(scale_dir.glob("*/hook_profiling.txt")),
            ]
            for fp in fallback_paths:
                if fp.exists():
                    ensure_dir(pre_profiling_dir)
                    shutil.copy(str(fp), str(hook_profiling))
                    print(f"[COMPAT] Copied existing hook_profiling.txt from {fp} to {hook_profiling}")
                    break

        hook_stats = parse_hook_profiling(hook_profiling)
        result.total_fwd_time_us = hook_stats["total_fwd_time_us"]
        result.total_bwd_time_us = hook_stats["total_bwd_time_us"]
        result.total_hook_time_us = result.total_fwd_time_us + result.total_bwd_time_us

    # 可选：先拟合采样，再把拟合结果交给事件生成器。
    event_hook_profiling = hook_profiling
    if args.fit_profiling:
        event_hook_profiling = pre_profiling_dir / "hook_profiling_fitted.txt"
        if not args.dry_run:
            fit_script = PRE_PROFILING_DIR / "timing_fit.py"
            fit_cmd = [
                args.python, str(fit_script),
                "--hook-input", str(hook_profiling),
                "--output", str(event_hook_profiling),
            ]
            raw_profiling = pre_profiling_dir / "module_profiling.txt"
            if raw_profiling.exists():
                fit_cmd.extend(["--raw-input", str(raw_profiling)])
            if args.timing_reference:
                fit_cmd.extend(["--reference", str(Path(args.timing_reference).resolve())])
            rc, stdout, stderr, duration = run_command(
                fit_cmd, cwd=ONLINE_TRAINER, timeout=args.pre_profiling_timeout
            )
            fit_stage = StageResult(
                name="timing_fit", success=rc == 0 and event_hook_profiling.exists(),
                duration_sec=duration,
                error="" if rc == 0 else f"stdout:\n{stdout[-2000:]}\nstderr:\n{stderr[-2000:]}",
            )
            result.stages.append(fit_stage)
            if not fit_stage.success:
                print(fit_stage.error)
                return result

    # ---------------- Stage 3: Offline 实际事件生成（按 policy 独立） ----------------
    print("[Stage 3/3] OfflineReducer event generation ...")
    event_config = generate_offline_config(
        config_path=policy_dir / "offline_event.config",
        output_folder=policy_dir / "event",
        model=model,
        batch_size=batch_size,
        input_H=input_H,
        input_W=input_W,
        policy=policy,
        gpu_memory_gb=gpu_memory_gb,
        pure_analysis=False,
        hook_profiling_file=event_hook_profiling,
        extra_wait_budget_ratio=args.extra_wait_budget_ratio,
    )

    if args.dry_run:
        print(f"[DryRun] Config written: {event_config}")
        # dry-run 时补充打印共享配置路径，方便用户理解结构
        dry_pure = generate_offline_config(
            config_path=scale_dir / "offline_pure.config",
            output_folder=pure_output,
            model=model,
            batch_size=batch_size,
            input_H=input_H,
            input_W=input_W,
            policy=policy,
            gpu_memory_gb=gpu_memory_gb,
            pure_analysis=True,
        )
        print(f"[DryRun] Shared pure config: {dry_pure}")
        result.stages.append(StageResult(name="offline_pure", success=True, error="dry-run"))
        result.stages.append(StageResult(name="pre_profiling", success=True, error="dry-run"))
        result.stages.append(StageResult(name="offline_event", success=True, error="dry-run"))
        return result

    stage3 = run_offline_stage(event_config, gpg_timeout=args.gpg_timeout)
    result.stages.append(stage3)
    print(f"[Stage 3/3] {'OK' if stage3.success else 'FAIL'} ({stage3.duration_sec:.2f}s)")
    if not stage3.success:
        print(stage3.error)
        return result

    event_output = policy_dir / "event"
    prefetch_config = event_output / "statistics" / "prefetch.config"
    mem_estimate = event_output / "statistics" / "mem_estimate.config"

    # 解析事件生成产物
    mem_stats = parse_mem_estimate(mem_estimate)
    prefetch_stats = parse_prefetch_config(prefetch_config)
    for k, v in {**mem_stats, **prefetch_stats}.items():
        setattr(result, k, v)

    return result


# --------------------------- 汇总输出 ---------------------------
def _result_key(row: Dict) -> Tuple:
    """用于汇总去重的唯一键。"""
    return (
        row.get("model"),
        row.get("batch_size"),
        row.get("input_H"),
        row.get("input_W"),
        row.get("policy"),
        row.get("gpu_memory_gb"),
    )


def save_summary(results: List[CombinationResult], output_dir: Path) -> None:
    """保存 CSV/JSON 汇总。如果汇总已存在则合并（去重），方便同一 output_dir 分模型跑。"""
    ensure_dir(output_dir)

    json_path = output_dir / "summary.json"
    csv_path = output_dir / "summary.csv"

    new_rows = [r.to_dict() for r in results]

    # 合并已有汇总（同一 output_dir 多次调用时避免覆盖）
    existing_rows: List[Dict] = []
    if json_path.exists():
        try:
            existing_rows = json.loads(json_path.read_text(encoding="utf-8"))
            if not isinstance(existing_rows, list):
                existing_rows = []
        except (json.JSONDecodeError, OSError):
            existing_rows = []

    merged: Dict[Tuple, Dict] = {}
    for r in existing_rows:
        merged[_result_key(r)] = r
    for r in new_rows:
        merged[_result_key(r)] = r
    rows = list(merged.values())

    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    if rows:
        # 扁平化 event_counts
        all_event_keys = sorted(set().union(*[r["event_counts"].keys() for r in rows]))
        base_keys = [
            "model", "batch_size", "input_H", "input_W", "policy", "gpu_memory_gb",
            # 显存峰值相关（核心指标）
            "baseline_peak_gb", "original_peak_gb", "migrated_peak_gb", "target_gpu_gb",
            "peak_reduction_gb", "peak_reduction_ratio",
            # 剪枝
            "pruned", "prune_reason",
            # 辅助指标
            "total_global_gb", "memory_reduction_ratio",
            "total_tensors", "total_tensor_gb", "weight_tensors", "weight_tensor_bytes",
            "non_weight_tensors", "non_weight_tensor_bytes",
            "lifecycle_tensors", "total_hidden_intervals", "total_hidden_duration_us",
            "total_fwd_time_us", "total_bwd_time_us", "total_hook_time_us",
            "min_gpu_bytes", "hooks_exceeding_target",
            "total_events", "unique_tensors_migrated",
        ]
        fieldnames = base_keys + all_event_keys

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                flat = {k: r.get(k, "") for k in base_keys}
                for ek in all_event_keys:
                    flat[ek] = r.get("event_counts", {}).get(ek, 0)
                writer.writerow(flat)

    print(f"\n[Summary] JSON: {json_path}")
    print(f"[Summary] CSV : {csv_path}")


def print_summary_table(results: List[CombinationResult]) -> None:
    """打印汇总表格：聚焦显存峰值降低。"""
    print("\n" + "=" * 130)
    print(f"{'Model':<12} {'Batch':>6} {'H':>4} {'W':>4} {'Policy':<10} "
          f"{'BaselineGB':>11} {'MigratedGB':>11} {'TargetGB':>10} "
          f"{'ReduceGB':>9} {'Reduce%':>8} {'Events':>7} {'Status':<12}")
    print("-" * 130)
    for r in results:
        if not all(s.success for s in r.stages if s.name != "check_layers_end"):
            continue
        d = r.to_dict()
        status = "PRUNED" if r.pruned else "OK"
        print(f"{r.model:<12} {r.batch_size:>6} {r.input_H:>4} {r.input_W:>4} "
              f"{r.policy:<10} {d['baseline_peak_gb']:>11.2f} {d['migrated_peak_gb']:>11.2f} "
              f"{d['target_gpu_gb']:>10.2f} {d['peak_reduction_gb']:>9.2f} "
              f"{d['peak_reduction_ratio']*100:>7.1f}% {r.total_events:>7} {status:<12}")
    print("=" * 130)


# --------------------------- 参数解析 ---------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FusionStor 离线迁移调度批量测试",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["ResNet152", "InceptionV3"],
        choices=list(MODEL_SPECS.keys()),
        help="测试模型列表",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[64, 128, 256],
        help="batch size 列表",
    )
    parser.add_argument(
        "--input-heights",
        nargs="*",
        type=int,
        default=[],
        help="输入高度列表；为空则使用模型默认值",
    )
    parser.add_argument(
        "--input-widths",
        nargs="*",
        type=int,
        default=[],
        help="输入宽度列表；为空则使用模型默认值",
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["AscendHook", "UNLIMITED"],
        help="迁移策略列表",
    )
    parser.add_argument(
        "--gpu-memory-gb",
        nargs="+",
        type=int,
        default=[12],
        help="GPU/NPU 显存预算列表 (GB)",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=7,
        help="pre-profiling 使用的 NPU 设备号",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="执行 pre-profiling 的 Python 解释器",
    )
    parser.add_argument(
        "--pre-profiling-runs",
        type=int,
        default=1,
        help="pre-profiling 正式测量次数",
    )
    parser.add_argument(
        "--pre-profiling-warmup",
        type=int,
        default=1,
        help="pre-profiling 预热次数",
    )
    parser.add_argument(
        "--gpg-timeout",
        type=int,
        default=1800,
        help="gpg 单阶段超时（秒）",
    )
    parser.add_argument(
        "--pre-profiling-timeout",
        type=int,
        default=3600,
        help="pre-profiling 超时（秒）",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(FUSIONSTOR_ROOT / "test_results_offline_migration"),
        help="结果输出目录",
    )
    parser.add_argument(
        "--skip-pre-profiling",
        action="store_true",
        help="跳过 pre-profiling，复用 combo_dir/hook_profiling.txt",
    )
    parser.add_argument(
        "--extra-wait-budget-ratio",
        type=float,
        default=0.05,
        help="L2 允许增加的同步等待时间占基线迭代时间比例",
    )
    parser.add_argument(
        "--fit-profiling",
        action="store_true",
        help="事件生成前用 timing_fit.py 拟合 hook_profiling.txt",
    )
    parser.add_argument(
        "--timing-reference",
        type=str,
        help="可选整步 forward/backward 时间 JSON，配合 --fit-profiling 校准",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅生成配置文件，不执行 gpg/pre-profiling",
    )
    parser.add_argument(
        "--prune-factor",
        type=float,
        default=1.5,
        help="剪枝因子：若 natural_peak > target * factor 则跳过 pre-profiling 和事件生成（0 表示不剪枝）",
    )
    return parser


def make_input_sizes(args) -> List[Tuple[int, int]]:
    """根据用户输入和模型默认值生成 (H, W) 列表。"""
    heights = args.input_heights
    widths = args.input_widths
    if not heights and not widths:
        # 使用各模型默认值，之后按模型分别处理
        return []
    if heights and not widths:
        widths = heights
    if widths and not heights:
        heights = widths
    if len(heights) != len(widths):
        raise ValueError("--input-heights 与 --input-widths 长度必须相同")
    return list(zip(heights, widths))


# --------------------------- 主函数 ---------------------------
def main():
    parser = build_parser()
    args = parser.parse_args()

    if not GPG.exists():
        print(f"[ERROR] gpg not found: {GPG}")
        print("[HINT] 请先在 OfflineReducer/src 下执行 make 编译")
        sys.exit(1)

    output_dir = Path(args.output_dir).resolve()
    ensure_dir(output_dir)

    # 保存本次运行的参数快照
    args_dict = vars(args)
    (output_dir / "args.json").write_text(
        json.dumps(args_dict, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    global_input_sizes = make_input_sizes(args)
    results: List[CombinationResult] = []

    for model in args.models:
        spec = MODEL_SPECS[model]
        input_sizes = global_input_sizes or [(spec["default_H"], spec["default_W"])]
        for batch_size in args.batch_sizes:
            for input_H, input_W in input_sizes:
                for policy in args.policies:
                    for gpu_memory_gb in args.gpu_memory_gb:
                        result = run_combination(
                            model=model,
                            batch_size=batch_size,
                            input_H=input_H,
                            input_W=input_W,
                            policy=policy,
                            gpu_memory_gb=gpu_memory_gb,
                            args=args,
                        )
                        results.append(result)

    # 汇总
    save_summary(results, output_dir)
    print_summary_table(results)

    # 剪枝汇总
    pruned = [r for r in results if r.pruned]
    if pruned:
        print("\n" + "=" * 90)
        print(f"[PRUNE SUMMARY] {len(pruned)}/{len(results)} 组合被剪枝（跳过 pre-profiling + 事件生成）")
        print("-" * 90)
        for r in pruned:
            ratio = r.natural_peak_bytes / r.target_gpu_bytes if r.target_gpu_bytes else 0
            print(f"  - {r.model} b{r.batch_size} {r.input_H}x{r.input_W} {r.policy}: "
                  f"natural_peak={ratio:.2f}x target, reason={r.prune_reason}")
        print("=" * 90)
        # 单独保存剪枝摘要
        prune_summary = output_dir / "pruned_summary.json"
        prune_summary.write_text(
            json.dumps([r.to_dict() for r in pruned], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[PRUNE SUMMARY] saved to {prune_summary}")

    # 失败统计
    failed = [r for r in results if any(not s.success for s in r.stages)]
    if failed:
        print(f"\n[WARNING] {len(failed)}/{len(results)} 组合存在失败阶段")
        for r in failed:
            print(f"  - {r.model} b{r.batch_size} {r.input_H}x{r.input_W} {r.policy}: "
                  f"{[s.name for s in r.stages if not s.success]}")
    else:
        print(f"\n[INFO] 全部 {len(results)} 组合执行完成")


if __name__ == "__main__":
    main()
