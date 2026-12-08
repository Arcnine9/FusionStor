#!/usr/bin/env python3
"""
重新解析已有的 test_offline_migration 输出目录，生成包含 natural_peak_gb 的新 summary。
不需要重新跑 gpg/pre-profiling。
"""

import argparse
import csv
import json
from pathlib import Path

from test_offline_migration import (
    CombinationResult,
    StageResult,
    compute_natural_peak_from_lifecycle,
    parse_mem_estimate,
    parse_prefetch_config,
    parse_tensor_lifecycle,
    parse_tensors_config,
)


def reparse_scale(scale_dir: Path, model: str, batch_size: int, input_H: int, input_W: int,
                  gpu_memory_gb: int, policy: str) -> CombinationResult:
    """重新解析一个 scale/policy 组合的结果。"""
    result = CombinationResult(
        model=model,
        batch_size=batch_size,
        input_H=input_H,
        input_W=input_W,
        policy=policy,
        gpu_memory_gb=gpu_memory_gb,
        stages=[StageResult(name="reparse", success=True)],
    )

    pure_output = scale_dir / "pure"
    policy_dir = scale_dir / policy
    event_output = policy_dir / "event"

    # 解析纯分析产物
    tensors_config = pure_output / "statistics" / "tensors.config"
    lifecycle_file = pure_output / "tensor_lifecycle.txt"
    if tensors_config.exists():
        tensor_stats = parse_tensors_config(tensors_config)
        for k, v in tensor_stats.items():
            setattr(result, k, v)
    if lifecycle_file.exists():
        lifecycle_stats = parse_tensor_lifecycle(lifecycle_file)
        for k, v in lifecycle_stats.items():
            setattr(result, k, v)
        result.natural_peak_bytes = compute_natural_peak_from_lifecycle(lifecycle_file)

    # 解析事件生成产物
    mem_estimate = event_output / "statistics" / "mem_estimate.config"
    prefetch_config = event_output / "statistics" / "prefetch.config"
    prune_marker = policy_dir / "pruned.txt"

    if prune_marker.exists():
        result.pruned = True
        result.prune_reason = prune_marker.read_text(encoding="utf-8").strip()
    elif mem_estimate.exists():
        mem_stats = parse_mem_estimate(mem_estimate)
        for k, v in mem_stats.items():
            setattr(result, k, v)
    if prefetch_config.exists():
        prefetch_stats = parse_prefetch_config(prefetch_config)
        for k, v in prefetch_stats.items():
            setattr(result, k, v)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, help="已有的 test_offline_migration 输出目录")
    parser.add_argument("--models", nargs="+", default=["InceptionV3", "ResNet152"])
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    results = []

    for model in args.models:
        model_dir = output_dir / model
        if not model_dir.exists():
            continue
        for scale_dir in model_dir.iterdir():
            if not scale_dir.is_dir():
                continue
            # 解析 scale_desc: b<batch>_h<H>_w<W>_g<gpu>
            import re
            m = re.match(r"b(\d+)_h(\d+)_w(\d+)_g(\d+)", scale_dir.name)
            if not m:
                continue
            batch_size = int(m.group(1))
            input_H = int(m.group(2))
            input_W = int(m.group(3))
            gpu_memory_gb = int(m.group(4))

            for policy_dir in scale_dir.iterdir():
                if not policy_dir.is_dir():
                    continue
                policy = policy_dir.name
                if policy in ["pure", "pre_profiling"]:
                    continue
                result = reparse_scale(
                    scale_dir=scale_dir,
                    model=model,
                    batch_size=batch_size,
                    input_H=input_H,
                    input_W=input_W,
                    gpu_memory_gb=gpu_memory_gb,
                    policy=policy,
                )
                results.append(result)

    # 保存新 summary
    json_path = output_dir / "summary.json"
    csv_path = output_dir / "summary.csv"

    rows = [r.to_dict() for r in results]
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    if rows:
        all_event_keys = sorted(set().union(*[r.get("event_counts", {}).keys() for r in rows]))
        base_keys = [
            "model", "batch_size", "input_H", "input_W", "policy", "gpu_memory_gb",
            "baseline_peak_gb", "original_peak_gb", "migrated_peak_gb", "target_gpu_gb",
            "peak_reduction_gb", "peak_reduction_ratio",
            "pruned", "prune_reason",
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

    print(f"[Updated] JSON: {json_path}")
    print(f"[Updated] CSV : {csv_path}")
    print(f"[Updated] Reparsed {len(results)} combinations")


if __name__ == "__main__":
    main()
