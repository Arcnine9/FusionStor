#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
寻找适合目标显存的 bhw 设置

对给定模型，在 batch / height / width 网格中搜索，使得：
- 优化前总显存需求（total_global_gb）刚好超过目标阈值（需要迁移才能装下）
- 优化后峰值显存（peak_gpu_gb）刚好低于目标阈值（迁移后能装下）

默认使用 UNLIMITED 策略以追求最大显存压缩。
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional

from test_offline_migration import (
    GPG,
    MODEL_SPECS,
    ensure_dir,
    generate_offline_config,
    parse_hook_profiling,
    parse_mem_estimate,
    parse_prefetch_config,
    parse_tensor_lifecycle,
    parse_tensors_config,
    run_offline_stage,
    run_pre_profiling_stage,
)


def evaluate_candidate(
    model: str,
    batch_size: int,
    input_H: int,
    input_W: int,
    target_gb: int,
    policy: str,
    args,
) -> Optional[Dict]:
    """评估一个候选 (b, h, w)，返回结果字典或 None。"""
    import time

    scale_desc = f"b{batch_size}_h{input_H}_w{input_W}_g{target_gb}"
    scale_dir = (Path(args.output_dir) / model / scale_desc).resolve()
    policy_dir = (scale_dir / policy).resolve()
    ensure_dir(policy_dir)

    result = {
        "model": model,
        "batch_size": batch_size,
        "input_H": input_H,
        "input_W": input_W,
        "policy": policy,
        "target_gb": target_gb,
    }

    # ---------------- Stage 1: 纯分析（快速筛选） ----------------
    pure_output = scale_dir / "pure"
    layers_end = pure_output / "statistics" / "layers_end.config"

    if layers_end.exists():
        print(f"  [{scale_desc}] Pure analysis [REUSED]")
    else:
        print(f"  [{scale_desc}] Pure analysis ...")
        pure_config = generate_offline_config(
            config_path=scale_dir / "offline_pure.config",
            output_folder=pure_output,
            model=model,
            batch_size=batch_size,
            input_H=input_H,
            input_W=input_W,
            policy=policy,
            gpu_memory_gb=target_gb,
            pure_analysis=True,
        )
        stage1 = run_offline_stage(pure_config, gpg_timeout=args.gpg_timeout)
        if not stage1.success:
            print(f"  [{scale_desc}] Pure analysis FAILED")
            return None
        if not layers_end.exists():
            print(f"  [{scale_desc}] layers_end.config missing")
            return None

    tensor_stats = parse_tensors_config(pure_output / "statistics" / "tensors.config")
    lifecycle_stats = parse_tensor_lifecycle(pure_output / "tensor_lifecycle.txt")
    total_global_bytes = tensor_stats["total_tensor_bytes"]
    total_global_gb = total_global_bytes / (1024 ** 3)

    result["total_global_gb"] = round(total_global_gb, 4)
    result["total_tensors"] = tensor_stats["total_tensors"]
    result["lifecycle_tensors"] = lifecycle_stats["lifecycle_tensors"]
    result["total_hidden_intervals"] = lifecycle_stats["total_hidden_intervals"]

    # 快速筛选：总显存太小的直接跳过（不需要迁移也能装下）
    if not args.no_filter and total_global_gb < target_gb * 0.8:
        result["status"] = "filtered"
        result["reason"] = f"total_global_gb({total_global_gb:.2f}) << target({target_gb})"
        return result

    # ---------------- Stage 2: Pre-profiling ----------------
    pre_profiling_dir = scale_dir / "pre_profiling"
    hook_profiling = pre_profiling_dir / "hook_profiling.txt"

    if hook_profiling.exists():
        print(f"  [{scale_desc}] Pre-profiling [REUSED]")
    else:
        print(f"  [{scale_desc}] Pre-profiling ...")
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
        if not stage2.success:
            print(f"  [{scale_desc}] Pre-profiling FAILED")
            return None

    hook_stats = parse_hook_profiling(hook_profiling)
    result["total_fwd_time_us"] = hook_stats["total_fwd_time_us"]
    result["total_bwd_time_us"] = hook_stats["total_bwd_time_us"]
    result["total_hook_time_us"] = (
        hook_stats["total_fwd_time_us"] + hook_stats["total_bwd_time_us"]
    )

    # ---------------- Stage 3: 事件生成 ----------------
    event_output = policy_dir / "event"
    prefetch_config = event_output / "statistics" / "prefetch.config"
    mem_estimate = event_output / "statistics" / "mem_estimate.config"

    if prefetch_config.exists() and mem_estimate.exists():
        print(f"  [{scale_desc}] Event generation [REUSED]")
    else:
        print(f"  [{scale_desc}] Event generation ...")
        event_config = generate_offline_config(
            config_path=policy_dir / "offline_event.config",
            output_folder=event_output,
            model=model,
            batch_size=batch_size,
            input_H=input_H,
            input_W=input_W,
            policy=policy,
            gpu_memory_gb=target_gb,
            pure_analysis=False,
            hook_profiling_file=hook_profiling,
        )
        stage3 = run_offline_stage(event_config, gpg_timeout=args.gpg_timeout)
        if not stage3.success:
            print(f"  [{scale_desc}] Event generation FAILED")
            return None

    mem_stats = parse_mem_estimate(mem_estimate)
    prefetch_stats = parse_prefetch_config(prefetch_config)

    peak_gpu_gb = mem_stats["peak_gpu_bytes"] / (1024 ** 3)
    target_bytes = mem_stats["target_gpu_bytes"]

    result["status"] = "ok"
    result["peak_gpu_gb"] = round(peak_gpu_gb, 4)
    result["target_gpu_gb"] = round(target_bytes / (1024 ** 3), 4)
    result["memory_reduction_gb"] = round(total_global_gb - peak_gpu_gb, 4)
    result["memory_reduction_ratio"] = round(
        1 - mem_stats["peak_gpu_bytes"] / mem_stats["total_global_bytes"], 4
        if mem_stats["total_global_bytes"] > 0 else 0.0
    )
    result["total_events"] = prefetch_stats["total_events"]
    result["unique_tensors_migrated"] = prefetch_stats["unique_tensors_migrated"]

    return result


def score_candidate(result: Dict, target_gb: int) -> float:
    """
    评分：希望 total_global_gb 略高于 target，peak_gpu_gb 略低于 target。
    分数越高越好。
    """
    if result.get("status") != "ok":
        return float("-inf")

    total = result["total_global_gb"]
    peak = result["peak_gpu_gb"]

    # 硬性约束：优化前必须超过阈值，优化后必须低于阈值
    if total <= target_gb:
        return -1000 - (target_gb - total)
    if peak >= target_gb:
        return -1000 - (peak - target_gb)

    # 越接近阈值越好（一侧略高、一侧略低）
    gap_before = total - target_gb
    gap_after = target_gb - peak
    # 我们希望 gap_before 和 gap_after 都小，但 peak 必须低于 target
    return -(gap_before + gap_after)


def print_results_table(results: List[Dict], target_gb: int) -> None:
    """打印结果表格。"""
    print("\n" + "=" * 120)
    print(f"{'Rank':>5} {'Model':<12} {'Batch':>6} {'H':>4} {'W':>4} {'Policy':<10} "
          f"{'TotalGB':>10} {'PeakGB':>10} {'TargetGB':>10} {'Reduct%':>8} {'Events':>8} {'Tensors':>8}")
    print("-" * 120)

    for i, r in enumerate(results[:20], 1):
        status = r.get("status", "unknown")
        if status != "ok":
            print(f"{i:>5} {r['model']:<12} {r['batch_size']:>6} {r['input_H']:>4} {r['input_W']:>4} "
                  f"{r['policy']:<10} {status:<10} {r.get('reason', '')}")
            continue
        print(f"{i:>5} {r['model']:<12} {r['batch_size']:>6} {r['input_H']:>4} {r['input_W']:>4} "
              f"{r['policy']:<10} {r['total_global_gb']:>10.2f} {r['peak_gpu_gb']:>10.2f} "
              f"{r['target_gpu_gb']:>10.2f} {r['memory_reduction_ratio']*100:>7.1f}% "
              f"{r['total_events']:>8} {r['unique_tensors_migrated']:>8}")
    print("=" * 120)


def save_results(results: List[Dict], output_dir: Path, target_gb: int) -> None:
    """保存 CSV/JSON 结果。"""
    ensure_dir(output_dir)

    json_path = output_dir / "find_bhw_results.json"
    csv_path = output_dir / "find_bhw_results.csv"

    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if results:
        # 确定所有可能的 event 类型键
        event_keys = sorted(set().union(*[
            r.get("event_counts", {}).keys() for r in results if "event_counts" in r
        ]))
        base_keys = [
            "rank", "model", "batch_size", "input_H", "input_W", "policy", "target_gb",
            "status", "reason", "total_global_gb", "peak_gpu_gb", "target_gpu_gb",
            "memory_reduction_gb", "memory_reduction_ratio",
            "total_tensors", "lifecycle_tensors", "total_hidden_intervals",
            "total_fwd_time_us", "total_bwd_time_us", "total_hook_time_us",
            "total_events", "unique_tensors_migrated",
        ]
        fieldnames = base_keys + event_keys

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rank, r in enumerate(results, 1):
                flat = {"rank": rank}
                for k in base_keys:
                    if k != "rank":
                        flat[k] = r.get(k, "")
                for ek in event_keys:
                    flat[ek] = r.get("event_counts", {}).get(ek, 0)
                writer.writerow(flat)

    print(f"\n[Results] JSON: {json_path}")
    print(f"[Results] CSV : {csv_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="寻找适合目标显存的 batch/height/width 设置",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_SPECS.keys()),
        help="要搜索的模型",
    )
    parser.add_argument(
        "--target-gb",
        type=int,
        required=True,
        help="目标 GPU 显存阈值（GB），例如 54",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[64, 128, 256],
        help="batch size 搜索空间",
    )
    parser.add_argument(
        "--input-heights",
        nargs="+",
        type=int,
        default=[],
        help="输入高度搜索空间；为空则使用模型默认值",
    )
    parser.add_argument(
        "--input-widths",
        nargs="+",
        type=int,
        default=[],
        help="输入宽度搜索空间；为空则使用模型默认值",
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["UNLIMITED"],
        help="迁移策略；UNLIMITED 追求最大显存压缩",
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
        default=None,
        help="结果输出目录；默认 test_results_find_bhw_<model>_<target_gb>",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="输出评分最高的前 K 个候选",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="禁用快速筛选，对所有候选都跑完整 pre-profiling + 事件生成",
    )
    return parser


def make_input_sizes(model: str, heights: List[int], widths: List[int]) -> List[tuple]:
    """根据用户输入和模型默认值生成 (H, W) 列表。"""
    spec = MODEL_SPECS[model]
    if not heights and not widths:
        return [(spec["default_H"], spec["default_W"])]
    if heights and not widths:
        widths = heights
    if widths and not heights:
        heights = widths
    if len(heights) != len(widths):
        raise ValueError("--input-heights 与 --input-widths 长度必须相同")
    return list(zip(heights, widths))


def main():
    parser = build_parser()
    args = parser.parse_args()

    if not GPG.exists():
        print(f"[ERROR] gpg not found: {GPG}")
        print("[HINT] 请先在 OfflineReducer/src 下执行 make 编译")
        sys.exit(1)

    output_dir = Path(
        args.output_dir
        or f"test_results_find_bhw_{args.model}_{args.target_gb}GB"
    )
    ensure_dir(output_dir)

    # 保存参数快照
    args_dict = vars(args)
    (output_dir / "args.json").write_text(
        json.dumps(args_dict, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    input_sizes = make_input_sizes(args.model, args.input_heights, args.input_widths)
    candidates = [
        (b, h, w)
        for b in args.batch_sizes
        for h, w in input_sizes
    ]

    print(f"\n{'='*70}")
    print(f"[Search] model={args.model}, target={args.target_gb}GB, candidates={len(candidates)}")
    print(f"[Search] output_dir={output_dir}")
    print(f"{'='*70}")

    all_results = []
    ok_results = []

    for batch_size, input_H, input_W in candidates:
        for policy in args.policies:
            result = evaluate_candidate(
                model=args.model,
                batch_size=batch_size,
                input_H=input_H,
                input_W=input_W,
                target_gb=args.target_gb,
                policy=policy,
                args=args,
            )
            if result is None:
                continue
            all_results.append(result)
            if result.get("status") == "ok":
                ok_results.append(result)

    # 评分排序
    ok_results.sort(key=lambda r: score_candidate(r, args.target_gb), reverse=True)

    # 输出
    print_results_table(ok_results, args.target_gb)
    save_results(all_results, output_dir, args.target_gb)

    print(f"\n[INFO] 评估完成：共 {len(candidates)} 个候选，"
          f"成功 {len(ok_results)} 个，"
          f"过滤/失败 {len(all_results) - len(ok_results)} 个")
    print(f"[INFO] 最佳候选已保存到 {output_dir}/find_bhw_results.csv")


if __name__ == "__main__":
    main()
