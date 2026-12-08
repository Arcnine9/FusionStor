#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
分析 test_results_matrix_20260723_231657/summary.csv，
找出 AscendHook（异步 L0）和 UNLIMITED（同步 L1）策略下：
  baseline_peak_gb > 54 且 migrated_peak_gb < 54
（或 natural_peak_gb > 54 且 migrated_peak_gb < 54）
的实验组，并按距离 (54,54) 边界最近排序，每种策略保留前 3 组。
"""

import csv
import math
from pathlib import Path

CSV = Path("/home/user8/FusionStor/test_results_matrix_20260723_231657/summary.csv")
THRESHOLD = 54.0


def analyze(baseline_col):
    rows = []
    with open(CSV, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r.get("pruned", "False").lower() == "true":
                continue
            try:
                baseline = float(r[baseline_col])
                migrated = float(r["migrated_peak_gb"])
                baseline_peak = float(r["baseline_peak_gb"])
                natural_peak = float(r["natural_peak_gb"])
            except (KeyError, ValueError):
                continue
            if baseline > THRESHOLD and migrated < THRESHOLD and baseline_peak > 0 and migrated > 0:
                dist = math.sqrt((baseline - THRESHOLD) ** 2 + (migrated - THRESHOLD) ** 2)
                rows.append({
                    "model": r["model"],
                    "batch_size": int(r["batch_size"]),
                    "input_H": int(r["input_H"]),
                    "input_W": int(r["input_W"]),
                    "policy": r["policy"],
                    "baseline_peak_gb": baseline_peak,
                    "natural_peak_gb": natural_peak,
                    "migrated_peak_gb": migrated,
                    "peak_reduction_gb": baseline_peak - migrated,
                    "total_events": int(r.get("total_events", 0)),
                    "dir_name": f"b{r['batch_size']}_h{r['input_H']}_w{r['input_W']}_g54",
                    "distance": dist,
                    "baseline_col": baseline_col,
                })

    by_policy = {}
    for r in rows:
        by_policy.setdefault(r["policy"], []).append(r)

    return by_policy


def print_results(by_policy, title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    for policy in ["AscendHook", "UNLIMITED"]:
        print(f"\n策略: {policy}")
        group = by_policy.get(policy, [])
        group.sort(key=lambda x: x["distance"])
        print(f"  满足条件的组数: {len(group)}")
        for i, r in enumerate(group[:6], 1):
            print(f"  {i}. {r['model']} b{r['batch_size']} h{r['input_H']} w{r['input_W']}: "
                  f"baseline={r['baseline_peak_gb']:.4f}GB, natural={r['natural_peak_gb']:.4f}GB, "
                  f"migrated={r['migrated_peak_gb']:.4f}GB, reduction={r['peak_reduction_gb']:.4f}GB, "
                  f"events={r['total_events']}, distance={r['distance']:.4f}")
        if group:
            print("  推荐保留的前 3 组:")
            for r in group[:3]:
                print(f"    - {r['model']}/{r['dir_name']}/{r['policy']}")


print_results(analyze("baseline_peak_gb"),
              "解释 A: 迁移前 = baseline_peak_gb（含 prealloc/pre-dealloc，未触发迁移）")

print_results(analyze("natural_peak_gb"),
              "解释 B: 迁移前 = natural_peak_gb（完全无优化的自然峰值）")
