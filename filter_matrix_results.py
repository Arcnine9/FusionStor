#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
按用户要求清理 FusionStor 离线迁移测试结果：
  1. 保留最新测试结果 test_results_matrix_20260723_231657
  2. 在该结果中仅保留 L0(AscendHook) 和 L1(UNLIMITED) 最接近 54GB 边界的若干组
  3. 生成 summary_filtered.csv
  4. 删除其余离线分析结果目录
"""

import csv
import math
import shutil
from pathlib import Path

FUSIONSTOR = Path("/home/user8/FusionStor")
LATEST = FUSIONSTOR / "test_results_matrix_20260723_231657"
CSV = LATEST / "summary.csv"
THRESHOLD = 54.0

# 严格满足：迁移前 > 54GB，迁移后 < 54GB
keep_groups = {
    # L0 (AscendHook) — 仅 1 组严格满足条件
    ("ResNet152", "b128_h299_w299_g54", "AscendHook"),
    # L1 (UNLIMITED) — 距离 (54,54) 最近的前 3 组
    ("InceptionV3", "b512_h299_w299_g54", "UNLIMITED"),
    ("InceptionV3", "b512_h320_w320_g54", "UNLIMITED"),
    ("ResNet152", "b256_h224_w224_g54", "UNLIMITED"),
}

# 需要保留的模型/组目录（只要该组有一个策略被保留，就保留整个组目录）
keep_model_group = set((m, g) for m, g, _ in keep_groups)

# 1. 生成 summary_filtered.csv
kept_rows = []
with open(CSV, newline="") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    for r in reader:
        model = r["model"]
        group = f"b{r['batch_size']}_h{r['input_H']}_w{r['input_W']}_g54"
        if (model, group) in keep_model_group:
            kept_rows.append(r)

filtered_csv = LATEST / "summary_filtered.csv"
with open(filtered_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(kept_rows)

print(f"[OK] 生成过滤摘要: {filtered_csv} (保留 {len(kept_rows)} 行)")

# 2. 在最新结果目录中删除不保留的组
for model_dir in LATEST.iterdir():
    if not model_dir.is_dir() or model_dir.name not in ("InceptionV3", "ResNet152"):
        continue
    for group_dir in model_dir.iterdir():
        if not group_dir.is_dir():
            continue
        if (model_dir.name, group_dir.name) not in keep_model_group:
            print(f"[DEL] 删除组目录: {group_dir}")
            shutil.rmtree(group_dir)

# 3. 删除其余离线分析结果目录
other_results = [
    FUSIONSTOR / "test_results_inceptionv3_matrix_full",
    FUSIONSTOR / "test_results_matrix_20260723_231214",
    FUSIONSTOR / "test_results_matrix_20260723_231506",
    FUSIONSTOR / "test_results_offline_migration",
]
for d in other_results:
    if d.exists():
        print(f"[DEL] 删除旧结果目录: {d}")
        shutil.rmtree(d)

print("\n保留的组目录:")
for m, g in sorted(keep_model_group):
    print(f"  - {LATEST}/{m}/{g}")
