#!/usr/bin/env python3
"""
提取专利附图所需的数据并输出为 CSV。
"""
import os
import re
import csv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "OfflineReducer", "results", "Inception", "Ascend", "statistics")
DATA_DIR = os.path.join(PROJECT_ROOT, "OfflineReducer", "data", "Inception")
OUT_DIR = os.path.join(PROJECT_ROOT, "docs", "patent_figures", "data")

os.makedirs(OUT_DIR, exist_ok=True)


def parse_hookNode_time(path):
    """解析 hookNode_time.config，返回 list[(hook_id, end_us)]"""
    times = []
    with open(path, "r") as f:
        for line in f:
            m = re.search(r"HookNode time id (\d+):\s+([\d.]+)\s+us", line)
            if m:
                times.append((int(m.group(1)), float(m.group(2))))
    return times


def parse_prefetch(path):
    """解析 prefetch.config，返回 list[dict]"""
    events = []
    pattern = re.compile(
        r"Issued Time:\s+(\d+)\s+Tensor:\s+(\d+)\s+From:\s+(\w+),\s+To:\s+(\w+)\s+tag:\s+(\w+)"
    )
    with open(path, "r") as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                events.append({
                    "issued_time": int(m.group(1)),
                    "tensor_id": int(m.group(2)),
                    "from_loc": m.group(3),
                    "to_loc": m.group(4),
                    "tag": m.group(5),
                    "event_type": _event_type(m.group(3), m.group(4)),
                })
    return events


def _event_type(frm, to):
    if frm == "Not_Known" and to == "In_gpu":
        return "extract"
    elif frm == "In_gpu" and to == "In_cpu":
        return "d2h"
    elif frm == "In_cpu" and to == "In_cpu":
        return "wait_d2h"
    elif frm == "In_cpu" and to == "In_gpu":
        return "h2d"
    elif frm == "In_gpu" and to == "In_gpu":
        return "wait_h2d"
    return "unknown"


def parse_layers_end(path):
    """解析 layers_end.config，返回 list[dict]"""
    blocks = []
    with open(path, "r") as f:
        content = f.read()
    # 按分隔线分割
    sep = "_" * 78
    parts = [p.strip() for p in content.split(sep) if p.strip()]
    for part in parts:
        lines = part.splitlines()
        if not lines:
            continue
        first = lines[0].strip()
        m = re.search(r"Hook ID:(\d+);\s+Name:(.+)", first)
        if not m:
            continue
        hook_id = int(m.group(1))
        name = m.group(2).strip()
        # 解析类型和shape
        type_match = re.match(r"(\w+)\s*\(", name)
        op_type = type_match.group(1) if type_match else "Unknown"
        shape_match = re.search(r"\(([^)]+)\)", name)
        shape = shape_match.group(1) if shape_match else ""
        blocks.append({
            "hook_id": hook_id,
            "name": name,
            "op_type": op_type,
            "shape": shape,
        })
    return blocks


def prepare_fig2():
    """图2：算子间隙与迁移调度时序图"""
    times = parse_hookNode_time(os.path.join(RESULTS_DIR, "hookNode_time.config"))
    events = parse_prefetch(os.path.join(RESULTS_DIR, "prefetch.config"))
    layers = parse_layers_end(os.path.join(RESULTS_DIR, "layers_end.config"))

    # Hook ID -> op_type
    hook_type = {l["hook_id"]: l["op_type"] for l in layers}
    # 取最大hook_id，前半为FWD，后半为BWD
    max_hid = max(h[0] for h in times)
    # 通常转折点在 max_hid//2 + 1 附近，从数据看 314 是转折点（3个连续相同值）
    # 检测转折点：第一个出现连续3次相同值的位置
    turning_point = None
    for i in range(1, len(times) - 2):
        if times[i][1] == times[i+1][1] == times[i+2][1]:
            turning_point = times[i][0]
            break
    if turning_point is None:
        turning_point = max_hid // 2 + 1

    # 输出 hook 时序 CSV
    hook_csv = os.path.join(OUT_DIR, "fig2_hook_timeline.csv")
    with open(hook_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["hook_id", "phase", "start_us", "end_us", "duration_us", "op_type", "gap_to_next_us"])
        for i, (hid, end_us) in enumerate(times):
            start_us = times[i-1][1] if i > 0 else 0.0
            duration = end_us - start_us
            phase = "FWD" if hid <= turning_point else "BWD"
            gap = (times[i+1][1] - end_us) if i + 1 < len(times) else 0.0
            writer.writerow([hid, phase, f"{start_us:.2f}", f"{end_us:.2f}", f"{duration:.2f}", hook_type.get(hid, ""), f"{gap:.2f}"])
    print(f"[DONE] {hook_csv}")

    # 输出迁移事件 CSV
    event_csv = os.path.join(OUT_DIR, "fig2_prefetch_events.csv")
    with open(event_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["issued_time", "tensor_id", "from_loc", "to_loc", "event_type", "tag"])
        for ev in events:
            writer.writerow([ev["issued_time"], ev["tensor_id"], ev["from_loc"], ev["to_loc"], ev["event_type"], ev["tag"]])
    print(f"[DONE] {event_csv}")

    # 输出 gaps 摘要（前向传播，取几个示例）
    gaps_csv = os.path.join(OUT_DIR, "fig2_gaps_summary.csv")
    with open(gaps_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["gap_id", "before_hook_id", "after_hook_id", "gap_us", "gap_ms", "before_op_type", "after_op_type"])
        gap_id = 0
        for i in range(len(times) - 1):
            hid, end_us = times[i]
            next_hid, next_start = times[i+1]
            if hid > turning_point:
                continue  # 只取FWD示例
            gap = next_start - end_us
            if gap > 0.01:
                gap_id += 1
                writer.writerow([gap_id, hid, next_hid, f"{gap:.2f}", f"{gap/1000:.3f}",
                                 hook_type.get(hid, ""), hook_type.get(next_hid, "")])
    print(f"[DONE] {gaps_csv}")


def prepare_fig3():
    """图3：Mixed_5b 多分支早期迁移窗口"""
    times = parse_hookNode_time(os.path.join(RESULTS_DIR, "hookNode_time.config"))
    layers = parse_layers_end(os.path.join(RESULTS_DIR, "layers_end.config"))

    # 构建 Mixed_5b 的 Branch 映射（基于 layers_end.config 中 Hook 18~40 的序列分析）
    # Hook 17 是 MaxPool2d (maxpool2)，Mixed_5b 从 Hook 18 开始
    branches = {
        "Branch_0_1x1": {"hooks": [18, 19, 20], "ops": []},
        "Branch_1_5x5": {"hooks": [21, 22, 23, 24, 25, 26], "ops": []},
        "Branch_2_3x3dbl": {"hooks": [27, 28, 29, 30, 31, 32, 33, 34, 35], "ops": []},
        "Branch_3_pool": {"hooks": [36, 37, 38, 39], "ops": []},
        "Concat": {"hooks": [40], "ops": []},
    }

    time_dict = {hid: end for hid, end in times}
    layer_dict = {l["hook_id"]: l for l in layers}

    # 模块开始时间（Hook 17 MaxPool2d 结束 = Mixed_5b 开始）
    module_start_us = time_dict.get(17, 33562.2)  # Hook 17 结束时刻

    branch_csv = os.path.join(OUT_DIR, "fig3_mixed_5b_branches.csv")
    with open(branch_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["branch_name", "hook_id", "op_type", "shape",
                         "rel_start_us", "rel_end_us", "duration_us"])
        for bname, binfo in branches.items():
            for idx, hid in enumerate(binfo["hooks"]):
                prev_hid = binfo["hooks"][idx - 1] if idx > 0 else (17 if bname != "Concat" else 39)
                rel_start = time_dict.get(prev_hid, module_start_us) - module_start_us
                rel_end = time_dict.get(hid, 0) - module_start_us
                duration = rel_end - rel_start
                op = layer_dict.get(hid, {})
                writer.writerow([bname, hid, op.get("op_type", ""), op.get("shape", ""),
                                 f"{rel_start:.2f}", f"{rel_end:.2f}", f"{duration:.2f}"])
    print(f"[DONE] {branch_csv}")

    # Branch 聚合摘要
    summary_csv = os.path.join(OUT_DIR, "fig3_mixed_5b_summary.csv")
    with open(summary_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["branch_name", "num_ops", "total_duration_us", "total_duration_ms",
                         "module_end_us", "early_window_us", "early_window_ms"])
        branch_durations = {}
        for bname, binfo in branches.items():
            if bname == "Concat":
                continue
            first_hid = binfo["hooks"][0]
            last_hid = binfo["hooks"][-1]
            prev_first = 17
            start = time_dict.get(prev_first, module_start_us) - module_start_us
            end = time_dict.get(last_hid, 0) - module_start_us
            dur = end - start
            branch_durations[bname] = dur

        # 模块结束 = Concat 结束（Hook 40）
        module_end_us = time_dict.get(40, 42169.0) - module_start_us
        max_branch_dur = max(branch_durations.values())

        for bname, dur in branch_durations.items():
            window = module_end_us - dur
            writer.writerow([bname, len(branches[bname]["hooks"]), f"{dur:.2f}", f"{dur/1000:.3f}",
                             f"{module_end_us:.2f}", f"{window:.2f}", f"{window/1000:.3f}"])
    print(f"[DONE] {summary_csv}")


if __name__ == "__main__":
    print("[INFO] Preparing patent figure data...")
    prepare_fig2()
    prepare_fig3()
    print("[ALL DONE] CSV files saved to:", OUT_DIR)
