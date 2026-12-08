#!/usr/bin/env python3
"""
FusionStor 专利图绘制脚本
输出：PNG 矢量图（600 DPI）
"""
import os
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "../data")
OUT_DIR = os.path.join(SCRIPT_DIR, "../output")
os.makedirs(OUT_DIR, exist_ok=True)


def draw_fig2():
    """图2：算子间隙与预取事件时序图"""
    # 读取数据
    timeline = []
    with open(os.path.join(DATA_DIR, "fig2_hook_timeline.csv"), "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            timeline.append({
                "hook_id": int(row["hook_id"]),
                "op_type": row["op_type"],
                "start_us": float(row["start_us"]),
                "end_us": float(row["end_us"]),
                "duration_us": float(row["duration_us"]),
            })

    events = []
    with open(os.path.join(DATA_DIR, "fig2_prefetch_events.csv"), "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            events.append({
                "issued_time": float(row["issued_time"]),
                "tensor_id": row["tensor_id"],
                "event_type": row["event_type"],
                "tag": row["tag"],
            })

    gaps = []
    with open(os.path.join(DATA_DIR, "fig2_gaps_summary.csv"), "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gaps.append({
                "gap_id": int(row["gap_id"]),
                "before_hook_id": int(row["before_hook_id"]),
                "after_hook_id": int(row["after_hook_id"]),
                "gap_us": float(row["gap_us"]),
                "before_op_type": row["before_op_type"],
                "after_op_type": row["after_op_type"],
            })

    # 只取前 20 个算子展示（约 0~30ms）
    max_hid = 20
    timeline = [t for t in timeline if t["hook_id"] <= max_hid]
    # 转换为 ms
    for t in timeline:
        t["start_ms"] = t["start_us"] / 1000
        t["end_ms"] = t["end_us"] / 1000
        t["duration_ms"] = t["duration_us"] / 1000

    fig, ax = plt.subplots(figsize=(14, 6))

    y_hook = 2.5
    y_gap = 1.5
    y_event = 0.5

    # 颜色映射
    op_colors = {
        "Conv2d": "#4472C4",
        "BatchNorm2d": "#ED7D31",
        "ReLU": "#70AD47",
        "MaxPool2d": "#A5A5A5",
        "AvgPool2d": "#C55A11",
        "Linear": "#7030A0",
        "": "#999999",
    }
    event_colors = {
        "d2h": "#E67E22",
        "extract": "#9B59B6",
        "h2d": "#3498DB",
        "wait_d2h": "#2ECC71",
        "wait_h2d": "#1ABC9C",
    }
    event_labels = {
        "d2h": "D2H (device→host)",
        "extract": "EXTRACT",
        "h2d": "H2D (host→device)",
        "wait_d2h": "WAIT_D2H",
        "wait_h2d": "WAIT_H2D",
    }

    # 绘制算子执行条
    for t in timeline:
        color = op_colors.get(t["op_type"], "#999999")
        ax.barh(y_hook, t["duration_ms"], left=t["start_ms"], height=0.6,
                color=color, edgecolor="black", linewidth=0.5)
        # 标注 Hook ID（仅前几个）
        if t["hook_id"] % 3 == 0:
            ax.text(t["start_ms"] + t["duration_ms"]/2, y_hook,
                    f"H{t['hook_id']}", ha="center", va="center",
                    fontsize=6, color="white", fontweight="bold")

    # 绘制间隙箭头（只标注前向中几个代表性的、>1ms 的间隙，避免重叠）
    shown = 0
    y_offsets = [0.25, -0.35, 0.25, -0.35, 0.25]  # 上下交替
    for g in gaps:
        if g["before_hook_id"] > max_hid:
            continue
        if g["gap_us"] < 1000:  # 只显示 >1ms 的显著间隙
            continue
        shown += 1
        if shown > 5:
            break
        before = next((t for t in timeline if t["hook_id"] == g["before_hook_id"]), None)
        after = next((t for t in timeline if t["hook_id"] == g["after_hook_id"]), None)
        if before is None or after is None:
            continue
        x1 = before["end_ms"]
        x2 = after["start_ms"]
        mid = (x1 + x2) / 2
        y_off = y_offsets[(shown - 1) % len(y_offsets)]
        ax.annotate("", xy=(x2, y_gap), xytext=(x1, y_gap),
                    arrowprops=dict(arrowstyle="<->", color="red", lw=1.5))
        ax.text(mid, y_gap + y_off, f"{g['gap_us']/1000:.2f}ms",
                ha="center", va="bottom" if y_off > 0 else "top",
                fontsize=7, color="red", fontweight="bold")

    # 绘制预取事件
    for ev in events:
        t = ev["issued_time"]
        if t > 30:
            continue
        color = event_colors.get(ev["event_type"], "#666666")
        ax.plot(t, y_event, "v", color=color, markersize=8, zorder=5)
        ax.text(t, y_event - 0.25, ev["event_type"].replace("MIGRATE_OUT", "MIG"),
                ha="center", va="top", fontsize=5, rotation=45)

    # 图例
    legend_ops = [mpatches.Patch(color=c, label=l) for l, c in op_colors.items() if l]
    legend_evs = [plt.Line2D([0], [0], marker="v", color="w", markerfacecolor=c,
                              markersize=8, label=event_labels.get(l, l))
                  for l, c in event_colors.items()]
    ax.legend(handles=legend_ops + legend_evs, loc="upper right", fontsize=7,
              ncol=3, title="Legend")

    ax.set_xlim(-1, 30)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xlabel("Time (ms)", fontsize=12)
    ax.set_yticks([y_event, y_gap, y_hook])
    ax.set_yticklabels(["Prefetch Events", "Operator Gaps", "Operator Execution"], fontsize=11)
    ax.set_title("Fig.2 Operator Gap & Prefetch Event Timeline (InceptionV3 FWD snippet)", fontsize=14)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.axhline(y=y_hook - 0.4, color="gray", linestyle="-", linewidth=0.5)
    ax.axhline(y=y_gap - 0.4, color="gray", linestyle="-", linewidth=0.5)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig2_operator_gap_timeline.png")
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out_path}")


def draw_fig3():
    """图3：多分支早期迁移窗口示意图（Mixed_5b）"""
    branches = []
    with open(os.path.join(DATA_DIR, "fig3_mixed_5b_branches.csv"), "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            branches.append({
                "branch_name": row["branch_name"],
                "hook_id": int(row["hook_id"]),
                "op_type": row["op_type"],
                "rel_start_us": float(row["rel_start_us"]),
                "rel_end_us": float(row["rel_end_us"]),
                "duration_us": float(row["duration_us"]),
            })

    summary = {}
    with open(os.path.join(DATA_DIR, "fig3_mixed_5b_summary.csv"), "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            summary[row["branch_name"]] = {
                "num_ops": int(row["num_ops"]),
                "total_duration_ms": float(row["total_duration_ms"]),
                "early_window_ms": float(row["early_window_ms"]),
            }

    # 分组
    branch_names = ["Branch_0_1x1", "Branch_1_5x5", "Branch_2_3x3dbl", "Branch_3_pool"]
    colors = ["#4472C4", "#ED7D31", "#70AD47", "#A5A5A5"]

    fig, ax = plt.subplots(figsize=(12, 5))

    module_start_ms = 0
    module_end_ms = 8.6068  # 8606.8 us

    for idx, bname in enumerate(branch_names):
        y = len(branch_names) - idx
        bcolor = colors[idx]
        ops = [b for b in branches if b["branch_name"] == bname]
        total_dur = summary[bname]["total_duration_ms"]
        window = summary[bname]["early_window_ms"]

        # 绘制 branch 执行条
        ax.barh(y, total_dur, left=module_start_ms, height=0.5,
                color=bcolor, edgecolor="black", linewidth=0.8, alpha=0.9)

        # 内部细分（显示每个算子）
        for op in ops:
            s = op["rel_start_us"] / 1000
            d = op["duration_us"] / 1000
            ax.barh(y, d, left=s, height=0.5,
                    color=bcolor, edgecolor="white", linewidth=0.3, alpha=0.6)

        # 标注 Branch 名称和算子数
        label = bname.replace("Branch_", "").replace("_", "\n")
        ax.text(module_start_ms - 0.2, y, label,
                ha="right", va="center", fontsize=9, fontweight="bold")

        # 标注总时长
        ax.text(module_start_ms + total_dur/2, y, f"{total_dur:.2f}ms",
                ha="center", va="center", fontsize=8, color="white", fontweight="bold")

        # 绘制并标注早期迁移窗口（阴影）
        if window > 0:
            start_win = module_start_ms + total_dur
            ax.axvspan(start_win, module_end_ms, ymin=(y-0.3)/5, ymax=(y+0.3)/5,
                       color="red", alpha=0.15)
            ax.annotate("", xy=(module_end_ms, y), xytext=(start_win, y),
                        arrowprops=dict(arrowstyle="<->", color="darkred", lw=1.2))
            ax.text((start_win + module_end_ms)/2, y + 0.35,
                    f"{window:.2f}ms", ha="center", va="bottom",
                    fontsize=8, color="darkred", fontweight="bold")

    # 模块结束线
    ax.axvline(x=module_end_ms, color="black", linestyle="--", linewidth=1.5, label="模块结束 (Concat)")
    ax.text(module_end_ms + 0.1, 2.5, f"Module End\n{module_end_ms:.2f}ms",
            ha="left", va="center", fontsize=9, color="black")

    # 设置坐标轴
    ax.set_xlim(-1.5, 10)
    ax.set_ylim(0.3, 5.2)
    ax.set_xlabel("Time (ms, relative to Mixed_5b start)", fontsize=12)
    ax.set_yticks([])
    ax.set_title("Fig.3 Multi-Branch Early Migration Window (InceptionV3 Mixed_5b)", fontsize=14)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    # 添加说明文字
    ax.text(5, 0.6, "Note: Four horizontal bars show parallel branch execution. Earlier-ending branches have\n"
            "longer early-migration windows (shaded). Branch_3_pool ends latest (0.35ms window);\n"
            "Branch_0_1x1 ends earliest (7.57ms window).",
            ha="center", va="bottom", fontsize=8, style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray"))

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig3_multi_branch_early_window.png")
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    print("[INFO] Drawing patent figures...")
    draw_fig2()
    draw_fig3()
    print("[ALL DONE] Figures saved to:", OUT_DIR)
