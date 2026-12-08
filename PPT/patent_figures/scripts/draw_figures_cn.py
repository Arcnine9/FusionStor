#!/usr/bin/env python3
"""
FusionStor 专利图绘制脚本（中文标注版）
输出：PNG 矢量图（600 DPI）
"""
import os
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "../data")
OUT_DIR = os.path.join(SCRIPT_DIR, "../output")
FONT_PATH = os.path.join(SCRIPT_DIR, "../fonts/NotoSansCJKsc-Regular.otf")
os.makedirs(OUT_DIR, exist_ok=True)

# 加载中文字体
from matplotlib import font_manager
font_manager.fontManager.addfont(FONT_PATH)
prop = font_manager.FontProperties(fname=FONT_PATH)
plt.rcParams['font.family'] = prop.get_name()
plt.rcParams['axes.unicode_minus'] = False


def draw_fig2():
    """图2：计算流与迁移流并行工作时序图（含断轴放大 Wait D2H 片段）"""
    # ---------- 读取数据 ----------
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
    hook_map = {t["hook_id"]: t for t in timeline}

    events_by_tensor = {}
    with open(os.path.join(DATA_DIR, "fig2_prefetch_events.csv"), "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tid = int(row["tensor_id"])
            events_by_tensor.setdefault(tid, []).append({
                "issued_hook": int(row["issued_time"]),  # 实际为 Hook ID
                "event_type": row["event_type"],
                "from_loc": row["from_loc"],
                "to_loc": row["to_loc"],
            })

    # ---------- 配置 ----------
    C_D2H = "#C55A11"
    C_H2D = "#5B9BD5"
    C_EXT = "#E74C3C"
    C_WAIT = "#7F8C8D"
    OP_COLORS = {
        "Conv2d": "#4472C4",
        "BatchNorm2d": "#ED7D31",
        "ReLU": "#70AD47",
        "MaxPool2d": "#A5A5A5",
        "AvgPool2d": "#FFC000",
        "Concat": "#7030A0",
    }

    LABEL_FS = 13
    SUB_FS = 11
    TITLE_FS = 16

    def us2ms(t):
        return t / 1000.0

    def hook_center_ms(hid):
        t = hook_map[hid]
        return us2ms(t["start_us"] + t["duration_us"] / 2.0)

    def hook_end_ms(hid):
        return us2ms(hook_map[hid]["end_us"])

    # 选择 D2H 落在前20个 Hook 内的张量，按 D2H Hook 排序并重新编号 T1...
    main_max_hid = 20
    visible = []
    for tid, evs in events_by_tensor.items():
        d2h = next((e for e in evs if e["event_type"] == "d2h"), None)
        if d2h and d2h["issued_hook"] <= main_max_hid:
            wait = next((e for e in evs if e["event_type"] == "wait_d2h"), None)
            visible.append({
                "tid": tid,
                "d2h_hook": d2h["issued_hook"],
                "wait_hook": wait["issued_hook"] if wait else None,
                "h2d_hook": next((e["issued_hook"] for e in evs if e["event_type"] == "h2d"), None),
                "events": evs,
            })
    visible.sort(key=lambda x: x["d2h_hook"])
    for i, v in enumerate(visible):
        v["label"] = f"T{i+1}"

    # 确定断轴放大范围：最早 wait 的张量前后各2个 Hook
    with_wait = [v for v in visible if v["wait_hook"]]
    earliest = min(with_wait, key=lambda v: v["wait_hook"]) if with_wait else None
    zoom_low_hid = earliest["wait_hook"] - 2 if earliest else None
    zoom_high_hid = earliest["wait_hook"] + 2 if earliest else None
    zoom_low_ms = us2ms(hook_map[zoom_low_hid]["start_us"]) if zoom_low_hid in hook_map else None
    zoom_high_ms = us2ms(hook_map[zoom_high_hid]["end_us"]) if zoom_high_hid in hook_map else None
    x_wait = hook_center_ms(earliest["wait_hook"]) if earliest else None

    # ---------- 创建断轴双图 ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True,
                                    figsize=(17, 8),
                                    gridspec_kw={'width_ratios': [3, 1]})
    for ax in (ax1, ax2):
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.set_yticks([])
        ax.tick_params(axis='y', which='both', left=False, labelleft=False)

    main_xmax = 35.0
    ax1.set_xlim(-2.0, main_xmax)
    ax1.set_ylim(-1.3, 8.8)
    if zoom_low_ms is not None and zoom_high_ms is not None:
        pad = (zoom_high_ms - zoom_low_ms) * 0.15
        ax2.set_xlim(zoom_low_ms - pad, zoom_high_ms + pad)

    fig.text(0.55, 0.02, "时间 (ms)", ha='center', fontsize=LABEL_FS)

    y_compute = 7.3
    bar_h = 0.7
    row_gap = 1.05
    y_migrate_start = 5.9

    # ---------- 1. 计算流 ----------
    def op_short(op_type):
        return (op_type or '').replace("BatchNorm2d", "BN") \
                              .replace("MaxPool2d", "Pool") \
                              .replace("AvgPool2d", "AvgPool")

    def draw_compute_stream(ax, hook_ids, label_x=None):
        max_id = max(hook_ids) if hook_ids else 0
        for hid in hook_ids:
            if hid == 0 or hid not in hook_map:
                continue
            t = hook_map[hid]
            s = us2ms(t["start_us"])
            e = us2ms(t["end_us"])
            d = us2ms(t["duration_us"])
            c = OP_COLORS.get(t["op_type"], "#4472C4")
            rect = FancyBboxPatch((s, y_compute - bar_h/2), d, bar_h,
                                  boxstyle="square,pad=0.01",
                                  facecolor=c, edgecolor='none',
                                  linewidth=0, zorder=3)
            ax.add_patch(rect)
            if hid < max_id:
                ax.plot([e, e], [y_compute - bar_h/2, y_compute + bar_h/2],
                        color='white', lw=1.0, zorder=4)
        if label_x is not None:
            ax.text(label_x, y_compute, "计算流", ha='right', va='center',
                    fontsize=LABEL_FS, fontweight='bold', color='black')

    main_hooks = list(range(1, main_max_hid + 1))
    draw_compute_stream(ax1, main_hooks, label_x=-1.6)
    if zoom_low_hid is not None and zoom_high_hid is not None:
        zoom_hooks = list(range(zoom_low_hid, zoom_high_hid + 1))
        draw_compute_stream(ax2, zoom_hooks, label_x=None)

    # ---------- 2. 事件符号 ----------
    event_colors = {
        "extract": C_EXT,
        "d2h": C_D2H,
        "wait_d2h": C_WAIT,
        "h2d": C_H2D,
        "wait_h2d": C_WAIT,
    }
    event_labels = {
        "extract": "EXT",
        "d2h": "D2H",
        "wait_d2h": "Wait\nD2H",
        "h2d": "H2D",
        "wait_h2d": "Wait\nH2D",
    }
    event_marker = {
        "extract": 'v',
        "d2h": 'v',
        "h2d": 'v',
        "wait_d2h": '^',
        "wait_h2d": '^',
    }

    # 计算流上方不单独标注事件，事件含义通过迁移流中的 EXT/D2H 圆点与箭头表达

    # ---------- 3. 迁移流 ----------
    def draw_migrate_bar(ax, y, x_start, x_end, label, continued=False):
        """在指定 ax 内绘制一段 D2H 迁移条"""
        if x_end <= x_start:
            return
        rect = FancyBboxPatch((x_start, y - bar_h/2 + 0.05),
                              x_end - x_start, bar_h - 0.10,
                              boxstyle="round,pad=0.01,rounding_size=0.05",
                              facecolor=C_D2H, edgecolor='none',
                              linewidth=0, zorder=3)
        ax.add_patch(rect)
        mid = (x_start + x_end) / 2
        # 只在条足够宽时内部标注
        if x_end - x_start > 1.0:
            ax.text(mid, y, label, ha='center', va='center',
                    fontsize=SUB_FS - 2, color='white', fontweight='bold',
                    zorder=5, rotation=0)
        elif x_end - x_start > 0.45:
            ax.text(x_start + 0.08, y, label, ha='left', va='center',
                    fontsize=SUB_FS - 2, color='white', fontweight='bold',
                    zorder=5, rotation=0)
        if continued:
            # 右端加“...”表示迁移尚未完成
            ax.text(x_end - 0.08, y, "…", ha='right', va='center',
                    fontsize=SUB_FS + 2, color='white', fontweight='bold',
                    zorder=6)

    def draw_migrate_for_tensor(v, idx):
        y = y_migrate_start - idx * row_gap
        d2h_hook = v["d2h_hook"]
        wait_hook = v["wait_hook"]
        h2d_hook = v["h2d_hook"]

        ax1.text(-1.6, y, v["label"], ha='right', va='center',
                 fontsize=LABEL_FS, fontweight='bold', color='black')

        if d2h_hook not in hook_map:
            return
        x_d2h = hook_end_ms(d2h_hook)

        # 竖直虚线：计算流上的 D2H 事件 -> 迁移条起点
        ax1.plot([x_d2h, x_d2h],
                 [y_compute - bar_h/2, y + bar_h/2 + 0.10],
                 color=C_D2H, lw=1.2, linestyle='--', alpha=0.7, zorder=2)

        if wait_hook and wait_hook in hook_map:
            x_wait = hook_end_ms(wait_hook)

            # 主图段：d2h -> min(wait, main_xmax)
            if x_d2h < main_xmax:
                x_end_main = min(x_wait, main_xmax)
                continued = x_wait > main_xmax
                draw_migrate_bar(ax1, y, x_d2h, x_end_main, "D2H", continued=continued)

            # 断轴图段：只画落在放大窗口内的部分
            if x_wait > zoom_low_ms:
                x_start_zoom = max(x_d2h, zoom_low_ms)
                x_end_zoom = min(x_wait, zoom_high_ms)
                draw_migrate_bar(ax2, y, x_start_zoom, x_end_zoom, "D2H", continued=False)

            # Wait 标记（仅对落在窗口内的 wait）
            if zoom_low_ms <= x_wait <= zoom_high_ms:
                ax2.plot(x_wait, y_compute + bar_h/2 + 0.60, marker='^',
                         markersize=11, color=C_WAIT, zorder=5)
                ax2.text(x_wait, y_compute + bar_h/2 + 0.78, "Wait D2H",
                         ha='center', va='bottom', fontsize=SUB_FS - 1,
                         color=C_WAIT, fontweight='bold', zorder=5)
        else:
            # 无 wait：画一小段并标识未结束
            bar_len = 0.6
            draw_migrate_bar(ax1, y, x_d2h, x_d2h + bar_len, "D2H", continued=True)

        # H2D（仅当落在主图范围内）
        if h2d_hook and h2d_hook in hook_map and h2d_hook <= main_max_hid:
            x_h2d = hook_end_ms(h2d_hook)
            bar_len = 0.45
            rect = FancyBboxPatch((x_h2d, y - bar_h/2 + 0.05), bar_len, bar_h - 0.10,
                                  boxstyle="round,pad=0.01,rounding_size=0.05",
                                  facecolor=C_H2D, edgecolor='none',
                                  linewidth=0, zorder=3)
            ax1.add_patch(rect)
            ax1.text(x_h2d + bar_len/2, y, "H2D", ha='center', va='center',
                     fontsize=SUB_FS - 2, color='white', fontweight='bold',
                     zorder=5, rotation=0)

        # EXT 标记：竖直虚线延长到行中心与水平箭头相接
        ext_ev = next((e for e in v["events"] if e["event_type"] == "extract"), None)
        if ext_ev and ext_ev["issued_hook"] in hook_map:
            x_ext = hook_end_ms(ext_ev["issued_hook"])
            target_ax = ax1 if ext_ev["issued_hook"] <= main_max_hid else ax2
            y_dot = y
            # 竖直虚线延长至行中心（与水平箭头相接）
            target_ax.plot([x_ext, x_ext],
                           [y_compute - bar_h/2, y_dot],
                           color=C_EXT, lw=1.2, linestyle='--', alpha=0.7, zorder=2)
            target_ax.plot(x_ext, y_dot, marker='o',
                           markersize=5, color=C_EXT, zorder=6)
            target_ax.text(x_ext, y_dot - 0.25, "EXT",
                           ha='center', va='top', fontsize=SUB_FS - 2,
                           color=C_EXT, fontweight='bold', zorder=6)
            # 水平箭头：EXT → D2H（在行中心，zorder 高于 D2H 条）
            if x_ext < x_d2h:
                target_ax.annotate("", xy=(x_d2h - 0.03, y_dot),
                                   xytext=(x_ext + 0.03, y_dot),
                                   arrowprops=dict(arrowstyle="->", color=C_EXT,
                                                   lw=1.2, linestyle=':', alpha=0.8),
                                   zorder=5)

    for idx, v in enumerate(visible):
        draw_migrate_for_tensor(v, idx)

    # ---------- 4. 时间刻度 ----------
    for t_ms in range(0, 40, 5):
        ax1.axvline(t_ms, color='#EEE', lw=0.8, linestyle='-', zorder=0)
        ax1.text(t_ms, -0.8, str(t_ms), ha='center', va='top',
                 fontsize=SUB_FS, color='#333')
    ax1.set_xticks([])

    if zoom_low_ms is not None and zoom_high_ms is not None:
        ticks = [zoom_low_ms, x_wait, zoom_high_ms] if x_wait else [zoom_low_ms, zoom_high_ms]
        for t_ms in ticks:
            ax2.axvline(t_ms, color='#EEE', lw=0.8, linestyle='-', zorder=0)
        ax2.set_xticks([round(zoom_low_ms, 1), round(x_wait, 1), round(zoom_high_ms, 1)])
        ax2.set_xticklabels([f"{zoom_low_ms:.1f}", f"{x_wait:.1f}", f"{zoom_high_ms:.1f}"],
                            fontsize=SUB_FS - 1)

    # ---------- 5. 图例 ----------
    legend_items = [
        mpatches.Patch(facecolor="#4472C4", label='Conv2d'),
        mpatches.Patch(facecolor="#ED7D31", label='BatchNorm2d'),
        mpatches.Patch(facecolor="#70AD47", label='ReLU'),
        mpatches.Patch(facecolor="#A5A5A5", label='MaxPool2d'),
        mpatches.Patch(facecolor=C_D2H, label='D2H 迁移'),
        Line2D([0, 1], [0, 0], color=C_EXT, lw=2, linestyle='--',
               label='EXT 事件'),
        Line2D([0, 1], [0, 0], color=C_WAIT, lw=2, linestyle='--',
               label='Wait D2H 同步点'),
    ]
    ax1.legend(handles=legend_items, loc='upper right',
               fontsize=SUB_FS - 2, frameon=True, fancybox=True,
               bbox_to_anchor=(0.99, 1.02), ncol=2)

    fig.suptitle("图2  InceptionV3 前向传播片段：计算流与迁移流并行工作时序图",
                 fontsize=TITLE_FS, fontweight='bold', y=0.98)

    # 先 tight_layout，再绘制断裂线（避免位置漂移）
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    # 断裂线装饰
    d = 0.012
    kwargs = dict(transform=fig.transFigure, color='k', clip_on=False, lw=1.2)
    x1_ax1 = ax1.get_position().x1
    x0_ax2 = ax2.get_position().x0
    y0 = ax1.get_position().y0
    y1 = ax1.get_position().y1
    fig.lines.append(Line2D([x1_ax1 - d, x1_ax1 + d], [y1 - d, y1 + d], **kwargs))
    fig.lines.append(Line2D([x1_ax1 - d, x1_ax1 + d], [y0 - d, y0 + d], **kwargs))

    out_path = os.path.join(OUT_DIR, "fig2_operator_gap_timeline_cn.png")
    plt.savefig(out_path, dpi=600, bbox_inches='tight', facecolor='white')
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

    branch_names = ["Branch_0_1x1", "Branch_1_5x5", "Branch_2_3x3dbl", "Branch_3_pool"]
    colors = ["#4472C4", "#ED7D31", "#70AD47", "#A5A5A5"]

    fig, ax = plt.subplots(figsize=(13, 5))

    module_start_ms = 0
    module_end_ms = 8.6068

    for idx, bname in enumerate(branch_names):
        y = len(branch_names) - idx
        bcolor = colors[idx]
        ops = [b for b in branches if b["branch_name"] == bname]
        total_dur = summary[bname]["total_duration_ms"]
        window = summary[bname]["early_window_ms"]

        # Branch 执行条
        ax.barh(y, total_dur, left=module_start_ms, height=0.55,
                color=bcolor, edgecolor="black", linewidth=0.8, alpha=0.9)

        # 内部算子细分
        for op in ops:
            s = op["rel_start_us"] / 1000
            d = op["duration_us"] / 1000
            ax.barh(y, d, left=s, height=0.55,
                    color=bcolor, edgecolor="white", linewidth=0.3, alpha=0.5)

        # 左侧标签
        label = bname.replace("Branch_", "").replace("_", "\n")
        ax.text(module_start_ms - 0.15, y, label,
                ha="right", va="center", fontsize=9, fontweight="bold")

        # 总时长标注
        ax.text(module_start_ms + total_dur/2, y, f"{total_dur:.2f}ms",
                ha="center", va="center", fontsize=8, color="white", fontweight="bold")

        # 早期迁移窗口阴影+双箭头标注
        if window > 0:
            start_win = module_start_ms + total_dur
            ax.axvspan(start_win, module_end_ms, ymin=(y-0.28)/5, ymax=(y+0.28)/5,
                       color="#E74C3C", alpha=0.12)
            ax.annotate("", xy=(module_end_ms, y), xytext=(start_win, y),
                        arrowprops=dict(arrowstyle="<->", color="#C0392B", lw=1.3))
            ax.text((start_win + module_end_ms)/2, y + 0.32,
                    f"{window:.2f}ms", ha="center", va="bottom",
                    fontsize=8, color="#C0392B", fontweight="bold")

    # 标题与轴
    ax.set_xlim(-0.5, module_end_ms + 0.5)
    ax.set_ylim(0.3, len(branch_names) + 0.7)
    ax.set_xlabel("相对时间 (ms)", fontsize=12)
    ax.set_ylabel("分支", fontsize=12)
    ax.set_yticks([])
    ax.set_title("图3  Mixed_5b 多分支早期迁移窗口示意图", fontsize=14)
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig3_multi_branch_early_window_cn.png")
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    draw_fig2()
    draw_fig3()
