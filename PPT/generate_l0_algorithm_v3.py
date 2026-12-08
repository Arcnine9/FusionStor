#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
重绘 L0 算法图（v3）：
- 与 fig_offline_analyzer_flowchart_v4.png 保持一致的黑框白底风格；
- 在 L0 伪代码中加入“最早预取机制”；
- 中文 Algorithm 环境，不出现冗长函数名。
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FONT_PATH = os.path.join(OUTPUT_DIR, 'patent_figures', 'fonts', 'NotoSansCJKsc-Regular.otf')
font_zh = FontProperties(fname=FONT_PATH)
font_zh_s = FontProperties(fname=FONT_PATH, size=10)
font_zh_xs = FontProperties(fname=FONT_PATH, size=9)

BLACK = '#000000'
GRAY = '#444444'


def draw_algorithm_v3(save_path):
    fig, ax = plt.subplots(figsize=(12, 9))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 9)
    ax.axis('off')

    # 标题：Algorithm 1
    ax.text(0.6, 8.55, 'Algorithm 1', ha='left', va='center',
            fontsize=13, fontweight='bold', color=BLACK, fontproperties=font_zh_s)
    ax.text(6.0, 8.15, 'L0 速度优先调度：带最早预取机制',
            ha='center', va='center', fontsize=15, fontweight='bold',
            color=BLACK, fontproperties=font_zh)

    # 输入/输出
    ax.text(0.6, 7.70, '输入：', ha='left', va='center',
            fontsize=11, fontweight='bold', color=BLACK, fontproperties=font_zh_s)
    ax.text(1.6, 7.70,
            '张量集合 T；PCIe 带宽 B_max；系统延迟 l；GPU 容量 C；显存阈值 M',
            ha='left', va='center', fontsize=10, color=BLACK, fontproperties=font_zh_s)

    ax.text(0.6, 7.35, '输出：', ha='left', va='center',
            fontsize=11, fontweight='bold', color=BLACK, fontproperties=font_zh_s)
    ax.text(1.6, 7.35, '迁移事件列表 E（卸载 / 预取事件）',
            ha='left', va='center', fontsize=10, color=BLACK, fontproperties=font_zh_s)

    # 主体框
    box = FancyBboxPatch((0.4, 0.5), 11.2, 6.5,
                         boxstyle="round,pad=0.02,rounding_size=0.12",
                         facecolor='white', edgecolor=BLACK, linewidth=1.2)
    ax.add_patch(box)

    algo_lines = [
        ("1: ", "for each tensor t ∈ T do", True),
        ("2:     ", "value(t) ← size(t) × min(inactive_duration(t), transfer_time(t))", False),
        ("3: ", "end for", True),
        ("4: ", "sort T by value(t) in descending order", False),
        ("5: ", "E ← ∅", False),
        ("6: ", "for each t in sorted T do", True),
        ("7:     ", "if hidden_interval(t) can be fully overlapped with computation then", True),
        ("8:         ", "target ← select_destination(t, B_max)      // SSD 或 CPU", False),
        ("9:         ", "schedule offload(t) at death(t) to target", False),
        ("10:        ", "// 最早预取机制：不突破显存阈值 M 的前提下尽早预取回 GPU", False),
        ("11:        ", "earliest_feasible ← death(t) + transfer_time_offload(t) + l", False),
        ("12:        ", "latest_prefetch ← birth(t) − transfer_time_prefetch(t) − l", False),
        ("13:        ", "prefetch_time ← earliest_feasible", False),
        ("14:        ", "while GPU_memory_at(prefetch_time) + size(t) > M and prefetch_time < latest_prefetch do", True),
        ("15:            ", "prefetch_time ← next_hook_time_after(prefetch_time)", False),
        ("16:        ", "end while", True),
        ("17:        ", "if prefetch_time ≤ latest_prefetch then", True),
        ("18:            ", "schedule prefetch(t) at prefetch_time from target", False),
        ("19:        ", "end if", True),
        ("20:     ", "end if", True),
        ("21: ", "end for", True),
        ("22: ", "return E", False),
    ]

    y_start = 6.65
    line_height = 0.26
    for i, (prefix, body, bold) in enumerate(algo_lines):
        y = y_start - i * line_height
        full = prefix + body
        ax.text(0.65, y, full, ha='left', va='center', fontsize=10,
                color=BLACK, fontproperties=font_zh_xs,
                fontweight='bold' if bold else 'normal')

    # 底部注释
    note = (
        "关键性质：(1) 按迁移价值贪心选择；(2) 仅调度可被计算完全掩盖的张量；"
        "(3) 动态选择 SSD/CPU 目标；(4) 最早预取机制：offload 完成后立即尝试预取，"
        "若会突破显存阈值则推迟到下一个 Hook 边界，直到既不超阈值又能赶上 birth(t)。"
    )
    ax.text(6.0, 0.25, note, ha='center', va='center', fontsize=9,
            color=GRAY, wrap=True, linespacing=1.15, fontproperties=font_zh_xs)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white', pad_inches=0.2)
    plt.close()
    print(f"[FIG] Algorithm v3 saved: {save_path}")


if __name__ == '__main__':
    out = os.path.join(OUTPUT_DIR, 'fig_l0_algorithm_v3.png')
    draw_algorithm_v3(out)
