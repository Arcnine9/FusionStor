#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成 PPT 需要的两张图：
1. 离线分析器流程图（横向 6 步，含昇腾特化标注）
2. L0 算法伪代码图（标准 Algorithm 格式，含 SSD/CPU 双目标选择）
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties
import numpy as np

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# 使用本地中文字体，避免系统缺字体导致方块
FONT_PATH = os.path.join(OUTPUT_DIR, 'patent_figures', 'fonts', 'NotoSansCJKsc-Regular.otf')
font_zh = FontProperties(fname=FONT_PATH)
plt.rcParams['axes.unicode_minus'] = False

# 统一配色
color_primary = '#4472C4'      # 主蓝
color_secondary = '#ED7D31'    # 橙
color_green = '#70AD47'          # 绿
color_gray = '#A5A5A5'         # 灰
color_light_blue = '#E8F4FD'     # 浅蓝背景
color_bg = '#FAFAFA'


def draw_flowchart(save_path):
    """离线分析器流程图：横向 6 步。"""
    fig, ax = plt.subplots(figsize=(18, 6))
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor(color_bg)
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 6)
    ax.axis('off')

    steps = [
        ("1. 模型输入\n(PyTorch Model)", "输入模型定义、batch\n与分辨率配置"),
        ("2. 编译器前端\n(torch.fx / Custom)", "解析模型结构\n识别可 hook 层"),
        ("3. AST 解析\n(Computation Graph)", "建立层间数据依赖\n分配 hook_id"),
        ("4. 算子级采样\n(Pre-profiling)", "在昇腾 910B 实测\n记录前向/反向时间"),
        ("5. 时间戳对齐\n(birth/death)", "张量依赖与实测时间对齐\n计算 birth/death"),
        ("6. 生命周期文件\n(tensor_lifecycle.txt)", "输出生命周期文件\n与 hook 时间配置"),
    ]

    box_w, box_h = 2.5, 1.8
    start_x = 0.6
    y_center = 3.3
    gap = 0.3

    for i, (title, desc) in enumerate(steps):
        x = start_x + i * (box_w + gap)
        # 主步骤框
        box = FancyBboxPatch((x, y_center - box_h / 2), box_w, box_h,
                             boxstyle="round,pad=0.05,rounding_size=0.15",
                             facecolor=color_primary if i < 3 else color_green,
                             edgecolor='white', linewidth=2, alpha=0.9)
        ax.add_patch(box)
        ax.text(x + box_w / 2, y_center + 0.35, title, ha='center', va='center',
                fontsize=9, fontweight='bold', color='white', wrap=True,
                fontproperties=font_zh)
        ax.text(x + box_w / 2, y_center - 0.45, desc, ha='center', va='center',
                fontsize=7, color='white', wrap=True, linespacing=1.3,
                fontproperties=font_zh)

        # 箭头
        if i < len(steps) - 1:
            ax.annotate('', xy=(x + box_w + gap - 0.05, y_center),
                        xytext=(x + box_w + 0.05, y_center),
                        arrowprops=dict(arrowstyle='->', color=color_gray, lw=2))

    # 昇腾特化标注框
    annotations = [
        ("Ascend 特化：\n矩阵乘前后格式转换算子特殊处理", 3.0, 1.2),
        ("Loss 转折点生成 2N 个 Hook_Node\n(N=前向可 hook 层数)", 9.0, 1.2),
        ("时间采样依赖真实 910B 执行\n非编译器静态估算", 15.0, 1.2),
    ]
    for text, x, y in annotations:
        bbox = dict(boxstyle='round,pad=0.4', facecolor=color_light_blue,
                    edgecolor=color_primary, linewidth=1.5, alpha=0.95)
        ax.text(x, y, text, ha='center', va='center', fontsize=8,
                bbox=bbox, color='#1a1a2e', linespacing=1.3,
                fontproperties=font_zh)

    # 标注连线
    ax.annotate('', xy=(3.0, 2.0), xytext=(3.0, 2.4),
                arrowprops=dict(arrowstyle='->', color=color_primary, lw=1.2))
    ax.annotate('', xy=(9.0, 2.0), xytext=(9.0, 2.4),
                arrowprops=dict(arrowstyle='->', color=color_primary, lw=1.2))
    ax.annotate('', xy=(15.0, 2.0), xytext=(15.0, 2.4),
                arrowprops=dict(arrowstyle='->', color=color_primary, lw=1.2))

    ax.set_title('离线分析器流程：编译器驱动的张量生命周期获取（昇腾 910B）',
                 fontsize=14, fontweight='bold', pad=20, fontproperties=font_zh)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[FIG] Flowchart saved: {save_path}")


def draw_algorithm(save_path):
    """L0 算法伪代码图（标准 Algorithm 格式）。"""
    fig, ax = plt.subplots(figsize=(12, 9))
    fig.patch.set_facecolor('#ffffff')
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 9)
    ax.axis('off')

    # 标题
    ax.text(6, 8.6, '算法：L0 速度优先调度',
            ha='center', va='center', fontsize=14, fontweight='bold',
            fontproperties=font_zh)
    ax.text(6, 8.25, '输入：张量集合 T，带宽 B_max，延迟 l，GPU 容量 C',
            ha='center', va='center', fontsize=11, style='italic',
            fontproperties=font_zh)
    ax.text(6, 7.95, '输出：迁移事件列表 E（预取/卸载事件）',
            ha='center', va='center', fontsize=11, style='italic',
            fontproperties=font_zh)

    # 算法主体框
    box = FancyBboxPatch((0.5, 0.5), 11, 7.2,
                         boxstyle="round,pad=0.05,rounding_size=0.15",
                         facecolor=color_bg, edgecolor=color_primary,
                         linewidth=2, alpha=0.9)
    ax.add_patch(box)

    algo_lines = [
        "1:  for each tensor t ∈ T do",
        "2:      value(t) ← size(t) × max_hidden_time(t)      // migration value",
        "3:  end for",
        "4:  Sort T by value(t) in descending order",
        "5:  E ← ∅",
        "6:  for each t in sorted T do",
        "7:      trans_time ← size(t) / B_max + l",
        "8:      if hidden_interval(t) ≥ trans_time then     // fully overlapped?",
        "9:          if bandwidth_pressure(SSD) < bandwidth_pressure(CPU) then",
        "10:             target ← SSD",
        "11:         else",
        "12:             target ← CPU",
        "13:         end if",
        "14:         E ← E ∪ {offload(t) at death(t), target}",
        "15:         E ← E ∪ {prefetch(t) at birth(t) − trans_time, target}",
        "16:     end if",
        "17: end for",
        "18: return E",
    ]

    y_start = 7.3
    line_height = 0.38
    for i, line in enumerate(algo_lines):
        y = y_start - i * line_height
        ax.text(0.9, y, line, ha='left', va='center', fontsize=10,
                color='#1a1a2e', fontproperties=font_zh)

    # 底部注释
    note_text = (
        "关键性质：(1) 按迁移价值贪心选择；"
        "(2) 仅当张量的非活跃区间能完全隐藏传输时才调度；"
        "(3) 根据 SSD/CPU 带宽压力动态选择迁移目标。"
    )
    ax.text(6, 0.25, note_text, ha='center', va='center', fontsize=9,
            color='#555555', wrap=True, linespacing=1.2,
            fontproperties=font_zh)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[FIG] Algorithm saved: {save_path}")


def main():
    flowchart_path = os.path.join(OUTPUT_DIR, 'fig_offline_analyzer_flowchart.png')
    algorithm_path = os.path.join(OUTPUT_DIR, 'fig_l0_algorithm.png')
    draw_flowchart(flowchart_path)
    draw_algorithm(algorithm_path)


if __name__ == '__main__':
    main()
