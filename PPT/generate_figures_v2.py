#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
重绘 PPT 需要的两张图：
1. 离线分析器流程图：黑框黑字白底、细线，突出 lex/bison 编译模型信息。
2. L0 算法伪代码图：仿英文论文 Algorithm 环境，serif 标题 + monospace 正文。
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FONT_PATH = os.path.join(OUTPUT_DIR, 'patent_figures', 'fonts', 'NotoSansCJKsc-Regular.otf')
font_zh = FontProperties(fname=FONT_PATH)

# 英文论文风格字体
font_serif = FontProperties(family='DejaVu Serif', size=12)
font_mono = FontProperties(family='DejaVu Sans Mono', size=11)
font_zh_title = FontProperties(fname=FONT_PATH, size=12)

BLACK = '#000000'
GRAY = '#666666'


def draw_flowchart_v2(save_path):
    """离线分析器流程图：黑框黑字白底、细线，突出 lex/bison。"""
    fig, ax = plt.subplots(figsize=(16, 7))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7)
    ax.axis('off')

    # 主要步骤，从左到右分上下两行
    steps_top = [
        ("1. 模型信息输入", "model_info.txt\n(PyTorch 模型定义)"),
        ("2. Lex 词法分析", "scanner.l\n识别算子/参数 Token"),
        ("3. Bison 语法分析", "parser.y / cfg.y\n生成 AST 节点"),
        ("4. AST → 计算图", "Model::Analysis()\n构建 forward_layers\n层间数据依赖"),
    ]
    steps_bottom = [
        ("7. 生命周期文件", "tensor_lifecycle.txt\nhookNode_time.config"),
        ("6. 时间戳匹配", "birth_kid / death_kid\n非活跃 interval 列表"),
        ("5. 昇腾 910B 采样", "算子级预执行\nhookNode_time_table"),
    ]

    box_w, box_h = 2.6, 1.4
    gap = 0.4
    start_x = 0.7
    y_top = 4.6
    y_bottom = 1.8

    def draw_box(x, y, title, body):
        box = FancyBboxPatch((x, y - box_h / 2), box_w, box_h,
                             boxstyle="round,pad=0.02,rounding_size=0.08",
                             facecolor='white', edgecolor=BLACK, linewidth=1.2)
        ax.add_patch(box)
        ax.text(x + box_w / 2, y + 0.25, title, ha='center', va='center',
                fontsize=11, fontweight='bold', color=BLACK, fontproperties=font_zh)
        ax.text(x + box_w / 2, y - 0.35, body, ha='center', va='center',
                fontsize=9, color=BLACK, linespacing=1.25,
                fontproperties=font_zh)

    # 上排箭头
    for i, (title, body) in enumerate(steps_top):
        x = start_x + i * (box_w + gap)
        draw_box(x, y_top, title, body)
        if i < len(steps_top) - 1:
            ax.annotate('', xy=(x + box_w + gap - 0.05, y_top),
                        xytext=(x + box_w + 0.05, y_top),
                        arrowprops=dict(arrowstyle='->', color=BLACK, lw=1))

    # 下排箭头（从右到左）
    for i, (title, body) in enumerate(steps_bottom):
        x = start_x + i * (box_w + gap)
        draw_box(x, y_bottom, title, body)
        if i < len(steps_bottom) - 1:
            ax.annotate('', xy=(x + box_w + gap - 0.05, y_bottom),
                        xytext=(x + box_w + 0.05, y_bottom),
                        arrowprops=dict(arrowstyle='->', color=BLACK, lw=1))

    # 上下排连接：从 AST -> 计算图 (top right)  down to 昇腾采样 (bottom right)
    x_connect_top = start_x + 3 * (box_w + gap) + box_w / 2
    x_connect_bottom = start_x + 2 * (box_w + gap) + box_w / 2
    ax.annotate('', xy=(x_connect_top, y_top - box_h / 2 - 0.1),
                xytext=(x_connect_top, y_bottom + box_h / 2 + 0.1),
                arrowprops=dict(arrowstyle='->', color=BLACK, lw=1))

    # 特化标注（黑框灰底，细线）
    annotations = [
        ("Bison 对 ResNet BasicBlock / Bottleneck\n进行特殊语法展开：插入缺失 ReLU、Add 节点", 3.5, 6.5),
        ("Loss 转折点作为反向起点，\n生成 2N 个 Hook_Node", 8.0, 6.5),
        ("时间采样在真实 910B 执行，\n非编译器静态估算", 12.5, 6.5),
    ]
    for text, x, y in annotations:
        bbox = dict(boxstyle='round,pad=0.35', facecolor='#F5F5F5',
                    edgecolor=BLACK, linewidth=1, alpha=1.0)
        ax.text(x, y, text, ha='center', va='center', fontsize=9,
                bbox=bbox, color=BLACK, linespacing=1.2,
                fontproperties=font_zh)

    # 标注连线
    for x in [3.5, 8.0, 12.5]:
        ax.plot([x, x], [6.15, 5.35], color=BLACK, lw=0.8)
        ax.plot([x, x], [5.35, 5.2], color=BLACK, lw=0.8)
        ax.plot([x - 0.05, x, x + 0.05], [5.25, 5.15, 5.25], color=BLACK, lw=0.8)

    ax.set_title('Offline Analyzer Workflow: Lex/Bison-based Model Compilation + Ascend 910B Profiling',
                 fontsize=14, fontweight='bold', pad=15, color=BLACK, fontproperties=font_serif)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[FIG] Flowchart saved: {save_path}")


def draw_algorithm_v2(save_path):
    """L0 算法伪代码：英文论文 Algorithm 环境风格。"""
    fig, ax = plt.subplots(figsize=(10, 8.0))
    fig.patch.set_facecolor('white')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.0)
    ax.axis('off')

    # Algorithm 标题：仿 \begin{algorithm} ... \caption{...}
    ax.text(0.5, 7.65, 'Algorithm 1', ha='left', va='center',
            fontsize=13, fontweight='bold', color=BLACK, fontproperties=font_serif)
    ax.text(5.0, 7.25, 'L0 Speed-Priority Tensor Migration Scheduling',
            ha='center', va='center', fontsize=14, fontweight='bold',
            color=BLACK, fontproperties=font_serif)

    # 输入输出
    ax.text(0.7, 6.85, 'Input:', ha='left', va='center', fontsize=12,
            fontweight='bold', color=BLACK, fontproperties=font_serif)
    ax.text(1.7, 6.85,
            'Tensor set T; PCIe bandwidth B_max; system latency l; GPU capacity C',
            ha='left', va='center', fontsize=11, color=BLACK, fontproperties=font_serif)
    ax.text(0.7, 6.50, 'Output:', ha='left', va='center', fontsize=12,
            fontweight='bold', color=BLACK, fontproperties=font_serif)
    ax.text(1.7, 6.50, 'Migration event list E (prefetch/offload events)',
            ha='left', va='center', fontsize=11, color=BLACK, fontproperties=font_serif)

    # 主体框
    box = FancyBboxPatch((0.4, 0.5), 9.2, 5.5,
                         boxstyle="round,pad=0.02,rounding_size=0.12",
                         facecolor='white', edgecolor=BLACK, linewidth=1.2)
    ax.add_patch(box)

    algo_lines = [
        ("1: ", "for each tensor t in T do", True),
        ("2:     ", "value(t) <- size(t) * hidden_time(t)", False),
        ("3: ", "end for", True),
        ("4: ", "sort T by value(t) in descending order", False),
        ("5: ", "E <- empty set", False),
        ("6: ", "for each t in T in sorted order do", True),
        ("7:     ", "trans_time <- size(t) / B_max + l", False),
        ("8:     ", "if hidden_interval(t) >= trans_time then", True),
        ("9:         ", "if bw_pressure(SSD) < bw_pressure(CPU) then", True),
        ("10:             ", "target <- SSD", False),
        ("11:         ", "else", True),
        ("12:             ", "target <- CPU", False),
        ("13:         ", "end if", True),
        ("14:         ", "schedule offload(t) at death(t) to target", False),
        ("15:         ", "schedule prefetch(t) at birth(t) - trans_time from target", False),
        ("16:     ", "end if", True),
        ("17: ", "end for", True),
        ("18: ", "return E", True),
    ]

    y_start = 5.55
    line_height = 0.27
    for i, (prefix, body, bold) in enumerate(algo_lines):
        y = y_start - i * line_height
        full = prefix + body
        ax.text(0.7, y, full, ha='left', va='center', fontsize=11,
                color=BLACK, fontproperties=font_mono, fontweight='bold' if bold else 'normal')

    # 底部注释
    note = (
        "Key properties: (1) greedy selection by migration value; "
        "(2) only tensors whose inactive intervals fully hide transfer are scheduled; "
        "(3) target location dynamically chosen between SSD and CPU based on bandwidth pressure."
    )
    ax.text(5.0, 0.25, note, ha='center', va='center', fontsize=10,
            color=GRAY, wrap=True, linespacing=1.15, fontproperties=font_serif)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white', pad_inches=0.2)
    plt.close()
    print(f"[FIG] Algorithm saved: {save_path}")


def main():
    flow_path = os.path.join(OUTPUT_DIR, 'fig_offline_analyzer_flowchart_v2.png')
    algo_path = os.path.join(OUTPUT_DIR, 'fig_l0_algorithm_v2.png')
    draw_flowchart_v2(flow_path)
    draw_algorithm_v2(algo_path)


if __name__ == '__main__':
    main()
