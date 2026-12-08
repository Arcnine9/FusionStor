#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
重绘离线分析器流程图（v4）：
- 参考 v3 的 11 步结构；
- 框内保留精炼标题 + 自然语言备注（不出现冗长函数名）；
- 黑白风格，适配 PPT。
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

BLACK = '#000000'
GRAY = '#444444'


def add_box(ax, x, y, w, h, title, body=None, title_size=11, body_size=9):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.01,rounding_size=0.08",
                         facecolor='white', edgecolor=BLACK, linewidth=1.0)
    ax.add_patch(box)
    if body:
        ax.text(x + w / 2, y + h - 0.18, title, ha='center', va='top',
                fontsize=title_size, fontweight='bold', color=BLACK, fontproperties=font_zh)
        ax.text(x + w / 2, y + h / 2 - 0.10, body, ha='center', va='center',
                fontsize=body_size, color=BLACK, linespacing=1.15,
                fontproperties=font_zh_s)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center',
                fontsize=title_size, fontweight='bold', color=BLACK,
                linespacing=1.15, fontproperties=font_zh)


def add_arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=BLACK, lw=1.0,
                                connectionstyle="arc3,rad=0"))


def draw_flowchart_v4(save_path):
    fig, ax = plt.subplots(figsize=(14, 11))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 11)
    ax.axis('off')

    left_x = 0.6
    box_w = 5.8
    box_h = 0.95
    gap_y = 0.35

    # 左栏：编译与图构建（从上到下）
    stages_left = [
        ("1. 模型信息输入", "读取结构化网络描述\n获取层类型、连接关系与超参数"),
        ("2. 词法与语法解析", "Lex 拆分 token，Bison 按规则\n生成抽象语法树 AST"),
        ("3. AST 展开与层链构建", "递归遍历 AST，普通算子直接建层\n残差块展开并补齐 Add / ReLU"),
        ("4. 层尺寸传播", "沿层链逐层推导输出形状\n建立层间前后依赖关系"),
    ]

    prev_y = None
    y = 9.8
    for title, body in stages_left:
        add_box(ax, left_x, y, box_w, box_h, title, body)
        if prev_y is not None:
            add_arrow(ax, left_x + box_w / 2, prev_y,
                      left_x + box_w / 2, y + box_h)
        prev_y = y
        y -= box_h + gap_y

    # 右栏：张量与生命周期分析（从上到下）
    right_x = 7.6
    stages_right = [
        ("5. 张量创建与分类", "为每层创建输入、输出、权重\n梯度及临时工作张量"),
        ("6. 昇腾算子映射", "将通用层映射为昇腾 kernel\n补齐必要的格式转换"),
        ("7. Hook 节点生成", "识别可插桩层并分配编号\n在 Loss 转折点区分前向与反向"),
        ("8. 真实硬件时间采样", "在 910B 上预执行\n记录每个 Hook 边界的实际时间戳"),
        ("9. 生命周期计算", "确定张量 birth / death\n提取可被隐藏的非活跃区间"),
        ("10. 张量角色标注", "按张量在该层中的作用打标\n输入 / 输出 / 权重 / 梯度等"),
        ("11. 生命周期文件输出", "输出张量生命周期、Hook 时间配置\n及带 tag 的详细文件"),
    ]

    prev_y = None
    y = 9.8
    for title, body in stages_right:
        add_box(ax, right_x, y, box_w, box_h, title, body)
        if prev_y is not None:
            add_arrow(ax, right_x + box_w / 2, prev_y,
                      right_x + box_w / 2, y + box_h)
        prev_y = y
        y -= box_h + gap_y

    # 左右连接：步骤4 -> 步骤5
    left_last_y = 9.8 - 3 * (box_h + gap_y)
    add_arrow(ax, left_x + box_w, left_last_y + box_h / 2,
              right_x, 9.8 + box_h / 2)

    # 底部说明
    note = (
        "核心思路：先通过 AST 将模型展开为层链，再按层类型创建张量并映射到昇腾算子；"
        "结合真实 910B 时间采样，计算每个张量的 birth/death 与可隐藏区间，最终输出供运行时使用的生命周期文件。"
    )
    ax.text(7.0, 0.35, note, ha='center', va='center', fontsize=9,
            color=GRAY, wrap=True, linespacing=1.15, fontproperties=font_zh_s)

    ax.set_title('离线分析器流程：从模型信息到张量生命周期文件',
                 fontsize=15, fontweight='bold', pad=12, color=BLACK, fontproperties=font_zh)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white', pad_inches=0.15)
    plt.close()
    print(f"[FIG] Flowchart v4 saved: {save_path}")


if __name__ == '__main__':
    out = os.path.join(OUTPUT_DIR, 'fig_offline_analyzer_flowchart_v4.png')
    draw_flowchart_v4(out)
