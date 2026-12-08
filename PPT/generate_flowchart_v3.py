#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
重绘离线分析器流程图（v3）：
- 黑框黑字白底、细线；
- 突出代码里实际做的分析：AST 展开、层/张量分类、kernel 生成、
  Hook_Node 生成、birth/death/interval 计算、Tag 分类、最终输出。
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FONT_PATH = os.path.join(OUTPUT_DIR, 'patent_figures', 'fonts', 'NotoSansCJKsc-Regular.otf')
font_zh = FontProperties(fname=FONT_PATH)
font_zh_s = FontProperties(fname=FONT_PATH, size=9)
font_zh_xs = FontProperties(fname=FONT_PATH, size=8)

BLACK = '#000000'
GRAY = '#444444'


def add_box(ax, x, y, w, h, title, body, title_size=10, body_size=8.5):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.01,rounding_size=0.06",
                         facecolor='white', edgecolor=BLACK, linewidth=0.9)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.18, title, ha='center', va='top',
            fontsize=title_size, fontweight='bold', color=BLACK, fontproperties=font_zh)
    ax.text(x + w / 2, y + h / 2 - 0.06, body, ha='center', va='center',
            fontsize=body_size, color=BLACK, linespacing=1.15,
            fontproperties=font_zh_xs if len(body) > 80 else font_zh_s)


def add_arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=BLACK, lw=0.9,
                                connectionstyle="arc3,rad=0"))


def draw_flowchart_v3(save_path):
    fig, ax = plt.subplots(figsize=(14, 11))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 11)
    ax.axis('off')

    # 左栏：编译与图构建
    left_x = 0.6
    box_w = 5.8
    box_h = 0.95

    stages_left = [
        ("1. 模型信息输入", "model_info.txt / transformer 算子清单\n由 PyTorch 脚本导出网络结构"),
        ("2. Lex / Bison 编译", "scanner.l 词法分析 → parser.y / cfg.y 语法分析\n生成 AST（Model / Layer / OperatorBlock / SeqBlock）"),
        ("3. Model::Analysis()", "递归遍历 AST：OperatorBlock 创建 Model_Layer\nUserBlock（BasicBlock / Bottleneck）展开残差连接、插入 Add / ReLU"),
        ("4. 层尺寸传播", "layer_pre_pass_datasize()\n按算子类型传播 N×C×H×W，建立 previous / next 层依赖"),
    ]

    y = 9.8
    for title, body in stages_left:
        add_box(ax, left_x, y, box_w, box_h, title, body)
        if y < 9.8:
            add_arrow(ax, left_x + box_w / 2, y + box_h, left_x + box_w / 2, y + box_h + 0.05)
        y -= box_h + 0.35

    # 右栏：张量与 kernel 分析
    right_x = 7.6
    stages_right = [
        ("5. 张量创建与分类", "layer_first_pass_dataflow()\n为每层生成 input / output / weight / d_weight /\nd_input / d_output / bias / workspace / mask 等张量"),
        ("6. Ascend Kernel 列表", "layer_second_pass_scheduling_kernels_ascend()\n将层映射为 A_Conv2D / A_MatMulV2 / A_BNTraining /\nA_Relu 等昇腾算子（含格式转换）"),
        ("7. Hook_Node 生成", "init_hook_nodes()\n标记 Conv/BN/ReLU/Pool/Linear/Dropout 为可 hook\n分配 hook_id，生成 2N 个前向+反向 Hook_Node"),
        ("8. 真实 910B 时间采样", "loadHookNodeTimes() 读入 hookNode_time_table\n记录每个 Hook_Node 的实际起止时间（us）"),
        ("9. 生命周期计算", "tensor_first_pass_liveness_analysis() 得 birth_kid / death_kid\ntensor_second_pass_interval_formation() 得 hidden intervals"),
        ("10. 张量 Tag 分类", "Tensor::init_tag() 按在层中的角色标记：\ninput / output / weight / d_input / d_output /\nd_weight / bias / d_bias / workspace"),
        ("11. 输出文件", "tensor_lifecycle.txt：id, size, birth, death, intervals\nhookNode_time.config：每个 Hook_Node 的时间戳\ntensor_layer.config：带 tag 的详细张量生命周期"),
    ]

    y = 9.8
    for title, body in stages_right:
        add_box(ax, right_x, y, box_w, box_h, title, body)
        if y < 9.8:
            add_arrow(ax, right_x + box_w / 2, y + box_h, right_x + box_w / 2, y + box_h + 0.05)
        y -= box_h + 0.35

    # 左右连接：步骤4 -> 步骤5
    ax.annotate('', xy=(right_x, 9.8 + box_h / 2), xytext=(left_x + box_w, 9.8 + box_h / 2),
                arrowprops=dict(arrowstyle='->', color=BLACK, lw=0.9))

    # 底部说明
    note = (
        "核心分类逻辑：代码先通过 AST 将模型展开为层链；再按层类型为每个算子创建特定张量（如 Conv 的 input/weight/output/d_input/d_weight）；"
        "接着映射到昇腾算子并采样真实时间；最终用 kernel 级输入输出依赖计算每个张量的 birth/death 和可隐藏的 inactive intervals，"
        "并按张量角色打 tag，供后续 L0/L1/L2 迁移策略筛选可 offload 目标。"
    )
    ax.text(7.0, 0.35, note, ha='center', va='center', fontsize=9,
            color=GRAY, wrap=True, linespacing=1.15, fontproperties=font_zh_s)

    ax.set_title('离线分析器内部流程：从模型信息到张量生命周期分类',
                 fontsize=15, fontweight='bold', pad=12, color=BLACK, fontproperties=font_zh)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white', pad_inches=0.15)
    plt.close()
    print(f"[FIG] Flowchart v3 saved: {save_path}")


if __name__ == '__main__':
    out = os.path.join(OUTPUT_DIR, 'fig_offline_analyzer_flowchart_v3.png')
    draw_flowchart_v3(out)
