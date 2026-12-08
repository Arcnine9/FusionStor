#!/usr/bin/env python3
"""
图2 时间优先的事件生成逻辑流程图 —— Matplotlib 绘制版
纵向流程图，黑框白底，适合贴入 Word
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "../output")
FONT_PATH = os.path.join(SCRIPT_DIR, "../fonts/NotoSansCJKsc-Regular.otf")
os.makedirs(OUT_DIR, exist_ok=True)

from matplotlib import font_manager
font_manager.fontManager.addfont(FONT_PATH)
prop = font_manager.FontProperties(fname=FONT_PATH)
plt.rcParams['font.family'] = prop.get_name()
plt.rcParams['axes.unicode_minus'] = False


def draw():
    fig, ax = plt.subplots(figsize=(14, 24))
    ax.set_xlim(0, 14)
    ax.set_ylim(-15, 21)
    ax.axis('off')

    NODE_LW = 2.2
    ARROW_LW = 1.6
    MAIN_X = 5.0
    LABEL_FS = 16
    SUB_FS = 14
    BRANCH_FS = 14

    # ========== 节点绘制函数 ==========
    def round_box(ax, x, y, w, h, title, subtitle=None):
        box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                             boxstyle="round,pad=0.02,rounding_size=0.2",
                             facecolor='white', edgecolor='black',
                             linewidth=NODE_LW, zorder=3)
        ax.add_patch(box)
        if subtitle:
            ax.text(x, y + 0.12, title, ha='center', va='center',
                    fontsize=LABEL_FS, fontweight='bold', color='black', zorder=4)
            ax.text(x, y - 0.20, subtitle, ha='center', va='center',
                    fontsize=SUB_FS, color='#333', zorder=4)
        else:
            ax.text(x, y, title, ha='center', va='center',
                    fontsize=LABEL_FS, fontweight='bold', color='black', zorder=4)
        return box

    def diamond(ax, x, y, w, h, text):
        pts = np.array([[x, y+h/2], [x+w/2, y], [x, y-h/2], [x-w/2, y]])
        poly = Polygon(pts, closed=True, facecolor='white', edgecolor='black',
                       linewidth=NODE_LW, zorder=3)
        ax.add_patch(poly)
        ax.text(x, y, text, ha='center', va='center',
                fontsize=LABEL_FS, fontweight='bold', color='black', zorder=4)
        return poly

    def v_arrow(ax, x, y1, y2, label=None, loff=(0, 0.12)):
        ax.annotate("", xy=(x, y2), xytext=(x, y1),
                    arrowprops=dict(arrowstyle="->", color='black',
                                    lw=ARROW_LW, mutation_scale=14))
        if label:
            ax.text(x + loff[0], (y1+y2)/2 + loff[1], label,
                    ha='center', va='bottom', fontsize=BRANCH_FS,
                    color='black', fontweight='bold', zorder=5)

    def h_arrow(ax, x1, x2, y, label=None, loff=(0, 0.15)):
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="->", color='black',
                                    lw=ARROW_LW, mutation_scale=14))
        if label:
            ax.text((x1+x2)/2 + loff[0], y + loff[1], label,
                    ha='center', va='bottom', fontsize=BRANCH_FS,
                    color='black', fontweight='bold', zorder=5)

    def return_path(ax, from_xy, to_xy, via_x, branch_label):
        """从判断节点右侧绕回主流程的折线箭头"""
        fx, fy = from_xy
        tx, ty = to_xy
        # 水平向右
        ax.plot([fx, via_x], [fy, fy], 'k-', lw=ARROW_LW, zorder=2)
        # 垂直到目标高度
        ax.plot([via_x, via_x], [fy, ty], 'k-', lw=ARROW_LW, zorder=2)
        # 水平指向目标
        ax.annotate("", xy=(tx, ty), xytext=(via_x, ty),
                    arrowprops=dict(arrowstyle="->", color='black',
                                    lw=ARROW_LW, mutation_scale=14))
        # 分支标注
        mx = (fx + via_x) / 2
        ax.text(mx, fy + 0.18, branch_label, ha='center', va='bottom',
                fontsize=BRANCH_FS, color='black', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                          edgecolor='none', alpha=0.95), zorder=5)

    # ========== 主流程节点（y 从 19 递减） ==========
    ys = []
    y = 19.0
    nodes = []

    def add_node(y_pos, kind, *args):
        ys.append(y_pos)
        nodes.append((kind, y_pos, args))

    add_node(y, 'round', 2.2, 0.8, "开始")
    y -= 2.0
    add_node(y, 'round', 4.0, 1.0, "读取预分析数据", "算子时间戳 + 张量生命周期")
    y -= 2.0
    add_node(y, 'round', 4.2, 1.0, "按时间顺序遍历所有算子间隙")
    LOOP_Y = y
    y -= 2.0
    add_node(y, 'diamond', 2.6, 1.0, "间隙大于零？")
    D1_Y = y
    y -= 2.0
    add_node(y, 'round', 4.0, 1.0, "计算最大可传输数据量", "带宽 × 间隙时长")
    y -= 2.0
    add_node(y, 'round', 3.8, 1.0, "筛选候选张量", "生命周期已结束 + 未调度")
    y -= 2.0
    add_node(y, 'diamond', 2.6, 1.0, "候选集为空？")
    D2_Y = y
    y -= 2.0
    add_node(y, 'round', 3.8, 1.0, "选择数据量最大的张量")
    SEL_Y = y
    y -= 2.0
    add_node(y, 'round', 3.6, 1.0, "计算迁移用时", "张量大小 ÷ 带宽")
    y -= 2.0
    add_node(y, 'diamond', 2.8, 1.0, "迁移用时\n不超过间隙？")
    D3_Y = y
    y -= 2.0
    add_node(y, 'round', 3.8, 1.0, "生成启动迁移事件", "时间戳 = 间隙开始")
    y -= 2.0
    add_node(y, 'round', 3.8, 1.0, "生成等待迁移完成事件", "时间戳 = 迁移结束")
    y -= 2.0
    add_node(y, 'round', 3.4, 1.0, "标记张量为已调度")
    y -= 2.0
    add_node(y, 'diamond', 2.8, 1.0, "间隙仍有\n剩余容量？")
    D4_Y = y
    y -= 2.0
    add_node(y, 'diamond', 2.8, 1.0, "所有间隙\n遍历完成？")
    D5_Y = y
    y -= 2.0
    add_node(y, 'round', 3.6, 1.0, "输出迁移事件列表")
    y -= 2.0
    add_node(y, 'round', 2.2, 0.8, "结束")

    # 绘制所有节点
    for kind, y_pos, args in nodes:
        if kind == 'round':
            round_box(ax, MAIN_X, y_pos, *args)
        else:
            diamond(ax, MAIN_X, y_pos, *args)

    # ========== 主流程垂直箭头（相邻节点之间） ==========
    for i in range(len(ys) - 1):
        y1 = ys[i]
        y2 = ys[i+1]
        # 跳过判断分支的"否"路径（这些不走主流程垂直线）
        # 判断节点在 nodes 中索引: 3(D1), 6(D2), 9(D3), 12(D4), 13(D5)
        # D1(3)->D1下节点(4) 需要"是"标注
        # D2(6)->D2下节点(7) 需要"否"标注
        # D3(9)->D3下节点(10) 需要"是"标注
        # D4(12)->D4下节点(13) 需要"否"标注
        # D5(13)->D5下节点(14) 需要"是"标注
        if i == 3:
            v_arrow(ax, MAIN_X, y1 - 0.5, y2 + 0.5, "是", loff=(0.25, 0.05))
        elif i == 6:
            v_arrow(ax, MAIN_X, y1 - 0.5, y2 + 0.5, "否", loff=(0.25, 0.05))
        elif i == 9:
            v_arrow(ax, MAIN_X, y1 - 0.5, y2 + 0.5, "是", loff=(0.25, 0.05))
        elif i == 13:
            v_arrow(ax, MAIN_X, y1 - 0.5, y2 + 0.5, "否", loff=(0.25, 0.05))
        elif i == 14:
            v_arrow(ax, MAIN_X, y1 - 0.5, y2 + 0.5, "是", loff=(0.25, 0.05))
        else:
            v_arrow(ax, MAIN_X, y1 - 0.5, y2 + 0.5)

    # ========== 判断分支回流（从右侧绕回） ==========
    # D1 否: 间隙≤0 -> 返回遍历（指向遍历框右侧边中点，w=4.2 -> 右边=5+2.1=7.1）
    return_path(ax, (MAIN_X + 1.3, D1_Y), (7.1, LOOP_Y),
                10.5, "间隙≤0")
    # D2 是: 候选为空 -> 返回遍历
    return_path(ax, (MAIN_X + 1.3, D2_Y), (7.1, LOOP_Y),
                11.2, "为空")
    # D3 否: 超时 -> 返回选择（指向选择框右侧边中点，w=3.8 -> 右边=5+1.9=6.9）
    return_path(ax, (MAIN_X + 1.4, D3_Y), (6.9, SEL_Y),
                10.5, "超时")
    # D4 是: 有剩余 -> 返回选择
    return_path(ax, (MAIN_X + 1.4, D4_Y), (6.9, SEL_Y),
                11.2, "有剩余")
    # D5 否: 未完成 -> 返回遍历
    return_path(ax, (MAIN_X + 1.4, D5_Y), (7.1, LOOP_Y),
                11.8, "未完成")

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig2_event_generation_flowchart.png")
    plt.savefig(out_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    draw()
