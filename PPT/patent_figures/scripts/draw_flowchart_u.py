#!/usr/bin/env python3
"""
图2 时间优先的事件生成逻辑流程图 —— U形双列布局（修正版）
左列向下，底部转折，右列向上，所有回流指向目标左侧中点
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
    fig, ax = plt.subplots(figsize=(16, 14))
    ax.set_xlim(-1, 16)
    ax.set_ylim(-4, 20)
    ax.axis('off')

    NODE_LW = 2.2
    ARROW_LW = 1.6
    LX = 4.5    # 左列中心
    RX = 11.0   # 右列中心
    LABEL_FS = 16
    SUB_FS = 14
    BRANCH_FS = 14

    # ========== 绘制函数 ==========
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
        return box, (x - w/2, x + w/2)  # 返回(左边界, 右边界)

    def diamond(ax, x, y, w, h, text):
        pts = np.array([[x, y+h/2], [x+w/2, y], [x, y-h/2], [x-w/2, y]])
        poly = Polygon(pts, closed=True, facecolor='white', edgecolor='black',
                       linewidth=NODE_LW, zorder=3)
        ax.add_patch(poly)
        ax.text(x, y, text, ha='center', va='center',
                fontsize=LABEL_FS, fontweight='bold', color='black', zorder=4)
        return poly, (x - w/2, x + w/2)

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

    def draw_return_path(ax, fx, fy, tx, ty, via_x, branch_label,
                         label_pos='above'):
        """
        通用回流路径绘制：
        (fx,fy) 源点 -> via_x -> (tx,ty) 目标点
        label_pos: 'above'(水平段上方) / 'below'(水平段下方)
        """
        # 第一段：水平到 via_x
        ax.plot([fx, via_x], [fy, fy], 'k-', lw=ARROW_LW, zorder=2)
        # 第二段：垂直到目标高度
        ax.plot([via_x, via_x], [fy, ty], 'k-', lw=ARROW_LW, zorder=2)
        # 第三段：水平到目标点（带箭头）
        ax.annotate("", xy=(tx, ty), xytext=(via_x, ty),
                    arrowprops=dict(arrowstyle="->", color='black',
                                    lw=ARROW_LW, mutation_scale=14))
        # 分支标注
        mx = (fx + via_x) / 2
        if label_pos == 'above':
            ax.text(mx, fy + 0.18, branch_label, ha='center', va='bottom',
                    fontsize=BRANCH_FS, color='black', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                              edgecolor='none', alpha=0.95), zorder=5)
        else:
            ax.text(mx, fy - 0.18, branch_label, ha='center', va='top',
                    fontsize=BRANCH_FS, color='black', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                              edgecolor='none', alpha=0.95), zorder=5)

    # ========== 左列节点（从上到下） ==========
    left_nodes = []
    def add_left(y, kind, w, h, title, subtitle=None):
        if kind == 'round':
            _, bounds = round_box(ax, LX, y, w, h, title, subtitle)
        else:
            _, bounds = diamond(ax, LX, y, w, h, title)
        left_nodes.append({'y': y, 'h': h, 'lb': bounds[0], 'rb': bounds[1]})
        return bounds

    add_left(17.0, 'round', 2.4, 0.8, "开始")
    add_left(15.0, 'round', 4.0, 1.0, "读取预分析数据", "算子时序 + 张量生命周期")
    b_loop = add_left(13.0, 'round', 4.2, 1.0, "按时间顺序遍历算子间隙")
    b_d1 = add_left(11.0, 'diamond', 4.0, 1.2, "当前间隙\n可调度？")
    add_left(9.0,  'round', 4.0, 1.0, "计算最大可传输数据量", "带宽 × 间隙时长")
    add_left(7.0,  'round', 4.0, 1.0, "筛选候选张量", "生命周期结束 + 未调度")
    b_d2 = add_left(5.0,  'diamond', 4.0, 1.2, "候选集为空？")
    b_sel = add_left(3.0,  'round', 4.0, 1.0, "选择数据量最大的张量")
    add_left(1.0,  'round', 3.8, 1.0, "计算迁移用时", "张量大小 ÷ 带宽")
    b_d3 = add_left(-1.0, 'diamond', 4.0, 1.2, "迁移可在\n间隙内完成？")

    # ========== 右列节点（从下到上） ==========
    right_nodes = []
    def add_right(y, kind, w, h, title, subtitle=None):
        if kind == 'round':
            _, bounds = round_box(ax, RX, y, w, h, title, subtitle)
        else:
            _, bounds = diamond(ax, RX, y, w, h, title)
        right_nodes.append({'y': y, 'h': h, 'lb': bounds[0], 'rb': bounds[1]})
        return bounds

    add_right(-1.0, 'round', 4.0, 1.0, "生成启动迁移事件", "时间戳 = 间隙起点")
    add_right(1.0,  'round', 4.0, 1.0, "生成等待迁移完成事件", "时间戳 = 迁移终点")
    add_right(3.0,  'round', 3.6, 1.0, "标记张量为已调度")
    b_d4 = add_right(4.5,  'diamond', 4.0, 1.2, "间隙仍有\n剩余容量？")
    b_d5 = add_right(7.0,  'diamond', 4.0, 1.2, "所有间隙\n处理完毕？")
    add_right(9.0,  'round', 3.8, 1.0, "输出迁移事件列表")
    add_right(11.0, 'round', 2.4, 0.8, "结束")

    # ========== 左列内部垂直连接（向下） ==========
    for i in range(len(left_nodes) - 1):
        y1 = left_nodes[i]['y'] - left_nodes[i]['h']/2
        y2 = left_nodes[i+1]['y'] + left_nodes[i+1]['h']/2
        if i == 2:   # 遍历 -> 当前间隙可调度?
            v_arrow(ax, LX, y1, y2)
        elif i == 3: # 可调度? -> 计算 (是)
            v_arrow(ax, LX, y1, y2, "是", loff=(0.25, 0.05))
        elif i == 6: # 候选为空? -> 选择最大 (否)
            v_arrow(ax, LX, y1, y2, "否", loff=(0.25, 0.05))
        else:
            v_arrow(ax, LX, y1, y2)

    # ========== 右列内部垂直连接（向上） ==========
    for i in range(len(right_nodes) - 1):
        y_lower = right_nodes[i]['y'] + right_nodes[i]['h']/2
        y_upper = right_nodes[i+1]['y'] - right_nodes[i+1]['h']/2
        if i == 3:   # 间隙有剩余? -> 所有间隙完成? (否)
            v_arrow(ax, RX, y_lower, y_upper, "否", loff=(0.25, 0.05))
        elif i == 4: # 所有间隙完成? -> 输出事件列表 (是)
            v_arrow(ax, RX, y_lower, y_upper, "是", loff=(0.25, 0.05))
        else:
            v_arrow(ax, RX, y_lower, y_upper)

    # ========== 底部横向连接（左列底 -> 右列底） ==========
    bottom_y = -2.2
    v_arrow(ax, LX, -1.0 - 0.5, bottom_y, "是", loff=(0.3, -0.15))
    h_arrow(ax, LX, RX, bottom_y)
    v_arrow(ax, RX, bottom_y, -1.0 - 0.5)

    # ========== 回流路径（终点上下分离，避免汇聚到同一点） ==========
    # 指向遍历间隙右侧的三条箭头：
    # 从上到下（终点）对应从右到左（via_x），避免交叉
    # D5 未完成: 终点最上 y=13.3，via_x=8.8（最右侧）
    draw_return_path(ax, b_d5[0], 7.0, b_loop[1], 13.3, 8.8, "未完成")
    # D2 为空: 终点居中 y=13.0，via_x=7.8（中间）
    draw_return_path(ax, b_d2[1], 5.0, b_loop[1], 13.0, 7.8, "为空")
    # D1 否: 终点最下 y=12.7，via_x=7.0（最左侧）
    draw_return_path(ax, b_d1[1], 11.0, b_loop[1], 12.7, 7.0, "否")

    # 指向选择最大右侧的两条箭头，终点错开：上/下
    # D4 有剩余: 终点偏上 y=3.3，via_x=7.5
    draw_return_path(ax, b_d4[0], 4.5, b_sel[1], 3.3, 7.5, "有剩余", label_pos='below')
    # D3 超时: 终点偏下 y=2.7，via_x=8.5
    draw_return_path(ax, b_d3[1], -1.0, b_sel[1], 2.7, 8.5, "超时")

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig2_event_generation_flowchart_u.png")
    plt.savefig(out_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    draw()
