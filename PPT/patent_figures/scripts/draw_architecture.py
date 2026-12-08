#!/usr/bin/env python3
"""
图1 系统整体架构图 —— Matplotlib 绘制版
输出：高分辨率 PNG，可直接贴入 Word
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patches as mpatches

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
    fig, ax = plt.subplots(figsize=(18, 10))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # ========== 颜色与样式常量 ==========
    NODE_FILL = '#FFFFFF'
    NODE_EDGE = '#000000'
    LAYER_EDGE = '#666666'
    ARROW_COLOR = '#000000'
    LAYER_DASH = (5, 5)
    NODE_LW = 2.0
    LAYER_LW = 2.0
    ARROW_LW = 1.5

    # ========== 辅助函数 ==========
    def draw_round_box(ax, x, y, w, h, title, subtitle=None, fill=NODE_FILL,
                       edge=NODE_EDGE, lw=NODE_LW, fontsize=20, sub_fontsize=17):
        """绘制圆角矩形节点"""
        box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                             boxstyle="round,pad=0.02,rounding_size=0.15",
                             facecolor=fill, edgecolor=edge, linewidth=lw, zorder=3)
        ax.add_patch(box)
        if subtitle:
            ax.text(x, y + 0.12, title, ha='center', va='center',
                    fontsize=fontsize, fontweight='bold', color='#000', zorder=4)
            ax.text(x, y - 0.18, subtitle, ha='center', va='center',
                    fontsize=sub_fontsize, color='#333', zorder=4)
        else:
            ax.text(x, y, title, ha='center', va='center',
                    fontsize=fontsize, fontweight='bold', color='#000', zorder=4)
        return box

    def draw_layer_box(ax, x, y, w, h, title):
        """绘制虚线层边框"""
        box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                             boxstyle="round,pad=0.02,rounding_size=0.2",
                             facecolor='none', edgecolor=LAYER_EDGE,
                             linewidth=LAYER_LW, linestyle='--', zorder=1)
        ax.add_patch(box)
        ax.text(x, y + h/2 - 0.22, title, ha='center', va='center',
                fontsize=20, fontweight='bold', color='#000', zorder=2,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none'))

    def draw_arrow(ax, x1, y1, x2, y2, label=None, bidirectional=False,
                   label_offset=(0, 0.25), fontsize=18):
        """绘制带标注的箭头（支持双向）"""
        style = "<->" if bidirectional else "->"
        shrink = 18 if bidirectional else 0
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=ARROW_COLOR,
                                    lw=ARROW_LW, mutation_scale=15,
                                    shrinkA=shrink, shrinkB=shrink))
        if label:
            lx = (x1 + x2) / 2 + label_offset[0]
            ly = (y1 + y2) / 2 + label_offset[1]
            ax.text(lx, ly, label, ha='center', va='bottom',
                    fontsize=fontsize, color='#000', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                              edgecolor='none', alpha=0.9), zorder=5)

    # ========== 第一层：深度学习框架层 (y=8.0) ==========
    draw_layer_box(ax, 9.0, 8.2, 16.5, 2.6, "深度学习框架层")
    draw_round_box(ax, 2.5, 8.2, 2.8, 1.4,
                   "离线预分析", "模型结构分析\n张量生命周期提取")
    draw_round_box(ax, 6.5, 8.2, 2.8, 1.4,
                   "事件列表生成", "带宽预估\n迁移事件编排")
    draw_round_box(ax, 11.5, 8.2, 3.0, 1.4,
                   "事件调度模块", "层级hook注入\n轻量化迁移事件触发")

    # ========== 第二层：宿主机用户态与C引擎层 (y=4.8) ==========
    draw_layer_box(ax, 9.0, 4.8, 16.5, 3.0, "宿主机用户态与C引擎层")
    # SwapManager 子框
    sm_box = FancyBboxPatch((2.0, 3.3), 14.0, 2.4,
                            boxstyle="round,pad=0.02,rounding_size=0.2",
                            facecolor='#f9f9f9', edgecolor=NODE_EDGE,
                            linewidth=NODE_LW, zorder=2)
    ax.add_patch(sm_box)
    ax.text(9.0, 5.6, "异构存储管理层（SwapManager）", ha='center', va='center',
            fontsize=18, fontweight='bold', color='#000', zorder=3)

    draw_round_box(ax, 3.8, 4.3, 2.8, 1.2,
                   "异步直写引擎", "异步流管理")
    draw_round_box(ax, 8.0, 4.3, 2.4, 1.2,
                   "EventPool", "事件复用池")
    draw_round_box(ax, 12.2, 4.3, 2.8, 1.2,
                   "异步拷贝接口", "设备-主机数据通路")

    # ========== 第三层：硬件层 (y=1.5) ==========
    draw_layer_box(ax, 9.0, 1.5, 16.5, 2.3, "硬件层")
    draw_round_box(ax, 4.5, 1.5, 3.0, 1.3,
                   "NPU设备", "加速器高带宽内存")
    draw_round_box(ax, 10.0, 1.5, 2.6, 1.3,
                   "CPU内存", "页锁定主机内存")
    draw_round_box(ax, 15.0, 1.5, 2.6, 1.3,
                   "SSD", "NVMe 固态硬盘")

    # ========== 连接关系 ==========
    # 1. 离线预分析 → 事件列表生成
    draw_arrow(ax, 3.9, 8.2, 5.1, 8.2, "预分析数据", label_offset=(0, 0.15))
    # 2. 事件列表生成 → 事件调度模块
    draw_arrow(ax, 7.9, 8.2, 10.0, 8.2, "迁移事件", label_offset=(0, 0.15))
    # 3. 事件调度模块 ↔ 异步拷贝接口
    draw_arrow(ax, 11.5, 7.5, 12.2, 4.9, "迁移指令", bidirectional=True, label_offset=(0.55, 0.12))
    # 4. 异步直写引擎 ↔ EventPool
    draw_arrow(ax, 5.2, 4.3, 6.8, 4.3, "Stream事件", bidirectional=True, label_offset=(0, 0.18))
    # 5. EventPool ↔ 异步拷贝接口
    draw_arrow(ax, 9.2, 4.3, 10.8, 4.3, "事件通知", bidirectional=True, label_offset=(0, 0.18))
    # 6. 异步直写引擎 → NPU设备
    draw_arrow(ax, 3.8, 3.7, 4.5, 2.15, "PCIe 4.0 DMA", label_offset=(-0.55, 0.05))
    # 7. 异步拷贝接口 → CPU内存
    draw_arrow(ax, 12.2, 3.7, 10.0, 2.15, "NPU↔CPU", label_offset=(0.45, 0.05))
    # 8. NPU设备 ↔ CPU内存
    draw_arrow(ax, 6.0, 1.5, 8.7, 1.5, "数据交换", bidirectional=True, label_offset=(0, 0.18))
    # 9. CPU内存 ↔ SSD（SPDK 驱动加速）
    draw_arrow(ax, 11.3, 1.5, 13.7, 1.5, "SPDK 驱动加速", bidirectional=True, label_offset=(0, 0.18))

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig1_system_architecture.png")
    plt.savefig(out_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    draw()
