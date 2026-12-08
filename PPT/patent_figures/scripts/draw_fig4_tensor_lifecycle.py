#!/usr/bin/env python3
"""
图4 典型张量全生命周期时间轴
计算流连续，迁移事件发生在 Op 边界，与计算重叠
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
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

# ========== 颜色定义 ==========
C_OP = '#4472C4'
C_ACTIVE = '#70AD47'
C_INACTIVE = '#FFC000'
C_MIGRATE = '#C55A11'
C_PREFETCH = '#5B9BD5'
C_HOST = '#A5A5A5'
C_EXT = '#E74C3C'

LABEL_FS = 16
SUB_FS = 14
TITLE_FS = 18

# ========== 时间数据（单位：us）==========
# 算子执行：连续流水线
ops = [
    (0,   200,  "Op1"),
    (200, 400,  "Op2"),
    (400, 650,  "Op3"),
    (650, 800,  "Op4"),
]

# 张量定义
# migrate: (start, end, type, label, overlap_text)
tensors = [
    {
        'name': '张量 A',
        'desc': '长 inactive，D2H 与后续计算重叠',
        'exist': (0, 700),
        'active': [(0, 200)],
        'migrate': (200, 350, 'd2h', 'D2H', '与 Op2 重叠'),
        'ext_at': 0,
    },
    {
        'name': '张量 B',
        'desc': '多段短 inactive，间隙不足未调度',
        'exist': (100, 600),
        'active': [(100, 200), (250, 400), (420, 480), (550, 600)],
        'migrate': None,
        'ext_at': 100,
    },
    {
        'name': '张量 C',
        'desc': '短生命周期，迁移收益低',
        'exist': (300, 500),
        'active': [(300, 450)],
        'migrate': None,
        'ext_at': 300,
    },
    {
        'name': '张量 D',
        'desc': 'H2D Prefetch，与前面计算重叠',
        'exist': (400, 800),
        'active': [(650, 800)],
        'migrate': (400, 550, 'h2d', 'H2D', '与 Op3 重叠'),
        'ext_at': 400,
    },
]


def draw():
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.set_xlim(-60, 860)
    ax.set_ylim(-0.8, 6.5)
    ax.set_xlabel("时间 (μs)", fontsize=LABEL_FS)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)

    BAR_H = 0.5
    ROW_GAP = 1.2
    OP_Y = 5.5

    # ========== 1. 算子执行时间轴（连续流水线） ==========
    ax.axhspan(OP_Y - BAR_H/2 - 0.1, OP_Y + BAR_H/2 + 0.1,
               xmin=0, xmax=800, color='#F0F4F8', zorder=0)

    for t0, t1, name in ops:
        rect = FancyBboxPatch((t0, OP_Y - BAR_H/2), t1 - t0, BAR_H,
                              boxstyle="round,pad=0.01,rounding_size=3",
                              facecolor=C_OP, edgecolor=C_OP,
                              linewidth=1.2, zorder=3)
        ax.add_patch(rect)
        ax.text((t0 + t1)/2, OP_Y, name, ha='center', va='center',
                fontsize=LABEL_FS, fontweight='bold', color='white', zorder=4)
        # 算子边界细线（仅略超出算子条）
        ax.axvline(t1, ymin=(OP_Y - BAR_H/2 - 0.02)/6.5,
                   ymax=(OP_Y + BAR_H/2 + 0.02)/6.5,
                   color='white', lw=1.5, linestyle='-', zorder=4)

    ax.text(-50, OP_Y, "计算流", ha='center', va='center',
            fontsize=LABEL_FS, fontweight='bold', color='black')

    # ========== 2. 张量生命周期条 ==========
    for idx, ten in enumerate(tensors):
        y = OP_Y - (idx + 1) * ROW_GAP

        ax.text(-50, y, ten['name'], ha='center', va='center',
                fontsize=LABEL_FS, fontweight='bold', color='black')
        ax.text(-50, y - 0.38, ten['desc'], ha='center', va='center',
                fontsize=SUB_FS, color='#555')

        t0, t1 = ten['exist']
        # 整体存在背景（虚线框）
        exist_rect = Rectangle((t0, y - BAR_H/2), t1 - t0, BAR_H,
                               facecolor='#F8F8F8', edgecolor='black',
                               linewidth=1.5, linestyle='--', zorder=2)
        ax.add_patch(exist_rect)

        # 活跃段（绿色，无边框）
        for a0, a1 in ten['active']:
            active_rect = FancyBboxPatch((a0, y - BAR_H/2 + 0.04), a1 - a0, BAR_H - 0.08,
                                         boxstyle="round,pad=0.01,rounding_size=2",
                                         facecolor=C_ACTIVE, edgecolor='none',
                                         linewidth=0, zorder=3)
            ax.add_patch(active_rect)
            ax.text((a0 + a1)/2, y, "活跃", ha='center', va='center',
                    fontsize=SUB_FS, fontweight='bold', color='white', zorder=4)

        # inactive 段
        inactive_segs = []
        cursor = t0
        for a0, a1 in sorted(ten['active']):
            if cursor < a0:
                inactive_segs.append((cursor, a0))
            cursor = max(cursor, a1)
        if cursor < t1:
            inactive_segs.append((cursor, t1))

        if ten.get('migrate'):
            m0, m1, mtype, mlabel, overlap_txt = ten['migrate']
            color = C_MIGRATE if mtype == 'd2h' else C_PREFETCH

            for i0, i1 in inactive_segs:
                # 迁移前段
                pre_end = min(i1, m0)
                if i0 < pre_end:
                    rect = Rectangle((i0, y - BAR_H/2 + 0.04), pre_end - i0, BAR_H - 0.08,
                                     facecolor=C_INACTIVE, edgecolor='none',
                                     linewidth=0, alpha=0.7, zorder=3)
                    ax.add_patch(rect)
                    if pre_end - i0 > 60:
                        ax.text((i0 + pre_end)/2, y, "inactive",
                                ha='center', va='center', fontsize=SUB_FS,
                                color='#333', zorder=4)

                # 迁移段（底色半透明）
                if max(i0, m0) < min(i1, m1):
                    seg_s = max(i0, m0)
                    seg_e = min(i1, m1)
                    bg_color = C_INACTIVE if mtype == 'd2h' else C_HOST
                    rect = Rectangle((seg_s, y - BAR_H/2 + 0.04), seg_e - seg_s, BAR_H - 0.08,
                                     facecolor=bg_color, edgecolor='none',
                                     linewidth=0, alpha=0.35, zorder=3)
                    ax.add_patch(rect)

                # 迁移后段
                post_start = max(i0, m1)
                if post_start < i1:
                    post_color = C_HOST if mtype == 'd2h' else C_INACTIVE
                    rect = Rectangle((post_start, y - BAR_H/2 + 0.04), i1 - post_start, BAR_H - 0.08,
                                     facecolor=post_color, edgecolor='none',
                                     linewidth=0, alpha=0.5, zorder=3)
                    ax.add_patch(rect)
                    label_txt = "Host" if mtype == 'd2h' else "inactive"
                    if i1 - post_start > 60:
                        ax.text((post_start + i1)/2, y, label_txt,
                                ha='center', va='center', fontsize=SUB_FS,
                                color='white' if mtype == 'd2h' else '#333', zorder=4)

            # 迁移箭头
            arrow = FancyArrowPatch((m0, y), (m1, y),
                                    arrowstyle='->', mutation_scale=16,
                                    color=color, lw=2.5, zorder=5)
            ax.add_patch(arrow)

            # 箭头标签：放在上方，左右错开避免拥挤
            ax.text((m0 + m1)/2, y + 0.42, mlabel,
                    ha='center', va='bottom', fontsize=SUB_FS,
                    fontweight='bold', color=color, zorder=5)
            # 重叠说明：放在下方，增加间距
            ax.text((m0 + m1)/2, y - 0.48, overlap_txt,
                    ha='center', va='top', fontsize=SUB_FS - 1,
                    color=color, zorder=5)

        else:
            for i0, i1 in inactive_segs:
                rect = Rectangle((i0, y - BAR_H/2 + 0.04), i1 - i0, BAR_H - 0.08,
                                 facecolor=C_INACTIVE, edgecolor='none',
                                 linewidth=0, alpha=0.7, zorder=3)
                ax.add_patch(rect)
                if i1 - i0 > 60:
                    ax.text((i0 + i1)/2, y, "inactive",
                            ha='center', va='center', fontsize=SUB_FS,
                            color='#333', zorder=4)

        # EXT 事件标记（仅倒三角+文字，去掉虚线）
        if ten['ext_at'] is not None:
            # 倒三角
            ax.plot(ten['ext_at'], y + BAR_H/2 + 0.08, marker='v',
                    markersize=7, color=C_EXT, zorder=5)
            # 文字放在三角上方，若与箭头起点重合则微左偏移
            offset_x = 0
            if ten.get('migrate') and abs(ten['ext_at'] - ten['migrate'][0]) < 5:
                offset_x = -18
            ax.text(ten['ext_at'] + offset_x, y + BAR_H/2 + 0.28, "EXT",
                    ha='center', va='bottom', fontsize=SUB_FS,
                    fontweight='bold', color=C_EXT, zorder=5)

    # ========== 3. 时间刻度（仅底部数字，不画竖线） ==========
    for t in range(0, 801, 100):
        ax.text(t, -0.5, str(t), ha='center', va='top', fontsize=SUB_FS, color='#333')

    # ========== 4. 图例 ==========
    legend_items = [
        mpatches.Patch(facecolor=C_OP, edgecolor='black', label='算子执行（连续）'),
        mpatches.Patch(facecolor=C_ACTIVE, edgecolor='black', label='张量活跃（HBM）'),
        mpatches.Patch(facecolor=C_INACTIVE, edgecolor='black', label='张量空闲（可迁移）', alpha=0.7),
        mpatches.Patch(facecolor=C_HOST, edgecolor='black', label='已迁出（Host内存）', alpha=0.5),
        plt.Line2D([0], [0], color=C_MIGRATE, lw=2.5, marker='>', markersize=8, label='D2H 迁移'),
        plt.Line2D([0], [0], color=C_PREFETCH, lw=2.5, marker='>', markersize=8, label='H2D 预取'),
        plt.Line2D([0], [0], color=C_EXT, lw=0, marker='v', markersize=8, label='EXT 事件'),
    ]
    ax.legend(handles=legend_items, loc='upper center',
              bbox_to_anchor=(0.5, -0.08), ncol=4,
              fontsize=SUB_FS, frameon=True, fancybox=True)

    ax.set_title("典型张量生命周期与迁移调度时间轴", fontsize=TITLE_FS,
                 fontweight='bold', pad=15)

    plt.tight_layout(rect=[0.02, 0.12, 1, 1])
    out_path = os.path.join(OUT_DIR, "fig4_tensor_lifecycle.png")
    plt.savefig(out_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    draw()
