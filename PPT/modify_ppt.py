#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
按 task.md 修改开题报告 PPT。
策略：
1. 备份原文件；
2. 调整第二部分页序（把“三个问题”移到最后）；
3. 按 task.md 逐页增删改内容与图；
4. 保存并校验。
"""
import os
import shutil
from copy import deepcopy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from lxml import etree

PPT_DIR = '/home/user8/FusionStor/PPT'
SRC_NAME = 'FusionStor：面向神经网络训练的张量生命周期感知的异步向量迁移方法 (2).pptx'
SRC_PATH = os.path.join(PPT_DIR, SRC_NAME)
BACKUP_PATH = os.path.join(PPT_DIR, 'backup_' + SRC_NAME)
OUT_PATH = os.path.join(PPT_DIR, 'FusionStor_opening_report_final.pptx')

FLOWCHART_PATH = os.path.join(PPT_DIR, 'fig_offline_analyzer_flowchart.png')
ALGO_PATH = os.path.join(PPT_DIR, 'fig_l0_algorithm.png')

# 辅助颜色
cOLOR_TITLE = RGBColor(0x1A, 0x1A, 0x2E)
cOLOR_TEXT = RGBColor(0x33, 0x33, 0x33)
cOLOR_ACCENT = RGBColor(0x44, 0x72, 0xC4)


def ensure_backup():
    if not os.path.exists(BACKUP_PATH):
        shutil.copy2(SRC_PATH, BACKUP_PATH)
        print(f"[Backup] {BACKUP_PATH}")


def move_slide(prs, from_idx, to_idx):
    """把幻灯片从 from_idx（0-based）移动到 to_idx（0-based）"""
    sldIdLst = prs.slides._sldIdLst
    sldId = sldIdLst[from_idx]
    sldIdLst.remove(sldId)
    sldIdLst.insert(to_idx, sldId)


def clear_content_shapes(slide, keep_patterns=('Nav', 'Shape 0', 'Footer', 'Text 22')):
    """删除 slide 中名称不匹配保留模式的形状。"""
    to_remove = []
    for shape in slide.shapes:
        if not any(pattern in shape.name for pattern in keep_patterns):
            to_remove.append(shape)
    for shape in to_remove:
        sp = shape._element
        sp.getparent().remove(sp)


def find_shape_by_name(slide, name):
    for shape in slide.shapes:
        if shape.name == name:
            return shape
    return None


def set_text_frame(shape, text, font_size=18, bold=False, color=cOLOR_TEXT, align=PP_ALIGN.LEFT):
    if shape is None or not shape.has_text_frame:
        return
    tf = shape.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = 'Microsoft YaHei'


def add_text_box(slide, left, top, width, height, text, font_size=18, bold=False,
                 color=cOLOR_TEXT, align=PP_ALIGN.LEFT, name=None):
    shape = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    if name:
        shape.name = name
    tf = shape.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = 'Microsoft YaHei'
    return shape


def add_table(slide, left, top, width, height, rows, cols, data,
              header_color=RGBColor(0x44, 0x72, 0xC4), font_size=14):
    table = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height)).table
    for i, row in enumerate(data):
        for j, cell_text in enumerate(row):
            cell = table.cell(i, j)
            cell.text = cell_text
            for paragraph in cell.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
                    run.font.name = 'Microsoft YaHei'
                    run.font.color.rgb = cOLOR_TEXT if i > 0 else RGBColor(0xFF, 0xFF, 0xFF)
                paragraph.alignment = PP_ALIGN.CENTER
            if i == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_color
    return table


def add_picture_centered(slide, img_path, top_inch, height_inch):
    """在 slide 中水平居中放置图片。"""
    slide_w = slide.parent.slide_width.inches
    from PIL import Image
    with Image.open(img_path) as img:
        img_w, img_h = img.size
    width_inch = height_inch * (img_w / img_h)
    left = (slide_w - width_inch) / 2
    slide.shapes.add_picture(img_path, Inches(left), Inches(top_inch), height=Inches(height_inch))


def add_badge(slide, left, top, text, size=0.35):
    badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(left), Inches(top), Inches(size), Inches(size))
    badge.fill.solid()
    badge.fill.fore_color.rgb = cOLOR_ACCENT
    badge.line.color.rgb = cOLOR_ACCENT
    tf = badge.text_frame
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    run = tf.paragraphs[0].add_run()
    run.text = text
    run.font.size = Pt(14)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    run.font.name = 'Microsoft YaHei'
    return badge


def main():
    ensure_backup()
    prs = Presentation(SRC_PATH)
    print(f"[Load] {len(prs.slides)} slides")

    # ==== 1. 调整第二部分顺序：把当前 slide 11（三个问题）移到 14 之后 ====
    # 0-based index: 10 -> 13
    move_slide(prs, 10, 13)
    print("[Reorder] Slide 11 -> 14")

    # 重新编号后：
    # Part2 页1=slide 8, 页2=slide 9, 页3=slide 10, 页4=slide 11, 页5=slide 12, 页6=slide 13, 页7=slide 14

    # ==== 2. 第二部分：研究动机 ====
    # 页1 slide 8: 国内外研究现状 —— 普遍迁移系统
    s = prs.slides[8]
    clear_content_shapes(s)
    add_text_box(s, 1.0, 0.9, 15.5, 0.8,
                 '国内外研究现状：普遍迁移系统（2022年后）',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    table_data = [
        ['系统', '路线', '核心机制', '关键局限'],
        ['DeepUM\n(ASPLOS\'23)', '页级透明迁移', 'CUDA UM 页级预取预驱逐，基于内核执行历史预测', '页级丧失张量语义，缺页阻塞，仅 CUDA'],
        ['G10\n(MICRO\'23)', '编译器离线调度', '编译器分析张量生命周期，生成静态迁移指令，统一内存架构', '模拟器实现，未真实硬件验证，依赖 NVIDIA UVM'],
        ['TeraIO\n(arXiv\'25)', '运行时张量迁移(LLM)', 'PyTorch 自动算子生成器插桩，生命周期感知，GDS 直传 SSD', 'LLM 专用，DNN 未验证，GDS 依赖 NVIDIA'],
    ]
    add_table(s, 1.0, 2.0, 15.5, 4.8, len(table_data), len(table_data[0]), table_data)
    add_text_box(s, 1.0, 7.1, 15.5, 1.2,
                 '现有工作均为 CUDA 生态：或页级透明迁移、或编译器静态调度、或 LLM 专用运行时插桩。'
                 '昇腾 NPU 平台缺乏面向 DNN 的张量生命周期感知迁移系统。',
                 font_size=18, color=cOLOR_ACCENT, align=PP_ALIGN.LEFT)

    # 页2 slide 9: 昇腾平台现有迁移方案
    s = prs.slides[9]
    clear_content_shapes(s)
    add_text_box(s, 1.0, 0.9, 15.5, 0.8,
                 '昇腾平台现有迁移方案',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    table_data = [
        ['系统', '迁移对象', '机制特点', '关键局限'],
        ['MindSpeed\nRecompute', '所有中间激活值\n（全量重计算）', '反向时重算前向激活，固定策略', '时间开销极大（ResNet152 ×6.1），无灵活控制'],
        ['ZeRO-Offload', '优化器状态+梯度', '静态分区卸载到 CPU，强同步', '忽略激活值，强同步阻塞，仅省 0.2%~2.1% 显存'],
        ['ZeRO-Infinity', '参数+梯度+\n激活检查点', '异步但检查点级粗粒度', '常见 DNN 无检查点机制不触发迁移，异步重叠效果差'],
    ]
    add_table(s, 1.0, 2.0, 15.5, 4.5, len(table_data), len(table_data[0]), table_data)
    add_text_box(s, 1.0, 6.9, 15.5, 1.2,
                 '昇腾平台现有方案或迁移对象错误（忽略激活值），或机制固化（全做/全不做），或粒度过粗（检查点级）。'
                 '需要以中间激活值为目标、具备自适应能力的张量级迁移方案。',
                 font_size=18, color=cOLOR_ACCENT, align=PP_ALIGN.LEFT)

    # 页3 slide 10: 昇腾实测结果
    s = prs.slides[10]
    # 保留原图，只更新文字标注
    clear_content_shapes(s, keep_patterns=('Nav', 'Shape 0', 'Footer', 'Image 0', 'Text 22'))
    add_text_box(s, 1.0, 0.9, 15.5, 0.8,
                 '昇腾实测：现有方案对生命周期语义利用不足',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    add_text_box(s, 0.8, 6.6, 8.0, 2.8,
                 '实测结论：\n'
                 '1. 迁移对象错误：ZeRO 不迁激活值 → 仅省 0.2%~2.1% 显存\n'
                 '2. 迁移机制固化：MindSpeed 固定全量迁移 → ResNet152 时间 ×6.1\n'
                 '3. 共性：重叠效率低，吞吐开销大',
                 font_size=18, color=cOLOR_TEXT)
    add_text_box(s, 9.0, 7.2, 7.5, 1.6,
                 '这些实测数据表明，昇腾平台上现有方案在迁移对象和迁移机制上均存在明显局限。'
                 '那么，是否存在更优的解决路径？我们从 DNN 训练的固有特性出发，提出以下三个观察。',
                 font_size=17, color=cOLOR_ACCENT)

    # 页4 slide 11: 观察一（原 slide 12 的内容，已因移动落到 11）
    # 保留原有视觉，只更新标题和关键句
    s = prs.slides[11]
    title = find_shape_by_name(s, 'Text 7')
    set_text_frame(title, '观察一：张量生命周期的三类迁移模式', font_size=28, bold=True, color=cOLOR_TITLE)
    # 保留图片和已有解释文字

    # 页5 slide 12: 观察二
    s = prs.slides[12]
    title = find_shape_by_name(s, 'Text 7')
    set_text_frame(title, '观察二：迁移价值分布不均，需要精确定位', font_size=28, bold=True, color=cOLOR_TITLE)

    # 页6 slide 13: 观察三
    s = prs.slides[13]
    title = find_shape_by_name(s, 'Title')
    set_text_frame(title, '观察三：DNN 训练高度重复，离线结果稳定可复用', font_size=28, bold=True, color=cOLOR_TITLE)

    # 页7 slide 14: 从观察到设计（三个必须回答的问题）
    s = prs.slides[14]
    clear_content_shapes(s)
    add_text_box(s, 1.0, 0.9, 15.5, 0.8,
                 '从观察到设计：三个必须回答的问题',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    table_data = [
        ['问题', '回答', '对应观察'],
        ['Q1：激活值能不能迁？', '能。生命周期可预测，且非活跃张量占比大', '观察一、三'],
        ['Q2：激活值该迁哪些？', '按迁移价值（大小 × 非活跃时间）精确定位', '观察一、二'],
        ['Q3：机制如何零成本适应计算？', '离线分析生成策略，运行时仅做轻量触发', '观察二、三'],
    ]
    add_table(s, 1.5, 2.2, 14.5, 4.5, len(table_data), len(table_data[0]), table_data)
    add_text_box(s, 1.0, 7.1, 15.5, 1.0,
                 '以下设计严格对应这三个问题：离线分析回答 Q1/Q3，多模式策略回答 Q2，事件驱动运行时回答 Q3。',
                 font_size=19, color=cOLOR_ACCENT, align=PP_ALIGN.CENTER)

    # ==== 3. 第三部分：主要设计 ====
    # 当前 slide 15 是 section divider，保持
    # 页1 slide 16: 设计总览
    s = prs.slides[16]
    clear_content_shapes(s)
    add_text_box(s, 1.0, 0.9, 15.5, 0.8,
                 'FusionStor 设计思路：离线分析、多模式策略与事件驱动',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    add_text_box(s, 1.0, 1.8, 15.5, 1.0,
                 '问题回顾：观察一指出迁移对象错误；观察二指出机制固化；观察三表明训练高度重复、全局可预测。',
                 font_size=18, color=cOLOR_TEXT)
    add_text_box(s, 1.0, 2.7, 15.5, 1.4,
                 '设计启示：G10（MICRO\'23）在 CUDA 上验证了“离线生命周期分析 + 智能调度”的可行性。'
                 '但昇腾 910B 存在三个平台约束，无法直接移植：'
                 '① 无 UVM 透明页迁移机制；② 无成熟运行时自适应框架；③ PCIe 带宽受限且波动。',
                 font_size=17, color=cOLOR_TEXT)
    table_data = [
        ['架构层', '解决什么问题', '设计选择', '性质'],
        ['离线分析器', '昇腾无生命周期分析工具', '编译器静态图 + 真实硬件时间采样', '【填补空缺】'],
        ['事件生成器', '现有方案策略单一固化', 'L0/L1 定义极端边界 → L2 智能融合', '【优化】'],
        ['运行时引擎', '昇腾无异步迁移框架', '算子 Hook + 显式异步拷贝', '【填补空缺】'],
    ]
    add_table(s, 1.0, 4.3, 15.5, 4.0, len(table_data), len(table_data[0]), table_data)

    # 页2 slide 17: 离线分析器流程图
    s = prs.slides[17]
    clear_content_shapes(s)
    add_text_box(s, 1.0, 0.8, 15.5, 0.7,
                 '离线分析器：编译器驱动的张量生命周期获取',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    add_text_box(s, 1.0, 1.5, 15.5, 0.8,
                 '核心论证：要在昇腾上精确调度迁移，必须先知道“每个激活值何时生、何时死、闲置多久”。'
                 '我们借鉴编译器静态分析思想，解析 PyTorch 计算图获取张量依赖关系，结合真实硬件时间采样，生成精确的生命周期时间轴。',
                 font_size=16, color=cOLOR_TEXT)
    add_picture_centered(s, FLOWCHART_PATH, top_inch=2.5, height_inch=4.6)
    add_text_box(s, 1.0, 7.3, 15.5, 0.8,
                 '性质：【填补空缺】—— 昇腾生态缺乏面向 DNN 训练的张量生命周期分析能力。',
                 font_size=18, color=cOLOR_ACCENT, align=PP_ALIGN.CENTER)

    # 页3：离线分析器 — 昇腾特化与预分析实现（新增 slide，插在 17 之后）
    layout = prs.slide_layouts[6]  # 空白
    s = prs.slides.add_slide(layout)
    # 移动到位置 18（0-based index 17）
    move_slide(prs, len(prs.slides) - 1, 18)
    add_text_box(s, 1.0, 0.9, 15.5, 0.8,
                 '离线分析器：昇腾 910B 真实硬件时间采样',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    bullets = [
        '为什么需要真实硬件采样？',
        '  • 昇腾 CANN 编译器对算子执行时间的静态估算偏差大',
        '  • 矩阵乘算子加速比随数据规模变化（格式转换开销）',
        '  • PCIe 带宽实测 ~17.5 GB/s，非理论值',
        '',
        'Pre-profiling 流程：',
        '  • 将大 DNN 训练流程拆分为算子级',
        '  • 在真实 910B 上执行，记录每个算子的实际执行时间戳',
        '  • 构建 hookNode_time_table，计算算子间隙与可隐藏传输窗口',
        '',
        '输出数据：',
        '  • tensor_lifecycle.txt：张量 birth/death、非活跃时间列表',
        '  • hookNode_time.config：Hook 节点时间配置',
        '  • B_max = 17.5 GB/s, latency = 45 us, delta = 1',
    ]
    y = 1.9
    for b in bullets:
        size = 17 if b.startswith('  ') else 19
        bold = not b.startswith('  ')
        add_text_box(s, 1.2, y, 15.0, 0.45, b, font_size=size, bold=bold, color=cOLOR_TEXT)
        y += 0.48
    add_text_box(s, 1.0, 8.8, 15.5, 0.6,
                 '性质：【填补空缺】—— 昇腾生态缺乏面向 DNN 训练的张量生命周期分析能力。',
                 font_size=18, color=cOLOR_ACCENT, align=PP_ALIGN.CENTER)

    # 页4 slide 19: 事件生成策略 L0/L1（原 slide 18 后移 1 位）
    s = prs.slides[19]
    clear_content_shapes(s)
    add_text_box(s, 1.0, 0.9, 15.5, 0.8,
                 '事件生成策略：从单一目标到多模式边界定义',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    add_text_box(s, 1.0, 1.8, 15.5, 0.7,
                 '问题：现有方案都是单一固化策略 —— MindSpeed 全量重算/卸载；ZeRO 固定分区强同步；G10 单一目标仅验证于模拟器。',
                 font_size=17, color=cOLOR_TEXT)
    table_data = [
        ['策略', '定位', '核心逻辑', '场景'],
        ['L0 速度优先', '极端边界 A', '仅迁移“高价值且可被计算完全掩盖”的张量，贪心选择，只用算子间隙', '吞吐敏感，追求零感知'],
        ['L1 容量优先', '极端边界 B', '同步迁移，时间换空间，最大化显存降低', '显存极度受限，追求大 batch'],
    ]
    add_table(s, 1.0, 2.8, 15.5, 3.2, len(table_data), len(table_data[0]), table_data)
    add_text_box(s, 1.0, 6.3, 15.5, 1.0,
                 'L0 和 L1 不是“两种模式选一个”，而是定义了优化问题的两个极端边界。'
                 '后续 L2 在此基础上，根据硬件阈值和 PCIe 带宽约束，自动求解最优组合。',
                 font_size=17, color=cOLOR_ACCENT, align=PP_ALIGN.CENTER)
    add_text_box(s, 1.0, 7.5, 15.5, 0.6,
                 '性质：【优化】—— 在“已能获取生命周期”的基础上，解决“怎么迁最优”的策略问题。',
                 font_size=18, color=cOLOR_ACCENT, align=PP_ALIGN.CENTER)

    # 页5：L0 算法图（新增 slide）
    s = prs.slides.add_slide(layout)
    move_slide(prs, len(prs.slides) - 1, 20)
    add_text_box(s, 1.0, 0.8, 15.5, 0.7,
                 'L0 策略算法：带宽感知的贪心迁移调度',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    add_text_box(s, 1.0, 1.5, 15.5, 0.5,
                 '输入：张量列表 T（含大小 size、非活跃时间段 inactive_periods）、PCIe 带宽 B_max、系统延迟 latency、GPU 显存容量 GPU_cap',
                 font_size=14, color=cOLOR_TEXT)
    add_text_box(s, 1.0, 1.9, 15.5, 0.4,
                 '输出：迁移事件列表 Events（含 prefetch_time, offload_time, target_loc）',
                 font_size=14, color=cOLOR_TEXT)
    add_picture_centered(s, ALGO_PATH, top_inch=2.5, height_inch=5.6)
    add_text_box(s, 1.0, 8.4, 15.5, 0.6,
                 '算法体现 SSD/CPU 双目标选择：当隐藏区间足够长时优先 SSD；否则 fallback 到 CPU；'
                 '若 CPU 容量也不足则跳过，保证前台计算安全。',
                 font_size=16, color=cOLOR_ACCENT, align=PP_ALIGN.CENTER)

    # 页6：L2 融合策略（新增 slide）
    s = prs.slides.add_slide(layout)
    move_slide(prs, len(prs.slides) - 1, 21)
    add_text_box(s, 1.0, 0.9, 15.5, 0.8,
                 'L2 自适应策略：极端边界的智能融合',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    bullets = [
        '问题：L0 和 L1 定义了边界，但真实训练需要自动权衡',
        '',
        'L2 设计：',
        '  • 输入：用户指定的显存阈值（如 24 GB / 16 GB / 14 GB）',
        '  • 核心：0/1 背包建模，在阈值约束下最小化时间开销',
        '  • 策略：优先使用 L0 的贪心策略，当显存压力超过阈值时，逐步引入 L1 的同步迁移',
        '  • 动态调整：根据实测 PCIe 带宽占用情况，动态选择 SSD 或 CPU 作为目标',
        '',
        '关键性质：',
        '  • L2 不是独立策略，而是 L0 和 L1 的融合提升',
        '  • 显存充足时接近 L0 速度；显存受限时接近 L1 容量',
        '  • 根据硬件约束自动滑动',
    ]
    y = 2.0
    for b in bullets:
        size = 17 if b.startswith('  ') else 19
        bold = not b.startswith('  ')
        add_text_box(s, 1.2, y, 15.0, 0.45, b, font_size=size, bold=bold, color=cOLOR_TEXT)
        y += 0.52
    add_text_box(s, 1.0, 8.8, 15.5, 0.6,
                 '性质：【优化】—— 面向真实硬件约束的智能权衡。',
                 font_size=18, color=cOLOR_ACCENT, align=PP_ALIGN.CENTER)

    # 页7 slide 22: 运行时引擎 — 昇腾空缺与框架价值（原 slide 19 后移 3 位）
    s = prs.slides[22]
    clear_content_shapes(s)
    add_text_box(s, 1.0, 0.9, 15.5, 0.8,
                 '运行时引擎：昇腾 NPU 原生的事件驱动异步迁移',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    add_text_box(s, 1.0, 1.8, 15.5, 0.7,
                 '问题：离线分析生成了精确事件列表，但昇腾没有执行引擎。',
                 font_size=18, color=cOLOR_TEXT)
    add_text_box(s, 1.0, 2.5, 15.5, 1.3,
                 '昇腾空缺：\n'
                 '  • 无 UVM 透明页迁移：aclrtReserveMemAddress 的 expectPtr 预留不可用\n'
                 '  • 无成熟运行时自适应框架：无 Capuchin 等价物\n'
                 '  • 现有方案缺陷：MindSpeed 重计算开销大，ZeRO 强同步阻塞',
                 font_size=17, color=cOLOR_TEXT)
    table_data = [
        ['价值维度', '具体设计', '优势'],
        ['异步', 'aclrtMemcpyAsync 非阻塞传输，计算与传输重叠', '避免 ZeRO 式强同步'],
        ['并发管理', 'EventPool + 多流调度，支持多迁移事件并发', '提升 PCIe 带宽利用率'],
        ['轻量化', '仅必要 module 插桩，主流程不阻塞', '低侵入性，易部署'],
    ]
    add_table(s, 1.0, 4.2, 15.5, 3.4, len(table_data), len(table_data[0]), table_data)
    add_text_box(s, 1.0, 7.8, 15.5, 0.6,
                 '性质：【填补空缺】—— 昇腾缺乏面向 DNN 训练的事件驱动异步迁移框架。',
                 font_size=18, color=cOLOR_ACCENT, align=PP_ALIGN.CENTER)

    # 页8：运行时引擎 — 异步并发与轻量化实现（新增 slide）
    s = prs.slides.add_slide(layout)
    move_slide(prs, len(prs.slides) - 1, 23)
    add_text_box(s, 1.0, 0.9, 15.5, 0.8,
                 '运行时引擎：SwapManager 与 Hook 调度机制',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    add_text_box(s, 1.0, 1.8, 7.3, 3.2,
                 'SwapManager 架构：\n'
                 '  • 异步直写引擎：基于 aclrtMemcpyAsync 的显式张量拷贝\n'
                 '  • EventPool：管理 NPU 事件同步，支持并发迁移\n'
                 '  • 向量粒度接口：完全贴合离线分析语义（张量级而非页级）',
                 font_size=17, color=cOLOR_TEXT)
    add_text_box(s, 9.0, 1.8, 7.5, 3.2,
                 'Hook 调度机制：\n'
                 '  • 探测 Hook：仅必要 module 插桩（卷积层、全连接层等）\n'
                 '  • 点对点插桩：主流程不阻塞，事件触发式执行\n'
                 '  • 调度流程：算子前 Prefetch → 算子执行 → 算子后 Offload',
                 font_size=17, color=cOLOR_TEXT)
    table_data = [
        ['维度', 'MindSpeed', 'ZeRO-Offload', 'FusionStor'],
        ['触发方式', '固定重计算', '强同步阻塞', '事件列表异步触发'],
        ['计算重叠', '无（重计算占算力）', '无（同步阻塞）', '异步 DMA 重叠'],
        ['侵入性', '高（改模型/框架）', '中（改并行策略）', '低（仅 Hook）'],
    ]
    add_table(s, 1.0, 5.3, 15.5, 3.4, len(table_data), len(table_data[0]), table_data)

    # ==== 4. 第四部分：预期效果与展望 ====
    # 页1 slide 24: 性能对比（原 slide 21 后移 3 位）
    s = prs.slides[24]
    clear_content_shapes(s, keep_patterns=('Nav', 'Shape 0', 'Footer', 'Image 0', 'Text 22'))
    add_text_box(s, 1.0, 0.9, 15.5, 0.8,
                 'FusionStor 性能对比',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    add_text_box(s, 0.8, 6.8, 8.0, 2.5,
                 '关键性能指标：\n'
                 'InceptionV3\n  L0：+11% 时间，-10.6% 显存\n  L1：2.25× 时间，-35.0% 显存\n'
                 'ResNet152\n  L0：+5.5% 时间，-11.7% 显存\n  L1：2.22× 时间，-33.0% 显存',
                 font_size=17, color=cOLOR_TEXT)
    add_text_box(s, 9.2, 7.2, 7.0, 1.8,
                 '结论：\n'
                 'L0 以极小开销换显著显存节省；\n'
                 'L1 显存压缩媲美 MindSpeed 且时间更优。',
                 font_size=17, color=cOLOR_ACCENT)

    # 页2 slide 25: 专利页（原 slide 22 后移 3 位）
    s = prs.slides[25]
    clear_content_shapes(s)
    add_text_box(s, 1.0, 1.5, 15.5, 1.2,
                 '科研成果与知识产权',
                 font_size=36, bold=True, color=cOLOR_TITLE, align=PP_ALIGN.CENTER)
    add_text_box(s, 1.0, 3.2, 15.5, 1.0,
                 '已申请专利：面向神经网络训练的生命周期感知异步张量迁移方法',
                 font_size=24, color=cOLOR_ACCENT, align=PP_ALIGN.CENTER)
    add_text_box(s, 1.0, 4.8, 15.5, 3.0,
                 '（此处留白，供后续填写专利号、申请日期、受理状态等信息）',
                 font_size=20, color=cOLOR_TEXT, align=PP_ALIGN.CENTER)

    # 页3 slide 26: 后续工作与预期目标（原 slide 23 后移 3 位）
    s = prs.slides[26]
    clear_content_shapes(s)
    add_text_box(s, 1.0, 0.9, 15.5, 0.8,
                 '后续工作与预期目标',
                 font_size=28, bold=True, color=cOLOR_TITLE)
    sections = [
        ('一、策略完善与系统验证', [
            '完成 L2 自适应融合事件生成策略的实现与测试',
            '补充 NVIDIA 显卡（CUDA）对比测试，验证跨平台适应性',
            '完善离线分析器对动态图（控制流）的支持',
        ]),
        ('二、显存分配协同优化', [
            '生命周期感知的 Pool 内静态地址规划',
            'VMM 最小原型：验证 aclrtReserveMemAddress + aclrtMapMem 在 910B 上可用',
            'Pool 静态规划与集成验证：对比 OOM 点与碎片率',
        ]),
        ('三、场景拓展与生态建设', [
            '探索多卡训练场景下的分布式迁移调度',
            '发表相关学术论文 1 篇',
            '形成可开源的昇腾 DNN 训练显存优化工具包',
            '将生命周期分析与显存分配协同优化思想拓展至昇腾 LLM 训练场景',
        ]),
    ]
    y = 2.0
    for title, items in sections:
        add_text_box(s, 1.2, y, 15.0, 0.5, title, font_size=19, bold=True, color=cOLOR_ACCENT)
        y += 0.55
        for it in items:
            add_text_box(s, 1.6, y, 14.5, 0.4, '□  ' + it, font_size=16, color=cOLOR_TEXT)
            y += 0.45
        y += 0.15

    # ==== 5. 保存 ====
    prs.save(OUT_PATH)
    print(f"[Save] {OUT_PATH}")

    # 校验
    prs2 = Presentation(OUT_PATH)
    print(f"[Validate] Opened: {len(prs2.slides)} slides")


if __name__ == '__main__':
    main()
