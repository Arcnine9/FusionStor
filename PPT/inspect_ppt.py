#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Inspect the current PPT structure."""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE_TYPE

ppt_path = '/home/user8/FusionStor/PPT/FusionStor：面向神经网络训练的张量生命周期感知的异步向量迁移方法 (2).pptx'
prs = Presentation(ppt_path)

print(f"Slide width: {prs.slide_width.inches:.2f} in")
print(f"Slide height: {prs.slide_height.inches:.2f} in")
print(f"Total slides: {len(prs.slides)}")
print("="*80)

for i, slide in enumerate(prs.slides, 1):
    print(f"\n--- Slide {i} ---")
    for j, shape in enumerate(slide.shapes, 1):
        info = f"  Shape {j}: {shape.shape_type}"
        if hasattr(shape, 'name'):
            info += f" | name='{shape.name}'"
        if hasattr(shape, 'text'):
            text = shape.text.replace('\n', ' ').strip()
            if text:
                info += f" | text='{text[:100]}'"
        try:
            if shape.has_table:
                info += " | [TABLE]"
        except Exception:
            pass
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
            info += " | [PICTURE]"
        print(info)
