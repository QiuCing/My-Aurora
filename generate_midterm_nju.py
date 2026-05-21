# -*- coding: utf-8 -*-
"""
基于NJU奋进版模板生成中期汇报PPT.
策略：复制模板 → ZIP层面清理所有旧幻灯片 → 用模板layouts创建新幻灯片
"""
import shutil, os, zipfile, io
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
from lxml import etree

TEMPLATE = '中期/南京大学PPT模版【2024奋进版】-申请汇报范例.pptx'
OUTPUT = '中期/中期汇报_NJU_v4.pptx'

# ============================================================
# Step 1: Copy template and clean ALL old slides from ZIP
# ============================================================
shutil.copy2(TEMPLATE, OUTPUT)

files = {}
with zipfile.ZipFile(OUTPUT, 'r') as z:
    for item in z.infolist():
        files[item.filename] = z.read(item.filename)

# Remove old slide XMLs and their rels
to_delete = [k for k in files if k.startswith('ppt/slides/slide')]
for k in to_delete:
    del files[k]

NS = {
    'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'ct': 'http://schemas.openxmlformats.org/package/2006/content-types',
    'rel': 'http://schemas.openxmlformats.org/package/2006/relationships',
}

# Clean presentation.xml - empty sldIdLst
pres = etree.fromstring(files['ppt/presentation.xml'])
sldIdLst = pres.find('.//p:sldIdLst', NS)
if sldIdLst is not None:
    for c in list(sldIdLst):
        sldIdLst.remove(c)
files['ppt/presentation.xml'] = etree.tostring(pres, xml_declaration=True, encoding='UTF-8', standalone=True)

# Clean presentation.xml.rels - remove slide relationships
rels = etree.fromstring(files['ppt/_rels/presentation.xml.rels'])
for c in list(rels):
    tgt = c.get('Target', '')
    if 'slides/slide' in tgt:
        rels.remove(c)
files['ppt/_rels/presentation.xml.rels'] = etree.tostring(rels, xml_declaration=True, encoding='UTF-8', standalone=True)

# Clean [Content_Types].xml - remove slide overrides
ct = etree.fromstring(files['[Content_Types].xml'])
for c in list(ct):
    pn = c.get('PartName', '')
    if '/slides/slide' in pn:
        ct.remove(c)
files['[Content_Types].xml'] = etree.tostring(ct, xml_declaration=True, encoding='UTF-8', standalone=True)

# Write cleaned file
with zipfile.ZipFile(OUTPUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for name, data in files.items():
        z.writestr(name, data)

print('Step 1: Old slides removed. Template master/layouts preserved.')

# ============================================================
# Step 2: Open cleaned template, create new slides
# ============================================================
prs = Presentation(OUTPUT)

# Gather layouts
layouts = {}
for master in prs.slide_masters:
    for layout in master.slide_layouts:
        layouts[layout.name] = layout

# Key layouts
LAY_COVER = layouts.get('标题幻灯片') or layouts.get('1_标题幻灯片') or list(layouts.values())[0]
LAY_SECTION = layouts.get('标题幻灯片')  # Has big background image, good for dividers
LAY_TOC = layouts.get('目录')
LAY_BLANK = layouts.get('空白')
LAY_TWOCOL = layouts.get('两栏内容')
LAY_END = layouts.get('末尾幻灯片') or LAY_SECTION

# Fallbacks
if not LAY_COVER: LAY_COVER = list(layouts.values())[0]
if not LAY_SECTION: LAY_SECTION = LAY_COVER
if not LAY_BLANK: LAY_BLANK = LAY_COVER
if not LAY_TOC: LAY_TOC = LAY_BLANK

print(f'Layouts: cover={LAY_COVER.name}, section={LAY_SECTION.name}, toc={LAY_TOC.name}, blank={LAY_BLANK.name}')

# Colors
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BLACK = RGBColor(0x1A, 0x1A, 0x1A)
C_GRAY = RGBColor(0x88, 0x88, 0x88)
C_LGRAY = RGBColor(0xF2, 0xF2, 0xF5)
C_PURPLE = RGBColor(0x68, 0x28, 0x7A)
C_GOLD = RGBColor(0xD4, 0xA0, 0x1F)
C_RED = RGBColor(0xC0, 0x39, 0x2B)
C_GREEN = RGBColor(0x1A, 0x8C, 0x4E)
C_BLUE = RGBColor(0x2E, 0x86, 0xC1)

FN = '微软雅黑'

def add_slide(layout):
    return prs.slides.add_slide(layout)

def rect(s, l, t, w, h, c):
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, l, t, w, h)
    r.fill.solid(); r.fill.fore_color.rgb = c; r.line.fill.background()
    return r

def tx(s, l, t, w, h, text, sz=14, c=C_BLACK, b=False, a=PP_ALIGN.LEFT):
    tb = s.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = text
    p.font.size = Pt(sz); p.font.color.rgb = c; p.font.bold = b; p.font.name = FN; p.alignment = a
    return tb

def mtx(s, l, t, w, h, lines, sz=12, c=C_BLACK):
    tb = s.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame; tf.word_wrap = True
    for i, ln in enumerate(lines):
        if isinstance(ln, str): text, bold, fs, clr = ln, False, sz, c
        else: text = ln[0]; bold = ln[1] if len(ln)>1 else False; fs = ln[2] if len(ln)>2 else sz; clr = ln[3] if len(ln)>3 else c
        p = tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.text = text; p.font.size = Pt(fs); p.font.color.rgb = clr; p.font.bold = bold
        p.font.name = FN; p.space_after = Pt(4)
    return tb

def tbl(s, l, t, w, h, hdrs, rows, cw=None):
    nr, nc = len(rows)+1, len(hdrs)
    ts = s.shapes.add_table(nr, nc, l, t, w, h)
    tb = ts.table
    if cw:
        for i,w_ in enumerate(cw): tb.columns[i].width = w_
    for j,hd in enumerate(hdrs):
        c = tb.cell(0,j); c.text = hd; c.fill.solid(); c.fill.fore_color.rgb = C_PURPLE
        for p in c.text_frame.paragraphs: p.font.size=Pt(10); p.font.color.rgb=C_WHITE; p.font.bold=True; p.font.name=FN; p.alignment=PP_ALIGN.CENTER
    for i,row in enumerate(rows):
        for j,val in enumerate(row):
            c = tb.cell(i+1,j); c.text = str(val)
            c.fill.solid(); c.fill.fore_color.rgb = C_WHITE if i%2==0 else C_LGRAY
            for p in c.text_frame.paragraphs: p.font.size=Pt(9); p.font.color.rgb=C_BLACK; p.font.name=FN; p.alignment=PP_ALIGN.CENTER
    return ts

def purple_top_bar(s, title, page=None):
    """NJU-style top bar"""
    rect(s, Inches(0), Inches(0), Inches(13.333), Inches(0.9), C_PURPLE)
    tx(s, Inches(0.5), Inches(0.1), Inches(11), Inches(0.6), title, sz=22, c=C_WHITE, b=True)
    if page:
        tx(s, Inches(12.2), Inches(6.9), Inches(0.8), Inches(0.35), str(page), sz=9, c=C_GRAY, a=PP_ALIGN.RIGHT)

def card(s, l, t, w, h, title, lines, accent=C_PURPLE, tsz=13, bsz=10):
    rect(s, l, t, w, h, C_WHITE)
    rect(s, l, t, Inches(0.05), h, accent)
    tx(s, l+Inches(0.2), t+Inches(0.06), w-Inches(0.3), Inches(0.28), title, sz=tsz, c=C_BLACK, b=True)
    mtx(s, l+Inches(0.2), t+Inches(0.36), w-Inches(0.3), h-Inches(0.44), lines, sz=bsz, c=C_GRAY)


# ============================================================
# BUILD SLIDES
# ============================================================

# ---- Slide 1: Cover ----
s = add_slide(LAY_COVER)
tx(s, Inches(0.6), Inches(2.0), Inches(12), Inches(1.2),
   "基于Aurora模型的智慧校园\n局地气候服务系统研究",
   sz=30, c=C_WHITE, b=True)
tx(s, Inches(0.6), Inches(3.5), Inches(8), Inches(0.6),
   "中期检查汇报", sz=20, c=C_GOLD, b=True)
tx(s, Inches(0.6), Inches(4.5), Inches(10), Inches(0.5),
   "项目负责人：邱洺  |  指导教师：雷荔傈 教授  |  2026年5月",
   sz=12, c=C_WHITE)
tx(s, Inches(0.6), Inches(5.2), Inches(10), Inches(0.5),
   "南京赫尔辛基大气与地球系统科学学院  |  大气科学学院",
   sz=11, c=C_GRAY)

# ---- Slide 2: TOC ----
s = add_slide(LAY_TOC if LAY_TOC else LAY_BLANK)
# Background rect for left side
rect(s, Inches(0), Inches(0), Inches(4.5), Inches(7.5), C_PURPLE)
tx(s, Inches(0.5), Inches(1.0), Inches(3.5), Inches(1.0), '目录', sz=36, c=C_WHITE, b=True)
tx(s, Inches(0.5), Inches(2.0), Inches(3.5), Inches(0.4), 'CONTENTS', sz=11, c=RGBColor(0xAA,0x88,0xCC))
toc = [
    '01  项目背景·技术路线·前期成果',
    '02  Aurora模型继承与GPU部署',
    '03  核心技术成果总览',
    '04  实验结果与分析',
    '05  核心发现与物理机制',
    '06  下一步计划与展望',
]
for i,item in enumerate(toc):
    y = Inches(1.3) + i*Inches(0.78)
    rect(s, Inches(5.0), y, Inches(6.5), Inches(0.62), C_WHITE if i%2==0 else C_LGRAY)
    tx(s, Inches(5.3), y+Inches(0.08), Inches(6.0), Inches(0.45), item, sz=15, c=C_BLACK, b=True)

# ---- Slide 3: Section 01 divider ----
s = add_slide(LAY_SECTION)
rect(s, Inches(0), Inches(0), Inches(13.333), Inches(7.5), C_PURPLE)
tx(s, Inches(1.0), Inches(2.5), Inches(11), Inches(1.2), '01', sz=72, c=C_GOLD, b=True)
tx(s, Inches(1.0), Inches(3.5), Inches(11), Inches(0.8), '研究背景与目标', sz=30, c=C_WHITE, b=True)
tx(s, Inches(1.0), Inches(4.3), Inches(11), Inches(0.4), '项目背景·技术路线·前期成果', sz=13, c=RGBColor(0xAA,0x88,0xCC))

# ---- Slide 4: 研究背景内容 ----
s = add_slide(LAY_BLANK)
purple_top_bar(s, '研究背景与目标', 4)
card(s, Inches(0.4), Inches(1.2), Inches(3.8), Inches(2.7), 'Aurora全球大气模型',
     [('微软发布的高分辨率(0.1°)AI大气预报模型', False), ('', False),
      ('基于Vision Transformer架构的预训练基础模型', False),
      ('以HRES/ERA5再分析场为输入，输出全球预报场', False),
      ('单次推理需高性能GPU，计算开销大', False),
      ('对局地微气象特征缺乏针对性建模能力', False)], C_PURPLE, 13, 10)
card(s, Inches(4.6), Inches(1.2), Inches(3.8), Inches(2.7), '项目核心目标',
     [('目标一：流程标准化', True, 11, C_GOLD),
      ('GPU平台10分钟内完成HRES 0.1°背景场推理', False, 10),
      ('', False),
      ('目标二：局地残差订正', True, 11, C_GOLD),
      ('以残差(Truth-Aurora)为目标，XGBoost学习局地偏差', False, 10),
      ('最终输出仙林校区高分辨率气温预报', False, 10)], C_GOLD)
card(s, Inches(8.8), Inches(1.2), Inches(3.8), Inches(2.7), '两条独立技术路线',
     [('路线A：Aurora + LoRA微调', True, 10),
      ('→ 参数高效微调(<1%参数)', False, 9),
      ('→ 提升Aurora本身的预报精度', False, 9),
      ('', False),
      ('路线B：Aurora + XGBoost残差订正', True, 10),
      ('→ 背景场 + ML学习局地偏差', False, 9),
      ('→ 输出高分辨率局地气温预报', False, 9),
      ('两者并行独立，互不依赖', True, 10, C_GREEN)], C_GREEN)
card(s, Inches(0.4), Inches(4.2), Inches(12.2), Inches(2.5), '已取得成果与前期验证',
     [('[成果] 开发"仙林校区微气象预报"微信小程序MVP，拟申请软件著作权1项', False, 11),
      ('[成果] 计划依托本项目参加中国国际大学生创新大赛(2026)', False, 11),
      ('[验证] 本地CPU完成Aurora 0.25°和0.1°模型可行性验证', False, 11),
      ('[验证] 迁移至OpenBayes 48GB GPU平台，推理时间<10分钟', False, 11),
      ('[验证] LoRA参数高效微调，可训练参数<总参数量1%', False, 11)], C_PURPLE)

# ---- Slide 5: Section 02 divider ----
s = add_slide(LAY_SECTION)
rect(s, Inches(0), Inches(0), Inches(13.333), Inches(7.5), C_PURPLE)
tx(s, Inches(1.0), Inches(2.5), Inches(11), Inches(1.2), '02', sz=72, c=C_GOLD, b=True)
tx(s, Inches(1.0), Inches(3.5), Inches(11), Inches(0.8), 'Aurora模型继承与GPU部署', sz=30, c=C_WHITE, b=True)
tx(s, Inches(1.0), Inches(4.3), Inches(11), Inches(0.4), 'Aurora模型继承 · LoRA微调 · 三大显存障碍攻克', sz=13, c=RGBColor(0xAA,0x88,0xCC))

# ---- Slide 6: GPU三大障碍 ----
s = add_slide(LAY_BLANK)
purple_top_bar(s, 'GPU平台部署：三大显存与精度障碍', 6)
obs = [
    (C_RED, '障碍一：Float32 OOM',
     ['默认float32加载0.1°模型', '显存瞬间占满崩溃',
      'torch.OutOfMemoryError', 'Tried to allocate 3.09 GiB']),
    (C_RED, '障碍二：BFloat16舍入死锁',
     ['全量转bfloat16省显存', '经度359.9舍入为360.0',
      'ValueError:', 'Longitudes must be in [0,360)']),
    (C_RED, '障碍三：混合精度冲突',
     ['数据bfloat16+经纬度float32', '触发Aurora库类型断言',
      'AssertionError:', 'Latitude num. unstable']),
]
for i,(clr,title,lines) in enumerate(obs):
    x = Inches(0.4)+i*Inches(4.2)
    rect(s, x, Inches(1.2), Inches(3.8), Inches(2.8), C_WHITE)
    rect(s, x, Inches(1.2), Inches(3.8), Inches(0.6), clr)
    tx(s, x+Inches(0.2), Inches(1.22), Inches(3.4), Inches(0.55), title, sz=11, c=C_WHITE, b=True)
    for j,line in enumerate(lines):
        is_err = any(k in line for k in ['torch','Value','Assert','allocate'])
        tx(s, x+Inches(0.2), Inches(2.0)+j*Inches(0.5), Inches(3.4), Inches(0.4), line, sz=9, c=clr if is_err else C_GRAY)
rect(s, Inches(0.4), Inches(4.3), Inches(12.2), Inches(2.4), RGBColor(0xFD,0xF2,0xF2))
tx(s, Inches(0.7), Inches(4.35), Inches(11.5), Inches(0.3), '[!] 最终结论', sz=14, c=C_RED, b=True)
mtx(s, Inches(0.7), Inches(4.75), Inches(11.5), Inches(1.8), [
    ('经过多轮代码优化，确认0.1°模型物理显存下限无法压缩至32GB以下', True, 12, C_RED),
    ('>> 必须依托48GB及以上显存实例才可稳定推理', False, 11),
    ('>> 后续所有实验迁移至48GB显存/60GB内存的GPU实例', False, 11),
    ('>> LoRA微调已大幅降低训练开销（可训练参数<1%），但推理仍需大显存', False, 11),
    ('优化依据：PyTorch CUDA Optimization Notes', False, 9, C_GRAY),
])

# ---- Slide 7: Section 03 divider ----
s = add_slide(LAY_SECTION)
rect(s, Inches(0), Inches(0), Inches(13.333), Inches(7.5), C_PURPLE)
tx(s, Inches(1.0), Inches(2.5), Inches(11), Inches(1.2), '03', sz=72, c=C_GOLD, b=True)
tx(s, Inches(1.0), Inches(3.5), Inches(11), Inches(0.8), '核心技术成果总览', sz=30, c=C_WHITE, b=True)
tx(s, Inches(1.0), Inches(4.3), Inches(11), Inches(0.4), '数据管线 · 模型微调 · 局地订正 · 服务平台', sz=13, c=RGBColor(0xAA,0x88,0xCC))

# ---- Slide 8: SOP + 核心成果 ----
s = add_slide(LAY_BLANK)
purple_top_bar(s, '核心技术成果：数据管线 · 模型微调 · 局地订正 · 小程序', 8)
# 5-step flow on top
flow = [
    ('1', '数据预处理', C_PURPLE), ('2', 'Aurora继承', C_BLUE),
    ('3', '局地订正', C_GOLD), ('4', '小程序开发', C_GREEN),
    ('5', '验证迭代', RGBColor(0x8E,0x44,0xAD)),
]
for i,(num,title,clr) in enumerate(flow):
    x = Inches(0.3)+i*Inches(2.55)
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, x+Inches(0.55), Inches(1.1), Inches(0.7), Inches(0.7))
    c.fill.solid(); c.fill.fore_color.rgb = clr; c.line.fill.background()
    p = c.text_frame.paragraphs[0]; p.text = num; p.font.size = Pt(22); p.font.color.rgb = C_WHITE; p.font.bold = True; p.font.name = FN; p.alignment = PP_ALIGN.CENTER
    tx(s, x, Inches(1.9), Inches(2.0), Inches(0.3), title, sz=11, c=C_BLACK, b=True, a=PP_ALIGN.CENTER)
    if i<4:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x+Inches(1.85), Inches(1.3), Inches(0.3), Inches(0.2))
        a.fill.solid(); a.fill.fore_color.rgb = C_GRAY; a.line.fill.background()

# Bottom content: 3 cards
card(s, Inches(0.4), Inches(2.5), Inches(3.8), Inches(2.5), '数据管线建设',
     [('CDSAPI自动下载ERA5/ERA5-Land再分析资料', False, 10),
      ('UCAR RDA多线程批量获取IFS HRES 0.1°', False, 10),
      ('HuggingFace获取Aurora预训练模型权重', False, 10),
      ('累计获取2022-2023年气象数据约50GB', False, 10),
      ('构建符合Aurora输入规范的数据结构', False, 10, C_GREEN)], C_PURPLE)
card(s, Inches(4.6), Inches(2.5), Inches(3.8), Inches(2.5), 'Aurora继承与LoRA微调',
     [('继承Aurora预训练模型推理能力', False, 10),
      ('系统解决三大GPU部署技术障碍', False, 10),
      ('LoRA参数高效微调，可训练参数<1%', False, 10),
      ('推理时间<10分钟 (48GB GPU)', False, 10),
      ('路线A：提升Aurora本身预报精度', False, 10, C_GREEN)], C_BLUE)
card(s, Inches(8.8), Inches(2.5), Inches(3.8), Inches(2.5), 'XGBoost局地残差订正',
     [('路线B：Aurora背景场 + ML局地订正', False, 10),
      ('以PALM/ERA5-Land为真值，残差=Truth-Aurora', False, 10),
      ('6维特征训练XGBoost回归器(n=800)', False, 10),
      ('同气候态验证RMSE降至0.86°C(↓78.4%)', False, 10),
      ('LoRA和XGBoost为两条完全独立的路径', False, 10, C_GREEN)], C_GOLD)

# PALM真值说明 + 小程序
card(s, Inches(0.4), Inches(5.3), Inches(6.0), Inches(1.6), 'PALM-4U 高分辨率真值源',
     [('PALM-4U城市大涡模拟(LES)在1~5m分辨率下生成仙林校区高保真虚拟真值', True, 10),
      ('PALM虚拟真值 → XGBoost训练靶点 → 替代ERA5-Land的粗分辨率真值', False, 10),
      ('计划通过知识蒸馏实现"数千核时物理仿真→笔记本毫秒级推理"', False, 9, C_GRAY)], C_GREEN)
card(s, Inches(6.8), Inches(5.3), Inches(5.6), Inches(1.6), '微信小程序MVP',
     [('四大模块：天气卡片/AI助理/微地形实况/ECharts趋势推演', True, 10),
      ('原生框架(WXML/WXSS/JS/JSON) + Glassmorphism拟态设计 + ec-canvas图表', False, 9, C_GRAY)], C_PURPLE)

# ---- Slide 9: Section 04 divider ----
s = add_slide(LAY_SECTION)
rect(s, Inches(0), Inches(0), Inches(13.333), Inches(7.5), C_PURPLE)
tx(s, Inches(1.0), Inches(2.5), Inches(11), Inches(1.2), '04', sz=72, c=C_GOLD, b=True)
tx(s, Inches(1.0), Inches(3.5), Inches(11), Inches(0.8), '实验结果与分析', sz=30, c=C_WHITE, b=True)
tx(s, Inches(1.0), Inches(4.3), Inches(11), Inches(0.4), '同气候态验证 · 跨年盲测 · 特征重要性 · Pooled Data', sz=13, c=RGBColor(0xAA,0x88,0xCC))

# ---- Slide 10: 实验结果 ----
s = add_slide(LAY_BLANK)
purple_top_bar(s, '单月训练与跨年盲测对比', 10)
# Training
rect(s, Inches(0.4), Inches(1.2), Inches(5.6), Inches(2.2), C_LGRAY)
tx(s, Inches(0.7), Inches(1.25), Inches(5.0), Inches(0.3), '训练集 (2022-08, 同气候态)', sz=13, c=C_GREEN, b=True)
tbl(s, Inches(0.7), Inches(1.65), Inches(5.0), Inches(0.8),
    ['指标', '订正前', '订正后'],
    [['RMSE', '3.98 °C', '0.86 °C'], ['误差下降', '—', '+78.4%']],
    [Inches(1.3), Inches(1.8), Inches(1.9)])
tx(s, Inches(0.7), Inches(2.7), Inches(5.0), Inches(0.4), '同气候态下误差压缩至1°C以内', sz=10, c=C_GREEN, b=True)
# Blind test
rect(s, Inches(6.8), Inches(1.2), Inches(5.6), Inches(2.2), RGBColor(0xFD,0xF2,0xF2))
tx(s, Inches(7.1), Inches(1.25), Inches(5.0), Inches(0.3), '跨年盲测 (2023-08, 独立气候态)', sz=13, c=C_RED, b=True)
tbl(s, Inches(7.1), Inches(1.65), Inches(5.0), Inches(0.8),
    ['指标', '订正前', '订正后'],
    [['RMSE', '3.52 °C', '4.01 °C'], ['误差变化', '—', '-13.7%']],
    [Inches(1.3), Inches(1.8), Inches(1.9)])
tx(s, Inches(7.1), Inches(2.7), Inches(5.0), Inches(0.4), 'RMSE不降反升：极端月→正常年→矫枉过正', sz=10, c=C_RED, b=True)
# Feature importance
rect(s, Inches(0.4), Inches(3.7), Inches(12.2), Inches(1.2), C_LGRAY)
tx(s, Inches(0.7), Inches(3.75), Inches(11.5), Inches(0.25), 'XGBoost 特征重要性排名', sz=12, c=C_PURPLE, b=True)
tbl(s, Inches(0.7), Inches(4.1), Inches(11.5), Inches(0.65),
    ['t2m_c', 'v10', 'ws10', 'u10', 'lat', 'lon'],
    [['0.407 (40.7%)', '0.290 (29.0%)', '0.117 (11.7%)', '0.113 (11.3%)', '0.049 (4.9%)', '0.024 (2.4%)']])
rect(s, Inches(0.4), Inches(5.2), Inches(12.2), Inches(1.5), RGBColor(0xFB,0xF0,0xE0))
tx(s, Inches(0.7), Inches(5.3), Inches(11.5), Inches(1.2),
   '[关键发现] 风场分量(v10+ws10+u10)合计占~52%重要性，印证微气象中风速风向对局地热量平流的决定性作用。\n'
   '基础温度t2m_c占40.7%，空间坐标仅占7.3%，局地微气象过程比纯粹地理位置更能解释温度偏差。',
   sz=10, c=C_GOLD, b=True)

# ---- Slide 11: Section 05 divider ----
s = add_slide(LAY_SECTION)
rect(s, Inches(0), Inches(0), Inches(13.333), Inches(7.5), C_PURPLE)
tx(s, Inches(1.0), Inches(2.5), Inches(11), Inches(1.2), '05', sz=72, c=C_GOLD, b=True)
tx(s, Inches(1.0), Inches(3.5), Inches(11), Inches(0.8), '核心发现与存在问题', sz=30, c=C_WHITE, b=True)
tx(s, Inches(1.0), Inches(4.3), Inches(11), Inches(0.4), '单气候态偏移 · Residual Learning · 硬件/数据/泛化瓶颈', sz=13, c=RGBColor(0xAA,0x88,0xCC))

# ---- Slide 12: 核心发现 + 存在问题 ----
s = add_slide(LAY_BLANK)
purple_top_bar(s, '核心发现 · 存在问题 · 解决方案', 12)
# Three columns: findings + problems
findings = [
    ('发现一：单气候态训练偏移', C_RED,
     [('现象: 2022-08(极端)训练→2023-08(正常)盲测', True, 9),
      ('RMSE从3.52°C升至4.01°C，不降反升(+13.7%)', False, 9, C_RED),
      ('机制: Aurora对极端天气低估→XGBoost只记上调', False, 9),
      ('→正常年矫枉过正→需多气候态特征', True, 9, C_RED)]),
    ('发现二：Residual Learning + Pooled Data', C_GREEN,
     [('残差学习: 大模型负责宏观环流，局地模型专注小尺度', True, 9),
      ('Pooled Data: 混合2022+2023数据训练→RMSE断崖式下降', False, 9, C_GREEN),
      ('特征重要性: 风场分量(v10+ws10+u10)占~52%', False, 9),
      ('→架构上限极高，瓶颈是长时序多样化数据', True, 9)]),
    ('面临问题与应对措施', C_BLUE,
     [('硬件门槛: Aurora需48GB显存→探索模型量化压缩', True, 9),
      ('超算瓶颈: PALM需数千核时→对接校级超算中心', False, 9),
      ('数据获取: 长时序多气候态(≥3年)→探索增量下载', False, 9),
      ('跨气候态泛化: Pooled Data已验证→需更多年份支撑', True, 9),
      ('小程序联调: MVP已完成→下一步接入真实后端API', False, 9)]),
]
for i,(title,clr,lines) in enumerate(findings):
    x = Inches(0.3)+i*Inches(4.25)
    rect(s, x, Inches(1.2), Inches(4.0), Inches(5.0), C_WHITE)
    rect(s, x, Inches(1.2), Inches(4.0), Inches(0.5), clr)
    tx(s, x+Inches(0.15), Inches(1.22), Inches(3.7), Inches(0.45), title, sz=12, c=C_WHITE, b=True)
    mtx(s, x+Inches(0.2), Inches(1.85), Inches(3.6), Inches(4.2), lines, sz=10)

# ---- Slide 13: Section 06 divider ----
s = add_slide(LAY_SECTION)
rect(s, Inches(0), Inches(0), Inches(13.333), Inches(7.5), C_PURPLE)
tx(s, Inches(1.0), Inches(2.5), Inches(11), Inches(1.2), '06', sz=72, c=C_GOLD, b=True)
tx(s, Inches(1.0), Inches(3.5), Inches(11), Inches(0.8), '今后计划与经费预算', sz=30, c=C_WHITE, b=True)
tx(s, Inches(1.0), Inches(4.3), Inches(11), Inches(0.4), '短中长期计划 · 已使用1800元 · 后续8200元计划', sz=13, c=RGBColor(0xAA,0x88,0xCC))

# ---- Slide 14: 下一步计划 ----
s = add_slide(LAY_BLANK)
purple_top_bar(s, '下一步计划与展望', 14)
phases = [
    ('短期 (2026.05-06, 第5-8月)', C_RED, ['启动PALM-4U城市大涡模拟预研', '仙林校区多场景部署验证(RMSE/Bias/Corr)', '获取更多HRES+ERA5-Land(目标≥3年)', '引入降水要素局地订正，小程序接入后端API']),
    ('中期 (2026.06-09, 第9-10月)', C_GOLD, ['建立全流程自动化流水线', 'PALM虚拟真值→XGBoost知识蒸馏训练', '接入观测站实时数据+HRES实时预报', '尝试RF/LightGBM/NN等多种ML+Ensemble']),
    ('长期 (2026.09-12, 第11-12月)', C_BLUE, ['扩展校园多场景优化，分析月份/观测密度影响', '封装模块化工具链→统一智慧园区方案', '撰写结题报告+用户手册+学术论文1-2篇', '参加中国国际大学生创新大赛(2026)']),
]
for i,(title,clr,items) in enumerate(phases):
    x = Inches(0.4)+i*Inches(4.2)
    rect(s, x, Inches(1.2), Inches(3.8), Inches(0.9), clr)
    tx(s, x+Inches(0.2), Inches(1.3), Inches(3.4), Inches(0.7), title, sz=16, c=C_WHITE, b=True, a=PP_ALIGN.CENTER)
    rect(s, x, Inches(2.1), Inches(3.8), Inches(3.6), C_WHITE)
    for j,item in enumerate(items):
        rect(s, x+Inches(0.15), Inches(2.25)+j*Inches(0.82), Inches(0.06), Inches(0.06), clr)
        tx(s, x+Inches(0.35), Inches(2.2)+j*Inches(0.82), Inches(3.25), Inches(0.65), item, sz=10, c=C_BLACK)
# Budget card
card(s, Inches(0.4), Inches(5.1), Inches(5.8), Inches(1.5), '经费使用与安排',
     [('已使用约1800元: GPU云资源1500 + 数据存储200 + 文献打印100', False, 10),
      ('后续约8200元: 超算机时4500 (PALM-4U LES) + API/软件许可3700', False, 10, C_GOLD)], C_PURPLE, 12, 10)
rect(s, Inches(6.6), Inches(5.1), Inches(5.8), Inches(1.5), C_LGRAY)
tx(s, Inches(6.8), Inches(5.2), Inches(5.4), Inches(0.3), '关键技术栈', sz=12, c=C_PURPLE, b=True)
mtx(s, Inches(6.8), Inches(5.55), Inches(5.4), Inches(1.0), [
    ('PyTorch 2.7.1 + aurora-microsoft + XGBoost 3.0.2', False, 10),
    ('微信原生框架(WXML/WXSS/JS/JSON) + ECharts', False, 10),
    ('全链路工具链已封装>15个功能模块', False, 10, C_GREEN),
])
rect(s, Inches(0.4), Inches(6.8), Inches(12.2), Inches(0.45), C_PURPLE)
tx(s, Inches(0.7), Inches(6.84), Inches(11.5), Inches(0.38), '[核心方向] 多气候态数据积累→模型泛化提升→业务化实时预报  |  进度：数据积累+算法验证(~70%)', sz=10, c=C_WHITE, b=True, a=PP_ALIGN.CENTER)

# ---- Slide 15: 致谢 ----
s = add_slide(LAY_SECTION)
rect(s, Inches(0), Inches(0), Inches(13.333), Inches(7.5), C_PURPLE)
tx(s, Inches(0), Inches(2.2), Inches(13.3), Inches(1.0), '感谢各位老师！', sz=38, c=C_WHITE, b=True, a=PP_ALIGN.CENTER)
rect(s, Inches(5.0), Inches(3.3), Inches(3.3), Inches(0.03), C_GOLD)
tx(s, Inches(0), Inches(3.6), Inches(13.3), Inches(0.6), '敬请批评指正', sz=18, c=RGBColor(0xAA,0x88,0xCC), a=PP_ALIGN.CENTER)
tx(s, Inches(0), Inches(5.2), Inches(13.3), Inches(0.5), '南京大学 大气科学学院  |  邱洺  |  2026年5月', sz=13, c=C_WHITE, a=PP_ALIGN.CENTER)

# ============================================================
# Save
# ============================================================
prs.save(OUTPUT)
print(f'\nDone! {len(prs.slides)} slides saved to: {OUTPUT}')
