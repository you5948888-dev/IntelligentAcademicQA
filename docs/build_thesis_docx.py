from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

md_path = Path(r'D:\Intelligent Academic Q&A System\rag_0319\docs\thesis_academic_qa_system.md')
out = Path(r'D:\Intelligent Academic Q&A System\rag_0319\docs\thesis_academic_qa_system.docx')
text = md_path.read_text(encoding='utf-8')

doc = Document()
sec = doc.sections[0]
sec.top_margin = Cm(2.5)
sec.bottom_margin = Cm(2.5)
sec.left_margin = Cm(2.8)
sec.right_margin = Cm(2.5)

for style_name in ['Normal', 'Heading 1', 'Heading 2', 'Heading 3']:
    style = doc.styles[style_name]
    style.font.name = '宋体' if style_name == 'Normal' else '黑体'
    style._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体' if style_name == 'Normal' else '黑体')

doc.styles['Normal'].font.size = Pt(11)
doc.styles['Heading 1'].font.size = Pt(16)
doc.styles['Heading 2'].font.size = Pt(14)
doc.styles['Heading 3'].font.size = Pt(12)

def format_paragraph(p, indent=True):
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(0)
    if indent:
        p.paragraph_format.first_line_indent = Pt(22)

lines = text.splitlines()
first_title = True
table_mode = False
for line in lines:
    raw = line.rstrip()
    if not raw:
        table_mode = False
        continue
    if raw.startswith('|') and raw.endswith('|'):
        cells = [c.strip() for c in raw.strip('|').split('|')]
        if set(''.join(cells)) <= set('-: '):
            continue
        if not table_mode:
            table = doc.add_table(rows=0, cols=len(cells))
            table.style = 'Table Grid'
            table_mode = True
        row_cells = table.add_row().cells
        for i, cell in enumerate(cells):
            row_cells[i].text = cell
        continue
    table_mode = False
    if raw.startswith('# '):
        title = raw[2:].strip()
        if first_title:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run('毕业设计（论文）')
            run.bold = True
            run.font.size = Pt(22)
            run.font.name = '宋体'
            run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(title)
            run.bold = True
            run.font.size = Pt(16)
            run.font.name = '宋体'
            run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
            first_title = False
        else:
            p = doc.add_heading(title, level=1)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif raw.startswith('## '):
        doc.add_heading(raw[3:].strip(), level=2)
    else:
        p = doc.add_paragraph(raw)
        no_indent_prefixes = ('关键词', 'Key words', '[', '学生姓名', '专业班级', '指导教师', '第')
        format_paragraph(p, indent=not raw.startswith(no_indent_prefixes))

doc.save(out)
print(out)
