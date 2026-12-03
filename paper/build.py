"""Typeset the editable manuscript from its text and figures."""
from pathlib import Path
import argparse
from hashlib import sha256
from lxml import etree
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Inches, Pt, RGBColor

root = Path(__file__).resolve().parent
source = root / 'manuscript.txt'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--mathml-stylesheet', type=Path,
                    help='Regenerate the editable equation objects from TeX using a MathML-to-OMML XSLT')
args = parser.parse_args()
formula_path = root / 'equations.xml'
if args.mathml_stylesheet:
    from latex2mathml.converter import convert as to_mathml
    transform = etree.XSLT(etree.parse(str(args.mathml_stylesheet)))
    formulas = etree.Element('equations')
    for line in source.read_text(encoding='utf8').splitlines():
        if line.startswith('@eq '):
            tex = line[4:]
            entry = etree.SubElement(formulas, 'formula', sha256=sha256(tex.encode()).hexdigest())
            entry.append(transform(etree.fromstring(to_mathml(tex).encode())).getroot())
    formula_path.write_bytes(etree.tostring(formulas, encoding='UTF-8', xml_declaration=True))
formulas = etree.parse(str(formula_path)).getroot()
doc = Document()
section = doc.sections[0]
section.page_height, section.page_width = Inches(11), Inches(8.5)
section.top_margin, section.bottom_margin = Inches(.79), Inches(.72)
section.left_margin, section.right_margin = Inches(.95), Inches(.95)
section.footer_distance = Inches(.32)
normal = doc.styles['Normal']
normal.font.name = 'Cambria'
normal.font.size = Pt(11.4)
normal.font.color.rgb = RGBColor.from_string('19242C')
normal.paragraph_format.space_after = Pt(7)
normal.paragraph_format.line_spacing = 1.12
for which, size in [('Title',25), ('Heading 1',18), ('Heading 2',14)]:
    style = doc.styles[which]
    style.font.name = 'Cambria'
    style.font.size = Pt(size)
    style.font.bold = True
    style.font.color.rgb = RGBColor.from_string('152F3D')
    style.paragraph_format.space_before = Pt(0 if which != 'Heading 2' else 6)
    style.paragraph_format.space_after = Pt(9)
    style.paragraph_format.keep_with_next = True

def hyperlink(para, label, target):
    link = OxmlElement('w:hyperlink')
    link.set(qn('r:id'), para.part.relate_to(target, RT.HYPERLINK, is_external=True))
    run = OxmlElement('w:r')
    pr = OxmlElement('w:rPr')
    color = OxmlElement('w:color')
    color.set(qn('w:val'), '205E68')
    pr.append(color)
    run.append(pr)
    node = OxmlElement('w:t')
    node.text = label
    run.append(node)
    link.append(run)
    para._p.append(link)

def table(rows):
    ncols = len(rows[0])
    if any(len(row) != ncols for row in rows):
        raise ValueError('Inconsistent table row widths')
    tab = doc.add_table(rows=0, cols=ncols)
    tab.autofit = False
    widths = [3.20, 1.14, 1.12, 1.14] if ncols == 4 else [6.60 / ncols] * ncols
    for c,w in zip(tab.columns,widths):
        c.width= Inches(w)
    for idx,values in enumerate(rows):
        for c,val,w in zip(tab.add_row().cells, values, widths):
            c.width = Inches(w)
            cellp = c.paragraphs[0]
            cellp.paragraph_format.space_before = Pt(4)
            cellp.paragraph_format.space_after = Pt(4)
            r = cellp.add_run(val)
            r.font.name='Calibri'
            r.font.size=Pt(9.5)
            r.bold= idx == 0
            fill = OxmlElement('w:shd')
            fill.set(qn('w:fill'), 'DBE6E8' if idx==0 else ('F2F5F5' if idx%2 else 'FFFFFF'))
            c._tc.get_or_add_tcPr().append(fill)

foot = section.footer.paragraphs[0]
foot.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r = foot.add_run('AOP 478  /  ')
r.font.size = Pt(9)
r.font.color.rgb = RGBColor.from_string('526571')
field = OxmlElement('w:fldSimple')
field.set(qn('w:instr'), 'PAGE')
foot._p.append(field)
def equation(latex, number):
    entry = formulas[number - 1]
    if entry.get('sha256') != sha256(latex.encode()).hexdigest():
        raise ValueError(f'Equation {number} changed. Regenerate equations.xml using --mathml-stylesheet.')
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_after = Pt(8)
    para._p.append(entry[0])
    para.add_run(f'     ({number})').font.size = Pt(10)

doc.core_properties.title = 'Decomposing adverse outcome pathways into questions a virtual cell can answer'
doc.core_properties.subject = 'Exposure responses in human lens epithelium and the limits of causal inference'
doc.core_properties.author = ''
doc.core_properties.comments = ''
rows = None
number = 0
for line in source.read_text(encoding='utf8').splitlines():
    if not line: continue
    if line == '@end':
        table(rows)
        rows = None
    elif rows is not None: rows.append(line.split('|'))
    elif line.startswith('@table '): rows = [line[7:].split('|')]
    elif line.startswith('@eq '):
        number += 1
        equation(line[4:], number)
    elif line == '---': doc.add_page_break()
    elif line.startswith('# '): doc.add_heading(line[2:], level=0)
    elif line.startswith('## '): doc.add_heading(line[3:], level=1)
    elif line in {'Research question','Abstract','References and data'}: doc.add_heading(line,level=2)
    elif line.startswith('@image '):
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True
        para.paragraph_format.space_after = Pt(2)
        para.add_run().add_picture(str(root / line[7:]), width=Inches(6.18))
    elif line.startswith('@caption '):
        para = doc.add_paragraph()
        para.paragraph_format.space_after = Pt(10)
        r = para.add_run(line[9:])
        r.font.name='Calibri'
        r.font.size=Pt(9.5)
    elif line.startswith('@ref '):
        label,url=line[5:].rsplit('|',1)
        para=doc.add_paragraph()
        para.paragraph_format.space_after=Pt(4)
        para.paragraph_format.line_spacing = 1.0
        hyperlink(para,label,url)
    else: doc.add_paragraph(line)
doc.save(root/'AOP_Virtual_Cell.docx')

