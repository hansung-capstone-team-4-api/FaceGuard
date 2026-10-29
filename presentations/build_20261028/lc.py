"""Drawing helpers matching the team's Lemon Cloud decks (Malgun Gothic, navy/teal/orange)."""
import copy

from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

C = {k: RGBColor.from_string(v) for k, v in dict(
    navy='203444', teal='156082', orange='F28A32', orange_t='E2701F', gray='65717C', light='F2F5F7',
    border='DDE3E8', hl='FFF3E7', white='FFFFFF', red='C0392B', red_bg='FDECEA', green='3E8E4A').items()}
A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
KEEP = {'Text 0', 'Shape 1', 'Text 2', 'Text 3'}  # title, accent, subtitle, page number

NODE = {  # legend of the v1.0 flowchart (slide 2)
    'term': (MSO_SHAPE.FLOWCHART_TERMINATOR, 'F2F5F7', '65717C', 'navy'),
    'proc': (MSO_SHAPE.FLOWCHART_PROCESS, 'FFFFFF', '203444', 'navy'),
    'input': (MSO_SHAPE.FLOWCHART_DATA, 'FFF3E7', 'F28A32', 'navy'),
    'dec': (MSO_SHAPE.FLOWCHART_DECISION, 'E8F2F5', '156082', 'navy'),
    'screen': (MSO_SHAPE.FLOWCHART_ALTERNATE_PROCESS, 'E9F3EA', '3E8E4A', 'navy'),
    'data': (MSO_SHAPE.FLOWCHART_MAGNETIC_DISK, 'EEF2F5', '65717C', 'gray'),
    'exc': (MSO_SHAPE.RECTANGLE, 'FDECEA', 'C0392B', 'red'),
    'note': (MSO_SHAPE.ROUNDED_RECTANGLE, 'F2F5F7', 'DDE3E8', 'navy'),
    'badge': (MSO_SHAPE.ROUNDED_RECTANGLE, 'FDECEA', 'C0392B', 'red'),
}


def font(run, size, bold=False, color='navy'):
    run.font.size, run.font.bold = Pt(size), bold
    run.font.color.rgb = C[color] if isinstance(color, str) else color
    rPr = run._r.get_or_add_rPr()
    for tag in ('a:latin', 'a:ea'):
        if rPr.find(qn(tag)) is None:
            rPr.append(parse_xml(f'<{tag} {A} typeface="Malgun Gothic"/>'))


def write(tf, lines, size=10, color='navy', align=PP_ALIGN.CENTER, bold_first=True, sub_size=None, anchor=MSO_ANCHOR.MIDDLE,
          margin=0.04, space=0):
    """lines: str or (text, size, bold, color) tuples. First line bold by default, the rest one size smaller."""
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if space:
            p.space_after = Pt(space)
        if isinstance(line, tuple):
            text, sz, b, col = line
        else:
            text, sz, b, col = line, size if i == 0 else (sub_size or size - 1), bold_first and i == 0, color
        r = p.add_run()
        r.text = text
        font(r, sz, b, col)


def node(slide, kind, x, y, w, h, lines, size=9.5, **kw):
    shape_t, fill, line, tcol = NODE[kind]
    s = slide.shapes.add_shape(shape_t, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = RGBColor.from_string(fill)
    s.line.color.rgb = RGBColor.from_string(line)
    s.line.width = Pt(1)
    s.shadow.inherit = False
    if kind in ('note', 'badge'):
        s.adjustments[0] = 0.08 if kind == 'note' else 0.5
    kw.setdefault('color', tcol)
    write(s.text_frame, [lines] if isinstance(lines, str) else lines, size=size, **kw)
    s.box = (x, y, w, h)
    return s


def L(n): x, y, w, h = n.box; return x, y + h / 2
def R(n): x, y, w, h = n.box; return x + w, y + h / 2
def T(n): x, y, w, h = n.box; return x + w / 2, y
def B(n): x, y, w, h = n.box; return x + w / 2, y + h


def seg(slide, p1, p2, arrow=False, dash=False, color='gray'):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(p1[0]), Inches(p1[1]), Inches(p2[0]), Inches(p2[1]))
    c.line.color.rgb = C[color]
    c.line.width = Pt(1)
    ln = c.line._get_or_add_ln()
    if dash:
        ln.append(parse_xml(f'<a:prstDash {A} val="dash"/>'))
    if arrow:
        ln.append(parse_xml(f'<a:tailEnd {A} type="triangle" w="med" len="med"/>'))
    return c


def path(slide, *pts, arrow=True, dash=False):
    for i in range(len(pts) - 1):
        seg(slide, pts[i], pts[i + 1], arrow=arrow and i == len(pts) - 2, dash=dash)


def tag(slide, x, y, text, w=0.3, color='teal', size=8.5, align=PP_ALIGN.LEFT):
    t = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.22))
    write(t.text_frame, [(text, size, True, color)], align=align, margin=0)
    return t


def text(slide, x, y, w, h, lines, size=10, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, **kw):
    t = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    write(t.text_frame, lines, size=size, align=align, anchor=anchor, **kw)
    return t


def clear(slide, keep=KEEP):
    for s in list(slide.shapes):
        if s.name not in keep:
            s._element.getparent().remove(s._element)


def set_lines(tf, lines):
    """Replace text, keeping each paragraph's first-run formatting."""
    ps = tf.paragraphs
    while len(ps) < len(lines):
        ps[-1]._p.addnext(copy.deepcopy(ps[-1]._p))
        ps = tf.paragraphs
    for p_, line in zip(ps, lines):
        runs = p_.runs
        runs[0].text = line
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
    for p_ in ps[len(lines):]:
        p_._p.getparent().remove(p_._p)


def sh(slide, name):
    return next(s for s in slide.shapes if s.name == name)


def header(slide, title, subtitle, page):
    set_lines(sh(slide, 'Text 0').text_frame, [title])
    if subtitle is None:  # no subtitle line: drop the text and its orange accent
        for n in ('Text 2', 'Shape 1'):
            e = sh(slide, n)._element
            e.getparent().remove(e)
    else:
        set_lines(sh(slide, 'Text 2').text_frame, [subtitle])
    set_lines(sh(slide, 'Text 3').text_frame, [f'{page:02d}'])


def footer_date(prs, old, new):
    """The footer line lives on the layouts, so the date is changed there."""
    for layout in prs.slide_layouts:
        for s in layout.shapes:
            if s.has_text_frame:
                for p_ in s.text_frame.paragraphs:
                    for r in p_.runs:
                        if old in r.text:
                            r.text = r.text.replace(old, new)


def _border(tcPr, color='DDE3E8'):
    for side in ('a:lnL', 'a:lnR', 'a:lnT', 'a:lnB'):
        old = tcPr.find(qn(side))
        if old is not None:
            tcPr.remove(old)
        tcPr.append(parse_xml(f'<{side} {A} w="9525"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill></{side}>'))


def table(slide, x, y, widths, rows, size=9.5, row_h=0.3, head_size=None, first_bold=True, highlight=(), center_cols=()):
    """Header row navy/white, first column light and bold, thin borders — same look as the meeting deck tables."""
    nr, nc = len(rows), len(widths)
    gf = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(widths)), Inches(row_h * nr))
    tbl = gf.table
    tbl.first_row = tbl.horz_banding = False
    for j, w in enumerate(widths):
        tbl.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            head = i == 0
            fill = 'navy' if head else ('hl' if i in highlight else ('light' if j == 0 and first_bold else 'white'))
            cell.fill.solid()
            cell.fill.fore_color.rgb = C[fill]
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            align = PP_ALIGN.CENTER if head or j in center_cols else PP_ALIGN.LEFT
            write(cell.text_frame, [(part, head_size or size, head or (j == 0 and first_bold), 'white' if head else 'navy')
                                    for part in val.split('\n')], align=align, margin=0.08)
            cell.text_frame.margin_top = cell.text_frame.margin_bottom = Inches(0.03)
            _border(cell._tc.get_or_add_tcPr())
    return tbl


def merge_down(tbl, col, start, end):
    """Merge rows start..end (inclusive) in one column, keeping the first cell's text."""
    if end > start:
        for i in range(start + 1, end + 1):
            tbl.cell(i, col).text_frame.text = ''
        tbl.cell(start, col).merge(tbl.cell(end, col))
