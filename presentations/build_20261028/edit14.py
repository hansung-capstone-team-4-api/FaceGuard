"""v1.3 -> v1.4: 10/28 generalization + eye-area candidates, consistency fixes. Input: v14_struct.pptx (slides already duplicated)."""
import copy, os, re, sys
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

IMG = sys.argv[1]  # docs/team_documents/20261028/images
src, out = sys.argv[2], sys.argv[3]
p = Presentation(src)
S = p.slides
NAVY, TEAL, ORANGE, GRAY = RGBColor(0x20, 0x34, 0x44), RGBColor(0x15, 0x60, 0x82), RGBColor(0xF2, 0x8A, 0x32), RGBColor(0xB8, 0xC2, 0xCB)


def sh(slide, name):
    return next(s for s in slide.shapes if s.name == name)


def set_lines(tf, lines):
    """Replace text keeping the first run's formatting of each paragraph."""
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


def text(slide, name, *lines):
    set_lines(sh(slide, name).text_frame, lines)


def delete(slide, *names):
    for n in names:
        e = sh(slide, n)._element
        e.getparent().remove(e)


def move(shape, x, y, w=None, h=None):
    shape.left, shape.top = Inches(x), Inches(y)
    if w is not None:
        shape.width = Inches(w)
    if h is not None:
        shape.height = Inches(h)


_next_id = [1000]


def clone(slide, name, x, y, w, h, new_name):
    e = copy.deepcopy(sh(slide, name)._element)
    _next_id[0] += 1
    e.xpath('./*[1]/p:cNvPr')[0].set('id', str(_next_id[0]))
    e.xpath('./*[1]/p:cNvPr')[0].set('name', new_name)
    slide.shapes._spTree.append(e)
    s = slide.shapes[-1]
    move(s, x, y, w, h)
    return s


def picture(slide, path, x, y, w, h, alt):
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    pic._element.xpath('./p:nvPicPr/p:cNvPr')[0].set('descr', alt)
    return pic


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


# --- 2. 한눈에 보기: headline number = unseen faces
s = S[1]
text(s, 'Text 18', '92.5%')
text(s, 'Text 19', '처음 보는 200명 보호율', '화질은 거의 같음')
notes(s, '네 가지입니다. 기능 6개 명세, 4명의 역할 분담, 실제로 도는 앱, 그리고 보호 노이즈 최종안입니다. '
         '화질은 원본과 거의 같은데, 조정에 쓰지 않은 공개 얼굴 200명 중 92.5%가 보호됐습니다.')

# --- 6. 보호 효과: bridge to the next slide
s = S[5]
notes(s, s.notes_slide.notes_text_frame.text + ' 이 설정이 처음 보는 얼굴과 다른 조건에서도 통하는지는 다음 장에서 보여드리겠습니다.')

# --- 7 (new). 일반화 확인
s = S[6]
text(s, 'Text 0', '보호 효과 — 처음 보는 얼굴에서도')
text(s, 'Text 2', '최종안 그대로, 처음 보는 얼굴·재압축·다른 합성 모델에서도 보호가 남는다')
delete(s, 'Image 0', 'Image 1', 'Image 2', 'Image 3', 'Text 6', 'Text 7', 'Text 9', 'Text 11', 'Shape 8', 'Shape 10')
text(s, 'Text 13', '200장 모두')
text(s, 'Text 14', '화질 거의 같음 · 최대 0.018')
text(s, 'Text 16', '0.72 → 0.25')
text(s, 'Text 17', 'InstantID 합성 · 원래 인물 닮은 정도')
text(s, 'Text 19', '1장 약 2분')
text(s, 'Text 20', 'GPU 없는 PC · GPU면 13~20초')
text(s, 'Text 21', '보호율: 원본 합성이 원래 인물로 인식되는 얼굴 중 보호 뒤 인식 안 되는 비율(SFace 0.363) · 공개 얼굴은 학습에 안 쓴 FFHQ')
cats = ['조정에 쓴 40명', '처음 보는 200명', 'SNS 재압축 40명', 'InstantID 30명', 'CPU 계산 40명']
vals = [95, 92.5, 92.5, 87, 82]
labels = ['95%\n83~99', '92.5%\n88~95', '92.5%\n80~97', '87%\n70~95', '82%\n67~91']
cd = CategoryChartData()
cd.categories = cats
cd.add_series('보호율', vals)
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.94), Inches(1.90), Inches(7.90), Inches(3.45), cd)
ch = gf.chart
ch.has_legend = False
ch.has_title = True
ch.chart_title.text_frame.text = '보호율 (%) · 강도 약 · 아래 숫자는 95% 신뢰구간'
f = ch.chart_title.text_frame.paragraphs[0].runs[0].font
f.size, f.bold, f.name, f.color.rgb = Pt(13), False, 'Malgun Gothic', NAVY
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 0, 115
va.visible = False
va.has_major_gridlines = False
ca = ch.category_axis
ca.tick_labels.font.size, ca.tick_labels.font.name, ca.tick_labels.font.color.rgb = Pt(12), 'Malgun Gothic', NAVY
ca.format.line.color.rgb = RGBColor(0x88, 0x88, 0x88)
plot = ch.plots[0]
plot.gap_width = 60
ser = plot.series[0]
for i, pt in enumerate(ser.points):
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = GRAY if i == 0 else TEAL
    dl = pt.data_label
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    tf = dl.text_frame
    big, small = labels[i].split('\n')
    tf.text = big
    r = tf.paragraphs[0].runs[0]
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(14), True, 'Malgun Gothic', NAVY
    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = small
    r2.font.size, r2.font.name, r2.font.color.rgb = Pt(11), 'Malgun Gothic', RGBColor(0x65, 0x71, 0x7C)
gf.name = 'Chart generalization'
from lxml import etree
cs = ch._chartSpace
cs.find('{http://schemas.openxmlformats.org/drawingml/2006/chart}chart').addnext(etree.fromstring(
    '<c:spPr xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
    '<a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>'))
for i, (box, t, sub) in enumerate([('Shape 12', 'Text 13', 'Text 14'), ('Shape 15', 'Text 16', 'Text 17'), ('Shape 18', 'Text 19', 'Text 20')]):
    for n, dx, dw in [(box, 0, 0), (t, 0.18, -0.36), (sub, 0.18, -0.36)]:
        g = sh(s, n)
        move(g, 9.10 + dx, g.top / 914400, 3.30 + dw)
notes(s, '10/27 최종안을 조정에 쓰지 않은 얼굴과 조건에서 다시 확인했습니다. 처음 보는 공개 얼굴 200명 중 92.5%, '
         'SNS처럼 줄이고 한 번 더 압축해도 92.5%, 다른 딥페이크 모델인 InstantID에서도 87%가 보호됐습니다. '
         'InstantID는 최적화에 쓰지 않은 인식 모델을 쓰는데도 원래 인물과 닮은 정도가 0.72에서 0.25로 떨어졌습니다. '
         'GPU 없는 PC에서는 1장에 약 2분이고 보호율은 82%입니다. 인식기 1종 기준 측정값이고, 실제 사진 여러 장과 사람 평가는 아직입니다.')

# --- 8 (new). 눈 주변 후보
s = S[7]
text(s, 'Text 0', '눈 주변 음영 — 후보 비교')
text(s, 'Text 2', '눈·눈썹 주변 노이즈를 줄이면 덜 보이지만 보호율이 내려간다')
delete(s, 'Image 0', 'Image 1', 'Image 2', 'Image 3', 'Text 9', 'Text 11', 'Shape 8')
W, H = 3.30, 3.30 * 398 / 720
X = [0.94, 4.49]
Y = [1.98, 1.98 + H + 0.48]
grid = [('eye_orig.jpg', '원본 게시본'), ('eye_final.jpg', '최종안'),
        ('eye_cand1.jpg', '후보 ① 눈 절반 + 엄격'), ('eye_cand3.jpg', '후보 ③ 눈 30% + 격자 48')]
for k, (fn, cap) in enumerate(grid):
    x, y = X[k % 2], Y[k // 2]
    picture(s, os.path.join(IMG, fn), x, y, W, H, f'팀원 사진 눈 주변 — {cap}')
    if k == 2:
        move(sh(s, 'Shape 10'), x - 0.03, y - 0.03, W + 0.06, H + 0.06)
        frame = sh(s, 'Shape 10')._element
        frame.getparent().remove(frame)
        s.shapes._spTree.append(frame)  # keep the orange frame above the picture
    c = clone(s, 'Text 6', x - 0.1, y + H + 0.04, W + 0.2, 0.34, f'Caption {k}')
    set_lines(c.text_frame, [cap])
    if k == 2:
        for r in c.text_frame.paragraphs[0].runs:
            r.font.color.rgb = RGBColor(0xE2, 0x70, 0x1F)
delete(s, 'Text 6', 'Text 7')
CX, CW = 8.10, 4.30
cards = [('Shape 12', 'Text 13', 'Text 14', '최종안 보호율 95%', ['눈 주변 평균 0.028 · 최대 0.052', '얼굴 전체 0.016 · 팀 사진 합성 0.12']),
         ('Shape 15', 'Text 16', 'Text 17', '① 보호율 82%', ['눈 주변 평균 0.019 · 최대 0.029', '얼굴 전체 0.014 · 팀 사진 합성 0.29']),
         ('Shape 18', 'Text 19', 'Text 20', '③ 보호율 85%', ['눈 주변 평균 0.019 · 최대 0.027', '얼굴 전체 0.017 · 팀 사진 합성 0.30'])]
for i, (box, t, sub, title, subs) in enumerate(cards):
    y = 1.98 + i * 1.32
    move(sh(s, box), CX, y, CW, 1.17)
    move(sh(s, t), CX + 0.18, y + 0.07, CW - 0.36, 0.48)
    move(sh(s, sub), CX + 0.18, y + 0.55, CW - 0.36, 0.56)
    text(s, t, title)
    text(s, sub, *subs)
move(sh(s, 'Text 21'), CX, 1.98 + 3 * 1.32 + 0.05, CW, 0.62)
text(s, 'Text 21', '보호율·화질: 공개 얼굴 40명', '합성: 팀 사진, 0.363 미만이면 보호', '작성자 추천: ① (가장 덜 보임)')
notes(s, '최종안은 눈과 눈썹 주변에 주름 같은 음영이 얼굴 전체보다 크게 남습니다. 그래서 눈 주변 노이즈를 줄인 후보를 만들었습니다. '
         '후보 ①은 가장 나쁜 사진의 눈 주변 차이가 0.052에서 0.029로 거의 절반이 되지만, 보호율이 95%에서 82%로 내려갑니다. '
         '후보 ③은 보호율 85%로 비슷하지만 얼굴 전체 변화가 조금 커집니다. 팀원들이 사진을 보고 하나를 고를 예정이고, '
         '화질과 효과 중 무엇을 우선할지 의견을 듣고 싶습니다.')

# --- 14 (was 12). 결정하고 싶은 것
s = S[13]
text(s, 'Text 11', '제안: FFHQ 군집 중심 6명 중 사진마다 가장 먼 1명 (실존 인물 아님)')
text(s, 'Text 23', '제안: 원본 사본은 PC에만 · 생성기는 첫 실행 때 받기')
notes(s, '특히 D4 중간 점검 방식과 D8 가상 인물에 대해 의견을 듣고 싶습니다. 가상 인물은 처음에 평균 얼굴 한 명을 제안했는데, '
         '후보 6명 중 그 사진에서 가장 먼 사람을 고르게 하자 같은 화질에서 보호율이 69%에서 77%로 올랐습니다. 이 방식으로 정해도 될지 여쭙고 싶습니다.')

# --- 15 (was 13). 다음 2주: eval line
s = S[14]
para = sh(s, 'Text 7').text_frame.paragraphs[1]
assert para.runs[0].text.startswith('평가'), para.runs[0].text
para.runs[1].text = ' 눈 주변 후보 고르기 · 동의 사진 세트 · 사람 평가 문항 · 생성형 편집 모델 확인'
for r in para.runs[2:]:
    r._r.getparent().remove(r._r)

# --- 16 (was 14). 부록 규칙: default strength is 약
s = S[15]
for g in s.shapes:
    if g.has_table:
        for row in g.table.rows:
            for c in row.cells:
                if c.text == '약 · 보통(기본) · 강':
                    set_lines(c.text_frame, ['약(기본) · 보통 · 강'])

# --- 20 (new). 부록 눈 주변 시험 기록
s = S[19]
text(s, 'Text 0', '부록 · 눈 주변 시험 기록')
text(s, 'Text 2', '최종안에서 눈·눈썹 노이즈를 줄인 설정 · 공개 얼굴 40명 · 강도 약 · SFace 0.363')
text(s, 'Text 4', '세 후보 모두 저장 실패 0장 · 눈 주변은 눈·눈썹 띠만 잘라 잰 LPIPS · 평가 자료: docs/team_documents/20261028')
tbl = next(g for g in s.shapes if g.has_table).table
rows = [['설정', '40명 보호율 (95% 구간)', '얼굴 전체 평균 / 최대', '눈 주변 평균 / 최대'],
        ['최종안', '95% (83~99)', '0.016 / 0.018', '0.028 / 0.052'],
        ['A. 눈 절반', '87% (73~94)', '0.016 / 0.019', '0.022 / 0.035'],
        ['B. 눈 30%', '69% (54~81)', '0.016 / 0.018', '0.017 / 0.025'],
        ['C. 전체 목표 엄격 (0.008)', '92% (80~97)', '0.014 / 0.016', '0.024 / 0.045'],
        ['① 눈 절반 + 엄격 (A+C) ← 추천', '82% (67~91)', '0.014 / 0.016', '0.019 / 0.029'],
        ['② 눈 30% + 엄격 (B+C)', '56% (41~71)', '0.014 / 0.016', '0.015 / 0.023'],
        ['③ 눈 30% + 격자 48', '85% (70~93)', '0.017 / 0.020', '0.019 / 0.027']]
tr = tbl._tbl.tr_lst
tr[-1].getparent().remove(tr[-1])  # 9 rows -> 8
for col, wd in zip(tbl.columns, [4.06, 2.60, 2.40, 2.40]):
    col.width = Inches(wd)
for r, vals_ in zip(tbl.rows, rows):
    for c, v in zip(r.cells, vals_):
        set_lines(c.text_frame, [v])
notes(s, '눈 주변 시험 전체 기록입니다. A·B는 눈 주변만 줄인 것, C는 전체 화질 목표를 엄격하게 한 것, ①②는 둘을 합친 것, ③은 줄인 보호를 격자로 되찾으려 한 것입니다.')

# --- page numbers, stale alt text
for i, s in enumerate(S, 1):
    for g in s.shapes:
        if g.name == 'Text 3' and re.fullmatch(r'\d\d', g.text_frame.text):
            set_lines(g.text_frame, [f'{i:02d}'])
        if g.shape_type == 13:
            c = g._element.xpath('./p:nvPicPr/p:cNvPr')[0]
            if '/tmp/' in (c.get('descr') or ''):
                c.set('descr', os.path.basename(c.get('descr')))
p.save(out)
print('saved', out, len(S))
