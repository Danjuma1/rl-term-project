"""Build the paper (PDF via reportlab, DOCX via python-docx) from tables/ and figures/. Usage: python scripts/build_paper.py"""
import os, re, sys
from common import ROOT
import paper_content as C
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, FrameBreak,
                                KeepTogether, NextPageTemplate, PageBreak, Flowable)
from reportlab.graphics import renderPDF
from svglib.svglib import svg2rlg

FD = "/System/Library/Fonts/Supplemental/"
for n, f in [("TNR", "Times New Roman.ttf"), ("TNR-B", "Times New Roman Bold.ttf"), ("TNR-I", "Times New Roman Italic.ttf"), ("TNR-BI", "Times New Roman Bold Italic.ttf")]:
    pdfmetrics.registerFont(TTFont(n, FD + f))
pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNR-B", italic="TNR-I", boldItalic="TNR-BI")

W, H = A4; LM = RM = 0.62 * inch; TM = 0.75 * inch; BM = 0.8 * inch; GAP = 0.25 * inch
CW = (W - LM - RM - GAP) / 2
body = ParagraphStyle("body", fontName="TNR", fontSize=10, leading=12.7, alignment=TA_JUSTIFY, firstLineIndent=10, spaceAfter=4)
h1 = ParagraphStyle("h1", fontName="TNR", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=7, spaceAfter=3)
h2 = ParagraphStyle("h2", fontName="TNR-I", fontSize=10, leading=12, spaceBefore=4, spaceAfter=2)
cap = ParagraphStyle("cap", fontName="TNR", fontSize=8, leading=9.3, alignment=TA_JUSTIFY, spaceAfter=5)
tcap = ParagraphStyle("tcap", fontName="TNR", fontSize=8, leading=9.3, alignment=TA_CENTER, spaceBefore=3, spaceAfter=2)
ref = ParagraphStyle("ref", fontName="TNR", fontSize=8, leading=9.2, alignment=TA_LEFT, leftIndent=16, firstLineIndent=-16, spaceAfter=1.5)
absst = ParagraphStyle("abs", fontName="TNR-B", fontSize=9, leading=10.3, alignment=TA_JUSTIFY, spaceAfter=3)
titst = ParagraphStyle("tit", fontName="TNR", fontSize=17, leading=20, alignment=TA_CENTER, spaceAfter=5)
aut = ParagraphStyle("aut", fontName="TNR", fontSize=10, leading=12, alignment=TA_CENTER)

class Fig(Flowable):
    def __init__(self, svg, width):
        super().__init__(); d = svg2rlg(svg); s = width / d.width; d.scale(s, s); d.width *= s; d.height *= s
        self.d = d; self.width, self.height = d.width, d.height
    def wrap(self, aw, ah): return self.width, self.height
    def draw(self): renderPDF.draw(self.d, self.canv, 0, 0)

def mk_table(b):
    st = ParagraphStyle("t", fontName="TNR", fontSize=b["fs"], leading=b["fs"] + 1.3)
    sth = ParagraphStyle("th", parent=st, fontName="TNR-B")
    data = [[Paragraph(c, sth) for c in b["head"]]] + [[Paragraph(str(c), st) for c in r] for r in b["rows"]]
    t = Table(data, colWidths=[CW * w for w in b["cw"]], repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black), ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                           ("TOPPADDING", (0, 0), (-1, -1), 0.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 0.8), ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    return t

def footer(canv, doc):
    canv.setFont("TNR", 8); canv.drawCentredString(W / 2, 0.45 * inch, str(doc.page))

def build_pdf(B, out):
    doc = BaseDocTemplate(out, pagesize=A4, leftMargin=LM, rightMargin=RM, topMargin=TM, bottomMargin=BM, title=C.TITLE, author="")
    top_h = 1.55 * inch; colh = H - TM - BM
    fr = lambda x, y, w, h, i: Frame(x, y, w, h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id=i)
    first = PageTemplate("first", [fr(LM, H - TM - top_h, W - LM - RM, top_h, "t"), fr(LM, BM, CW, colh - top_h, "l1"), fr(LM + CW + GAP, BM, CW, colh - top_h, "r1")], onPage=footer)
    later = PageTemplate("later", [fr(LM, BM, CW, colh, "l"), fr(LM + CW + GAP, BM, CW, colh, "r")], onPage=footer)
    doc.addPageTemplates([first, later])
    S = [Paragraph(C.TITLE, titst), Paragraph(C.AUTHOR, aut), FrameBreak(), NextPageTemplate("later")]
    S += [Paragraph("<i>Abstract</i>—" + C.ABSTRACT, absst), Paragraph("<i>Index Terms</i>—" + C.KEYWORDS, ParagraphStyle("k", parent=absst, fontName="TNR-B", fontSize=8.5)), Spacer(1, 3)]
    for b in B:
        t = b["t"]
        if t == "h1": S.append(Paragraph(b["x"].upper() if False else b["x"], h1))
        elif t == "h1u": S.append(Paragraph(b["x"], h1))
        elif t == "h2": S.append(Paragraph(b["x"], h2))
        elif t == "p": S.append(Paragraph(b["x"], body))
        elif t == "fig":
            S.append(KeepTogether([Fig(os.path.join(ROOT, "figures", b["path"] + ".svg"), CW), Spacer(1, 2), Paragraph(b["cap"], cap)]))
        elif t == "alg":
            al = ParagraphStyle("al", fontName="TNR", fontSize=8.5, leading=10)
            lines = ["<b>Algorithm 1.</b> Tabular TD control with fixed step budget",
                     "1: Q(s,a) ← 0 for all s,a; s ← reset(seed)",
                     "2: choose a ~ π<sub>ε</sub>(·|s)",
                     "3: <b>for</b> t = 1,…,N (N = 50,000) <b>do</b>",
                     "4: &nbsp;&nbsp;(r, s′, terminated, truncated) ← env.step(a); choose a′ ~ π<sub>ε</sub>(·|s′)",
                     "5: &nbsp;&nbsp;y ← r if terminated, else r + γ·u(s′,a′)   [u = max Q | Q(s′,a′) | Σπ<sub>ε</sub>Q]",
                     "6: &nbsp;&nbsp;Q(s,a) ← Q(s,a) + α (y − Q(s,a))",
                     "7: &nbsp;&nbsp;<b>if</b> t mod 500 = 0 <b>then</b> greedy episode on a separate env (no learning)",
                     "8: &nbsp;&nbsp;(s,a) ← reset and π<sub>ε</sub> if episode ended, else (s′,a′)"]
            tb = Table([[Paragraph(l, al)] for l in lines], colWidths=[CW])
            tb.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.black), ("TOPPADDING", (0, 0), (-1, -1), 0.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 0.6)]))
            S.append(KeepTogether([tb, Spacer(1, 6)]))
        elif t == "table": S.append(KeepTogether([Paragraph(b["cap"], tcap), mk_table(b), Spacer(1, 5)]))
        elif t == "refs":
            S.append(Paragraph("References", h1))
            for i, (r, url) in enumerate(C.ordered_refs(), 1):
                link = f" [Online]. Available: <a href=\"{url}\" color=\"#1a4f9c\">{url}</a>" if url else ""
                S.append(Paragraph(f"[{i}] {r}{link}", ref))
    doc.build(S)

# ------------------------------------------------------------------ DOCX
def build_docx(B, out):
    from docx import Document
    from docx.shared import Pt, Inches, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.section import WD_SECTION
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    d = Document(); sec = d.sections[0]; sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Inches(0.62); sec.top_margin = Inches(0.75); sec.bottom_margin = Inches(0.8)
    st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10); st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    tok = re.compile(r"<(/?)(b|i|sub|super|font[^>]*|a[^>]*|a)>")
    def runs(par, text, size=None, bold=False):
        text = text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
        state = dict(b=bold, i=False, sub=False, sup=False); pos = 0
        for m in tok.finditer(text):
            seg = text[pos:m.start()]
            if seg: add(par, seg, state, size)
            close, tag = m.group(1) == "/", m.group(2)
            if tag in ("b", "i"): state[tag] = not close
            elif tag == "sub": state["sub"] = not close
            elif tag == "super": state["sup"] = not close
            pos = m.end()
        if text[pos:]: add(par, text[pos:], state, size)
    def add(par, seg, state, size):
        r = par.add_run(seg); r.bold = state["b"]; r.italic = state["i"]; r.font.subscript = state["sub"]; r.font.superscript = state["sup"]
        if size: r.font.size = Pt(size)
    def para(text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, bold=False, indent=True, after=2):
        p = d.add_paragraph(); p.alignment = align; pf = p.paragraph_format; pf.space_after = Pt(after); pf.space_before = Pt(0)
        if indent: pf.first_line_indent = Pt(10)
        runs(p, text, size, bold); return p
    para(C.TITLE, WD_ALIGN_PARAGRAPH.CENTER, 17, indent=False, after=5); para(C.AUTHOR, WD_ALIGN_PARAGRAPH.CENTER, 10, indent=False, after=6)
    s2 = d.add_section(WD_SECTION.CONTINUOUS); cols = OxmlElement("w:cols"); cols.set(qn("w:num"), "2"); cols.set(qn("w:space"), "360"); s2._sectPr.append(cols)
    para("<i>Abstract</i>—" + C.ABSTRACT, size=9, bold=True, indent=False); para("<i>Index Terms</i>—" + C.KEYWORDS, size=8.5, bold=True, indent=False)
    def hyperlink(par, url, size):
        """Clickable external hyperlink run (python-docx has no high-level API for this)."""
        rid = par.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
        h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), rid)
        r = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
        for tag, val in (("w:color", "1A4F9C"), ("w:u", "single"), ("w:sz", str(int(size * 2)))):
            e = OxmlElement(tag); e.set(qn("w:val"), val); rpr.append(e)
        t = OxmlElement("w:t"); t.text = url; r.append(rpr); r.append(t); h.append(r); par._p.append(h)
    def table(b):
        c = d.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; runs(c, b["cap"], 8); c.paragraph_format.space_after = Pt(1)
        t = d.add_table(rows=1, cols=len(b["head"])); t.style = "Table Grid"
        for i, h in enumerate(b["head"]):
            t.rows[0].cells[i].text = ""; runs(t.rows[0].cells[i].paragraphs[0], h, b["fs"] + 0.5, True)
        for r in b["rows"]:
            cells = t.add_row().cells
            for i, v in enumerate(r): cells[i].text = ""; runs(cells[i].paragraphs[0], str(v), b["fs"] + 0.5)
        for row in t.rows:
            for ce in row.cells:
                for pp in ce.paragraphs: pp.paragraph_format.space_after = Pt(0)
    for b in B:
        t = b["t"]
        if t in ("h1", "h1u"): p = para(b["x"], WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=3); p.paragraph_format.space_before = Pt(7)
        elif t == "h2": p = para("<i>" + b["x"] + "</i>", WD_ALIGN_PARAGRAPH.LEFT, indent=False)
        elif t == "p": para(b["x"])
        elif t == "fig":
            p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(os.path.join(ROOT, "figures", b["path"] + ".png"), width=Inches(3.45))
            para(b["cap"], size=8, indent=False, after=5)
        elif t == "table": table(b)
        elif t == "refs":
            p = para("References", WD_ALIGN_PARAGRAPH.CENTER, indent=False); p.paragraph_format.space_before = Pt(7)
            for i, (r, url) in enumerate(C.ordered_refs(), 1):
                q = para(f"[{i}] {r}" + (" [Online]. Available: " if url else ""), size=8, indent=False, after=1.5)
                q.paragraph_format.left_indent = Pt(16); q.paragraph_format.first_line_indent = Pt(-16)
                if url: hyperlink(q, url, 8)
    d.save(out)

if __name__ == "__main__":
    B = C.blocks(); os.makedirs(os.path.join(ROOT, "paper"), exist_ok=True)
    build_pdf(B, os.path.join(ROOT, "paper", "paper.pdf")); build_docx(B, os.path.join(ROOT, "paper", "paper.docx")); print("built paper/paper.pdf and paper/paper.docx")
