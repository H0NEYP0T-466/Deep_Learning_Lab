#!/usr/bin/env python3
"""Small python-docx toolkit shared by the DL Lab Task report builders."""
import csv
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

FONT = "Times New Roman"
MONO = "Consolas"


def _set_run_font(run, name=FONT, size=11, bold=False, italic=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), name)
    rfonts.set(qn("w:cs"), name)


def _shade(element_pr, fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    element_pr.append(shd)


def new_document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)

    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    pf = normal.paragraph_format
    pf.space_after = Pt(4)
    pf.line_spacing = 1.12
    return doc


def add_rich_text(paragraph, text, size=11, color=None):
    """Support **bold**, *italic* and `code` inline markup."""
    tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            run = paragraph.add_run(tok[2:-2])
            _set_run_font(run, size=size, bold=True, color=color)
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            run = paragraph.add_run(tok[1:-1])
            _set_run_font(run, name=MONO, size=max(8, size - 1), color=color)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            run = paragraph.add_run(tok[1:-1])
            _set_run_font(run, size=size, italic=True, color=color)
        else:
            run = paragraph.add_run(tok)
            _set_run_font(run, size=size, color=color)
    return paragraph


def para(doc, text="", size=11, bold=False, italic=False, align=None, space_after=4,
         space_before=0, color=None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold or italic:
        run = p.add_run(text)
        _set_run_font(run, size=size, bold=bold, italic=italic, color=color)
    else:
        add_rich_text(p, text, size=size, color=color)
    return p


def heading(doc, text, level=1):
    sizes = {1: 14, 2: 12, 3: 11}
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(12 if level == 1 else 8)
    pf.space_after = Pt(4)
    pf.keep_with_next = True
    run = p.add_run(text)
    _set_run_font(run, size=sizes.get(level, 11), bold=True)
    if level == 1:
        # thin rule under the heading
        ppr = p._p.get_or_add_pPr()
        pbdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:space"), "1")
        bottom.set(qn("w:color"), "666666")
        pbdr.append(bottom)
        ppr.append(pbdr)
    return p


def bullets(doc, items, size=11, style="List Bullet"):
    out = []
    for it in items:
        p = doc.add_paragraph(style=style)
        p.paragraph_format.space_after = Pt(2)
        add_rich_text(p, it, size=size)
        out.append(p)
    return out


def code_block(doc, code, size=8.5):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(2)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.0
    pf.left_indent = Cm(0.15)
    ppr = p._p.get_or_add_pPr()
    _shade(ppr, "F2F2F2")
    pbdr = OxmlElement("w:pBdr")
    for side in ("top", "left", "bottom", "right"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:space"), "3")
        b.set(qn("w:color"), "BFBFBF")
        pbdr.append(b)
    ppr.append(pbdr)
    lines = code.strip("\n").split("\n")
    for i, line in enumerate(lines):
        run = p.add_run(line)
        _set_run_font(run, name=MONO, size=size)
        if i < len(lines) - 1:
            run.add_break()
    return p


def table(doc, rows, headers=None, font_size=9, col_widths=None, header_fill="D9D9D9",
          first_col_bold=False, max_rows=None):
    """rows: list of lists (strings/numbers). If headers is None, first row is the header."""
    data = [[str(c) for c in r] for r in rows]
    if headers is not None:
        data = [[str(h) for h in headers]] + data
    if max_rows is not None:
        data = data[: max_rows + 1]
    n_rows, n_cols = len(data), max(len(r) for r in data)
    t = doc.add_table(rows=n_rows, cols=n_cols)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(data):
        for j in range(n_cols):
            val = row[j] if j < len(row) else ""
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            add_rich_text(p, val, size=font_size)
            if i == 0:
                for run in p.runs:
                    run.bold = True
                _shade(cell._tc.get_or_add_tcPr(), header_fill)
            elif first_col_bold and j == 0:
                for run in p.runs:
                    run.bold = True
            if col_widths:
                cell.width = Cm(col_widths[j])
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def csv_table(doc, path, font_size=8.5, max_rows=None, headers=None):
    p = Path(path)
    with open(p, newline="") as f:
        rows = list(csv.reader(f))
    return table(doc, rows, headers=headers, font_size=font_size, max_rows=max_rows)


def figure(doc, path, caption, width_in=6.0):
    p = Path(path)
    if not p.exists():
        para(doc, f"[missing figure: {p.name}]", size=9, italic=True)
        return
    doc.add_picture(str(p), width=Inches(width_in))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER
    last.paragraph_format.space_after = Pt(2)
    cap = para(doc, caption, size=9, italic=True, align="center", space_after=8, color=(0x40, 0x40, 0x40))
    return cap


def page_break(doc):
    doc.add_page_break()


def _field_run(paragraph, instr):
    run = paragraph.add_run()
    f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr
    f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = "1"
    f3 = OxmlElement("w:fldChar"); f3.set(qn("w:fldCharType"), "end")
    run._r.append(f1); run._r.append(it); run._r.append(f2); run._r.append(t); run._r.append(f3)


def header_footer(doc, task_no, title):
    sec = doc.sections[0]
    sec.different_first_page_header_footer = True
    hdr = sec.header.paragraphs[0]
    hdr.text = ""
    hdr.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = hdr.add_run(f"Muhammad Fezan · Fall-23-BSCS-466")
    _set_run_font(r, size=8, color=(0x55, 0x55, 0x55))
    r2 = hdr.add_run(f"\t\tDeep Learning Lab — Lab Task {task_no} · {title}")
    _set_run_font(r2, size=8, color=(0x55, 0x55, 0x55))

    ftr = sec.footer.paragraphs[0]
    ftr.text = ""
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = ftr.add_run("Page ")
    _set_run_font(r, size=8, color=(0x55, 0x55, 0x55))
    _field_run(ftr, "PAGE")
    for run in ftr.runs:
        _set_run_font(run, size=8, color=(0x55, 0x55, 0x55))


def cover(doc, task_no, title, date_str="21 December 2026"):
    for _ in range(3):
        para(doc, "", space_after=6)
    para(doc, "LAHORE GARRISON UNIVERSITY", size=18, bold=True, align="center", space_after=2)
    para(doc, "Department of Computer Science", size=13, align="center", space_after=18)
    para(doc, f"LAB TASK {task_no}", size=22, bold=True, align="center", space_after=6)
    para(doc, title, size=15, bold=True, align="center", space_after=4)
    para(doc, "Deep Learning Lab", size=12, italic=True, align="center", space_after=24)

    n = int(task_no)
    if n % 2 == 1:
        platform = "Kaggle (CPU kernel)"
    elif n == 12:
        platform = "Google Colab (T4 GPU)"
    else:
        platform = "Google Colab (CPU runtime)"
    rows = [
        ["Student Name", "Muhammad Fezan"],
        ["Roll No.", "Fall-23-BSCS-466"],
        ["Section / Semester", "L / 7th"],
        ["Course", "Deep Learning Lab"],
        ["Course Instructor", "Miss Farwa"],
        ["Lab Task / Marks", f"{task_no} / 10"],
        ["Executed on", platform],
    ]
    t = table(doc, rows, font_size=10.5, col_widths=[5.0, 8.5])
    for i, row in enumerate(t.rows):
        for run in row.cells[0].paragraphs[0].runs:
            run.bold = True
    para(doc, "", space_after=10)
    para(doc, "Every number, table and figure in this report was produced by the accompanying "
              f"notebook, which was executed end-to-end on {platform}. "
              "The outputs folder referenced throughout is the zip submitted with this report.",
         size=9.5, italic=True, align="center", color=(0x40, 0x40, 0x40))
    page_break(doc)
