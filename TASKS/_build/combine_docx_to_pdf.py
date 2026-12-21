#!/usr/bin/env python3
"""Combine the 12 DL Lab Task .docx manuals into one A4 PDF.

No LibreOffice/pandoc on this box: read each .docx with python-docx, emit
print-styled A4 HTML (images pulled from the package), then print with
headless Brave.  Usage:  python3 combine_docx_to_pdf.py <tasks_dir> <out.pdf>
"""
import html
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

TASKS = Path(sys.argv[1])
OUT_PDF = Path(sys.argv[2])
ASSETS = TASKS / "_build" / "pdf_assets"
ASSETS.mkdir(parents=True, exist_ok=True)
HTML_PATH = TASKS / "_build" / "combined_manuals.html"

W = qn


def run_html(run):
    txt = run.text or ""
    # line breaks inside a run
    parts = []
    for child in run._r:
        if child.tag == W("w:t"):
            parts.append(html.escape(child.text or ""))
        elif child.tag == W("w:br"):
            parts.append("<br/>")
        elif child.tag == W("w:tab"):
            parts.append("&emsp;")
    s = "".join(parts) if parts else html.escape(txt)
    if not s:
        return ""
    name = (run.font.name or "")
    size = run.font.size.pt if run.font.size else 11
    if "Consolas" in name or "Courier" in name:
        return f'<code>{s}</code>'
    if run.bold:
        s = f"<strong>{s}</strong>"
    if run.italic:
        s = f"<em>{s}</em>"
    return s


def para_images(p, tag_prefix):
    """Extract embedded pictures; return list of asset filenames."""
    out = []
    blips = p._p.findall(".//" + W("a:blip"))
    for i, blip in enumerate(blips):
        rid = blip.get(W("r:embed"))
        if not rid:
            continue
        part = p.part.related_parts[rid]
        ext = part.content_type.split("/")[-1].replace("jpeg", "jpg")
        fn = f"{tag_prefix}_{i}.{ext}"
        (ASSETS / fn).write_bytes(part.blob)
        out.append(fn)
    return out


def has_page_break(p):
    for br in p._p.findall(".//" + W("w:br")):
        if br.get(W("w:type")) == "page":
            return True
    return False


def para_html(p, tag_prefix):
    imgs = para_images(p, tag_prefix)
    if imgs:
        return "".join(f'<div class="fig"><img src="pdf_assets/{fn}" alt=""/></div>' for fn in imgs)
    if has_page_break(p):
        return '<div class="pagebreak"></div>'
    runs = [r for r in p.runs if (r.text or "").strip() or r._r.findall(W("w:br"))]
    if not runs:
        return ""
    sizes = [r.font.size.pt if r.font.size else 11 for r in runs]
    names = [r.font.name or "" for r in runs]
    align = p.alignment
    center = align is not None and int(align) == 1
    big = max(sizes)
    all_mono = all(("Consolas" in n or "Courier" in n) for n in names)
    bordered = p._p.find(W("w:pPr") + "/" + W("w:pBdr")) is not None if p._p.find(W("w:pPr")) is not None else False
    inner = "".join(run_html(r) for r in runs)
    if all_mono:
        return f"<pre>{inner}</pre>"
    if p.style is not None and p.style.name.startswith("List Bullet"):
        return f'<p class="bullet">&bull;&nbsp; {inner}</p>'
    if bordered:
        return f"<h1>{inner}</h1>"
    if center and big >= 18:
        return f'<div class="cover-big">{inner}</div>'
    if center and big >= 13:
        return f'<div class="cover-med">{inner}</div>'
    if center and big >= 11:
        return f'<div class="cover-small">{inner}</div>'
    if center and big <= 9.5:
        return f'<div class="caption">{inner}</div>'
    if len(runs) == 1 and runs[0].bold and big >= 12:
        return f"<h2>{inner}</h2>"
    if big <= 10 and all(r.italic for r in runs):
        return f'<p class="note">{inner}</p>'
    return f"<p>{inner}</p>"


def table_html(t):
    rows = []
    for i, row in enumerate(t.rows):
        cells = []
        for c in row.cells:
            inner = "".join(
                "".join(run_html(r) for r in p.runs) or html.escape(p.text)
                for p in c.paragraphs
            )
            cells.append(f"<{'th' if i == 0 else 'td'}>{inner}</{'th' if i == 0 else 'td'}>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return "<table>" + "".join(rows) + "</table>"


sections = []
img_count = 0
for n in range(1, 13):
    dx = TASKS / f"LabTask{n:02d}" / f"Fall-23-BSCS-466_LabTask{n:02d}.docx"
    doc = Document(str(dx))
    body = []
    k = 0
    for item in doc.iter_inner_content():
        if isinstance(item, Paragraph):
            frag = para_html(item, f"t{n:02d}_{k}")
            k += 1
            if frag:
                body.append(frag)
                img_count += frag.count("<img ")
        elif isinstance(item, Table):
            body.append(table_html(item))
    sections.append(f'<section class="task" id="task{n:02d}">' + "\n".join(body) + "</section>")

CSS = """
@page { size: A4; margin: 18mm 18mm 16mm 18mm; }
* { box-sizing: border-box; }
body { font: 11pt/1.35 "Times New Roman", Times, serif; color: #000; margin: 0; }
section.task { page-break-before: always; }
section.task:first-of-type { page-break-before: auto; }
.pagebreak { page-break-after: always; height: 0; }
h1 { font-size: 14pt; font-weight: bold; margin: 12pt 0 4pt; padding-bottom: 2pt;
     border-bottom: 0.6pt solid #666; page-break-after: avoid; }
h2 { font-size: 12pt; font-weight: bold; margin: 8pt 0 4pt; page-break-after: avoid; }
p { margin: 0 0 4pt; text-align: justify; }
p.note { font-size: 10pt; font-style: italic; }
p.bullet { margin: 0 0 2pt 14pt; text-indent: -10pt; text-align: left; }
code { font: 9pt "Courier New", monospace; }
pre { font: 8pt/1.25 "Courier New", monospace; white-space: pre-wrap; word-break: break-word;
      border: 0.6pt solid #999; background: #F4F4F4; padding: 5pt 6pt; margin: 2pt 0 6pt;
      page-break-inside: avoid; }
table { border-collapse: collapse; width: 100%; margin: 2pt 0 6pt; font-size: 8.6pt;
        page-break-inside: auto; }
th, td { border: 0.5pt solid #444; padding: 2.5pt 4pt; vertical-align: top; text-align: left;
         word-wrap: break-word; }
th { background: #D9D9D9; font-weight: bold; }
tr { page-break-inside: avoid; }
.fig { text-align: center; margin: 4pt 0 2pt; page-break-inside: avoid; }
.fig img { max-width: 165mm; height: auto; }
.caption { font-size: 9pt; font-style: italic; text-align: center; color: #404040;
           margin: 0 0 8pt; page-break-before: avoid; }
.cover-big { font-size: 20pt; font-weight: bold; text-align: center; margin: 6pt 0; }
.cover-med { font-size: 13pt; text-align: center; margin: 4pt 0; }
.cover-small { font-size: 12pt; font-style: italic; text-align: center; margin: 4pt 0 16pt; }
ul { margin: 0 0 4pt 16pt; padding: 0; }
li { margin: 0 0 2pt; }
"""

html_doc = (
    '<!DOCTYPE html><html><head><meta charset="utf-8"><style>' + CSS + "</style></head><body>"
    + "\n".join(sections)
    + "</body></html>"
)
HTML_PATH.write_text(html_doc)
print(f"HTML written: {HTML_PATH} ({len(html_doc)//1024} KB), images extracted: {img_count}")

cmd = ["/usr/bin/brave", "--headless", "--disable-gpu", "--no-sandbox",
       "--no-pdf-header-footer", f"--print-to-pdf={OUT_PDF}", "file://" + str(HTML_PATH)]
r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
print("brave rc:", r.returncode)
print((r.stderr or "")[-600:])
print("PDF:", OUT_PDF, OUT_PDF.stat().st_size // 1024, "KB")
