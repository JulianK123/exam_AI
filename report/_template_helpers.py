d = docx.Document(TEMPLATE)
body = d.element.body
els = list(body.iterchildren())


def set_text(p_el, text):
    p = docx.text.paragraph.Paragraph(p_el, d._body)
    runs = p.runs
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
    if runs:
        runs[0].text = text
    else:
        p.add_run(text)


# title page (elements 1..9)
set_text(els[1], "VILNIUS GEDIMINAS TECHNICAL UNIVERSITY")
set_text(els[2], "Faculty of Electronics")
set_text(els[3], "Department of Computer Science and Communications Technologies")
set_text(els[4], DOC_TITLE)
set_text(els[5], "Intelligent Systems")
set_text(els[6], DOC_TYPE)
set_text(els[7], "Author: Julian Kruk, KTfmu-26")
set_text(els[8], "Lecturer: Prof Dr Artūras Serackis")
set_text(els[9], "VILNIUS 2026")
docx.text.paragraph.Paragraph(els[9], d._body).paragraph_format.space_before = Pt(105)  # 2-line title

# remove Erasmus-only declaration (elements 10..24)
for el in els[10:26]:
    body.remove(el)

# list headings: drop "(Should be automatically created)"
for p in d.paragraphs:
    if p.style.name == "10_List" and "(Should" in p.text:
        set_text(p._p, p.text.split("(")[0].strip())

# body: keep INTRODUCTION heading (88) and section break paragraph (101)
intro_anchor = els[101]
final_sect = els[-1]
for el in els[89:101] + els[102:-1]:
    body.remove(el)

# Word refreshes TOC / list of figures / list of tables when the file is opened
settings = d.settings.element
uf_el = OxmlElement("w:updateFields"); uf_el.set(qn("w:val"), "true")
settings.append(uf_el)
for sname, lvl in (("11_Title 1", 0), ("12_Subtitle 2", 1), ("13_Subsubtitle 3", 2)):
    pPr = d.styles[sname].element.get_or_add_pPr()
    for e in pPr.findall(qn("w:outlineLvl")):
        pPr.remove(e)
    ol = OxmlElement("w:outlineLvl"); ol.set(qn("w:val"), str(lvl)); pPr.append(ol)
for sname in ("09_Table of contents", "10_List"):  # keep list headings out of the TOC
    pPr = d.styles[sname].element.pPr
    for e in pPr.findall(qn("w:outlineLvl")):
        pPr.remove(e)
for it in body.iter(qn("w:instrText")):
    if it.text and it.text.strip().startswith("TOC") and "11_Title" in it.text:
        it.text = r' TOC \o "1-3" \h \z \u '


anchor = intro_anchor  # content is inserted before this element


def _ins(el):
    anchor.addprevious(el)


def P(text, style="14_Main text"):
    p = d.add_paragraph(style=style)
    # **bold** and `code` markup
    for part in re.split(r"(\*\*.+?\*\*|`.+?`)", text):
        if not part:
            continue
        if part.startswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            r = p.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(10)
        else:
            p.add_run(part)
    _ins(p._p)
    return p


def CODE(lines):
    for ln in lines.split("\n"):
        p = d.add_paragraph(style="Normal")
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Cm(0.5)
        r = p.add_run(ln if ln else " "); r.font.name = "Consolas"; r.font.size = Pt(8.5)
        _ins(p._p)


def PASTE(n, what):
    """Highlighted placeholder where the student pastes a screenshot."""
    p = d.add_paragraph(style="20_Place of figure")
    r = p.add_run(f"[ PASTE SCREENSHOT No. {n} HERE ]")
    r.bold = True; r.font.color.rgb = RGBColor(0xC0, 0, 0); r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    _ins(p._p)
    p = d.add_paragraph(style="20_Place of figure")
    r = p.add_run(f"It must show: {what} (delete these two yellow lines after pasting)")
    r.italic = True; r.font.size = Pt(9); r.font.color.rgb = RGBColor(0xC0, 0, 0)
    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    _ins(p._p)


FIG = [0]
TAB = [0]


def FIGURE(path=None, title="", source="Source: designed by author", paste=None, width=16.5):
    if path:
        p = d.add_paragraph(style="20_Place of figure")
        p.add_run().add_picture(path, width=Cm(width))
        _ins(p._p)
    else:
        PASTE(*paste)
    FIG[0] += 1
    P(f"Fig. {FIG[0]}. {title}", "18_Figure title")
    P(source, "19_Figure source")
    return FIG[0]


def TABLE(title, rows, widths, source="Source: designed by author", font=9):
    TAB[0] += 1
    P(f"Table {TAB[0]}. {title}", "15_Table title").paragraph_format.keep_with_next = True
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    tblPr = t._tbl.tblPr
    for tag in ("w:tblStyle",):
        e = tblPr.find(qn(tag))
        if e is not None:
            tblPr.remove(e)
    tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(sum(widths))); tw.set(qn("w:type"), "dxa")
    old = tblPr.find(qn("w:tblW"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(tw)
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "auto")
        b.append(e)
    tblPr.append(b)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    grid = t._tbl.tblGrid
    for gc, wv in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(wv))
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.width = docx.shared.Twips(widths[j])
            p = c.paragraphs[0]
            p.style = d.styles["16_Table head" if i == 0 else "17_Table text"]
            for k, line in enumerate(str(val).split("\n")):
                if k:
                    p = c.add_paragraph(style="17_Table text")
                for part in re.split(r"(\*\*.+?\*\*)", line):
                    if part.startswith("**"):
                        r = p.add_run(part[2:-2]); r.bold = True
                    elif part:
                        r = p.add_run(part)
                    else:
                        continue
                    r.font.size = Pt(font)
    for i, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        if i < len(t.rows) - 1:
            for c in row.cells:
                for pp in c.paragraphs:
                    pp.paragraph_format.keep_with_next = True
    _ins(t._tbl)
    P(source, "17_Table source")
    return TAB[0]


def EQ(formula, n):
    """Numbered equation line in the template's equation style: formula<TAB>(n)."""
    p = d.add_paragraph(style="21_Equation")
    r = p.add_run("	" + formula + "	(" + str(n) + ")")
    r.font.name = "Cambria Math"
    _ins(p._p)


def H1(t):
    P(t, "11_Title 1")


def H2(t):
    P(t, "12_Subtitle 2")


def NUM(items, style="26_Text numbered"):
    for it in items:
        P(it, style)


def NUM_MANUAL(items):
    for i, it in enumerate(items, 1):
        P(f"{i}. " + it)


def BULLETS(items):
    for it in items:
        P("–  " + it)

