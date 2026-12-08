"""Builds the final examination report (Word, VILNIUS TECH template) from results/*.json and results/analysis/*.png.
Usage:  python report/build_report.py <commit-hash>
The PDF is exported from Word (report/export_pdf.ps1).
"""
import json
import os
import re
import subprocess
import sys

import docx
import numpy as np
import pandas as pd
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_COLOR_INDEX

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from src import config as C  # noqa: E402

TEMPLATE = os.path.join(os.path.dirname(ROOT), "Template_of_a_written_assignement_EN.docx")
OUT = os.path.join(HERE, "Final_Exam_Julian_Kruk_KTfmu26_Paderborn.docx")
A = os.path.join(ROOT, "results", "analysis")
R = json.load(open(os.path.join(A, "summary.json")))
TUN = json.load(open(os.path.join(ROOT, "results", "experiments", "tuning.json")))
EXTRA = R["extra"]
COMMIT = sys.argv[1] if len(sys.argv) > 1 else "UNKNOWN"
REPO_URL = os.environ.get("REPO_URL", "https://github.com/<your-account>/paderborn-bearing-diagnosis")
DOC_TITLE = "BEARING FAULT DIAGNOSIS UNDER OPERATING VARIATION WITH PADERBORN DATA: IMPLEMENTATION AND EVALUATION"
DOC_TYPE = "Final Examination Theoretical Assignment"

exec(open(os.path.join(HERE, "_template_helpers.py"), encoding="utf-8").read())

M = R["methods"]
MAIN = ["REF", "A", "B", "PROP"]
ALL = ["REF", "A", "B", "B*", "B+ORD", "B+RMS", "PROP", "PROP-N"]


def f3(x):
    return f"{x:.3f}"


def ms(m, key, setname="test"):
    v = M[m][setname][key]
    return f"{v[0]:.3f} ± {v[1]:.3f}"


def ci(m, setname="test"):
    lo, hi = R["bootstrap"][setname][m][:2]
    return f"[{lo:.3f}; {hi:.3f}]"


def dci(key, setname="test"):
    lo, hi, pos = R["bootstrap"][setname][key]
    return lo, hi, pos


exec(open(os.path.join(HERE, "report_text.py"), encoding="utf-8").read())
exec(open(os.path.join(HERE, "report_results.py"), encoding="utf-8").read())
exec(open(os.path.join(HERE, "report_tail.py"), encoding="utf-8").read())

# list appendix titles in the TOC (level 1) and drop the template's empty filler paragraphs after the TOC
_pPr = d.styles["25_Appendix title"].element.get_or_add_pPr()
for _e in _pPr.findall(qn("w:outlineLvl")):
    _pPr.remove(_e)
_ol = OxmlElement("w:outlineLvl"); _ol.set(qn("w:val"), "0"); _pPr.append(_ol)
_ps = d.paragraphs
_k = next(i for i, p in enumerate(_ps) if p.style.name == "10_List")  # LIST OF FIGURES
_j = _k - 1  # paragraph carrying the section break
for p in reversed(_ps[:_j]):
    if p.text.strip() or p._p.xpath(".//w:fldChar|.//w:drawing|.//w:br|.//w:sectPr") or p.style.name.startswith("toc"):
        break
    p._p.getparent().remove(p._p)
d.save(OUT)
print("saved", OUT, "| figures", FIG[0], "| tables", TAB[0])
