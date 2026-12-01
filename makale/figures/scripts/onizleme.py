# -*- coding: utf-8 -*-
"""Tek-float önizleme derleyicisi: figures/*.tex ve evidence/tables/*.tex dosyalarını Springer sn-jnl sınıfıyla,
her biri ayrı bir belgede tectonic ile derler; log'da Overfull \\hbox sayar; figürlerde pdf_denetim.py --onizleme koşar.

Kullanım: python figures/scripts/onizleme.py [ad ...]   (ad verilmezse hepsi)
pdf_denetim.py PyMuPDF ister → sistem python'u (py -3 / python) ile çağrılır.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
KOK = WS.parents[1]
SINIF = KOK / "sn-article-template" / "sn-jnl.cls"
DENETIM = KOK / ".claude" / "skills" / "makale-uret" / "scripts" / "pdf_denetim.py"
ON = WS / "figures" / "_onizleme"
ON.mkdir(parents=True, exist_ok=True)
shutil.copy2(SINIF, ON / "sn-jnl.cls")

ONSOZ = r"""\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}
\usepackage{amsmath,amssymb}
\usepackage{iftex}
\ifXeTeX\usepackage{fontspec}\else\usepackage[T1]{fontenc}\fi
\usepackage{xcolor}
\usepackage{booktabs,tabularx,array,multirow}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots,statistics,fillbetween}
\usetikzlibrary{arrows.meta,calc,plotmarks}
\definecolor{iyiRenk}{RGB}{0,84,159}
\definecolor{kotuRenk}{RGB}{178,24,43}
\newcommand{\iyi}[1]{\textcolor{iyiRenk}{\textbf{#1}}}
\newcommand{\kotu}[1]{\textcolor{kotuRenk}{\textit{#1}}}
\newcolumntype{Y}{>{\centering\arraybackslash}X}
\newcommand{\figdatadir}{../data}
\begin{document}
"""


def derle(kaynak: Path, ad: str, figur: bool) -> dict:
    rel = Path("..") / kaynak.relative_to(WS / "figures") if figur else Path("..") / ".." / kaynak.relative_to(WS)
    tex = ONSOZ + f"\\input{{{rel.as_posix()}}}\n\\end{{document}}\n"
    (ON / f"{ad}.tex").write_text(tex, encoding="utf-8", newline="\n")
    r = subprocess.run(["tectonic", "--keep-logs", f"{ad}.tex"], cwd=ON, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    log = (ON / f"{ad}.log").read_text(encoding="utf-8", errors="replace") if (ON / f"{ad}.log").exists() else ""
    sonuc = dict(ad=ad, rc=r.returncode, overfull_h=len(re.findall(r"Overfull \\hbox", log)),
                 overfull_v=len(re.findall(r"Overfull \\vbox", log)), hata=[l for l in log.splitlines() if l.startswith("!")][:3])
    if r.returncode != 0:
        sonuc["stderr"] = r.stderr[-1500:]
    if r.returncode == 0:  # hakem tur 1: tablolar da metin-çakışma denetiminden geçer
        py = shutil.which("python") or "python"
        d = subprocess.run([py, str(DENETIM), "--ws", str(WS), "--pdf", f"figures/_onizleme/{ad}.pdf", "--onizleme"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        sonuc["pdf_denetim_rc"] = d.returncode
        sonuc["pdf_denetim"] = d.stdout.strip().splitlines()[-3:]
    return sonuc


def main():
    istek = set(sys.argv[1:])
    isler = [(p, p.stem, True) for p in sorted((WS / "figures").glob("f*.tex"))]
    # Birleştirilmiş tabloların boş taslakları (ör. T7b → T3) derlenmez: içlerinde float yok.
    isler += [(p, "tab_" + p.stem, False) for p in sorted((WS / "evidence" / "tables").glob("*.tex"))
              if "\\begin{table" in p.read_text(encoding="utf-8")]
    rc = 0
    for p, ad, fig in isler:
        if istek and ad not in istek and p.stem not in istek:
            continue
        s = derle(p, ad, fig)
        print(s)
        if s["rc"] != 0 or s["overfull_h"] or s.get("pdf_denetim_rc", 0) == 2:
            rc = 2
    return rc


if __name__ == "__main__":
    sys.exit(main())
