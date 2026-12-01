# -*- coding: utf-8 -*-
"""Figür üreticileri için ortak yardımcılar (kanit-cikarici, Faz 2).

Kural: veri YALNIZ deney workspace'inin gerçek çıktılarından okunur (<DW>/sonuclar/**, <DW>/gunluk/**).
Deney workspace'ine hiçbir şey yazılmaz (bytecode dahil: sys.dont_write_bytecode).
Çalıştırma: <DW>\\env\\.venv\\Scripts\\python.exe figures\\scripts\\<ad>.py
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WS = Path(__file__).resolve().parents[2]
KOK = WS.parents[1]
DW = KOK / "deney_workspace" / "7-6-homofili"
SON = DW / "sonuclar"
HA = SON / "hata-analizi"
FIG = WS / "figures"
DAT = FIG / "data"
DAT.mkdir(parents=True, exist_ok=True)

# Graf ailesi paleti (Okabe–Ito + işaretçi şekli; renk tek başına anlam taşımaz)
AILE_STIL = {
    "platonov-yeni":     ("0072B2", "*", "o"),
    "platonov-filtered": ("56B4E9", "*", "square"),
    "planetoid":         ("D55E00", "*", "triangle"),
    "webkb":             ("CC79A7", "*", "diamond"),
    "actor":             ("000000", "*", "star"),
    "amazon-copurchase": ("E69F00", "*", "otimes"),
    "coauthor":          ("009E73", "*", "pentagon"),
    "wikics":            ("7F7F7F", "*", "+"),
}
AILE_SIRA = list(AILE_STIL)


def rel(p: Path) -> str:
    """Deney workspace'ine göreli yol (kanıt kaydı için)."""
    try:
        return "<DW>/" + p.resolve().relative_to(DW.resolve()).as_posix()
    except ValueError:
        return "<WS>/" + p.resolve().relative_to(WS.resolve()).as_posix()


def oku_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def karar_modulu():
    """<DW>/varyantlar/_analiz/karar.py'yi salt-okuma için içe aktarır (k5_abl_i_denetim.py ile aynı yükleyiciler)."""
    yol = str(DW / "varyantlar" / "_analiz")
    if yol not in sys.path:
        sys.path.insert(0, yol)
    import karar as K  # noqa: E402
    return K


def graf_vektorleri():
    """k5_abl_i_denetim.py main() ile birebir aynı vektörler: y = Δ*_val, z = train h_KR (S_g ort.), öngörücüler."""
    K = karar_modulu()
    G = pd.read_csv(K.HA / "delta_graf.csv").set_index("graf")
    gl = list(G.index)

    def ong(dosya, olcu):
        O = pd.read_csv(SON / dosya, dtype={"split": str})
        return O[(O.olcu == olcu) & (O.split == "ort")].set_index("graf").deger.astype(float).reindex(gl).values

    _, Mtr, _ = K.rakip_yukle(K.S_G_PLAN)
    V = pd.DataFrame({
        "aile": [K.AILE[g] for g in gl],
        "y": G.d_best_val.values.astype(float),
        "y_test": G.d_best_test.values.astype(float),
        "rakip": Mtr["h_kr"].reindex(gl).values.astype(float),
        "H01": ong("ongorucu_H01.csv", "H01_dkr"),
        "H02": ong("ongorucu_H02.csv", "H02_dkr"),
        "H03": ong("ongorucu_H03.csv", "H03"),
        "H04": ong("ongorucu_H04.csv", "H04"),
        "i": ong("ongorucu_H02abl.csv", "H02abl_i_dkr"),
        "ii": ong("ongorucu_H02abl.csv", "H02abl_ii_dkr"),
    }, index=gl)
    V.index.name = "graf"
    return K, V


def yaz_dat(df: pd.DataFrame, ad: str, kaynak: list[str], aciklama: str) -> Path:
    """pgfplots için boşlukla ayrılmış .dat; başlıkta kaynak dosyalar yorum satırı olarak."""
    p = DAT / ad
    satirlar = [f"# {aciklama}", "# kaynak: " + "; ".join(kaynak),
                "# uretici: " + rel(Path(sys.argv[0]).resolve())]
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(satirlar) + "\n")
        df.to_csv(fh, sep=" ", index=False, float_format="%.10g", na_rep="nan")
    return p


def f2(x: float) -> str:
    """İki ondalık; eksi işareti LaTeX math için."""
    s = f"{x:.2f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def yaz_tex(ad: str, govde: str) -> Path:
    p = FIG / ad
    p.write_text(govde, encoding="utf-8", newline="\n")
    return p


def turet_kaydi_yaz(ad: str, kayit: dict) -> Path:
    """Türetilmiş hesapların makinece okunur özeti (build_evidence.py okur)."""
    d = WS / "evidence" / "derived"
    d.mkdir(parents=True, exist_ok=True)
    p = d / ad
    p.write_text(json.dumps(kayit, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return p


__all__ = ["WS", "DW", "SON", "HA", "FIG", "DAT", "AILE_STIL", "AILE_SIRA", "rel", "oku_json", "karar_modulu",
           "graf_vektorleri", "yaz_dat", "f2", "yaz_tex", "turet_kaydi_yaz", "np", "pd"]
