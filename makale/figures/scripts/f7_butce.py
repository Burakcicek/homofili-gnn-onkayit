# -*- coding: utf-8 -*-
"""F7 — Bütçe/tur: "en iyi geçerli ρ_val" (geçerli en iyi öngörücü; hiçbir kart TUT almadı → rakip) ile tur başına adaylar.

Makinece okunur bütçe dosyası yok (software_manifest Ü3-1) → bu betik sayıları KAYNAK METİNDEN regex ile okur ve
satırı/ifadeyi doğrular (bulamazsa durur):
  <DW>/gunluk/deney-gunlugu.md  satır 11–19 (tur tablosu: tur ↔ hipotez), satır 86–91 (bütçe sayacı)
  <DW>/sonuclar/karar.md        satır 7 (K5 ≈ 0.17 sa)
ρ_val ve kararlar: karar_duman.json (Tur 0 rakip), karar_H0x.json (Aile-D), ablasyon_H02.json (Aile-K).
Çıktı: figures/data/f7_butce.dat, figures/data/f7_aday.dat, figures/f7_butce.tex, evidence/derived/f7_butce.json
"""
import re

from ortak import *  # noqa: F403

GUN = DW / "gunluk" / "deney-gunlugu.md"
KAR = SON / "karar.md"
gs = GUN.read_text(encoding="utf-8").splitlines()
ks = KAR.read_text(encoding="utf-8").splitlines()


def bul(satirlar, desen, aralik):
    for i in range(aralik[0] - 1, min(aralik[1], len(satirlar))):
        m = re.search(desen, satirlar[i])
        if m:
            return float(m.group(1).replace(",", ".")), i + 1
    raise SystemExit(f"desen bulunamadı: {desen} {aralik}")


h_k3, s_k3 = bul(gs, r"K3 \+ K3\.5 ≈ ([\d.]+) sa", (86, 91))
h_t1, s_t1 = bul(gs, r"K4 Tur 1 ≈ ([\d.]+) sa", (86, 91))
h_t2, s_t2 = bul(gs, r"K4 Tur 2 ≈ ([\d.]+) sa", (86, 91))
h_k4top, s_k4top = bul(gs, r"→ \*\*≈ ([\d.]+) sa\*\*", (86, 91))
h_top, s_top = bul(gs, r"toplam ≈ ([\d.]+) / 24 sa", (86, 91))
h_k5, s_k5 = bul(ks, r"toplam ≈ ([\d.]+) sa", (7, 7))
tur_sayisi, s_tur = bul(gs, r"Tur sayısı / üst sınır: \*\*(\d+) / 8\*\*", (86, 91))

# tur tablosu: tur numarası ↔ hipotez
tur_hip = {}
for i in range(10, 19):
    m = re.match(r"\|\s*(\d+)\s*\|[^|]*\|\s*([^|]+?)\s*\|", gs[i])
    if m:
        tur = int(m.group(1))
        h = m.group(2)
        for ad in re.findall(r"H0\d(?: ablasyon)?", h):
            tur_hip.setdefault(tur, []).append((ad, i + 1))
assert [a for a, _ in tur_hip[1]] == ["H01", "H02", "H03"], tur_hip
assert [a for a, _ in tur_hip[2]][:3] == ["H04", "H05", "H02 ablasyon"], tur_hip

duman = oku_json(SON / "karar_duman.json")["karsilastirma"]["rho"]["yeni"]
adaylar = []
for tur, lst in tur_hip.items():
    for ad, satir in lst:
        if ad in ("H01", "H02", "H03", "H04"):
            k = oku_json(SON / f"karar_{ad}.json")
            assert k["karar"] == "ÖLDÜR"
            adaylar.append(dict(tur=tur, ad=ad, aile="D", rho=k["rho"], rho_rakip=k["rho_rakip"], karar=k["karar"], gunluk_satir=satir))
        elif ad == "H02 ablasyon":
            A2 = oku_json(SON / "ablasyon_H02.json")
            for kk, et in (("i_birlestirme", "i"), ("ii_normalizasyon", "ii")):
                adaylar.append(dict(tur=tur, ad=et, aile="K", rho=A2[kk]["rho"], rho_rakip=A2[kk]["rho_rakip"], karar="karar yok", gunluk_satir=satir))
for a in adaylar:
    assert abs(a["rho_rakip"] - duman) < 1e-12  # rakip her turda aynı (TUT yok → en iyi geçerli değişmedi)

kum = {0: h_k3, 1: h_k3 + h_t1, 2: h_k4top}
B = pd.DataFrame({"tur": [-0.35, 0, 1, 2, 2.35], "rho_gecerli": [duman] * 5})
yaz_dat(B, "f7_butce.dat", [rel(SON / "karar_duman.json"), rel(SON / "karar_H01.json")],
        "F7 en iyi gecerli rho_val (TUT yok; tum turlarda train CPM-KR)")
X = {"H01": -0.09, "H02": -0.09, "H03": -0.09, "H04": -0.09, "i": 0.09, "ii": 0.09}
C = pd.DataFrame([dict(x=a["tur"] + X[a["ad"]], tur=a["tur"], ad=a["ad"], fam=0 if a["aile"] == "D" else 1, rho=a["rho"]) for a in adaylar])
yaz_dat(C, "f7_aday.dat", [rel(GUN), rel(SON / "karar_H01.json"), rel(SON / "karar_H02.json"), rel(SON / "karar_H03.json"),
                           rel(SON / "karar_H04.json"), rel(SON / "ablasyon_H02.json")],
        "F7 tur basina adaylar; fam 0 = Aile-D (on-kayitli), 1 = Aile-K (kesif)")
enD = C[C.fam == 0].sort_values("rho").groupby("tur").tail(1).sort_values("tur")
yaz_dat(enD[["x", "tur", "ad", "rho"]], "f7_enD.dat", [rel(SON / "karar_H02.json"), rel(SON / "karar_H04.json")],
        "F7 tur basina en iyi Aile-D adayi")

turet_kaydi_yaz("f7_butce.json", dict(
    saat=dict(K3_K35=[h_k3, f"gunluk satır {s_k3}"], tur1=[h_t1, f"gunluk satır {s_t1}"], tur2=[h_t2, f"gunluk satır {s_t2}"],
              K4_sonu_toplam=[h_k4top, f"gunluk satır {s_k4top}"], K5=[h_k5, f"karar.md satır {s_k5}"],
              genel_toplam=[h_top, f"gunluk satır {s_top}"], tur1_sonu_kumulatif_turetilmis=h_k3 + h_t1),
    tur_sayisi=[tur_sayisi, f"gunluk satır {s_tur}"], rho_gecerli=duman, adaylar=adaylar,
    en_iyi_D=enD[["tur", "ad", "rho"]].to_dict(orient="records"),
    kaynak=[rel(GUN), rel(KAR), rel(SON / "karar_duman.json")]))

ETIKET = {"H01": "H01", "H02": "H02", "H03": "H03", "H04": "H04", "i": r"$[X\|AX]$", "ii": r"$D^{-1}AX$"}
YON = {"H01": ("north west", "3pt,-3pt"), "H02": ("east", "-3pt,0pt"), "H03": ("east", "-3pt,0pt"), "H04": ("east", "-3pt,0pt"),
       "i": ("east", "-3pt,0pt"), "ii": ("south east", "-2pt,2pt")}
notlar = "\n".join(
    f"    \\node[anchor={YON[a]['ad'] if False else YON[r.ad][0]}, font=\\small, fill=white, inner sep=1pt, shift={{({YON[r.ad][1]})}}] "
    f"at (axis cs:{r.x:.3f},{r.rho:.6f}) {{{ETIKET[r.ad]}}};" for a, r in [(None, r) for r in C.itertuples()])
xtl = ",".join("{" + f"Round {t}\\\\cum. {kum[t]:.1f} h" + "}" for t in (0, 1, 2))

tex = rf"""% Üretici: figures/scripts/f7_butce.py (elle düzenlemeyin; veriyi yeniden üretin)
% ev: E-BUT-*, E-RKP-train-h_kr-val-rho, E-D-H0x-val-rho, E-K-i-val-rho, E-K-ii-val-rho
\providecommand{{\figdatadir}}{{figures/data}}
\begin{{figure}}[!htbp]
\centering
\definecolor{{aileD}}{{HTML}}{{0072B2}}
\definecolor{{aileK}}{{HTML}}{{E69F00}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tikzpicture}}
\begin{{axis}}[
  width=12.4cm, height=6.6cm, xmin=-0.35, xmax=2.35, ymin=0, ymax=1, clip=false,
  xtick={{0,1,2}}, xticklabels={{{xtl}}}, x tick label style={{align=center}},
  tick label style={{font=\small}}, label style={{font=\small}},
  ylabel={{Spearman $\rho$ with $\Delta^{{*}}{{}}_{{\mathrm{{val}}}}$}}, ymajorgrids, grid style={{gray!20}},
  legend style={{font=\small, draw=none, at={{(0.5,-0.25)}}, anchor=north, legend columns=2, column sep=0.4cm}},
  legend cell align=left]
  \addplot[black, line width=1.8pt, const plot] table[x=tur, y=rho_gecerli] {{\figdatadir/f7_butce.dat}};
  \addlegendentry{{best valid predictor (rival train CPM-KR; no card kept)}}
  \addplot[only marks, mark=square*, mark size=2.4pt, black, restrict x to domain=-0.1:0.1, forget plot] table[x=tur, y=rho_gecerli] {{\figdatadir/f7_butce.dat}};
  \node[anchor=south, font=\small, fill=white, inner sep=1pt, shift={{(0pt,4pt)}}] at (axis cs:0,{duman:.6f}) {{rival train CPM-KR}};
  \addplot[aileD, dashed, line width=1.2pt, mark=none] table[x=x, y=rho] {{\figdatadir/f7_enD.dat}};
  \addlegendentry{{best D candidate per round (killed)}}
  \addplot[only marks, mark=*, mark size=2.3pt, color=aileD, restrict expr to domain={{\thisrow{{fam}}}}{{-0.5:0.5}}, unbounded coords=discard]
    table[x=x, y=rho] {{\figdatadir/f7_aday.dat}};
  \addlegendentry{{D candidate}}
  \addplot[only marks, mark=diamond*, mark size=2.8pt, color=aileK!85!black, restrict expr to domain={{\thisrow{{fam}}}}{{0.5:1.5}}, unbounded coords=discard]
    table[x=x, y=rho] {{\figdatadir/f7_aday.dat}};
  \addlegendentry{{K candidate (exploratory)}}
{notlar}
\end{{axis}}
\end{{tikzpicture}}}}
\caption{{Bütçe ve sonuç. Siyah basamak: her tur sonunda geçerli en iyi öngörücü; hiçbir kart TUT almadığından her turda rakip
train CPM-KR ($\rho_{{\mathrm{{val}}}}={f2(duman)}$). Noktalar: sınanan adaylar (D/K = Aile-D/K, killed = ÖLDÜR, Round = Tur);
eksende kümülatif saat (K5 hariç).}}
\label{{fig:f7-butce}}
\end{{figure}}
"""
yaz_tex("f7_butce.tex", tex)
print("saat", h_k3, h_t1, h_t2, h_k4top, h_k5, h_top, "tur", tur_sayisi)
print(C.round(3).to_string())
