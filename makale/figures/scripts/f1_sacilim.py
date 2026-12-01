# -*- coding: utf-8 -*-
"""F1 — Δ*_val'e karşı üç öngörücünün saçılımı (rakip train CPM-KR, H02, [X‖AX] keşif), graf ailesine göre kodlu.

Girdi (salt okuma): <DW>/sonuclar/hata-analizi/delta_graf.csv (d_best_val), olculer_train.csv (h_kr, S_g ortalaması),
ongorucu_H02.csv (H02_dkr, split=ort), ongorucu_H02abl.csv (H02abl_i_dkr, split=ort) — k5_abl_i_denetim.py ile aynı yükleyici.
Denetim: k5_abl_i_denetim.json: d_mekanizma.graf (4 ondalık) ile |fark| < 1e-4 olmalı; ρ'lar karar JSON'larıyla eşleşmeli.
Çıktı: figures/data/f1_sacilim.dat, figures/f1_sacilim.tex, evidence/derived/f1_sacilim.json
"""
from ortak import *  # noqa: F403

K, V = graf_vektorleri()
J = oku_json(SON / "k5_abl_i_denetim.json")
M = pd.DataFrame(J["d_mekanizma"]["graf"]).set_index("graf").reindex(V.index)
for a, b in (("y", "d_best_val"), ("i", "i"), ("H02", "H02"), ("rakip", "rakip_h_kr")):
    assert float((V[a] - M[b]).abs().max()) < 1e-4, a

rho = {k: K.spear(V[k], V.y) for k in ("rakip", "H02", "i")}
A02 = oku_json(SON / "ablasyon_H02.json")
assert abs(rho["rakip"] - oku_json(SON / "karar_H02.json")["rho_rakip"]) < 1e-12
assert abs(rho["H02"] - oku_json(SON / "karar_H02.json")["rho"]) < 1e-12
assert abs(rho["i"] - A02["i_birlestirme"]["rho"]) < 1e-12
n_sifir = int((V.rakip == 0).sum())

D = V.reset_index()[["graf", "aile", "y", "rakip", "H02", "i"]].copy()
D["ai"] = [AILE_SIRA.index(a) for a in D.aile]
yaz_dat(D, "f1_sacilim.dat",
        [rel(HA / "delta_graf.csv"), rel(SON / "olculer_train.csv"), rel(SON / "ongorucu_H02.csv"), rel(SON / "ongorucu_H02abl.csv")],
        "F1: graf duzeyi Delta*_val (y) ve ongoruculer; ai = aile indeksi (ortak.AILE_SIRA)")

ADLAR_EN = {"platonov-yeni": "Platonov-new", "platonov-filtered": "Platonov-filtered", "planetoid": "Planetoid",
            "webkb": "WebKB", "actor": "Actor", "amazon-copurchase": "Amazon", "coauthor": "Coauthor", "wikics": "WikiCS"}


def seriler(xcol, lejant):
    out = []
    for k, a in enumerate(AILE_SIRA):
        renk, _, isaret = AILE_STIL[a]
        opt = (f"only marks, mark={isaret}, mark size=2.1pt, line width=0.7pt, color=c{k}, fill=c{k}!45, "
               f"restrict expr to domain={{\\thisrow{{ai}}}}{{{k - 0.5}:{k + 0.5}}}, unbounded coords=discard")
        satir = f"    \\addplot[{opt}] table[x={xcol}, y=y] {{\\figdatadir/f1_sacilim.dat}};"
        if lejant:
            satir += f"\n    \\addlegendentry{{{ADLAR_EN[a]}}}"
        out.append(satir)
    return "\n".join(out)


renkler = "\n".join(f"\\definecolor{{c{k}}}{{HTML}}{{{AILE_STIL[a][0]}}}" for k, a in enumerate(AILE_SIRA))
tex = rf"""% Üretici: figures/scripts/f1_sacilim.py (elle düzenlemeyin; veriyi yeniden üretin)
% ev: E-F1-rho-rakip, E-F1-rho-H02, E-F1-rho-i, E-F1-rakip-sifir
\providecommand{{\figdatadir}}{{figures/data}}
\begin{{figure}}[!htbp]
\centering
{renkler}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=3 by 1, horizontal sep=0.75cm, y descriptions at=edge left}},
  width=4.6cm, height=5.0cm, scale only axis=false,
  ymin=-8, ymax=46, grid=major, grid style={{gray!20}},
  tick label style={{font=\small}}, label style={{font=\small}},
  title style={{font=\small, align=center}},
  ylabel={{$\Delta^{{*}}{{}}_{{\mathrm{{val}}}}$ [pp]}},
  legend style={{font=\small, draw=none, column sep=0.25cm}},
  legend cell align=left]
\nextgroupplot[title={{(a) Rival: train CPM-KR\\$\rho_{{\mathrm{{val}}}}={f2(rho['rakip'])}$}},
  xlabel={{$h_{{\mathrm{{KR}}}}$ (train labels)}}, xmin=-0.08, xmax=1.08,
  legend to name=f1lejant, legend columns=4]
{seriler('rakip', True)}
    \node[font=\small, align=center, fill=white, inner sep=1pt, anchor=south] (not) at (axis cs:0.45,31) {{{n_sifir} graphs\\tied at $h_{{\mathrm{{KR}}}}=0$}};
    \draw[-{{Latex[length=1.6mm]}}, line width=0.6pt] (not.south west) -- (axis cs:0.03,21.5);
\nextgroupplot[title={{(b) H02 (D)\\$\rho_{{\mathrm{{val}}}}={f2(rho['H02'])}$}},
  xlabel={{CPM gain [pp]}}, xmin=-8, xmax=25]
{seriler('H02', False)}
\nextgroupplot[title={{(c) $[X\,\|\,AX]$ (K)\\$\rho_{{\mathrm{{val}}}}={f2(rho['i'])}$}},
  xlabel={{CPM gain [pp]}}, xmin=-8, xmax=25]
{seriler('i', False)}
\end{{groupplot}}
\node[anchor=north] at ($(group c2r1.south)+(0,-0.95cm)$) {{\pgfplotslegendfromname{{f1lejant}}}};
\end{{tikzpicture}}}}
\caption{{On dokuz grafta $\Delta^{{*}}{{}}_{{\mathrm{{val}}}}$ (GNN $-$ ResNet, puan) ile üç öngörücü: (a) rakip train CPM-KR,
(b) Aile-D kartı H02, (c) Aile-K keşif haritası $[X\|AX]$. Renk ve işaretçi graf ailesini gösterir.}}
\label{{fig:f1-sacilim}}
\end{{figure}}
"""
yaz_tex("f1_sacilim.tex", tex)
turet_kaydi_yaz("f1_sacilim.json", dict(
    rho_rakip=rho["rakip"], rho_H02=rho["H02"], rho_i=rho["i"], rakip_sifir_graf=n_sifir,
    kaynak=[rel(HA / "delta_graf.csv"), rel(SON / "olculer_train.csv"), rel(SON / "ongorucu_H02.csv"), rel(SON / "ongorucu_H02abl.csv")],
    denetim="d_mekanizma.graf ile |fark| < 1e-4; rho'lar karar_H02.json / ablasyon_H02.json ile < 1e-12"))
print("F1 tamam:", {k: round(v, 4) for k, v in rho.items()}, "rakip=0:", n_sifir)
