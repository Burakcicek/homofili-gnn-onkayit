# -*- coding: utf-8 -*-
"""F2 — Δρ (öngörücü − train CPM-KR) orman grafiği: val ve test (kör değil), %95 graf-bootstrap GA.

Girdi: <DW>/sonuclar/ablasyon.csv (val: delta_rho_val, delta_rho_val_ga_alt/ust), <DW>/sonuclar/k5_test_tablo.csv
(test: drho_test, drho_test_ga_alt/ust). Çapraz denetim: karar_H0x.json ve k5_test_ozet.json F5_ablasyon (< 1e-3; ablasyon.csv
4 ondalık).
Çıktı: figures/data/f2_orman.dat, figures/f2_orman.tex
"""
from ortak import *  # noqa: F403

A = pd.read_csv(SON / "ablasyon.csv").set_index("satir")
T = pd.read_csv(SON / "k5_test_tablo.csv").set_index("olcu")
Z = oku_json(SON / "k5_test_ozet.json")

satirlar = [  # (ablasyon.csv satırı, k5_test_tablo olcu, etiket, aile 0=D 1=K, y)
    ("H01", "H01", "H01", 0, 6),
    ("H02", "H02", "H02", 0, 5),
    ("H03", "H03", "H03", 0, 4),
    ("H04", "H04", "H04", 0, 3),
    ("H02-abl (i)", "H02abl_i_birlestirme", r"$[X\,\|\,AX]$", 1, 1.5),
    ("H02-abl (ii)", "H02abl_ii_normalizasyon", r"$D^{-1}AX$", 1, 0.5),
]
rows = []
for sat, olc, et, fam, y in satirlar:
    dv, lo, hi = (float(A.loc[sat, c]) for c in ("delta_rho_val", "delta_rho_val_ga_alt", "delta_rho_val_ga_ust"))
    dt, tlo, thi = (float(T.loc[olc, c]) for c in ("drho_test", "drho_test_ga_alt", "drho_test_ga_ust"))
    # çapraz denetim
    if fam == 0:
        kv = oku_json(SON / f"karar_{sat}.json")
        assert abs(kv["delta_rho"] - dv) < 1e-3 and abs(kv["delta_rho_ga_alt"] - lo) < 1e-3
        kt = Z["F3"][sat]["test"]
        assert abs(kt["delta_rho"] - dt) < 1e-12
    else:
        k = "i_birlestirme" if "(i)" in sat else "ii_normalizasyon"
        assert abs(Z["F5_ablasyon"][k]["d_best_val"]["delta_rho"] - dv) < 1e-3
        assert abs(Z["F5_ablasyon"][k]["d_best_test"]["delta_rho_ga_alt"] - tlo) < 1e-12
    rows.append(dict(ad=sat.replace(" ", "_"), fam=fam, yv=y + 0.17, yt=y - 0.17, dv=dv, dv_em=dv - lo, dv_ep=hi - dv,
                     dt=dt, dt_em=dt - tlo, dt_ep=thi - dt, ga_v_sifiri_dislar=int(lo > 0 or hi < 0),
                     ga_t_sifiri_dislar=int(tlo > 0 or thi < 0)))
D = pd.DataFrame(rows)
yaz_dat(D, "f2_orman.dat", [rel(SON / "ablasyon.csv"), rel(SON / "k5_test_tablo.csv")],
        "F2: Delta-rho vs train CPM-KR; val (yv) ve test (yt, kor degil); *_em/*_ep = GA'ya uzaklik")

ytick = ",".join(str(s[4]) for s in satirlar)
yetik = ",".join("{" + s[2] + "}" for s in satirlar)


def seri(fam, kol, ykol, isaret, renk, ek=""):
    return (f"    \\addplot[only marks, mark={isaret}, mark size=2.2pt, color={renk}, line width=0.8pt, {ek}"
            f"restrict expr to domain={{\\thisrow{{fam}}}}{{{fam - 0.5}:{fam + 0.5}}}, unbounded coords=discard, "
            f"error bars/.cd, x dir=both, x explicit, error bar style={{line width=1.3pt}}, error mark=|] "
            f"table[x={kol}, y={ykol}, x error minus={kol}_em, x error plus={kol}_ep] {{\\figdatadir/f2_orman.dat}};")


tex = rf"""% Üretici: figures/scripts/f2_orman.py (elle düzenlemeyin; veriyi yeniden üretin)
% ev: E-D-H0x-val-drho(+GA), E-D-H0x-test-drho(+GA), E-K-i-*-drho, E-K-ii-*-drho
\providecommand{{\figdatadir}}{{figures/data}}
\begin{{figure}}[!htbp]
\centering
\definecolor{{aileD}}{{HTML}}{{0072B2}}
\definecolor{{aileK}}{{HTML}}{{E69F00}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tikzpicture}}
\begin{{axis}}[
  width=12.4cm, height=6.6cm,
  xmin=-0.95, xmax=0.95, ymin=-0.05, ymax=7.25,
  ytick={{{ytick}}}, yticklabels={{{yetik}}}, y tick label style={{font=\small}},
  tick label style={{font=\small}}, label style={{font=\small}},
  xlabel={{$\Delta\rho$ relative to train CPM-KR (95\% graph-bootstrap CI)}},
  xmajorgrids, grid style={{gray!20}}, axis on top=false,
  legend style={{font=\small, draw=none, at={{(0.5,-0.24)}}, anchor=north, legend columns=4, column sep=0.3cm}},
  legend cell align=left]
  \draw[gray!70, dashed, line width=0.8pt] (axis cs:0,-0.05) -- (axis cs:0,7.25);
  \draw[gray!50, line width=0.5pt] (axis cs:-0.95,2.3) -- (axis cs:0.95,2.3);
  \node[anchor=south west, font=\small, text=aileD, fill=white, inner sep=1pt] at (axis cs:-0.93,6.42) {{D: confirmatory, pre-registered (Holm $m=4$)}};
  \node[anchor=north west, font=\small, text=aileK!80!black, fill=white, inner sep=1pt] at (axis cs:-0.93,2.24) {{K: exploratory (no selection correction)}};
{seri(0, 'dv', 'yv', '*', 'aileD')}
    \addlegendentry{{D, val}}
{seri(0, 'dt', 'yt', 'square', 'aileD', 'fill=white, ')}
    \addlegendentry{{D, test (not blind)}}
{seri(1, 'dv', 'yv', 'diamond*', 'aileK!80!black')}
    \addlegendentry{{K, val}}
{seri(1, 'dt', 'yt', 'diamond', 'aileK!80!black', 'fill=white, ')}
    \addlegendentry{{K, test (not blind)}}
\end{{axis}}
\end{{tikzpicture}}}}
\caption{{Rakip train CPM-KR'ye göre $\Delta\rho$ (Spearman farkı) ve \%95 graf-bootstrap GA'sı ($B=5000$, $n=19$).
Dolu işaretçi val hedefi, boş işaretçi test hedefi (kör değil). Kesikli çizgi: fark yok. D/K: Aile-D/Aile-K.}}
\label{{fig:f2-orman}}
\end{{figure}}
"""
yaz_tex("f2_orman.tex", tex)
turet_kaydi_yaz("f2_orman.json", dict(satir=D.to_dict(orient="records"),
                                      kaynak=[rel(SON / "ablasyon.csv"), rel(SON / "k5_test_tablo.csv")]))
print(D[["ad", "dv", "dt", "ga_v_sifiri_dislar", "ga_t_sifiri_dislar"]].round(3).to_string())
