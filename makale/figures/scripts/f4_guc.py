# -*- coding: utf-8 -*-
"""F4 — Güç eğrileri: Williams T2 (çift yönlü α = 0.05), Gauss kopulası simülasyonu, graf sayısına göre.

Girdi: <DW>/sonuclar/tahlil-tur1/guc_analizi.csv (H02; guc_alpha05, guc_holm_m4_en_iyi), <DW>/sonuclar/k5_guc_abl_i.csv
([X‖AX]; guc_cift_005). Simülasyon bu çalışmada yeni koşulmadı; yalnız okunur.
Türetim: %80 güç için gereken n, ardışık iki ızgara noktası arasında doğrusal ara değerleme (evidence/derived/f4_guc.json).
Çıktı: figures/data/f4_h02.dat, figures/data/f4_i.dat, figures/f4_guc.tex
"""
from ortak import *  # noqa: F403

G = pd.read_csv(SON / "tahlil-tur1" / "guc_analizi.csv")
I = pd.read_csv(SON / "k5_guc_abl_i.csv")
h_obs = G[G.senaryo.str.startswith("gozlenen")].sort_values("n_graf")
h_half = G[G.senaryo.str.startswith("yari etki")].sort_values("n_graf")
assert list(h_obs.n_graf) == list(h_half.n_graf)
H = pd.DataFrame({"n": h_obs.n_graf.values, "obs": h_obs.guc_alpha05.values, "half": h_half.guc_alpha05.values,
                  "obs_holm": h_obs.guc_holm_m4_en_iyi.values})
sen = {k: I[I.senaryo == k].sort_values("n_graf") for k in ("val_gozlenen", "test_gozlenen", "yari_etki", "H05_protokol")}
Iw = pd.DataFrame({"n": sen["val_gozlenen"].n_graf.values, "val": sen["val_gozlenen"].guc_cift_005.values,
                   "test": sen["test_gozlenen"].guc_cift_005.values, "half": sen["yari_etki"].guc_cift_005.values,
                   "h05": sen["H05_protokol"].guc_cift_005.values})
yaz_dat(H, "f4_h02.dat", [rel(SON / "tahlil-tur1" / "guc_analizi.csv")], "F4 H02 guc (cift yonlu alpha .05); obs = gozlenen, half = yari etki")
yaz_dat(Iw, "f4_i.dat", [rel(SON / "k5_guc_abl_i.csv")], "F4 [X||AX] guc (cift yonlu alpha .05); val/test gozlenen, half = yari etki")


def n80(n, p, esik=0.8):
    n, p = np.asarray(n, float), np.asarray(p, float)
    for k in range(1, len(n)):
        if p[k - 1] < esik <= p[k]:
            return float(n[k - 1] + (esik - p[k - 1]) / (p[k] - p[k - 1]) * (n[k] - n[k - 1])), [float(n[k - 1]), float(n[k])]
    return None, None


turet = {}
for ad, n, p in (("H02_gozlenen", H.n, H.obs), ("H02_gozlenen_holm", H.n, H.obs_holm), ("H02_yari", H.n, H.half),
                 ("i_val", Iw.n, Iw.val), ("i_test", Iw.n, Iw.test), ("i_yari", Iw.n, Iw.half), ("i_H05", Iw.n, Iw.h05)):
    v, ar = n80(n, p)
    turet[ad] = dict(n80_dogrusal=v, aralik=ar)
turet["guc_n19"] = dict(H02=float(H.obs[H.n == 19].iloc[0]), H02_holm=float(H.obs_holm[H.n == 19].iloc[0]),
                        i_val=float(Iw.val[Iw.n == 19].iloc[0]), i_test=float(Iw.test[Iw.n == 19].iloc[0]),
                        i_yari=float(Iw.half[Iw.n == 19].iloc[0]), H02_yari=float(H.half[H.n == 19].iloc[0]))
turet["kaynak"] = [rel(SON / "tahlil-tur1" / "guc_analizi.csv"), rel(SON / "k5_guc_abl_i.csv")]
turet["formul"] = "n80 = n_a + (0.8 - p_a)/(p_b - p_a) * (n_b - n_a), p_a < 0.8 <= p_b ardışık ızgara noktaları"
turet_kaydi_yaz("f4_guc.json", turet)

tex = r"""% Üretici: figures/scripts/f4_guc.py (elle düzenlemeyin; veriyi yeniden üretin)
% ev: E-GUC-H02-*, E-GUC-i-*
\providecommand{\figdatadir}{figures/data}
\begin{figure}[!htbp]
\centering
\definecolor{aileD}{HTML}{0072B2}
\definecolor{aileK}{HTML}{E69F00}
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}
\begin{semilogxaxis}[
  width=12.4cm, height=6.8cm, xmin=15, xmax=1250, ymin=0, ymax=1.04,
  xtick={19,30,50,100,200,400,1000}, xticklabels={19,30,50,100,200,400,1000}, log ticks with fixed point,
  ytick={0,0.2,0.4,0.6,0.8,1}, grid=major, grid style={gray!20},
  tick label style={font=\small}, label style={font=\small},
  xlabel={Number of independent graphs $n$ (log scale)},
  ylabel={Power (Williams $T_2$, two-sided $\alpha=0.05$)},
  legend style={font=\small, draw=none, at={(0.5,-0.22)}, anchor=north, legend columns=3, column sep=0.3cm},
  legend cell align=left]
  \draw[gray!70, dashed, line width=0.8pt] (axis cs:15,0.8) -- (axis cs:1250,0.8);
  \draw[gray!70, dotted, line width=1.0pt] (axis cs:19,0) -- (axis cs:19,1.04);
  \node[anchor=south west, font=\small, fill=white, inner sep=1pt] at (axis cs:190,0.81) {80\% power};
  \node[anchor=north west, font=\small, fill=white, inner sep=1pt, align=left] at (axis cs:19.6,0.47) {$n=19$};
  \addplot[aileD, line width=1.6pt, mark=*, mark size=1.4pt] table[x=n, y=obs] {\figdatadir/f4_h02.dat};
  \addlegendentry{H02, observed $\Delta\rho$ (D)}
  \addplot[aileD, line width=1.6pt, dashed, mark=o, mark size=1.4pt, mark options={solid}] table[x=n, y=half] {\figdatadir/f4_h02.dat};
  \addlegendentry{H02, half effect}
  \addplot[draw=none, forget plot] coordinates {(19,0)};
  \addlegendimage{empty legend}\addlegendentry{}
  \addplot[aileK!85!black, line width=1.6pt, mark=diamond*, mark size=1.6pt] table[x=n, y=val] {\figdatadir/f4_i.dat};
  \addlegendentry{$[X\|AX]$, observed (val; K)}
  \addplot[aileK!85!black, line width=1.6pt, dash dot, mark=diamond, mark size=1.6pt, mark options={solid}] table[x=n, y=test] {\figdatadir/f4_i.dat};
  \addlegendentry{$[X\|AX]$, observed (test, not blind)}
  \addplot[aileK!85!black, line width=1.6pt, dashed, mark=diamond, mark size=1.6pt, mark options={solid}] table[x=n, y=half] {\figdatadir/f4_i.dat};
  \addlegendentry{$[X\|AX]$, half effect}
\end{semilogxaxis}
\end{tikzpicture}}
\caption{Rakip train CPM-KR'ye karşı bağımlı-korelasyon testinin gücü, graf sayısına göre (Gauss kopulası benzetimi;
H02 için 4000, $[X\|AX]$ için 4000 tekrar). Kesikli yatay çizgi \%80 güç; noktalı dikey çizgi bu çalışmanın $n=19$'u. Yalnız planlama içindir; D/K: Aile-D/Aile-K.}
\label{fig:f4-guc}
\end{figure}
"""
yaz_tex("f4_guc.tex", tex)
print({k: v for k, v in turet.items() if k not in ("kaynak", "formul")})
