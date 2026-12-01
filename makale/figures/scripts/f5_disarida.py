# -*- coding: utf-8 -*-
"""F5 — Dışarıda-bırakma sağlamlığı: LOFO (8 aile), LOGO (19 graf), L2O (171 graf çifti) Spearman ρ dağılımları
(rakip train CPM-KR, H02, [X‖AX] keşif) ve L2O Δρ (öngörücü − |ρ_rakip|).

TÜRETİM (yeni deney değil): k5_abl_i_denetim.json yalnız L2O özetini saklıyor (l2o_dag / l2o_delta_dag: n, min, q05, medyan,
maks, pozitif). 171 değer, k5_abl_i_denetim.py:184–197'deki tanımla aynı girdilerden (delta_graf.csv d_best_val,
olculer_train.csv h_kr S_g ortalaması, ongorucu_H02.csv, ongorucu_H02abl.csv) yeniden hesaplanır ve özetle karşılaştırılır
(|fark| < 1e-12 zorunlu; aksi hâlde betik durur). LOFO/LOGO değerleri JSON'dan okunur ve yeniden hesapla doğrulanır.
Çıktı: figures/data/f5_lofo.dat, f5_logo.dat, f5_l2o.dat, figures/f5_disarida.tex, evidence/derived/f5_l2o.json
"""
import itertools

from ortak import *  # noqa: F403

K, V = graf_vektorleri()
J = oku_json(SON / "k5_abl_i_denetim.json")["b_disarida_birakma"]
gl = list(V.index)
n = len(gl)
y, z = V.y.values, V.rakip.values
X = {"rakip": z, "H02": V.H02.values, "i": V.i.values}


def dag(v):
    v = np.array([u for u in v if np.isfinite(u)])
    return dict(n=len(v), min=float(v.min()), q05=float(np.percentile(v, 5)), medyan=float(np.median(v)),
                maks=float(v.max()), pozitif=int((v > 0).sum()))


aileler = sorted(set(V.aile))
lofo = {k: {a: K.spear(x[(V.aile != a).values], y[(V.aile != a).values]) for a in aileler} for k, x in X.items()}
logo = {k: {g: K.spear(np.delete(x, j), np.delete(y, j)) for j, g in enumerate(gl)} for k, x in X.items()}
ciftler = list(itertools.combinations(range(n), 2))
l2o = {k: [K.spear(np.delete(x, list(c)), np.delete(y, list(c))) for c in ciftler] for k, x in X.items()}
l2o_d = {k: [K.spear(np.delete(X[k], list(c)), np.delete(y, list(c))) - abs(K.spear(np.delete(z, list(c)), np.delete(y, list(c))))
             for c in ciftler] for k in ("H02", "i")}

# --- doğrulama: kayıtlı özetlerle birebir
for k in X:
    for a in aileler:
        assert abs(lofo[k][a] - J[k]["lofo"][a]) < 1e-12, (k, a)
    for g in gl:
        assert abs(logo[k][g] - J[k]["logo"][g]) < 1e-12, (k, g)
    ozet = dag(l2o[k])
    for alan in ("n", "min", "q05", "medyan", "maks", "pozitif"):
        assert abs(ozet[alan] - J[k]["l2o_dag"][alan]) < 1e-12, (k, alan, ozet[alan], J[k]["l2o_dag"][alan])
for k in ("H02", "i"):
    ozet = dag(l2o_d[k])
    for alan in ("n", "min", "q05", "medyan", "maks", "pozitif"):
        assert abs(ozet[alan] - J[k]["l2o_delta_dag"][alan]) < 1e-12, (k, alan)

kaynak = [rel(HA / "delta_graf.csv"), rel(SON / "olculer_train.csv"), rel(SON / "ongorucu_H02.csv"),
          rel(SON / "ongorucu_H02abl.csv"), rel(SON / "k5_abl_i_denetim.json")]
yaz_dat(pd.DataFrame({"aile": aileler, **{k: [lofo[k][a] for a in aileler] for k in X}}), "f5_lofo.dat", kaynak,
        "F5 LOFO rho (8 aile)")
yaz_dat(pd.DataFrame({"graf": gl, **{k: [logo[k][g] for g in gl] for k in X}}), "f5_logo.dat", kaynak, "F5 LOGO rho (19 graf)")
yaz_dat(pd.DataFrame({"g1": [gl[a] for a, b in ciftler], "g2": [gl[b] for a, b in ciftler], **{k: l2o[k] for k in X},
                      "d_H02": l2o_d["H02"], "d_i": l2o_d["i"]}), "f5_l2o.dat", kaynak,
        "F5 L2O (171 graf cifti) rho ve Delta-rho; TURETILDI (k5_abl_i_denetim.py:184-197 ile ayni tanim, ozetle dogrulandi)")

tam = {k: K.spear(x, y) for k, x in X.items()}
ozet_tum = {k: dict(lofo=dag(lofo[k].values()), logo=dag(logo[k].values()), l2o=dag(l2o[k]), tam_rho=tam[k]) for k in X}
for k in ("H02", "i"):
    ozet_tum[k]["l2o_delta"] = dag(l2o_d[k])
min_i = min(ozet_tum["i"][s]["min"] for s in ("lofo", "logo", "l2o"))
maks_rakip = max(ozet_tum["rakip"][s]["maks"] for s in ("lofo", "logo", "l2o"))
turet_kaydi_yaz("f5_l2o.json", dict(ozet=ozet_tum, i_min_198=min_i, rakip_maks_198=maks_rakip,
                                    dogrulama="LOFO/LOGO JSON ile, L2O özetleri l2o_dag/l2o_delta_dag ile |fark|<1e-12",
                                    kaynak=kaynak, tanim="k5_abl_i_denetim.py:184-197"))

RENK = {"rakip": "black", "H02": "aileD", "i": "aileK!85!black"}
DOSYA = {"lofo": "f5_lofo.dat", "logo": "f5_logo.dat", "l2o": "f5_l2o.dat"}
kutular = []
pos = 0
for s in ("lofo", "logo", "l2o"):
    for k in ("rakip", "H02", "i"):
        pos += 1
        kutular.append(f"    \\addplot[boxplot={{draw position={pos}, box extend=0.62, draw direction=y}}, draw={RENK[k]}, fill={RENK[k]}!22, "
                       f"line width=0.9pt, mark=*, mark size=0.9pt, forget plot] table[y={k}] {{\\figdatadir/{DOSYA[s]}}};")
    pos += 1
referans = "\n".join(f"    \\draw[{RENK[k]}, dotted, line width=1.0pt] (axis cs:0.3,{tam[k]:.6f}) -- (axis cs:11.7,{tam[k]:.6f});"
                     for k in X)
pz = {k: ozet_tum[k]["l2o_delta"]["pozitif"] for k in ("H02", "i")}

tex = rf"""% Üretici: figures/scripts/f5_disarida.py (elle düzenlemeyin; veriyi yeniden üretin)
% ev: E-K-b-*, E-TUR-F5-l2o-*
\providecommand{{\figdatadir}}{{figures/data}}
\begin{{figure}}[!htbp]
\centering
\definecolor{{aileD}}{{HTML}}{{0072B2}}
\definecolor{{aileK}}{{HTML}}{{E69F00}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=1 by 2, vertical sep=1.9cm}},
  width=12.4cm, tick label style={{font=\small}}, label style={{font=\small}}, title style={{font=\small}},
  grid style={{gray!20}}]
\nextgroupplot[height=6.0cm, xmin=0.3, xmax=11.7, ymin=0.2, ymax=1.0, ymajorgrids,
  title={{(a) Spearman $\rho$ with $\Delta^{{*}}{{}}_{{\mathrm{{val}}}}$ after leaving out families, graphs or graph pairs}},
  ylabel={{$\rho$}}, xtick={{2,6,10}},
  xticklabels={{{{leave one family out (8)}},{{leave one graph out (19)}},{{leave two graphs out (171)}}}},
  legend to name=f5lejant, legend style={{font=\small, draw=none, legend columns=4, column sep=0.3cm}},
  legend cell align=left]
{referans}
{chr(10).join(kutular)}
    \addlegendimage{{area legend, draw=black, fill=black!22}}\addlegendentry{{rival train CPM-KR}}
    \addlegendimage{{area legend, draw=aileD, fill=aileD!22}}\addlegendentry{{H02 (D)}}
    \addlegendimage{{area legend, draw=aileK!85!black, fill=aileK!22}}\addlegendentry{{$[X\|AX]$ (K)}}
    \addlegendimage{{black, dotted, line width=1.0pt}}\addlegendentry{{all 19 graphs}}
\nextgroupplot[height=3.6cm, xmin=-0.15, xmax=0.6, ymin=0.4, ymax=2.6, xmajorgrids,
  title={{(b) Leave two graphs out: $\Delta\rho$ relative to the rival (171 pairs)}},
  xlabel={{$\Delta\rho$}}, ytick={{1,2}}, yticklabels={{{{H02}},{{$[X\|AX]$}}}}]
    \draw[gray!70, dashed, line width=0.8pt] (axis cs:0,0.4) -- (axis cs:0,2.6);
    \addplot[boxplot={{draw position=1, box extend=0.5, draw direction=x}}, draw=aileD, fill=aileD!22, line width=0.9pt, mark=*, mark size=0.9pt]
      table[y=d_H02] {{\figdatadir/f5_l2o.dat}};
    \addplot[boxplot={{draw position=2, box extend=0.5, draw direction=x}}, draw=aileK!85!black, fill=aileK!22, line width=0.9pt, mark=*, mark size=0.9pt]
      table[y=d_i] {{\figdatadir/f5_l2o.dat}};
    \node[anchor=west, font=\small, fill=white, inner sep=1pt] at (axis cs:0.36,1) {{$\Delta\rho>0$: {pz['H02']}/171}};
    \node[anchor=west, font=\small, fill=white, inner sep=1pt] at (axis cs:-0.13,2) {{$\Delta\rho>0$: {pz['i']}/171}};
\end{{groupplot}}
\node[anchor=north] at ($(group c1r2.south)+(0,-1.25cm)$) {{\pgfplotslegendfromname{{f5lejant}}}};
\end{{tikzpicture}}}}
\caption{{Dışarıda bırakma dağılımları (betimsel, Aile-K denetimi). (a) Kutu: kalan graflarda Spearman $\rho$ (bıyık 1.5 IQR);
noktalı çizgi 19 grafın tamamı. (b) İki graf dışarıda bırakılınca rakibe göre $\Delta\rho$; kesikli çizgi fark yok. Alt örnekler örtüşür, bağımsız kanıt değildir. D/K: Aile-D/Aile-K.}}
\label{{fig:f5-disarida}}
\end{{figure}}
"""
yaz_tex("f5_disarida.tex", tex)
print({k: (round(v["l2o"]["min"], 3), round(v["l2o"]["maks"], 3)) for k, v in ozet_tum.items()}, "pz", pz,
      "i_min", round(min_i, 3), "rakip_maks", round(maks_rakip, 3))
