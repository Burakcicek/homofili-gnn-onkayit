# -*- coding: utf-8 -*-
"""F3 — Planetoid'de split şeması random20 (K3 protokolü) → sınıf-tabakalı %60/20/20 (H05): split-eşli Δ*_val.

Girdi: <DW>/sonuclar/hata-analizi/delta_split.csv (random20, d_best_val, split 0–4), <DW>/sonuclar/delta_split_H05.csv
(strat602020, d_best_val), <DW>/sonuclar/h05_sonuc.json (graflar.*: d_star_val_*, dd_star, dd_star_ga, dd_star_splitler).
Denetim: split farkları h05_sonuc.json dd_star_splitler ile < 1e-9; ortalamalar d_star_val_* ile < 1e-9.
Çıktı: figures/data/f3_<graf>.dat, figures/f3_planetoid.tex, evidence/derived/f3_planetoid.json
"""
from ortak import *  # noqa: F403

R = pd.read_csv(HA / "delta_split.csv")
H = pd.read_csv(SON / "delta_split_H05.csv")
J = oku_json(SON / "h05_sonuc.json")
GRAFLAR = ["cora", "citeseer", "pubmed"]
ozet = {}
for g in GRAFLAR:
    r = R[R.graf == g].set_index("split").sort_index()
    h = H[H.graf == g].set_index("split").sort_index()
    ss = [s for s in r.index if s in h.index]
    assert ss == [0, 1, 2, 3, 4], (g, ss)
    rv, hv = r.loc[ss, "d_best_val"].values.astype(float), h.loc[ss, "d_best_val"].values.astype(float)
    gj = J["graflar"][g]
    assert np.allclose(hv - rv, gj["dd_star_splitler"], atol=1e-9)
    assert abs(rv.mean() - gj["d_star_val_random20"]) < 1e-9 and abs(hv.mean() - gj["d_star_val_H05"]) < 1e-9
    D = pd.DataFrame({"x": [0, 1], "xm": [-0.16, 1.16], **{f"s{s}": [rv[k], hv[k]] for k, s in enumerate(ss)}, "ort": [rv.mean(), hv.mean()]})
    yaz_dat(D, f"f3_{g}.dat", [rel(HA / "delta_split.csv"), rel(SON / "delta_split_H05.csv")],
            f"F3 {g}: Delta*_val split basina; x=0 random20 (K3), x=1 strat602020 (H05)")
    ozet[g] = dict(rand=rv.mean(), h05=hv.mean(), dd=gj["dd_star"], ga=gj["dd_star_ga"], azalan_split=int((hv < rv).sum()),
                   m_star_H05=gj["m_star_H05"])
toplam_azalan = sum(v["azalan_split"] for v in ozet.values())


def panel(g, harf, ilk):
    o = ozet[g]
    satir = [f"\\nextgroupplot[title={{({harf}) {g.capitalize() if g != 'citeseer' else 'CiteSeer'}}}"
             + (", ylabel={$\\Delta^{*}{}_{\\mathrm{val}}$ [pp]}" if ilk else "") + "]"]
    dosya = f"{{\\figdatadir/f3_{g}.dat}}"
    for s in range(5):
        satir.append(f"    \\addplot[gray!55, line width=0.7pt, forget plot] table[x=x, y=s{s}] {dosya};")
    for s in range(5):
        satir.append(f"    \\addplot[only marks, mark=o, mark size=1.8pt, black, line width=0.6pt, restrict x to domain=-0.5:0.5, forget plot] table[x=x, y=s{s}] {dosya};")
        satir.append(f"    \\addplot[only marks, mark=*, mark size=1.8pt, color=h05, restrict x to domain=0.5:1.5, forget plot] table[x=x, y=s{s}] {dosya};")
    satir.append(f"    \\addplot[black, line width=1.6pt, mark=square*, mark size=2.0pt, mark options={{fill=white}}] table[x=xm, y=ort] {dosya};")
    if ilk:
        satir.append("    \\addlegendentry{split mean}")
    dd, (lo, hi) = o["dd"], o["ga"]
    satir.append(f"    \\node[anchor=north east, font=\\small, align=right, fill=white, inner sep=1pt] at (rel axis cs:0.97,0.97) "
                 f"{{$\\Delta\\Delta^{{*}}={dd:.1f}$\\\\[1pt]$[{lo:.1f},\\,{hi:.1f}]$}};")
    return "\n".join(satir)


tex = rf"""% Üretici: figures/scripts/f3_planetoid.py (elle düzenlemeyin; veriyi yeniden üretin)
% ev: E-P-<graf>-dstar-random20, E-P-<graf>-dstar-H05, E-P-<graf>-ddstar(+GA)
\providecommand{{\figdatadir}}{{figures/data}}
\begin{{figure}}[!htbp]
\centering
\definecolor{{h05}}{{HTML}}{{D55E00}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=3 by 1, horizontal sep=0.55cm, y descriptions at=edge left}},
  width=4.7cm, height=5.4cm, xmin=-0.38, xmax=1.38, ymin=-1, ymax=34,
  xtick={{0,1}}, xticklabels={{{{random20\\(K3)}},{{60/20/20\\(H05)}}}}, x tick label style={{align=center, font=\small}},
  tick label style={{font=\small}}, label style={{font=\small}}, title style={{font=\small}},
  ymajorgrids, grid style={{gray!20}},
  legend style={{font=\small, draw=none, at={{(0.03,0.03)}}, anchor=south west, fill=white}}]
{panel('cora', 'a', True)}
{panel('citeseer', 'b', False)}
{panel('pubmed', 'c', False)}
\end{{groupplot}}
\end{{tikzpicture}}}}
\caption{{Planetoid graflarında split şeması değişince $\Delta^{{*}}{{}}_{{\mathrm{{val}}}}$: boş daire random20 (K3), dolu daire
sınıf-tabakalı \%60/20/20 (Aile-P, H05). Gri çizgi aynı split'i birleştirir; kare ortalamadır (yana kaydırıldı). Sağ üstte ortalama fark ve \%95 GA [pp].}}
\label{{fig:f3-planetoid}}
\end{{figure}}
"""
yaz_tex("f3_planetoid.tex", tex)
turet_kaydi_yaz("f3_planetoid.json", dict(graflar=ozet, toplam_azalan_split=toplam_azalan, toplam_split=15,
                                          kaynak=[rel(HA / "delta_split.csv"), rel(SON / "delta_split_H05.csv"), rel(SON / "h05_sonuc.json")]))
print({g: (round(v["rand"], 2), round(v["h05"], 2), v["azalan_split"]) for g, v in ozet.items()}, "azalan", toplam_azalan, "/15")
