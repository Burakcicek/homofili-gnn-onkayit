# -*- coding: utf-8 -*-
"""F8 — α duyarlılığı (hakem tur 1, M6): ego bloğu ölçeği α'ya göre [αX ‖ A·X] haritasının Spearman ρ'su.

Girdi: <DW>/sonuclar/k6_hakem/m6_rho_tablo.csv (k6_hakem_m6_tahlil.py; karar.analiz() ile aynı hedef/rakip/bootstrap).
  α = 0 → 'ego0_A' (= H01, A·X), α = 1 → 'ego_A' (= (i) [X‖A·X]), α ∈ {0.1, 0.3, 3, 10} → 'alfa_<α>', blok-birim → 'blok_birim',
  α = d_med (graf başına medyan derece; H02 ≡ düğüm başına α_v = d_v'nin medyan-derece özeti) → 'alfa_dmed'.
Hakem tur 2 N3: ızgara ≈3 kat aralıklı → "tepe α = 1" yalnız TARANAN ızgarada; α → ∞'da ego bloğu baskınlaşır (çekirdek homojenliği:
K → α²K_X), komşu katkısı ve kazanç sinyali 100(ā_φ − ā_X) sıfıra gider → α = 10'daki düşüş kısmen yapısaldır.
Rakip yatay çizgileri aynı dosyanın rho_rakip sütunundan (train CPM-KR; val 0.49 / test 0.45).
Çıktı: figures/data/f8_alfa.dat, figures/data/f8_birim.dat, figures/data/f8_dmed.dat, figures/f8_alfa.tex, evidence/derived/f8_alfa.json
Aile-K, post-hoc: α taraması aynı 19 grafta yapıldı → kırılganlık kanıtı, ikinci keşif değil.
"""
from ortak import *  # noqa: F403

K6 = SON / "k6_hakem"
RT = pd.read_csv(K6 / "m6_rho_tablo.csv")
ALFA = [(0.0, "ego0_A"), (0.1, "alfa_0.1"), (0.3, "alfa_0.3"), (1.0, "ego_A"), (3.0, "alfa_3"), (10.0, "alfa_10")]


def satir(olcu, hedef):
    r = RT[(RT.olcu == olcu) & (RT.hedef == hedef)]
    assert len(r) == 1, (olcu, hedef)
    return r.iloc[0]


rows = []
for k, (a, o) in enumerate(ALFA):
    v_, t_ = satir(o, "d_best_val"), satir(o, "d_best_test")
    rows.append(dict(x=k, alfa=a, olcu=o, rho_val=v_.rho, lo=v_.rho_ga_alt, hi=v_.rho_ga_ust, rho_test=t_.rho,
                     ep=v_.rho_ga_ust - v_.rho, em=v_.rho - v_.rho_ga_alt))
A = pd.DataFrame(rows)
# Çapraz denetim: α = 0 ≡ A·X (H01) ve α = 1 ≡ (i) — ablasyon kayıtlarıyla aynı ρ
assert abs(satir("ego0_A", "d_best_val").rho - satir("AX", "d_best_val").rho) < 1e-12
AB = pd.read_csv(SON / "ablasyon.csv").set_index("satir")
assert abs(A.loc[A.alfa == 1.0, "rho_val"].iloc[0] - AB.loc["H02-abl (i)", "rho_val"]) < 1e-3
bv, bt = satir("blok_birim", "d_best_val"), satir("blok_birim", "d_best_test")
XB = len(ALFA) + 0.6
Bd = pd.DataFrame([dict(x=XB, rho_val=bv.rho, lo=bv.rho_ga_alt, hi=bv.rho_ga_ust, rho_test=bt.rho,
                        ep=bv.rho_ga_ust - bv.rho, em=bv.rho - bv.rho_ga_alt)])
# Hakem tur 2 N3: [d_med·X ‖ A·X] — H02'nin düğüm başına α_v = d_v ego ağırlığının medyan-derece özeti (eğrinin sağ kolu)
dv, dt = satir("alfa_dmed", "d_best_val"), satir("alfa_dmed", "d_best_test")
XD = XB + 1.5
Dd = pd.DataFrame([dict(x=XD, rho_val=dv.rho, lo=dv.rho_ga_alt, hi=dv.rho_ga_ust, rho_test=dt.rho,
                        ep=dv.rho_ga_ust - dv.rho, em=dv.rho - dv.rho_ga_alt)])
rak_v, rak_t = float(satir("ego_A", "d_best_val").rho_rakip), float(satir("ego_A", "d_best_test").rho_rakip)
kaynak = [rel(K6 / "m6_rho_tablo.csv")]
yaz_dat(A, "f8_alfa.dat", kaynak, "F8 [alfa X || AX] rho (val, %95 GA; test); x = kategori sirasi")
yaz_dat(Bd, "f8_birim.dat", kaynak, "F8 blok-birim [X/|X| || AX/|AX|] rho (val, GA; test)")
yaz_dat(Dd, "f8_dmed.dat", kaynak, "F8 [d_med X || AX] rho (val, GA; test); d_med = graf basina medyan derece")
tepe = A.loc[A.rho_val.idxmax()]
assert tepe.alfa == 1.0, "tepe α = 1 değil — figür mesajı geçersiz"
# Izgara aralığı (başlıktaki "≈3 kat" niteleyicisi bundan): ardışık sıfır-dışı α oranları
IZG = [ALFA[k + 1][0] / ALFA[k][0] for k in range(1, len(ALFA) - 1)]
assert all(2.9 < r < 3.4 for r in IZG), IZG
turet_kaydi_yaz("f8_alfa.json", dict(alfa=A.to_dict(orient="records"), blok_birim=Bd.to_dict(orient="records"),
                                     alfa_dmed=Dd.to_dict(orient="records"), izgara_orani=IZG,
                                     rakip_val=rak_v, rakip_test=rak_t, tepe_alfa=float(tepe.alfa), tepe_rho_val=float(tepe.rho_val),
                                     kaynak=kaynak))

xtl = ",".join("{" + (f"{a:g}") + "}" for a, _ in ALFA)
tex = rf"""% Üretici: figures/scripts/f8_alfa.py (elle düzenlemeyin; veriyi yeniden üretin)
% ev: E-H6-M6-ego0-A-*, E-H6-M6-alfa-*-*, E-H6-M6-alfa-dmed-*, E-H6-M6-ego-A-*, E-H6-M6-blok-birim-*, E-RKP-train-h_kr-*-rho
\providecommand{{\figdatadir}}{{figures/data}}
\begin{{figure}}[!htbp]
\centering
\definecolor{{aileK}}{{HTML}}{{E69F00}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tikzpicture}}
\begin{{axis}}[
  width=12.4cm, height=6.8cm, xmin=-0.5, xmax={XD + 0.6:.2f}, ymin=-0.42, ymax=1.14, clip=false,
  xtick={{0,1,2,3,4,5,{XB:.2f},{XD:.2f}}}, xticklabels={{{xtl},{{unit-norm\\blocks}},{{$\lambda{{=}}d_{{\mathrm{{med}}}}$\\per graph}}}},
  x tick label style={{align=center}},
  ytick={{-0.4,-0.2,0,0.2,0.4,0.6,0.8,1}}, ymajorgrids, grid style={{gray!20}},
  tick label style={{font=\small}}, label style={{font=\small}},
  xlabel={{Ego-block weight $\lambda$ in $[\lambda X\,\|\,AX]$}}, ylabel={{Spearman $\rho$ with $\Delta^{{*}}$}},
  legend style={{font=\small, draw=none, at={{(0.5,-0.26)}}, anchor=north, legend columns=2, column sep=0.4cm}},
  legend cell align=left]
  \draw[gray!60, densely dotted, line width=0.8pt] (axis cs:{XB - 0.8:.2f},-0.42) -- (axis cs:{XB - 0.8:.2f},1.14);
  \addplot[black, line width=1.4pt, domain=-0.5:{XD + 0.6:.2f}, samples=2] {{{rak_v:.6f}}};
  \addlegendentry{{rival train CPM-KR, val}}
  \addplot[black, densely dashed, line width=1.0pt, domain=-0.5:{XD + 0.6:.2f}, samples=2] {{{rak_t:.6f}}};
  \addlegendentry{{rival train CPM-KR, test (not blind)}}
  \addplot[aileK!85!black, line width=1.4pt, mark=diamond*, mark size=2.8pt,
    error bars/.cd, y dir=both, y explicit, error bar style={{line width=0.8pt}}]
    table[x=x, y=rho_val, y error plus=ep, y error minus=em] {{\figdatadir/f8_alfa.dat}};
  \addlegendentry{{$[\lambda X\|AX]$, val (95\% CI)}}
  \addplot[aileK!85!black, densely dashed, line width=1.0pt, mark=diamond, mark size=2.8pt, mark options={{solid, fill=white}}]
    table[x=x, y=rho_test] {{\figdatadir/f8_alfa.dat}};
  \addlegendentry{{$[\lambda X\|AX]$, test (not blind)}}
  \addplot[only marks, aileK!85!black, mark=square*, mark size=2.4pt, forget plot,
    error bars/.cd, y dir=both, y explicit, error bar style={{line width=0.8pt}}]
    table[x=x, y=rho_val, y error plus=ep, y error minus=em] {{\figdatadir/f8_birim.dat}};
  \addplot[only marks, aileK!85!black, mark=square, mark size=2.4pt, mark options={{fill=white}}, forget plot]
    table[x=x, y=rho_test] {{\figdatadir/f8_birim.dat}};
  \addplot[only marks, aileK!85!black, mark=triangle*, mark size=2.8pt, forget plot,
    error bars/.cd, y dir=both, y explicit, error bar style={{line width=0.8pt}}]
    table[x=x, y=rho_val, y error plus=ep, y error minus=em] {{\figdatadir/f8_dmed.dat}};
  \addplot[only marks, aileK!85!black, mark=triangle, mark size=2.8pt, mark options={{fill=white}}, forget plot]
    table[x=x, y=rho_test] {{\figdatadir/f8_dmed.dat}};
  \node[anchor=south, font=\small, fill=white, inner sep=1pt] at (axis cs:3,{tepe.hi + 0.015:.4f})
    {{grid peak {tepe.rho_val:.2f} at $\lambda=1$ (exploratory (i))}};
  \node[anchor=south west, font=\small, fill=white, inner sep=1pt] at (axis cs:-0.42,{A.loc[0, 'hi'] + 0.015:.4f}) {{$\lambda=0$: $AX$ (H01)}};
\end{{axis}}
\end{{tikzpicture}}}}
\caption{{Ego bloğu ölçeği $\lambda$'ya duyarlılık: $[\lambda X\|AX]$ haritasının $\rho$'su; ızgara $\approx$3 kat aralıklı, tepe $\lambda=1$
yalnız taranan ızgarada. $\lambda\to\infty$'da ego bloğu baskınlaşır; komşu katkısı ve kazanç sinyali sıfıra gider. Sağda blok-birim ve
$\lambda=d_{{\mathrm{{med}}}}$ (graf başına medyan derece). Aile-K, post-hoc.}}
\label{{fig:f8-alfa}}
\end{{figure}}
"""
yaz_tex("f8_alfa.tex", tex)
print(A.round(3).to_string())
print(Bd.round(3).to_string(), rak_v, rak_t)
print(Dd.round(3).to_string())
