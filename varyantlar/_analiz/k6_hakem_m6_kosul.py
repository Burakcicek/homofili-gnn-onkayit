#!/usr/bin/env python
r"""K6 hakem revizyonu (tur 1) — M6 ek ölçüm: NNGP-KR eğitim çekirdeğinin koşullanması (Aile-K BETİMSEL).

Soru: normun küçük bir payını taşıyan ego bloğu KR tahminlerini neden çok değiştiriyor? Aday: pinv ile interpolasyon
yapan (ridge'siz) KR, neredeyse eşdoğrusal A·X satırlarında kötü koşullu K_tt üzerinden küçük açısal pertürbasyonları
büyütür. Ölçüm: split 0, ilk 5 tekrarın AYNI alt örnekleri (seed 1000, _rds akışı orijinalle aynı), φ ∈ {X, A·X, [X‖A·X],
D⁻¹A·X, [X‖D⁻¹A·X], [X/‖X‖ ‖ A·X/‖A·X‖]} için K_tt'nin tekil değerleri: log10 koşul sayısı (σ_maks/σ_min), numpy pinv
eşiğinin (rcond 1e-15·σ_maks) üstündeki tekil değer sayısı / boyut, etkin rank (σ > 1e-6·σ_maks).
Çıktı: sonuclar/k6_hakem/m6_kosul.csv, m6_kosul_ozet.json (m6_graf_tablo.csv varsa (i) − H01 farkıyla ilişki)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k6_hakem_m6_varyant as M  # noqa: E402

HO, H02 = M.HO, M.H02


def main():
    from veri_yukle import list_graphs
    rows = []
    for g in list_graphs():
        X, A, y, known, C = H02.hazirla(g, 0)
        DA = H02.ortalama_komsu(A)
        rng = np.random.default_rng(1000)
        cand = np.flatnonzero(known)
        for j in range(5):
            if cand.size <= 500:
                samp = cand
            else:
                m, _, _ = HO._rds(y[cand], C, 500 / cand.size, rng)
                samp = cand[m]
            itr, iva, ite = HO._rds(y[samp], C, 0.6, rng)
            Xs, AXs, DXs = M.dense(X[samp]), M.dense(A[samp] @ X), M.dense(DA[samp] @ X)
            H = {"X": Xs, "AX": AXs, "ego_A": np.hstack([Xs, AXs]), "DA": DXs, "ego_DA": np.hstack([Xs, DXs]),
                 "blok_birim": np.hstack([M.birim(Xs), M.birim(AXs)])}
            for ad, F in H.items():
                K = HO._arccos_kernel(F)[np.ix_(itr, itr)]
                s = np.linalg.svd(K, compute_uv=False)
                rows.append(dict(graf=g, tekrar=j, harita=ad, boyut=int(itr.sum()),
                                 log10_kosul=float(np.log10(s[0] / max(s[-1], 1e-300))),
                                 pinv_rank_payi=float((s > 1e-15 * s[0]).mean()), etkin_rank_payi=float((s > 1e-6 * s[0]).mean())))
        print(g, flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(M.OUT / "m6_kosul.csv", index=False)
    P = D.groupby(["graf", "harita"])[["log10_kosul", "etkin_rank_payi"]].mean().unstack()
    print(P.round(2).to_string())
    import json
    from scipy import stats
    L = D.groupby(["graf", "harita"]).log10_kosul.mean().unstack()
    oz = dict(medyan_log10_kosul=L.median().to_dict(), tekil_15_ustu={h: L.index[L[h] > 15].tolist() for h in L.columns})
    gt = M.OUT / "m6_graf_tablo.csv"
    if gt.exists():
        T = pd.read_csv(gt).set_index("graf").reindex(L.index)
        tek = L.AX > 15
        oz.update(fark_i_H01_medyan_tekil=float(T.fark_i_H01[tek].median()), fark_i_H01_medyan_diger=float(T.fark_i_H01[~tek].median()),
                  n_tekil=int(tek.sum()), rho_dlogkosul_fark=float(stats.spearmanr(L.AX - L.ego_A, T.fark_i_H01).statistic),
                  mannwhitney_p=float(stats.mannwhitneyu(T.fark_i_H01[tek], T.fark_i_H01[~tek]).pvalue))
    (M.OUT / "m6_kosul_ozet.json").write_text(json.dumps(oz, ensure_ascii=False, indent=1), encoding="utf-8")
    print(oz)


if __name__ == "__main__":
    main()
