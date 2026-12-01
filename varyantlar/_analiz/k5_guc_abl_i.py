#!/usr/bin/env python
r"""K5 — [X‖A·X] (H02 ablasyonu (i)) için ön-kayıtlı doğrulayıcı testin güç/örneklem hesabı (gelecek çalışma önerisi).
Kurgu tahlil-tur1 §4.1 ile aynı: Gauss kopulası, Spearman -> Pearson r = 2 sin(πρ/6); her n için R tekrar; Spearman
üzerinde Williams T2 (karar.williams_t2), çift yönlü α = 0.05 (ve tek yönlü 0.05), "doğru yönde anlamlı" sayılır.
Senaryolar dosyalardan: val (ablasyon_H02.json), test (k5_test_ozet.json), H05 protokolü (k5_abl_i_denetim.json),
yarı-etki (kazananın laneti; Δρ/2), rakip zayıf (Zheng 2024 düzeyi r 0.36 [literatur-cipa §5], Δρ val'deki gibi).
Çıktı: sonuclar/k5_guc_abl_i.csv.  Kullanım: env\.venv\Scripts\python.exe varyantlar\_analiz\k5_guc_abl_i.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import karar as K  # noqa: E402

R = 4000
NLER = (19, 25, 30, 40, 50, 60, 80, 100, 150)


def guc(rxy, rzy, rxz, n, rng):
    P = lambda r: 2 * np.sin(np.pi * r / 6)  # noqa: E731
    C = np.array([[1, P(rxz), P(rxy)], [P(rxz), 1, P(rzy)], [P(rxy), P(rzy), 1]])
    if np.linalg.eigvalsh(C).min() <= 0:
        return float("nan"), float("nan")
    L = np.linalg.cholesky(C)
    iki = tek = 0
    for _ in range(R):
        D = rng.standard_normal((n, 3)) @ L.T
        x, z, y = D[:, 0], D[:, 1], D[:, 2]
        r12, r13, r23 = (stats.spearmanr(a, b).statistic for a, b in ((x, y), (z, y), (x, z)))
        t, p = K.williams_t2(r12, r13, r23, n)
        if np.isfinite(t) and t > 0:
            iki += p < 0.05
            tek += p / 2 < 0.05
    return iki / R, tek / R


def main():
    A = json.loads((K.SON / "ablasyon_H02.json").read_text(encoding="utf-8"))["i_birlestirme"]
    T = json.loads((K.SON / "k5_test_ozet.json").read_text(encoding="utf-8"))["F5_ablasyon"]["i_birlestirme"]["d_best_test"]
    E = json.loads((K.SON / "k5_abl_i_denetim.json").read_text(encoding="utf-8"))["e_H05_protokol"]["i"]
    rxz = A["r_xz"]
    sen = {
        "val_gozlenen": (A["rho"], A["rho_rakip"], rxz),
        "test_gozlenen": (T["rho"], T["rho_rakip"], T["r_xz"]),
        "H05_protokol": (E["rho_H05"], E["rho_rakip_H05"], rxz),
        "yari_etki": (A["rho_rakip"] + A["delta_rho"] / 2, A["rho_rakip"], rxz),
        "rakip_0.36_ayni_fark": (0.36 + A["delta_rho"], 0.36, rxz),
        "rakip_0.36_yari_fark": (0.36 + A["delta_rho"] / 2, 0.36, rxz),
    }
    rng = np.random.default_rng(K.SEED)
    rows = []
    for ad, (rxy, rzy, r_xz) in sen.items():
        for n in NLER:
            g2, g1 = guc(rxy, rzy, r_xz, n, rng)
            rows.append(dict(senaryo=ad, rho_xy=rxy, rho_zy=rzy, rho_xz=r_xz, delta_rho=rxy - rzy, n_graf=n,
                             guc_cift_005=g2, guc_tek_005=g1))
            print(f"{ad:24s} n={n:4d} Δρ={rxy - rzy:+.3f} güç(çift)={g2:.3f} güç(tek)={g1:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(K.SON / "k5_guc_abl_i.csv", index=False)


if __name__ == "__main__":
    main()
