#!/usr/bin/env python
r"""K6 hakem revizyonu (tur 1) — M5: ablasyon merdiveninin 2×2 ayrıştırması (Aile-K BETİMSEL; karar üretmez).

Hücreler (hepsi aynı alt örnekler, aynı acc_X; skor = 100·(acc_φ − acc_X)):
              D⁻¹ yok                 D⁻¹ var
  ego yok     H01  A·X                (ii) D⁻¹A·X
  ego var     (i)  [X ‖ A·X]          H02  [X ‖ D⁻¹A·X]
Etkiler (ρ = Spearman(öngörücü, Δ*)):
  D⁻¹|egosuz = ρ(ii) − ρ(H01);  D⁻¹|egolu = ρ(H02) − ρ(i);  ego|ham = ρ(i) − ρ(H01);  ego|D⁻¹ = ρ(H02) − ρ(ii)
  ana etki D⁻¹ = ort(D⁻¹|egosuz, D⁻¹|egolu); ana etki ego = ort(ego|ham, ego|D⁻¹); etkileşim = D⁻¹|egolu − D⁻¹|egosuz.
GA: karar.py ile AYNI graf-bootstrap indeks matrisi (seed 20261019, B = 5000; rank-Pearson satırları), yüzdelik %95,
p_boot = 2·min(P(≤0), P(≥0)). Hedef Δ*_val (birincil) ve Δ*_test ("ikinci hedef"; test kör değil).
Girdi: ongorucu_H01.csv, ongorucu_H02.csv, ongorucu_H02abl.csv (kilitli; KILIT §B/§B2/§A3). Çıktı: sonuclar/k6_hakem/m5_2x2.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import karar as K  # noqa: E402

OUT = K.SON / "k6_hakem"
HUCRE = {"H01": ("ongorucu_H01.csv", "H01_dkr"), "ii": ("ongorucu_H02abl.csv", "H02abl_ii_dkr"),
         "i": ("ongorucu_H02abl.csv", "H02abl_i_dkr"), "H02": ("ongorucu_H02.csv", "H02_dkr")}
KONTRAST = {
    "Dinv_egosuz (ii−H01)": {"ii": 1, "H01": -1},
    "Dinv_egolu (H02−i)": {"H02": 1, "i": -1},
    "ego_ham (i−H01)": {"i": 1, "H01": -1},
    "ego_Dinv (H02−ii)": {"H02": 1, "ii": -1},
    "ana_etki_Dinv": {"ii": .5, "H01": -.5, "H02": .5, "i": -.5},
    "ana_etki_ego": {"i": .5, "H01": -.5, "H02": .5, "ii": -.5},
    "etkilesim (H02−i)−(ii−H01)": {"H02": 1, "i": -1, "ii": -1, "H01": 1},
}


def ong(dosya, olcu):
    O = pd.read_csv(K.SON / dosya, dtype={"split": str})
    return O[(O.olcu == olcu) & (O.split == "ort")].set_index("graf").deger.astype(float)


def hesapla(X: dict, y: np.ndarray, idx: np.ndarray, ek: dict | None = None) -> dict:
    ryb = K._rank_rows(y[idx])
    rb = {k: K._pearson_rows(K._rank_rows(v[idx]), ryb) for k, v in X.items()}
    ok = np.isfinite(np.vstack(list(rb.values()))).all(0)
    rho = {k: K.spear(v, y) for k, v in X.items()}
    out = dict(rho=rho, B_gecerli=int(ok.sum()), rho_ga={k: [float(np.percentile(v[ok], 2.5)), float(np.percentile(v[ok], 97.5))]
                                                         for k, v in rb.items()})
    kon = {}
    for ad, w in {**KONTRAST, **(ek or {})}.items():
        o = sum(c * rho[k] for k, c in w.items())
        d = sum(c * rb[k][ok] for k, c in w.items())
        kon[ad] = dict(gozlenen=o, ga=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                       p_boot=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), se_boot=float(d.std(ddof=1)))
    out["kontrast"] = kon
    out["r_ongorucu"] = {f"{a}~{b}": K.spear(X[a], X[b]) for a, b in (("H01", "ii"), ("i", "H02"), ("H01", "i"), ("ii", "H02"))}
    return out


def main():
    kil = K.kilit_denetle(None)
    assert not kil["kilitli_dosya_sorun"], kil
    G = pd.read_csv(K.HA / "delta_graf.csv").set_index("graf")
    gl = list(G.index)
    X = {k: ong(*v).reindex(gl).values.astype(float) for k, v in HUCRE.items()}
    rng = np.random.default_rng(K.SEED)
    idx = rng.integers(0, len(gl), size=(K.B, len(gl)))
    out = {"not": "Aile-K betimsel 2×2; karar yok. ρ iki ondalıkla yorumlanmalı (BLAS/pinv ±0.03).",
           "hucre_tanimi": {k: f"{v[0]}:{v[1]}" for k, v in HUCRE.items()}}
    for hedef in ("d_best_val", "d_best_test"):
        y = G[hedef].values.astype(float)
        out[hedef] = hesapla(X, y, idx)
    # tutarlılık: ablasyon.csv ρ_val / ρ_test ile
    A = pd.read_csv(K.SON / "ablasyon.csv").set_index("satir")
    ad = {"H01": "H01", "H02": "H02", "i": "H02-abl (i)", "ii": "H02-abl (ii)"}
    out["dogrulama_ablasyon_csv"] = {k: dict(val=[round(out["d_best_val"]["rho"][k], 4), A.loc[ad[k], "rho_val"]],
                                             test=[round(out["d_best_test"]["rho"][k], 4), A.loc[ad[k], "rho_test"]]) for k in ad}
    OUT.mkdir(exist_ok=True)
    (OUT / "m5_2x2.json").write_text(json.dumps(K.f(out), ensure_ascii=False, indent=1), encoding="utf-8")
    for h in ("d_best_val", "d_best_test"):
        print(h, {k: round(v, 3) for k, v in out[h]["rho"].items()})
        for k, v in out[h]["kontrast"].items():
            print(f"  {k:30s} {v['gozlenen']:+.3f} [{v['ga'][0]:+.3f}, {v['ga'][1]:+.3f}] p={v['p_boot']:.3f}")
        print("  r:", {k: round(v, 3) for k, v in out[h]["r_ongorucu"].items()})
    print(out["dogrulama_ablasyon_csv"])


if __name__ == "__main__":
    main()
