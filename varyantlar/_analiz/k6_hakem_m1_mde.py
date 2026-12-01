#!/usr/bin/env python
r"""K6 hakem revizyonu (tur 1) — M1: saptanabilir en küçük etki (MDE) ve eşdeğerlik/üstün-olmama (TOST benzeri).
Aile-K BETİMSEL; karar üretmez, kararları değiştirmez.

(1) MDE (benzetim): tahlil-tur1 §4.1 / k5_guc_abl_i.py kurgusu — Gauss kopulası, Spearman -> Pearson r = 2 sin(πρ/6),
    n = 19, Williams T2 (karar.williams_t2) Spearman üzerinde, "doğru yönde anlamlı" = güç. Rakip ρ_zy = gözlenen 0.491.
    Δρ ızgarası 0 … 0.50 (0.025 adım), R = 4000 tekrar/nokta. r_xz senaryoları: 0.155 (H02 gözlenen), 0.5, 0.8
    (ve 0.834 = H01 gözlenen, 0.548 = (i) gözlenen). α: çift yönlü 0.05 ve Holm m = 4 (aday ilk sırada: 0.05/4).
    Bağ duyarlılığı: rakip vektörünün en küçük 9/19 değeri eşitlenir (gözlenen: train h_KR 19 grafın 9'unda 0;
    E-RKP-train-h_kr-sifir) ve sıra ortalamayla alınır.
    MDE80 = gücün 0.80'i geçtiği Δρ (doğrusal ara değer).
(2) MDE (bootstrap SE): kartın kendi graf-bootstrap Δρ dağılımının std'si × (z_{1−α/2} + z_{0.80}); bağları ve
    kuyrukları dağılım varsayımı olmadan taşır (yaklaşık).
(3) TOST benzeri: karar.py ile AYNI bootstrap indeks matrisi; Δρ'nın %90 yüzdelik GA'sı [q05, q95].
    "Rakipten kötü değil" (üstün-olmama, marj δ): q05 > −δ.  Eşdeğerlik: q05 > −δ ve q95 < δ.  δ ∈ {0.1, 0.2}.
Çıktı: sonuclar/k6_hakem/m1_mde.json, m1_guc_izgara.csv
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

OUT = K.SON / "k6_hakem"
R = 4000
N = 19
RZY = None   # gözlenen rakip ρ (dosyadan)
DGRID = np.round(np.arange(0.0, 0.5001, 0.025), 3)


def williams_vec(r12, r13, r23, n):
    Rm = 1 - r12 ** 2 - r13 ** 2 - r23 ** 2 + 2 * r12 * r13 * r23
    rbar = (r12 + r13) / 2
    pay = (n - 1) * (1 + r23)
    payda = 2 * ((n - 1) / (n - 3)) * Rm + rbar ** 2 * (1 - r23) ** 3
    with np.errstate(all="ignore"):
        t = (r12 - r13) * np.sqrt(pay / payda)
    p = 2 * stats.t.sf(np.abs(t), df=n - 3)
    t[~(payda > 0)] = np.nan
    return t, p


def rank_rows(M):
    return stats.rankdata(M, axis=1)


def spear_rows(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def guc(rxy, rzy, rxz, n, rng, bag=0):
    P = lambda r: 2 * np.sin(np.pi * r / 6)  # noqa: E731
    C = np.array([[1, P(rxz), P(rxy)], [P(rxz), 1, P(rzy)], [P(rxy), P(rzy), 1]])
    if np.linalg.eigvalsh(C).min() <= 0:
        return dict(g05=np.nan, gholm=np.nan, pd=False)
    L = np.linalg.cholesky(C)
    D = rng.standard_normal((R, n, 3)) @ L.T
    x, z, y = D[..., 0], D[..., 1], D[..., 2]
    if bag:
        zs = np.sort(z, 1)[:, bag - 1:bag]
        z = np.where(z <= zs, zs, z)          # en küçük `bag` değer eşitlenir
    rx, rz, ry = rank_rows(x), rank_rows(z), rank_rows(y)
    r12, r13, r23 = spear_rows(rx, ry), spear_rows(rz, ry), spear_rows(rx, rz)
    t, p = williams_vec(r12, r13, r23, n)
    ok = np.isfinite(t) & (t > 0)
    return dict(g05=float((ok & (p < 0.05)).mean()), gholm=float((ok & (p < 0.05 / 4)).mean()), pd=True,
                ort_drho=float(np.nanmean(r12 - r13)))


def mde(dg, g, hedef=0.80):
    g = np.asarray(g, float)
    for i in range(1, len(dg)):
        if np.isfinite(g[i]) and np.isfinite(g[i - 1]) and g[i - 1] < hedef <= g[i]:
            return float(dg[i - 1] + (hedef - g[i - 1]) * (dg[i] - dg[i - 1]) / (g[i] - g[i - 1]))
    return None   # ızgarada ulaşılmadı


def main():
    kil = K.kilit_denetle(None)
    assert not kil["kilitli_dosya_sorun"], kil
    kartlar = {k: json.loads((K.SON / f"karar_{k}.json").read_text(encoding="utf-8")) for k in K.F3}
    rzy = kartlar["H02"]["rho_rakip"]
    A = json.loads((K.SON / "ablasyon_H02.json").read_text(encoding="utf-8"))
    senaryo = {"r_xz=0.155 (H02 gözlenen)": kartlar["H02"]["r_xz"], "r_xz=0.5": 0.5, "r_xz=0.548 ((i) gözlenen)": A["i_birlestirme"]["r_xz"],
               "r_xz=0.8": 0.8, "r_xz=0.834 (H01 gözlenen)": kartlar["H01"]["r_xz"]}
    rng = np.random.default_rng(K.SEED)
    rows, mdes = [], {}
    for ad, rxz in senaryo.items():
        for bag in (0, 9):
            g05, gh = [], []
            for d in DGRID:
                r = guc(rzy + d, rzy, rxz, N, rng, bag=bag)
                g05.append(r["g05"]); gh.append(r["gholm"])
                rows.append(dict(senaryo=ad, r_xz=rxz, bag_rakip=bag, rho_zy=rzy, delta_rho=d, rho_xy=rzy + d,
                                 guc_alpha05=r["g05"], guc_holm_m4=r["gholm"], pd=r["pd"]))
            mdes[f"{ad}|bag{bag}"] = dict(r_xz=rxz, bag_rakip=bag, mde80_alpha05=mde(DGRID, g05), mde80_holm_m4=mde(DGRID, gh),
                                         guc_d0=g05[0], maks_delta_pd=float(max(d for d, gg in zip(DGRID, g05) if np.isfinite(gg))))
            print(f"{ad:28s} bağ={bag}: MDE80 α.05={mdes[f'{ad}|bag{bag}']['mde80_alpha05']} Holm={mdes[f'{ad}|bag{bag}']['mde80_holm_m4']} "
                  f"(Δ=0'da güç {g05[0]:.3f})", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "m1_guc_izgara.csv", index=False)

    # (2)+(3): bootstrap — karar.py ile aynı matris
    G = pd.read_csv(K.HA / "delta_graf.csv").set_index("graf")
    gl = list(G.index)
    _, Mtr, _ = K.rakip_yukle(K.S_G_PLAN)
    z = Mtr["h_kr"].reindex(gl).values.astype(float)
    def ong(dosya, olcu):
        O = pd.read_csv(K.SON / dosya, dtype={"split": str})
        return O[(O.olcu == olcu) & (O.split == "ort")].set_index("graf").deger.astype(float).reindex(gl).values
    X = {"H01": ong("ongorucu_H01.csv", "H01_dkr"), "H02": ong("ongorucu_H02.csv", "H02_dkr"),
         "H03": ong("ongorucu_H03.csv", "H03"), "H04": ong("ongorucu_H04.csv", "H04"),
         "(i)": ong("ongorucu_H02abl.csv", "H02abl_i_dkr"), "(ii)": ong("ongorucu_H02abl.csv", "H02abl_ii_dkr")}
    rng2 = np.random.default_rng(K.SEED)
    idx = rng2.integers(0, len(gl), size=(K.B, len(gl)))
    za, zb = stats.norm.ppf(0.975) + stats.norm.ppf(0.80), stats.norm.ppf(1 - 0.0125 / 2) + stats.norm.ppf(0.80)
    tost = {}
    for hedef in ("d_best_val", "d_best_test"):
        y = G[hedef].values.astype(float)
        ryb = K._rank_rows(y[idx])
        rz = K._pearson_rows(K._rank_rows(z[idx]), ryb)
        tost[hedef] = {}
        for k, x in X.items():
            rx = K._pearson_rows(K._rank_rows(x[idx]), ryb)
            gec = (np.ptp(x[idx], 1) > 0) & (np.ptp(z[idx], 1) > 0) & (np.ptp(y[idx], 1) > 0) & np.isfinite(rx) & np.isfinite(rz)
            d = rx[gec] - rz[gec]
            obs = K.spear(x, y) - abs(K.spear(z, y))
            q = np.percentile(d, [2.5, 5, 95, 97.5])
            se = float(d.std(ddof=1))
            e = dict(delta_rho=obs, ga95=[q[0], q[3]], ga90=[q[1], q[2]], se_boot=se,
                     mde80_se_alpha05=za * se, mde80_se_holm_m4=zb * se)
            for dl in (0.1, 0.2):
                e[f"ustun_olmama_d{dl}"] = bool(q[1] > -dl)
                e[f"esdegerlik_d{dl}"] = bool(q[1] > -dl and q[2] < dl)
            # gerekli marj: üstün-olmama/eşdeğerlik ancak bu δ'dan büyük marjda söylenebilir
            e["ustun_olmama_icin_gereken_marj"] = float(max(0.0, -q[1]))
            e["esdegerlik_icin_gereken_marj"] = float(max(-q[1], q[2]))
            if k in kartlar and hedef == "d_best_val":
                e["dogrulama_karar_json_ga95"] = [kartlar[k]["delta_rho_ga_alt"], kartlar[k]["delta_rho_ga_ust"]]
            tost[hedef][k] = e
    out = dict(not_="Aile-K betimsel; karar yok. Gözlenen güç (post-hoc) yerine MDE (Hoenig & Heisey 2001 eleştirisi).",
               rho_zy=rzy, N=N, R=R, izgara=DGRID.tolist(), mde_benzetim=mdes, tost_bootstrap=tost,
               z_carpan=dict(alpha05=za, holm_m4=zb))
    (OUT / "m1_mde.json").write_text(json.dumps(K.f(out), ensure_ascii=False, indent=1), encoding="utf-8")
    for h, v in tost.items():
        for k, e in v.items():
            print(f"{h} {k:5s} Δρ={e['delta_rho']:+.3f} GA90=[{e['ga90'][0]:+.3f},{e['ga90'][1]:+.3f}] SE={e['se_boot']:.3f} "
                  f"MDE_SE={e['mde80_se_alpha05']:.2f}/{e['mde80_se_holm_m4']:.2f} NI.1={e['ustun_olmama_d0.1']} NI.2={e['ustun_olmama_d0.2']} "
                  f"EQ.2={e['esdegerlik_d0.2']} gereken NI {e['ustun_olmama_icin_gereken_marj']:.2f} EQ {e['esdegerlik_icin_gereken_marj']:.2f}"
                  + (f" dog={e.get('dogrulama_karar_json_ga95')}" if 'dogrulama_karar_json_ga95' in e else ""))


if __name__ == "__main__":
    main()
