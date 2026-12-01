#!/usr/bin/env python
r"""K6 hakem revizyonu (tur 1) — M3 plasebo: protokol-İÇİ gürültü tabanı (GPU'suz; Aile-K BETİMSEL, karar üretmez).

Soru: H05'te (Planetoid random20 -> strat602020) 20 rakip ölçünün ρ(·, Δ*_val)'sı 8/20'sinde |Δρ| ≥ 0.10 oynadı (maks
0.219). Aynı şemada (random20) yalnız split örneklemesi değişince ne kadar oynar?

Yöntem: mevcut K3 koşumlarının split düzeyi tablosu (hata-analizi/delta_split.csv; val) ve split düzeyi train-modu
ölçüleri (olculer_train.csv) alt kümelere bölünür. Bir alt küme S için graf g'nin hedefi = S üzerinde m*(S)'nin (val
ortalaması en yüksek GNN; H05 ile aynı yeniden seçim kuralı) Δ_val ortalaması; train ölçüleri = S üzerinde NaN-dışı
ortalama (karar.rakip_yukle ile aynı); tam-mod ölçüleri sabit (H05'teki gibi yalnız hedef değişir).
  P-a (H05-eşi; birincil): yalnız Planetoid 3 grafı {3 split} vs {kalan 2 split}; diğer 16 graf tam S_g (H05'te de
        yalnız Planetoid değişti). Her grafın bölüntüsü bağımsız: 10³ = 1000 kombinasyonun tamamı.
  P-b (tüm graflar): her graf bağımsız rastgele 3/2 bölüntü (10 split'liler 6/4), 2000 çekiliş.
  P-c (bootstrap; Planetoid): her Planetoid grafı için iki bağımsız split-bootstrap örneği (5'ten 5, iadeli), 2000 çekiliş.
Δρ = ρ(B) − ρ(A) her ölçü için. H05 gözlemi: h05_sonuc.json (rho_degisimi). Ayrıca H02 ve (i) Δρ'sının (rakibe fark)
plasebo altındaki değişimi (H05 gözlenen: H02 0.130 -> 0.059, (i) 0.372 -> 0.339).
Sınırlılık: P-a/P-b'de alt küme 3 ve 2 split -> fark varyansı σ²(1/3+1/2) = 0.83σ², H05'in 5'e 5'i 0.40σ²: taban
YÜKSEK (muhafazakâr). P-c (bootstrap) ≈ 0.32σ²: hafif liberal. Gerçek taban ikisinin arasında beklenir.
Çıktı: sonuclar/k6_hakem/m3_plasebo.json, m3_plasebo_olcu.csv
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import karar as K  # noqa: E402
from hata_analizi import OLCULER  # noqa: E402

OUT = K.SON / "k6_hakem"
PLAN = ("cora", "citeseer", "pubmed")
SEED = 20261020
ESIK = 0.10


def main():
    t0 = time.time()
    kil = K.kilit_denetle(None)
    assert not kil["kilitli_dosya_sorun"], kil
    G = pd.read_csv(K.HA / "delta_graf.csv").set_index("graf")
    gl = list(G.index)
    S = pd.read_csv(K.HA / "delta_split.csv")
    Mtam, _, Tr = K.rakip_yukle(K.S_G_PLAN)
    Tr = Tr[Tr.olcu.isin(OLCULER)]
    TRV = {o: Tr[Tr.olcu == o].pivot(index="graf", columns="split", values="deger") for o in OLCULER}  # graf × split
    tam = {o: Mtam[o].reindex(gl).values.astype(float) for o in OLCULER}
    sg = {g: sorted(K.S_G_PLAN[g]) for g in gl}
    Sg = {g: S[S.graf == g].set_index("split").sort_index() for g in gl}
    # öngörücüler (split düzeyi): H02 ve (i)
    def ong_split(dosya, olcu):
        O = pd.read_csv(K.SON / dosya, dtype={"split": str})
        O = O[(O.olcu == olcu) & (O.split != "ort")]
        return O.assign(split=O.split.astype(int)).pivot(index="graf", columns="split", values="deger")
    PH02, Pi = ong_split("ongorucu_H02.csv", "H02_dkr"), ong_split("ongorucu_H02abl.csv", "H02abl_i_dkr")

    def tablo(alt: dict, mstar_sabit=False):
        """alt: graf -> split listesi. Döner: y (19), ölçü vektörleri (20), H02, (i), rakip."""
        y = np.empty(len(gl))
        for j, g in enumerate(gl):
            d = Sg[g].loc[alt[g]]
            if mstar_sabit:
                m = G.loc[g, "gnn_secim"]
            else:
                m = "gcn" if d.gcn_val.mean() > d.sage_val.mean() else "sage"
            y[j] = d[f"d_{m}_val"].mean()
        X = {}
        for o in OLCULER:
            X[f"tam:{o}"] = tam[o]
            X[f"train:{o}"] = np.array([np.nanmean(TRV[o].loc[g, alt[g]].values) if np.isfinite(TRV[o].loc[g, alt[g]].values).any()
                                        else np.nan for g in gl])
        h02 = np.array([PH02.loc[g, alt[g]].mean() for g in gl])
        ii = np.array([Pi.loc[g, alt[g]].mean() for g in gl])
        return y, X, h02, ii

    def rho_hepsi(alt, mstar_sabit=False):
        y, X, h02, ii = tablo(alt, mstar_sabit)
        r = {k: K.spear(v, y) for k, v in X.items()}
        nn = {k: int((np.isfinite(v) & np.isfinite(y)).sum()) for k, v in X.items()}
        z = X["train:h_kr"]
        rz = K.spear(z, y)
        return r, nn, dict(H02=K.spear(h02, y) - abs(rz), i=K.spear(ii, y) - abs(rz), rakip=rz)

    # doğrulama: tam S_g ile K3.5 ρ'ları (h05_sonuc.json rho_K35) yeniden üretilmeli
    h5 = json.loads((K.SON / "h05_sonuc.json").read_text(encoding="utf-8"))
    r0, n0, f0 = rho_hepsi(sg)
    dog = max(abs(r0[k] - h5["rho_degisimi"][k]["rho_K35"]) for k in r0)
    assert dog < 1e-9, dog
    olc = sorted(r0)
    gozlenen = np.array([h5["rho_degisimi"][k]["delta_rho"] for k in olc])
    goz = dict(sayi_010=int((np.abs(gozlenen) >= ESIK).sum()), maks=float(np.abs(gozlenen).max()),
               medyan=float(np.median(np.abs(gozlenen))), ort=float(np.mean(np.abs(gozlenen))),
               H02_delta_degisim=h5["f3_7g"]["H02"]["delta_rho_H05"] - h5["f3_7g"]["H02"]["delta_rho_K4"],
               rakip_rho_degisim=h5["rho_degisimi"]["train:h_kr"]["delta_rho"])
    E = json.loads((K.SON / "k5_abl_i_denetim.json").read_text(encoding="utf-8"))["e_H05_protokol"]["i"]
    goz["i_delta_degisim"] = E["delta_rho_H05"] - E["delta_rho_K4"]

    rng = np.random.default_rng(SEED)
    bol3 = [tuple(c) for c in itertools.combinations(range(5), 3)]

    def ozet(D, NN, F):
        """D: çekiliş × 20 Δρ; NN: aynı boyutta min(n_A, n_B); F: çekiliş × 3 (H02, i, rakip değişimleri)."""
        A_ = np.abs(D)
        tam19 = NN == 19
        say = (A_ >= ESIK).sum(1)
        mk = np.nanmax(A_, 1)
        md = np.nanmedian(A_, 1)
        say19 = np.where(tam19, A_ >= ESIK, False).sum(1)
        o = dict(cekilis=int(D.shape[0]),
                 sayi_010=dict(medyan=float(np.median(say)), q95=float(np.percentile(say, 95)), maks=int(say.max()),
                               P_ge_gozlenen=float((say >= goz["sayi_010"]).mean()), ort=float(say.mean())),
                 maks_abs=dict(medyan=float(np.median(mk)), q95=float(np.percentile(mk, 95)),
                               P_ge_gozlenen=float((mk >= goz["maks"] - 1e-12).mean())),
                 medyan_abs=dict(medyan=float(np.median(md)), q95=float(np.percentile(md, 95)),
                                 P_ge_gozlenen=float((md >= goz["medyan"]).mean())),
                 havuz_abs=dict(medyan=float(np.nanmedian(A_)), q90=float(np.nanpercentile(A_, 90)),
                                q95=float(np.nanpercentile(A_, 95)), pay_ge_010=float(np.nanmean(A_ >= ESIK))),
                 n_dusen_hucre_payi=float((~tam19).mean()),
                 sayi_010_yalniz_n19=dict(medyan=float(np.median(say19)), q95=float(np.percentile(say19, 95)),
                                          P_ge_gozlenen=float((say19 >= goz["sayi_010"]).mean())),
                 H02_delta_degisim=dict(medyan_abs=float(np.median(np.abs(F[:, 0]))), q95_abs=float(np.percentile(np.abs(F[:, 0]), 95)),
                                        P_abs_ge_gozlenen=float((np.abs(F[:, 0]) >= abs(goz["H02_delta_degisim"])).mean())),
                 i_delta_degisim=dict(medyan_abs=float(np.median(np.abs(F[:, 1]))), q95_abs=float(np.percentile(np.abs(F[:, 1]), 95)),
                                      P_abs_ge_gozlenen=float((np.abs(F[:, 1]) >= abs(goz["i_delta_degisim"])).mean())),
                 rakip_rho_degisim=dict(medyan_abs=float(np.median(np.abs(F[:, 2]))), q95_abs=float(np.percentile(np.abs(F[:, 2]), 95))),
                 olcu_q95_abs={k: float(np.nanpercentile(A_[:, i], 95)) for i, k in enumerate(olc)})
        o["gozlenen_kendi_q95_ustu"] = int(sum(abs(gozlenen[i]) > o["olcu_q95_abs"][k] for i, k in enumerate(olc)))
        return o

    def cek(alt_A, alt_B, mstar_sabit=False):
        rA, nA, fA = rho_hepsi(alt_A, mstar_sabit)
        rB, nB, fB = rho_hepsi(alt_B, mstar_sabit)
        return (np.array([rB[k] - rA[k] for k in olc]), np.array([min(nA[k], nB[k]) for k in olc]),
                np.array([fB[k] - fA[k] for k in ("H02", "i", "rakip")]))

    sonuc = {}
    # P-a: Planetoid, tüm 1000 kombinasyon
    for etiket, sabit in (("P_a_planetoid_3v2", False), ("P_a_planetoid_3v2_mstar_sabit", True)):
        D, NN, F = [], [], []
        for kom in itertools.product(range(10), repeat=3):
            A_, B_ = dict(sg), dict(sg)
            for g, k in zip(PLAN, kom):
                A_[g] = list(bol3[k]); B_[g] = [s for s in range(5) if s not in bol3[k]]
            d, nn, f = cek(A_, B_, sabit)
            D.append(d); NN.append(nn); F.append(f)
        sonuc[etiket] = ozet(np.array(D), np.array(NN), np.array(F))
        if not sabit:
            Da = np.array(D)
    # P-b: tüm graflar
    D, NN, F = [], [], []
    for _ in range(2000):
        A_, B_ = {}, {}
        for g in gl:
            s = np.array(sg[g])
            p = rng.permutation(s.size)
            k = int(round(0.6 * s.size))
            A_[g], B_[g] = sorted(s[p[:k]].tolist()), sorted(s[p[k:]].tolist())
        d, nn, f = cek(A_, B_)
        D.append(d); NN.append(nn); F.append(f)
    sonuc["P_b_tum_graflar_60_40"] = ozet(np.array(D), np.array(NN), np.array(F))
    # P-c: Planetoid split-bootstrap
    D, NN, F = [], [], []
    for _ in range(2000):
        A_, B_ = dict(sg), dict(sg)
        for g in PLAN:
            A_[g] = rng.integers(0, 5, 5).tolist(); B_[g] = rng.integers(0, 5, 5).tolist()
        d, nn, f = cek(A_, B_)
        D.append(d); NN.append(nn); F.append(f)
    sonuc["P_c_planetoid_bootstrap"] = ozet(np.array(D), np.array(NN), np.array(F))

    # Planetoid split-düzeyi hedef gürültüsü (bilgi)
    gur = {g: dict(d_best_val_split=Sg[g].d_best_val.round(3).tolist(), sd=float(Sg[g].d_best_val.std(ddof=1)),
                   H05_dd_star=h5["graflar"][g]["dd_star"]) for g in PLAN}
    out = dict(not_="Aile-K betimsel plasebo; karar yok. Hedef Δ*_val (K3 random20 koşumları); yeni GPU koşumu yok.",
               esik=ESIK, gozlenen_H05=goz, gozlenen_H05_olcu=dict(zip(olc, gozlenen.tolist())),
               dogrulama_tam_Sg_max_fark=dog, planetoid_hedef_gurultu=gur, plasebo=sonuc,
               varyans_orani=dict(P_a_P_b="σ²(1/3+1/2)=0.833σ² (H05 5'e 5: 0.400σ²) -> ×2.08, muhafazakâr",
                                  P_c="≈ 2·(4/5)·σ²/5 = 0.32σ² -> ×0.80, hafif liberal"),
               sure_sn=round(time.time() - t0, 1), zaman=time.strftime("%Y-%m-%d %H:%M:%S"))
    OUT.mkdir(exist_ok=True)
    (OUT / "m3_plasebo.json").write_text(json.dumps(K.f(out), ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [dict(olcu=k, rho_K35=r0[k], delta_rho_H05=gozlenen[i],
                 **{f"q95_abs_{e}": sonuc[e]["olcu_q95_abs"][k] for e in sonuc}) for i, k in enumerate(olc)]
    pd.DataFrame(rows).to_csv(OUT / "m3_plasebo_olcu.csv", index=False)
    print(json.dumps(K.f(dict(goz=goz, **{e: {kk: v[kk] for kk in ("sayi_010", "maks_abs", "medyan_abs", "H02_delta_degisim",
                                                                   "gozlenen_kendi_q95_ustu", "n_dusen_hucre_payi")}
                                          for e, v in sonuc.items()})), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
