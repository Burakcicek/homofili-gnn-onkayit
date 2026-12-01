#!/usr/bin/env python
r"""h05_tahlil.py — H05 (F4 protokol kartı) çıktıları, ANALIZ-PLANI §9 ve kuyruk/h05-planetoid.beklenti.json
"_tahlil_on_kaydi" tanımlarıyla (sonuçlardan önce yazıldı). Yalnız VAL okunur (test K5'te).

Girdi: runs/ (kuyruk h05-planetoid, aşama 3, rc=0; ebeveyn k3-baseline-v4 Planetoid koşumları), sonuclar/hata-analizi/
delta_graf.csv + delta_split.csv (random20 hedefi), sonuclar/olculer_tam.csv, olculer_train.csv (K3), olculer_train_H05.csv,
sonuclar/ongorucu_H0x.csv + ongorucu_F3_H05.csv (§7-g).
Çıktı: sonuclar/delta_graf_H05.csv, sonuclar/delta_split_H05.csv, sonuclar/h05_sonuc.json
Kullanım: env\.venv\Scripts\python.exe varyantlar\_analiz\h05_tahlil.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
W = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(W / "scripts"))
import karar as K  # noqa: E402
from hata_analizi import OLCULER  # noqa: E402

PLANETOID = ("cora", "citeseer", "pubmed")
GNNS = ("gcn", "sage")
SON = W / "sonuclar"


def kosumlar(kuyruk: str, asama: int | None = None) -> pd.DataFrame:
    rows = []
    for d in (W / "runs").glob("*/"):
        cfg, done, info = d / "config.json", d / ".done", d / "run_info.json"
        if not (cfg.exists() and done.exists() and info.exists()):
            continue
        c = json.loads(cfg.read_text(encoding="utf-8"))
        if c.get("kuyruk") != kuyruk or (asama is not None and int(c.get("asama", 3)) != asama):
            continue
        j = json.loads(done.read_text(encoding="utf-8"))
        i = json.loads(info.read_text(encoding="utf-8"))
        if i["graf"] not in PLANETOID or i.get("katman_taramasi"):
            continue
        m = j.get("metrics") or {}
        rows.append(dict(run=c["run_id"], graf=i["graf"], model=i["model"], split=int(i["split"]), rc=j.get("rc"),
                         val=m.get("val_score"), katman=m.get("katman"), en_iyi_adim=m.get("en_iyi_adim"),
                         sure=m.get("egitim_sure_sn"), n_train=m.get("n_train"), sema=m.get("sema", "random20"),
                         ebeveyn=c.get("ebeveyn")))
    return pd.DataFrame(rows)


def ece_val(run: str) -> float:
    """15 kovalı ECE (K3.5 hata_analizi tanımı) — VAL düğümlerinde."""
    z = np.load(W / "runs" / run / "preds.npz")
    lg, y, va = z["logits"], z["y"], z["val_mask"]
    e = np.exp(lg - lg.max(1, keepdims=True))
    pr = e / e.sum(1, keepdims=True)
    c = lg.argmax(1) == y
    cf, cc = pr.max(1)[va], c[va]
    bins = np.minimum((cf * 15).astype(int), 14)
    return float(sum(abs(cc[bins == b].mean() - cf[bins == b].mean()) * (bins == b).mean() for b in np.unique(bins)))


def delta_tablo(R: pd.DataFrame, m_star: dict | None = None):
    """split düzeyi Δ_m ve Δ* (m* = argmax ort val, ya da verilen dondurulmuş m*)."""
    P = R.pivot_table(index=["graf", "split"], columns="model", values="val").reset_index()
    for m in GNNS:
        P[f"d_{m}_val"] = P[m] - P["resnet"]
    ms = {g: max(GNNS, key=lambda m: P[P.graf == g][m].mean()) for g in PLANETOID} if m_star is None else m_star
    P["gnn_secim"] = P.graf.map(ms)
    P["d_best_val"] = [r[f"d_{r.gnn_secim}_val"] for _, r in P.iterrows()]
    P["dn_best_val"] = [r.d_best_val / (100 - r.resnet) for _, r in P.iterrows()]
    return P, ms


def main():
    t0 = time.time()
    A = kosumlar("h05-planetoid", 3)
    assert len(A) == 45 and (A.rc == 0).all() and A.val.notna().all(), f"aşama 3 eksik/başarısız: {len(A)}"
    assert (A.sema == "strat602020").all()
    E = kosumlar("k3-baseline-v4")
    E = E[E.rc == 0]
    assert len(E) == 45
    # ebeveyn eşlemesi doğrulaması
    eb = E.set_index(["graf", "model", "split"]).run
    assert all(eb[(r.graf, r.model, r.split)] == r.ebeveyn for r in A.itertuples())

    # --- Δ tabloları
    Pn, ms_n = delta_tablo(A)                                   # birincil: m* yeni protokolde val ile
    Pf, _ = delta_tablo(A, {g: "sage" for g in PLANETOID})      # duyarlılık: dondurulmuş K3.5 m*
    S = pd.read_csv(K.HA / "delta_split.csv")
    G = pd.read_csv(K.HA / "delta_graf.csv").set_index("graf")
    S0 = S[S.graf.isin(PLANETOID)].set_index(["graf", "split"])
    Pn.to_csv(SON / "delta_split_H05.csv", index=False)

    grafsat, bulgu_i = {}, False
    tq = stats.t.ppf(0.975, df=4)
    for g in PLANETOID:
        a = Pn[Pn.graf == g].set_index("split").sort_index()
        f_ = Pf[Pf.graf == g].set_index("split").sort_index()
        r20 = S0.loc[g].sort_index()
        dd = a.d_best_val.values - r20.d_best_val.values
        dd_f = f_.d_best_val.values - r20.d_best_val.values
        sd_r20, sd_n = float(np.std(r20.d_best_val.values, ddof=1)), float(np.std(a.d_best_val.values, ddof=1))
        ss = max(sd_r20, sd_n)
        m_, se = float(dd.mean()), float(dd.std(ddof=1) / np.sqrt(len(dd)))
        ga = (m_ - tq * se, m_ + tq * se)
        kosul = bool(abs(m_) >= 2 * ss and (ga[0] > 0 or ga[1] < 0))
        bulgu_i |= kosul
        # ikincil: model başına val değişimi, en iyi adım, süre, ECE (val)
        mod = {}
        for m in ("resnet", *GNNS):
            n_ = A[(A.graf == g) & (A.model == m)].sort_values("split")
            o_ = E[(E.graf == g) & (E.model == m)].sort_values("split")
            mod[m] = dict(val_H05=float(n_.val.mean()), val_H05_std=float(n_.val.std(ddof=1)), val_random20=float(o_.val.mean()),
                          katman=int(n_.katman.iloc[0]), en_iyi_adim_H05=float(n_.en_iyi_adim.mean()),
                          en_iyi_adim_random20=float(o_.en_iyi_adim.mean()), en_iyi_adim_1000_orani_H05=float((n_.en_iyi_adim >= 950).mean()),
                          sure_H05=float(n_.sure.mean()), sure_random20=float(o_.sure.mean()),
                          ece_val_H05=float(np.mean([ece_val(r) for r in n_.run])),
                          ece_val_random20=float(np.mean([ece_val(r) for r in o_.run])))
        grafsat[g] = dict(m_star_H05=ms_n[g], d_star_val_random20=float(r20.d_best_val.mean()),
                          d_star_val_H05=float(a.d_best_val.mean()), d_star_val_H05_dondurulmus_sage=float(f_.d_best_val.mean()),
                          dd_star=m_, dd_star_ga=list(ga), dd_star_splitler=dd.tolist(),
                          dd_star_dondurulmus=float(dd_f.mean()),
                          split_std_random20=sd_r20, split_std_H05=sd_n, split_std=ss, esik_2std=2 * ss,
                          bulgu_kosulu_i=kosul, d_gcn_val_H05=float(a.d_gcn_val.mean()), d_sage_val_H05=float(a.d_sage_val.mean()),
                          dn_best_val_H05=float(a.dn_best_val.mean()), resnet_val_H05=float(a.resnet.mean()),
                          kart_beklenen_aralik={"cora": [6, 16], "citeseer": [1, 8], "pubmed": [-1, 4]}[g],
                          kart_aralikta=bool({"cora": 6, "citeseer": 1, "pubmed": -1}[g] <= a.d_best_val.mean()
                                             <= {"cora": 16, "citeseer": 8, "pubmed": 4}[g]),
                          modeller=mod)
    # delta_graf_H05.csv: 19 graf; Planetoid satırları yeni, diğerleri delta_graf.csv'den
    Gh = G[["d_best_val", "d_gcn_val", "d_sage_val", "dn_best_val", "gnn_secim", "aile", "metrik", "d_best_val_std"]].copy()
    for g in PLANETOID:
        a = Pn[Pn.graf == g]
        Gh.loc[g, ["d_best_val", "d_gcn_val", "d_sage_val", "dn_best_val", "d_best_val_std"]] = [
            a.d_best_val.mean(), a.d_gcn_val.mean(), a.d_sage_val.mean(), a.dn_best_val.mean(), a.d_best_val.std(ddof=1)]
        Gh.loc[g, "gnn_secim"] = ms_n[g]
    Gh["protokol"] = ["strat602020" if g in PLANETOID else "K3 (değişmedi)" for g in Gh.index]
    Gh.reset_index().to_csv(SON / "delta_graf_H05.csv", index=False)

    # --- (ii) R'deki 20 ölçünün ρ değişimi
    sg = K.S_G_PLAN
    Mtam, Mtr, _ = K.rakip_yukle(sg)
    T5 = pd.read_csv(SON / "olculer_train_H05.csv")
    M5 = T5.pivot_table(index="graf", columns="olcu", values="deger", aggfunc="mean")
    Mtr_n = Mtr.copy()
    for g in PLANETOID:
        for o in Mtr.columns:
            if o in M5.columns:
                Mtr_n.loc[g, o] = M5.loc[g, o]
    gl = list(G.index)
    y0, y1 = G.loc[gl, "d_best_val"].values.astype(float), Gh.loc[gl, "d_best_val"].values.astype(float)
    rho = {}
    for mod, M0, M1 in (("tam", Mtam, Mtam), ("train", Mtr, Mtr_n)):
        for o in OLCULER:
            x0, x1 = M0[o].reindex(gl).values.astype(float), M1[o].reindex(gl).values.astype(float)
            r0, r1 = K.spear(x0, y0), K.spear(x1, y1)
            rho[f"{mod}:{o}"] = dict(rho_K35=r0, rho_H05=r1, delta_rho=r1 - r0,
                                     n_K35=int((np.isfinite(x0) & np.isfinite(y0)).sum()), n_H05=int((np.isfinite(x1) & np.isfinite(y1)).sum()),
                                     rho_H05_yalniz_hedef=K.spear(x0, y1), rho_H05_yalniz_olcu=K.spear(x1, y0))
    maks_d = max(abs(v["delta_rho"]) for v in rho.values() if np.isfinite(v["delta_rho"]))
    def enb(keys, k):
        return max((kk for kk in keys if np.isfinite(rho[kk][k])), key=lambda kk: rho[kk][k])
    tum, trn = list(rho), [k for k in rho if k.startswith("train:")]
    kimlik = dict(R20_K35=enb(tum, "rho_K35"), R20_H05=enb(tum, "rho_H05"), train10_K35=enb(trn, "rho_K35"),
                  train10_H05=enb(trn, "rho_H05"))
    kimlik["degisti_R20"] = kimlik["R20_K35"] != kimlik["R20_H05"]
    kimlik["degisti_train10"] = kimlik["train10_K35"] != kimlik["train10_H05"]
    # NaN sayısı (B5): train ölçülerde Planetoid hücreleri
    T0a = pd.read_csv(SON / "olculer_train.csv", dtype={"split": str})
    T0a = T0a[T0a.graf.isin(PLANETOID) & T0a.split.isin([str(i) for i in range(5)])]
    T0 = T0a[T0a.olcu.isin(OLCULER)]
    T5o = T5[T5.olcu.isin(OLCULER)]
    tk0 = T0a[T0a.olcu == "train_kenar_sayisi"].groupby("graf").deger.mean()
    tk1 = T5[T5.olcu == "train_kenar_sayisi"].groupby("graf").deger.mean()
    nan = dict(K3_random20=int(T0.deger.isna().sum()), H05=int(T5o.deger.isna().sum()), hucre=int(len(T5o)),
               train_kenar_K3={g: float(tk0[g]) for g in PLANETOID}, train_kenar_H05={g: float(tk1[g]) for g in PLANETOID})

    # --- (§7-g) F3 kartları yeni hedef tablosunda (betimsel)
    F = pd.read_csv(SON / "ongorucu_F3_H05.csv", dtype={"split": str})
    F = F[F.split == "ort"].pivot(index="graf", columns="olcu", values="deger")
    z0, z1 = Mtr["h_kr"].reindex(gl).values.astype(float), Mtr_n["h_kr"].reindex(gl).values.astype(float)
    f3 = {}
    for kart, olcu in (("H01", "H01_dkr"), ("H02", "H02_dkr"), ("H03", "H03"), ("H04", "H04")):
        O = pd.read_csv(SON / f"ongorucu_{kart}.csv", dtype={"split": str})
        x0 = O[(O.olcu == olcu) & (O.split == "ort")].set_index("graf").deger.astype(float).reindex(gl)
        x1 = x0.copy()
        for g in PLANETOID:
            x1[g] = F.loc[g, olcu]
        x0, x1 = x0.values, x1.values
        f3[kart] = dict(olcu=olcu, rho_K4=K.spear(x0, y0), delta_rho_K4=K.spear(x0, y0) - abs(K.spear(z0, y0)),
                        rho_H05=K.spear(x1, y1), rho_rakip_H05=K.spear(z1, y1),
                        delta_rho_H05=K.spear(x1, y1) - abs(K.spear(z1, y1)))

    bulgu_ii = bool(maks_d >= 0.10)
    bulgu_iii = bool(kimlik["degisti_R20"])
    incele = bool(grafsat["cora"]["d_star_val_H05"] < 0 or grafsat["cora"]["d_star_val_H05"] > 30 or maks_d > 0.40)
    karar = "İNCELE" if incele else ("BULGU" if (bulgu_i or bulgu_ii or bulgu_iii) else "BULGU-YOK")
    out = dict(kart="H05", karar=karar, bulgu_i_dd_star=bulgu_i, bulgu_ii_rho_degisimi=bulgu_ii, bulgu_iii_kimlik=bulgu_iii,
               incele_tetik=incele, graflar=grafsat, rho_degisimi=rho, maks_abs_delta_rho=maks_d,
               rho_degisimi_010_ustu=sorted(k for k, v in rho.items() if np.isfinite(v["delta_rho"]) and abs(v["delta_rho"]) >= 0.10),
               en_iyi_rakip=kimlik, nan_B5=nan, f3_7g=f3, kosumlar=sorted(A.run), ebeveynler=sorted(E.run),
               sha256_delta_graf=K.sha256(K.HA / "delta_graf.csv"), sha256_olculer_train_H05=K.sha256(SON / "olculer_train_H05.csv"),
               zaman=time.strftime("%Y-%m-%d %H:%M:%S"), sure_sn=round(time.time() - t0, 1))
    (SON / "h05_sonuc.json").write_text(json.dumps(K.f(out), ensure_ascii=False, indent=1), encoding="utf-8")
    for g, v in grafsat.items():
        print(f"{g:9s} m*={v['m_star_H05']} Δ*_r20={v['d_star_val_random20']:.2f} Δ*_H05={v['d_star_val_H05']:.2f} "
              f"ΔΔ*={v['dd_star']:+.2f} [{v['dd_star_ga'][0]:+.2f},{v['dd_star_ga'][1]:+.2f}] 2std={v['esik_2std']:.2f} "
              f"koşul={v['bulgu_kosulu_i']} kart_aralik={v['kart_aralikta']}")
    for k, v in sorted(rho.items(), key=lambda kv: -abs(kv[1]["delta_rho"] if np.isfinite(kv[1]["delta_rho"]) else 0)):
        print(f"  {k:16s} ρ_K35={v['rho_K35']:+.3f} ρ_H05={v['rho_H05']:+.3f} Δρ={v['delta_rho']:+.3f}")
    print("kimlik", kimlik, "NaN", {k: nan[k] for k in ("K3_random20", "H05", "hucre")})
    print("F3 §7-g", json.dumps(K.f(f3), ensure_ascii=False))
    print(f"[h05_tahlil] KARAR {karar} (i={bulgu_i}, ii={bulgu_ii} maks|Δρ|={maks_d:.3f}, iii={bulgu_iii}, incele={incele})")


if __name__ == "__main__":
    main()
