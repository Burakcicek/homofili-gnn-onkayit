#!/usr/bin/env python
r"""K3.5 hata analizi — 7.6 "Homofili ölçüsü -> GNN performansı" (deney-tahlilci, hata-analizi modu).

Yalnız OKUR (runs/*, sonuclar/olculer_*.csv, data/ yükleyici); rakip koda (rakip_*.py, homofili_olculer.py) dokunmaz.
Yeniden üretim (workspace kökünden):
    $env:PYTHONIOENCODING='utf-8'
    env\.venv\Scripts\python.exe scripts\hata_analizi.py            # varsayılan B=5000, tüm graflarda düğüm kovaları
Çıktı: sonuclar/hata-analizi/*.csv + ozet.json  (rapor: sonuclar/hata-analizi.md elle yazılır, sayılar buradan).

Tanımlar (notlar/literatur-cipa.md §4–§5):
  Δ_g   = skor(GNN g) − skor(ResNet), aynı split (puan; accuracy veya ROC AUC, %).
  Δ*    = val-ortalaması yüksek olan GNN (graf başına, GCN/SAGE arasında) − ResNet  [H01 kartındaki Δ* tanımı].
  Δnorm = Δ / (100 − ResNet)  (kalan hata payına göre).
  Hem val hem test üzerinden hesaplanır. K4 seçimleri VAL ile yapılır; TEST yalnız raporlama içindir.
Ana analize giren koşumlar: config.asama == 3, .done rc == 0, run_info.katman_taramasi == False.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression

W = Path(__file__).resolve().parents[1]
OUT = W / "sonuclar" / "hata-analizi"
SEED = 20261019

OLCULER = ["h_edge", "h_node", "h_class", "h_adj", "li_edge", "li_node", "h_unb", "h_agg", "h_kr", "h_gnb"]
GNNS = ["gcn", "sage"]
AILE = {
    "roman-empire": "platonov-yeni", "amazon-ratings": "platonov-yeni", "minesweeper": "platonov-yeni",
    "tolokers": "platonov-yeni", "questions": "platonov-yeni",
    "chameleon-filtered": "platonov-filtered", "squirrel-filtered": "platonov-filtered",
    "cora": "planetoid", "citeseer": "planetoid", "pubmed": "planetoid",
    "texas": "webkb", "cornell": "webkb", "wisconsin": "webkb",
    "actor": "actor", "amazon-computers": "amazon-copurchase", "amazon-photo": "amazon-copurchase",
    "coauthor-cs": "coauthor", "coauthor-physics": "coauthor", "wikics": "wikics",
}
H_KOVALAR = [-0.001, 0.2, 0.4, 0.6, 0.8, 1.0]
H_ETIKET = ["[0,0.2]", "(0.2,0.4]", "(0.4,0.6]", "(0.6,0.8]", "(0.8,1]"]
D_KOVALAR = [0, 1, 3, 7, 15, 31, 10**9]
D_ETIKET = ["1", "2-3", "4-7", "8-15", "16-31", "32+"]


def _j(p: Path):
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


# --------------------------------------------------------------------------------------------- koşumlar
def kosumlar() -> pd.DataFrame:
    rows = []
    for d in sorted((W / "runs").iterdir()):
        if not d.is_dir() or d.name == "kuyruklar":
            continue
        c, dn, ri = _j(d / "config.json"), _j(d / ".done"), _j(d / "run_info.json")
        if not c or not dn or not ri:
            rows.append(dict(run=d.name, eksik=True))
            continue
        m = dn.get("metrics") or {}
        rows.append(dict(
            run=d.name, eksik=False, kuyruk=c.get("kuyruk"), asama=c.get("asama"), rc=dn.get("rc"),
            graf=ri["graf"], model=ri["model"], split=int(ri["split"]), katman=int(ri["katman"]),
            tarama=bool(ri.get("katman_taramasi")), metrik=ri.get("metrik"),
            val=m.get("val_score"), test=m.get("test_score"), adim=m.get("adim_sayisi"),
            en_iyi_adim=m.get("en_iyi_adim"), sure_sn=m.get("egitim_sure_sn"),
            bellek_mb=m.get("gpu_tepe_bellek_mb"), C=ri.get("num_classes"), n=ri.get("num_nodes"),
            preds=(d / "preds.npz").exists()))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- korelasyon
def _rank_rows(a: np.ndarray) -> np.ndarray:
    return stats.rankdata(a, axis=-1)


def _pearson_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = x - x.mean(-1, keepdims=True)
    y = y - y.mean(-1, keepdims=True)
    den = np.sqrt((x * x).sum(-1) * (y * y).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (x * y).sum(-1) / den, np.nan)


def _kendall_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """tau-b, satır başına (B, n)."""
    n = x.shape[-1]
    iu = np.triu_indices(n, 1)
    sx = np.sign(x[..., :, None] - x[..., None, :])[..., iu[0], iu[1]]
    sy = np.sign(y[..., :, None] - y[..., None, :])[..., iu[0], iu[1]]
    den = np.sqrt((sx * sx).sum(-1) * (sy * sy).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (sx * sy).sum(-1) / den, np.nan)


def kor(x, y, B=0, rng=None, idx=None) -> dict:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    n = len(x)
    r = dict(n=n)
    if n < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return r
    s = stats.spearmanr(x, y)
    p = stats.pearsonr(x, y)
    k = stats.kendalltau(x, y)
    r.update(spearman=s.statistic, p_spearman=s.pvalue, pearson=p.statistic, p_pearson=p.pvalue,
             kendall=k.statistic, p_kendall=k.pvalue)
    if B:
        if idx is None or idx.shape[1] != n:
            idx = rng.integers(0, n, size=(B, n))
        xb, yb = x[idx], y[idx]
        sp = _pearson_rows(_rank_rows(xb), _rank_rows(yb))
        pe = _pearson_rows(xb, yb)
        ke = _kendall_rows(xb, yb)
        for ad, v in (("spearman", sp), ("pearson", pe), ("kendall", ke)):
            v = v[~np.isnan(v)]
            r[f"{ad}_ga_alt"], r[f"{ad}_ga_ust"] = np.percentile(v, [2.5, 97.5])
        r["boot_gecerli"] = int((~np.isnan(sp)).sum())
    return r


def kismi_spearman(x, y, Z) -> float:
    """Sıra-tabanlı kısmi korelasyon: x, y, Z sıralanır; Z'ye OLS artıkları arasında Pearson."""
    x = stats.rankdata(x)
    y = stats.rankdata(y)
    Z = np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z[:, None]
    Z = np.column_stack([stats.rankdata(Z[:, j]) for j in range(Z.shape[1])])
    A = np.column_stack([np.ones(len(x)), Z])
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    d = np.sqrt((rx @ rx) * (ry @ ry))
    return float(rx @ ry / d) if d > 0 else np.nan


def kismi_boot(x, y, Z, B, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    Z = np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z[:, None]
    n = len(x)
    v = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if np.ptp(x[i]) == 0 or np.ptp(y[i]) == 0:
            continue
        v.append(kismi_spearman(x[i], y[i], Z[i]))
    v = np.array(v)
    v = v[~np.isnan(v)]
    return np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)


# --------------------------------------------------------------------------------------------- LOO öngörü
def loo_isotonik(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    pred = np.full(len(x), np.nan)
    for i in range(len(x)):
        m = np.ones(len(x), bool)
        m[i] = False
        ir = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x[m], y[m])
        pred[i] = ir.predict([x[i]])[0]
    return pred


def loo_karar(x, ypos):
    """Kural 'GNN faydalı (Δ>0) ⇔ ölçü > t'; t, dışarıda bırakılan graf hariç doğruluğu en çok yapan eşik."""
    x = np.asarray(x, float)
    ypos = np.asarray(ypos, bool)
    dogru = 0
    for i in range(len(x)):
        m = np.ones(len(x), bool)
        m[i] = False
        xs = np.sort(np.unique(x[m]))
        adaylar = np.concatenate([[xs[0] - 1], (xs[:-1] + xs[1:]) / 2, [xs[-1] + 1]])
        acc = [((x[m] > t) == ypos[m]).mean() for t in adaylar]
        t = adaylar[int(np.argmax(acc))]
        dogru += int((x[i] > t) == ypos[i])
    return dogru


# --------------------------------------------------------------------------------------------- ana
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--dugum-graflar", default="all")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    ozet: dict = {"seed": SEED, "B": a.B}

    # ---- 1. koşum envanteri
    R = kosumlar()
    R.to_csv(OUT / "kosum_envanteri.csv", index=False)
    ana = R[(R.eksik == False) & (R.asama == 3) & (R.rc == 0) & (R.tarama == False)].copy()  # noqa: E712
    dup = ana.groupby(["graf", "model", "split"]).size()
    assert dup.max() == 1, f"çift koşum: {dup[dup > 1]}"
    kapsam = ana.pivot_table(index="graf", columns="model", values="split", aggfunc="count").fillna(0).astype(int)
    kapsam.to_csv(OUT / "kapsam_graf_model.csv")
    ozet["kosum_toplam"] = int(len(R))
    ozet["kosum_ana"] = int(len(ana))
    ozet["kosum_dagilim"] = {f"{k}|a{s}|tarama={t}|rc={rc}": int(v) for (k, s, t, rc), v in
                             R[R.eksik == False].groupby(["kuyruk", "asama", "tarama", "rc"]).size().items()}  # noqa: E712
    ozet["gat_asama3"] = int((ana.model == "gat").sum())
    ozet["gat_diger"] = R[(R.eksik == False) & (R.model == "gat")][["kuyruk", "asama", "graf", "split", "katman", "adim"]] \
        .astype(str).values.tolist()  # noqa: E712
    ozet["katman"] = {f"{g}|{m}": sorted(map(int, v)) for (g, m), v in ana.groupby(["graf", "model"]).katman.unique().items()}
    ozet["metrik"] = ana.groupby("graf").metrik.first().to_dict()

    # ---- 2. split-eşli Δ
    P = ana.pivot_table(index=["graf", "split"], columns="model", values=["val", "test"])
    S = pd.DataFrame(index=P.index)
    for s in ("val", "test"):
        S[f"resnet_{s}"] = P[(s, "resnet")]
        for g in GNNS:
            S[f"{g}_{s}"] = P[(s, g)]
            S[f"d_{g}_{s}"] = P[(s, g)] - P[(s, "resnet")]
            S[f"dn_{g}_{s}"] = S[f"d_{g}_{s}"] / (100.0 - P[(s, "resnet")])
    S = S.reset_index()
    # Δ*: graf başına val ortalaması yüksek GNN (val ile seçim; test sızmaz)
    secim = {}
    for gr, sub in S.groupby("graf"):
        secim[gr] = max(GNNS, key=lambda g: sub[f"{g}_val"].mean())
    S["gnn_secim"] = S.graf.map(secim)
    for s in ("val", "test"):
        S[f"d_best_{s}"] = [r[f"d_{r.gnn_secim}_{s}"] for _, r in S.iterrows()]
        S[f"dn_best_{s}"] = [r[f"dn_{r.gnn_secim}_{s}"] for _, r in S.iterrows()]
    S["metrik"] = S.graf.map(ozet["metrik"])
    S["aile"] = S.graf.map(AILE)
    S.to_csv(OUT / "delta_split.csv", index=False)

    hedefler = [f"{p}_{g}_{s}" for s in ("val", "test") for p in ("d", "dn") for g in ("gcn", "sage", "best")]
    G = S.groupby("graf").agg(**{h: (h, "mean") for h in hedefler},
                              **{f"{h}_std": (h, "std") for h in ("d_gcn_test", "d_sage_test", "d_best_test", "d_best_val")},
                              resnet_val=("resnet_val", "mean"), resnet_test=("resnet_test", "mean"),
                              gcn_test=("gcn_test", "mean"), sage_test=("sage_test", "mean"),
                              gcn_val=("gcn_val", "mean"), sage_val=("sage_val", "mean"),
                              n_split=("split", "count"))
    G["gnn_secim"] = pd.Series(secim)
    G["aile"] = pd.Series(AILE)
    G["metrik"] = pd.Series(ozet["metrik"])
    # split-eşli işaret testi (bilgi): Δ*_test ortalaması 0'dan farklı mı (eşleştirilmiş t, n_split)
    pt = {}
    for gr, sub in S.groupby("graf"):
        v = sub["d_best_test"].values
        pt[gr] = stats.ttest_1samp(v, 0.0).pvalue if len(v) > 1 and np.std(v) > 0 else np.nan
    G["p_dbest_test_t"] = pd.Series(pt)

    # ---- 3. graf özellikleri (karıştırıcılar) — preds.npz (ResNet) + yükleyici
    sys.path.insert(0, str(W / "scripts"))
    import veri_yukle as V  # noqa: E402

    ozellik, kenar = {}, {}
    for gr in G.index:
        data, _, _, _, _ = V.load_graph(gr, 0)
        ei = data.edge_index.numpy()
        y = data.y.numpy()
        n = int(data.num_nodes)
        kenar[gr] = (ei, y, n)
        cnt = np.bincount(y)
        p = cnt / cnt.sum()
        H = -(p[p > 0] * np.log(p[p > 0])).sum()
        trf = []
        for _, r in ana[(ana.graf == gr) & (ana.model == "resnet")].iterrows():
            z = np.load(W / "runs" / r.run / "preds.npz")
            trf.append(z["train_mask"].sum() / n)
        ozellik[gr] = dict(n=n, log10_n=np.log10(n), kenar_yonsuz=ei.shape[1] // 2, ort_derece=ei.shape[1] / n,
                           C=len(cnt), entropi_norm=H / np.log(len(cnt)), cogunluk_orani=p.max(),
                           maks_min=cnt.max() / max(cnt.min(), 1), oznitelik=int(data.x.shape[1]),
                           etiket_orani=float(np.mean(trf)), log10_etiket_orani=float(np.log10(np.mean(trf))))
        V.clear_cache()
        del data
    F = pd.DataFrame(ozellik).T
    G = G.join(F)
    sans = np.where(G.metrik == "roc_auc", 50.0, 100.0 * G.cogunluk_orani.astype(float))
    G["resnet_test_norm"] = (G.resnet_test - sans) / (100.0 - sans)
    G["resnet_val_norm"] = (G.resnet_val - sans) / (100.0 - sans)
    G["auc_mi"] = (G.metrik == "roc_auc").astype(int)

    # ---- 4. ölçüler: tam (tüm etiketler) + train (yalnız eğitim etiketi; koşulan split'lerin ortalaması)
    T = pd.read_csv(W / "sonuclar" / "olculer_tam.csv")
    Mtam = T.pivot(index="graf", columns="olcu", values="deger")[OLCULER]
    Tr = pd.read_csv(W / "sonuclar" / "olculer_train.csv")
    Tr = Tr[Tr.split.astype(str).str.isdigit()].copy()
    Tr["split"] = Tr.split.astype(int)
    kosulan = ana[ana.model == "resnet"].groupby("graf").split.apply(set).to_dict()
    Tr = Tr[[s in kosulan.get(g, set()) for g, s in zip(Tr.graf, Tr.split)]]
    Mtr = Tr.pivot_table(index="graf", columns="olcu", values="deger", aggfunc="mean")
    nan_say = Tr[Tr.olcu.isin(OLCULER)].assign(nan=lambda d: d.deger.isna()).groupby(["graf", "olcu"]).nan.sum()
    nan_say = nan_say[nan_say > 0]
    ozet["train_olcu_nan"] = {f"{g}|{o}": int(v) for (g, o), v in nan_say.items()}
    trk = Tr[Tr.olcu == "train_kenar_sayisi"].groupby("graf").deger.agg(["min", "mean", "max"])
    G = G.join(trk.rename(columns=lambda c: f"train_kenar_{c}"))
    Mtr = Mtr[OLCULER]
    Mtam.add_prefix("tam_").join(Mtr.add_prefix("train_")).to_csv(OUT / "olculer_graf.csv")
    G.to_csv(OUT / "delta_graf.csv")

    # ---- 5. korelasyonlar (graflar arası) + bootstrap GA
    gr_list = list(G.index)
    n = len(gr_list)
    idx = rng.integers(0, n, size=(a.B, n))
    rows = []
    for mod, M in (("tam", Mtam), ("train", Mtr)):
        for o in OLCULER:
            x = M.loc[gr_list, o].values
            for h in hedefler:
                r = kor(x, G[h].values, B=a.B, idx=idx if not np.isnan(x).any() else None, rng=rng)
                rows.append(dict(mod=mod, olcu=o, hedef=h, **r))
    K = pd.DataFrame(rows)
    K.to_csv(OUT / "korelasyon.csv", index=False)

    # en iyi ölçü vs diğerleri: eşleştirilmiş bootstrap Δρ (birincil hedefler)
    rows = []
    for mod, M in (("tam", Mtam), ("train", Mtr)):
        for h in ("d_best_test", "d_best_val", "dn_best_test", "d_gcn_test", "d_sage_test"):
            y = G[h].values
            yr = _rank_rows(y[idx])
            rhos = {o: _pearson_rows(_rank_rows(M.loc[gr_list, o].values[idx]), yr) for o in OLCULER}
            nokta = {o: stats.spearmanr(M.loc[gr_list, o].values, y).statistic for o in OLCULER}
            eniyi = max(nokta, key=lambda o: nokta[o])
            for o in OLCULER:
                if o == eniyi:
                    continue
                dlt = rhos[eniyi] - rhos[o]
                dlt = dlt[~np.isnan(dlt)]
                rows.append(dict(mod=mod, hedef=h, eniyi=eniyi, rho_eniyi=nokta[eniyi], diger=o, rho_diger=nokta[o],
                                 d_rho=nokta[eniyi] - nokta[o], ga_alt=np.percentile(dlt, 2.5),
                                 ga_ust=np.percentile(dlt, 97.5), p_tek=float((dlt <= 0).mean())))
    pd.DataFrame(rows).to_csv(OUT / "eniyi_vs_diger_bootstrap.csv", index=False)

    # ---- 6. karıştırıcılar: Δ ve ölçülerin karıştırıcılarla ilişkisi; kısmi korelasyon
    KAR = ["log10_etiket_orani", "resnet_test_norm", "resnet_val_norm", "log10_n", "C", "entropi_norm",
           "ort_derece", "auc_mi"]
    rows = []
    for kv in KAR:
        for h in ("d_best_test", "d_best_val", "d_gcn_test", "d_sage_test", "dn_best_test"):
            r = kor(G[kv].astype(float).values, G[h].values)
            rows.append(dict(x=kv, y=h, **r))
        for o in OLCULER:
            r = kor(G[kv].astype(float).values, Mtam.loc[gr_list, o].values)
            rows.append(dict(x=kv, y=f"tam_{o}", **r))
    pd.DataFrame(rows).to_csv(OUT / "karistirici_korelasyon.csv", index=False)

    kontrol_setleri = {
        "etiket_orani": ["log10_etiket_orani"],
        "resnet_norm": ["resnet_test_norm"],
        "etiket+resnet": ["log10_etiket_orani", "resnet_test_norm"],
        "log_n": ["log10_n"], "C": ["C"], "entropi": ["entropi_norm"], "auc_mi": ["auc_mi"],
    }
    rows = []
    for mod, M in (("tam", Mtam), ("train", Mtr)):
        for o in OLCULER:
            x = M.loc[gr_list, o].values
            if np.isnan(x).any():
                continue
            for h in ("d_best_test", "d_best_val", "d_gcn_test", "d_sage_test"):
                y = G[h].values
                rec = dict(mod=mod, olcu=o, hedef=h, rho_ham=stats.spearmanr(x, y).statistic)
                for ad, cols in kontrol_setleri.items():
                    Z = G[cols].astype(float).values
                    if ad == "resnet_norm" and h.endswith("_val"):
                        Z = G[["resnet_val_norm"]].astype(float).values
                    if ad == "etiket+resnet" and h.endswith("_val"):
                        Z = G[["log10_etiket_orani", "resnet_val_norm"]].astype(float).values
                    rec[f"kismi_{ad}"] = kismi_spearman(x, y, Z)
                    if ad in ("etiket_orani", "etiket+resnet") and h in ("d_best_test", "d_best_val"):
                        lo, hi = kismi_boot(x, y, Z, min(a.B, 2000), rng)
                        rec[f"kismi_{ad}_ga_alt"], rec[f"kismi_{ad}_ga_ust"] = lo, hi
                rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT / "kismi_korelasyon.csv", index=False)

    # ---- 7. artık analizi (LOO izotonik, artan yön ön-belirli) + LOO karar doğruluğu
    rows, karar = [], []
    for mod, M in (("tam", Mtam), ("train", Mtr)):
        for o in OLCULER:
            x = M.loc[gr_list, o].values
            if np.isnan(x).any():
                continue
            for h in ("d_best_test", "d_best_val", "dn_best_test"):
                y = G[h].values
                pr = loo_isotonik(x, y)
                bos = np.array([np.delete(y, i).mean() for i in range(n)])
                rx, ry = stats.rankdata(x), stats.rankdata(y)
                b = np.polyfit(rx, ry, 1)
                for i, gr in enumerate(gr_list):
                    rows.append(dict(mod=mod, olcu=o, hedef=h, graf=gr, aile=AILE[gr], olcu_deger=x[i], delta=y[i],
                                     loo_tahmin=pr[i], artik=y[i] - pr[i], bos_tahmin=bos[i],
                                     sira_olcu=rx[i], sira_delta=ry[i], sira_artik=ry[i] - np.polyval(b, rx[i])))
                ypos = y > 0
                karar.append(dict(mod=mod, olcu=o, hedef=h, loo_mae=np.mean(np.abs(y - pr)), bos_mae=np.mean(np.abs(y - bos)),
                                  loo_karar_dogru=loo_karar(x, ypos), cogunluk_dogru=int(max(ypos.sum(), n - ypos.sum())),
                                  n=n, n_pozitif=int(ypos.sum())))
    A = pd.DataFrame(rows)
    A.to_csv(OUT / "artik_graf.csv", index=False)
    pd.DataFrame(karar).to_csv(OUT / "loo_ongoru.csv", index=False)
    # uzlaşı: her graf için tüm ölçülerde (tam mod, Δ*_test) ortalama sıra artığı ve LOO artığı
    U = A[(A["mod"] == "tam") & (A.hedef == "d_best_test")].groupby(["graf", "aile"]).agg(
        delta=("delta", "first"), ort_sira_artik=("sira_artik", "mean"), ort_loo_artik=("artik", "mean"),
        ort_abs_loo_artik=("artik", lambda v: np.mean(np.abs(v))),
        pozitif_artik_olcu_sayisi=("artik", lambda v: int((v > 0).sum()))).reset_index()
    U = U.join(G[["log10_etiket_orani", "resnet_test", "resnet_test_norm", "C", "n", "metrik"]], on="graf")
    U.sort_values("ort_abs_loo_artik", ascending=False).to_csv(OUT / "artik_uzlasi.csv", index=False)
    # aile düzeyi: ortalama Δ, ölçüler ve ölçü başına ortalama LOO artığı (tam mod, Δ*_test)
    AO = G.groupby("aile").agg(n_graf=("n_split", "size"), d_best_test=("d_best_test", "mean"),
                               d_gcn_test=("d_gcn_test", "mean"), d_sage_test=("d_sage_test", "mean"),
                               dn_best_test=("dn_best_test", "mean"), resnet_test=("resnet_test", "mean"),
                               etiket_orani=("etiket_orani", "mean"))
    AO = AO.join(Mtam.groupby(pd.Series(AILE)).mean().add_prefix("tam_"))
    AO = AO.join(A[(A["mod"] == "tam") & (A.hedef == "d_best_test")].pivot_table(
        index="aile", columns="olcu", values="artik", aggfunc="mean").add_prefix("artik_"))
    AO.to_csv(OUT / "aile_ozet.csv")
    # tahlilci sözleşmesindeki tek-dosya kırılım özeti (graf × Δ × ölçü artığı); ayrıntı hata-analizi/*.csv
    HK = U.set_index("graf").join(A[(A["mod"] == "tam") & (A.hedef == "d_best_test")].pivot_table(
        index="graf", columns="olcu", values="artik").add_prefix("artik_"))
    HK.sort_values("ort_abs_loo_artik", ascending=False).to_csv(W / "sonuclar" / "hata-kirilim.csv")

    # ---- 8. rejim alt kümeleri ve graf-çıkar (LOGO) etkisi
    alt = {
        "tum": gr_list,
        "webkb_haric": [g for g in gr_list if AILE[g] != "webkb"],
        "planetoid_haric": [g for g in gr_list if AILE[g] != "planetoid"],
        "webkb+planetoid_haric": [g for g in gr_list if AILE[g] not in ("webkb", "planetoid")],
        "yalniz_accuracy": [g for g in gr_list if G.loc[g, "metrik"] == "accuracy"],
        "etiket_orani>=0.3": [g for g in gr_list if G.loc[g, "etiket_orani"] >= 0.3],
        "platonov_7": [g for g in gr_list if AILE[g].startswith("platonov")],
        "platonov_disi_12": [g for g in gr_list if not AILE[g].startswith("platonov")],
        "h_adj>=0.5(homofilik)": [g for g in gr_list if Mtam.loc[g, "h_adj"] >= 0.5],
        "h_adj<0.5(heterofilik)": [g for g in gr_list if Mtam.loc[g, "h_adj"] < 0.5],
    }
    rows = []
    for ad, gl in alt.items():
        for o in OLCULER:
            for h in ("d_best_test", "d_best_val", "dn_best_test"):
                r = kor(Mtam.loc[gl, o].values, G.loc[gl, h].values)
                rows.append(dict(alt_kume=ad, n_graf=len(gl), olcu=o, hedef=h,
                                 spearman=r.get("spearman"), p_spearman=r.get("p_spearman"), pearson=r.get("pearson")))
    pd.DataFrame(rows).to_csv(OUT / "rejim_altkume.csv", index=False)
    rows = []
    for ad, gl in alt.items():
        for kv in ("log10_etiket_orani", "resnet_test_norm", "resnet_val_norm", "log10_n", "auc_mi"):
            for h in ("d_best_test", "d_best_val"):
                r = kor(G.loc[gl, kv].astype(float).values, G.loc[gl, h].values)
                rows.append(dict(alt_kume=ad, n_graf=len(gl), karistirici=kv, hedef=h,
                                 spearman=r.get("spearman"), p_spearman=r.get("p_spearman")))
    pd.DataFrame(rows).to_csv(OUT / "rejim_karistirici.csv", index=False)
    ozet["alt_kumeler"] = alt
    rows = []
    for o in OLCULER:
        for h in ("d_best_test", "d_best_val"):
            tam_r = stats.spearmanr(Mtam.loc[gr_list, o], G.loc[gr_list, h]).statistic
            for g in gr_list:
                gl = [x for x in gr_list if x != g]
                r = stats.spearmanr(Mtam.loc[gl, o], G.loc[gl, h]).statistic
                rows.append(dict(olcu=o, hedef=h, cikarilan=g, rho_tum=tam_r, rho_cikarilinca=r, degisim=r - tam_r))
    pd.DataFrame(rows).to_csv(OUT / "logo_etki.csv", index=False)

    # ---- 9. düğüm düzeyi: yerel homofili ve derece kovalarında GNN − ResNet doğru-tahmin farkı (test düğümleri)
    #      Yerel homofili TÜM etiketlerle hesaplanır → yalnız TEŞHİS; öngörücü değildir.
    secilen = gr_list if a.dugum_graflar == "all" else a.dugum_graflar.split(",")
    rows, ece_rows, esit_rows = [], [], []
    for gr in secilen:
        ei, y, nn = kenar[gr]
        deg = np.bincount(ei[0], minlength=nn)
        ayni = np.bincount(ei[0], weights=(y[ei[0]] == y[ei[1]]).astype(float), minlength=nn)
        with np.errstate(invalid="ignore", divide="ignore"):
            hv = np.where(deg > 0, ayni / np.maximum(deg, 1), np.nan)
        hk = pd.cut(hv, H_KOVALAR, labels=H_ETIKET).astype(object)
        hk = np.where(deg == 0, "izole", hk)
        dk = pd.cut(deg, D_KOVALAR, labels=D_ETIKET).astype(object)
        dk = np.where(deg == 0, "0", dk)
        sub = ana[ana.graf == gr]
        for sp in sorted(sub.split.unique()):
            pz = {}
            for m in ("resnet", *GNNS):
                rr = sub[(sub.model == m) & (sub.split == sp)]
                if len(rr) != 1:
                    continue
                pz[m] = np.load(W / "runs" / rr.run.iloc[0] / "preds.npz")
            if "resnet" not in pz:
                continue
            z0 = pz["resnet"]
            te = z0["test_mask"]
            assert (z0["y"] == y).all(), f"{gr}: preds y ≠ yükleyici y"

            def dogru(z):
                lg = z["logits"]
                if lg.ndim == 1:
                    return (lg > 0).astype(int) == z["y"], 1 / (1 + np.exp(-lg))
                e = np.exp(lg - lg.max(1, keepdims=True))
                pr = e / e.sum(1, keepdims=True)
                return lg.argmax(1) == z["y"], pr

            c_r, pr_r = dogru(z0)
            for m in GNNS:
                if m in pz:
                    def tahmin(z):
                        lg = z["logits"]
                        return lg.argmax(1) if lg.ndim > 1 else (lg > 0).astype(int)
                    ayni_tahmin = bool(np.array_equal(tahmin(pz[m])[te], tahmin(z0)[te]))
                    esit_rows.append(dict(graf=gr, split=int(sp), gnn=m, test_tahmin_bitbit_ayni=ayni_tahmin,
                                          logit_ayni=bool(np.array_equal(pz[m]["logits"], z0["logits"]))))
            for m in GNNS:
                if m not in pz:
                    continue
                z = pz[m]
                assert (z["test_mask"] == te).all() and (z["train_mask"] == z0["train_mask"]).all(), f"{gr} s{sp}: maske farkı"
                c_g, _ = dogru(z)
                for tur, kova in (("yerel_h", hk), ("derece", dk)):
                    df = pd.DataFrame(dict(k=kova[te], r=c_r[te], g=c_g[te], y=y[te]))
                    for k, d in df.groupby("k"):
                        rows.append(dict(graf=gr, aile=AILE[gr], split=int(sp), gnn=m, tur=tur, kova=k, n=len(d),
                                         dogru_resnet=int(d.r.sum()), dogru_gnn=int(d.g.sum()), n_test=int(te.sum())))
            # kalibrasyon (ECE, 15 kova) — test düğümleri
            for m, z in pz.items():
                c, pr = dogru(z)
                cf = np.maximum(pr, 1 - pr) if pr.ndim == 1 else pr.max(1)
                cf, cc = cf[te], c[te]
                bins = np.minimum((cf * 15).astype(int), 14)
                ece = sum(abs(cc[bins == b].mean() - cf[bins == b].mean()) * (bins == b).mean() for b in np.unique(bins))
                ece_rows.append(dict(graf=gr, split=int(sp), model=m, ece=float(ece), ort_guven=float(cf.mean()),
                                     dogruluk_esik=float(cc.mean())))
    N = pd.DataFrame(rows)
    N.to_csv(OUT / "dugum_kova_split.csv", index=False)
    NA = N.groupby(["graf", "aile", "gnn", "tur", "kova"]).agg(n=("n", "sum"), dr=("dogru_resnet", "sum"),
                                                               dg=("dogru_gnn", "sum")).reset_index()
    tot = N.groupby(["graf", "gnn", "tur", "split"]).n.sum().groupby(["graf", "gnn", "tur"]).sum().rename("n_toplam")
    NA = NA.join(tot, on=["graf", "gnn", "tur"])
    NA["pay"] = NA.n / NA.n_toplam
    NA["acc_resnet"] = 100 * NA.dr / NA.n
    NA["acc_gnn"] = 100 * NA.dg / NA.n
    NA["fark"] = NA.acc_gnn - NA.acc_resnet
    NA["fark_katkisi"] = 100 * (NA.dg - NA.dr) / NA.n_toplam   # graf-düzeyi Δ_acc'ye katkı (puan)
    NA.to_csv(OUT / "dugum_kova.csv", index=False)
    E = pd.DataFrame(ece_rows).groupby(["graf", "model"]).agg(ece=("ece", "mean"), ort_guven=("ort_guven", "mean"),
                                                              dogruluk_esik=("dogruluk_esik", "mean")).reset_index()
    E.to_csv(OUT / "kalibrasyon.csv", index=False)
    pd.DataFrame(esit_rows).to_csv(OUT / "esit_tahmin_kontrol.csv", index=False)

    # ---- 10. protokol duyarlılığı: katman taraması (v2 aşama-2, split 0) ve Cora GCN tanı koşumları
    tar = R[(R.eksik == False) & (R.tarama == True) & (R.kuyruk == "k3-baseline-v2") & (R.rc == 0)]  # noqa: E712
    tar[["graf", "model", "katman", "split", "val", "test"]].sort_values(["graf", "model", "katman"]) \
        .to_csv(OUT / "katman_taramasi.csv", index=False)
    tani = []
    for d in sorted((W / "sonuclar" / "tani-cora-gcn").glob("*/metrics.json")):
        m = _j(d)
        tani.append(dict(kosum=d.parent.name, val=m.get("val_score"), test=m.get("test_score"), katman=m.get("katman")))
    pd.DataFrame(tani).to_csv(OUT / "tani_cora_gcn.csv", index=False)

    # ---- 11. kırmızı bayrak sayaçları, süre/bellek, aykırı split'ler
    sb = ana.groupby(["graf", "model"]).agg(sure_ort_sn=("sure_sn", "mean"), bellek_maks_mb=("bellek_mb", "max"),
                                            en_iyi_adim_ort=("en_iyi_adim", "mean"),
                                            en_iyi_adim_min=("en_iyi_adim", "min")).reset_index()
    sb.to_csv(OUT / "sure_bellek.csv", index=False)
    ayk = []
    for gr, sub in S.groupby("graf"):
        for h in ("d_gcn_test", "d_sage_test", "d_best_test"):
            v = sub[h].values
            med = np.median(v)
            mad = np.median(np.abs(v - med)) * 1.4826
            for sp, x in zip(sub.split, v):
                zz = (x - med) / mad if mad > 0 else 0.0
                if abs(zz) > 3.5:
                    ayk.append(dict(graf=gr, split=int(sp), hedef=h, deger=x, medyan=med, robust_z=zz))
    pd.DataFrame(ayk, columns=["graf", "split", "hedef", "deger", "medyan", "robust_z"]).to_csv(OUT / "aykiri_split.csv", index=False)
    # split sayısı duyarlılığı: tüm graflarda yalnız split 0–4 (roman-empire/minesweeper'da 10 → 5)
    S04 = S[S.split <= 4].groupby("graf")[["d_best_test", "d_best_val"]].mean()
    ozet["split04_duyarlilik"] = {
        f"{mod}|{o}|{h}": [float(stats.spearmanr(M.loc[gr_list, o], G.loc[gr_list, h]).statistic),
                           float(stats.spearmanr(M.loc[gr_list, o], S04.loc[gr_list, h]).statistic)]
        for mod, M in (("tam", Mtam), ("train", Mtr)) for o in OLCULER for h in ("d_best_test", "d_best_val")
        if not M.loc[gr_list, o].isna().any()}
    ozet["d_best_test_kesin"] = {g: float(v) for g, v in G.d_best_test.items()}
    ozet["val_test_delta_spearman"] = float(stats.spearmanr(G.d_best_val, G.d_best_test).statistic)
    ozet["val_test_delta_pearson"] = float(stats.pearsonr(G.d_best_val, G.d_best_test).statistic)
    ozet["gnn_secim"] = secim
    ozet["n_graf"] = n
    (OUT / "ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"[hata_analizi] {len(ana)} koşum, {n} graf -> {OUT}")


if __name__ == "__main__":
    main()
