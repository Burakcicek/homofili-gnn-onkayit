#!/usr/bin/env python
r"""K6 hakem revizyonu (tur 1) — M6 / M5 için CPM-KR harita varyantları (Aile-K, BETİMSEL; karar üretmez).

Akış `homofili_olculer.cpm` (kernel_reg1) / `H02-ablasyon/ablasyon.cpm_phi` ile BİREBİR: aynı _rds alt örneklemi
(seed 1000·(s+1)), 500 düğüm, 100 tekrar, iç 60/40, NNGP arc-cos (HO._arccos_kernel), pinv, yalnız train etiketi.
Tek fark: her tekrarda AYNI alt örnek üzerinde birden çok harita φ hesaplanır (rng tüketimi yalnız _rds'de olduğu
için alt örnekler orijinal koşumlarla özdeştir -> AX, [X‖AX], D⁻¹AX, [X‖D⁻¹AX] orijinal CSV'lerle bit-bit eşleşmeli).
Rakip kodu (homofili_olculer.py) DEĞİŞTİRİLMEZ; EPS varyantında modül değişkeni HO.EPS süreç içinde geçici atanır.

Haritalar (skor = 100·(acc_φ − acc_X), puan):
  AX        A·X                      (H01 yeniden üretimi)
  ego_A     [X ‖ A·X]                ((i) yeniden üretimi)
  DA        D⁻¹A·X                   ((ii) yeniden üretimi)
  ego_DA    [X ‖ D⁻¹A·X]             (H02 yeniden üretimi)
  ego0_A    [0 ‖ A·X]                (ego bloğu sıfırlanmış; analitik olarak AX ile özdeş beklenir)
  blok_birim [X/‖X‖ ‖ A·X/‖A·X‖]     (blokları ayrı ayrı birim norma ölçekleme; sıfır satır sıfır kalır)
  AX_birim  A·X/‖A·X‖                (tek blokta satır ölçekleme; homojenlik türetimine göre ≈ AX beklenir)
  alfa_a    [a·X ‖ A·X], a ∈ {0.1, 0.3, 3, 10}   (ego ağırlığı sürekliliği; a=0 -> ego0_A, a=1 -> ego_A)
  alfa_dmed [d_med·X ‖ A·X]          (grafın medyan derecesi kadar küresel ego ağırlığı)
  AX_dw     A·X çekirdeği, eğitim etiketleri d_i ile ağırlıklı  (türetim: D⁻¹A·X ile özdeş olmalı; pinv farkı hariç)
  dXA_dw    [d·X ‖ A·X] çekirdeği, etiketler d_i ile ağırlıklı (türetim: [X‖D⁻¹A·X] ile özdeş olmalı)
  dXA       [d·X ‖ A·X], ağırlıksız
  *_eps1e-07, *_eps1e-09  (AX, ego_A, X için EPS 10× büyük / küçük; yalnız EPS'nin etkileyebildiği tekrarlarda yeniden
                           hesaplanır — tüm satır normları² > 1e-7 ise çekirdek bit-bit aynıdır, sayaçla raporlanır)
İzole-hariç kolu (cand = train ∧ derece > 0): yalnız izole düğümü olan graflarda X, AX, ego_A, DA, ego_DA.
Sayaçlar: alt örnekte sıfır satır (X, A·X, ikisi), EPS-etkin tekrar; tahmin uyuşmazlığı (DA–AX, DA–AX_dw, ego_DA–dXA_dw,
ego_A–AX, ego_A–ego_DA); açısal yayılım (çiftler üzerinde 1 − cos; ilk 10 tekrar).

Kullanım (workspace kökünden; BLAS iş parçacığı 2):
  env\.venv\Scripts\python.exe varyantlar\_analiz\k6_hakem_m6_varyant.py --duman
  env\.venv\Scripts\python.exe varyantlar\_analiz\k6_hakem_m6_varyant.py --is 4
Çıktı: sonuclar/k6_hakem/m6_varyant_split.csv, m6_ongorucu.csv (graf,split,olcu,deger; split=ort = S_g ort.),
       m6_sayac.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
W = HERE.parents[1]
sys.path.insert(0, str(W / "scripts"))
import homofili_olculer as HO  # noqa: E402

OUT = W / "sonuclar" / "k6_hakem"
ALFA = (0.1, 0.3, 3.0, 10.0)
EPS_V = (1e-7, 1e-9)
UYUSMAZLIK = (("DA", "AX"), ("DA", "AX_dw"), ("ego_DA", "dXA_dw"), ("ego_A", "AX"), ("ego_A", "ego_DA"))
ACI_HARITA = ("X", "AX", "ego_A", "DA", "ego_DA")


def _yukle(ad, yol):
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


H02 = _yukle("h02_hesapla", W / "varyantlar" / "H02-ego-ayrik-cpm" / "hesapla.py")


def dense(M):
    M = M.toarray() if sp.issparse(M) else np.asarray(M)
    return M.astype(np.float64)


def birim(M):
    n = np.sqrt((M * M).sum(1))
    return M / np.where(n > 0, n, 1.0)[:, None]


def kernel(F, eps=None):
    if eps is None:
        return HO._arccos_kernel(F)
    eski = HO.EPS
    try:
        HO.EPS = eps
        return HO._arccos_kernel(F)
    finally:
        HO.EPS = eski


def aci(F, iu):
    n = np.sqrt((F * F).sum(1))
    ok = n > 0
    nn = np.where(ok, n, 1.0)
    cos = (F @ F.T) / np.outer(nn, nn)
    m = ok[iu[0]] & ok[iu[1]]
    v = 1.0 - cos[iu][m]
    return float(np.median(v)) if v.size else float("nan")


def calis(X, A, DA, y, cand, C, epochs=100, sample_max=500, seed=0, tam=True, d_med=1.0):
    """tam=True: bütün haritalar; tam=False: izole-hariç kolu (X, AX, ego_A, DA, ego_DA)."""
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(cand)
    eye = np.eye(C)
    deg = np.asarray(A.sum(1)).ravel()
    acc: dict[str, np.ndarray] = {}
    uy = {f"{a}|{b}": np.zeros(epochs) for a, b in UYUSMAZLIK} if tam else {}
    say = dict(X0=0.0, AX0=0.0, ikisi0=0.0, samp=0.0, eps_etkin_tekrar=0, iso_samp=0.0)
    acis = {h: [] for h in ACI_HARITA} if tam else {}
    acis["ego_A_bolu_AX"] = [] if tam else None

    def kaydet(ad, j, pred, hedef):
        if ad not in acc:
            acc[ad] = np.zeros(epochs)
        acc[ad][j] = float((pred == hedef).mean())

    for j in range(epochs):
        if cand.size <= sample_max:
            samp = cand
        else:
            m, _, _ = HO._rds(y[cand], C, sample_max / cand.size, rng)
            samp = cand[m]
        ls = y[samp]
        itr, iva, ite = HO._rds(ls, C, 0.6, rng)
        iva = iva | ite
        Xs = dense(X[samp])
        AXs = dense(A[samp] @ X)
        DXs = dense(DA[samp] @ X)
        ds = deg[samp]
        Ytr = eye[ls[itr]]
        Ytr_w = ds[itr][:, None] * Ytr
        hedef = ls[iva]
        nX, nA = np.sqrt((Xs * Xs).sum(1)), np.sqrt((AXs * AXs).sum(1))
        say["X0"] += float((nX == 0).sum())
        say["AX0"] += float((nA == 0).sum())
        say["ikisi0"] += float(((nX == 0) & (nA == 0)).sum())
        say["iso_samp"] += float((ds == 0).sum())
        say["samp"] += float(samp.size)
        H = {"X": Xs, "AX": AXs, "ego_A": np.hstack([Xs, AXs]), "DA": DXs, "ego_DA": np.hstack([Xs, DXs])}
        if tam:
            H.update({"ego0_A": np.hstack([np.zeros_like(Xs), AXs]),
                      "blok_birim": np.hstack([birim(Xs), birim(AXs)]), "AX_birim": birim(AXs),
                      "alfa_dmed": np.hstack([d_med * Xs, AXs]), "dXA": np.hstack([ds[:, None] * Xs, AXs])})
            for a in ALFA:
                H[f"alfa_{a:g}"] = np.hstack([a * Xs, AXs])
        preds = {}
        for ad, F in H.items():
            K = kernel(F)
            Pi = np.linalg.pinv(K[np.ix_(itr, itr)])
            Kv = K[np.ix_(iva, itr)]
            preds[ad] = (Kv @ (Pi @ Ytr)).argmax(1)
            kaydet(ad, j, preds[ad], hedef)
            if tam and ad == "AX":
                preds["AX_dw"] = (Kv @ (Pi @ Ytr_w)).argmax(1)
                kaydet("AX_dw", j, preds["AX_dw"], hedef)
            if tam and ad == "dXA":
                preds["dXA_dw"] = (Kv @ (Pi @ Ytr_w)).argmax(1)
                kaydet("dXA_dw", j, preds["dXA_dw"], hedef)
        if tam:
            for a, b in UYUSMAZLIK:
                uy[f"{a}|{b}"][j] = float((preds[a] != preds[b]).mean())
            # EPS varyantları: N_ij = ‖f_i‖‖f_j‖ ≤ 1e-7 olabilen bir satır varsa yeniden hesapla, yoksa bit-bit aynı
            nE = np.sqrt((H["ego_A"] ** 2).sum(1))
            etkin = bool(min(nX.min(), nA.min(), nE.min()) ** 2 <= max(EPS_V))   # min_ij N_ij = (min_i ‖f_i‖)²
            say["eps_etkin_tekrar"] += int(etkin)
            for e in EPS_V:
                for ad in ("X", "AX", "ego_A"):
                    k = f"{ad}_eps{e:.0e}"
                    if etkin:
                        K = kernel(H[ad], eps=e)
                        p = (K[np.ix_(iva, itr)] @ (np.linalg.pinv(K[np.ix_(itr, itr)]) @ Ytr)).argmax(1)
                        kaydet(k, j, p, hedef)
                    else:
                        kaydet(k, j, preds[ad], hedef)
            if j < 10:
                rs = np.random.default_rng(j)
                m_ = min(samp.size, 300)
                sec = np.sort(rs.choice(samp.size, m_, replace=False))
                iu = np.triu_indices(m_, 1)
                for h in ACI_HARITA:
                    acis[h].append(aci(H[h][sec], iu))
                acis["ego_A_bolu_AX"].append(acis["ego_A"][-1] / acis["AX"][-1] if acis["AX"][-1] > 0 else float("nan"))
    accm = {k: float(v.mean()) for k, v in acc.items()}
    sonuc = dict(acc=accm, sayac={k: (v / epochs if k not in ("eps_etkin_tekrar",) else v) for k, v in say.items()})
    if tam:
        sonuc["uyusmazlik"] = {k: float(v.mean()) for k, v in uy.items()}
        sonuc["aci_medyan_1mcos"] = {k: float(np.nanmean(v)) for k, v in acis.items() if v is not None}
    return sonuc


def gorev(arg):
    graf, split, epochs, kol = arg
    import torch
    torch.set_num_threads(2)
    t0 = time.time()
    X, A, y, known, C = H02.hazirla(graf, split)
    DA = H02.ortalama_komsu(A)
    deg = np.asarray(A.sum(1)).ravel()
    d_med = float(np.median(deg))
    ek = {}
    if kol == "tam":
        s = calis(X, A, DA, y, known, C, epochs=epochs, seed=1000 * (split + 1), tam=True, d_med=d_med)
        if split == 0:   # graf düzeyi (etiketsiz) sıfır satır ve w_A yüzdelikleri
            AX = A @ X
            nx = np.sqrt(np.asarray((X.multiply(X) if sp.issparse(X) else X * X).sum(1)).ravel().astype(np.float64))
            na = np.sqrt(np.asarray(AX.multiply(AX).sum(1) if sp.issparse(AX) else (np.asarray(AX) ** 2).sum(1)).ravel())
            with np.errstate(all="ignore"):
                wA = na ** 2 / (nx ** 2 + na ** 2)
            ek = dict(n=int(X.shape[0]), izole=int((deg == 0).sum()), X_sifir=int((nx == 0).sum()),
                      AX_sifir=int((na == 0).sum()), ikisi_sifir=int(((nx == 0) & (na == 0)).sum()), d_med=d_med,
                      wA_yuzdelik={str(q): float(np.nanpercentile(wA, q)) for q in (1, 5, 10, 25, 50)},
                      wA_nan=int(np.isnan(wA).sum()))
        s["train_n"] = int(known.sum())
        s["train_izole"] = int((known & (deg == 0)).sum())
    else:
        s = calis(X, A, DA, y, known & (deg > 0), C, epochs=epochs, seed=1000 * (split + 1), tam=False)
    return graf, split, kol, s, ek, time.time() - t0


def duman():
    """5 tekrar, 2 graf: haritaların orijinal fonksiyonlarla bit-bit eşleşmesi."""
    ABL = _yukle("h02abl", W / "varyantlar" / "H02-ablasyon" / "ablasyon.py")
    out = {}
    for g in ("roman-empire", "cora"):
        X, A, y, known, C = H02.hazirla(g, 0)
        DA = H02.ortalama_komsu(A)
        s = calis(X, A, DA, y, known, C, epochs=5, seed=1000, tam=True, d_med=1.0)["acc"]
        _, h_ag, h_ax = HO.cpm(X, A, y, known, C, "kernel_reg1", epochs=5, seed=1000)
        i_ag, i_ax = ABL.cpm_phi(X, A, DA, y, known, C, epochs=5, seed=1000, phi="ego_A")
        ii_ag, _ = ABL.cpm_phi(X, A, DA, y, known, C, epochs=5, seed=1000, phi="DA")
        h2_ag, _ = H02.cpm_phi(X, A, DA, y, known, C, epochs=5, seed=1000, phi="ego_ort")
        out[g] = dict(AX=s["AX"] == h_ag, X=s["X"] == h_ax == i_ax, ego_A=s["ego_A"] == i_ag, DA=s["DA"] == ii_ag,
                      ego_DA=s["ego_DA"] == h2_ag, ego0_A_eq_AX=s["ego0_A"] == s["AX"], deger=s)
    out["duman_ok"] = all(all(v[k] for k in ("AX", "X", "ego_A", "DA", "ego_DA")) for k2, v in out.items() if k2 != "duman_ok")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duman", action="store_true")
    ap.add_argument("--is", dest="isci", type=int, default=4)
    ap.add_argument("--epoch", type=int, default=100)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.duman:
        s = duman()
        (OUT / "m6_duman.json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        print(json.dumps({k: (v if k == "duman_ok" else {kk: vv for kk, vv in v.items() if kk != "deger"}) for k, v in s.items()},
                         ensure_ascii=False, default=float))
        return
    import multiprocessing as mp
    import pandas as pd
    from veri_yukle import list_graphs
    graflar = list_graphs()
    izoleli = ("amazon-computers", "amazon-photo", "citeseer", "wikics")   # k5_graf_istatistik.csv: izole_oran > 0
    gorevler = [(g, s, a.epoch, "tam") for g in graflar for s in H02.s_g(g)]
    gorevler += [(g, s, a.epoch, "izolesiz") for g in izoleli for s in H02.s_g(g)]
    gorevler.sort(key=lambda t: t[0] in ("questions", "coauthor-physics", "coauthor-cs"), reverse=True)
    print(f"[k6-m6] {len(gorevler)} görev, {a.isci} işçi, BLAS={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    sonuc = []
    with mp.get_context("spawn").Pool(a.isci) as pool:
        for r in pool.imap_unordered(gorev, gorevler, chunksize=1):
            sonuc.append(r)
            g, s, kol, d, _, dt = r
            print(f"[k6-m6] {g} s{s} {kol}: AX={100 * (d['acc']['AX'] - d['acc']['X']):+.2f} "
                  f"egoA={100 * (d['acc']['ego_A'] - d['acc']['X']):+.2f} {dt:.0f}s ({len(sonuc)}/{len(gorevler)})", flush=True)
    rows, sayac = [], {}
    for g, s, kol, d, ek, dt in sonuc:
        on = "" if kol == "tam" else "izolesiz_"
        for k, v in d["acc"].items():
            if k.startswith("X_eps"):
                continue
            ax = d["acc"]["X"]
            if "_eps" in k:
                ax = d["acc"][f"X_eps{k.split('_eps')[1]}"]
            if k == "X":
                continue
            rows.append(dict(graf=g, split=s, olcu=f"{on}{k}", acc_phi=v, acc_x=ax, dkr=100.0 * (v - ax)))
        sayac.setdefault(g, {})[f"{kol}_s{s}"] = dict(sayac=d["sayac"], uyusmazlik=d.get("uyusmazlik"),
                                                      aci=d.get("aci_medyan_1mcos"), train_n=d.get("train_n"),
                                                      train_izole=d.get("train_izole"), sure_sn=round(dt, 1))
        if ek:
            sayac[g]["graf_duzeyi"] = ek
    R = pd.DataFrame(rows).sort_values(["olcu", "graf", "split"])
    R.to_csv(OUT / "m6_varyant_split.csv", index=False)
    O = R[["graf", "split", "olcu", "dkr"]].rename(columns={"dkr": "deger"}).copy()
    O["split"] = O.split.astype(str)
    ek = [dict(graf=g, split="ort", olcu=o, deger=float(np.nanmean(sub.deger))) for (g, o), sub in O.groupby(["graf", "olcu"])]
    O = pd.concat([O, pd.DataFrame(ek)]).sort_values(["olcu", "graf", "split"]).reset_index(drop=True)
    O.to_csv(OUT / "m6_ongorucu.csv", index=False)
    (OUT / "m6_sayac.json").write_text(json.dumps(sayac, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[k6-m6] bitti {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
