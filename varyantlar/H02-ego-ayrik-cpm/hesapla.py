#!/usr/bin/env python
r"""H02 — Ego-komşu ayrık CPM: φ(X) = [X ‖ D⁻¹A·X] ile sürekli KR kazancı  (kart hipotezler/H02.md).

Ebeveynden (H01 tanımı: sürekli CPM-KR kazancı, train modu) TEK fark: CPM'nin graf-farkında öznitelik haritası
  rakip  : Gs = A[samp] @ X                       (ham toplam, ego yok)
  H02    : Gs = [X[samp] ‖ (D⁻¹A)[samp] @ X]      (SAGE girdisi; izole düğümde komşu bloğu 0)
Geri kalan akış `homofili_olculer.cpm` ile birebir (NNGP-KR 1 katman arc-cos, 500-düğüm sınıf-dengeli alt örnek,
100 tekrar, iç 60/40, seed 1000·(s+1), yalnız train_mask[:, s] etiketi). Çıktı: H02_dkr = 100·(acc_φ − acc_X) (puan),
H02_acc_phi, H02_acc_x. Rakip kodu içe aktarılır, DEĞİŞTİRİLMEZ (_rds, _arccos_kernel, adj_scipy, load_graph oradan).

Kullanım (workspace kökünden; BLAS iş parçacığı 2 — K3 ile aynı; KR'de pinv koşullanması nedeniyle sabit tutulur):
  $env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'
  env\.venv\Scripts\python.exe varyantlar\H02-ego-ayrik-cpm\hesapla.py --duman                 # 2 graf, epoch 5 + sadakat
  env\.venv\Scripts\python.exe varyantlar\H02-ego-ayrik-cpm\hesapla.py --is 4 [--split-kumesi Sg|10]
  env\.venv\Scripts\python.exe varyantlar\H02-ego-ayrik-cpm\hesapla.py --permutasyon-testi
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(W / "varyantlar" / "_analiz"))
import homofili_olculer as HO  # noqa: E402

S_G10 = ("roman-empire", "minesweeper")
OLCU = ("H02_dkr", "H02_acc_phi", "H02_acc_x")


def s_g(graf: str) -> range:
    return range(10) if graf in S_G10 else range(5)


def ortalama_komsu(A):
    """D⁻¹A (satır-normalize); izole düğüm satırı 0."""
    deg = np.asarray(A.sum(1)).ravel()
    dinv = np.where(deg > 0, 1.0 / np.maximum(deg, 1), 0.0)
    return sp.csr_matrix(sp.diags(dinv) @ A)


def cpm_phi(X, A, DA, y, cand, C, epochs=100, sample_max=500, seed=0, phi="ego_ort"):
    """homofili_olculer.cpm (kernel_reg1 dalı) birebir; yalnız Gs satırı φ'ye göre. phi='AX' = rakip (sadakat denetimi)."""
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(cand)
    Gr, Xr = np.zeros(epochs), np.zeros(epochs)
    eye = np.eye(C)
    for j in range(epochs):
        if cand.size <= sample_max:
            samp = cand
        else:
            m, _, _ = HO._rds(y[cand], C, sample_max / cand.size, rng)
            samp = cand[m]
        ls = y[samp]
        itr, iva, ite = HO._rds(ls, C, 0.6, rng)
        iva = iva | ite
        Xs = X[samp]
        if phi == "AX":
            Gs = A[samp] @ X
        elif sp.issparse(X):
            Gs = sp.hstack([X[samp], DA[samp] @ X])
        else:
            Gs = np.hstack([np.asarray(X[samp]), np.asarray(DA[samp] @ X)])
        Xs = Xs.toarray() if sp.issparse(Xs) else np.asarray(Xs)
        Gs = Gs.toarray() if sp.issparse(Gs) else np.asarray(Gs)
        Xs, Gs = Xs.astype(np.float64), Gs.astype(np.float64)
        KG, KX = HO._arccos_kernel(Gs), HO._arccos_kernel(Xs)
        Ytr = eye[ls[itr]]
        pg = KG[np.ix_(iva, itr)] @ (np.linalg.pinv(KG[np.ix_(itr, itr)]) @ Ytr)
        px = KX[np.ix_(iva, itr)] @ (np.linalg.pinv(KX[np.ix_(itr, itr)]) @ Ytr)
        Gr[j], Xr[j] = float((pg.argmax(1) == ls[iva]).mean()), float((px.argmax(1) == ls[iva]).mean())
    return float(Gr.mean()), float(Xr.mean())


def hazirla(graf: str, split: int):
    """hesapla() ile aynı girdi hazırlığı (train modu). Etiket: yalnız known = train_mask[:, split] düğümlerininki kullanılır."""
    data, trm, _, _, _ = HO.load_graph(graf, split)
    n = int(data.num_nodes)
    y = data.y.view(-1).long().numpy()
    C = int(y.max()) + 1
    ei = data.edge_index
    A = HO.adj_scipy(ei[0], ei[1], n)
    xd = data.x.numpy()
    X = sp.csr_matrix(xd) if (xd != 0).mean() < 0.05 else xd
    return X, A, y, trm.bool().numpy(), C


def gorev(arg):
    graf, split, epochs = arg
    import torch
    torch.set_num_threads(2)
    t0 = time.time()
    X, A, y, known, C = hazirla(graf, split)
    ag, ax = cpm_phi(X, A, ortalama_komsu(A), y, known, C, epochs=epochs, seed=1000 * (split + 1))
    return graf, split, ag, ax, time.time() - t0


def dkr(ag, ax):
    return 100.0 * (ag - ax)


def yaz_csv(sonuc, cikti: Path):
    import pandas as pd
    rows = []
    for g, s, ag, ax, _ in sonuc:
        for o, v in zip(OLCU, (dkr(ag, ax), ag, ax)):
            rows.append(dict(graf=g, split=str(s), olcu=o, deger=v))
    R = pd.DataFrame(rows)
    ek = []
    for (g, o), sub in R.groupby(["graf", "olcu"]):
        v = sub[sub.split.astype(int).isin(list(s_g(g)))].deger.astype(float)
        ek.append(dict(graf=g, split="ort", olcu=o, deger=float(np.nanmean(v)) if v.notna().any() else np.nan))
    R = pd.concat([R, pd.DataFrame(ek)]).sort_values(["olcu", "graf", "split"]).reset_index(drop=True)
    R.to_csv(cikti, index=False)
    return R


def ilerleme(i, n, t0):
    rd = os.environ.get("RUN_DIR")
    if rd:
        p = Path(rd) / "progress.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"adim": i, "toplam": n, "gecen_sn": round(time.time() - t0, 1)}), encoding="utf-8")
        try:
            os.replace(tmp, p)
        except PermissionError:
            pass


def duman() -> dict:
    """Kart: roman-empire ve cora split 0, epoch 5 -> sonlu ve [−100, 100]. Ek: phi='AX' rakip cpm ile bit-bit aynı."""
    out = {}
    for g in ("roman-empire", "cora"):
        X, A, y, known, C = hazirla(g, 0)
        DA = ortalama_komsu(A)
        t0 = time.time()
        ag, ax = cpm_phi(X, A, DA, y, known, C, epochs=5, seed=1000)
        sure = time.time() - t0
        r_ag, r_ax = cpm_phi(X, A, DA, y, known, C, epochs=5, seed=1000, phi="AX")
        _, h_ag, h_ax = HO.cpm(X, A, y, known, C, "kernel_reg1", epochs=5, seed=1000)
        v = dkr(ag, ax)
        out[g] = dict(H02_dkr=v, acc_phi=ag, acc_x=ax, sonlu_aralikta=bool(np.isfinite(v) and -100 <= v <= 100),
                      sadakat_AX_bitbit=bool(r_ag == h_ag and r_ax == h_ax), sadakat_X_bitbit=bool(ax == h_ax),
                      sure_sn_epoch5=round(sure, 2), izole_dugum=int((np.asarray(A.sum(1)).ravel() == 0).sum()))
    out["duman_ok"] = all(v["sonlu_aralikta"] and v["sadakat_AX_bitbit"] and v["sadakat_X_bitbit"] for v in out.values())
    return out


def permutasyon_testi(cikti: Path) -> dict:
    import permutasyon as PM
    orij = HO.load_graph
    kayit, ayrinti = {}, {}
    try:
        for g in ("roman-empire", "cora"):
            kayit[g], ayrinti[g] = {}, {}
            for kip in PM.KIPLER:
                lg = PM.yukleyici(orij, kip)
                HO.load_graph = lg
                _, _, ag, ax, dt = gorev((g, 0, 100))
                kayit[g][kip] = dkr(ag, ax)
                ayrinti[g][kip] = dict(acc_phi=repr(ag), acc_x=repr(ax), degisen_etiket=lg.son_degisen,
                                       karisan_kume=lg.son_kume, sure_sn=round(dt, 1))
    finally:
        HO.load_graph = orij
    s = PM.sonuc_degerlendir(kayit)
    kd = PM.kod_denetimi(sorted(HERE.glob("*.py")) + [W / "varyantlar" / "_analiz" / "permutasyon.py"])
    s.update(kart="H02", ayrinti=ayrinti, kod_denetimi=kd, kod_denetimi_ok=kd["kod_denetimi_ok"], split=0,
             seed=PM.SEED, zaman=time.strftime("%Y-%m-%d %H:%M:%S"),
             blas_is_parcacigi={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    cikti.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duman", action="store_true")
    ap.add_argument("--permutasyon-testi", action="store_true")
    ap.add_argument("--graflar", default=None)
    ap.add_argument("--is", dest="isci", type=int, default=4)
    ap.add_argument("--split-kumesi", default="Sg", choices=["Sg", "10"])
    ap.add_argument("--epoch", type=int, default=100)
    ap.add_argument("--cikti", type=Path, default=None)
    ap.add_argument("--ozet-json", type=Path, default=None, help="kosum.py sarmalayıcısı için özet")
    a = ap.parse_args()
    t0 = time.time()
    if a.duman:
        s = duman()
        print(json.dumps(s, ensure_ascii=False, indent=1))
        oz = dict(duman_ok=s["duman_ok"])
    elif a.permutasyon_testi:
        out = a.cikti or W / "sonuclar" / "permutasyon_H02.json"
        s = permutasyon_testi(out)
        print(json.dumps(s["graflar"], ensure_ascii=False, indent=1))
        oz = dict(permutasyon_ok=s["permutasyon_ok"], kod_denetimi_ok=s["kod_denetimi_ok"])
    else:
        from veri_yukle import list_graphs
        graflar = a.graflar.split(",") if a.graflar else list_graphs()
        gorevler = [(g, s, a.epoch) for g in graflar for s in (s_g(g) if a.split_kumesi == "Sg" else range(10))]
        out = a.cikti or W / "sonuclar" / "ongorucu_H02.csv"
        sonuc = []
        print(f"[H02] {len(gorevler)} görev, {a.isci} işçi, BLAS={os.environ.get('OMP_NUM_THREADS')}", flush=True)
        if a.isci > 1:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(a.isci) as pool:
                for r in pool.imap_unordered(gorev, gorevler, chunksize=1):
                    sonuc.append(r)
                    print(f"[H02] {r[0]} s{r[1]}: dkr={dkr(r[2], r[3]):+.3f} acc_phi={r[2]:.4f} acc_x={r[3]:.4f} "
                          f"{r[4]:.1f}s ({len(sonuc)}/{len(gorevler)})", flush=True)
                    ilerleme(len(sonuc), len(gorevler), t0)
        else:
            for t in gorevler:
                r = gorev(t)
                sonuc.append(r)
                print(f"[H02] {r[0]} s{r[1]}: dkr={dkr(r[2], r[3]):+.3f} {r[4]:.1f}s", flush=True)
                ilerleme(len(sonuc), len(gorevler), t0)
        sonuc.sort(key=lambda r: (r[0], r[1]))
        R = yaz_csv(sonuc, out)
        sure = [r[4] for r in sonuc]
        ort = R[(R.split == "ort") & (R.olcu == "H02_dkr")]
        oz = dict(n_gorev=len(sonuc), n_graf=int(len(ort)), n_sonlu=int(np.isfinite(ort.deger.astype(float)).sum()),
                  gorev_sure_maks_sn=round(max(sure), 1), gorev_sure_toplam_sn=round(sum(sure), 1),
                  gorev_10dk_asan=int(sum(x > 600 for x in sure)))
        print(ort.to_string(index=False))
        print(f"[H02] -> {out}")
    oz.update(egitim_sure_sn=round(time.time() - t0, 1), param_sayisi=0, cihaz="cpu", alt_grup="H02")
    print(f"[H02] {oz}")
    if a.ozet_json:
        a.ozet_json.write_text(json.dumps(oz, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
