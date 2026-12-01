#!/usr/bin/env python
r"""H02 ablasyonları (i)–(ii) — kart hipotezler/H02.md "Ablasyon planı" (ÖLDÜR -> yalnız (i)–(ii), F5, BETİMSEL; karara girmez).

H02 (ÖLDÜR): φ = [X ‖ D⁻¹A·X]. Ablasyonlar, H02'nin iki bileşenini ayırır (her biri H02'den tek fark):
  (i)  yalnız birleştirme   φ = [X ‖ A·X]    (normalizasyonsuz komşu bloğu)
  (ii) yalnız normalizasyon φ = D⁻¹A·X      (ego bloğu yok)
Akış `varyantlar/H02-ego-ayrik-cpm/hesapla.cpm_phi` ile birebir (NNGP-KR arc-cos, 500 alt örnek, 100 tekrar, iç 60/40,
seed 1000·(s+1), yalnız train etiketi); yalnız Gs satırı değişir. H02 betiği DEĞİŞTİRİLMEZ, yardımcıları içe aktarılır.
Sadakat: phi='ego_ort' H02 cpm_phi ile ve phi='AX' rakip cpm ile bit-bit aynı olmalı (--duman).
Çıktı: sonuclar/ongorucu_H02abl.csv (olcu H02abl_i_dkr, H02abl_ii_dkr; split=ort S_g ortalaması).

Kullanım (workspace kökünden; BLAS iş parçacığı 2):
  env\.venv\Scripts\python.exe varyantlar\H02-ablasyon\ablasyon.py --duman
  env\.venv\Scripts\python.exe varyantlar\H02-ablasyon\ablasyon.py --is 3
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

_spec = importlib.util.spec_from_file_location("h02_hesapla", W / "varyantlar" / "H02-ego-ayrik-cpm" / "hesapla.py")
H02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H02)

PHI = {"i": "ego_A", "ii": "DA"}


def harita(X, A, DA, samp, phi):
    if phi == "AX":
        return A[samp] @ X
    if phi == "DA":
        return DA[samp] @ X
    komsu = (DA if phi == "ego_ort" else A)[samp] @ X
    if sp.issparse(X):
        return sp.hstack([X[samp], komsu])
    return np.hstack([np.asarray(X[samp]), np.asarray(komsu)])


def cpm_phi(X, A, DA, y, cand, C, epochs=100, sample_max=500, seed=0, phi="ego_A"):
    """H02.cpm_phi ile birebir akış; yalnız Gs = harita(...)."""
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
        Gs = harita(X, A, DA, samp, phi)
        Xs = Xs.toarray() if sp.issparse(Xs) else np.asarray(Xs)
        Gs = Gs.toarray() if sp.issparse(Gs) else np.asarray(Gs)
        Xs, Gs = Xs.astype(np.float64), Gs.astype(np.float64)
        KG, KX = HO._arccos_kernel(Gs), HO._arccos_kernel(Xs)
        Ytr = eye[ls[itr]]
        pg = KG[np.ix_(iva, itr)] @ (np.linalg.pinv(KG[np.ix_(itr, itr)]) @ Ytr)
        px = KX[np.ix_(iva, itr)] @ (np.linalg.pinv(KX[np.ix_(itr, itr)]) @ Ytr)
        Gr[j], Xr[j] = float((pg.argmax(1) == ls[iva]).mean()), float((px.argmax(1) == ls[iva]).mean())
    return float(Gr.mean()), float(Xr.mean())


def gorev(arg):
    graf, split, epochs = arg
    import torch
    torch.set_num_threads(2)
    t0 = time.time()
    X, A, y, known, C = H02.hazirla(graf, split)
    DA = H02.ortalama_komsu(A)
    out = {}
    for ad, phi in PHI.items():
        ag, ax = cpm_phi(X, A, DA, y, known, C, epochs=epochs, seed=1000 * (split + 1), phi=phi)
        out[ad] = (ag, ax)
    return graf, split, out, time.time() - t0


def duman() -> dict:
    out = {}
    for g in ("roman-empire", "cora"):
        X, A, y, known, C = H02.hazirla(g, 0)
        DA = H02.ortalama_komsu(A)
        a = cpm_phi(X, A, DA, y, known, C, epochs=5, seed=1000, phi="ego_ort")
        b = H02.cpm_phi(X, A, DA, y, known, C, epochs=5, seed=1000, phi="ego_ort")
        c = cpm_phi(X, A, DA, y, known, C, epochs=5, seed=1000, phi="AX")
        _, h_ag, h_ax = HO.cpm(X, A, y, known, C, "kernel_reg1", epochs=5, seed=1000)
        v = {k: cpm_phi(X, A, DA, y, known, C, epochs=5, seed=1000, phi=p) for k, p in PHI.items()}
        out[g] = dict(sadakat_H02_bitbit=bool(a == b), sadakat_rakip_bitbit=bool(c == (h_ag, h_ax)),
                      abl={k: 100 * (x[0] - x[1]) for k, x in v.items()})
    out["duman_ok"] = all(v["sadakat_H02_bitbit"] and v["sadakat_rakip_bitbit"] for v in out.values())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duman", action="store_true")
    ap.add_argument("--is", dest="isci", type=int, default=3)
    ap.add_argument("--ozet-json", type=Path, default=None)
    a = ap.parse_args()
    t0 = time.time()
    if a.duman:
        s = duman()
        print(json.dumps(s, ensure_ascii=False, indent=1))
        oz = dict(duman_ok=s["duman_ok"])
    else:
        import pandas as pd
        from veri_yukle import list_graphs
        gorevler = [(g, s, 100) for g in list_graphs() for s in H02.s_g(g)]
        print(f"[H02abl] {len(gorevler)} görev, {a.isci} işçi, BLAS={os.environ.get('OMP_NUM_THREADS')}", flush=True)
        import multiprocessing as mp
        sonuc = []
        with mp.get_context("spawn").Pool(a.isci) as pool:
            for r in pool.imap_unordered(gorev, gorevler, chunksize=1):
                sonuc.append(r)
                print(f"[H02abl] {r[0]} s{r[1]}: " + " ".join(f"{k}={100 * (v[0] - v[1]):+.2f}" for k, v in r[2].items())
                      + f" {r[3]:.1f}s ({len(sonuc)}/{len(gorevler)})", flush=True)
        rows = []
        for g, s, o, _ in sonuc:
            for k, (ag, ax) in o.items():
                rows.append(dict(graf=g, split=str(s), olcu=f"H02abl_{k}_dkr", deger=100.0 * (ag - ax)))
        R = pd.DataFrame(rows)
        ek = [dict(graf=g, split="ort", olcu=o, deger=float(np.nanmean(sub.deger))) for (g, o), sub in R.groupby(["graf", "olcu"])]
        R = pd.concat([R, pd.DataFrame(ek)]).sort_values(["olcu", "graf", "split"]).reset_index(drop=True)
        R.to_csv(W / "sonuclar" / "ongorucu_H02abl.csv", index=False)
        oz = dict(n_gorev=len(sonuc), gorev_sure_maks_sn=round(max(r[3] for r in sonuc), 1))
    oz.update(egitim_sure_sn=round(time.time() - t0, 1), param_sayisi=0, cihaz="cpu", alt_grup="H02abl")
    print(f"[H02abl] {json.dumps(oz, ensure_ascii=False)}")
    if a.ozet_json:
        a.ozet_json.write_text(json.dumps(oz, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
