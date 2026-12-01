#!/usr/bin/env python
r"""K5 şüpheci denetim yardımcısı — H02 ablasyonu (i) [X‖A·X] ve (ii) D⁻¹A·X'in H05 protokolünde (Planetoid strat602020)
yeniden hesabı. F5 BETİMSEL; yeni formül yok (ablasyon.py AYNEN, yalnız Planetoid split şeması H05 override'ı, olcu.py ile aynı).
Amaç: (i)'nin Δρ'sının protokol duyarlılığı (H02'de §7-g: +0.130 -> +0.059).
Yalnız yeni train maskesinin etiketleri okunur (ablasyon.gorev -> H02.hazirla -> train_mask). CPU, BLAS 2.
Çıktı: sonuclar/ongorucu_H02abl_H05.csv (graf, split, olcu, deger; split=ort = 5 split ortalaması).
Kullanım: env\.venv\Scripts\python.exe varyantlar\_analiz\k5_abl_i_h05.py [--is 3]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W = HERE.parents[1]
sys.path.insert(0, str(W / "scripts"))
PLANETOID = ("cora", "citeseer", "pubmed")


def gorev(arg):
    import torch
    torch.set_num_threads(2)
    import veri_yukle as V
    for g in PLANETOID:
        V.REGISTRY[g]["default_scheme"] = "strat602020"
    spec = importlib.util.spec_from_file_location("h02abl", W / "varyantlar" / "H02-ablasyon" / "ablasyon.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    _, tr, va, te, _ = V.load_graph(arg[0], arg[1])
    assert int((tr & va).sum()) == int((tr & te).sum()) == int((va & te).sum()) == 0
    return m.gorev(arg), float(tr.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--is", dest="isci", type=int, default=3)
    a = ap.parse_args()
    import multiprocessing as mp
    import pandas as pd
    t0 = time.time()
    gorevler = [(g, s, 100) for g in PLANETOID for s in range(5)]
    with mp.get_context("spawn").Pool(a.isci) as pool:
        sonuc = list(pool.imap_unordered(gorev, gorevler, chunksize=1))
    rows = []
    for (g, s, o, dt), ntr in sonuc:
        print(f"[k5-abl-H05] {g} s{s} n_train={ntr:.0f}: " + " ".join(f"{k}={100 * (v[0] - v[1]):+.2f}" for k, v in o.items())
              + f" {dt:.1f}s", flush=True)
        for k, (ag, ax) in o.items():
            rows.append(dict(graf=g, split=str(s), olcu=f"H02abl_{k}_dkr", deger=100.0 * (ag - ax)))
    R = pd.DataFrame(rows)
    ek = [dict(graf=g, split="ort", olcu=o, deger=float(np.nanmean(sub.deger))) for (g, o), sub in R.groupby(["graf", "olcu"])]
    R = pd.concat([R, pd.DataFrame(ek)]).sort_values(["olcu", "graf", "split"]).reset_index(drop=True)
    R.to_csv(W / "sonuclar" / "ongorucu_H02abl_H05.csv", index=False)
    print(json.dumps(dict(n_gorev=len(sonuc), sure_sn=round(time.time() - t0, 1)), ensure_ascii=False))


if __name__ == "__main__":
    main()
