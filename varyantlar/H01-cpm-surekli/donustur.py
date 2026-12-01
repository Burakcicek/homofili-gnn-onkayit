#!/usr/bin/env python
r"""H01 — Sürekli CPM-KR kazancı: H01_dkr = 100·(h_kr_acc_graf − h_kr_acc_ham)  (puan; kart hipotezler/H01.md).

Ebeveynden (train h_kr p-skoru) tek fark: Welch-t p-skoru yerine aynı 100 alt-örneklemin ortalama doğruluk farkı.
Girdi YALNIZ sonuclar/olculer_train.csv (rakip, train modu: yalnız train_mask[:, s] etiketleri; K3, sha256 kilitli).
Graf düzeyi (split=ort) = S_g üzerinden NaN-dışı ortalama (ANALIZ-PLANI §2.4-2, §3.2); 10 split satırı §7-d için yazılır.

Kullanım (workspace kökünden; BLAS iş parçacığı 2 = K3 ile aynı):
  $env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'
  env\.venv\Scripts\python.exe varyantlar\H01-cpm-surekli\donustur.py                      # -> sonuclar/ongorucu_H01.csv
  env\.venv\Scripts\python.exe varyantlar\H01-cpm-surekli\donustur.py --permutasyon-testi  # -> sonuclar/permutasyon_H01.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
W = HERE.parents[1]
sys.path.insert(0, str(W / "scripts"))
sys.path.insert(0, str(W / "varyantlar" / "_analiz"))

# S_g (ANALIZ-PLANI §1): roman-empire ve minesweeper {0..9}, diğerleri {0..4}
S_G10 = ("roman-empire", "minesweeper")


def s_g(graf: str) -> range:
    return range(10) if graf in S_G10 else range(5)


def h01(acc_graf: float, acc_ham: float) -> float:
    return 100.0 * (acc_graf - acc_ham)


def donustur(cikti: Path) -> pd.DataFrame:
    T = pd.read_csv(W / "sonuclar" / "olculer_train.csv")
    T = T[T.olcu.isin(["h_kr_acc_graf", "h_kr_acc_ham"])]
    P = T.pivot_table(index=["graf", "split"], columns="olcu", values="deger", aggfunc="first").reset_index()
    P["split"] = P.split.astype(int)
    P["deger"] = [h01(a, b) for a, b in zip(P.h_kr_acc_graf, P.h_kr_acc_ham)]
    rows = [dict(graf=g, split=str(s), olcu="H01_dkr", deger=v) for g, s, v in zip(P.graf, P.split, P.deger)]
    for g, sub in P.groupby("graf"):
        v = sub[sub.split.isin(list(s_g(g)))].deger
        rows.append(dict(graf=g, split="ort", olcu="H01_dkr", deger=float(np.nanmean(v)) if v.notna().any() else np.nan))
    O = pd.DataFrame(rows).sort_values(["graf", "split"]).reset_index(drop=True)
    O.to_csv(cikti, index=False)
    return O


def permutasyon_testi(cikti: Path) -> dict:
    import homofili_olculer as HO
    import permutasyon as PM
    orij = HO.load_graph
    kayit, ayrinti = {}, {}
    T = pd.read_csv(W / "sonuclar" / "olculer_train.csv")
    try:
        for g in ("roman-empire", "cora"):
            kayit[g], ayrinti[g] = {}, {}
            for kip in PM.KIPLER:
                lg = PM.yukleyici(orij, kip)
                HO.load_graph = lg
                t0 = time.time()
                o = HO.hesapla(g, "train", 0, 100)
                kayit[g][kip] = h01(o["h_kr_acc_graf"], o["h_kr_acc_ham"])
                ayrinti[g][kip] = dict(acc_graf=repr(o["h_kr_acc_graf"]), acc_ham=repr(o["h_kr_acc_ham"]),
                                       degisen_etiket=lg.son_degisen, karisan_kume=lg.son_kume, sure_sn=round(time.time() - t0, 1))
            # §8-5 yeniden üretim: referans değer K3 CSV'siyle (6 ondalık) uyumlu mu
            c = T[(T.graf == g) & (T.split.astype(str) == "0")].set_index("olcu").deger.astype(float)
            ayrinti[g]["k3_csv_h01"] = h01(c["h_kr_acc_graf"], c["h_kr_acc_ham"])
            ayrinti[g]["k3_csv_fark"] = abs(kayit[g]["yok"] - ayrinti[g]["k3_csv_h01"])
    finally:
        HO.load_graph = orij
    s = PM.sonuc_degerlendir(kayit)
    kd = PM.kod_denetimi(sorted(HERE.glob("*.py")) + [W / "varyantlar" / "_analiz" / "permutasyon.py"])
    s.update(kart="H01", ayrinti=ayrinti, kod_denetimi=kd, kod_denetimi_ok=kd["kod_denetimi_ok"], split=0,
             seed=PM.SEED, zaman=time.strftime("%Y-%m-%d %H:%M:%S"))
    cikti.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--permutasyon-testi", action="store_true")
    ap.add_argument("--cikti", type=Path, default=None)
    ap.add_argument("--ozet-json", type=Path, default=None, help="kosum.py sarmalayıcısı için özet")
    a = ap.parse_args()
    t0 = time.time()
    if a.permutasyon_testi:
        out = a.cikti or W / "sonuclar" / "permutasyon_H01.json"
        s = permutasyon_testi(out)
        oz = dict(permutasyon_ok=s["permutasyon_ok"], kod_denetimi_ok=s["kod_denetimi_ok"])
        print(json.dumps(s["graflar"], ensure_ascii=False, indent=1))
    else:
        out = a.cikti or W / "sonuclar" / "ongorucu_H01.csv"
        O = donustur(out)
        ort = O[O.split == "ort"]
        oz = dict(n_graf=int(len(ort)), n_sonlu=int(ort.deger.notna().sum()))
        print(ort.to_string(index=False))
    oz.update(egitim_sure_sn=round(time.time() - t0, 1), param_sayisi=0, cihaz="cpu", alt_grup="H01")
    print(f"[H01] -> {out}  {oz}")
    if a.ozet_json:
        a.ozet_json.write_text(json.dumps(oz, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
