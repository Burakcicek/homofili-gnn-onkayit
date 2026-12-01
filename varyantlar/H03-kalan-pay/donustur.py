#!/usr/bin/env python
r"""H03 — Kalan-pay ağırlıklı düzeltilmiş homofili: H03_s = h_adj^train_s × (1 − â_norm,s)  (kart hipotezler/H03.md).

â = h_kr_acc_ham (yalnız-öznitelik NNGP-KR, train-içi CPM bölmesi), â_norm = clip((â − 1/C)/(1 − 1/C), 0, 1).
Ebeveynden (train h_adj) tek fark: (1 − â_norm) çarpanı. Serbest parametre yok. h_adj NaN ise H03_s NaN.
Girdi: sonuclar/olculer_train.csv (rakip, train modu) + C (veri_yukle.load_graph, sınıf sayısı = meta bilgi).
Graf düzeyi (split=ort) = S_g üzerinden NaN-dışı ortalama (ANALIZ-PLANI §3.2). Ölçüler: H03, H03_kalan_pay.

Kullanım (workspace kökünden; BLAS iş parçacığı 2):
  env\.venv\Scripts\python.exe varyantlar\H03-kalan-pay\donustur.py                      # -> sonuclar/ongorucu_H03.csv
  env\.venv\Scripts\python.exe varyantlar\H03-kalan-pay\donustur.py --permutasyon-testi  # -> sonuclar/permutasyon_H03.json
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

S_G10 = ("roman-empire", "minesweeper")


def s_g(graf: str) -> range:
    return range(10) if graf in S_G10 else range(5)


def kalan_pay(a_ham: float, C: int) -> float:
    a_norm = min(1.0, max(0.0, (a_ham - 1.0 / C) / (1.0 - 1.0 / C)))
    return 1.0 - a_norm


def h03(h_adj: float, a_ham: float, C: int) -> float:
    return h_adj * kalan_pay(a_ham, C) if np.isfinite(h_adj) else float("nan")


def sinif_sayisi(graf: str) -> int:
    import veri_yukle as V
    data, _, _, _, _ = V.load_graph(graf, 0)
    C = int(data.y.max()) + 1          # rakip homofili_olculer.hesapla ile aynı tanım
    V.clear_cache()
    return C


def donustur(cikti: Path) -> pd.DataFrame:
    T = pd.read_csv(W / "sonuclar" / "olculer_train.csv")
    T = T[T.olcu.isin(["h_adj", "h_kr_acc_ham"])]
    P = T.pivot_table(index=["graf", "split"], columns="olcu", values="deger", aggfunc="first", dropna=False).reset_index()
    P["split"] = P.split.astype(int)
    Cs = {g: sinif_sayisi(g) for g in sorted(P.graf.unique())}
    P["C"] = P.graf.map(Cs)
    P["H03"] = [h03(h, a, c) for h, a, c in zip(P.h_adj, P.h_kr_acc_ham, P.C)]
    P["H03_kalan_pay"] = [kalan_pay(a, c) for a, c in zip(P.h_kr_acc_ham, P.C)]
    rows = []
    for o in ("H03", "H03_kalan_pay"):
        rows += [dict(graf=g, split=str(s), olcu=o, deger=v) for g, s, v in zip(P.graf, P.split, P[o])]
        for g, sub in P.groupby("graf"):
            v = sub[sub.split.isin(list(s_g(g)))][o]
            rows.append(dict(graf=g, split="ort", olcu=o, deger=float(np.nanmean(v)) if v.notna().any() else np.nan))
    O = pd.DataFrame(rows).sort_values(["olcu", "graf", "split"]).reset_index(drop=True)
    O.to_csv(cikti, index=False)
    print("C:", Cs)
    return O


def permutasyon_testi(cikti: Path) -> dict:
    import homofili_olculer as HO
    import permutasyon as PM
    orij = HO.load_graph
    kayit, ayrinti = {}, {}
    T = pd.read_csv(W / "sonuclar" / "olculer_train.csv")
    try:
        for g in ("roman-empire", "cora"):
            C = int(orij(g, 0)[0].y.max()) + 1
            kayit[g], ayrinti[g] = {}, {}
            for kip in PM.KIPLER:
                lg = PM.yukleyici(orij, kip)
                HO.load_graph = lg
                t0 = time.time()
                o = HO.hesapla(g, "train", 0, 100)
                kayit[g][kip] = h03(o["h_adj"], o["h_kr_acc_ham"], C)
                ayrinti[g][kip] = dict(h_adj=repr(o["h_adj"]), acc_ham=repr(o["h_kr_acc_ham"]), C=C,
                                       degisen_etiket=lg.son_degisen, karisan_kume=lg.son_kume, sure_sn=round(time.time() - t0, 1))
            c = T[(T.graf == g) & (T.split.astype(str) == "0")].set_index("olcu").deger.astype(float)
            ayrinti[g]["k3_csv_h03"] = h03(c["h_adj"], c["h_kr_acc_ham"], C)
            ayrinti[g]["k3_csv_fark"] = abs(kayit[g]["yok"] - ayrinti[g]["k3_csv_h03"])
    finally:
        HO.load_graph = orij
    s = PM.sonuc_degerlendir(kayit)
    kd = PM.kod_denetimi(sorted(HERE.glob("*.py")) + [W / "varyantlar" / "_analiz" / "permutasyon.py"])
    s.update(kart="H03", ayrinti=ayrinti, kod_denetimi=kd, kod_denetimi_ok=kd["kod_denetimi_ok"], split=0,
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
        out = a.cikti or W / "sonuclar" / "permutasyon_H03.json"
        s = permutasyon_testi(out)
        oz = dict(permutasyon_ok=s["permutasyon_ok"], kod_denetimi_ok=s["kod_denetimi_ok"])
        print(json.dumps(s["graflar"], ensure_ascii=False, indent=1))
    else:
        out = a.cikti or W / "sonuclar" / "ongorucu_H03.csv"
        O = donustur(out)
        ort = O[(O.split == "ort") & (O.olcu == "H03")]
        oz = dict(n_graf=int(len(ort)), n_sonlu=int(ort.deger.notna().sum()))
        print(ort.to_string(index=False))
    oz.update(egitim_sure_sn=round(time.time() - t0, 1), param_sayisi=0, cihaz="cpu", alt_grup="H03")
    print(f"[H03] -> {out}  {oz}")
    if a.ozet_json:
        a.ozet_json.write_text(json.dumps(oz, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
