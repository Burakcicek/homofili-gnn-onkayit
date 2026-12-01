#!/usr/bin/env python
r"""H05 — strat602020 şemasında Planetoid train-modu ölçüleri (kart Uygulama notu) + F3 öngörücüleri (§7-g).

Aynı override (kos.py): veri_yukle.REGISTRY[g]["default_scheme"] = "strat602020" (g ∈ cora, citeseer, pubmed; süreç içi).
  (1) rakip: homofili_olculer.hesapla(g, "train", s, 100) AYNEN (değiştirilmez) -> sonuclar/olculer_train_H05.csv
      (biçim olculer_train.csv ile aynı: graf, split, olcu, deger 6 ondalık; yalnız 3 graf × split 0–4).
  (2) §7-g: F3 kart öngörücüleri aynı override ile, kartların kendi fonksiyonlarıyla (H01 h01, H03 h03 yeni train
      ölçülerinden; H02 hesapla.gorev; H04 hesapla.tek) -> sonuclar/ongorucu_F3_H05.csv (graf, split, olcu, deger).
Yalnız yeni train maskesinin etiketleri okunur (ANALIZ-PLANI §3.1). BLAS iş parçacığı 2 (K3/Tur 1 ile aynı).
Kullanım: env\.venv\Scripts\python.exe varyantlar\H05-planetoid-602020\olcu.py [--is 3]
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
sys.path.insert(0, str(W / "varyantlar" / "_analiz"))

PLANETOID = ("cora", "citeseer", "pubmed")
SEMA = "strat602020"


def override():
    import veri_yukle as V
    for g in PLANETOID:
        V.REGISTRY[g]["default_scheme"] = SEMA
    return V


def modul(ad: str, yol: Path):
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def gorev(arg):
    """Tek (graf, split): rakip train ölçüleri + H02 + H04. Her süreçte override yeniden uygulanır (spawn)."""
    g, s = arg
    import torch
    torch.set_num_threads(2)
    V = override()
    import homofili_olculer as HO
    t0 = time.time()
    _, tr, va, te, _ = V.load_graph(g, s)
    assert int((tr & va).sum()) == int((tr & te).sum()) == int((va & te).sum()) == 0
    o = HO.hesapla(g, "train", s, 100)
    o["n_train"] = float(tr.sum())
    H02 = modul("h02_hesapla", W / "varyantlar" / "H02-ego-ayrik-cpm" / "hesapla.py")
    _, _, ag, ax, _ = H02.gorev((g, s, 100))
    H04 = modul("h04_hesapla", W / "varyantlar" / "H04-cogunluk-homofili" / "hesapla.py")
    f3 = {"H02_dkr": H02.dkr(ag, ax), "H04": H04.tek(g, s)["H04"]}
    return g, s, o, f3, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--is", dest="isci", type=int, default=3)
    ap.add_argument("--ozet-json", type=Path, default=None)
    a = ap.parse_args()
    import pandas as pd
    t0 = time.time()
    gorevler = [(g, s) for g in PLANETOID for s in range(5)]
    if a.isci > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.isci) as pool:
            sonuc = list(pool.imap_unordered(gorev, gorevler, chunksize=1))
    else:
        sonuc = [gorev(t) for t in gorevler]
    sonuc.sort(key=lambda r: (PLANETOID.index(r[0]), r[1]))
    rows, f3rows = [], []
    H01 = modul("h01_donustur", W / "varyantlar" / "H01-cpm-surekli" / "donustur.py")
    H03 = modul("h03_donustur", W / "varyantlar" / "H03-kalan-pay" / "donustur.py")
    C = {"cora": 7, "citeseer": 6, "pubmed": 3}       # = int(y.max()) + 1 (veri_yukle; K3 ile aynı)
    for g, s, o, f3, dt in sonuc:
        print(f"[H05-olcu] {g} s{s}: {dt:.1f}s train_kenar={o['train_kenar_sayisi']} h_kr={o['h_kr']:.4f}", flush=True)
        for k, v in o.items():
            rows.append({"graf": g, "split": s, "olcu": k, "deger": f"{v:.6f}"})
        f3["H01_dkr"] = H01.h01(o["h_kr_acc_graf"], o["h_kr_acc_ham"])
        f3["H03"] = H03.h03(o["h_adj"], o["h_kr_acc_ham"], C[g])
        for k, v in f3.items():
            f3rows.append({"graf": g, "split": str(s), "olcu": k, "deger": v})
    pd.DataFrame(rows).to_csv(W / "sonuclar" / "olculer_train_H05.csv", index=False)
    F = pd.DataFrame(f3rows)
    ek = [dict(graf=g, split="ort", olcu=o, deger=float(np.nanmean(sub.deger.astype(float))))
          for (g, o), sub in F.groupby(["graf", "olcu"])]
    F = pd.concat([F, pd.DataFrame(ek)]).sort_values(["olcu", "graf", "split"]).reset_index(drop=True)
    F.to_csv(W / "sonuclar" / "ongorucu_F3_H05.csv", index=False)
    oz = dict(n_gorev=len(sonuc), gorev_sure_maks_sn=round(max(r[4] for r in sonuc), 1),
              nan_hucre=int(sum(1 for r in rows if r["deger"] == "nan")),
              egitim_sure_sn=round(time.time() - t0, 1), param_sayisi=0, cihaz="cpu", alt_grup="H05-olcu")
    print(f"[H05-olcu] {json.dumps(oz, ensure_ascii=False)}")
    if a.ozet_json:
        a.ozet_json.write_text(json.dumps(oz, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
