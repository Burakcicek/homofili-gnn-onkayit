#!/usr/bin/env python
r"""H04 — Çoğunluk-homofilik düğüm oranı (kart hipotezler/H04.md, HM-4).

Ebeveyn: train-modu h_node (Pei vd. 2020 β; train-indüklenmiş altgraf; izole düğüm ortalamaya girmez;
`homofili_olculer.h_node(..., izole="haric")`). TEK fark: graf düzeyine indirgeme
    ebeveyn: ort_v h_v              (d_train(v) ≥ 1)
    H04    : |{v : h_v > 0.5}| / |{v : d_train(v) ≥ 1}|      (eşik 0.5 sabit; ayar yok)
h_v = v'nin train komşuları içinde aynı etiketli oranı; altgraf = `torch_geometric.utils.subgraph(known, …)` (rakip ile
aynı çağrı), known = split s'nin train maskesi. Yalnız train düğümlerinin etiketi okunur (ANALIZ-PLANI §3.1).
Ölçüler (olcu): H04 (birincil), H04_n_dugum (d_train ≥ 1 olan train düğümü sayısı; < 30 işaretlenir, çıkarılmaz),
H04_hv_var (h_v varyansı, F5 betimsel), H04_ebeveyn_h_node (ebeveynin yeniden hesabı; K3 CSV ile sadakat denetimi).
Kenarsız altgraf (B5) -> NaN. Graf düzeyi (split=ort) = S_g üzerinden NaN-dışı ortalama (§3.2).

Kullanım (workspace kökünden; BLAS iş parçacığı 2):
  env\.venv\Scripts\python.exe varyantlar\H04-cogunluk-homofili\hesapla.py                       # -> sonuclar/ongorucu_H04.csv
  env\.venv\Scripts\python.exe varyantlar\H04-cogunluk-homofili\hesapla.py --cikti <yol>         # §8-5 ikinci koşum
  env\.venv\Scripts\python.exe varyantlar\H04-cogunluk-homofili\hesapla.py --permutasyon-testi   # -> sonuclar/permutasyon_H04.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import subgraph

HERE = Path(__file__).resolve().parent
W = HERE.parents[1]
sys.path.insert(0, str(W / "scripts"))
sys.path.insert(0, str(W / "varyantlar" / "_analiz"))
import homofili_olculer as HO  # noqa: E402

S_G10 = ("roman-empire", "minesweeper")
ESIK = 0.5
OLCU = ("H04", "H04_n_dugum", "H04_hv_var", "H04_ebeveyn_h_node")


def s_g(graf: str) -> range:
    return range(10) if graf in S_G10 else range(5)


def yerel_homofili(graf: str, split: int):
    """-> (h_v dizisi [d_train ≥ 1 düğümleri], ebeveyn h_node). HO.load_graph çağrı anında okunur (permütasyon sarmalayıcısı)."""
    data, trm, _, _, _ = HO.load_graph(graf, split)
    n = int(data.num_nodes)
    y = data.y.view(-1).long()
    known = trm.bool()
    sei, _ = subgraph(known, data.edge_index, relabel_nodes=True, num_nodes=n)
    ys = y[known]
    nk = int(known.sum())
    if sei.size(1) == 0:
        return np.array([]), float("nan")
    src, dst = sei[0], sei[1]
    same = (ys[src] == ys[dst]).double()                       # HO.h_node ile aynı sayım
    s = torch.zeros(nk, dtype=torch.float64).index_add_(0, dst, same)
    d = torch.zeros(nk, dtype=torch.float64).index_add_(0, dst, torch.ones_like(same))
    hv = (s[d > 0] / d[d > 0]).numpy()
    return hv, HO.h_node(src, dst, ys, nk, izole="haric")


def h04(hv: np.ndarray) -> float:
    return float((hv > ESIK).mean()) if hv.size else float("nan")


def tek(graf: str, split: int) -> dict:
    hv, eb = yerel_homofili(graf, split)
    return {"H04": h04(hv), "H04_n_dugum": float(hv.size), "H04_hv_var": float(hv.var()) if hv.size else float("nan"),
            "H04_ebeveyn_h_node": eb}


def hesapla(cikti: Path) -> pd.DataFrame:
    from veri_yukle import list_graphs, clear_cache
    rows = []
    for g in list_graphs():
        for s in s_g(g):
            o = tek(g, s)
            rows += [dict(graf=g, split=str(s), olcu=k, deger=v) for k, v in o.items()]
        clear_cache()
    R = pd.DataFrame(rows)
    ek = []
    for (g, o), sub in R.groupby(["graf", "olcu"]):
        v = sub.deger.astype(float)
        ek.append(dict(graf=g, split="ort", olcu=o, deger=float(np.nanmean(v)) if v.notna().any() else np.nan))
    R = pd.concat([R, pd.DataFrame(ek)]).sort_values(["olcu", "graf", "split"]).reset_index(drop=True)
    R.to_csv(cikti, index=False)
    return R


def sadakat(R: pd.DataFrame) -> dict:
    """Ebeveyn h_node'un yeniden hesabı K3 CSV (6 ondalık) ile eşleşiyor mu (aynı altgraf/izole kuralı)."""
    T = pd.read_csv(W / "sonuclar" / "olculer_train.csv", dtype={"split": str})
    T = T[T.olcu == "h_node"].set_index(["graf", "split"]).deger.astype(float)
    E = R[(R.olcu == "H04_ebeveyn_h_node") & (R.split != "ort")].set_index(["graf", "split"]).deger.astype(float)
    df = pd.concat([E.rename("yeni"), T.rename("k3")], axis=1, join="inner")
    both_nan = df.yeni.isna() & df.k3.isna()
    fark = (df.yeni - df.k3).abs()[~both_nan]
    return dict(n=int(len(df)), n_ikisi_nan=int(both_nan.sum()), maks_fark=float(fark.max()),
                nan_uyumsuz=int((df.yeni.isna() ^ df.k3.isna()).sum()), ok=bool(fark.max() <= 5e-7 and not (df.yeni.isna() ^ df.k3.isna()).any()))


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
                o = tek(g, 0)
                kayit[g][kip] = o["H04"]
                ayrinti[g][kip] = dict(H04=repr(o["H04"]), n_dugum=o["H04_n_dugum"], degisen_etiket=lg.son_degisen,
                                       karisan_kume=lg.son_kume)
    finally:
        HO.load_graph = orij
    s = PM.sonuc_degerlendir(kayit)
    kd = PM.kod_denetimi(sorted(HERE.glob("*.py")) + [W / "varyantlar" / "_analiz" / "permutasyon.py"])
    s.update(kart="H04", ayrinti=ayrinti, kod_denetimi=kd, kod_denetimi_ok=kd["kod_denetimi_ok"], split=0,
             seed=PM.SEED, zaman=time.strftime("%Y-%m-%d %H:%M:%S"))
    cikti.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--permutasyon-testi", action="store_true")
    ap.add_argument("--cikti", type=Path, default=None)
    ap.add_argument("--ozet-json", type=Path, default=None, help="kosum.py sarmalayıcısı için özet")
    a = ap.parse_args()
    torch.set_num_threads(2)
    t0 = time.time()
    if a.permutasyon_testi:
        out = a.cikti or W / "sonuclar" / "permutasyon_H04.json"
        s = permutasyon_testi(out)
        oz = dict(permutasyon_ok=s["permutasyon_ok"], kod_denetimi_ok=s["kod_denetimi_ok"])
        print(json.dumps(s["graflar"], ensure_ascii=False, indent=1))
    else:
        out = a.cikti or W / "sonuclar" / "ongorucu_H04.csv"
        R = hesapla(out)
        sd = sadakat(R)
        ort = R[R.split == "ort"].pivot(index="graf", columns="olcu", values="deger")
        az = ort[ort.H04_n_dugum < 30].index.tolist()
        oz = dict(n_graf=int(len(ort)), n_sonlu=int(ort.H04.notna().sum()), az_dugum_30=az, sadakat_ebeveyn=sd)
        print(ort.to_string())
    oz.update(egitim_sure_sn=round(time.time() - t0, 1), param_sayisi=0, cihaz="cpu", alt_grup="H04")
    print(f"[H04] -> {out}  {json.dumps(oz, ensure_ascii=False)}")
    if a.ozet_json:
        a.ozet_json.write_text(json.dumps(oz, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
