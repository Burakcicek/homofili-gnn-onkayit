# -*- coding: utf-8 -*-
"""homofili_olculer.py — K3 rakip ÖLÇÜLER (deterministik). Her ölçü literatür formülüyle; kaynak satırı fonksiyonda.

İki mod:
  (i)  tam   : tüm etiketlerle (veri seti karakterizasyonu; literatürle kıyas = replikasyon)  -> sonuclar/olculer_tam.csv
  (ii) train : split başına YALNIZ train etiketleriyle (sızıntısız öngörücü; val/test etiketi HİÇ okunmaz)
               -> sonuclar/olculer_train.csv
Satır biçimi: graf, split, olcu, deger   (tam modda split = "tam")

Graf: veri_yukle.load_graph standardı (öz-döngü yok, yönsüz -> her kenar iki yönlü girdi; = dgl.to_bidirected).
Train modunda etiket-yapı ölçüleri train düğümlerinin İNDÜKLENMİŞ altgrafında hesaplanır (iki ucu da train olan kenarlar);
h_agg ve CPM (KR/GNB) yapı/öznitelik olarak tüm grafı, etiket olarak yalnız train'i kullanır.

Ölçüler (kaynak):
  h_edge   Zhu vd. 2020 §2; DGL dgl.edge_homophily
  h_node   Pei vd. 2020 (β); izole düğümler ortalamaya girmez (M5 ile eşleşen konvansiyon). h_node_dgl = DGL/PyG
           (izole -> 0, ortalamaya girer) ayrıca yazılır.
  (li_node için de birincil = izolesiz örnekleme; li_node_dgl = DGL birebir.)
  h_class  Lim vd. 2021 Denk. 2; DGL dgl.linkx_homophily  (= PyG homophily(method='edge_insensitive'))
  h_adj    Platonov vd. 2023 NeurIPS §3; DGL dgl.adjusted_homophily
  li_edge  Platonov vd. 2023 NeurIPS §4; DGL dgl.edge_label_informativeness (eps=1e-8 dahil birebir)
  li_node  Platonov vd. 2023 NeurIPS §4; DGL dgl.node_label_informativeness (birebir)
  h_unb    Mironov & Prokhorenkova 2025 (yansız homofili; c_ij normalize sınıf-komşuluk matrisi)
  h_agg    Luan vd. 2022 §3; resmî kod When-Do-GNNs-Help@399b09a utils/homophily_metrics.similarity(hard=None, LP=1,
           ifsum=1), ham A (öz-döngüsüz, normalize edilmemiş; homophily_tests.py agg_homo_soft dalı full_load_data_large
           ile ham adj kullanır). Kod 2*H-1 ("LAS") döndürür; burada makaledeki H (∈[0,1]) yazılır (afin; sıra aynı).
           Kod >=10000 düğümde 10000 düğüm örnekler; burada kapalı form (z_v · Σ_u z_u) ile TÜM düğümler — örneklemesiz.
  h_kr     Luan vd. 2023 NeurIPS §5–6; resmî classifier_based_performance_metric(base_classifier='kernel_reg1',
           sample_max=500, epochs=100): NNGP (1 katman ReLU arc-cos) çekirdek regresyonu, ham A·X vs X, Welch t-testi,
           çıktı p-tabanlı skor (≈1: grafik-farkında üstün, ≈0: alt). Rastgelelik seed'li (resmî kod seed'siz).
  h_gnb    aynı, base_classifier='gnb' (sklearn GaussianNB).
Çapraz kontrol (yalnız tam mod): PyG torch_geometric.utils.homophily(method='edge'|'node'|'edge_insensitive').

Kullanım: python homofili_olculer.py [--graflar g1,g2] [--mod tam|train|ikisi] [--cpm-epoch 100]
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.stats import ttest_ind
from sklearn.naive_bayes import GaussianNB
from torch_geometric.utils import homophily as pyg_homophily, subgraph

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(HERE))
from veri_yukle import load_graph, list_graphs, n_splits, clear_cache  # noqa: E402

EPS = 1e-8


# ------------------------------------------------------------------ etiket–yapı ölçüleri
def h_edge(src, dst, y):
    """Zhu vd. 2020 §2: |{(u,v): y_u = y_v}| / |E|  (DGL edge_homophily)."""
    return float((y[src] == y[dst]).float().mean()) if src.numel() else float("nan")


def h_node(src, dst, y, n, izole="haric"):
    """Pei vd. 2020 β: düğüm başına aynı-sınıf komşu oranının ortalaması. izole='haric' (birincil): derecesi 0 olan
    düğümler ortalamaya girmez — M5 (Mironov 2025 Tablo 5) ile 4 ondalık eşleşen bu (citeseer 0.7166, computers 0.8017).
    izole='sifir': DGL node_homophily / PyG homophily('node') birebir (izole -> 0, ortalama tüm düğümler)."""
    same = (y[src] == y[dst]).double()
    s = torch.zeros(n, dtype=torch.float64).index_add_(0, dst, same)
    d = torch.zeros(n, dtype=torch.float64).index_add_(0, dst, torch.ones_like(same))
    r = torch.where(d > 0, s / d.clamp(min=1), torch.zeros_like(s))
    if izole == "haric":
        return float(r[d > 0].mean()) if (d > 0).any() else float("nan")
    return float(r.mean())


def h_class(src, dst, y, n, C):
    """Lim vd. 2021 Denk. 2; DGL linkx_homophily: 1/(C-1) Σ_k [ Σ_{v∈k} same_deg(v) / Σ_{v∈k} d(v) − n_k/n ]_+ ."""
    same = (y[src] == y[dst]).double()
    sd = torch.zeros(n, dtype=torch.float64).index_add_(0, dst, same)
    deg = torch.zeros(n, dtype=torch.float64).index_add_(0, dst, torch.ones_like(same))
    val = 0.0
    for k in range(C):
        m = y == k
        dk = float(deg[m].sum())
        if dk == 0:          # DGL'de 0/0 = nan; sınıfın kenarı yoksa katkı 0 alınır (yalnız train modunda olası)
            continue
        val += max(0.0, float(sd[m].sum()) / dk - float(m.sum()) / n)
    return val / (C - 1) if C > 1 else float("nan")


def h_adj(src, dst, y, n, C):
    """Platonov vd. 2023 §3; DGL adjusted_homophily: (h_edge − Σ_k D_k²/(2|E|)²) / (1 − Σ_k D_k²/(2|E|)²)."""
    he = h_edge(src, dst, y)
    deg = torch.zeros(n, dtype=torch.float64).index_add_(0, dst, torch.ones(dst.numel(), dtype=torch.float64))
    Dk = torch.zeros(C, dtype=torch.float64).index_add_(0, y, deg)
    adjust = float((Dk ** 2).sum()) / float(src.numel()) ** 2
    return (he - adjust) / (1 - adjust) if adjust < 1 else float("nan")   # tüm kenar uçları tek sınıfta -> tanımsız


def li_edge(src, dst, y, n, C):
    """Platonov vd. 2023 §4; DGL edge_label_informativeness (birebir, eps=1e-8 her hücreye eklenir):
    LI_edge = 2 − Σ p(c1,c2) log p(c1,c2) / Σ p̄(c) log p̄(c)."""
    deg = torch.zeros(n, dtype=torch.float64).index_add_(0, dst, torch.ones(dst.numel(), dtype=torch.float64))
    pbar = torch.zeros(C, dtype=torch.float64).index_add_(0, y, deg)
    pbar = pbar / pbar.sum()
    P = torch.zeros(C, C, dtype=torch.float64)
    P.index_put_((y[src], y[dst]), torch.ones(src.numel(), dtype=torch.float64), accumulate=True)
    P = P / P.sum() + EPS
    num = float((P * torch.log(P)).sum())
    den = float((pbar * torch.log(pbar)).nan_to_num(0.0).sum())   # DGL: 0·log0 = nan olur; boş sınıf yalnız train modunda
    return 2 - num / den if den != 0 else float("nan")             # tek sınıf -> H=0 -> tanımsız


def li_node(src, dst, y, n, C, izole="haric"):
    """Platonov vd. 2023 §4; DGL node_label_informativeness: önce derecesi>0 düğüm u, sonra komşu v örneklenir;
    LI_node = − Σ p(c1,c2) log[p(c1,c2)/(p(c1) p̄(c2))] / Σ p(c) log p(c).
    izole='dahil' -> DGL birebir (p(c) TÜM düğümlerden; izole düğüm örneklenemediği hâlde). izole='haric' (birincil)
    -> p(c) derecesi>0 düğümlerden = tanımla tutarlı; T5 ile eşleşen bu (amazon-computers 0.6236 -> 0.62; DGL 0.6253)."""
    deg = torch.zeros(n, dtype=torch.float64).index_add_(0, dst, torch.ones(dst.numel(), dtype=torch.float64))
    w = (deg > 0).double() if izole == "haric" else torch.ones(n, dtype=torch.float64)
    pc = torch.zeros(C, dtype=torch.float64).index_add_(0, y, w)
    pc = pc / pc.sum()
    pbar = torch.zeros(C, dtype=torch.float64).index_add_(0, y, deg)
    pbar = pbar / pbar.sum()
    nz = float((deg > 0).sum())
    P = torch.zeros(C, C, dtype=torch.float64)
    P.index_put_((y[src], y[dst]), 1.0 / (nz * deg[src]), accumulate=True)
    P = P + EPS
    with np.errstate(all="ignore"):
        lg = torch.log(P / (pc[:, None] * pbar[None, :]))
    num = float((P * lg).nan_to_num(0.0, posinf=0.0, neginf=0.0).sum())
    den = float((pc * torch.log(pc)).nan_to_num(0.0).sum())
    return -num / den if den != 0 else float("nan")


def h_unb(src, dst, y, C):
    """Mironov & Prokhorenkova 2025: c_ij = (i,j) sınıf çiftli kenar-ucu oranı (simetrik, Σ=1);
    h_unb = Σ_{i<j}(sqrt(c_ii c_jj) − c_ij) / Σ_{i<j}(sqrt(c_ii c_jj) + c_ij)."""
    P = torch.zeros(C, C, dtype=torch.float64)
    P.index_put_((y[src], y[dst]), torch.ones(src.numel(), dtype=torch.float64), accumulate=True)
    P = P / P.sum()
    num = den = 0.0
    for i in range(C):
        for j in range(i + 1, C):
            r = math.sqrt(float(P[i, i] * P[j, j]))
            num += r - float(P[i, j]); den += r + float(P[i, j])
    return num / den if den > 0 else float("nan")


# ------------------------------------------------------------------ öznitelik/yayılım tabanlı (Luan)
def adj_scipy(src, dst, n):
    """Ham A (öz-döngüsüz, normalize edilmemiş) — Luan full_load_data_large çıktısıyla aynı rol."""
    return sp.csr_matrix((np.ones(src.numel()), (dst.numpy(), src.numpy())), shape=(n, n))


def h_agg(A, y, known, C):
    """Luan vd. 2022; When-Do-GNNs-Help similarity(features=Y_onehot, adj=A, hard=None, LP=1, ifsum=1):
    S = (A Y)(A Y)^T; W[v,c] = Σ_{u∈V_e, y_u=c} S[v,u]; düğüm v sayılır ⇔
    (W[v,y_v]/n_{y_v}) / ((Σ_c W[v,c] − W[v,y_v]) / (|V_e| − n_{y_v})) ≥ 1   (NaN -> 0).  H = sayılan oran.
    Y satırları yalnız `known` düğümlerde dolu (train modunda train); V_e = known."""
    n = A.shape[0]
    Y = np.zeros((n, C))
    idx = np.flatnonzero(known)
    Y[idx, y[idx]] = 1.0
    Z = A @ Y                                   # [n, C]
    Ze, ye = Z[idx], y[idx]
    Sc = np.zeros((C, C))                       # Σ_{u∈V_e, y_u=c} z_u
    np.add.at(Sc, ye, Ze)
    W = Ze @ Sc.T                               # [|V_e|, C]
    nk = np.bincount(ye, minlength=C).astype(float)
    same = W[np.arange(idx.size), ye] / nk[ye]
    diff = (W.sum(1) - W[np.arange(idx.size), ye]) / (idx.size - nk[ye])
    with np.errstate(all="ignore"):
        ratio = same / diff
    ratio[np.isnan(ratio)] = 0.0
    return float(np.mean(ratio >= 1))


def _rds(labels: np.ndarray, C: int, tp: float, rng: np.random.Generator):
    """Luan utils.random_disassortative_splits (birebir mantık; torch.randperm yerine seed'li numpy)."""
    nl = labels.size
    indices = [rng.permutation(np.flatnonzero(labels == i)) for i in range(C)]
    percls = int(round(tp * (nl / C)))
    val_lb = int(round(0.2 * nl))
    tr = np.concatenate([i[:percls] for i in indices])
    rest = rng.permutation(np.concatenate([i[percls:] for i in indices]))
    m_tr = np.zeros(nl, bool); m_tr[tr] = True
    m_va = np.zeros(nl, bool); m_va[rest[:val_lb]] = True
    m_te = np.zeros(nl, bool); m_te[rest[val_lb:]] = True
    return m_tr, m_va, m_te


def _arccos_kernel(F_):
    """gntk_homophily_ n_layers=1: K = 1/π (G(π − arccos(G/‖‖)) + sqrt(‖‖² − G²)); sonra /2."""
    G = F_ @ F_.T
    dg = np.sqrt(np.clip(np.diag(G), 0, None))
    N = dg[:, None] * dg[None, :]
    N = np.where(N > EPS, N, EPS)
    with np.errstate(all="ignore"):
        ac = np.arccos(G / N)
        sq = np.sqrt(N ** 2 - G ** 2)
    ac[np.isnan(ac)] = 0; sq[np.isnan(sq)] = 0
    return (1 / math.pi * (G * (math.pi - ac) + sq)) / 2


def cpm(X, A, y, cand, C, clf, epochs=100, sample_max=500, seed=0):
    """Luan vd. 2023 classifier_based_performance_metric (birebir akış). cand: etiketi kullanılabilir düğümler.
    Dönüş: (p-tabanlı skor, ort. acc grafik-farkında, ort. acc ham)."""
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(cand)
    Gr, Xr, diff = np.zeros(epochs), np.zeros(epochs), np.zeros(epochs)
    eye = np.eye(C)
    for j in range(epochs):
        if cand.size <= sample_max:
            samp = cand
        else:
            m, _, _ = _rds(y[cand], C, sample_max / cand.size, rng)
            samp = cand[m]
        ls = y[samp]
        itr, iva, ite = _rds(ls, C, 0.6, rng)
        iva = iva | ite
        Xs = X[samp]
        Gs = A[samp] @ X
        Xs = Xs.toarray() if sp.issparse(Xs) else np.asarray(Xs)
        Gs = Gs.toarray() if sp.issparse(Gs) else np.asarray(Gs)
        Xs, Gs = Xs.astype(np.float64), Gs.astype(np.float64)
        if clf == "kernel_reg1":
            KG, KX = _arccos_kernel(Gs), _arccos_kernel(Xs)
            Ytr = eye[ls[itr]]
            pg = KG[np.ix_(iva, itr)] @ (np.linalg.pinv(KG[np.ix_(itr, itr)]) @ Ytr)
            px = KX[np.ix_(iva, itr)] @ (np.linalg.pinv(KX[np.ix_(itr, itr)]) @ Ytr)
            ag, ax = float((pg.argmax(1) == ls[iva]).mean()), float((px.argmax(1) == ls[iva]).mean())
        else:  # gnb
            ag = float((GaussianNB().fit(Gs[itr], ls[itr]).predict(Gs[iva]) == ls[iva]).mean())
            ax = float((GaussianNB().fit(Xs[itr], ls[itr]).predict(Xs[iva]) == ls[iva]).mean())
        Gr[j], Xr[j], diff[j] = ag, ax, float(ag > ax)
    _, p = ttest_ind(Xr, Gr, equal_var=False, nan_policy="propagate")
    p = float(p)
    p = p / 2 if diff.mean() <= 0.5 else 1 - p / 2
    return p, float(Gr.mean()), float(Xr.mean())


# ------------------------------------------------------------------ sürücü
def etiket_olculeri(src, dst, y, n, C):
    if src.numel() == 0:   # train modunda düşük etiket oranında (pubmed random20: 60 train düğümü) indüklenmiş altgraf kenarsız
        return {k: float("nan") for k in ("h_edge", "h_node", "h_node_dgl", "h_class", "h_adj", "li_edge", "li_node",
                                          "li_node_dgl", "h_unb")}
    return {"h_edge": h_edge(src, dst, y), "h_node": h_node(src, dst, y, n, izole="haric"),
            "h_node_dgl": h_node(src, dst, y, n, izole="sifir"), "h_class": h_class(src, dst, y, n, C),
            "h_adj": h_adj(src, dst, y, n, C), "li_edge": li_edge(src, dst, y, n, C),
            "li_node": li_node(src, dst, y, n, C, izole="haric"), "li_node_dgl": li_node(src, dst, y, n, C, izole="dahil"),
            "h_unb": h_unb(src, dst, y, C)}


def hesapla(graf, mod, split, cpm_epoch):
    data, trm, _, _, _ = load_graph(graf, split if split is not None else 0)
    n = int(data.num_nodes)
    y = data.y.view(-1).long()
    C = int(y.max()) + 1
    ei = data.edge_index
    out = {}
    if mod == "tam":
        known = torch.ones(n, dtype=torch.bool)
        out.update(etiket_olculeri(ei[0], ei[1], y, n, C))
        out["pyg_h_edge"] = float(pyg_homophily(ei, y, method="edge"))
        out["pyg_h_node_dgl"] = float(pyg_homophily(ei, y, method="node"))     # PyG = DGL konvansiyonu (izole -> 0)
        out["pyg_h_class"] = float(pyg_homophily(ei, y, method="edge_insensitive"))
    else:
        known = trm.bool()
        sei, _ = subgraph(known, ei, relabel_nodes=True, num_nodes=n)
        ys = y[known]
        out.update(etiket_olculeri(sei[0], sei[1], ys, int(known.sum()), C))
        out["train_kenar_orani"] = sei.size(1) / max(1, ei.size(1))
        out["train_kenar_sayisi"] = sei.size(1) // 2       # yönsüz; < ~30 ise etiket-yapı ölçüleri güvenilmez
    A = adj_scipy(ei[0], ei[1], n)
    yn = y.numpy()
    out["h_agg"] = h_agg(A, yn, known.numpy(), C)
    xd = data.x.numpy()
    X = sp.csr_matrix(xd) if (xd != 0).mean() < 0.05 else xd
    sd = 1000 * (0 if split is None else split + 1)
    for clf, ad in (("kernel_reg1", "h_kr"), ("gnb", "h_gnb")):
        p, ag, ax = cpm(X, A, yn, known.numpy(), C, clf, epochs=cpm_epoch, seed=sd + (0 if ad == "h_kr" else 1))
        out[ad], out[f"{ad}_acc_graf"], out[f"{ad}_acc_ham"] = p, ag, ax
    return out


def _gorev(arg):
    mod, g, s, ep = arg
    torch.set_num_threads(2)
    t0 = time.time()
    o = hesapla(g, mod, s, ep)
    return mod, g, s, o, time.time() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graflar", default=None)
    p.add_argument("--mod", default="ikisi", choices=["tam", "train", "ikisi"])
    p.add_argument("--cpm-epoch", type=int, default=100)
    p.add_argument("--max-split", type=int, default=10, help="WikiCS 20 split'in ilk 10'u")
    p.add_argument("--is", dest="isci", type=int, default=1, help="paralel CPU süreci (CPU işi; GPU kullanılmaz)")
    p.add_argument("--ek", action="store_true", help="mevcut CSV'yi koru, yalnız verilen grafların satırlarını yenile")
    a = p.parse_args()
    graflar = a.graflar.split(",") if a.graflar else list_graphs()
    sonuc = WS / "sonuclar"; sonuc.mkdir(exist_ok=True)
    modlar = ["tam", "train"] if a.mod == "ikisi" else [a.mod]
    gorevler = [(mod, g, s, a.cpm_epoch) for mod in modlar for g in graflar
                for s in ([None] if mod == "tam" else range(min(a.max_split, n_splits(g))))]
    clear_cache()
    rows = {m: [] for m in modlar}
    if a.isci > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.isci) as pool:
            it = pool.imap(_gorev, gorevler, chunksize=1)
            sonuclar = list(it)
    else:
        sonuclar = [_gorev(t) for t in gorevler]
    for mod, g, s, o, dt in sonuclar:
        for k, v in o.items():
            rows[mod].append({"graf": g, "split": "tam" if s is None else s, "olcu": k, "deger": f"{v:.6f}"})
        print(f"[{mod}] {g} split={s}: {dt:.1f}s", flush=True)
    for mod in modlar:
        f = sonuc / f"olculer_{mod}.csv"
        eski = []
        if a.ek and f.exists():
            with open(f, encoding="utf-8") as fh:
                eski = [r for r in csv.DictReader(fh) if r["graf"] not in graflar]
        sira = {g: i for i, g in enumerate(list_graphs())}
        tum = sorted(eski + rows[mod], key=lambda r: (sira.get(r["graf"], 99), str(r["split"]).zfill(3)))
        with open(f, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["graf", "split", "olcu", "deger"])
            w.writeheader(); w.writerows(tum)
        print(f"yazıldı: {f} ({len(tum)} satır)")


if __name__ == "__main__":
    main()
