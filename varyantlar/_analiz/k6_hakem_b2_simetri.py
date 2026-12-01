#!/usr/bin/env python
r"""K6 hakem revizyonu (tur 1) — B2: komşuluk simetrikleştirmesinin sayısal tespiti (yalnız sayım; ölçü yeniden hesaplanmaz).

Bizim boru hattımız: veri_yukle.standardize = remove_self_loops + to_undirected (coalesce) -> homofili_olculer.adj_scipy
bu (zaten simetrik) edge_index'ten A[dst, src] = 1 kurar. adj_scipy KENDİSİ simetrikleştirmez; simetri yükleyiciden gelir.
Hakem notu (B2-4): Luan vd. resmî kodu (When-Do-GNNs-Help, 399b09a, utils/util_funcs.full_load_data_large) öz-döngü
eklemez, simetrikleştirmez, normalize etmez — bu betik o kodu ÇALIŞTIRMAZ; yalnız ham PyG kaynağının yönlülüğünü sayar.
Her graf için ham (standardize edilmemiş) PyG edge_index: girdi sayısı, öz-döngü, yinelenen girdi, tekil yönlü kenar,
karşılıklılık (ters yönü de olan tekil kenar payı), simetrikleştirmenin EKLEDİĞİ yönlü girdi sayısı, ham giriş/çıkış
derecesi 0 olan düğümler (A[dst,src] kurulumunda A·X satırı = giriş komşuları toplamı) ve standart grafta izole düğüm.
Ek (Luan öykünmesi; yalnız Luan Tablo 1 ile ortak 7 graf): resmî full_load_data_large'ın KOMŞULUK kurulum satırları
networkx ile aynen öykünülür (kod 2026-10-20'de raw.githubusercontent.com/SitaoLuan/When-Do-GNNs-Help/{main,399b09a}/utils/
util_funcs.py'den okundu; iki sürümde de aynı satırlar): WebKB/film -> `G = nx.DiGraph().to_undirected()` (yani yönsüz nx.Graph) + out1_graph_edges.txt
satırları için G.add_edge; adj = nx.adjacency_matrix(G, sorted(G.nodes())). Planetoid -> load_data:
adj = nx.adjacency_matrix(nx.from_dict_of_lists(graph)) (ind.<ad>.graph). sage_data=False dalında sp.eye eklenmez,
normalizasyon yok. Öykünülen A_Luan ile bizim A (adj_scipy, standart edge_index) girdi girdi karşılaştırılır.
Çıktı: sonuclar/k6_hakem/b2_simetri.csv, b2_simetri.json, b2_luan_karsilastirma.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
W = HERE.parents[1]
sys.path.insert(0, str(W / "scripts"))
import veri_yukle as V  # noqa: E402

OUT = W / "sonuclar" / "k6_hakem"
LUAN_T1 = ("cornell", "wisconsin", "texas", "actor", "cora", "citeseer", "pubmed")   # Luan vd. 2023 Tablo 1 ile ortak


def luan_A(g):
    import pickle
    import networkx as nx
    import scipy.sparse as sp
    if g in ("cora", "citeseer", "pubmed"):
        ad = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}[g]
        with open(W / "data" / "pyg" / "planetoid" / ad / "raw" / f"ind.{g}.graph", "rb") as fh:
            graph = pickle.load(fh, encoding="latin1")
        return sp.csr_matrix(nx.adjacency_matrix(nx.from_dict_of_lists(graph)))
    kok = W / "data" / "pyg" / ("actor" if g == "actor" else f"webkb/{g}") / "raw" / "out1_graph_edges.txt"
    G = nx.DiGraph().to_undirected()
    with open(kok) as fh:
        fh.readline()
        for line in fh:
            a, b = line.rstrip().split("	")
            G.add_edge(int(a), int(b))
    return sp.csr_matrix(nx.adjacency_matrix(G, sorted(G.nodes())))


def luan_karsilastir():
    import scipy.sparse as sp
    sys.path.insert(0, str(W / "scripts"))
    import homofili_olculer as HO
    rows = []
    for g in LUAN_T1:
        AL = luan_A(g).astype(np.float64)
        data, *_ = V.load_graph(g, 0)
        n = int(data.num_nodes)
        A = HO.adj_scipy(data.edge_index[0], data.edge_index[1], n).tocsr()
        r = dict(graf=g, n_luan=int(AL.shape[0]), n_bizim=n, luan_simetrik=bool(abs(AL - AL.T).sum() == 0))
        if AL.shape == A.shape:
            Dl = AL.copy(); Dl.setdiag(0); Dl.eliminate_zeros()
            fark = (Dl != 0).astype(int) - (A != 0).astype(int)
            r.update(luan_oz_dongu=int((AL.diagonal() != 0).sum()), luan_kosegen_disi_girdi=int(Dl.nnz),
                     bizim_girdi=int(A.nnz), kosegen_disi_ayni=bool(fark.nnz == 0 or abs(fark).sum() == 0),
                     kosegen_disi_fark_girdi=int(abs(fark).sum()), luan_maks_agirlik=float(AL.max()),
                     degisen_satir_ozdongu=int((AL.diagonal() != 0).sum()))
        rows.append(r)
        print(r, flush=True)
    return rows


def main():
    rows = []
    for g in V.list_graphs():
        info = V.REGISTRY[g]
        raw = V.construct(info, allow_download=False)
        n = int(raw.x.size(0))
        ei = raw.edge_index.numpy()
        s, d = ei[0].astype(np.int64), ei[1].astype(np.int64)
        oz = s == d
        key = s[~oz] * n + d[~oz]
        uk = np.unique(key)
        ters = (uk % n) * n + (uk // n)
        karsilikli = np.isin(ters, uk)
        std = V.standardize(raw)
        es = std.edge_index.numpy()
        E_std = es.shape[1]
        us, ud = uk // n, uk % n
        indeg = np.bincount(ud, minlength=n)
        outdeg = np.bincount(us, minlength=n)
        deg_std = np.bincount(es[1], minlength=n)
        rows.append(dict(graf=g, aile=info["family"], kaynak_kenar_turu=info["lit"]["edge_kind"], n=n,
                         ham_girdi=int(ei.shape[1]), ham_oz_dongu=int(oz.sum()), ham_yinelenen=int((~oz).sum() - uk.size),
                         ham_tekil_yonlu=int(uk.size), karsiliklilik=float(karsilikli.mean()) if uk.size else float("nan"),
                         tek_yonlu_kenar=int((~karsilikli).sum()), std_yonlu_girdi=int(E_std), std_yonsuz_kenar=int(E_std // 2),
                         simetri_eklenen_girdi=int(E_std - uk.size),
                         simetri_eklenen_pay=float((E_std - uk.size) / E_std) if E_std else float("nan"),
                         ham_giris0=int((indeg == 0).sum()), ham_cikis0=int((outdeg == 0).sum()),
                         std_izole=int((deg_std == 0).sum()), luan_t1_ortak=g in LUAN_T1,
                         simetrik_mi_ham=bool(uk.size and karsilikli.all())))
        V.clear_cache()
        print(rows[-1], flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "b2_simetri.csv", index=False)
    yonlu = D[~D.simetrik_mi_ham]
    out = dict(not_="Yalnız sayısal tespit; ölçü yeniden hesaplanmadı. Simetri veri_yukle.standardize (to_undirected) "
                    "adımından gelir; adj_scipy simetrikleştirmez.",
               ham_simetrik_olmayan=yonlu.graf.tolist(),
               kismen_karsilikli=D[(D.karsiliklilik > 0) & (D.karsiliklilik < 1)].graf.tolist(),
               tamamen_tek_yonlu_saklanan=D[D.karsiliklilik == 0].graf.tolist(),
               oz_dongulu=D[D.ham_oz_dongu > 0].graf.tolist(),
               luan_t1_ortak_ve_yonlu=yonlu[yonlu.luan_t1_ortak].graf.tolist(),
               tablo=D.to_dict(orient="records"))
    L = luan_karsilastir()
    pd.DataFrame(L).to_csv(OUT / "b2_luan_karsilastirma.csv", index=False)
    out["luan_oykunme"] = L
    out["luan_kod_okuma"] = ("util_funcs.full_load_data_large (main dalı ve commit 399b09a, 2026-10-20 okundu; aynı satırlar): WebKB/film G = nx.DiGraph()"
                             ".to_undirected() -> yönsüz nx.Graph, yani SİMETRİK; Planetoid nx.from_dict_of_lists -> simetrik; "
                             "sage_data=False'ta sp.eye eklenmez, normalizasyon yok; ham dosyadaki öz-döngüler korunur.")
    (OUT / "b2_simetri.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(D[["graf", "ham_girdi", "ham_oz_dongu", "ham_yinelenen", "ham_tekil_yonlu", "karsiliklilik", "simetri_eklenen_girdi",
             "simetri_eklenen_pay", "ham_giris0", "ham_cikis0", "std_izole"]].to_string(index=False))


if __name__ == "__main__":
    main()
