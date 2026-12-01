# -*- coding: utf-8 -*-
"""K2 veri hazırlama — 7.6 Homofili.

Çalıştırma (PowerShell, proje kökünden):
    $env:PYTHONIOENCODING = 'utf-8'
    $ws = 'deney_workspace\\7-6-homofili'
    & "$ws\\env\\.venv\\Scripts\\python.exe" -I "$ws\\scripts\\veri_indir.py"
    # alt küme: ... veri_indir.py --only cora,texas   (mevcut manifest JSON'u güncellenir)

Ne yapar (her graf için; biri başarısız olursa nedenini yazar ve devam eder):
  1. PyG / resmî raw URL ile PROGRAMATİK indirir (elle dosya yok).
  2. Ham dosya sha256 + diskteki boyut + dosya sayısı (V2).
  3. Ham kenar girdisi, self-loop, yinelenen girdi, yönsüzlük; standart (yönsüz, self-loop'suz)
     kenar sayısı; izole düğüm; öznitelik boyutu; sınıf dağılımı.
  4. Seed'li split dosyalarını data/splits/ altına BİR KEZ yazar; varsa yeniden üretip eşleşmeyi
     doğrular (V3).
  5. Sızıntı denetimi (V5): her split'te train/val/test kesişimleri, kapsanmayan düğüm, split'ler
     arası tekrar eden mask, öznitelik+komşuluk aynı düğümler ve test düğümlerinin train'de
     özdeş eşi.
  6. data/data_manifest.json, data/data_manifest.md, data/graflar.json yazar.
Tüm sayılar bu betiğin çalışmasından gelir.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import platform
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch_geometric  # noqa: E402
from torch_geometric.utils import coalesce, degree, is_undirected  # noqa: E402

import veri_yukle as V  # noqa: E402

WS = V.WS
DATA = V.DATA_DIR
MANIFEST_JSON = DATA / "data_manifest.json"
MANIFEST_MD = DATA / "data_manifest.md"
GRAFLAR_JSON = DATA / "graflar.json"
RUN_CMD = ("$env:PYTHONIOENCODING='utf-8'; & \"deney_workspace\\7-6-homofili\\env\\.venv\\Scripts\\"
           "python.exe\" -I \"deney_workspace\\7-6-homofili\\scripts\\veri_indir.py\"")


def rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(WS.resolve()).as_posix()
    except ValueError:
        return str(p)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_urls(info: dict) -> list[str]:
    import torch_geometric.datasets as D
    L, kw = info["loader"], info["kwargs"]
    if L == "PlatonovNPZ":
        return [f"{V.PLATONOV_URL}/{kw['file']}.npz"]
    if L == "HeterophilousGraphDataset":
        return [f"{D.HeterophilousGraphDataset.url}/{kw['name'].lower().replace('-', '_')}.npz"]
    if L == "Planetoid":
        return [f"{D.Planetoid.url}/ind.{kw['name'].lower()}.{{x,tx,allx,y,ty,ally,graph,test.index}}"]
    if L == "WebKB":
        n = kw["name"].lower()
        return [f"{D.WebKB.url}/new_data/{n}/out1_*.txt", f"{D.WebKB.url}/splits/{n}_split_0.6_0.2_{{0..9}}.npz"]
    if L == "Actor":
        return [f"{D.Actor.url}/new_data/film/out1_*.txt", f"{D.Actor.url}/splits/film_split_0.6_0.2_{{0..9}}.npz"]
    if L == "Amazon":
        return [f"{D.Amazon.url}amazon_electronics_{kw['name'].lower()}.npz"]
    if L == "Coauthor":
        return [f"{D.Coauthor.url}ms_academic_{kw['name'][:3].lower()}.npz"]
    if L == "WikiCS":
        return [f"{D.WikiCS.url}/data.json"]
    return []


def constructor_str(info: dict) -> str:
    L, kw = info["loader"], dict(info["kwargs"])
    root = f"data/{info['root']}"
    if L == "PlatonovNPZ":
        return (f"torch_geometric.data.download_url('{V.PLATONOV_URL}/{kw['file']}.npz', "
                f"'{root}/raw') + veri_yukle._read_platonov_npz")
    if L == "WikiCS":
        return f"torch_geometric.datasets.WikiCS(root='{root}', is_undirected=True)"
    args = ", ".join(f"{k}={v!r}" for k, v in kw.items())
    return f"torch_geometric.datasets.{L}(root='{root}'{', ' + args if args else ''})"


# ------------------------------------------------------------------ denetimler
def node_keys(data) -> tuple[list[str], list[str], np.ndarray]:
    """Her düğüm için öznitelik hash'i ve (sıralı) komşuluk hash'i; derece."""
    n = int(data.num_nodes)
    x = data.x.detach().cpu().contiguous().numpy()
    ei = data.edge_index.cpu().numpy()
    order = np.lexsort((ei[1], ei[0]))
    row, col = ei[0][order], ei[1][order]
    ptr = np.zeros(n + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(np.bincount(row, minlength=n))
    fk = [hashlib.sha1(x[i].tobytes()).hexdigest() for i in range(n)]
    nk = [hashlib.sha1(col[ptr[i]:ptr[i + 1]].astype(np.int64).tobytes()).hexdigest()
          for i in range(n)]
    deg = (ptr[1:] - ptr[:-1]).astype(np.int64)
    return fk, nk, deg


def dup_stats(keys: list[str], valid: np.ndarray, y: np.ndarray) -> dict:
    idx = np.flatnonzero(valid)
    groups: dict[str, list[int]] = {}
    for i in idx:
        groups.setdefault(keys[i], []).append(int(i))
    g = [v for v in groups.values() if len(v) > 1]
    sizes = [len(v) for v in g]
    return {
        "nodes_in_dup_groups": int(sum(sizes)),
        "groups": len(g),
        "largest_group": int(max(sizes)) if sizes else 0,
        "removable_nodes": int(sum(s - 1 for s in sizes)),
        "dup_pairs": int(sum(s * (s - 1) // 2 for s in sizes)),
        "label_conflict_groups": int(sum(1 for v in g if len(set(y[v].tolist())) > 1)),
    }


def mask_hash(m: torch.Tensor) -> str:
    return hashlib.sha1(np.packbits(m.cpu().numpy().astype(np.uint8)).tobytes()).hexdigest()


def audit_scheme(key: str, scheme: str, y: np.ndarray, fnk: list[str], nk_valid: list[str | None],
                 off: dict | None) -> dict:
    S = V.n_splits(key, scheme)
    rows, hs = [], {"train": [], "val": [], "test": []}
    for i in range(S):
        tr, va, te = V.get_split(key, i, scheme)
        tri = np.flatnonzero(tr.numpy())
        tei = np.flatnonzero(te.numpy())
        tr_fnk = {fnk[j] for j in tri}
        tr_nk = {nk_valid[j] for j in tri if nk_valid[j] is not None}
        r = {
            "split": i, "train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()),
            "train_val": int((tr & va).sum()), "train_test": int((tr & te).sum()),
            "val_test": int((va & te).sum()), "all3": int((tr & va & te).sum()),
            "uncovered": int((~(tr | va | te)).sum()),
            "train_classes": int(np.unique(y[tri]).size),
            "test_featnbr_dup_in_train": int(sum(1 for j in tei if fnk[j] in tr_fnk)),
            "test_nbr_dup_in_train": int(sum(1 for j in tei if nk_valid[j] is not None
                                             and nk_valid[j] in tr_nk)),
        }
        if V.REGISTRY[key]["schemes"][scheme]["type"] == "official" and off and "stopping" in off:
            st = off["stopping"][:, i if off["stopping"].size(1) > 1 else 0]
            r.update(stopping=int(st.sum()), stopping_train=int((st & tr).sum()),
                     stopping_val=int((st & va).sum()), stopping_test=int((st & te).sum()))
        rows.append(r)
        for k, m in (("train", tr), ("val", va), ("test", te)):
            hs[k].append(mask_hash(m))
    triples = list(zip(hs["train"], hs["val"], hs["test"]))

    def rng(field):
        v = [r[field] for r in rows]
        return {"min": int(min(v)), "max": int(max(v)), "mean": float(np.mean(v))}

    return {
        "scheme": scheme, "type": V.REGISTRY[key]["schemes"][scheme]["type"],
        "rule": V.REGISTRY[key]["schemes"][scheme]["rule"],
        "file": rel(V.split_file(key, scheme)) if V.REGISTRY[key]["schemes"][scheme]["type"] == "seeded" else None,
        "n_splits": S,
        "train": rng("train"), "val": rng("val"), "test": rng("test"), "uncovered": rng("uncovered"),
        "max_train_val": max(r["train_val"] for r in rows),
        "max_train_test": max(r["train_test"] for r in rows),
        "max_val_test": max(r["val_test"] for r in rows),
        "max_all3": max(r["all3"] for r in rows),
        "min_train_classes": min(r["train_classes"] for r in rows),
        "unique_train_masks": len(set(hs["train"])), "unique_val_masks": len(set(hs["val"])),
        "unique_test_masks": len(set(hs["test"])),
        "repeated_split_triples": S - len(set(triples)),
        "test_featnbr_dup_in_train": rng("test_featnbr_dup_in_train"),
        "test_nbr_dup_in_train": rng("test_nbr_dup_in_train"),
        "per_split": rows,
    }


def process_graph(key: str) -> dict:
    info = V.REGISTRY[key]
    t0 = time.time()
    raw = V.construct(info, allow_download=True)
    t_dl = time.time() - t0
    n = int(raw.x.size(0))
    ei = raw.edge_index
    res: dict = {"name": key, "audit_only": info["audit_only"], "family": info["family"],
                 "loader": info["loader"], "constructor": constructor_str(info),
                 "urls": source_urls(info), "root": rel(DATA / info["root"]),
                 "metric": info["metric"], "default_scheme": info["default_scheme"]}
    # --- bütünlük
    files = []
    for p in V.graph_paths(info):
        files += [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
    raw_files = [f for f in files if f.parent.name == "raw" or info["loader"] == "PlatonovNPZ"]
    res["files"] = {"count": len(files), "bytes": int(sum(f.stat().st_size for f in files)),
                    "raw": [{"path": rel(f), "bytes": f.stat().st_size, "sha256": sha256_file(f)}
                            for f in raw_files],
                    "processed": [{"path": rel(f), "bytes": f.stat().st_size}
                                  for f in files if f not in raw_files]}
    # --- ham kenar istatistiği
    e_raw = int(ei.size(1))
    res["edges_raw"] = {
        "entries": e_raw, "self_loops": int((ei[0] == ei[1]).sum()),
        "duplicate_entries": e_raw - int(coalesce(ei, num_nodes=n).size(1)),
        "is_undirected": bool(is_undirected(ei, num_nodes=n)),
    }
    data = V.standardize(raw)
    off = V.official_masks(raw)
    del raw
    e2 = int(data.edge_index.size(1))
    assert e2 % 2 == 0
    deg = degree(data.edge_index[0], n)
    y = data.y.numpy()
    C = int(y.max()) + 1
    cnt = np.bincount(y, minlength=C)
    nz = cnt[cnt > 0]
    res.update({
        "nodes": n, "edges_undirected": e2 // 2, "edges_directed_std": e2,
        "isolated_nodes": int((deg == 0).sum()), "features": int(data.x.size(1)),
        "zero_feature_rows": int((~(data.x != 0).any(dim=1)).sum()),
        "classes": C, "empty_classes": int((cnt == 0).sum()),
        "class_counts": cnt.tolist(), "class_max": int(nz.max()), "class_min": int(nz.min()),
        "imbalance_max_over_min": float(nz.max() / nz.min()),
        "label_sha256": V.label_sha256(data.y), "seconds_download_process": round(t_dl, 1),
    })
    # --- tekrarlanan düğüm
    fk, nk, dg = node_keys(data)
    fnk = [a + b for a, b in zip(fk, nk)]
    allv = np.ones(n, dtype=bool)
    hasdeg = dg > 0
    res["duplicates"] = {
        "feature": dup_stats(fk, allv, y),
        "neighborhood_deg>0": dup_stats(nk, hasdeg, y),
        "feature+neighborhood_deg>0": dup_stats(fnk, hasdeg, y),
        "feature+neighborhood_all": dup_stats(fnk, allv, y),
    }
    nk_valid = [nk[i] if hasdeg[i] else None for i in range(n)]
    # --- split'ler
    V._CACHE[key] = (data, off)  # aynı nesneyi denetimde kullan (yeniden yükleme yok)
    res["split_files"] = {}
    for scheme, sch in info["schemes"].items():
        if sch["type"] == "seeded":
            res["split_files"][scheme] = V.ensure_split_file(key, scheme, data)
    res["schemes"] = {s: audit_scheme(key, s, y, fnk, nk_valid, off) for s in info["schemes"]}
    # --- literatür
    lit = info["lit"]
    cmp = []

    def add(field, measured, expected, note=""):
        if expected is None:
            cmp.append({"field": field, "measured": measured, "lit": None, "ok": None, "note": note})
        else:
            cmp.append({"field": field, "measured": measured, "lit": expected,
                        "ok": measured == expected, "note": note})

    add("düğüm", n, lit["nodes"])
    if lit["edge_kind"] == "undirected":
        add("kenar (yönsüz, standart)", e2 // 2, lit["edges"])
    elif lit["edge_kind"] == "directed_pyg":
        add("kenar (PyG ham yönlü girdi)", e_raw, lit["edges"])
        cmp.append({"field": "kenar (yönsüz, standart)", "measured": e2 // 2, "lit": None,
                    "ok": None, "note": "literatürde yönsüz sayı bu kaynakta yok"})
    else:
        add("kenar (ham girdi)", e_raw, None, f"lit={lit['edges']} (tanım belirsiz)")
        add("kenar (yönsüz, standart)", e2 // 2, None, f"lit={lit['edges']} (tanım belirsiz)")
    add("öznitelik", int(data.x.size(1)), lit["features"])
    add("sınıf", C, lit["classes"])
    if "public_split" in lit and "public" in res["schemes"]:
        s = res["schemes"]["public"]
        add("public train/val/test", [s["train"]["min"], s["val"]["min"], s["test"]["min"]],
            lit["public_split"])
    res["literature"] = {"src": lit["src"], "checks": cmp}
    res["license"] = {k: info[k] for k in ("license", "commercial", "citation")}
    res["note"] = info["note"]
    return res


# ------------------------------------------------------------------ çıktı
def fmt_mb(b: int) -> str:
    return f"{b / 1e6:.2f} MB"


def fmt_rng(d: dict) -> str:
    return str(d["min"]) if d["min"] == d["max"] else f"{d['min']}–{d['max']} (ort {d['mean']:.1f})"


def write_graflar(results: dict) -> None:
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"),
           "producer": "scripts/veri_indir.py",
           "usage": "sys.path.insert(0, '<WS>/scripts'); from veri_yukle import load_graph; "
                    "data, tr, va, te, metric = load_graph(name, split_idx, scheme=None)",
           "standardization": "remove_self_loops + to_undirected (coalesce); x float32; y long",
           "graphs": []}
    for key, info in V.REGISTRY.items():
        r = results.get(key, {})
        ok = r.get("status") == "hazir"
        out["graphs"].append({
            "name": key, "status": r.get("status", "koşulmadı"), "error": r.get("error"),
            "audit_only": info["audit_only"], "family": info["family"],
            "loader": info["loader"], "loader_kwargs": info["kwargs"],
            "root": f"data/{info['root']}", "root_abs": str(DATA / info["root"]),
            "default_scheme": info["default_scheme"],
            "n_splits": r["schemes"][info["default_scheme"]]["n_splits"] if ok else None,
            "schemes": {s: {"type": sch["type"], "rule": sch["rule"],
                            "n_splits": r["schemes"][s]["n_splits"] if ok else None,
                            "file": rel(V.split_file(key, s)) if sch["type"] == "seeded" else None}
                        for s, sch in info["schemes"].items()},
            "metric": info["metric"],
            "num_nodes": r.get("nodes"), "num_undirected_edges": r.get("edges_undirected"),
            "num_features": r.get("features"), "num_classes": r.get("classes"),
        })
    GRAFLAR_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def write_md(meta: dict, results: dict) -> None:
    L = []
    A = L.append
    ok = {k: r for k, r in results.items() if r.get("status") == "hazir"}
    main_ok = [k for k in ok if not ok[k]["audit_only"]]
    fails = {k: r for k, r in results.items() if r.get("status") != "hazir"}
    A("# Veri Manifesti — 19 düğüm sınıflandırma grafı (7.6 Homofili)")
    A("")
    A(f"İndirme komutu: `{RUN_CMD}`  ")
    A(f"Tarih: {meta['date']}   Hedef makine: {meta['machine']}   Ortam: {meta['env']}  ")
    A(f"Hazır graf: **{len(main_ok)} / {len(V.list_graphs())}** (+ yalnız-denetim: "
      f"{sum(1 for k in ok if ok[k]['audit_only'])}); başarısız: {len(fails)}. "
      f"Tüm sayılar `data/data_manifest.json`'dan, bu komutun çıktısıdır.")
    A("")
    A("Standartlaştırma (`veri_yukle.standardize`): self-loop kaldırılır, kenarlar yönsüz yapılır "
      "(`to_undirected` → coalesce ile yinelenen girdiler tekilleşir). \"Yönsüz kenar\" = "
      "standart `edge_index.size(1)/2`.")
    A("")
    A("## Bütünlük")
    A("Resmî hash: hiçbir kaynak (PyG, GitHub repo'ları) sha256/MD5 yayımlamıyor → ölçülen sha256 "
      "referans olarak kaydedildi (resmî ↔ ölçülen eşleştirmesi YAPILAMAZ).")
    A("")
    A("| graf | dosya sayısı | diskteki boyut | ham dosya | indirme (kurucu) |")
    A("|---|---|---|---|---|")
    for k, r in ok.items():
        A(f"| {k} | {r['files']['count']} | {fmt_mb(r['files']['bytes'])} | "
          f"{len(r['files']['raw'])} | `{r['constructor']}` |")
    A("")
    A("<details><summary>Ham dosya sha256 listesi</summary>")
    A("")
    for k, r in ok.items():
        A(f"- **{k}** ({'; '.join(r['urls'])})")
        for f in r["files"]["raw"]:
            A(f"  - `{f['path']}` {f['bytes']} B sha256=`{f['sha256']}`")
    A("")
    A("</details>")
    A("")
    A("## Graf istatistikleri")
    A("| graf | düğüm | ham kenar girdisi | ham yönsüz mü | self-loop | yinelenen girdi | "
      "yönsüz kenar (std) | izole | öznitelik | sıfır-öznitelik satırı | sınıf | maks/min sınıf | metrik |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, r in ok.items():
        e = r["edges_raw"]
        A(f"| {k}{' (denetim)' if r['audit_only'] else ''} | {r['nodes']} | {e['entries']} | "
          f"{'evet' if e['is_undirected'] else 'hayır'} | {e['self_loops']} | "
          f"{e['duplicate_entries']} | {r['edges_undirected']} | {r['isolated_nodes']} | "
          f"{r['features']} | {r['zero_feature_rows']} | {r['classes']} | "
          f"{r['class_max']}/{r['class_min']} = {r['imbalance_max_over_min']:.2f} | {r['metric']} |")
    A("")
    A("Metrik kuralı: ikili sınıflı minesweeper/tolokers/questions → ROC-AUC (Platonov vd. 2023); "
      "diğerleri → accuracy.")
    A("")
    A("## Split")
    A("| graf | şema | tür | split sayısı | train | val | test | kapsanmayan | min train sınıfı | kaynak/kural |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for k, r in ok.items():
        for s, a in r["schemes"].items():
            star = " **(varsayılan)**" if s == r["default_scheme"] else ""
            src = a["rule"] + (f"; dosya `{a['file']}` ({r['split_files'].get(s, '')})" if a["file"] else "")
            A(f"| {k} | {s}{star} | {'resmî' if a['type'] == 'official' else 'seed=0..9'} | "
              f"{a['n_splits']} | {fmt_rng(a['train'])} | {fmt_rng(a['val'])} | {fmt_rng(a['test'])} | "
              f"{fmt_rng(a['uncovered'])} | {a['min_train_classes']} | {src} |")
    A("")
    A("Test kümesi yalnız sayım/istatistik için açıldı; artırma/temizleme yapılmadı.")
    A("")
    A("## Dağılım")
    A("| graf | sınıf sayıları (0..C-1) | boş sınıf |")
    A("|---|---|---|")
    for k, r in ok.items():
        A(f"| {k} | {', '.join(map(str, r['class_counts']))} | {r['empty_classes']} |")
    A("")
    A("## Sızıntı denetimi")
    A("Kesişim sütunları tüm split'ler üzerinden **maksimum**dur (0 = hiçbir split'te kesişim yok).")
    A("")
    A("| graf | şema | maks tr∩va | maks tr∩te | maks va∩te | maks tr∩va∩te | benzersiz train/val/test mask | "
      "tekrar eden split üçlüsü | test düğümü, train'de öznitelik+komşuluk eşi (min–maks) | "
      "test düğümü, train'de komşuluk eşi |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for k, r in ok.items():
        for s, a in r["schemes"].items():
            A(f"| {k} | {s} | {a['max_train_val']} | {a['max_train_test']} | {a['max_val_test']} | "
              f"{a['max_all3']} | {a['unique_train_masks']}/{a['unique_val_masks']}/"
              f"{a['unique_test_masks']} (n={a['n_splits']}) | {a['repeated_split_triples']} | "
              f"{fmt_rng(a['test_featnbr_dup_in_train'])} | {fmt_rng(a['test_nbr_dup_in_train'])} |")
    A("")
    if "wikics" in ok:
        st = [x for x in ok["wikics"]["schemes"]["official"]["per_split"] if "stopping" in x]
        if st:
            A(f"WikiCS stopping mask: boyut {min(x['stopping'] for x in st)}–{max(x['stopping'] for x in st)}; "
              f"maks stopping∩train={max(x['stopping_train'] for x in st)}, "
              f"∩val={max(x['stopping_val'] for x in st)}, ∩test={max(x['stopping_test'] for x in st)}. "
              f"`load_graph` val olarak `val_mask` döndürür; stopping kullanılmaz.")
            A("")
    A("### Tekrarlanan düğümler (öznitelik ve/veya komşuluk birebir aynı)")
    A("Komşuluk = standart yönsüz graftaki sıralı komşu kümesi; izole düğümler komşuluk "
      "karşılaştırmasından çıkarıldı (deg>0). Platonov vd. tanımı (yönlü: gelen kenarı yok + aynı "
      "giden kenarlar + aynı hedef) yönsüz grafta \"aynı komşuluk\"a karşılık gelir.")
    A("")
    A("| graf | öznitelik-eş düğüm (grup) | komşuluk-eş düğüm (grup) | öznitelik+komşuluk-eş düğüm (grup) | "
      "çıkarılabilir düğüm (öz+kom) | etiket çelişkili grup (öz+kom) |")
    A("|---|---|---|---|---|---|")
    for k, r in ok.items():
        d = r["duplicates"]
        A(f"| {k}{' (denetim)' if r['audit_only'] else ''} | {d['feature']['nodes_in_dup_groups']} "
          f"({d['feature']['groups']}) | {d['neighborhood_deg>0']['nodes_in_dup_groups']} "
          f"({d['neighborhood_deg>0']['groups']}) | {d['feature+neighborhood_deg>0']['nodes_in_dup_groups']} "
          f"({d['feature+neighborhood_deg>0']['groups']}) | {d['feature+neighborhood_deg>0']['removable_nodes']} | "
          f"{d['feature+neighborhood_deg>0']['label_conflict_groups']} |")
    A("")
    for base in ("chameleon", "squirrel"):
        o, f = ok.get(f"{base}-orig"), ok.get(f"{base}-filtered")
        if o and f:
            do = o["duplicates"]["neighborhood_deg>0"]["nodes_in_dup_groups"]
            df = f["duplicates"]["neighborhood_deg>0"]["nodes_in_dup_groups"]
            lo = o["schemes"]["official"]["test_nbr_dup_in_train"]
            lf = f["schemes"]["official"]["test_nbr_dup_in_train"]
            A(f"- **{base}**: orijinal {o['nodes']} düğüm, komşuluk-eş düğüm {do}; filtered {f['nodes']} "
              f"düğüm, komşuluk-eş düğüm {df}. Train'de komşuluk eşi olan test düğümü: orijinal "
              f"{fmt_rng(lo)} → filtered {fmt_rng(lf)}.")
    A("")
    A("Bölme türü: tüm graflarda transdüktif düğüm bölmesi (tek graf, düğüm mask'leri); zaman "
      "boyutu yok.")
    A("")
    A("## Lisans ve etik")
    A("| graf | lisans | ticari kısıt | atıf |")
    A("|---|---|---|---|")
    for k in [k for k in V.REGISTRY]:
        info = V.REGISTRY[k]
        A(f"| {k} | {info['license']} | {info['commercial']} | {info['citation']} |")
    A("")
    A("Etik: tolokers (Toloka kitle-çalışanları) ve questions (Yandex Q kullanıcıları) düğümleri "
      "anonimleştirilmiş kişilerdir; kimlik çıkarımı veya kişi düzeyi analiz yapılmaz. Tıbbi veri "
      "yok (PubMed yalnız makale atıf ağı; klinik iddia yok).")
    A("")
    A("## Literatürle uyum")
    A("| graf | alan | ölçülen | literatür | durum | kaynak / not |")
    A("|---|---|---|---|---|---|")
    for k, r in ok.items():
        for c in r["literature"]["checks"]:
            st = "—" if c["ok"] is None else ("uyumlu" if c["ok"] else "**UYUMSUZ**")
            A(f"| {k} | {c['field']} | {c['measured']} | {c['lit'] if c['lit'] is not None else '—'} | "
              f"{st} | {r['literature']['src']}{'; ' + c['note'] if c['note'] else ''} |")
    A("")
    A("## Belirsizlikler")
    for k, r in fails.items():
        A(f"- **{k} İNDİRİLEMEDİ/İŞLENEMEDİ**: `{r.get('error')}`")
    A("- Planetoid varsayılan şema `random20` (10 seed, 20/sınıf+500+1000); `public` (tek split) ve "
      "`strat602020` de kayıtlı. Alan protokolü public split'i esas alır; public↔random sonuçları "
      "karıştırılmaz. Etiket oranı graf aileleri arasında farklı (Platonov %50, Geom-GCN %48/%32/%20 "
      "dosyaları, Shchur/Amazon-Coauthor %60/%20/%20, Planetoid ~%5) → GNN–MLP farkı analizi için "
      "karıştırıcı; K3/K4'te açıkça ele alınmalı.")
    A("- WebKB/Actor ham hali yönlü; standart sürüm yönsüzleştirildi (literatürdeki yönsüz kenar "
      "sayıları — ör. Pei vd. 2020 tablosu — bu kaynakta doğrulanmadığı için karşılaştırma PyG "
      "docstring'indeki yönlü girdi sayısıyla yapıldı).")
    A("- WikiCS kenar sayısı (216123) kaynakta yön tanımı belirtilmeden verilir; ölçülen ham ve "
      "yönsüz sayılar ayrı raporlandı.")
    A("- chameleon/squirrel filtered: makalede kenar sayısı bu çalışmada doğrulanmadı; split oranı "
      "Geom-GCN dosyalarından türetilmiştir (yüzdeler ölçülen sayılardan okunmalı).")
    A("- Lisans satırlarında 'doğrulanmalı/belirsiz' yazanlar GitHub beyanından öteye "
      "doğrulanmadı.")
    A("")
    MANIFEST_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="virgülle ayrılmış graf adları")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    names = [V.canon(x) for x in args.only.split(",") if x.strip()] or list(V.REGISTRY)
    results = {}
    if args.only and MANIFEST_JSON.exists():
        results = json.loads(MANIFEST_JSON.read_text(encoding="utf-8")).get("graphs", {})
    for key in names:
        t0 = time.time()
        print(f"[{key}] başlıyor ...", flush=True)
        try:
            r = process_graph(key)
            r["status"] = "hazir"
        except Exception as e:  # bir graf düşerse diğerlerine devam
            r = {"name": key, "status": "hata", "audit_only": V.REGISTRY[key]["audit_only"],
                 "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
        r["seconds_total"] = round(time.time() - t0, 1)
        results[key] = r
        V.clear_cache()
        gc.collect()
        if r["status"] == "hazir":
            d = r["schemes"][r["default_scheme"]]
            print(f"[{key}] HAZIR N={r['nodes']} E_und={r['edges_undirected']} F={r['features']} "
                  f"C={r['classes']} splits={d['n_splits']} maks_kesişim="
                  f"{max(d['max_train_val'], d['max_train_test'], d['max_val_test'])} "
                  f"({r['seconds_total']} s)", flush=True)
        else:
            print(f"[{key}] HATA {r['error']}", flush=True)
    meta = {
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "machine": f"{platform.node()} / {platform.platform()} (yerel)",
        "env": (f"{sys.executable}; python {platform.python_version()}; torch {torch.__version__} "
                f"(cuda={torch.cuda.is_available()}); torch_geometric {torch_geometric.__version__}; "
                f"numpy {np.__version__}"),
        "command": RUN_CMD,
    }
    MANIFEST_JSON.write_text(json.dumps({"meta": meta, "graphs": results}, ensure_ascii=False,
                                        indent=1), encoding="utf-8")
    write_graflar(results)
    write_md(meta, results)
    n_ok = sum(1 for r in results.values() if r["status"] == "hazir" and not r["audit_only"])
    print(f"BİTTİ: {n_ok}/{len(V.list_graphs())} graf hazır. Manifest: {MANIFEST_MD}")
    print("Durum:", dict(Counter(r["status"] for r in results.values())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
