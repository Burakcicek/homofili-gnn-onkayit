# -*- coding: utf-8 -*-
"""7.6 Homofili — standart graf yükleyici (K2 çıktısı; sonraki fazlar bunu kullanır).

Kullanım
--------
    import sys; sys.path.insert(0, r"<WS>\\scripts")
    from veri_yukle import load_graph, list_graphs, n_splits
    data, train_mask, val_mask, test_mask, metric = load_graph("roman-empire", 0)

Standartlaştırma (tüm graflar, `standardize`):
  * self-loop'lar kaldırılır (remove_self_loops),
  * kenarlar yönsüz yapılır (to_undirected; coalesce ile yinelenen girdiler tekilleşir),
  * x -> float32, y -> long [N].
  Yönsüz kenar sayısı = data.edge_index.size(1) // 2.

Split'ler:
  * type == "official": kaynakla gelen mask'ler (Platonov 10, Geom-GCN 10, WikiCS 20,
    Planetoid public 1).
  * type == "seeded": data/splits/<ad>_<şema>.json — veri_indir.py BİR KEZ üretir; burada
    yalnız okunur (her koşumda yeniden rastgele üretim YOK). Dosyadaki num_nodes ve etiket
    sha256'sı yüklenen veriyle eşleşmezse hata verilir.

Not: Aynı graf için dönen `data` nesnesi önbellekten paylaşılır; çağıran değiştirmemelidir
(mask'ler her çağrıda yeni tensördür).
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import remove_self_loops, to_undirected

SCRIPTS_DIR = Path(__file__).resolve().parent
WS = SCRIPTS_DIR.parent
DATA_DIR = WS / "data"
SPLIT_DIR = DATA_DIR / "splits"
PLATONOV_URL = "https://github.com/yandex-research/heterophilous-graphs/raw/main/data"
SEEDS = list(range(10))

RULE_STRAT = ("sınıf-tabakalı %60/%20/%20; seed k için rng=np.random.default_rng(k); sınıflar artan "
              "sırada: idx=rng.permutation(sınıf c düğümleri), n_tr=floor(0.6*n_c+0.5), "
              "n_va=floor(0.2*n_c+0.5), kalan test; seed'ler 0..9")
RULE_RANDOM20 = ("Planetoid-tipi rastgele (20/sınıf + 500 val + 1000 test); seed k için "
                 "rng=np.random.default_rng(k); sınıflar artan sırada her sınıftan "
                 "rng.permutation ilk 20 düğüm train; kalan düğümler rng.permutation, ilk 500 val, "
                 "sonraki 1000 test; seed'ler 0..9")

_LIC_PLATONOV = dict(
    license="Repo: MIT (github.com/yandex-research/heterophilous-graphs). Repo'da ayrı veri lisansı "
            "beyanı yok; alt kaynak koşulları makalede (Platonov vd. 2023, Ek) — doğrulanmalı.",
    commercial="Kod MIT ile serbest; veri için alt kaynak koşulları geçerli (belirsiz).",
    citation="Platonov, Kuznedelev, Diskin, Babenko, Prokhorenkova. A critical look at the "
             "evaluation of GNNs under heterophily. ICLR 2023.",
)
_LIC_WIKI = dict(
    license="Repo: MIT (yandex-research/heterophilous-graphs, filtered sürüm). Orijinal veri: "
            "Wikipedia ağları (Rozemberczki vd. 2021, MUSAE) + Geom-GCN split'leri; orijinal "
            "veri lisansı burada doğrulanmadı.",
    commercial="Belirsiz — orijinal veri lisansına bağlı.",
    citation="Platonov vd. ICLR 2023; Rozemberczki, Allen, Sarkar. Multi-scale attributed node "
             "embedding. J. Complex Networks 2021; Pei vd. Geom-GCN. ICLR 2020.",
)
_LIC_PLANETOID = dict(
    license="Kaynak repo kimiyoung/planetoid: MIT (GitHub beyanı). Ayrı veri lisansı yok.",
    commercial="MIT; ayrı veri kısıtı beyan edilmemiş.",
    citation="Sen vd. Collective classification in network data. AI Magazine 2008; Yang, Cohen, "
             "Salakhutdinov. Revisiting semi-supervised learning with graph embeddings. ICML 2016.",
)
_LIC_GEOM = dict(
    license="Kaynak repo graphdml-uiuc-jlu/geom-gcn: lisans BEYAN EDİLMEMİŞ; README 'orijinal veri "
            "setlerini ve kaynaklarını atıf edin' diyor.",
    commercial="Belirsiz (lisans yok) — yalnız akademik kullanım varsayılır.",
    citation="Pei vd. Geom-GCN: Geometric graph convolutional networks. ICLR 2020; WebKB: Craven "
             "vd. 1998 (CMU); Actor: Tang vd. KDD 2009.",
)
_LIC_SHCHUR = dict(
    license="Kaynak repo shchur/gnn-benchmark: MIT (GitHub beyanı). Alt kaynak: Amazon (McAuley "
            "vd. 2015) / Microsoft Academic Graph (KDD Cup 2016); alt kaynak lisansı doğrulanmadı.",
    commercial="Repo MIT; alt kaynak koşulları belirsiz.",
    citation="Shchur vd. Pitfalls of graph neural network evaluation. 2018; McAuley vd. SIGIR "
             "2015 (Amazon); Microsoft Academic Graph (Coauthor).",
)
_LIC_WIKICS = dict(
    license="Kaynak repo pmernyei/wiki-cs-dataset: MIT (GitHub beyanı); ayrı veri lisansı yok. "
            "Veri Wikipedia'dan türetilmiş.",
    commercial="Repo MIT; Wikipedia türevi içerik.",
    citation="Mernyei, Cangea. Wiki-CS: A Wikipedia-based benchmark for graph neural networks. "
             "ICML GRL+ Workshop 2020.",
)

_PLAT_SCHEME = {"official": {"type": "official",
                             "rule": "Platonov vd. 2023 resmî 10 split (makale: %50/%25/%25)"}}
_WIKIF_SCHEME = {"official": {"type": "official",
                              "rule": "Platonov vd. 2023: Geom-GCN'in 10 standart split'i, "
                                      "tekrarlanan düğümler çıkarılarak"}}
_GEOM_SCHEME = {"geom-gcn": {"type": "official",
                             "rule": "Geom-GCN (Pei vd. 2020) 10 split dosyası "
                                     "<ad>_split_0.6_0.2_<i>.npz"}}
_STRAT_SCHEME = {"strat602020": {"type": "seeded", "rule": RULE_STRAT}}
_PLANETOID_SCHEMES = {
    "random20": {"type": "seeded", "rule": RULE_RANDOM20},
    "public": {"type": "official", "rule": "Planetoid public split (Yang vd. 2016), tek split"},
    "strat602020": {"type": "seeded", "rule": RULE_STRAT},
}


def _e(name, loader, root, kwargs, schemes, default, metric, lic, lit, family,
       audit_only=False, note=""):
    return dict(name=name, loader=loader, root=root, kwargs=kwargs, schemes=schemes,
                default_scheme=default, metric=metric, audit_only=audit_only, family=family,
                note=note, lit=lit, **lic)


def _lit(nodes, edges, kind, features, classes, src, **extra):
    d = dict(nodes=nodes, edges=edges, edge_kind=kind, features=features, classes=classes, src=src)
    d.update(extra)
    return d


_P23 = "Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı)"
_PYG_DIR = "PyG 2.8.1 docstring (yönlü girdi sayısı)"

REGISTRY: dict[str, dict] = {e["name"]: e for e in [
    # --- Platonov vd. 2023 heterofilik
    _e("roman-empire", "HeterophilousGraphDataset", "pyg/heterophilous", {"name": "Roman-empire"},
       _PLAT_SCHEME, "official", "accuracy", _LIC_PLATONOV,
       _lit(22662, 32927, "undirected", 300, 18, _P23), "platonov2023"),
    _e("amazon-ratings", "HeterophilousGraphDataset", "pyg/heterophilous", {"name": "Amazon-ratings"},
       _PLAT_SCHEME, "official", "accuracy", _LIC_PLATONOV,
       _lit(24492, 93050, "undirected", 300, 5, _P23), "platonov2023"),
    _e("minesweeper", "HeterophilousGraphDataset", "pyg/heterophilous", {"name": "Minesweeper"},
       _PLAT_SCHEME, "official", "roc_auc", _LIC_PLATONOV,
       _lit(10000, 39402, "undirected", 7, 2, _P23), "platonov2023"),
    _e("tolokers", "HeterophilousGraphDataset", "pyg/heterophilous", {"name": "Tolokers"},
       _PLAT_SCHEME, "official", "roc_auc", _LIC_PLATONOV,
       _lit(11758, 519000, "undirected", 10, 2, _P23), "platonov2023",
       note="Düğümler anonim kitle-çalışanları (Toloka)."),
    _e("questions", "HeterophilousGraphDataset", "pyg/heterophilous", {"name": "Questions"},
       _PLAT_SCHEME, "official", "roc_auc", _LIC_PLATONOV,
       _lit(48921, 153540, "undirected", 301, 2, _P23), "platonov2023",
       note="Düğümler anonim kullanıcılar (Yandex Q)."),
    # --- Platonov filtered Wikipedia
    _e("chameleon-filtered", "PlatonovNPZ", "pyg/platonov_extra", {"file": "chameleon_filtered"},
       _WIKIF_SCHEME, "official", "accuracy", _LIC_WIKI,
       _lit(890, None, "undirected", None, 5, "Platonov vd. 2023 Tablo 1 (düğüm); kenar makale "
            "metninde bu kaynakta doğrulanmadı"), "platonov2023-filtered"),
    _e("squirrel-filtered", "PlatonovNPZ", "pyg/platonov_extra", {"file": "squirrel_filtered"},
       _WIKIF_SCHEME, "official", "accuracy", _LIC_WIKI,
       _lit(2223, None, "undirected", None, 5, "Platonov vd. 2023 Tablo 1 (düğüm); kenar makale "
            "metninde bu kaynakta doğrulanmadı"), "platonov2023-filtered"),
    # --- Planetoid
    _e("cora", "Planetoid", "pyg/planetoid", {"name": "Cora", "split": "public"},
       _PLANETOID_SCHEMES, "random20", "accuracy", _LIC_PLANETOID,
       _lit(2708, 5278, "undirected", 1433, 7, "Yang vd. 2016 / PyG (10556 yönlü / 2)",
            public_split=[140, 500, 1000]), "planetoid"),
    _e("citeseer", "Planetoid", "pyg/planetoid", {"name": "CiteSeer", "split": "public"},
       _PLANETOID_SCHEMES, "random20", "accuracy", _LIC_PLANETOID,
       _lit(3327, 4552, "undirected", 3703, 6, "PyG (9104 yönlü / 2); bazı makaleler 4732 verir",
            public_split=[120, 500, 1000]), "planetoid"),
    _e("pubmed", "Planetoid", "pyg/planetoid", {"name": "PubMed", "split": "public"},
       _PLANETOID_SCHEMES, "random20", "accuracy", _LIC_PLANETOID,
       _lit(19717, 44324, "undirected", 500, 3, "PyG (88648 yönlü / 2)",
            public_split=[60, 500, 1000]), "planetoid"),
    # --- WebKB + Actor (Geom-GCN)
    _e("texas", "WebKB", "pyg/webkb", {"name": "Texas"}, _GEOM_SCHEME, "geom-gcn", "accuracy",
       _LIC_GEOM, _lit(183, 325, "directed_pyg", 1703, 5, _PYG_DIR), "geom-gcn"),
    _e("cornell", "WebKB", "pyg/webkb", {"name": "Cornell"}, _GEOM_SCHEME, "geom-gcn", "accuracy",
       _LIC_GEOM, _lit(183, 298, "directed_pyg", 1703, 5, _PYG_DIR), "geom-gcn"),
    _e("wisconsin", "WebKB", "pyg/webkb", {"name": "Wisconsin"}, _GEOM_SCHEME, "geom-gcn",
       "accuracy", _LIC_GEOM, _lit(251, 515, "directed_pyg", 1703, 5, _PYG_DIR), "geom-gcn"),
    _e("actor", "Actor", "pyg/actor", {}, _GEOM_SCHEME, "geom-gcn", "accuracy", _LIC_GEOM,
       _lit(7600, 30019, "directed_pyg", 932, 5, _PYG_DIR), "geom-gcn"),
    # --- Shchur vd. 2018 + WikiCS
    _e("amazon-computers", "Amazon", "pyg/amazon", {"name": "Computers"}, _STRAT_SCHEME,
       "strat602020", "accuracy", _LIC_SHCHUR,
       _lit(13752, 491722, "directed_pyg", 767, 10, _PYG_DIR), "shchur2018"),
    _e("amazon-photo", "Amazon", "pyg/amazon", {"name": "Photo"}, _STRAT_SCHEME, "strat602020",
       "accuracy", _LIC_SHCHUR, _lit(7650, 238162, "directed_pyg", 745, 8, _PYG_DIR), "shchur2018"),
    _e("coauthor-cs", "Coauthor", "pyg/coauthor", {"name": "CS"}, _STRAT_SCHEME, "strat602020",
       "accuracy", _LIC_SHCHUR, _lit(18333, 163788, "directed_pyg", 6805, 15, _PYG_DIR),
       "shchur2018"),
    _e("coauthor-physics", "Coauthor", "pyg/coauthor", {"name": "Physics"}, _STRAT_SCHEME,
       "strat602020", "accuracy", _LIC_SHCHUR,
       _lit(34493, 495924, "directed_pyg", 8415, 5, _PYG_DIR), "shchur2018"),
    _e("wikics", "WikiCS", "pyg/wikics", {}, {"official": {
        "type": "official", "rule": "WikiCS resmî 20 train/val(/stopping) split'i; test mask'i "
                                    "tek ve tüm split'lerde ortak"}},
       "official", "accuracy", _LIC_WIKICS,
       _lit(11701, 216123, "paper", 300, 10, "Mernyei & Cangea 2020 / PyG docstring "
            "(216123 = kaynak bağlantı sayısı; yön tanımı belirsiz)"), "wikics"),
    # --- Yalnız sızıntı denetimi için (deneylerde KULLANILMAZ)
    _e("chameleon-orig", "PlatonovNPZ", "pyg/platonov_extra", {"file": "chameleon"},
       _WIKIF_SCHEME, "official", "accuracy", _LIC_WIKI,
       _lit(2277, None, "undirected", None, 5, "Platonov vd. 2023 Tablo 1 (düğüm)"),
       "audit", audit_only=True, note="Tekrarlanan-düğüm denetimi için orijinal sürüm."),
    _e("squirrel-orig", "PlatonovNPZ", "pyg/platonov_extra", {"file": "squirrel"},
       _WIKIF_SCHEME, "official", "accuracy", _LIC_WIKI,
       _lit(5201, None, "undirected", None, 5, "Platonov vd. 2023 Tablo 1 (düğüm)"),
       "audit", audit_only=True, note="Tekrarlanan-düğüm denetimi için orijinal sürüm."),
]}

_ALIASES = {"wiki-cs": "wikics", "computers": "amazon-computers", "photo": "amazon-photo",
            "cs": "coauthor-cs", "physics": "coauthor-physics", "film": "actor",
            "chameleon": "chameleon-filtered", "squirrel": "squirrel-filtered"}


def canon(name: str) -> str:
    k = name.strip().lower().replace("_", "-").replace(" ", "-")
    k = _ALIASES.get(k, k)
    if k not in REGISTRY:
        raise KeyError(f"Bilinmeyen graf: {name!r}. Geçerli: {sorted(REGISTRY)}")
    return k


def get_info(name: str) -> dict:
    return copy.deepcopy(REGISTRY[canon(name)])


def list_graphs(include_audit: bool = False) -> list[str]:
    return [k for k, v in REGISTRY.items() if include_audit or not v["audit_only"]]


def graph_paths(info: dict) -> list[Path]:
    """Bu grafa ait dizin(ler) veya dosya(lar) — bütünlük ölçümü için."""
    root = DATA_DIR / info["root"]
    L, kw = info["loader"], info["kwargs"]
    if L == "HeterophilousGraphDataset":
        return [root / kw["name"].lower().replace("-", "_")]
    if L == "PlatonovNPZ":
        return [root / "raw" / f"{kw['file']}.npz"]
    if L in ("Planetoid", "Coauthor"):
        return [root / kw["name"]]
    if L == "WebKB":
        return [root / kw["name"].lower()]
    if L == "Amazon":
        return [root / kw["name"].lower().capitalize()]
    if L in ("Actor", "WikiCS"):
        return [root]
    raise ValueError(L)


def _as_ns(m: torch.Tensor, n: int) -> torch.Tensor:
    """Mask'i [N, S] biçimine getirir."""
    m = m.bool()
    if m.dim() == 1:
        if m.numel() != n:
            raise ValueError(f"mask boyu {m.numel()} != N={n}")
        return m.view(-1, 1)
    if m.size(0) == n:
        return m.contiguous()
    if m.size(1) == n:
        return m.t().contiguous()
    raise ValueError(f"mask şekli {tuple(m.shape)} N={n} ile uyumsuz")


def _read_platonov_npz(path: Path) -> Data:
    with np.load(str(path), allow_pickle=False) as raw:
        x = torch.from_numpy(np.array(raw["node_features"])).float()
        y = torch.from_numpy(np.array(raw["node_labels"])).long().view(-1)
        e = np.array(raw["edges"])
        if e.ndim != 2 or 2 not in e.shape:
            raise ValueError(f"edges şekli beklenmedik: {e.shape}")
        ei = torch.from_numpy(e).long()
        ei = ei.t().contiguous() if ei.size(1) == 2 and ei.size(0) != 2 else ei.contiguous()
        n = int(x.size(0))
        masks = {k: _as_ns(torch.from_numpy(np.array(raw[f"{k}_masks"])), n)
                 for k in ("train", "val", "test")}
    return Data(x=x, y=y, edge_index=ei, num_nodes=n, train_mask=masks["train"],
                val_mask=masks["val"], test_mask=masks["test"])


def construct(info: dict, allow_download: bool = False) -> Data:
    """Ham (standartlaştırılmamış) PyG Data döndürür. allow_download=True yalnız veri_indir.py'de."""
    paths = graph_paths(info)
    if not allow_download and not all(p.exists() for p in paths):
        raise FileNotFoundError(f"{info['name']}: veri yok ({paths[0]}). Önce scripts/veri_indir.py "
                                f"çalıştırın.")
    root = DATA_DIR / info["root"]
    L, kw = info["loader"], dict(info["kwargs"])
    if L == "PlatonovNPZ":
        f = paths[0]
        if not f.exists():
            from torch_geometric.data import download_url
            download_url(f"{PLATONOV_URL}/{f.name}", str(f.parent))
        return _read_platonov_npz(f)
    import torch_geometric.datasets as D
    if L == "WikiCS":
        ds = D.WikiCS(str(root), is_undirected=True)
    elif L == "Actor":
        ds = D.Actor(str(root))
    else:
        ds = getattr(D, L)(str(root), **kw)
    return ds[0]


def standardize(raw: Data) -> Data:
    n = int(raw.x.size(0))
    ei, _ = remove_self_loops(raw.edge_index)
    ei = to_undirected(ei, num_nodes=n)
    return Data(x=raw.x.float(), y=raw.y.view(-1).long(), edge_index=ei, num_nodes=n)


def official_masks(raw: Data) -> dict | None:
    if getattr(raw, "train_mask", None) is None:
        return None
    n = int(raw.x.size(0))
    out = {k: _as_ns(getattr(raw, f"{k}_mask"), n) for k in ("train", "val", "test")}
    if getattr(raw, "stopping_mask", None) is not None:
        out["stopping"] = _as_ns(raw.stopping_mask, n)
    return out


_CACHE: dict[str, tuple[Data, dict | None]] = {}
_SPLIT_CACHE: dict[tuple[str, str], dict] = {}


def clear_cache() -> None:
    _CACHE.clear()
    _SPLIT_CACHE.clear()


def _load_cached(key: str) -> tuple[Data, dict | None]:
    if key not in _CACHE:
        if len(_CACHE) >= 2:
            _CACHE.pop(next(iter(_CACHE)))
        raw = construct(REGISTRY[key], allow_download=False)
        _CACHE[key] = (standardize(raw), official_masks(raw))
    return _CACHE[key]


def label_sha256(y: torch.Tensor) -> str:
    return hashlib.sha256(y.view(-1).cpu().numpy().astype(np.int64).tobytes()).hexdigest()


# ------------------------------------------------------------------ seed'li split üreticiler
def make_split_strat(y: np.ndarray, seed: int, fr: tuple[float, float] = (0.6, 0.2)):
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n = idx.size
        ntr = int(np.floor(fr[0] * n + 0.5))
        nva = int(np.floor(fr[1] * n + 0.5))
        tr += idx[:ntr].tolist()
        va += idx[ntr:ntr + nva].tolist()
        te += idx[ntr + nva:].tolist()
    return sorted(tr), sorted(va), sorted(te)


def make_split_random20(y: np.ndarray, seed: int, per_class: int = 20, num_val: int = 500,
                        num_test: int = 1000):
    rng = np.random.default_rng(seed)
    tr = []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        tr += idx[:per_class].tolist()
    used = np.zeros(y.size, dtype=bool)
    used[tr] = True
    rem = rng.permutation(np.flatnonzero(~used))
    va = rem[:num_val].tolist()
    te = rem[num_val:num_val + num_test].tolist()
    return sorted(tr), sorted(va), sorted(te)


SPLIT_MAKERS = {"strat602020": make_split_strat, "random20": make_split_random20}


def split_file(key: str, scheme: str) -> Path:
    return SPLIT_DIR / f"{key}_{scheme}.json"


def build_split_payload(key: str, scheme: str, data: Data) -> dict:
    y = data.y.view(-1).cpu().numpy()
    maker = SPLIT_MAKERS[scheme]
    splits = []
    for s in SEEDS:
        tr, va, te = maker(y, s)
        splits.append({"seed": s, "train": tr, "val": va, "test": te})
    return {"graph": key, "scheme": scheme, "rule": REGISTRY[key]["schemes"][scheme]["rule"],
            "seeds": SEEDS, "num_nodes": int(data.num_nodes), "label_sha256": label_sha256(data.y),
            "generator": "veri_yukle.SPLIT_MAKERS['%s']" % scheme, "splits": splits}


def ensure_split_file(key: str, scheme: str, data: Data) -> str:
    """Yoksa yazar; varsa yeniden üretip eşleştiğini doğrular (ÜZERİNE YAZMAZ)."""
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    f = split_file(key, scheme)
    payload = build_split_payload(key, scheme, data)
    if f.exists():
        old = json.loads(f.read_text(encoding="utf-8"))
        same = (old["splits"] == payload["splits"] and old["num_nodes"] == payload["num_nodes"]
                and old["label_sha256"] == payload["label_sha256"])
        if not same:
            raise RuntimeError(f"{f} mevcut ama yeniden üretimle EŞLEŞMİYOR — dosyaya dokunulmadı.")
        return "mevcut; yeniden üretimle birebir eşleşti"
    f.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return "yazıldı"


def _read_split(key: str, scheme: str, data: Data) -> dict:
    ck = (key, scheme)
    if ck not in _SPLIT_CACHE:
        f = split_file(key, scheme)
        if not f.exists():
            raise FileNotFoundError(f"{f} yok. Önce scripts/veri_indir.py çalıştırın.")
        p = json.loads(f.read_text(encoding="utf-8"))
        if p["num_nodes"] != int(data.num_nodes) or p["label_sha256"] != label_sha256(data.y):
            raise RuntimeError(f"{f}: num_nodes/etiket hash'i yüklenen veriyle uyuşmuyor.")
        _SPLIT_CACHE[ck] = p
    return _SPLIT_CACHE[ck]


# ------------------------------------------------------------------ genel API
def n_splits(name: str, scheme: str | None = None) -> int:
    key = canon(name)
    info = REGISTRY[key]
    scheme = scheme or info["default_scheme"]
    sch = info["schemes"][scheme]
    data, off = _load_cached(key)
    if sch["type"] == "official":
        return max(int(off[k].size(1)) for k in ("train", "val", "test"))
    return len(_read_split(key, scheme, data)["splits"])


def get_split(name: str, split_idx: int, scheme: str | None = None):
    key = canon(name)
    info = REGISTRY[key]
    scheme = scheme or info["default_scheme"]
    if scheme not in info["schemes"]:
        raise KeyError(f"{key}: şema {scheme!r} yok; mevcut: {list(info['schemes'])}")
    sch = info["schemes"][scheme]
    data, off = _load_cached(key)
    n = int(data.num_nodes)
    S = n_splits(key, scheme)
    if not 0 <= int(split_idx) < S:
        raise IndexError(f"{key}/{scheme}: split_idx={split_idx} aralık dışı [0,{S})")
    i = int(split_idx)
    if sch["type"] == "official":
        out = []
        for k in ("train", "val", "test"):
            m = off[k]
            out.append(m[:, i if m.size(1) > 1 else 0].clone())
        return tuple(out)
    s = _read_split(key, scheme, data)["splits"][i]
    out = []
    for k in ("train", "val", "test"):
        m = torch.zeros(n, dtype=torch.bool)
        m[torch.tensor(s[k], dtype=torch.long)] = True
        out.append(m)
    return tuple(out)


def load_graph(name: str, split_idx: int, scheme: str | None = None):
    """-> (pyg Data [standart, yönsüz, self-loop'suz], train_mask, val_mask, test_mask, metric)

    metric: 'roc_auc' (minesweeper, tolokers, questions) veya 'accuracy'.
    scheme None ise grafın varsayılan şeması (graflar.json 'default_scheme').
    """
    key = canon(name)
    data, _ = _load_cached(key)
    tr, va, te = get_split(key, split_idx, scheme)
    return data, tr, va, te, REGISTRY[key]["metric"]
