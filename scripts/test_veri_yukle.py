# -*- coding: utf-8 -*-
"""veri_yukle.load_graph birim testi (veri_indir.py'den SONRA, foreground koşulur).

    $env:PYTHONIOENCODING = 'utf-8'
    & "deney_workspace\\7-6-homofili\\env\\.venv\\Scripts\\python.exe" -I "deney_workspace\\7-6-homofili\\scripts\\test_veri_yukle.py"
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from torch_geometric.utils import is_undirected  # noqa: E402

import veri_yukle as V  # noqa: E402

GRAFLAR = V.DATA_DIR / "graflar.json"


def ready_graphs() -> list[dict]:
    if not GRAFLAR.exists():
        return []
    g = json.loads(GRAFLAR.read_text(encoding="utf-8"))["graphs"]
    return [x for x in g if x["status"] == "hazir"]


class TestLoadGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graphs = ready_graphs()
        if not cls.graphs:
            raise unittest.SkipTest("graflar.json yok veya hazır graf yok — önce veri_indir.py")

    def tearDown(self):
        V.clear_cache()

    def test_all_graphs_all_schemes(self):
        for g in self.graphs:
            for scheme, sch in g["schemes"].items():
                S = V.n_splits(g["name"], scheme)
                self.assertEqual(S, sch["n_splits"], (g["name"], scheme))
                for i in (0, S - 1):
                    with self.subTest(graph=g["name"], scheme=scheme, split=i):
                        data, tr, va, te, metric = V.load_graph(g["name"], i, scheme)
                        n = data.num_nodes
                        self.assertEqual(n, g["num_nodes"])
                        self.assertEqual(data.edge_index.size(1) // 2, g["num_undirected_edges"])
                        self.assertEqual(data.x.size(1), g["num_features"])
                        self.assertEqual(metric, g["metric"])
                        for m in (tr, va, te):
                            self.assertEqual(m.dtype, torch.bool)
                            self.assertEqual(m.numel(), n)
                        self.assertEqual(int((tr & va).sum()), 0)
                        self.assertEqual(int((tr & te).sum()), 0)
                        self.assertEqual(int((va & te).sum()), 0)
                        self.assertGreater(int(tr.sum()), 0)
                        self.assertGreater(int(va.sum()), 0)
                        self.assertGreater(int(te.sum()), 0)
                        self.assertTrue(is_undirected(data.edge_index, num_nodes=n))
                        self.assertEqual(int((data.edge_index[0] == data.edge_index[1]).sum()), 0)
                V.clear_cache()

    def test_out_of_range(self):
        g = self.graphs[0]
        S = V.n_splits(g["name"])
        with self.assertRaises(IndexError):
            V.load_graph(g["name"], S)

    def test_deterministic_reload(self):
        g = self.graphs[0]
        _, a, b, c, _ = V.load_graph(g["name"], 0)
        V.clear_cache()
        _, a2, b2, c2, _ = V.load_graph(g["name"], 0)
        self.assertTrue(torch.equal(a, a2) and torch.equal(b, b2) and torch.equal(c, c2))

    def test_seeded_split_files_reproducible(self):
        for g in self.graphs:
            for scheme, sch in g["schemes"].items():
                if sch["type"] != "seeded":
                    continue
                with self.subTest(graph=g["name"], scheme=scheme):
                    data, _ = V._load_cached(V.canon(g["name"]))
                    stored = json.loads((V.WS / sch["file"]).read_text(encoding="utf-8"))
                    regen = V.build_split_payload(V.canon(g["name"]), scheme, data)
                    self.assertEqual(stored["splits"], regen["splits"])
            V.clear_cache()

    def test_known_counts(self):
        names = {g["name"] for g in self.graphs}
        if "cora" in names:
            data, tr, va, te, m = V.load_graph("cora", 0, "public")
            self.assertEqual((int(tr.sum()), int(va.sum()), int(te.sum())), (140, 500, 1000))
            self.assertEqual(data.num_nodes, 2708)
            self.assertEqual(m, "accuracy")
        if "roman-empire" in names:
            data, *_, m = V.load_graph("roman-empire", 0)
            self.assertEqual(data.num_nodes, 22662)
            self.assertEqual(m, "accuracy")
        for b in ("minesweeper", "tolokers", "questions"):
            if b in names:
                self.assertEqual(V.load_graph(b, 0)[-1], "roc_auc")
                V.clear_cache()

    def test_alias(self):
        self.assertEqual(V.canon("Roman_Empire"), "roman-empire")
        self.assertEqual(V.canon("WikiCS"), "wikics")
        with self.assertRaises(KeyError):
            V.canon("ogbn-arxiv")


if __name__ == "__main__":
    unittest.main(verbosity=2)
