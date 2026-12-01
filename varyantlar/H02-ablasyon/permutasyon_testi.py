#!/usr/bin/env python
r"""H02 ablasyonları için ANALIZ-PLANI §8-1 permütasyon testi + §8-2 kod denetimi (ablasyon (i) |ρ| ≥ 0.80 çıktığı için
§6.3-3 benzeri bütünlük kontrolü; betimsel F5). roman-empire ve cora, split 0, seed 20261019, 100 tekrar.
Çıktı: sonuclar/permutasyon_H02abl.json.  Kullanım: env\.venv\Scripts\python.exe varyantlar\H02-ablasyon\permutasyon_testi.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(W / "varyantlar" / "_analiz"))
import ablasyon as AB  # noqa: E402
import permutasyon as PM  # noqa: E402


def main():
    orij = AB.HO.load_graph
    kayit = {k: {} for k in AB.PHI}
    t0 = time.time()
    try:
        for g in ("roman-empire", "cora"):
            for k in AB.PHI:
                kayit[k][g] = {}
            for kip in PM.KIPLER:
                AB.HO.load_graph = PM.yukleyici(orij, kip)
                _, _, out, _ = AB.gorev((g, 0, 100))
                for k, (ag, ax) in out.items():
                    kayit[k][g][kip] = 100.0 * (ag - ax)
    finally:
        AB.HO.load_graph = orij
    s = {k: PM.sonuc_degerlendir(v) for k, v in kayit.items()}
    kd = PM.kod_denetimi(sorted(HERE.glob("*.py")))
    res = dict(ablasyonlar=s, permutasyon_ok=all(v["permutasyon_ok"] for v in s.values()), kod_denetimi=kd,
               kod_denetimi_ok=kd["kod_denetimi_ok"], seed=PM.SEED, split=0, sure_sn=round(time.time() - t0, 1),
               zaman=time.strftime("%Y-%m-%d %H:%M:%S"))
    (W / "sonuclar" / "permutasyon_H02abl.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v["graflar"] for k, v in s.items()}, ensure_ascii=False, indent=1))
    print(f"permutasyon_ok={res['permutasyon_ok']} kod_denetimi_ok={res['kod_denetimi_ok']} {res['sure_sn']}s")


if __name__ == "__main__":
    main()
