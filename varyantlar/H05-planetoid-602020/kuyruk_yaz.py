#!/usr/bin/env python
r"""H05 kuyruk yazıcı: kuyruk/h05-planetoid.jsonl satırlarını SK/kuyruk.py ekle ile yazar (beklenti dosyası ÖNCE yazılmış olmalı).

Aşama 1 duman: cora × {resnet, gcn, sage} × split 0, --adim 50
Aşama 2 ön-uçuş: cora × 3 × split 0, 1000 adım
Aşama 3 tam: {cora, citeseer, pubmed} × 3 × split 0–4 (45), ebeveyn = k3-baseline-v4 aynı (graf, model, split) koşumu
Kullanım: env\.venv\Scripts\python.exe varyantlar\H05-planetoid-602020\kuyruk_yaz.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = HERE.parents[1]
SK = W.parents[1] / ".claude" / "skills" / "konudan-makale" / "scripts" / "kuyruk.py"
PY = W / "env" / ".venv" / "Scripts" / "python.exe"
AD = "h05-planetoid"
GRAFLAR = ("cora", "citeseer", "pubmed")
MODELLER = ("resnet", "gcn", "sage")
C = {"cora": 7, "citeseer": 6, "pubmed": 3}
# zaman sınırı (dk): K3 k3-baseline-v4 ile aynı (≈ 3× sure_bellek tahmini, taban 15)
ZS = {("pubmed", "gcn"): 17.0, ("pubmed", "sage"): 23.0}


def ebeveynler() -> dict:
    out = {}
    for d in (W / "runs").glob("*/"):
        cfg, info, done = d / "config.json", d / "run_info.json", d / ".done"
        if not (cfg.exists() and info.exists() and done.exists()):
            continue
        c = json.loads(cfg.read_text(encoding="utf-8"))
        if c.get("kuyruk") != "k3-baseline-v4" or json.loads(done.read_text(encoding="utf-8")).get("rc") != 0:
            continue
        i = json.loads(info.read_text(encoding="utf-8"))
        if i["graf"] in GRAFLAR:
            out[(i["graf"], i["model"], int(i["split"]))] = c["run_id"]
    return out


def kural(g: str) -> str:
    # K3 ile aynı erken durdurma kuralı; alt sınır = şans düzeyi (100/C) + 5
    return json.dumps({"nan_kes": True, "min_adim": 300, "alt_sinir": {"val_en_iyi": round(100 / C[g] + 5, 2)},
                       "sabit_sn": 900, "ilerleme_zorunlu_sn": 1200})


def ekle(asama: int, g: str, m: str, s: int, eb: str | None, adim: int | None = None):
    komut = [str(PY), str(HERE / "kos.py"), "--graf", g, "--model", m, "--split", str(s), "--katman", "secim",
             "--secim-kuyruk", "k3-baseline-v2", "--asama", str(asama)]
    if adim:
        komut += ["--adim", str(adim)]
    komut += ["--out", "{RUN_DIR}/metrics.json"]
    zs = 10.0 if asama == 1 else ZS.get((g, m), 15.0)
    cmd = [str(PY), str(SK), "--kok", str(W), "ekle", AD, "--asama", str(asama), "--varyant", f"H05-602020-{g}-{m}",
           "--seed", str(s), "--hipotez", "H05", "--etiket",
           f"H05 {g} {m} split{s} strat602020 ({'duman 50 adım' if asama == 1 else 'ön-uçuş' if asama == 2 else 'tam'})",
           "--gpu-zorunlu", "--zaman-siniri-dk", str(zs)]
    if eb:
        cmd += ["--ebeveyn", eb]
    if asama >= 2:
        cmd += ["--kural", kural(g)]
    r = subprocess.run(cmd + ["--"] + komut, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        sys.exit(f"ekle başarısız: {r.stderr}")
    print(r.stdout.strip())


def main():
    assert (W / "kuyruk" / f"{AD}.beklenti.json").exists(), "beklenti dosyası önce yazılmalı"
    assert not (W / "kuyruk" / f"{AD}.jsonl").exists(), "kuyruk zaten var"
    E = ebeveynler()
    assert len(E) == 45, f"ebeveyn sayısı {len(E)} != 45"
    for m in MODELLER:
        ekle(1, "cora", m, 0, E[("cora", m, 0)], adim=50)
    for m in MODELLER:
        ekle(2, "cora", m, 0, E[("cora", m, 0)])
    for g in GRAFLAR:
        for s in range(5):
            for m in MODELLER:
                ekle(3, g, m, s, E[(g, m, s)])


if __name__ == "__main__":
    main()
