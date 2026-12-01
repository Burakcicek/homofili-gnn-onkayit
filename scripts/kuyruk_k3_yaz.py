# -*- coding: utf-8 -*-
"""kuyruk_k3_yaz.py — K3 baseline kuyruğunu (kuyruk/k3-baseline.jsonl) `SK/kuyruk.py ekle` ile yazar. BAŞLATMAZ.

Aşama 1 (duman, 9): roman-empire, minesweeper x 4 model, split 0, 50 adım, L=5; + questions GAT L=5 50 adım (OOM->checkpoint yolu)
Aşama 2 (ön-uçuş, 56): roman-empire, minesweeper x 4 model x L1..5, split 0 (katman taraması)
                       + aynı iki graf x 4 model, split 1, --katman secim  (replikasyon beklentisi, beklenti.json)
                       + cora, texas x 4 model, split 0, --katman secim
Aşama 3 (tam, 760): 19 graf x 4 model x 10 split, --katman secim. Sıra: önce replikasyon grafları (roman-empire, minesweeper;
                    tüm split'ler), sonra kalan graflar maliyete göre artan, önce split 0–4, sonra 5–9 (kuyruk erken kesilirse
                    elde 19 grafın ≥5 split'i kalır).
Zaman sınırı: ölçülmüş maliyet modeli (KURULUM.md §Süre) ile L=5 tahmininin 3 katı, en az 15 dk.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parent
PROJE = WS.parents[1]
SK = PROJE / ".claude" / "skills" / "konudan-makale" / "scripts"
PY = str(WS / "env" / ".venv" / "Scripts" / "python.exe")
KOS = str(HERE / "rakip_kos.py")
AD = "k3-baseline"
MODELLER = ["resnet", "gcn", "sage", "gat"]

G = {g["name"]: g for g in json.loads((WS / "data" / "graflar.json").read_text(encoding="utf-8"))["graphs"]}
SEYREK = {"chameleon-filtered", "squirrel-filtered", "cora", "citeseer", "texas", "actor", "coauthor-cs", "coauthor-physics"}
CM = {"resnet": 2.5e-6, "gcn": 2.77e-6, "sage": 3.99e-6, "gat": 4.85e-6}       # s / (düğüm·katman·adım), ölçüldü
EM = {"resnet": 0.0, "gcn": 2.9e-8, "sage": 2.9e-8, "gat": 1.67e-7}           # s / (kenar·katman·adım)


def tahmin_dk(g, m, L=5, adim=1000):
    i = G[g]
    N, F_, E = i["num_nodes"], i["num_features"], 2 * i["num_undirected_edges"] + (i["num_nodes"] if m in ("gcn", "gat") else 0)
    ci = 2.44e-9 * (0.35 if g in SEYREK else 1.0)
    s = N * (F_ * ci + L * CM[m]) + L * E * EM[m]
    if g == "questions" and m == "gat":
        s *= 1.35 * 2.0 / 1.47        # checkpointing (ölçülen 2.0 s/adım)
    return (15 + adim * s) / 60


def kural(g, asama):
    i = G[g]
    alt = 45.0 if i["metric"] == "roc_auc" else round(100.0 / i["num_classes"] + 5.0, 2)
    return json.dumps({"nan_kes": True, "min_adim": 40 if asama == 1 else 300, "alt_sinir": {"val_en_iyi": alt},
                       "sabit_sn": 900, "ilerleme_zorunlu_sn": 1200}, ensure_ascii=False)


def ekle(g, m, s, asama, katman, adim=1000, tarama=False):
    zs = max(15, math.ceil(3 * tahmin_dk(g, m, 5 if katman == "secim" else int(katman), adim)))
    komut = [PY, KOS, "--graf", g, "--model", m, "--split", str(s), "--katman", str(katman), "--asama", str(asama)]
    if adim != 1000:
        komut += ["--adim", str(adim)]
    if tarama:
        komut += ["--katman-taramasi"]
    komut += ["--out", "{RUN_DIR}/metrics.json"]
    cmd = [sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "ekle", AD, "--varyant", f"baseline-{m}",
           "--seed", str(s), "--etiket", g, "--asama", str(asama), "--gpu-zorunlu", "--zaman-siniri-dk", str(zs),
           "--kural", kural(g, asama), "--"] + komut
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit(f"ekle başarısız: {r.stderr}")
    return tahmin_dk(g, m, 5 if katman == "secim" else int(katman), adim)


def main():
    jl = WS / "kuyruk" / f"{AD}.jsonl"
    if jl.exists():
        raise SystemExit(f"{jl} zaten var — üzerine yazılmaz (yeni ad: {AD}-v2)")
    if not (WS / "kuyruk" / f"{AD}.beklenti.json").exists():
        raise SystemExit("önce ön-kayıtlı beklenti dosyası yazılmalı")
    t = {1: 0.0, 2: 0.0, 3: 0.0}; n = {1: 0, 2: 0, 3: 0}
    for g in ("roman-empire", "minesweeper"):
        for m in MODELLER:
            t[1] += ekle(g, m, 0, 1, 5, adim=50); n[1] += 1
    t[1] += ekle("questions", "gat", 0, 1, 5, adim=50); n[1] += 1
    for g in ("roman-empire", "minesweeper"):
        for m in MODELLER:
            for L in (1, 2, 3, 4, 5):
                t[2] += ekle(g, m, 0, 2, L, tarama=True); n[2] += 1
    for g in ("roman-empire", "minesweeper"):
        for m in MODELLER:
            t[2] += ekle(g, m, 1, 2, "secim"); n[2] += 1
    for g in ("cora", "texas"):
        for m in MODELLER:
            t[2] += ekle(g, m, 0, 2, "secim"); n[2] += 1
    rep = ["roman-empire", "minesweeper"]
    kalan = sorted([g for g in G if not G[g]["audit_only"] and g not in rep],
                   key=lambda g: sum(tahmin_dk(g, m, 3) for m in MODELLER))
    for g in rep:
        for s in range(10):
            for m in MODELLER:
                t[3] += ekle(g, m, s, 3, "secim"); n[3] += 1
    for blok in (range(0, 5), range(5, 10)):
        for g in kalan:
            for s in blok:
                for m in MODELLER:
                    t[3] += ekle(g, m, s, 3, "secim"); n[3] += 1
    print(json.dumps({"satir": n, "tahmin_saat_L5_ust_sinir": {k: round(v / 60, 2) for k, v in t.items()},
                      "kalan_sira": kalan}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
