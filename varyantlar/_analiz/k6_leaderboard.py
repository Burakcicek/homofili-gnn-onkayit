# -*- coding: utf-8 -*-
"""K6 öncesi: leaderboard (val = K4 karar hedefi Δ*_val; test = K5 kilidi, kör değil). YALNIZ mevcut JSON'lardan.
Çıktı: sonuclar/leaderboard.csv + leaderboard.md. Sıralama ρ_val'e göre; F5 satırları karar dışı."""
import csv, json
from pathlib import Path
S = Path(__file__).resolve().parents[2] / "sonuclar"
t = json.load(open(S / "k5_test_ozet.json", encoding="utf-8"))
rows = []
for k, v in t["rakipler"].items():
    rows.append({"olcu": k, "aile": "rakip", "rho_val": v["rho_val"], "rho_test": v["rho_test"], "delta_rho_val": "", "p_holm": "", "karar": "—"})
for k, v in t["F3"].items():
    rows.append({"olcu": k, "aile": "F3 (ön-kayıtlı)", "rho_val": v["val"]["rho"], "rho_test": v["test"]["rho"],
                 "delta_rho_val": v["val"]["delta_rho"], "p_holm": max(v["val"]["p_williams_holm_F3"], v["val"]["p_boot_holm_F3"]), "karar": "ÖLDÜR"})
for k, ad in (("i_birlestirme", "H02-abl (i) [X‖A·X]"), ("ii_normalizasyon", "H02-abl (ii) D⁻¹A·X")):
    v = t["F5_ablasyon"][k]
    rows.append({"olcu": ad, "aile": "F5 (keşif, karar yok)", "rho_val": v["d_best_val"]["rho"], "rho_test": v["d_best_test"]["rho"],
                 "delta_rho_val": v["d_best_val"]["delta_rho"], "p_holm": "", "karar": "keşif"})
rows.sort(key=lambda r: -r["rho_val"])
al = ["olcu", "aile", "rho_val", "rho_test", "delta_rho_val", "p_holm", "karar"]
r4 = lambda x: round(x, 3) if isinstance(x, float) else x
with open(S / "leaderboard.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, al); w.writeheader(); [w.writerow({k: r4(r[k]) for k in al}) for r in rows]
L = ["# Leaderboard — Δ*(GNN − ResNet) öngörüsü, graflar arası Spearman (n = 19)", "",
     f"Kaynak: `sonuclar/k5_test_ozet.json` (test kilidi {t['acilis']}; test kör değil). Kararlar yalnız val'den (ANALIZ-PLANI §6). "
     "Δρ = rakip train h_KR'a göre; p_holm = Holm-F3 (m=4) Williams/bootstrap'ın büyüğü. F5 satırları plan dışıdır.", "",
     "| # | Ölçü | Aile | ρ_val | ρ_test | Δρ_val | p_holm | Karar |", "|---|---|---|---|---|---|---|---|"]
for i, r in enumerate(rows, 1):
    L.append("| " + " | ".join([str(i)] + [f"{r[k]:.2f}" if isinstance(r[k], float) and k.startswith("rho") else
             (f"{r[k]:+.2f}" if isinstance(r[k], float) and k == "delta_rho_val" else (f"{r[k]:.2f}" if isinstance(r[k], float) else str(r[k])))
             for k in al]) + " |")
(S / "leaderboard.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print(len(rows), "satır")
