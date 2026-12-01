# -*- coding: utf-8 -*-
"""K6 öncesi D5: birleşik ablasyon tablosu — YALNIZ mevcut JSON'lardan derler, yeni hesap yok.
Çıktı: sonuclar/ablasyon.csv (hedef Δ*; val = K4 karar hedefi, test = K5 kilidi, H05 = strat602020 Planetoid)."""
import csv, json
from pathlib import Path
WS = Path(__file__).resolve().parents[2]; S = WS / "sonuclar"
t = json.load(open(S / "k5_test_ozet.json", encoding="utf-8"))
h5 = json.load(open(S / "h05_sonuc.json", encoding="utf-8"))["f3_7g"]
den = json.load(open(S / "k5_abl_i_denetim.json", encoding="utf-8"))["e_H05_protokol"]
h3 = json.load(open(S / "karar_H03.json", encoding="utf-8"))["ek_olcular"]["H03_kalan_pay"]
rk = t["rakipler"]["train:h_kr"]
satir = [{"satir": "rakip train h_KR", "aile": "rakip", "phi": "CPM-KR p-skoru (A·X vs X)",
          "rho_val": rk["rho_val"], "rho_test": rk["rho_test"], "rho_H05": h5["H01"]["rho_rakip_H05"]}]
tanim = {"H01": ("F3", "CPM-KR sürekli doğruluk farkı"), "H02": ("F3", "[X ‖ D⁻¹A·X]"),
         "H03": ("F3", "h_adj^train × (1 − â_norm)"), "H04": ("F3", "P(h_v > 0.5)")}
for k, (aile, phi) in tanim.items():
    v, te = t["F3"][k]["val"], t["F3"][k]["test"]
    satir.append({"satir": k, "aile": aile, "phi": phi, "rho_val": v["rho"], "rho_val_ga_alt": v["rho_ga_alt"],
                  "rho_val_ga_ust": v["rho_ga_ust"], "delta_rho_val": v["delta_rho"], "delta_rho_val_ga_alt": v["delta_rho_ga_alt"],
                  "delta_rho_val_ga_ust": v["delta_rho_ga_ust"], "p_williams_holm": v.get("p_williams_holm_F3"),
                  "p_boot_holm": v.get("p_boot_holm_F3"), "loo_mae": v["loo_mae"], "aile_saglam": v.get("aile_saglam"),
                  "split_saglam": v.get("split_saglam"), "rho_test": te["rho"], "delta_rho_test": te["delta_rho"],
                  "rho_H05": h5[k]["rho_H05"], "delta_rho_H05": h5[k]["delta_rho_H05"]})
for k, ad, phi in (("i_birlestirme", "H02-abl (i)", "[X ‖ A·X] (plan dışı keşif)"), ("ii_normalizasyon", "H02-abl (ii)", "D⁻¹A·X")):
    v, te = t["F5_ablasyon"][k]["d_best_val"], t["F5_ablasyon"][k]["d_best_test"]
    e = den[k.split("_")[0]]
    satir.append({"satir": ad, "aile": "F5", "phi": phi, "rho_val": v["rho"], "rho_val_ga_alt": v["rho_ga_alt"],
                  "rho_val_ga_ust": v["rho_ga_ust"], "delta_rho_val": v["delta_rho"], "delta_rho_val_ga_alt": v["delta_rho_ga_alt"],
                  "delta_rho_val_ga_ust": v["delta_rho_ga_ust"], "p_williams_ham": v["p_williams"], "p_boot_ham": v["p_boot"],
                  "loo_mae": v["loo_mae"], "aile_saglam": v["aile_saglam"], "split_saglam": v["split_saglam"],
                  "rho_test": te["rho"], "delta_rho_test": te["delta_rho"], "rho_H05": e["rho_H05"], "delta_rho_H05": e["delta_rho_H05"]})
satir.append({"satir": "H03 çarpanı (1 − â_norm)", "aile": "F5", "phi": "kalan pay tek başına", "rho_val": h3["rho"]})
alan = ["satir", "aile", "phi", "rho_val", "rho_val_ga_alt", "rho_val_ga_ust", "delta_rho_val", "delta_rho_val_ga_alt",
        "delta_rho_val_ga_ust", "p_williams_holm", "p_boot_holm", "p_williams_ham", "p_boot_ham", "loo_mae", "aile_saglam",
        "split_saglam", "rho_test", "delta_rho_test", "rho_H05", "delta_rho_H05"]
with open(S / "ablasyon.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, alan); w.writeheader()
    for r in satir:
        w.writerow({k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k, "")) for k in alan})
print(f"{len(satir)} satır → {S / 'ablasyon.csv'}")
