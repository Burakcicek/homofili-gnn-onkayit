#!/usr/bin/env python
r"""K5 test kilidi (ANALIZ-PLANI §11) — Δ*_test üzerinde BİR KEZ.

1) `karar.py --hedef d_best_test --k5-test-kilidi-acik` H01–H04 için K4'teki argümanlarla aynen (alt süreç) koşulur
   -> sonuclar/karar_H0x_K5test.json (+ Holm-F3, m = 4, test p'leriyle).
2) Betimsel (F5, karar yok): 20 rakip ölçünün ρ_val / ρ_test'i; H02 ablasyonları (i) [X‖A·X] ve (ii) D⁻¹A·X için
   karar.analiz() çekirdeğiyle ρ_test, Δρ_test, GA, p (ham).
3) Graf düzeyi Δ*_test özeti (seçim m* val'den dondurulmuş; §2.1).
Çıktı: sonuclar/k5_test_ozet.json, sonuclar/k5_test_tablo.csv.
Beyan: Δ*_test değerleri K3 replikasyonu ve K3.5'te görüldü -> kör test değil, "ikinci hedef" (plan §0, §11).
Hiçbir seçim/eşik/formül test sonrası değişmez (D1).
Kullanım (workspace kökü): env\.venv\Scripts\python.exe varyantlar\_analiz\k5_test_kilidi.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import karar as K  # noqa: E402

KARAR_PY_SHA = "74648289af284cba2948d9e6c5946add9894521f1e489b9f84511e2a5a7cfa7d"   # KILIT §B2 v3
KARTLAR = {   # K4'teki argümanlar (karar_H0x.json: olcu, butunluk_dosyasi, ebeveyn, ek_olcular)
    "H01": ["--ongorucu", r"sonuclar\ongorucu_H01.csv", "--olcu", "H01_dkr", "--butunluk", r"sonuclar\permutasyon_H01.json",
            "--ebeveyn", "train:h_kr"],
    "H02": ["--ongorucu", r"sonuclar\ongorucu_H02.csv", "--olcu", "H02_dkr", "--butunluk", r"sonuclar\permutasyon_H02.json",
            "--ebeveyn", "train:h_kr", "--ek-olcu", "H02_acc_phi,H02_acc_x"],
    "H03": ["--ongorucu", r"sonuclar\ongorucu_H03.csv", "--olcu", "H03", "--butunluk", r"sonuclar\permutasyon_H03.json",
            "--ebeveyn", "train:h_adj", "--ek-olcu", "H03_kalan_pay"],
    "H04": ["--ongorucu", r"sonuclar\ongorucu_H04.csv", "--olcu", "H04", "--butunluk", r"sonuclar\permutasyon_H04.json",
            "--ebeveyn", "train:h_node", "--ek-olcu", "H04_n_dugum,H04_hv_var,H04_ebeveyn_h_node"],
}
ALAN = ("n_graf", "rho", "rho_ga_alt", "rho_ga_ust", "rho_rakip", "r_xz", "delta_rho", "delta_rho_ga_alt", "delta_rho_ga_ust",
        "williams_t", "p_williams", "p_boot", "p_williams_holm_F3", "p_boot_holm_F3", "loo_mae", "loo_mae_rakip",
        "loo_mae_sabit", "loo_karar", "lofo_pozitif", "aile_saglam", "split_rho_ort", "split_saglam", "karar")


def main():
    t0 = time.time()
    var = [k for k in KARTLAR if (K.SON / f"karar_{k}_K5test.json").exists()]
    if var and len(var) < len(KARTLAR):
        sys.exit(f"TEST BİR KEZ (D1): kısmi _K5test dosyaları {var}; elle teşhis gerekir.")
    tekrar_okuma = len(var) == len(KARTLAR)     # karar.py test koşumu YAPILMAZ; yalnız mevcut çıktılar okunur
    if K.sha256(HERE / "karar.py") != KARAR_PY_SHA:
        sys.exit("karar.py sha256 KILIT §B2 v3 ile uyuşmuyor")
    kil = K.kilit_denetle(None)
    if kil["kilitli_dosya_sorun"]:
        sys.exit(f"KİLİT SORUNU: {kil['kilitli_dosya_sorun']}")
    acilis = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[K5] test kilidi açıldı {acilis}", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    log = {"tekrar_okuma": tekrar_okuma}
    for k, args in ({} if tekrar_okuma else KARTLAR).items():
        cmd = [sys.executable, str(HERE / "karar.py"), "--kart", k, *args, "--hedef", "d_best_test", "--k5-test-kilidi-acik"]
        r = subprocess.run(cmd, cwd=str(K.W), env=env, capture_output=True, text=True, encoding="utf-8")
        print(r.stdout, r.stderr, flush=True)
        log[k] = dict(rc=r.returncode, stdout=r.stdout.strip().splitlines()[-2:] if r.stdout else [])
        if r.returncode != 0:
            sys.exit(f"karar.py {k} rc={r.returncode}")

    # --- F3: val (K4) ve test (K5) yan yana
    f3 = {}
    for k in KARTLAR:
        dv = json.loads((K.SON / f"karar_{k}.json").read_text(encoding="utf-8"))
        dt = json.loads((K.SON / f"karar_{k}_K5test.json").read_text(encoding="utf-8"))
        f3[k] = dict(val={a: dv.get(a) for a in ALAN}, test={a: dt.get(a) for a in ALAN},
                     dogrulama=("val'de TUT, testte doğrulanmadı" if dv["karar"] == "TUT" and not (
                         dt["delta_rho"] > 0 and dt["p_boot_holm_F3"] < 0.05) else
                                ("val ve testte TUT" if dv["karar"] == "TUT" else "K4 ÖLDÜR (test yalnız tutarlılık)")))

    # --- rakipler: 20 ölçü × {val, test}
    G = pd.read_csv(K.HA / "delta_graf.csv").set_index("graf")
    Mtam, Mtr, _ = K.rakip_yukle(K.S_G_PLAN)
    gl = list(G.index)
    rak = {}
    for mod, M in (("tam", Mtam), ("train", Mtr)):
        for o in K.OLCULER:
            x = M[o].reindex(gl).values.astype(float)
            rak[f"{mod}:{o}"] = dict(n=int(np.isfinite(x).sum()), rho_val=K.spear(x, G.d_best_val.values),
                                    rho_test=K.spear(x, G.d_best_test.values))
    en_iyi_test = max(rak, key=lambda kk: -np.inf if not np.isfinite(rak[kk]["rho_test"]) else rak[kk]["rho_test"])

    # --- F5: H02 ablasyonları (betimsel)
    sg = K.S_G_PLAN
    abl = {}
    for ad, olcu in (("i_birlestirme", "H02abl_i_dkr"), ("ii_normalizasyon", "H02abl_ii_dkr")):
        xg, xs, _ = K.ongorucu_yukle(K.SON / "ongorucu_H02abl.csv", olcu, sg)
        r = {}
        for h in ("d_best_val", "d_best_test"):
            d = K.analiz(xg, xs, h)
            r[h] = {a: d.get(a) for a in ALAN if a in d}
            r[h]["vs_R_maks"] = {kk: d["vs_R_maks"][kk] for kk in ("delta_ga_alt", "delta_ga_ust", "p_boot")}
            r[h]["alt_kumeler"] = {kk: v["delta_rho"] for kk, v in d["alt_kumeler"].items()}
            r[h]["yalniz_accuracy_delta_rho"] = d["yalniz_accuracy"]["delta_rho"]
            r[h]["pearson"] = d["pearson_kendall"]["pearson"]["rho"]
            r[h]["kendall"] = d["pearson_kendall"]["kendall"]["rho"]
        abl[ad] = r

    # --- graf düzeyi Δ*_test
    gd = dict(n_graf=len(G), n_pozitif_test=int((G.d_best_test > 0).sum()), n_pozitif_val=int((G.d_best_val > 0).sum()),
              n_p_t_test_lt_005=int((G.p_dbest_test_t < 0.05).sum()),
              spearman_val_test=K.spear(G.d_best_val.values, G.d_best_test.values),
              pearson_val_test=float(np.corrcoef(G.d_best_val.values, G.d_best_test.values)[0, 1]),
              ort_val=float(G.d_best_val.mean()), ort_test=float(G.d_best_test.mean()),
              ort_val_eksi_test=float((G.d_best_val - G.d_best_test).mean()),
              negatif_test={g: float(G.loc[g, "d_best_test"]) for g in gl if G.loc[g, "d_best_test"] <= 0},
              graf={g: dict(val=float(G.loc[g, "d_best_val"]), test=float(G.loc[g, "d_best_test"]),
                            test_std=float(G.loc[g, "d_best_test_std"]), p_t=float(G.loc[g, "p_dbest_test_t"]),
                            m_star=G.loc[g, "gnn_secim"], metrik=G.loc[g, "metrik"]) for g in gl})

    out = dict(not_="K5 test kilidi (plan §11). Kör test DEĞİL: Δ*_test K3/K3.5'te görüldü (plan §0). Kararlar val'den.",
               acilis=acilis, karar_py_sha256=KARAR_PY_SHA, kilit=kil, karar_py_log=log, F3=f3,
               holm_F3_test={k: dict(p_williams=f3[k]["test"]["p_williams_holm_F3"], p_boot=f3[k]["test"]["p_boot_holm_F3"])
                             for k in f3},
               rakipler=rak, en_iyi_rakip_test=en_iyi_test, F5_ablasyon=abl, graf_duzeyi=gd,
               sha256_delta_graf=K.sha256(K.HA / "delta_graf.csv"), sure_sn=round(time.time() - t0, 1))
    (K.SON / "k5_test_ozet.json").write_text(json.dumps(K.f(out), ensure_ascii=False, indent=1), encoding="utf-8")
    rows = []
    for k, v in f3.items():
        rows.append(dict(olcu=k, aile="F3", rho_val=v["val"]["rho"], rho_test=v["test"]["rho"], drho_val=v["val"]["delta_rho"],
                         drho_test=v["test"]["delta_rho"], drho_test_ga_alt=v["test"]["delta_rho_ga_alt"],
                         drho_test_ga_ust=v["test"]["delta_rho_ga_ust"], p_w_test=v["test"]["p_williams"],
                         p_boot_test=v["test"]["p_boot"], holm_w_test=v["test"]["p_williams_holm_F3"],
                         holm_b_test=v["test"]["p_boot_holm_F3"], karar_K4=v["val"]["karar"]))
    for ad, v in abl.items():
        rows.append(dict(olcu=f"H02abl_{ad}", aile="F5", rho_val=v["d_best_val"]["rho"], rho_test=v["d_best_test"]["rho"],
                         drho_val=v["d_best_val"]["delta_rho"], drho_test=v["d_best_test"]["delta_rho"],
                         drho_test_ga_alt=v["d_best_test"]["delta_rho_ga_alt"], drho_test_ga_ust=v["d_best_test"]["delta_rho_ga_ust"],
                         p_w_test=v["d_best_test"]["p_williams"], p_boot_test=v["d_best_test"]["p_boot"], karar_K4="karar yok (F5)"))
    for kk, v in rak.items():
        rows.append(dict(olcu=kk, aile="R", rho_val=v["rho_val"], rho_test=v["rho_test"]))
    pd.DataFrame(rows).to_csv(K.SON / "k5_test_tablo.csv", index=False)
    print(json.dumps(K.f(dict(F3={k: (v["test"]["rho"], v["test"]["delta_rho"], v["test"]["p_williams_holm_F3"],
                                       v["test"]["p_boot_holm_F3"]) for k, v in f3.items()},
                              abl={k: (v["d_best_test"]["rho"], v["d_best_test"]["delta_rho"], v["d_best_test"]["delta_rho_ga_alt"],
                                       v["d_best_test"]["delta_rho_ga_ust"]) for k, v in abl.items()},
                              rakip_test=rak["train:h_kr"], en_iyi_test=en_iyi_test, gd={k: gd[k] for k in list(gd)[:9]})),
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
