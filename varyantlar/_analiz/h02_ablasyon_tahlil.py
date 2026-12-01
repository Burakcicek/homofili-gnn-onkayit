#!/usr/bin/env python
r"""H02 ablasyonları (i)–(ii) — BETİMSEL (F5) özet. karar.py'nin `analiz()` çekirdeği AYNEN kullanılır (aynı hedef,
aynı rakip, aynı bootstrap matrisi); ama karar/Holm üretilmez, karar_*.json'a dokunulmaz.
Çıktı: sonuclar/ablasyon_H02.json.  Kullanım: env\.venv\Scripts\python.exe varyantlar\_analiz\h02_ablasyon_tahlil.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import karar as K  # noqa: E402

ALAN = ("n_graf", "rho", "rho_ga_alt", "rho_ga_ust", "rho_rakip", "r_xz", "delta_rho", "delta_rho_ga_alt", "delta_rho_ga_ust",
        "p_williams", "p_boot", "loo_mae", "loo_mae_rakip", "loo_karar", "lofo_pozitif", "aile_saglam", "split_rho_ort",
        "split_saglam")


def main():
    kil = K.kilit_denetle(K.SON / "ongorucu_H02abl.csv")
    if kil["kilitli_dosya_sorun"]:
        sys.exit(f"KİLİT SORUNU: {kil['kilitli_dosya_sorun']}")
    sg = K.hedef_yukle("d_best_val")[2]
    out = {"not": "F5 betimsel; karar/Holm yok (kart H02 Ablasyon planı, ÖLDÜR sonrası (i)–(ii))",
           "sha256_ongorucu": kil["sha256_ongorucu"], "zaman": time.strftime("%Y-%m-%d %H:%M:%S")}
    h02g, _, _ = K.ongorucu_yukle(K.SON / "ongorucu_H02.csv", "H02_dkr", sg)
    for ad, olcu in (("H02", None), ("i_birlestirme", "H02abl_i_dkr"), ("ii_normalizasyon", "H02abl_ii_dkr")):
        if olcu is None:
            xg, xs = h02g, None
            d = json.loads((K.SON / "karar_H02.json").read_text(encoding="utf-8"))
        else:
            xg, xs, _ = K.ongorucu_yukle(K.SON / "ongorucu_H02abl.csv", olcu, sg)
            d = K.analiz(xg, xs, "d_best_val")
            d["r_x_H02"] = K.spear(xg.reindex(h02g.index).values, h02g.values)
        out[ad] = {k: d.get(k) for k in (*ALAN, "r_x_H02")}
        out[ad]["alt_kumeler"] = {k: v["delta_rho"] for k, v in d["alt_kumeler"].items()} if "alt_kumeler" in d else None
    (K.SON / "ablasyon_H02.json").write_text(json.dumps(K.f(out), ensure_ascii=False, indent=1), encoding="utf-8")
    for ad in ("H02", "i_birlestirme", "ii_normalizasyon"):
        v = out[ad]
        print(f"{ad:18s} ρ={v['rho']:.3f} [{v['rho_ga_alt']:.3f},{v['rho_ga_ust']:.3f}] Δρ={v['delta_rho']:+.3f} "
              f"[{v['delta_rho_ga_alt']:+.3f},{v['delta_rho_ga_ust']:+.3f}] LOO={v['loo_mae']:.2f} aile={v['aile_saglam']} "
              f"split={v['split_saglam']} r(H02)={v.get('r_x_H02')}")


if __name__ == "__main__":
    main()
