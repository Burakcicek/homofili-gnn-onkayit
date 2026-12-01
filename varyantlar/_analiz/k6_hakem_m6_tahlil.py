#!/usr/bin/env python
r"""K6 hakem revizyonu (tur 1) — M6 beklenti-ihlali adayı tahlili (Aile-K BETİMSEL; karar üretmez).

Girdi: sonuclar/k6_hakem/m6_ongorucu.csv, m6_varyant_split.csv, m6_sayac.json (k6_hakem_m6_varyant.py çıktısı).
Her harita varyantı için ρ_val (ve ikinci hedef ρ_test) karar.py `analiz()` ile AYNEN hesaplanır (aynı hedef, aynı rakip
train h_KR, aynı bootstrap matrisi). Ek: yeniden üretim denetimi (orijinal CSV'lerle fark), sayaçlar (sıfır satır, EPS-etkin
tekrar), türetim özdeşlik denetimleri (D⁻¹A·X ≡ A·X + d-ağırlıklı etiket; [X‖D⁻¹A·X] ≡ [d·X‖A·X] + d-ağırlıklı etiket),
açısal yayılım mekanizması (ego bloğunun çiftler arası 1 − cos'a katkısı) ile (i) − H01 farkının graf düzeyi ilişkisi.
Çıktı: sonuclar/k6_hakem/m6_tahlil.json, m6_rho_tablo.csv, m6_graf_tablo.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import karar as K  # noqa: E402

OUT = K.SON / "k6_hakem"
IZOLELI = ("amazon-computers", "amazon-photo", "citeseer", "wikics")
ALAN = ("n_graf", "rho", "rho_ga_alt", "rho_ga_ust", "rho_rakip", "r_xz", "delta_rho", "delta_rho_ga_alt", "delta_rho_ga_ust",
        "p_williams", "p_boot", "loo_mae", "aile_saglam", "split_saglam")


def main():
    kil = K.kilit_denetle(None)
    assert not kil["kilitli_dosya_sorun"], kil
    O = pd.read_csv(OUT / "m6_ongorucu.csv", dtype={"split": str})
    S = pd.read_csv(OUT / "m6_varyant_split.csv")
    say = json.loads((OUT / "m6_sayac.json").read_text(encoding="utf-8"))
    G = pd.read_csv(K.HA / "delta_graf.csv").set_index("graf")
    gl = list(G.index)
    sg = K.hedef_yukle("d_best_val")[2]

    # izolesiz kolu: izole düğümü olmayan graflarda aday küme aynı -> tam koldaki değer kullanılır
    ek = []
    for o in ("X", "AX", "ego_A", "DA", "ego_DA"):
        if o == "X":
            continue
        tam = O[O.olcu == o]
        iz = O[O.olcu == f"izolesiz_{o}"]
        birlesik = pd.concat([tam[~tam.graf.isin(IZOLELI)], iz[iz.graf.isin(IZOLELI)]]).assign(olcu=f"izolesizB_{o}")
        ek.append(birlesik)
    O = pd.concat([O, *ek])
    tmp = OUT / "_m6_ongorucu_birlesik.csv"
    O.to_csv(tmp, index=False)

    # 1) yeniden üretim denetimi
    def orj(dosya, olcu):
        R = pd.read_csv(K.SON / dosya, dtype={"split": str})
        R = R[(R.olcu == olcu) & (R.split != "ort")]
        return R.assign(split=R.split.astype(int)).set_index(["graf", "split"]).deger.astype(float)
    dog = {}
    for ad, (dosya, olcu) in {"AX": ("ongorucu_H01.csv", "H01_dkr"), "ego_A": ("ongorucu_H02abl.csv", "H02abl_i_dkr"),
                              "DA": ("ongorucu_H02abl.csv", "H02abl_ii_dkr"), "ego_DA": ("ongorucu_H02.csv", "H02_dkr")}.items():
        a = S[S.olcu == ad].set_index(["graf", "split"]).dkr
        b = orj(dosya, olcu).reindex(a.index)
        dog[ad] = dict(n=int(b.notna().sum()), maks_mutlak_fark_puan=float((a - b).abs().max()),
                       bit_bit_ayni=int(((a - b).abs() == 0).sum()), kaynak=f"{dosya}:{olcu}")
    # 2) ρ tablosu (karar.analiz)
    var = sorted(O.olcu.unique())
    rho_tab, ham = [], {}
    for o in var:
        for hedef in ("d_best_val", "d_best_test"):
            xg, xs, tut = K.ongorucu_yukle(tmp, o, sg)
            d = K.analiz(xg, xs, hedef)
            r = {k: d.get(k) for k in ALAN}
            r.update(olcu=o, hedef=hedef, ort_tutarsiz=len(tut))
            rho_tab.append(r)
            if hedef == "d_best_val":
                ham[o] = xg.reindex(gl).values.astype(float)
        print(f"{o:24s} ρ_val={rho_tab[-2]['rho']:.3f} Δρ={rho_tab[-2]['delta_rho']:+.3f} ρ_test={rho_tab[-1]['rho']:.3f}", flush=True)
    RT = pd.DataFrame(rho_tab)
    RT.to_csv(OUT / "m6_rho_tablo.csv", index=False)
    tmp.unlink()

    # 3) sayaçlar ve graf düzeyi tablo
    y = G.d_best_val.values.astype(float)
    gt = []
    for g in gl:
        gd = say[g].get("graf_duzeyi", {})
        sp_ = [v for k, v in say[g].items() if k.startswith("tam_s")]
        def ort(f):
            v = [f(s) for s in sp_]
            v = [u for u in v if u is not None and np.isfinite(u)]
            return float(np.mean(v)) if v else float("nan")
        gt.append(dict(graf=g, aile=K.AILE[g], n=gd.get("n"), izole=gd.get("izole"), X_sifir=gd.get("X_sifir"),
                       AX_sifir=gd.get("AX_sifir"), ikisi_sifir=gd.get("ikisi_sifir"), d_med=gd.get("d_med"),
                       **{f"wA_p{q}": gd.get("wA_yuzdelik", {}).get(str(q)) for q in (1, 5, 10, 25, 50)},
                       ornek_AX0_ort=ort(lambda s: s["sayac"]["AX0"]), ornek_X0_ort=ort(lambda s: s["sayac"]["X0"]),
                       ornek_ikisi0_ort=ort(lambda s: s["sayac"]["ikisi0"]),
                       eps_etkin_tekrar_toplam=int(sum(s["sayac"]["eps_etkin_tekrar"] for s in sp_)),
                       tekrar_toplam=100 * len(sp_),
                       uy_DA_AX=ort(lambda s: s["uyusmazlik"]["DA|AX"]), uy_DA_AXdw=ort(lambda s: s["uyusmazlik"]["DA|AX_dw"]),
                       uy_egoDA_dXAdw=ort(lambda s: s["uyusmazlik"]["ego_DA|dXA_dw"]), uy_egoA_AX=ort(lambda s: s["uyusmazlik"]["ego_A|AX"]),
                       uy_egoA_egoDA=ort(lambda s: s["uyusmazlik"]["ego_A|ego_DA"]),
                       aci_X=ort(lambda s: s["aci"]["X"]), aci_AX=ort(lambda s: s["aci"]["AX"]), aci_egoA=ort(lambda s: s["aci"]["ego_A"]),
                       aci_DA=ort(lambda s: s["aci"]["DA"]), aci_egoDA=ort(lambda s: s["aci"]["ego_DA"]),
                       aci_oran_egoA_AX=ort(lambda s: s["aci"]["ego_A_bolu_AX"]),
                       d_best_val=float(G.loc[g, "d_best_val"]),
                       **{f"x_{o}": float(ham[o][gl.index(g)]) for o in ("AX", "ego_A", "DA", "ego_DA", "AX_dw", "dXA_dw", "blok_birim",
                                                                           "AX_birim", "ego0_A")}))
    GT = pd.DataFrame(gt)
    GT["fark_i_H01"] = GT.x_ego_A - GT.x_AX
    GT.to_csv(OUT / "m6_graf_tablo.csv", index=False)
    mek = dict(
        rho_aci_oran__fark_i_H01=K.spear(GT.aci_oran_egoA_AX, GT.fark_i_H01),
        rho_aci_AX__fark_i_H01=K.spear(GT.aci_AX, GT.fark_i_H01),
        rho_aci_X_bolu_AX__fark_i_H01=K.spear(GT.aci_X / GT.aci_AX, GT.fark_i_H01),
        rho_wA_p50__fark_i_H01=K.spear(GT.wA_p50, GT.fark_i_H01),
        rho_aci_oran__hedef=K.spear(GT.aci_oran_egoA_AX, y),
        aci_oran_ozet=dict(min=float(GT.aci_oran_egoA_AX.min()), medyan=float(GT.aci_oran_egoA_AX.median()),
                           maks=float(GT.aci_oran_egoA_AX.max())),
        aci_AX_ozet=dict(min=float(GT.aci_AX.min()), medyan=float(GT.aci_AX.median()), maks=float(GT.aci_AX.max())),
        aci_X_ozet=dict(min=float(GT.aci_X.min()), medyan=float(GT.aci_X.median()), maks=float(GT.aci_X.max())),
        uy_ozet={c: dict(medyan=float(GT[c].median()), maks=float(GT[c].max())) for c in GT.columns if c.startswith("uy_")},
        ozdeslik_fark_puan=dict(
            AX_dw_vs_DA_maks=float(np.nanmax(np.abs(ham["AX_dw"] - ham["DA"]))),
            dXA_dw_vs_egoDA_maks=float(np.nanmax(np.abs(ham["dXA_dw"] - ham["ego_DA"]))),
            ego0A_vs_AX_maks=float(np.nanmax(np.abs(ham["ego0_A"] - ham["AX"]))),
            AX_birim_vs_AX_maks=float(np.nanmax(np.abs(ham["AX_birim"] - ham["AX"]))),
            DA_vs_AX_maks=float(np.nanmax(np.abs(ham["DA"] - ham["AX"])))),
        r_ozdeslik=dict(AX_dw__DA=K.spear(ham["AX_dw"], ham["DA"]), dXA_dw__egoDA=K.spear(ham["dXA_dw"], ham["ego_DA"]),
                        AX_birim__AX=K.spear(ham["AX_birim"], ham["AX"]), DA__AX=K.spear(ham["DA"], ham["AX"])))
    out = dict(not_="Aile-K betimsel; karar yok. ρ iki ondalıkla okunmalı (BLAS/pinv ±0.03).", yeniden_uretim=dog,
               rho={f"{r['olcu']}|{r['hedef']}": {k: r[k] for k in (*ALAN, "ort_tutarsiz")} for r in rho_tab},
               sayac_ozet=dict(izoleli_graf=list(IZOLELI), eps_etkin_tekrar=int(GT.eps_etkin_tekrar_toplam.sum()),
                               toplam_tekrar=int(GT.tekrar_toplam.sum()),
                               eps_etkin_graf=GT[GT.eps_etkin_tekrar_toplam > 0].graf.tolist(),
                               AX_sifir_satirli_graf=GT[GT.AX_sifir > 0][["graf", "AX_sifir", "n"]].to_dict(orient="records"),
                               X_sifir_satirli_graf=GT[GT.X_sifir > 0][["graf", "X_sifir", "n"]].to_dict(orient="records")),
               mekanizma=mek)
    (OUT / "m6_tahlil.json").write_text(json.dumps(K.f(out), ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(K.f(dict(yeniden_uretim=dog, sayac=out["sayac_ozet"], mek=mek)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
