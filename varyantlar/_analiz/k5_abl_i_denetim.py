#!/usr/bin/env python
r"""K5 — H02 ablasyonu (i) φ = [X ‖ A·X] için ŞÜPHECİ denetim (plan §6.3-3 İNCELE tetikleyicisinin ruhu: |ρ_val| = 0.863 ≥ 0.80).
F5 BETİMSEL. Karar üretmez; yeni öngörücü formülü yok. Hedef Δ*_val (K4 hedefi); test sütunu yalnız k5_test_ozet.json'dan okunur.

(a) Vekil/karıştırıcı: etiketsiz graf istatistikleri (derece dağılımı, n, C, metrik türü, öznitelik boyutu/yoğunluğu,
    komşu-blok ağırlığı w_A = ‖(A·X)_v‖² / (‖x_v‖² + ‖(A·X)_v‖²), w_D aynısı D⁻¹A·X ile) ile Spearman ve kısmi Spearman.
(b) Aile-dışarıda-bırak (8), tek-graf-dışarıda-bırak (19), iki-graf-dışarıda-bırak (171) ρ / Δρ dağılımı.
(c) Çatallanan yollar: K4'te Δ*_val'e karşı puanlanan aday sayısı; genişletilmiş Holm/Bonferroni; merkezlenmiş max-|T|
    bootstrap (aynı indeks matrisi, B = 5000, seed 20261019) ile seçim-düzeltmeli p ve eşzamanlı GA.
(d) Mekanizma: (i), H01 (A·X), H02 ([X‖D⁻¹A·X]) arasındaki ilişkinin w_A / w_D ile açıklanıp açıklanmadığı.
(e) Protokol duyarlılığı: H05 (Planetoid strat602020) hedef tablosunda (i)'nin ρ / Δρ'sı (k5_abl_i_h05.py çıktısı varsa).
Çıktı: sonuclar/k5_abl_i_denetim.json, sonuclar/k5_graf_istatistik.csv (önbellek; yalnız X, A — etiket okunmaz).
Kullanım: env\.venv\Scripts\python.exe varyantlar\_analiz\k5_abl_i_denetim.py
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import karar as K  # noqa: E402

W = K.W
SON = K.SON
SEED, B = K.SEED, K.B


def h02_modul():
    spec = importlib.util.spec_from_file_location("h02_hesapla", W / "varyantlar" / "H02-ego-ayrik-cpm" / "hesapla.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def satir_norm(M):
    if sp.issparse(M):
        return np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
    M = np.asarray(M, dtype=np.float64)
    return np.sqrt((M * M).sum(1))


def graf_istatistik(graflar) -> pd.DataFrame:
    """Etiketsiz: X ve A (H02.hazirla ile aynı girdi; split 0 yalnız yükleme için, maske kullanılmaz)."""
    p = SON / "k5_graf_istatistik.csv"
    if p.exists():
        return pd.read_csv(p).set_index("graf")
    H02 = h02_modul()
    rows = []
    for g in graflar:
        t0 = time.time()
        X, A, _y, _known, C = H02.hazirla(g, 0)
        del _y, _known
        deg = np.asarray(A.sum(1)).ravel()
        DA = H02.ortalama_komsu(A)
        AX, DX = A @ X, DA @ X
        nx, na, nd = satir_norm(X), satir_norm(AX), satir_norm(DX)
        with np.errstate(all="ignore"):
            wA = na ** 2 / (nx ** 2 + na ** 2)
            wD = nd ** 2 / (nx ** 2 + nd ** 2)
        Xd = X.data if sp.issparse(X) else np.asarray(X).ravel()
        yog = (X.nnz / (X.shape[0] * X.shape[1])) if sp.issparse(X) else float((np.asarray(X) != 0).mean())
        rows.append(dict(graf=g, n=X.shape[0], m=int(A.nnz // 2), d_ort=float(deg.mean()), d_medyan=float(np.median(deg)),
                         d_cv=float(deg.std() / deg.mean()), d_maks=float(deg.max()), izole_oran=float((deg == 0).mean()),
                         oz_boyut=X.shape[1], oz_yogunluk=float(yog), oz_ikili=bool(np.isin(np.unique(Xd[:100000]), [0, 1]).all()),
                         x_norm_medyan=float(np.median(nx)), wA_medyan=float(np.nanmedian(wA)), wA_ort=float(np.nanmean(wA)),
                         wD_medyan=float(np.nanmedian(wD)), wD_ort=float(np.nanmean(wD)),
                         oran_AX_X_medyan=float(np.nanmedian(na / np.where(nx > 0, nx, np.nan))),
                         oran_DX_X_medyan=float(np.nanmedian(nd / np.where(nx > 0, nx, np.nan))), C=C,
                         sure_sn=round(time.time() - t0, 1)))
        print(f"[k5-denetim] istatistik {g}: d_ort={rows[-1]['d_ort']:.1f} wA={rows[-1]['wA_medyan']:.3f} "
              f"wD={rows[-1]['wD_medyan']:.3f} ({rows[-1]['sure_sn']} s)", flush=True)
        del X, A, AX, DX, DA
    D = pd.DataFrame(rows).set_index("graf")
    D.reset_index().to_csv(p, index=False)
    return D


def rk(v):
    return stats.rankdata(v)


def kismi(x, y, Z) -> float:
    """Kısmi Spearman: sıraların Z sıralarına (sabit dahil) göre artıkları arasında Pearson."""
    Zr = np.column_stack([np.ones(len(x))] + [rk(z) for z in Z])
    rx = rk(x) - Zr @ np.linalg.lstsq(Zr, rk(x), rcond=None)[0]
    ry = rk(y) - Zr @ np.linalg.lstsq(Zr, rk(y), rcond=None)[0]
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def kismi_boot(x, y, Z, idx):
    v = []
    for ii in idx:
        zs = [z[ii] for z in Z]
        if np.ptp(x[ii]) == 0 or np.ptp(y[ii]) == 0 or any(np.ptp(z) == 0 for z in zs):
            continue
        r = kismi(x[ii], y[ii], zs)
        if np.isfinite(r):
            v.append(r)
    v = np.array(v)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), len(v)


def ong(dosya, olcu):
    O = pd.read_csv(SON / dosya, dtype={"split": str})
    return O[(O.olcu == olcu) & (O.split == "ort")].set_index("graf").deger.astype(float)


def main():
    t0 = time.time()
    kil = K.kilit_denetle(SON / "ongorucu_H02abl.csv")
    if kil["kilitli_dosya_sorun"]:
        sys.exit(f"KİLİT SORUNU: {kil['kilitli_dosya_sorun']}")
    G = pd.read_csv(K.HA / "delta_graf.csv").set_index("graf")
    gl = list(G.index)
    n = len(gl)
    y = G.d_best_val.values.astype(float)
    _, Mtr, _ = K.rakip_yukle(K.S_G_PLAN)
    z = Mtr["h_kr"].reindex(gl).values.astype(float)
    X = {"i": ong("ongorucu_H02abl.csv", "H02abl_i_dkr"), "ii": ong("ongorucu_H02abl.csv", "H02abl_ii_dkr"),
         "H01": ong("ongorucu_H01.csv", "H01_dkr"), "H02": ong("ongorucu_H02.csv", "H02_dkr"),
         "H03": ong("ongorucu_H03.csv", "H03"), "H04": ong("ongorucu_H04.csv", "H04"),
         "H02_acc_x": ong("ongorucu_H02.csv", "H02_acc_x")}
    X = {k: v.reindex(gl).values.astype(float) for k, v in X.items()}
    xi = X["i"]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(B, n))
    out = {"not": "F5 betimsel şüpheci denetim; karar yok. Hedef Δ*_val.", "sha256_ongorucu_H02abl": kil["sha256_ongorucu"]}

    # ------------------------------------------------------------------ (a) vekil / karıştırıcı
    S = graf_istatistik(gl).reindex(gl)
    kar = {
        "log10_n": np.log10(S.n.values), "d_ort": S.d_ort.values, "d_medyan": S.d_medyan.values, "d_cv": S.d_cv.values,
        "log10_d_maks": np.log10(S.d_maks.values), "izole_oran": S.izole_oran.values, "C": S.C.values.astype(float),
        "auc_mi": (G.metrik.values == "roc_auc").astype(float) if "roc_auc" in set(G.metrik) else (G.metrik.values != "accuracy").astype(float),
        "log10_oz_boyut": np.log10(S.oz_boyut.values.astype(float)), "oz_yogunluk": S.oz_yogunluk.values,
        "wA_medyan": S.wA_medyan.values, "wD_medyan": S.wD_medyan.values,
        "log_oran_AX_X": np.log10(S.oran_AX_X_medyan.values), "etiket_orani": G.etiket_orani.values.astype(float),
        "resnet_val_norm(TANI; hedef-modeli skoru)": G.resnet_val_norm.values.astype(float),
    }
    a_tab = {}
    for ad, c in kar.items():
        a_tab[ad] = dict(rho_c_hedef=K.spear(c, y), rho_c_i=K.spear(c, xi), rho_c_H02=K.spear(c, X["H02"]),
                         rho_c_rakip=K.spear(c, z), kismi_i=kismi(xi, y, [c]), kismi_rakip=kismi(z, y, [c]),
                         kismi_H02=kismi(X["H02"], y, [c]))
        a_tab[ad]["kismi_delta"] = a_tab[ad]["kismi_i"] - a_tab[ad]["kismi_rakip"]
    # en güçlü tek karıştırıcılar için bootstrap GA
    for ad in sorted(a_tab, key=lambda k: -abs(a_tab[k]["rho_c_i"]))[:4]:
        lo, hi, nb = kismi_boot(xi, y, [kar[ad]], idx)
        a_tab[ad].update(kismi_i_ga=[lo, hi], kismi_i_boot_gecerli=nb)
    coklu = {
        "log10_n+d_ort+C+auc_mi": ["log10_n", "d_ort", "C", "auc_mi"],
        "wA_medyan+log10_n": ["wA_medyan", "log10_n"],
        "d_ort+d_cv+log10_d_maks": ["d_ort", "d_cv", "log10_d_maks"],
        "log10_oz_boyut+oz_yogunluk+auc_mi": ["log10_oz_boyut", "oz_yogunluk", "auc_mi"],
    }
    a_coklu = {}
    for ad, cs in coklu.items():
        Z = [kar[c] for c in cs]
        lo, hi, nb = kismi_boot(xi, y, Z, idx)
        a_coklu[ad] = dict(kismi_i=kismi(xi, y, Z), kismi_i_ga=[lo, hi], kismi_rakip=kismi(z, y, Z), kismi_H02=kismi(X["H02"], y, Z))
    maks_vekil = max(a_tab, key=lambda k: abs(a_tab[k]["rho_c_hedef"]) if "TANI" not in k else -1)
    out["a_vekil"] = dict(tekli=a_tab, coklu=a_coklu, en_guclu_etiketsiz_vekil=dict(ad=maks_vekil, **a_tab[maks_vekil]),
                          graf_istatistik=S.reset_index().to_dict(orient="records"))

    # ------------------------------------------------------------------ (b) dışarıda bırakma
    def dag(v):
        v = np.array([u for u in v if np.isfinite(u)])
        return dict(n=len(v), min=float(v.min()), q05=float(np.percentile(v, 5)), medyan=float(np.median(v)),
                    maks=float(v.max()), pozitif=int((v > 0).sum()))
    b = {}
    for ad, x in (("i", xi), ("H02", X["H02"]), ("rakip", z)):
        lofo = {a: K.spear(x[[K.AILE[g] != a for g in gl]], y[[K.AILE[g] != a for g in gl]]) for a in sorted(set(K.AILE.values()))}
        logo = {g: K.spear(np.delete(x, j), np.delete(y, j)) for j, g in enumerate(gl)}
        l2o = [K.spear(np.delete(x, list(c)), np.delete(y, list(c))) for c in itertools.combinations(range(n), 2)]
        b[ad] = dict(lofo=lofo, lofo_dag=dag(lofo.values()), logo=logo, logo_dag=dag(logo.values()), l2o_dag=dag(l2o))
    for ad in ("i", "H02"):
        x = X[ad]
        dl = {a: b[ad]["lofo"][a] - b["rakip"]["lofo"][a] for a in b[ad]["lofo"]}
        dg = {g: b[ad]["logo"][g] - b["rakip"]["logo"][g] for g in gl}
        d2 = []
        for c in itertools.combinations(range(n), 2):
            xx, yy, zz = np.delete(x, list(c)), np.delete(y, list(c)), np.delete(z, list(c))
            d2.append(K.spear(xx, yy) - abs(K.spear(zz, yy)))
        b[ad].update(lofo_delta=dl, lofo_delta_dag=dag(dl.values()), logo_delta=dg, logo_delta_dag=dag(dg.values()),
                     l2o_delta_dag=dag(d2), en_etkili_graf_rho=min(b[ad]["logo"], key=b[ad]["logo"].get))
    out["b_disarida_birakma"] = b

    # ------------------------------------------------------------------ (c) çatallanan yollar
    aday6 = ["H01", "H02", "H03", "H04", "i", "ii"]
    ryb = K._rank_rows(y[idx])
    rzb = K._pearson_rows(K._rank_rows(z[idx]), ryb)
    obs, bt = {}, {}
    for k in aday6:
        obs[k] = K.spear(X[k], y) - abs(K.spear(z, y))
        bt[k] = K._pearson_rows(K._rank_rows(X[k][idx]), ryb) - rzb
    M = np.vstack([bt[k] for k in aday6])
    ok = np.isfinite(M).all(0)
    T = np.max(np.abs(M[:, ok] - np.array([obs[k] for k in aday6])[:, None]), axis=0)
    q95 = float(np.percentile(T, 95))
    maxT = {k: dict(delta_rho=obs[k], p_maxT=float((1 + (T >= abs(obs[k])).sum()) / (1 + ok.sum())),
                    eszamanli_ga=[obs[k] - q95, obs[k] + q95]) for k in aday6}
    ham = {}
    for k in ("H01", "H02", "H03", "H04"):
        d = json.loads((SON / f"karar_{k}.json").read_text(encoding="utf-8"))
        ham[k] = (d["p_williams"], d["p_boot"])
    A2 = json.loads((SON / "ablasyon_H02.json").read_text(encoding="utf-8"))
    ham["i"] = (A2["i_birlestirme"]["p_williams"], A2["i_birlestirme"]["p_boot"])
    ham["ii"] = (A2["ii_normalizasyon"]["p_williams"], A2["ii_normalizasyon"]["p_boot"])
    holm6_w = K.holm({k: v[0] for k, v in ham.items()})
    holm6_b = K.holm({k: v[1] for k, v in ham.items()})
    # K4'te Δ*_val'e karşı ρ'su hesaplanan bütün aday nicelikler (karar JSON'ları + ablasyon)
    sayim = ["H01_dkr", "H02_dkr", "H03", "H04", "H02abl_i_dkr", "H02abl_ii_dkr"]
    for k in ("H01", "H02", "H03", "H04"):
        d = json.loads((SON / f"karar_{k}.json").read_text(encoding="utf-8"))
        sayim += list((d.get("ek_olcular") or {}).keys())
    m_genis = len(sayim)
    out["c_catallanma"] = dict(
        on_kayit_durumu="(i) ve (ii) formülleri H02 kartının 'Ablasyon planı' satırında H02 değerleri hesaplanmadan ÖNCE "
                        "yazıldı (KILIT §A H02.md sha e6cb742f…, 15:19:39; §A2 ön-kayıt bölümü a56f1f2d…). Formül serbest "
                        "parametresiz; seçim ve 'öne çıkarma' kararı ise H02 sonucu görüldükten sonra.",
        tur1_sonrasi_denenen_varyant=["H02abl_i ([X‖A·X])", "H02abl_ii (D⁻¹A·X)"],
        tur1_sonrasi_yeni_F3=["H04 (ön-kayıtlı, Tur 1'den önce yazıldı)"],
        dstar_val_karsi_puanlanan_aday_nicelik=sayim, m_genis=m_genis,
        ham_p={k: dict(p_williams=v[0], p_boot=v[1]) for k, v in ham.items()},
        holm_m6=dict(p_williams=holm6_w, p_boot=holm6_b),
        bonferroni_i=dict(m6_williams=min(1, 6 * ham["i"][0]), m6_boot=min(1, 6 * ham["i"][1]),
                          m_genis_williams=min(1, m_genis * ham["i"][0]), m_genis_boot=min(1, m_genis * ham["i"][1])),
        maxT_merkezli_bootstrap=dict(aday=aday6, B_gecerli=int(ok.sum()), q95=q95, sonuc=maxT))

    # ------------------------------------------------------------------ (d) mekanizma
    wA, wD = kar["wA_medyan"], kar["wD_medyan"]
    out["d_mekanizma"] = dict(
        rho_i_H01=K.spear(xi, X["H01"]), rho_i_H02=K.spear(xi, X["H02"]), rho_i_ii=K.spear(xi, X["ii"]),
        rho_i_acc_x=K.spear(xi, X["H02_acc_x"]), rho_H02_acc_x=K.spear(X["H02"], X["H02_acc_x"]),
        rho_wA_absfark_i_H01=K.spear(wA, np.abs(xi - X["H01"])), rho_wA_absfark_i_0=K.spear(wA, np.abs(xi)),
        rho_wD_absfark_H02_0=K.spear(wD, np.abs(X["H02"])), wA_medyan_ozet=dag(wA), wD_medyan_ozet=dag(wD),
        wA_gt_wD_graf=int((wA > wD).sum()),
        rho_fark_i_H02_vs={c: K.spear(xi - X["H02"], kar[c]) for c in ("d_ort", "wA_medyan", "wD_medyan", "log10_oz_boyut",
                                                                         "oz_yogunluk", "log10_n")},
        rho_fark_i_H02_vs_H01=K.spear(xi - X["H02"], X["H01"]),
        kismi_i_hedef_given_H02=kismi(xi, y, [X["H02"]]), kismi_i_hedef_given_H01=kismi(xi, y, [X["H01"]]),
        kismi_i_hedef_given_rakip=kismi(xi, y, [z]), kismi_H02_hedef_given_i=kismi(X["H02"], y, [xi]),
        graf=pd.DataFrame({"d_best_val": y, "i": xi, "H02": X["H02"], "ii": X["ii"], "H01": X["H01"], "rakip_h_kr": z,
                           "wA": wA, "wD": wD, "d_ort": kar["d_ort"], "aile": [K.AILE[g] for g in gl]}, index=gl)
        .round(4).reset_index().rename(columns={"index": "graf"}).to_dict(orient="records"),
        sira=dict(zip(gl, zip(rk(y).tolist(), rk(xi).tolist(), rk(X["H02"]).tolist(), rk(z).tolist()))))

    # ------------------------------------------------------------------ (e) H05 protokolü
    p5 = SON / "ongorucu_H02abl_H05.csv"
    if p5.exists():
        Gh = pd.read_csv(SON / "delta_graf_H05.csv").set_index("graf").reindex(gl)
        y1 = Gh.d_best_val.values.astype(float)
        T5 = pd.read_csv(SON / "olculer_train_H05.csv")
        M5 = T5.pivot_table(index="graf", columns="olcu", values="deger", aggfunc="mean")
        z1 = z.copy()
        F5 = pd.read_csv(p5, dtype={"split": str})
        F5 = F5[F5.split == "ort"].pivot(index="graf", columns="olcu", values="deger")
        e = {}
        for ad, o in (("i", "H02abl_i_dkr"), ("ii", "H02abl_ii_dkr")):
            x1 = X[ad].copy()
            for j, g in enumerate(gl):
                if g in F5.index:
                    x1[j] = F5.loc[g, o]
                    z1[j] = M5.loc[g, "h_kr"]
            e[ad] = dict(rho_K4=K.spear(X[ad], y), rho_H05=K.spear(x1, y1), rho_rakip_H05=K.spear(z1, y1),
                         delta_rho_K4=K.spear(X[ad], y) - abs(K.spear(z, y)), delta_rho_H05=K.spear(x1, y1) - abs(K.spear(z1, y1)),
                         planetoid={g: dict(K4=float(X[ad][gl.index(g)]), H05=float(F5.loc[g, o])) for g in F5.index})
        out["e_H05_protokol"] = e
    else:
        out["e_H05_protokol"] = "ongorucu_H02abl_H05.csv yok"

    # ------------------------------------------------------------------ test (yalnız okuma)
    kt = SON / "k5_test_ozet.json"
    if kt.exists():
        T5j = json.loads(kt.read_text(encoding="utf-8"))
        out["test_okuma"] = {k: {kk: T5j["F5_ablasyon"]["i_birlestirme"]["d_best_test"].get(kk)
                                 for kk in ("rho", "rho_ga_alt", "rho_ga_ust", "delta_rho", "delta_rho_ga_alt", "delta_rho_ga_ust",
                                            "p_williams", "p_boot", "aile_saglam", "split_saglam")} for k in ("i",)}
    out["sure_sn"] = round(time.time() - t0, 1)
    out["zaman"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (SON / "k5_abl_i_denetim.json").write_text(json.dumps(K.f(out), ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(K.f({k: out[k] for k in ("c_catallanma",)}), ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
