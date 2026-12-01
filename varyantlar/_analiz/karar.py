#!/usr/bin/env python
r"""karar.py — ANALIZ-PLANI.md (ön-kayıt) §5–§8 karar alanlarını hesaplayan TEK betik (F3 kartları H01–H04).

Yeniden üretim (workspace kökünden):
    $env:PYTHONIOENCODING='utf-8'
    env\.venv\Scripts\python.exe varyantlar\_analiz\karar.py --duman            # §8-4: K3.5'i yeniden üret
    env\.venv\Scripts\python.exe varyantlar\_analiz\karar.py --kart H02 --ongorucu sonuclar\ongorucu_H02.csv \
        --olcu H02_dkr --butunluk sonuclar\permutasyon_H02.json

Girdi:
  hedef   sonuclar/hata-analizi/delta_graf.csv  (graf düzeyi; yalnız --hedef sütunu + aynı ekli ikincil hedefler okunur)
          sonuclar/hata-analizi/delta_split.csv (§7-c split düzeyi)
  rakip   sonuclar/olculer_train.csv (S_g ortalaması; en iyi rakip = train h_kr, §4), sonuclar/olculer_tam.csv
  öngörücü sonuclar/ongorucu_H<NN>.csv (graf,split,olcu,deger; graf düzeyi satır split=ort)
Kilit: öngörücü CSV'nin sha256'sı hipotezler/KILIT.md'de yoksa ve §A'daki kilitli dosyalardan biri değiştiyse DURUR.
Çıktı: sonuclar/karar_H<NN>.json (§6.5 alanları + duyarlılıklar); her koşumda Holm-F3 (m=4) bütün mevcut
karar dosyalarında yeniden hesaplanır (koşulmamış kart p=1, §6.2).
K4'te hedef yalnız val (d_best_val). --hedef d_best_test yalnız K5'te ve --k5-test-kilidi-acik ile.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

W = Path(__file__).resolve().parents[2]
SON = W / "sonuclar"
HA = SON / "hata-analizi"
HIP = W / "hipotezler"
sys.path.insert(0, str(W / "scripts"))
from hata_analizi import AILE, OLCULER, _kendall_rows, _pearson_rows, _rank_rows, loo_isotonik, loo_karar  # noqa: E402

SEED = 20261019
B = 5000
F3 = ["H01", "H02", "H03", "H04"]
ALPHA = 0.05
EN_IYI_RAKIP = ("train", "h_kr")          # §4, sabit
S_G_PLAN = {g: set(range(10)) if g in ("roman-empire", "minesweeper") else set(range(5)) for g in AILE}
UC_ALTKUME = ("webkb_haric", "planetoid_haric", "webkb+planetoid_haric")   # §7-a


# ----------------------------------------------------------------------------------------------- yardımcılar
def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def f(v):
    """JSON için sayı dönüştürücü (NaN -> None)."""
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, dict):
        return {str(k): f(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [f(x) for x in v]
    return v


def spear(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan")
    return float(stats.spearmanr(x[ok], y[ok]).statistic)


def kilit_denetle(ongorucu: Path | None) -> dict:
    """KILIT.md §A satırlarındaki dosyalar değişmemiş olmalı; öngörücünün sha256'sı KILIT.md'de olmalı."""
    k = (HIP / "KILIT.md").read_text(encoding="utf-8")
    sorun = []
    onk = dict(re.findall(r"^\| (hipotezler/H\d\d\.md)#on-kayit \| ([0-9a-f]{64}) \|", k, re.M))   # KILIT §A2
    for m in re.finditer(r"^\| ([^|#]+?)(?: \([^|]*\))? \| ([0-9a-f]{64}) \| \d+ \|", k, re.M):
        yol, h = m.group(1).strip(), m.group(2)
        p = W / yol
        if not p.exists():          # v3 (K4b Tur 2): silinmiş kilitli dosya = sorun (önceden sessizce atlanıyordu)
            sorun.append(f"SİLİNMİŞ: {yol}")
            continue
        if sha256(p) == h:
            continue
        if yol in onk:      # kart: Sonuç bölümü koşum sonrası doldurulur; ön-kayıt bölümü değişmemeli
            t = p.read_bytes().decode("utf-8")
            i = t.index("## Sonuç")
            on = t[: t.index("\n", i) + 1].encode("utf-8")
            if hashlib.sha256(on).hexdigest() == onk[yol]:
                continue
        sorun.append(f"DEĞİŞMİŞ: {yol}")
    out = {"kilitli_dosya_sorun": sorun}
    if ongorucu is not None:
        h = sha256(ongorucu)
        out["sha256_ongorucu"] = h
        if h not in k:
            sorun.append(f"öngörücü sha256 KILIT.md'de yok: {ongorucu.name} {h}")
    return out


def holm(p: dict) -> dict:
    """§6.2: p_(i) düzeltilmiş = max_{j<=i} min(1, (m-j+1) p_(j)); m = len(p)."""
    ks = sorted(p, key=lambda k: p[k])
    m = len(ks)
    out, run = {}, 0.0
    for j, k in enumerate(ks, start=1):
        run = max(run, min(1.0, (m - j + 1) * p[k]))
        out[k] = run
    return out


def williams_t2(r12, r13, r23, n):
    """§5.3 Williams T2 (Steiger 1980), çift yönlü, sd = n-3."""
    R = 1 - r12 ** 2 - r13 ** 2 - r23 ** 2 + 2 * r12 * r13 * r23
    rbar = (r12 + r13) / 2
    pay = (n - 1) * (1 + r23)
    payda = 2 * ((n - 1) / (n - 3)) * R + rbar ** 2 * (1 - r23) ** 3
    if not np.isfinite(payda) or payda <= 0:
        return float("nan"), float("nan")
    t = (r12 - r13) * np.sqrt(pay / payda)
    p = 2 * stats.t.sf(abs(t), df=n - 3)
    return float(t), float(p)


# ----------------------------------------------------------------------------------------------- veri
def hedef_yukle(hedef: str):
    suf = hedef.rsplit("_", 1)[-1]
    ikincil = [f"d_gcn_{suf}", f"d_sage_{suf}", f"dn_best_{suf}"]
    cols = ["graf", hedef, *[c for c in ikincil if c != hedef], "metrik", "aile"]
    G = pd.read_csv(HA / "delta_graf.csv", usecols=lambda c: c in cols).set_index("graf")
    Sx = pd.read_csv(HA / "delta_split.csv", usecols=lambda c: c in ("graf", "split", hedef))
    sg = Sx.groupby("graf").split.apply(lambda v: set(int(i) for i in v)).to_dict()
    assert sg == S_G_PLAN, f"S_g plan ile uyuşmuyor: {sg}"
    assert dict(G.aile) == AILE
    return G, Sx, sg, ikincil


def rakip_yukle(sg):
    T = pd.read_csv(SON / "olculer_tam.csv")
    Mtam = T.pivot(index="graf", columns="olcu", values="deger")
    Tr = pd.read_csv(SON / "olculer_train.csv")
    Tr = Tr[Tr.split.astype(str).str.isdigit()].copy()
    Tr["split"] = Tr.split.astype(int)
    Trs = Tr[[s in sg.get(g, set()) for g, s in zip(Tr.graf, Tr.split)]]
    Mtr = Trs.pivot_table(index="graf", columns="olcu", values="deger", aggfunc="mean")
    return Mtam, Mtr, Tr


def ongorucu_yukle(p: Path, olcu: str, sg):
    O = pd.read_csv(p, dtype={"split": str})
    O = O[O.olcu == olcu]
    graf = O[O.split == "ort"].set_index("graf").deger.astype(float)
    sp = O[O.split != "ort"].copy()
    sp["split"] = sp.split.astype(int)
    sp["deger"] = sp.deger.astype(float)
    # tutarlılık: ort satırı = S_g üzerinden NaN-dışı ortalama (§3.2)
    kontrol = sp[[s in sg.get(g, set()) for g, s in zip(sp.graf, sp.split)]].groupby("graf").deger.mean()
    fark = (graf - kontrol.reindex(graf.index)).abs()
    tutarsiz = fark[fark > 1e-9].to_dict()
    return graf, sp, tutarsiz


# ----------------------------------------------------------------------------------------------- çekirdek
def karsilastir(x, z, y, idx) -> dict:
    """Eşleştirilmiş: ρ(x,y), ρ(z,y), Δρ, bootstrap GA'lar, p_boot, Williams. x,z,y aynı G* üzerinde."""
    n = len(y)
    rho, rho_z, r_xz = spear(x, y), spear(z, y), spear(x, z)
    s = 1.0 if not np.isfinite(rho_z) or rho_z >= 0 else -1.0
    xb, zb, yb = x[idx], z[idx], y[idx]
    gecerli = (np.ptp(xb, 1) > 0) & (np.ptp(zb, 1) > 0) & (np.ptp(yb, 1) > 0)
    ryb = _rank_rows(yb)
    rx = _pearson_rows(_rank_rows(xb), ryb)
    rz = _pearson_rows(_rank_rows(zb), ryb)
    gecerli &= np.isfinite(rx) & np.isfinite(rz)
    d = rx[gecerli] - s * rz[gecerli]
    Bg = int(gecerli.sum())
    out = dict(n_graf=n, rho=rho, rho_rakip=rho_z, r_xz=r_xz,
               rho_ga_alt=np.percentile(rx[gecerli], 2.5), rho_ga_ust=np.percentile(rx[gecerli], 97.5),
               rho_rakip_ga_alt=np.percentile(rz[gecerli], 2.5), rho_rakip_ga_ust=np.percentile(rz[gecerli], 97.5),
               delta_rho=rho - abs(rho_z),
               delta_rho_ga_alt=np.percentile(d, 2.5), delta_rho_ga_ust=np.percentile(d, 97.5),
               p_boot=min(1.0, 2 * min(int((d <= 0).sum()), int((d >= 0).sum())) / Bg),
               boot_atlanan=B - Bg)
    t, p = williams_t2(rho, s * rho_z, s * r_xz, n)
    out.update(williams_t=t, p_williams=p)
    # yardımcı: dizi (R-maks karşılaştırması için)
    out["_rx"], out["_gecerli"] = rx, gecerli
    return out


def lofo_ve_altkume(x, z, y, graflar, alt):
    lofo = {}
    for a in sorted(set(AILE.values())):
        m = np.array([AILE[g] != a for g in graflar])
        r, rz = spear(x[m], y[m]), spear(z[m], y[m])
        lofo[a] = dict(n=int(m.sum()), rho=r, rho_rakip=rz, delta_rho=r - abs(rz))
    altk = {}
    for ad, gl in alt.items():
        m = np.array([g in set(gl) for g in graflar])
        r, rz = spear(x[m], y[m]), spear(z[m], y[m])
        altk[ad] = dict(n=int(m.sum()), rho=r, rho_rakip=rz, delta_rho=r - abs(rz))
    return lofo, altk


def aile_blok_bootstrap(x, z, y, graflar):
    aileler = sorted(set(AILE[g] for g in graflar))
    uyeler = {a: np.array([i for i, g in enumerate(graflar) if AILE[g] == a]) for a in aileler}
    rng = np.random.default_rng(SEED)
    ib = rng.integers(0, len(aileler), size=(B, len(aileler)))
    d = []
    for row in ib:
        ii = np.concatenate([uyeler[aileler[k]] for k in row])
        if np.ptp(x[ii]) == 0 or np.ptp(z[ii]) == 0 or np.ptp(y[ii]) == 0:
            continue
        d.append(stats.spearmanr(x[ii], y[ii]).statistic - stats.spearmanr(z[ii], y[ii]).statistic)
    d = np.array(d)
    return dict(ga_alt=np.percentile(d, 2.5), ga_ust=np.percentile(d, 97.5), gecerli=len(d),
                p_boot=min(1.0, 2 * min((d <= 0).sum(), (d >= 0).sum()) / len(d)))


def split_duzeyi(xsp: pd.DataFrame | None, Tr: pd.DataFrame, Sx: pd.DataFrame, hedef: str, rakip_olcu: str):
    if xsp is None:
        return None
    rows = {}
    for s in range(5):
        ys = Sx[Sx.split == s].set_index("graf")[hedef]
        xs = xsp[xsp.split == s].set_index("graf").deger
        zs = Tr[(Tr.split == s) & (Tr.olcu == rakip_olcu)].set_index("graf").deger
        df = pd.concat([xs.rename("x"), zs.rename("z"), ys.rename("y")], axis=1).dropna()
        r, rz = spear(df.x, df.y), spear(df.z, df.y)
        rows[s] = dict(n=len(df), rho=r, rho_rakip=rz, delta_rho=r - abs(rz))
    d = np.array([v["delta_rho"] for v in rows.values()])
    return dict(splitler=rows, split_rho_ort=float(np.nanmean([v["rho"] for v in rows.values()])),
                split_rho_rakip_ort=float(np.nanmean([v["rho_rakip"] for v in rows.values()])),
                split_delta_rho_ort=float(np.nanmean(d)), split_pozitif=int((d > 0).sum()),
                split_saglam=bool(np.nanmean(d) > 0 and (d > 0).sum() >= 4))


def ek_korelasyonlar(x, z, y, idx):
    """§7-f Pearson ve Kendall τ-b, eşleştirilmiş bootstrap Δ GA'sı."""
    out = {}
    for ad, fn, fr in (("pearson", lambda a, b: stats.pearsonr(a, b).statistic, _pearson_rows),
                       ("kendall", lambda a, b: stats.kendalltau(a, b).statistic, _kendall_rows)):
        rx, rz = fn(x, y), fn(z, y)
        bx, bz = fr(x[idx], y[idx]), fr(z[idx], y[idx])
        ok = np.isfinite(bx) & np.isfinite(bz)
        d = bx[ok] - np.sign(rz) * bz[ok]
        out[ad] = dict(rho=rx, rho_rakip=rz, delta=rx - abs(rz), delta_ga_alt=np.percentile(d, 2.5),
                       delta_ga_ust=np.percentile(d, 97.5))
    return out


# ----------------------------------------------------------------------------------------------- karar
def karar_ver(d: dict) -> tuple[str, str]:
    """§6.3 karar sırası."""
    if d.get("permutasyon_ok") is not True or d.get("kod_denetimi_ok") is not True:
        return "İNCELE", "§6.3-1 bütünlük: permütasyon testi / kod denetimi başarısız ya da yok"
    if d["n_graf"] < 17:
        return "YETERSİZ", f"§6.3-2 n_graf={d['n_graf']} < 17"
    if abs(d["rho"]) >= 0.80 or d["loo_karar"] == d["n_graf"]:
        return "İNCELE", f"§6.3-3 |rho|={abs(d['rho']):.3f} ≥ 0.80 veya loo_karar={d['loo_karar']}/{d['n_graf']}"
    neden = []
    if not d["delta_rho"] > 0:
        neden.append(f"delta_rho={d['delta_rho']:.4f} ≤ 0")
    if not (d.get("p_williams_holm_F3") is not None and d["p_williams_holm_F3"] < ALPHA):
        neden.append(f"p_williams_holm_F3={d.get('p_williams_holm_F3')} ≥ 0.05")
    if not (d.get("p_boot_holm_F3") is not None and d["p_boot_holm_F3"] < ALPHA):
        neden.append(f"p_boot_holm_F3={d.get('p_boot_holm_F3')} ≥ 0.05")
    if neden:
        return "ÖLDÜR", "§6.3-4 " + "; ".join(neden)
    nit = "kalibrasyon destekli" if d.get("loo_mae_destek") else "yalnız sıralama"
    guc = "ana iddia (aile+split sağlam)" if d.get("aile_saglam") and d.get("split_saglam") else "aile-bağımlı / kırılgan"
    return "TUT", f"§6.3-5 TUT — {nit}; {guc}"


def holm_guncelle(sonek: str = ""):
    """Bütün mevcut karar_H0x.json dosyalarında Holm-F3 (m=4; koşulmamış = 1) ve kararı yeniden yazar."""
    dosyalar = {k: SON / f"karar_{k}{sonek}.json" for k in F3}
    veri = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in dosyalar.items() if p.exists()}
    pw = {k: (veri[k]["p_williams"] if k in veri and veri[k].get("p_williams") is not None else 1.0) for k in F3}
    pb = {k: (veri[k]["p_boot"] if k in veri and veri[k].get("p_boot") is not None else 1.0) for k in F3}
    hw, hb = holm(pw), holm(pb)
    for k, d in veri.items():
        d["p_williams_holm_F3"], d["p_boot_holm_F3"] = hw[k], hb[k]
        d["holm_F3_girdi"] = {"p_williams": pw, "p_boot": pb, "kosulmamis_p1": [x for x in F3 if x not in veri]}
        d["karar"], d["karar_gerekce"] = karar_ver(d)
        dosyalar[k].write_text(json.dumps(f(d), ensure_ascii=False, indent=1), encoding="utf-8")
    return {k: (veri[k]["karar"], hw[k], hb[k]) for k in veri}


# ----------------------------------------------------------------------------------------------- ana
def analiz(x_graf: pd.Series, x_split: pd.DataFrame | None, hedef: str, ebeveyn: str | None = None,
           ek_olcular: dict | None = None) -> dict:
    G, Sx, sg, ikincil = hedef_yukle(hedef)
    Mtam, Mtr, Tr = rakip_yukle(sg)
    alt = json.loads((HA / "ozet.json").read_text(encoding="utf-8"))["alt_kumeler"]
    z_all = Mtr[EN_IYI_RAKIP[1]]
    df = pd.DataFrame({"x": x_graf.reindex(G.index), "z": z_all.reindex(G.index), "y": G[hedef]})
    gstar = [g for g in G.index if np.isfinite(df.loc[g]).all()]          # §5 G*, delta_graf sırası korunur
    x, z, y = (df.loc[gstar, c].values.astype(float) for c in ("x", "z", "y"))
    n = len(gstar)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(B, n))                                  # §5.2 (n=19 -> K3.5 ile aynı matris)
    d = karsilastir(x, z, y, idx)
    rx, gec = d.pop("_rx"), d.pop("_gecerli")
    d["graflar"] = gstar
    d["eksik_graflar"] = [g for g in G.index if g not in gstar]
    # §5.4 LOO-izotonik
    px, pz = loo_isotonik(x, y), loo_isotonik(z, y)
    sabit = np.array([np.delete(y, i).mean() for i in range(n)])
    d.update(loo_mae=np.mean(np.abs(y - px)), loo_mae_rakip=np.mean(np.abs(y - pz)), loo_mae_sabit=np.mean(np.abs(y - sabit)))
    d["loo_mae_destek"] = bool(d["loo_mae"] < d["loo_mae_rakip"])
    d["loo_artik"] = {g: dict(x=float(y[i] - px[i]), rakip=float(y[i] - pz[i])) for i, g in enumerate(gstar)}
    # §5.5 LOGO karar
    ypos = y > 0
    d.update(loo_karar=loo_karar(x, ypos), loo_karar_rakip=loo_karar(z, ypos),
             cogunluk_tabani=int(max(ypos.sum(), n - ypos.sum())), n_pozitif=int(ypos.sum()))
    # §7-a
    lofo, altk = lofo_ve_altkume(x, z, y, gstar, alt)
    d["lofo"] = lofo
    d["lofo_min_delta_rho"] = min(v["delta_rho"] for v in lofo.values())
    d["lofo_pozitif"] = int(sum(v["delta_rho"] > 0 for v in lofo.values()))
    d["alt_kumeler"] = altk
    d["aile_saglam"] = bool(all(altk[a]["delta_rho"] > 0 for a in UC_ALTKUME) and d["lofo_pozitif"] >= 6)
    # §7-b
    d["aile_blok_bootstrap"] = aile_blok_bootstrap(x, z, y, gstar)
    # §7-c
    sd = split_duzeyi(x_split, Tr, Sx, hedef, EN_IYI_RAKIP[1])
    if sd:
        d["split_duzeyi"] = sd
        d["split_rho_ort"], d["split_saglam"] = sd["split_rho_ort"], sd["split_saglam"]
    else:
        d["split_rho_ort"], d["split_saglam"] = None, None
    # §7-d 10-split öngörücü ortalaması
    if x_split is not None:
        on = x_split[x_split.split < 10].groupby("graf").agg(m=("deger", "mean"), k=("deger", "size"))
        if (on.k == 10).all() and len(on) == len(G):
            x10 = on.m.reindex(gstar).values
            z10 = Tr[(Tr.olcu == EN_IYI_RAKIP[1]) & (Tr.split < 10)].groupby("graf").deger.mean().reindex(gstar).values
            ok = np.isfinite(x10)
            d["on_split_duyarlilik"] = dict(n=int(ok.sum()), rho=spear(x10, y), delta_rho_vs_rakip_Sg=spear(x10, y) - abs(d["rho_rakip"]),
                                            rho_rakip_10=spear(z10, y), delta_rho_vs_rakip_10=spear(x10, y) - abs(spear(z10, y)))
        else:
            d["on_split_duyarlilik"] = "öngörücü CSV'de 10 split yok (yalnız S_g hesaplandı)"
    # §7-e yalnız accuracy + S3; ikincil hedefler S1–S3
    acc = np.array([G.loc[g, "metrik"] == "accuracy" for g in gstar])
    d["yalniz_accuracy"] = dict(n=int(acc.sum()), rho=spear(x[acc], y[acc]), rho_rakip=spear(z[acc], y[acc]),
                                delta_rho=spear(x[acc], y[acc]) - abs(spear(z[acc], y[acc])))
    d["ikincil_hedefler"] = {}
    for h, ad in zip(ikincil, ("S1", "S2", "S3")):
        yh = G.loc[gstar, h].values.astype(float)
        d["ikincil_hedefler"][f"{ad}:{h}"] = dict(rho=spear(x, yh), rho_rakip=spear(z, yh), delta_rho=spear(x, yh) - abs(spear(z, yh)))
    # §7-f
    d["pearson_kendall"] = ek_korelasyonlar(x, z, y, idx)
    # §4 ikincil: tam h_GNB ve R-maks
    zg = Mtam["h_gnb"].reindex(gstar).values.astype(float)
    rg = _pearson_rows(_rank_rows(zg[idx]), _rank_rows(y[idx]))
    okg = gec & np.isfinite(rg)
    dg = rx[okg] - rg[okg]
    d["vs_tam_h_gnb"] = dict(rho_rakip=spear(zg, y), delta_rho=d["rho"] - abs(spear(zg, y)),
                             ga_alt=np.percentile(dg, 2.5), ga_ust=np.percentile(dg, 97.5))
    R, dahil = [], []
    for mod, M in (("tam", Mtam), ("train", Mtr)):
        for o in OLCULER:
            v = M[o].reindex(gstar).values.astype(float)
            if np.isfinite(v).all():
                R.append(_pearson_rows(_rank_rows(v[idx]), _rank_rows(y[idx])))
                dahil.append(f"{mod}:{o}")
    Rm = np.nanmax(np.vstack(R), axis=0)
    dm = rx[gec] - Rm[gec]
    d["vs_R_maks"] = dict(olculer=dahil, delta_ga_alt=np.percentile(dm, 2.5), delta_ga_ust=np.percentile(dm, 97.5),
                          p_boot=min(1.0, 2 * min((dm <= 0).sum(), (dm >= 0).sum()) / len(dm)))
    # ebeveyn ölçüsü ve ek ölçüler (betimsel)
    if ebeveyn:
        mod, o = ebeveyn.split(":")
        v = (Mtr if mod == "train" else Mtam)[o].reindex(gstar).values.astype(float)
        e = dict(ad=ebeveyn, rho=spear(v, y), r_x_ebeveyn=spear(x, v), alt_kumeler={})
        for ad, gl in alt.items():
            m = np.array([g in set(gl) for g in gstar])
            e["alt_kumeler"][ad] = dict(n=int(m.sum()), rho_ebeveyn=spear(v[m], y[m]), rho_x=spear(x[m], y[m]))
        d["ebeveyn"] = e
    if ek_olcular:
        d["ek_olcular"] = {}
        for ad, s in ek_olcular.items():
            v = s.reindex(gstar).values.astype(float)
            d["ek_olcular"][ad] = dict(rho=spear(v, y), rho_negatif=spear(-v, y),
                                       alt_kumeler={a: spear(v[np.array([g in set(gl) for g in gstar])],
                                                             y[np.array([g in set(gl) for g in gstar])]) for a, gl in alt.items()})
    d["x_graf"] = dict(zip(gstar, x.tolist()))
    return d


def duman() -> int:
    """§8-4: rakibin kendisiyle K3.5 sayılarını yeniden üret."""
    hedef = "d_best_val"
    G, Sx, sg, _ = hedef_yukle(hedef)
    Mtam, Mtr, Tr = rakip_yukle(sg)
    xs = Tr[Tr.olcu == "h_kr"][["graf", "split", "deger"]]
    d = analiz(Mtr["h_kr"], xs, hedef)
    K = pd.read_csv(HA / "korelasyon.csv")
    L = pd.read_csv(HA / "loo_ongoru.csv")
    kr = K[(K["mod"] == "train") & (K.olcu == "h_kr") & (K.hedef == hedef)].iloc[0]
    gn = K[(K["mod"] == "tam") & (K.olcu == "h_gnb") & (K.hedef == hedef)].iloc[0]
    lr = L[(L["mod"] == "train") & (L.olcu == "h_kr") & (L.hedef == hedef)].iloc[0]
    yeni = dict(rho=d["rho"], ga_alt=d["rho_ga_alt"], ga_ust=d["rho_ga_ust"], tam_h_gnb=d["vs_tam_h_gnb"]["rho_rakip"],
                loo_mae=d["loo_mae"], loo_mae_sabit=d["loo_mae_sabit"], loo_karar=d["loo_karar"])
    k35 = dict(rho=kr.spearman, ga_alt=kr.spearman_ga_alt, ga_ust=kr.spearman_ga_ust, tam_h_gnb=gn.spearman,
               loo_mae=lr.loo_mae, loo_mae_sabit=lr.bos_mae, loo_karar=lr.loo_karar_dogru)
    plan = dict(rho=(0.4908, 5e-5), ga_alt=(-0.011, 5e-4), ga_ust=(0.825, 5e-4), tam_h_gnb=(0.3846, 5e-5),
                loo_mae=(6.14, 5e-3), loo_mae_sabit=(7.75, 5e-3))
    sat = {}
    ok = True
    for k in yeni:
        fk = abs(yeni[k] - k35[k])
        sat[k] = dict(yeni=yeni[k], k35_dosya=k35[k], fark=fk, ok_1e3=bool(fk <= 1e-3))
        ok &= fk <= 1e-3
        if k in plan:
            v, yuv = plan[k]
            sat[k]["plan_metni"] = v
            sat[k]["plan_yuvarlama_ok"] = bool(abs(yeni[k] - v) <= yuv + 1e-12)
            ok &= abs(yeni[k] - v) <= yuv + 1e-12
    oz = dict(duman_ok=bool(ok), tolerans="|yeni - K3.5 dosyası| ≤ 1e-3 ve plan metnindeki yuvarlanmış değerle "
              "son basamağın yarımı içinde", karsilastirma=sat,
              rakip_kendisiyle=dict(delta_rho=d["delta_rho"], p_boot=d["p_boot"], boot_atlanan=d["boot_atlanan"]),
              sha256_hedef=sha256(HA / "delta_graf.csv"), zaman=time.strftime("%Y-%m-%d %H:%M:%S"))
    (SON / "karar_duman.json").write_text(json.dumps(f(oz), ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in sat.items():
        print(f"  {k:<14} yeni={v['yeni']:.6f}  K3.5={v['k35_dosya']:.6f}  fark={v['fark']:.2e}  "
              f"ok={v['ok_1e3']}  plan={v.get('plan_metni')} {v.get('plan_yuvarlama_ok', '')}")
    print(f"[karar.py duman] {'GEÇTİ' if ok else 'BAŞARISIZ'} -> {SON / 'karar_duman.json'}")
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duman", action="store_true")
    ap.add_argument("--kart")
    ap.add_argument("--ongorucu", type=Path)
    ap.add_argument("--olcu")
    ap.add_argument("--butunluk", type=Path, help="permütasyon + kod denetimi JSON'u (§8-1, §8-2)")
    ap.add_argument("--ebeveyn", help="betimsel ebeveyn ölçüsü, ör. train:h_adj")
    ap.add_argument("--ek-olcu", default="", help="aynı CSV'den betimsel ek ölçüler, virgülle")
    ap.add_argument("--hedef", default="d_best_val")
    ap.add_argument("--k5-test-kilidi-acik", action="store_true")
    a = ap.parse_args()
    if a.duman:
        return duman()
    if a.hedef.endswith("_test") and not a.k5_test_kilidi_acik:
        sys.exit("test hedefi K4'te yasak (ANALIZ-PLANI §2.2, §11)")
    ong = (W / a.ongorucu) if not a.ongorucu.is_absolute() else a.ongorucu
    kil = kilit_denetle(ong)
    if kil["kilitli_dosya_sorun"]:
        print("KİLİT SORUNU:", kil["kilitli_dosya_sorun"])
        return 3
    sg = hedef_yukle(a.hedef)[2]
    xg, xs, tutarsiz = ongorucu_yukle(ong, a.olcu, sg)
    ek = {}
    for o in [s for s in a.ek_olcu.split(",") if s]:
        ek[o] = ongorucu_yukle(ong, o, sg)[0]
    t0 = time.time()
    d = analiz(xg, xs, a.hedef, a.ebeveyn, ek)
    d = {"kart": a.kart, "hedef": a.hedef, "olcu": a.olcu, "rakip": ":".join(EN_IYI_RAKIP), **d}
    d["ort_satiri_tutarsiz"] = tutarsiz
    bp = None if not a.butunluk else (a.butunluk if a.butunluk.is_absolute() else W / a.butunluk)
    but = json.loads(bp.read_text(encoding="utf-8")) if bp and bp.exists() else {}
    d["permutasyon_ok"] = but.get("permutasyon_ok")
    d["kod_denetimi_ok"] = but.get("kod_denetimi_ok")
    d["butunluk_dosyasi"] = str(a.butunluk) if a.butunluk else None
    d["sha256_ongorucu"] = kil["sha256_ongorucu"]
    d["sha256_hedef"] = sha256(HA / "delta_graf.csv")
    d["sha256_karar_py"] = sha256(Path(__file__))
    d["zaman"] = time.strftime("%Y-%m-%d %H:%M:%S")
    d["sure_sn"] = round(time.time() - t0, 1)
    sonek = "_K5test" if a.hedef.endswith("_test") else ""
    out = SON / f"karar_{a.kart}{sonek}.json"
    out.write_text(json.dumps(f(d), ensure_ascii=False, indent=1), encoding="utf-8")
    hk = holm_guncelle(sonek)
    d = json.loads(out.read_text(encoding="utf-8"))
    print(f"[karar.py] {a.kart}: n={d['n_graf']} rho={d['rho']:.4f} [{d['rho_ga_alt']:.3f},{d['rho_ga_ust']:.3f}] "
          f"rho_rakip={d['rho_rakip']:.4f} Δρ={d['delta_rho']:.4f} [{d['delta_rho_ga_alt']:.3f},{d['delta_rho_ga_ust']:.3f}] "
          f"Wt={d['williams_t']} pW={d['p_williams']} pB={d['p_boot']} | Holm: {hk}")
    print(f"  LOO-MAE {d['loo_mae']:.3f} (rakip {d['loo_mae_rakip']:.3f}, sabit {d['loo_mae_sabit']:.3f}); "
          f"loo_karar {d['loo_karar']}/{d['n_graf']} (çoğunluk {d['cogunluk_tabani']}); aile_saglam={d['aile_saglam']} "
          f"split_saglam={d['split_saglam']} -> KARAR {d['karar']}: {d['karar_gerekce']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
