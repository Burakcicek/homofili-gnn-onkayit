# -*- coding: utf-8 -*-
"""Tablo üreticisi — evidence/tables/*.tex. Hücreler YALNIZ evidence/evidence.json kayıtlarından gelir (id ile).

Düzen (figure-style.md §A4, Springer sn-jnl tek sütun): `table` + `tabular*{\\textwidth}{@{\\extracolsep{\\fill}}…}` ya da
`tabularx{\\textwidth}`; `\\small`; caption üstte (≤ 25 kelime); booktabs (`\\botrule`).
Pre-attentive kodlama (kural 7, S8): her sütun tanımı yön taşır (yon="yuksek"|"dusuk"|None) ve kodlama türü
(kod="sira" → sütunun en iyisi \\iyi / en kötüsü \\kotu; kod="esik" → ön-kayıtlı eşiği aşan \\kotu; kod="karar" → ÖLDÜR \\kotu).
İstatistik farkları yalnız ANLAMLIYSA renklenir; bu çalışmada düzeltme sonrası anlamlı Δρ olmadığı için Δρ sütunları nötrdür.
Test sütunları "test (kör değil)" diye işaretlenir (†). [X‖A·X] "keşif" etiketi taşır; "önerilen yöntem" değildir.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
EV = json.loads((WS / "evidence" / "evidence.json").read_text(encoding="utf-8"))
K = {k["id"]: k for k in EV["kayitlar"]}
OUT = WS / "evidence" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
KULLANILAN: dict[str, list[str]] = {}
_aktif: list[str] = []


def v(i):
    if i not in K:
        raise SystemExit(f"kanıt kaydı yok: {i}")
    if K[i]["durum"] != "gecerli":
        raise SystemExit(f"terk kaydı tabloya giremez: {i}")
    _aktif.append(i)
    return K[i]["deger"]


def num(x, d=2, isaret=False):
    if x is None:
        return "--"
    s = f"{x:+.{d}f}" if isaret else f"{x:.{d}f}"
    if s.lstrip("+-").strip("0.") == "":
        s = s.lstrip("+-") if not isaret else s
    return s.replace("-", "$-$").replace("+", "$+$")


def ga(lo, hi, d=2):
    return f"[{num(lo, d)}, {num(hi, d)}]"


def binlik(n):
    return f"{int(n):,}".replace(",", "\\,")


def iyi(s):
    return f"\\iyi{{{s}}}"


def kotu(s):
    return f"\\kotu{{{s}}}"


def sira_kodla(degerler: list[float], hucreler: list[str], yon: str) -> list[str]:
    """kod='sira': sütunun en iyisi \\iyi, en kötüsü \\kotu (yön metadata'sından)."""
    gecerli = [(x, k) for k, x in enumerate(degerler) if x is not None]
    if len(gecerli) < 2:
        return hucreler
    en_iyi = (max if yon == "yuksek" else min)(gecerli)[1]
    en_kotu = (min if yon == "yuksek" else max)(gecerli)[1]
    out = list(hucreler)
    out[en_iyi] = iyi(out[en_iyi])
    out[en_kotu] = kotu(out[en_kotu])
    return out


def yaz(ad, govde, etiket):
    ids = sorted(set(_aktif))
    KULLANILAN[ad] = ids
    _aktif.clear()
    bas = (f"% Üretici: evidence/scripts/build_tables.py (elle düzenlemeyin; evidence.json'dan yeniden üretin)\n"
           f"% ev: {', '.join(ids)}\n")
    # Üst+alt indis istifi pdf_denetim.py'de (kutu kesişimi) yanlış-pozitif çakışma verir → alt indisi kaydır.
    for a, b in (("\\Delta^{*}_{", "\\Delta^{*}{}_{"), ("h_{\\mathrm{adj}}^{\\mathrm{train}}", "h^{\\mathrm{train}}{}_{\\mathrm{adj}}"),
                 ("\\sigma_1^2+\\sigma_2^2", "\\sigma_1{}^2+\\sigma_2{}^2")):
        govde = govde.replace(a, b)
    (OUT / f"{ad}.tex").write_text(bas + govde, encoding="utf-8", newline="\n")


def tablo(caption, label, spec, baslik, satirlar, notlar=None, tabularx=False, tabcolsep=None):
    gov = "\\begin{table}[!htbp]\n\\centering\\small\n"
    if tabcolsep:
        gov += f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n"
    gov += f"\\caption{{{caption}}}\\label{{{label}}}\n"
    if tabularx:
        gov += f"\\begin{{tabularx}}{{\\textwidth}}{{{spec}}}\n"
    else:
        gov += f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}{spec}}}\n"
    gov += "\\toprule\n" + baslik + "\\midrule\n" + "".join(satirlar) + "\\botrule\n"
    gov += "\\end{tabularx}\n" if tabularx else "\\end{tabular*}\n"
    if notlar:
        gov += f"\\footnotetext{{{notlar}}}\n"
    gov += "\\end{table}\n"
    return gov


TEST = "$^{\\dagger}$"
NOT_TEST = "$^{\\dagger}$Test hedefi kör değil: $\\Delta^{*}_{\\mathrm{test}}$ K3 ve K3.5'te görüldü; kararlar yalnız val'den verilir."
OLCU_AD = {"h_edge": "$h_{\\mathrm{edge}}$", "h_node": "$h_{\\mathrm{node}}$", "h_class": "$h_{\\mathrm{class}}$",
           "h_adj": "$h_{\\mathrm{adj}}$", "li_edge": "$\\mathrm{LI}_{\\mathrm{edge}}$", "li_node": "$\\mathrm{LI}_{\\mathrm{node}}$",
           "h_unb": "$h_{\\mathrm{unb}}$", "h_agg": "$h_{\\mathrm{agg}}$", "h_kr": "CPM-KR ($h_{\\mathrm{KR}}$)",
           "h_gnb": "CPM-GNB ($h_{\\mathrm{GNB}}$)"}
OLCU_SIRA = ["h_edge", "h_node", "h_class", "h_adj", "li_edge", "li_node", "h_unb", "h_agg", "h_kr", "h_gnb"]

# ------------------------------------------------------------------------------------------- T1 replikasyon
REP = [("sage", "roman-empire", "SAGE, roman-empire (acc)"), ("resnet", "roman-empire", "ResNet, roman-empire (acc)"),
       ("gcn", "minesweeper", "GCN, minesweeper (AUC)"), ("resnet", "minesweeper", "ResNet, minesweeper (AUC)"),
       ("gcn", "chameleon-filtered", "GCN, chameleon-filtered (acc)$^{a}$")]
S = []
for m, g, et in REP:
    k = f"{m}-{g}"
    biz = f"{num(v(f'E-REP-{k}-ort'))} $\\pm$ {num(v(f'E-REP-{k}-std'))} ({v(f'E-REP-{k}-n')})"
    if f"L-REP-{k}-ust" in K:
        lit = f"{num(v(f'L-REP-{k}-ort'))}--{num(v(f'L-REP-{k}-ust'))}"
    else:
        lit = f"{num(v(f'L-REP-{k}-ort'))} $\\pm$ {num(v(f'L-REP-{k}-std'))}"
    S.append(f"{et} & {biz} & {lit} & {num(v(f'E-REP-{k}-fark'))} & $\\pm${num(v(f'E-REP-{k}-tol'))} & {v(f'E-REP-{k}-karar')} \\\\\n")
S.append(f"SAGE $-$ ResNet, roman-empire [pp] & {num(v('E-REP-fark-sage-resnet-roman'))} & {num(v('L-REP-fark-sage-resnet-roman'))}$^{{b}}$ "
         f"& {num(abs(v('E-REP-fark-sage-resnet-roman') - v('L-REP-fark-sage-resnet-roman')))} & $\\pm${num(v('E-REP-fark-tol'))} "
         f"& {v('E-REP-fark-karar')} \\\\\n")
yaz("T1_replikasyon", tablo(
    "Baseline replikasyon kapısı: bizim test skorlarımız (ort $\\pm$ std, split sayısı) ve aynı resmî kodla yayımlanmış değerler [\\%]. "
    "Hepsi tolerans içinde; renk yok.",
    "tab:t1-replikasyon", ">{\\raggedright\\arraybackslash}X ccccc",
    "Kapı & Bizim & Literatür & $|$fark$|$ & Tolerans & Karar \\\\\n", S, tabularx=True, tabcolsep="4pt",
    notlar=("Literatür sütunu kaynak çalışmanın~\\cite{platonov_2023_critical} 4. tablosundandır ($^{a}$aynı çalışmanın 2. tablosu "
            "ile~\\cite{luo_2024_classic} çalışmasının 3. tablosu arasındaki aralık, yalnız bilgi).$^{b}$Türetilmiş: 85.74 $-$ 65.88. Tolerans: 2$\\sigma$ (fark için $2\\,(\\sigma_1{}^2+\\sigma_2{}^2)^{1/2}$). "
            f"Ölçü replikasyonu (yedi etiket--yapı ölçüsü): {v('E-REP-olcu-yesil')}/{v('E-REP-olcu-toplam')} YEŞİL; "
            "CPM-KR/GNB ve $h_{\\mathrm{agg}}$ için bkz. Tablo~\\ref{tab:t10-olcu-replikasyon}.")), "tab:t1")

# ------------------------------------------------------------------------------------------- T2 graflar + T2b hedef
AILE_SIRA = [("platonov-yeni", "Platonov vd. (yeni)"), ("platonov-filtered", "Platonov vd. (filtrelenmiş)"), ("planetoid", "Planetoid"),
             ("webkb", "WebKB"), ("actor", "Actor"), ("amazon-copurchase", "Amazon ortak satın alma"), ("coauthor", "Coauthor"),
             ("wikics", "WikiCS")]
GRAFLAR = [k[len("E-GRF-"):-len("-aile")] for k in K if k.startswith("E-GRF-") and k.endswith("-aile")]
SEMA = {"official": "resmî", "random20": "random20", "geom-gcn": "Geom-GCN", "strat602020": "\\%60/20/20"}
MET = {"accuracy": "acc", "roc_auc": "AUC"}
S, S2 = [], []
for a, at in AILE_SIRA:
    gs = [g for g in GRAFLAR if K[f"E-GRF-{g}-aile"]["deger"] == a]
    S.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{at}}}}} \\\\\n")
    for g in gs:
        S.append(f"{g} & {binlik(v(f'E-GRF-{g}-n'))} & {binlik(v(f'E-GRF-{g}-m'))} & {num(v(f'E-GRF-{g}-dort'), 1)} & "
                 f"{binlik(v(f'E-GRF-{g}-oz'))} & {v(f'E-GRF-{g}-C')} & {MET[v(f'E-GRF-{g}-metrik')]} & {SEMA[v(f'E-GRF-{g}-sema')]} & "
                 f"{num(100 * v(f'E-GRF-{g}-etiket'), 1)} \\\\\n")
yaz("T2_graflar", tablo(
    "On dokuz düğüm sınıflandırma grafı (sekiz aile): düğüm, yönsüz kenar, ortalama derece, öznitelik boyutu, sınıf, metrik, "
    "varsayılan split ve train etiket oranı. Betimsel.",
    "tab:t2-graflar", "lcccccccc",
    "Graf & $n$ & Kenar & $\\bar d$ & Öznitelik & $C$ & Metrik & Split & Etiket [\\%] \\\\\n", S,
    notlar="Kenarlar öz-döngüsüz, yönsüzleştirilmiş grafta sayılır (data\\_manifest). Etiket oranı: split başına train düğümü / $n$.",
    tabcolsep="3.5pt"),
    "tab:t2")
S2 = []
for a, at in AILE_SIRA:
    S2.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{at}}}}} \\\\\n")
    for g in [g for g in GRAFLAR if K[f"E-GRF-{g}-aile"]["deger"] == a]:
        ms = v(f"E-DST-{g}-mstar")
        p_ = v(f"E-DST-{g}-p")
        S2.append(f"\\quad {g} & {'GCN' if ms == 'gcn' else 'SAGE'} & "
                  f"{num(v(f'E-DST-{g}-val'), 2)} & {num(v(f'E-DST-{g}-test'), 2)} $\\pm$ {num(v(f'E-DST-{g}-test-std'), 2)} & "
                  f"{('$<$0.001' if p_ < 0.001 else num(p_, 3))} & {v(f'E-GRF-{g}-nsplit')} \\\\\n")
S2.append("\\midrule\n")
S2.append(f"Ortalama (19 graf) & & {num(v('E-DST-ozet-ort_val'))} & {num(v('E-DST-ozet-ort_test'))} & & \\\\\n")
yaz("T2b_hedef", tablo(
    "Graf düzeyi hedef $\\Delta^{*}$ = $m^{*}$ $-$ ResNet [pp]; $m^{*}$ val ile seçildi. $p$: split-eşli $t$-testi. Betimsel; renk yok.",
    "tab:t2b-hedef", "lccccc",
    f"Graf & $m^{{*}}$ & $\\Delta^{{*}}_{{\\mathrm{{val}}}}$ & $\\Delta^{{*}}_{{\\mathrm{{test}}}}${TEST} $\\pm$ std & $p${TEST} & $|S_g|$ \\\\\n",
    S2, notlar=NOT_TEST + f" $\\Delta^{{*}}_{{\\mathrm{{test}}}}>0$: {v('E-DST-ozet-n_pozitif_test')}/19 graf; $p<0.05$: "
                         f"{v('E-DST-ozet-n_p_t_test_lt_005')}/19; Spearman(val, test) = {num(v('E-DST-ozet-spearman_val_test'))}."),
    "tab:t2b")

# ------------------------------------------------------------------------------------------- T3 rakip ölçüler (+ eski T7b H05 ρ değişimi)
# Hakem tur 1 B5: sıralama rengi KALDIRILDI (hiçbir ρ GA'sı 0'ı dışlamaz, ölçüler arası fark test edilmedi). Ön-kayıtlı rakip
# renksiz ‡ ile işaretlenir. Uzunluk raporu: T3 ile T7b aynı satır yapısında → tek tabloda birleştirildi; iki eski etiket korunur.
# Δρ_H05 sütunu (hakem tur 2 N1): RENK YOK. Δρ'nun yönü iyi/kötü değil, protokol duyarlılığıdır; kırmızı \kotu hem artışı
# "kötüleşme" diye okutuyordu hem de kendi plasebo %95'inin altında kalan bir değişimi etki gibi gösteriyordu. Yerine renksiz
# iki işaret (tam değere göre): § = ön-kayıtlı BULGU eşiği |Δρ| ≥ 0.10 aşıldı (ön-kayıtlı protokol kuralı); * = |Δρ| kendi P-a plasebo
# %95'ini aşar (k6_hakem_m3_plasebo.py:133 ile aynı kural: kesin büyüktür). Sayımlar defterdeki toplamlarla doğrulanır.
DRHO_ESIK = 0.10
_say = {"esik": 0, "plasebo": 0, "esik_gorunur_alti": 0}


def drho_h(mod, o):
    d = v(f"E-P-rho-{mod}-{o}-delta_rho")
    q = v(f"E-H6-M3-Pa-q95-{mod}-{o}")
    s = num(d, isaret=True)
    isaret = ""
    if abs(d) >= DRHO_ESIK:
        isaret += "\\S"
        _say["esik"] += 1
    elif abs(round(d, 2)) >= DRHO_ESIK:
        _say["esik_gorunur_alti"] += 1
    if abs(d) > q:
        isaret += ("\\," if isaret else "") + "*"
        _say["plasebo"] += 1
    return s + (f"$^{{{isaret}}}$" if isaret else "")


S = []
for mod, baslik in (("tam", "Tam graf etiketleri"), ("train", "Yalnız train etiketleri (sızıntısız)")):
    S.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{baslik}}}}} \\\\\n")
    for o in OLCU_SIRA:
        ad = OLCU_AD[o] + ("$^{\\ddagger}$" if (mod == "train" and o == "h_kr") else "")
        assert abs(v(f"E-P-rho-{mod}-{o}-rho_K35") - v(f"E-RKP-{mod}-{o}-val-rho")) < 1e-9, o
        S.append(f"\\quad {ad} & {num(v(f'E-RKP-{mod}-{o}-val-rho'))} {ga(v(f'E-RKP-{mod}-{o}-val-ga-alt'), v(f'E-RKP-{mod}-{o}-val-ga-ust'))} & "
                 f"{num(v(f'E-RKP-{mod}-{o}-test-rho'))} & {num(v(f'E-P-rho-{mod}-{o}-rho_H05'))} & {drho_h(mod, o)} & "
                 f"{num(v(f'E-H6-M3-Pa-q95-{mod}-{o}'))} \\\\\n")
assert _say["esik"] == v("E-P-drho-010-sayi"), (_say, "§ sayısı defterle uyuşmuyor")
assert _say["plasebo"] == v("E-H6-M3-Pa-kendi_q95_ustu"), (_say, "* sayısı defterle uyuşmuyor")
_NOT_GORUNUR = (" 0.10 görünen $^{\\S}$'siz hücrelerde $|\\Delta\\rho|<0.10$'dur." if _say["esik_gorunur_alti"] else "")
yaz("T3_rakip", tablo(
    "Yirmi rakip ölçünün $\\Delta^{*}$ ile Spearman $\\rho$'su ($n=19$) ve H05 protokolündeki değişimi. "
    "Renk yok; $^{\\S}$ ve $^{*}$ işaretleri dipnotta.",
    "tab:t3-rakip}\\label{tab:t7b-h05-rho", ">{\\raggedright\\arraybackslash}X ccccc",
    "& \\multicolumn{2}{c}{Ana protokol (K3.5)} & \\multicolumn{3}{c}{H05 (Planetoid \\%60/20/20)} \\\\\n"
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\n"
    f"Ölçü & $\\rho_{{\\mathrm{{val}}}}$ [\\%95 GA] & $\\rho_{{\\mathrm{{test}}}}${TEST} & $\\rho_{{\\mathrm{{val}}}}$ & $\\Delta\\rho$ & "
    "plasebo \\%95 \\\\\n", S, tabularx=True, tabcolsep="4pt",
    notlar=NOT_TEST + " GA: graf-bootstrap, $B=5000$; hiçbir $\\rho_{\\mathrm{val}}$ GA'sı 0'ı dışlamaz ve ölçüler arası fark test edilmedi ($\\rho$ sütunlarında renk yok). "
                      "$^{\\ddagger}$Ön-kayıtlı rakip: sızıntı kuralına uyan ölçüler arasında en yüksek $\\rho$; seçim val ve test görülerek yapıldı. "
                      "$\\Delta\\rho=\\rho_{\\mathrm{H05}}-\\rho_{\\mathrm{K3.5}}$. "
                      f"$^{{\\S}}$Ön-kayıtlı eşik $|\\Delta\\rho|\\ge0.10$ aşıldı ({v('E-P-drho-010-sayi')}/20 ölçü). "
                      f"$^{{*}}$$|\\Delta\\rho|$ kendi P-a plasebo \\%95'inin üstünde ({v('E-H6-M3-Pa-kendi_q95_ustu')}/20 ölçü). "
                      "Plasebo \\%95: aynı şemada bölünmelerin yeniden örneklenmesinin ürettiği $|\\Delta\\rho|$'nun \\%95'liği "
                      "(Tablo~\\ref{tab:t8d-plasebo}). İşaretler tam değere göredir ve yön taşımaz: $\\Delta\\rho$'nun artışı ya da azalışı "
                      "iyi ya da kötü değil, protokol duyarlılığıdır." + _NOT_GORUNUR + " CPM ölçüleri iki ondalıkla (BLAS duyarlılığı)."),
    "tab:t3")

# ------------------------------------------------------------------------------------------- T4 Aile-D kartları
def holm(h, hd):
    return f"{num(v(f'E-D-{h}-{hd}-p_williams_holm_F3'), 3)}/{num(v(f'E-D-{h}-{hd}-p_boot_holm_F3'), 3)}"


def anlamli(h, hd):
    return (v(f"E-D-{h}-{hd}-p_williams_holm_F3") < 0.05 and v(f"E-D-{h}-{hd}-p_boot_holm_F3") < 0.05
            and (v(f"E-D-{h}-{hd}-delta_rho_ga_alt") > 0 or v(f"E-D-{h}-{hd}-delta_rho_ga_ust") < 0))


S = []
for j, h in enumerate(("H01", "H02", "H03", "H04")):
    for hd, et in (("val", "val"), ("test", f"test{TEST}")):
        dr = f"{num(v(f'E-D-{h}-{hd}-delta_rho'), isaret=True)} {ga(v(f'E-D-{h}-{hd}-delta_rho_ga_alt'), v(f'E-D-{h}-{hd}-delta_rho_ga_ust'))}"
        if anlamli(h, hd):  # yön: yüksek Δρ iyi; yalnız Holm-anlamlıysa renk
            dr = iyi(dr) if v(f"E-D-{h}-{hd}-delta_rho") > 0 else kotu(dr)
        k_ = v(f"E-D-{h}-val-karar")
        karar = (kotu(k_) if k_ == "ÖLDÜR" else iyi(k_)) if hd == "val" else ""
        S.append(f"{h if hd == 'val' else ''} & {et} & {num(v(f'E-D-{h}-{hd}-rho'))} & {dr} & {holm(h, hd)} & "
                 f"{v(f'E-D-{h}-{hd}-loo_karar')}/19 & {karar} \\\\\n")
    if j < 3:
        S.append("\\addlinespace[2pt]\n")
S.append("\\midrule\n")
S.append(f"Rakip$^{{a}}$ & val & {num(v('E-RKP-train-h_kr-val-rho'))} & referans & -- & {v('E-RKP-loo-karar')}/19 & -- \\\\\n")
S.append(f" & test{TEST} & {num(v('E-RKP-train-h_kr-test-rho'))} & referans & -- & -- & -- \\\\\n")
yaz("T4_aileD", tablo(
    "Aile-D (doğrulayıcı, ön-kayıtlı) kartları: rakibe göre $\\Delta\\rho$, \\%95 GA, Holm ($m=4$) $p$ ve LOGO işaret kararı. "
    "Renk: \\kotu{ÖLDÜR}; anlamlı fark yok.",
    "tab:t4-aileD", "llccccc",
    "Kart & Hedef & $\\rho$ & $\\Delta\\rho$ [\\%95 GA] & Holm $p$ (W/B) & LOGO & Karar \\\\\n", S,
    notlar=NOT_TEST + " $^{a}$Rakip: train-modu CPM-KR. H01: CPM-KR sürekli doğruluk farkı; H02: CPM, $\\phi=[X\\|D^{-1}AX]$; H03: $h_{\\mathrm{adj}}^{\\mathrm{train}}"
                      "(1-\\hat a_{\\mathrm{norm}})$; H04: $P(h_v>0.5)$. Karar val'den (Bölüm~\\ref{sec:yontem-istatistik}). LOGO: tek graf dışarıda işaret "
                      f"kararı doğru graf sayısı; çoğunluk tabanı val {v('E-RKP-cogunluk')}/19, test "
                      f"{v('E-DST-ozet-n_pozitif_test')}/19."),
    "tab:t4")

# ------------------------------------------------------------------------------------------- T5 başarısız denemeler
def dr_val(h, onek="E-D"):
    return f"{num(v(f'{onek}-{h}-val-delta_rho'), isaret=True)}\\newline {ga(v(f'{onek}-{h}-val-delta_rho_ga_alt'), v(f'{onek}-{h}-val-delta_rho_ga_ust'))}"


T5 = [
    ("H01", "$p$-skoru yerine sürekli CPM-KR doğruluk farkı", dr_val("H01"),
     f"Sıralama değişmedi: rakiple $r_{{xz}}={num(v('E-D-H01-val-r_xz'))}$; darboğaz $p$-skoru doygunluğu değil $AX$ öznitelik haritası.",
     kotu(v("E-D-H01-val-karar"))),
    ("H02", "ego ve komşu blokları ayrı: $\\phi=[X\\|D^{-1}AX]$", dr_val("H02"),
     f"Tek pozitif $\\Delta\\rho$, ama $n=19$'da ayırt edilemez: bu $r_{{xz}}$'de $\\Delta\\rho={num(v('E-H6-M1-rxz0155-bag0-maks_delta'), 3)}$ "
     f"bile ancak {num(v('E-H6-M1-rxz0155-bag0-guc-maks'))} güçle saptanır; "
     f"SAGE'e özgü öngörü desteklenmedi ($\\rho$ {num(v('E-D-H02-val-ikincil-S2-sage'))} ile {num(v('E-D-H02-val-ikincil-S1-gcn'))} ayırt edilemez).",
     kotu(v("E-D-H02-val-karar"))),
    ("H03", "$h_{\\mathrm{adj}}^{\\mathrm{train}}(1-\\hat a_{\\mathrm{norm}})$ kalan-pay çarpanı", dr_val("H03"),
     f"Homofilik altkümede ($n=8$) işareti düzeltti ($\\rho$ {num(v('E-D-H03-val-homofilik-ebeveyn-rho'))} $\\to$ "
     f"{num(v('E-D-H03-val-homofilik-rho'))}), genelde rakibi geçmedi; çarpan tek başına $\\rho={num(v('E-D-H03-val-ek-H03_kalan_pay'))}$.",
     kotu(v("E-D-H03-val-karar"))),
    ("H04", "$h_{\\mathrm{node}}$ ortalaması yerine $P(h_v>0.5)$", dr_val("H04"),
     f"İndirgeme biçimi sıralamayı değiştirmedi: ebeveynle $r={num(v('E-D-H04-val-ebeveyn-r'))}$ "
     f"($\\rho$ {num(v('E-D-H04-val-ebeveyn-rho'))} $\\to$ {num(v('E-D-H04-val-rho'))}).",
     kotu(v("E-D-H04-val-karar"))),
    ("(ii)", "Aile-K ablasyonu: yalnız $D^{-1}AX$", dr_val("ii", "E-K"),
     f"$D^{{-1}}$ tek bloklu haritada çekirdek geometrisini değiştirmez, yalnız eğitim etiketlerini dereceyle ağırlıklar "
     f"($\\rho={num(v('E-K-ii-val-rho'))}$); birleştirmeli haritada açıları değiştirir: etkileşim (Tablo~\\ref{{tab:t11-2x2}}).",
     "karar yok"),
]
S = [f"{a}\\newline {e} & {b} & {c} & {d} \\\\\n" + ("\\addlinespace[3pt]\n" if a != "(ii)" else "") for a, b, c, d, e in T5]
yaz("T5_basarisiz", tablo(
    "Başarısız denemeler: ne denendi, rakibe göre $\\Delta\\rho_{\\mathrm{val}}$ [\\%95 GA] ve ölçülen mekanizma. "
    "Renk: \\kotu{ÖLDÜR}; anlamlı fark yok.",
    "tab:t5-basarisiz", ">{\\raggedright\\arraybackslash}p{1.45cm} >{\\raggedright\\arraybackslash}p{2.9cm} >{\\centering\\arraybackslash}p{1.8cm} >{\\raggedright\\arraybackslash}X",
    "Deneme (karar) & Ne denendi & $\\Delta\\rho_{\\mathrm{val}}$ [\\%95 GA] & Neden başarısız (ölçülen) \\\\\n", S, tabcolsep="4pt",
    notlar="Kararlar ön-kayıtlı kuraldan (Holm $m=4$, Aile-D); (ii) Aile-K'dadır ve karar almaz.", tabularx=True), "tab:t5")

# ------------------------------------------------------------------------------------------- T6 ablasyon merdiveni
def satir6(et, phi, onek, h):
    if onek == "rakip":
        return (f"{et}: {phi} & {num(v('E-RKP-train-h_kr-val-rho'))} & referans & {num(v('E-RKP-train-h_kr-test-rho'))} & referans & "
                f"{num(v('E-ABL-rakip-rho_H05'))} & referans \\\\\n")
    hd = lambda a, x: v(f"{onek}-{h}-{x}-{a}")  # noqa: E731
    return (f"{et}: {phi} & {num(hd('rho', 'val'))} & {num(hd('delta_rho', 'val'), isaret=True)} "
            f"{ga(hd('delta_rho_ga_alt', 'val'), hd('delta_rho_ga_ust', 'val'))} & {num(hd('rho', 'test'))} & "
            f"{num(hd('delta_rho', 'test'), isaret=True)} & {num(v(f'E-ABL-{h}-rho_H05'))} & {num(v(f'E-ABL-{h}-delta_rho_H05'), isaret=True)} \\\\\n")


# Hakem tur 1 M5: merdiven bir 2×2 {D⁻¹ var/yok} × {ego var/yok} tasarımıdır → T11 (2×2 ayrıştırma) bu tabloya B paneli olarak
# birleştirildi; iki etiket (tab:t6-ablasyon, tab:t11-2x2) korunur. Kontrastlar Aile-K, post-hoc, p ham → renk yok.
# B3: seçim düzeltmeli p aralığı T8c'deki üç düzeltmenin (Holm, Bonferroni, max-|T|; ham satır hariç) TAMAMININ min–maks'ı.
P_SECIM = ["E-K-c-holm6-i-p_williams", "E-K-c-holm6-i-p_boot", "E-K-c-bonf-m_genis_williams", "E-K-c-bonf-m_genis_boot", "E-K-c-maxT-i-p"]
p_secim = [v(i) for i in P_SECIM]


def kontrast(kid, h_):
    k = lambda a: v(f"E-H6-M5-{h_}-{kid}-{a}")  # noqa: E731
    # İki ondalıkta 0.00'a yuvarlanan sıfır-dışı GA ucu üç ondalıkla (etkileşim üst ucu −0.004: GA 0'ı dışlar)
    uc = lambda x: num(x, 3) if (x != 0 and abs(x) < 0.005) else num(x)  # noqa: E731
    return f"{num(k('gozlenen'), isaret=True)} [{uc(k('ga-alt'))}, {uc(k('ga-ust'))}]"


S = [satir6("Rakip train CPM-KR", "$p$-skoru", "rakip", None),
     "\\multicolumn{7}{l}{\\textit{A. Merdiven (2$\\times$2 hücreleri); Aile-D ön-kayıtlı, Aile-K keşif}} \\\\\n",
     satir6("\\quad H01 (D)", "$AX$", "E-D", "H01"),
     satir6("\\quad (ii) (K)", "$D^{-1}AX$", "E-K", "ii"),
     satir6("\\quad (i) (K) keşif", "$[X\\|AX]$", "E-K", "i"),
     satir6("\\quad H02 (D)", "$[X\\|D^{-1}AX]$", "E-D", "H02"),
     "\\midrule\n",
     "\\multicolumn{7}{l}{\\textit{B. 2$\\times$2 ayrıştırma (Aile-K, post-hoc): etki [\\%95 GA]}} \\\\\n",
     "Kontrast & \\multicolumn{2}{c}{Val} & \\multicolumn{2}{c}{Test$^{\\dagger}$} & \\multicolumn{2}{c}{ham $p$ (val/test)} \\\\\n"]
for kid, et in (("Dinv-egosuz", "$D^{-1}$, egosuz: (ii) $-$ H01"), ("Dinv-egolu", "$D^{-1}$, egolu: H02 $-$ (i)"),
                ("ego-ham", "ego, ham toplam: (i) $-$ H01"), ("ego-Dinv", "ego, $D^{-1}$ altında: H02 $-$ (ii)"),
                ("ana-Dinv", "ana etki $D^{-1}$"), ("ana-ego", "ana etki ego"), ("etkilesim", "etkileşim")):
    S.append(f"\\quad {et} & \\multicolumn{{2}}{{c}}{{{kontrast(kid, 'val')}}} & \\multicolumn{{2}}{{c}}{{{kontrast(kid, 'test')}}} & "
             f"\\multicolumn{{2}}{{c}}{{{num(v(f'E-H6-M5-val-{kid}-p_boot'), 3)} / {num(v(f'E-H6-M5-test-{kid}-p_boot'), 3)}}} \\\\\n")
yaz("T6_ablasyon", tablo(
    "Ablasyon merdiveni ve 2$\\times$2 ayrıştırması ($D^{-1}$ $\\times$ ego bloğu): $\\rho$, rakibe göre $\\Delta\\rho$ ve kontrastlar; "
    "val, test, H05. Renk yok.",
    "tab:t6-ablasyon}\\label{tab:t11-2x2", ">{\\raggedright\\arraybackslash}X cccccc",
    "& \\multicolumn{2}{c}{Val} & \\multicolumn{2}{c}{Test$^{\\dagger}$} & \\multicolumn{2}{c}{H05 (val)} \\\\\n"
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
    "Satır: $\\phi$ & $\\rho$ & $\\Delta\\rho$ [\\%95 GA] & $\\rho$ & $\\Delta\\rho$ & $\\rho$ & $\\Delta\\rho$ \\\\\n", S, tabularx=True, tabcolsep="4pt",
    notlar=NOT_TEST + " Ana etki: iki koşul üzerinden ortalama fark; etkileşim: (H02 $-$ (i)) $-$ ((ii) $-$ H01). Kontrast GA'ları ve $p$'ler "
                      "graf-bootstrap ($B=5000$), seçim düzeltmesiz ve betimseldir. (i)'nin rakibe göre val GA'sı düzeltmesiz 0'ı dışlar; seçim "
                      f"düzeltmeli $p$ {num(min(p_secim), 3)}--{num(max(p_secim), 3)} (Holm $m=6$, Bonferroni $m={v('E-K-c-m-genis')}$, max-$|T|$; "
                      "Tablo~\\ref{tab:t8c-catallanma}). H05: Planetoid split şeması \\%60/20/20."),
    "tab:t6")

# ------------------------------------------------------------------------------------------- T7a H05 hedef
S = []
for g, et in (("cora", "Cora"), ("citeseer", "CiteSeer"), ("pubmed", "PubMed")):
    dd, lo, hi, esik = v(f"E-P-{g}-dd_star"), v(f"E-P-{g}-dd_star-ga-alt"), v(f"E-P-{g}-dd_star-ga-ust"), v(f"E-P-{g}-esik_2std")
    hucre_dd = f"{num(dd, 1)} {ga(lo, hi, 1)}"
    if v(f"E-P-{g}-bulgu_kosulu_i"):  # ön-kayıtlı BULGU ölçütü (i) (h05_sonuc.json); yön: |ΔΔ*| düşük = protokole duyarsız
        hucre_dd = kotu(hucre_dd)
    S.append(f"{et} & {num(v(f'E-P-{g}-d_star_val_random20'), 1)} & {num(v(f'E-P-{g}-d_star_val_H05'), 1)} & {hucre_dd} & "
             f"{num(esik, 1)} & {v(f'E-P-{g}-m_star_H05').upper() if v(f'E-P-{g}-m_star_H05') == 'gcn' else 'SAGE'} \\\\\n")
yaz("T7a_h05", tablo(
    "Aile-P (protokol, H05): Planetoid split şeması random20'den \\%60/20/20'ye geçince $\\Delta^{*}_{\\mathrm{val}}$ [pp]. "
    "Renk: \\kotu{kırmızı eğik} ön-kayıtlı BULGU eşiğini aşar.",
    "tab:t7a-h05", "lccccc",
    "Graf & random20 (K3) & \\%60/20/20 (H05) & $\\Delta\\Delta^{*}$ [\\%95 GA] & $2\\sigma$ eşiği & $m^{*}$ (H05) \\\\\n", S, tabcolsep="4pt",
    notlar="BULGU ölçütü (i): $|\\Delta\\Delta^{*}|>2\\sigma_{\\mathrm{split}}$ ve GA 0'ı dışlar (ön-kayıtlı protokol kuralı). "
           f"Planetoid'in 15 split'inin {v('E-TUR-F3-azalan')}'inde $\\Delta^{{*}}$ azaldı."),
    "tab:t7a")

# ------------------------------------------------------------------------------------------- T7b → T3'e birleştirildi (hakem tur 1)
# Dosya, bölümlerdeki \input{T7b_h05_rho} kırılmasın diye boş bir taslak olarak yazılır; etiket tab:t7b-h05-rho artık T3'tedir.
KULLANILAN["T7b_h05_rho"] = []
(OUT / "T7b_h05_rho.tex").write_text(
    "% Üretici: evidence/scripts/build_tables.py — BİRLEŞTİRİLDİ (hakem tur 1): içerik T3_rakip.tex'te, etiket tab:t7b-h05-rho orada.\n"
    "% Bu dosyayı \\input eden satır kaldırılabilir; boş girdi hiçbir şey dizmez.\n", encoding="utf-8", newline="\n")

# ------------------------------------------------------------------------------------------- T8a vekil
KAR = [("log10_n", "$\\log_{10} n$"), ("d_ort", "ortalama derece"), ("d_medyan", "medyan derece"), ("d_cv", "derece CV"),
       ("log10_d_maks", "$\\log_{10}$ maks. derece"), ("izole_oran", "izole düğüm oranı"), ("C", "sınıf sayısı $C$"),
       ("auc_mi", "metrik = ROC AUC"), ("log10_oz_boyut", "$\\log_{10}$ öznitelik boyutu"), ("oz_yogunluk", "öznitelik yoğunluğu"),
       ("wA_medyan", "$w_A$ (medyan)"), ("wD_medyan", "$w_D$ (medyan)"), ("log_oran_AX_X", "$\\log\\|AX\\|/\\|X\\|$ (medyan)"),
       ("etiket_orani", "train etiket oranı"), ("resnet_val_norm", "ResNet$_{\\mathrm{norm}}$ (yalnız tanı)")]
S = []
for kc, et in KAR:
    ki = f"{num(v(f'E-K-a-{kc}-kismi_i'))}"
    if f"E-K-a-{kc}-kismi_i-ga-alt" in K:
        ki += " " + ga(v(f"E-K-a-{kc}-kismi_i-ga-alt"), v(f"E-K-a-{kc}-kismi_i-ga-ust"))
    S.append(f"{et} & {num(v(f'E-K-a-{kc}-rho_c_hedef'))} & {num(v(f'E-K-a-{kc}-rho_c_i'))} & {ki} & {num(v(f'E-K-a-{kc}-kismi_rakip'))} \\\\\n")
S.append("\\midrule\n")
COK = [("log10_n-d_ort-C-auc_mi", "$\\{\\log n$, $\\bar d$, $C$, AUC$\\}$"), ("wA_medyan-log10_n", "$\\{w_A$, $\\log n\\}$"),
       ("d_ort-d_cv-log10_d_maks", "$\\{\\bar d$, CV, $\\log$ maks$\\}$"),
       ("log10_oz_boyut-oz_yogunluk-auc_mi", "$\\{\\log$ boyut, yoğunluk, AUC$\\}$")]
for kc, et in COK:
    S.append(f"{et} & -- & -- & {num(v(f'E-K-a-coklu-{kc}-kismi_i'))} {ga(v(f'E-K-a-coklu-{kc}-ga-alt'), v(f'E-K-a-coklu-{kc}-ga-ust'))} & "
             f"{num(v(f'E-K-a-coklu-{kc}-kismi_rakip'))} \\\\\n")
yaz("T8a_vekil", tablo(
    "Aile-K keşfi $[X\\|AX]$ için vekil denetimi: etiketsiz graf istatistikleriyle Spearman ve kısmi Spearman $\\rho$ ($n=19$, val). "
    "Betimsel; renk yok.",
    "tab:t8a-vekil", "lcccc",
    "Karıştırıcı $c$ & $\\rho(c,\\Delta^{*})$ & $\\rho(c,\\mathrm{(i)})$ & kısmi (i) [\\%95 GA] & kısmi rakip \\\\\n", S, tabcolsep="4pt",
    notlar="Kısmi (i): $\\rho(\\mathrm{(i)},\\Delta^{*}\\mid c)$; kısmi rakip: $\\rho(\\mathrm{rakip},\\Delta^{*}\\mid c)$. Alt blok: çoklu kontrol kümeleri. GA: graf-bootstrap. $\\log_{10}$ öznitelik boyutunun $\\rho(c,\\Delta^{*})$ değeri "
           "15 karıştırıcı arasından seçilmiş en büyük değerdir (post-hoc; iddia değil)."),
    "tab:t8a")

# ------------------------------------------------------------------------------------------- T8b dışarıda bırakma
S = []
for o, et in (("i", "(i) $[X\\|AX]$, keşif"), ("H02", "H02"), ("rakip", "Rakip train CPM-KR")):
    b = lambda d, a: v(f"E-K-b-{o}-{d}-{a}")  # noqa: E731
    l2d = (f"{num(b('l2o_delta_dag', 'min'), isaret=True)} / {b('l2o_delta_dag', 'pozitif')}"
           if f"E-K-b-{o}-l2o_delta_dag-min" in K else "--")
    S.append(f"{et} & {num(b('lofo_dag', 'min'))} / {num(b('lofo_dag', 'medyan'))} & {num(b('logo_dag', 'min'))} / "
             f"{num(b('logo_dag', 'medyan'))} & {num(b('l2o_dag', 'min'))} / {num(b('l2o_dag', 'q05'))} & {l2d} \\\\\n")
yaz("T8b_disarida", tablo(
    "Aile-K denetimi, dışarıda bırakma: aile (8), tek graf (19) ve graf çifti (171) çıkarıldığında $\\rho_{\\mathrm{val}}$. Betimsel; renk yok.",
    "tab:t8b-disarida", "l YYYY",
    "Öngörücü & LOFO $\\rho$ min / medyan & LOGO $\\rho$ min / medyan & L2O $\\rho$ min / \\%5 & L2O $\\Delta\\rho$ min / $>0$ \\\\\n", S, tabularx=True,
    notlar="L2O $\\Delta\\rho$: öngörücü $\\rho$ $-$ $|\\rho_{\\mathrm{rakip}}|$, 171 çiftte; ikinci değer pozitif çift sayısı."),
    "tab:t8b")

# ------------------------------------------------------------------------------------------- T8c çoklu karşılaştırma
S = [f"Ham (düzeltmesiz) & {num(v('E-K-c-ham-i-p_williams'), 3)} & {num(v('E-K-c-ham-i-p_boot'), 3)} \\\\\n",
     f"Holm, $m=6$ (H01--H04, (i), (ii)) & {num(v('E-K-c-holm6-i-p_williams'), 3)} & {num(v('E-K-c-holm6-i-p_boot'), 3)} \\\\\n",
     f"Bonferroni, $m={v('E-K-c-m-genis')}$ (bütün aday nicelikler) & {num(v('E-K-c-bonf-m_genis_williams'), 3)} & "
     f"{num(v('E-K-c-bonf-m_genis_boot'), 3)} \\\\\n",
     f"Merkezlenmiş max-$|T|$ bootstrap (6 aday) & -- & {num(v('E-K-c-maxT-i-p'), 3)} \\\\\n"]
# Hakem tur 2 N13: başlıktaki düzeltme sayısı satırlardan sayılır (ilk satır düzeltmesiz) — "dört düzeltme" yanlıştı.
_n_duz = {1: "bir", 2: "iki", 3: "üç", 4: "dört", 5: "beş"}[len(S) - 1]
yaz("T8c_catallanma", tablo(
    "Aile-K keşfi (i) $[X\\|AX]$ için çatallanan yollar: rakibe göre $\\Delta\\rho_{\\mathrm{val}}$'nin $p$ değeri, düzeltmesiz ve "
    f"{_n_duz} düzeltme altında. Renk yok.",
    "tab:t8c-catallanma", "lcc",
    "Düzeltme & $p$ (Williams) & $p$ (bootstrap) \\\\\n", S,
    notlar=f"Eşzamanlı \\%95 GA (max-$|T|$): {ga(v('E-K-c-maxT-i-ga-alt'), v('E-K-c-maxT-i-ga-ust'))}. Ön-kayıtlı karar ailesi Aile-D'dir "
           "($m=4$); bu tablo betimseldir."),
    "tab:t8c")

# =========================================================================================== Hakem tur 1 (Faz 5) tabloları
def pfmt(p):
    """Plasebo/bootstrap P: 0 ise çekiliş çözünürlüğü altında."""
    return "$<$0.001" if p == 0 else num(p, 3)


# ------------------------------------------------------------------------------------------- T8d plasebo (M3)
S = [f"Gözlenen (H05) & {v('E-H6-M3-gozlenen-sayi_010')} & {num(v('E-H6-M3-gozlenen-maks'))} & {num(v('E-H6-M3-gozlenen-medyan'), 3)} & "
     f"{num(v('E-H6-M3-gozlenen-H02_delta_degisim'), isaret=True)} & -- \\\\\n", "\\midrule\n"]
for pa, et in (("Pa", "P-a: Planetoid, 3 ile 2 bölünme (H05-eşi; muhafazakâr)"), ("Pc", "P-c: Planetoid bölünme-bootstrap (hafif liberal)"),
               ("Pb", "P-b: 19 graf birden, 60/40 (kıyaslanamaz)$^{a}$")):
    b = lambda bl, a: v(f"E-H6-M3-{pa}-{bl}-{a}")  # noqa: E731
    S.append(f"\\multicolumn{{6}}{{l}}{{{et}}} \\\\\n")
    S.append(f"\\quad plasebo \\%95 & {int(b('sayi_010', 'q95'))} & {num(b('maks_abs', 'q95'))} & {num(b('medyan_abs', 'q95'), 3)} & "
             f"{num(b('H02_delta_degisim', 'q95_abs'))} & {v(f'E-H6-M3-{pa}-kendi_q95_ustu')}/20 \\\\\n")
    S.append(f"\\quad P(gözlenen) & {pfmt(b('sayi_010', 'P_ge_gozlenen'))} & {pfmt(b('maks_abs', 'P_ge_gozlenen'))} & "
             f"{pfmt(b('medyan_abs', 'P_ge_gozlenen'))} & {pfmt(b('H02_delta_degisim', 'P_abs_ge_gozlenen'))} & \\\\\n")
yaz("T8d_plasebo", tablo(
    "Protokol-içi plasebo: H05'in ölçü $\\rho$'larını oynatması ile aynı şemada bölünmelerin yeniden örneklenmesinin ürettiği oynama. "
    "Renk yok.",
    "tab:t8d-plasebo", ">{\\raggedright\\arraybackslash}X ccccc",
    "& $|\\Delta\\rho|\\ge0.10$ & en büyük & medyan & H02$-$rakip & kendi \\%95'ini \\\\\n"
    "Koşul & (ölçü sayısı) & $|\\Delta\\rho|$ & $|\\Delta\\rho|$ & farkının değişimi & aşan ölçü \\\\\n", S, tabularx=True, tabcolsep="4pt",
    # Hakem tur 2 N2: "model tohumu gürültüsü modellenmez" YANLIŞTI. K3'te model tohumu = bölünme indeksi; P-a'nın iki alt kümesi
    # farklı tohumlardan gelir → plasebo tohum gürültüsünü İÇERİR, yalnız bölünme gürültüsünden AYIRAMAZ.
    notlar="P: gözlenen değere eşit ya da büyük plasebo değerlerinin payı (H02 farkı için mutlak değer). Plasebolar mevcut K3 bölünmelerini "
           f"yeniden örnekler (P-a {v('E-H6-M3-Pa-cekilis')} kombinasyon; P-b, P-c {v('E-H6-M3-Pc-cekilis')} çekiliş). K3'te model tohumu "
           "bölünme indeksine eşit olduğundan plasebo bölünme ve tohum gürültüsünü birlikte, ayrıştırmadan içerir. P-a, H05'in beşe beş "
           "karşılaştırması yerine üçe iki alt küme kullandığı için muhafazakârdır. Aile-K, betimsel. "
           "$^{a}$Bütün grafları değiştirir; H05'te yalnız 3 graf değişir."),
    "tab:t8d")

# ------------------------------------------------------------------------------------------- T8e MDE ve aşağı kalmama (M1/M2)
BAS_8E = ("\\multicolumn{5}{l}{\\textit{A. Saptanabilir en küçük $\\Delta\\rho$ (\\%80 güç, $n=19$; benzetim)}} \\\\\n"
          "$r_{xz}$ senaryosu & $\\alpha=0.05$ & $\\alpha=0.05$, 9 bağ & Holm $m=4$ & gereken $\\rho_{xy}$ \\\\\n")
S = []
for sk, et in (("rxz0155", "0.155 (H02 gözlenen)"), ("rxz050", "0.50"), ("rxz0548", "0.548 ((i) gözlenen)"), ("rxz080", "0.80"),
               ("rxz0834", "0.834 (H01 gözlenen)")):
    def mde(a, bg="bag0"):
        x = v(f"E-H6-M1-{sk}-{bg}-{a}")
        return f"$>${num(v(f'E-H6-M1-{sk}-{bg}-maks_delta'), 3)}$^{{a}}$" if x is None else num(x)
    rx = v(f"E-H6-M1-{sk}-rhoxy-gereken")
    S.append(f"\\quad {et} & {mde('mde80_alpha05')} & {mde('mde80_alpha05', 'bag9')} & {mde('mde80_holm_m4')} & "
             f"{('$\\ge$' if sk == 'rxz0155' else '')}{num(rx)} \\\\\n")
S += ["\\midrule\n", "\\multicolumn{5}{l}{\\textit{B. Rakipten kötü olmama: $\\Delta\\rho$ ve \\%90 GA (bootstrap)}} \\\\\n",
      f"Kart & val & gereken marj & test{TEST} & gereken marj \\\\\n"]
uo_val, uo_test = [], []
for h in ("H01", "H02", "H03", "H04"):
    t = lambda hd, a: v(f"E-H6-M1-tost-{h}-{hd}-{a}")  # noqa: E731
    dr = lambda hd: v(f"E-D-{h}-{hd}-delta_rho")  # noqa: E731
    S.append(f"\\quad {h} & {num(dr('val'), isaret=True)} {ga(t('val', 'ga90-alt'), t('val', 'ga90-ust'))} & {num(t('val', 'ustun_olmama_icin_gereken_marj'))} & "
             f"{num(dr('test'), isaret=True)} {ga(t('test', 'ga90-alt'), t('test', 'ga90-ust'))} & {num(t('test', 'ustun_olmama_icin_gereken_marj'))} \\\\\n")
    if t("val", "ustun_olmama_d02"):
        uo_val.append(h)
    if t("test", "ustun_olmama_d02"):
        uo_test.append(h)
yaz("T8e_mde", tablo(
    "Çözünürlük: $n=19$'da \\%80 güçle saptanabilir en küçük $\\Delta\\rho$ ve kartların rakipten kötü olmaması için gereken marj. Renk yok.",
    "tab:t8e-mde", ">{\\raggedright\\arraybackslash}X cccc",
    BAS_8E, S, tabularx=True, tabcolsep="4pt",
    notlar=NOT_TEST + f" A: Gauss kopulası, Williams T2 çift yönlü, $R=4000$, $\\rho_{{zy}}={num(v('E-H6-M1-rho_zy'))}$; 9 bağ: rakibin 9 sıfırı. "
           f"$^{{a}}$Geçerli korelasyon matrisinin izin verdiği en büyük farkta bile güç {num(v('E-H6-M1-rxz0155-bag0-guc-maks'))} "
           f"(Holm {num(v('E-H6-M1-rxz0155-bag0-guc-maks-holm'))}). Gereken $\\rho_{{xy}}=\\rho_{{zy}}+$MDE. B: gereken marj $=-q_{{05}}$; "
           f"$\\delta=0.2$ marjında aşağı kalmama val'de {', '.join(uo_val) if uo_val else 'hiçbir kartta'}, testte "
           f"{', '.join(uo_test) if uo_test else 'hiçbir kartta'} sağlanır. Aile-K, betimsel."),
    "tab:t8e")

# ------------------------------------------------------------------------------------------- T9 (Ek) ön-kayıtlı ikincil analizler (B1)
KART = ("H01", "H02", "H03", "H04")


def vt(i_val, i_test, d=2, isaret=False):
    a, b = (K.get(i_val), K.get(i_test))
    if a is None or b is None:
        return "--"
    return f"{num(v(i_val), d, isaret)}/{num(v(i_test), d, isaret)}"


def evh(x):
    return "evet" if x else "hayır"  # tablo hücresinde boşluksuz "a/b" birleştirilir


S = ["\\multicolumn{6}{l}{\\textit{A. Alternatif hedef ve korelasyonlar: katsayı (val/test$^{\\dagger}$)}} \\\\\n"]
A_SAT = [("S1: $\\Delta_{\\mathrm{GCN}}$, $\\rho$", "S1-rho", "S1-rho"), ("S2: $\\Delta_{\\mathrm{SAGE}}$, $\\rho$", "S2-rho", "S2-rho"),
         ("S3: $\\Delta^{*}_{\\mathrm{norm}}$, $\\rho$", "S3-rho", "S3-rho"), ("Yalnız acc (16)", "yacc-rho", "yacc-rho"),
         ("Pearson $r$", "pearson-rho", "pearson-rho"), ("Kendall $\\tau$", "kendall-rho", "kendall-rho"),
         ("10-split ort.$^{a}$, $\\rho$", "10split-rho", "10split-rho")]
for et, kk, kr in A_SAT:
    hucre = [vt(f"E-S7-{h}-val-{kk}", f"E-S7-{h}-test-{kk}") for h in KART]
    hucre.append(vt(f"E-S7-rakip-val-{kr}", f"E-S7-rakip-test-{kr}"))
    S.append(f"\\quad {et} & " + " & ".join(hucre) + " \\\\\n")
S.append("\\quad Split-içi ort., $\\rho$ & " + " & ".join(vt(f"E-D-{h}-val-split_rho_ort", f"E-D-{h}-test-split_rho_ort") for h in KART)
         + f" & {vt('E-S7-rakip-val-split-rho', 'E-S7-rakip-test-split-rho')} \\\\\n")
S.append("\\addlinespace[2pt]\n\\multicolumn{6}{l}{\\textit{B. Rakibe ya da alternatif rakibe göre farkın \\%95 GA'sı$^{b}$ (son sütun: hedef)}} \\\\\n")
for et, al, us in (("Pearson $\\Delta r$", "pearson-delta_ga_alt", "pearson-delta_ga_ust"),
                   ("Kendall $\\Delta\\tau$", "kendall-delta_ga_alt", "kendall-delta_ga_ust"),
                   ("Aile-blok $\\Delta\\rho$", "aileblok-ga_alt", "aileblok-ga_ust"),
                   ("$\\Delta\\rho$, tam GNB", "vsgnb-ga_alt", "vsgnb-ga_ust"),
                   ("$\\Delta\\rho$, maks-$R$", "vsRmaks-delta_ga_alt", "vsRmaks-delta_ga_ust")):
    for hd, hed in (("val", "val"), ("test", f"test{TEST}")):
        hucre = [ga(v(f"E-S7-{h}-{hd}-{al}"), v(f"E-S7-{h}-{hd}-{us}")).replace(", ", ",\\,") for h in KART]
        S.append(f"\\quad {et if hd == 'val' else ''} & " + " & ".join(hucre) + f" & {hed} \\\\\n")
S.append("\\addlinespace[2pt]\n\\multicolumn{6}{l}{\\textit{C. Kalibrasyon ve sağlamlık nitelikleri (val/test$^{\\dagger}$)}} \\\\\n")
S.append("\\quad LOO MAE [pp] & " + " & ".join(vt(f"E-D-{h}-val-loo_mae", f"E-D-{h}-test-loo_mae") for h in KART)
         + f" & {vt('E-S7-rakip-val-loo_mae', 'E-S7-rakip-test-loo_mae')} \\\\\n")
# Hakem tur 2 N13: "6/7" (val/test) ile dipnottaki "/8" kesir gibi okunuyordu → hücre "val; test" ve her biri "/aile sayısı".
# Kaynak doğrulandı: karar_H0x.json.lofo_pozitif (val) ve karar_H0x_K5test.json.lofo_pozitif (test); H01 = 6 (webkb, platonov-yeni
# Δρ<0) ve 7 (webkb Δρ<0), 8 aileden. Aile sayısı defterden (E-GRF-*-aile farklı değerleri).
N_AILE = len({K[f"E-GRF-{g}-aile"]["deger"] for g in GRAFLAR})
S.append("\\quad LOFO$^{c}$ (val; test$^{\\dagger}$) & "
         + " & ".join(f"{v(f'E-D-{h}-val-lofo_pozitif')}/{N_AILE}; {v(f'E-D-{h}-test-lofo_pozitif')}/{N_AILE}" for h in KART)
         + " & ref. \\\\\n")
S.append("\\quad Aile sağlam & " + " & ".join(f"{evh(v(f'E-D-{h}-val-aile_saglam'))}/{evh(v(f'E-D-{h}-test-aile_saglam'))}" for h in KART)
         + " & ref. \\\\\n")
S.append("\\quad Split sağlam & " + " & ".join(f"{evh(v(f'E-D-{h}-val-split_saglam'))}/{evh(v(f'E-D-{h}-test-split_saglam'))}" for h in KART)
         + " & ref. \\\\\n")
for h in KART:  # H04'te 10-split yok: kaydı defterde (E-S7-H04-*-10split-yok) — tabloda '--'
    if f"E-S7-{h}-val-10split-yok" in K:
        v(f"E-S7-{h}-val-10split-yok")
yaz("T9_ikincil", tablo(
    "Ön-kayıtlı ikincil ve duyarlılık analizleri (analiz planında önceden belirlenmiş): dört Aile-D kartı ve rakip train CPM-KR. Betimsel; renk yok.",
    "tab:t9-ikincil", ">{\\raggedright\\arraybackslash}X ccccc",
    "Analiz & H01 & H02 & H03 & H04 & Rakip \\\\\n", S, tabularx=True, tabcolsep="2.5pt",
    notlar=NOT_TEST + " Hiçbir ikincil analiz bir kartın kararını değiştirmez (betimsel). "
                      "$^{a}$Çapraz-split kanalı: graf ortalaması bir split'in train etiketiyle başka split'in val düğümlerini görebilir; doğrulayıcı "
                      "değildir. $^{b}$Nokta tahminleri: Pearson/Kendall için A panelindeki katsayı farkı, diğerleri kanıt defterinde; maks-$R$: her "
                      "bootstrap örneğinde 20 rakip ölçünün maksimumu (çok muhafazakâr). $^{c}$" f"{N_AILE} aile-dışarıda-bırakmadan $\\Delta\\rho>0$ olanların sayısı, val ve test için ayrı ayrı. H04 öngörücüsü yalnız $S_g$ split'lerinde hesaplandı (--). "
                      f"Sabit taban LOO MAE {num(v('E-S7-sabit-val-loo_mae'))}/{num(v('E-S7-sabit-test-loo_mae'))} pp; LOO MAE'nin rakipten küçük "
                      "olması yalnız TUT alan kart için kalibrasyon niteliğidir, hiçbir kart TUT almadı. ref.: rakibin kendisiyle farkı tanımsız."),
    "tab:t9")

# ------------------------------------------------------------------------------------------- T10 rakip ölçü replikasyonu (B2)
def kat(p):
    return "0" if p < 0.05 else ("1" if p > 0.95 else "B")


S = []
for a, at in AILE_SIRA:
    gs = [g for g in GRAFLAR if K[f"E-GRF-{g}-aile"]["deger"] == a]
    S.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{at}}}}} \\\\\n")
    for g in gs:
        hc = []
        for ol in ("h_kr", "h_gnb"):
            biz = v(f"E-OLC-tam-{g}-{ol}")
            hc.append(num(biz))
            for kay, onek in (("zheng", "L-ZHENG24-T3"), ("luan", "L-LUAN23-T1")):
                lid = f"{onek}-{g}-{ol}"
                if lid not in K:
                    hc.append("--")
                    continue
                lv = v(lid)
                es = v(f"E-REP2-{g}-{ol}-{kay}")
                assert es == (kat(biz) == kat(lv))
                hc.append(num(lv) + ("" if es else "$^{\\times}$"))
        oz = f"E-H6-B2-{g}-ozdongu-luan"
        hc.append(str(v(oz)) if oz in K else "--")
        S.append(f"\\quad {g} & " + " & ".join(hc) + " \\\\\n")
S.append("\\midrule\n")
S.append(f"Karar eşleşmesi (bizim) & & {v('E-REP2-h_kr-zheng-eslesen')}/{v('E-REP2-h_kr-zheng-n')} & {v('E-REP2-h_kr-luan-eslesen')}/{v('E-REP2-h_kr-luan-n')} & "
         f"& {v('E-REP2-h_gnb-zheng-eslesen')}/{v('E-REP2-h_gnb-zheng-n')} & {v('E-REP2-h_gnb-luan-eslesen')}/{v('E-REP2-h_gnb-luan-n')} & \\\\\n")
S.append(f"Luan ile Zheng arasında & & \\multicolumn{{2}}{{c}}{{{v('E-REP2-h_kr-luanzheng-eslesen')}/{v('E-REP2-h_kr-luan-n')}}} & & "
         f"\\multicolumn{{2}}{{c}}{{{v('E-REP2-h_gnb-luanzheng-eslesen')}/{v('E-REP2-h_gnb-luan-n')}}} & \\\\\n")
yaz("T10_olcu_replikasyon", tablo(
    "Rakip ölçü replikasyonu: tam-mod CPM-KR ve CPM-GNB değerlerimiz ile yayımlanmış değerler (p-değeri ölçeği). Renk yok; "
    "$^{\\times}$ karar düzeyinde ayrışma.",
    "tab:t10-olcu-replikasyon", "lccccccc",
    "& \\multicolumn{3}{c}{CPM-KR ($h_{\\mathrm{KR}}$)} & \\multicolumn{3}{c}{CPM-GNB ($h_{\\mathrm{GNB}}$)} & \\\\\n"
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
    "Graf & Bizim & Zheng & Luan & Bizim & Zheng & Luan & Öz-döngü \\\\\n", S, tabcolsep="3.5pt",
    # Hakem tur 2 N14: skor tanımı Yöntem'deki eq:cpm ile AYNI ifade (Welch t-testinin çift yönlü p'si, çoğunluk yönüne göre
    # katlanmış); Luan vd.'nin tek yönlü p'siyle denkliği yalnız koşullu olarak anılır.
    notlar="Zheng: kaynak çalışmanın~\\cite{zheng_2024_missing} ekindeki 3. tablo (19 graf); Luan: kaynak çalışmanın~\\cite{luan_2023_when} 1. tablosu (7 ortak graf). "
           "Ölçek: Denklem~(\\ref{eq:cpm})'teki CPM skoru $h$, yani $a_{\\phi}(r)$ ile $a_X(r)$ doğruluk dizilerini karşılaştıran Welch "
           "$t$-testinin çift yönlü $p$ değerinin yöne göre katlanmış biçimi: tekrarların çoğunluğunda $a_{\\phi}(r)>a_X(r)$ ise $1-p/2$, aksi hâlde "
           "$p/2$; iki ondalık. Çoğunluk yönü ortalama farkın işaretiyle aynı olduğunda bu, Luan vd.'nin tek yönlü $p$'sine ($H_0$: toplanmış "
           "öznitelikle doğruluk $\\ge$ ham öznitelikle doğruluk) denktir. Karar eşiği "
           "(Luan vd. Ek H): $p<0.05$ $\\to$ 0, $p>0.95$ $\\to$ 1, arası belirsiz. Bizim değerler tam-mod (tüm etiketli düğümler); ana rakip olan "
           "eğitim-modu yalnız örnekleme havuzunu daraltır ve literatür karşılığı yoktur. Luan'ın resmî koduyla tek önişleme farkı öz-döngülerdir: "
           "ham dosyadaki öz-döngüler orada korunur, bizde çıkarılır (son sütun: düğüm sayısı); köşegen dışı komşuluk 7/7 grafta özdeştir. "
           "$h_{\\mathrm{agg}}$ iki kaynakla da eşleşmedi (tanım farkı; kaynaklar da birbiriyle uyuşmuyor)."),
    "tab:t10")

(WS / "evidence" / "tables" / "_kullanilan_kanit.json").write_text(json.dumps(KULLANILAN, ensure_ascii=False, indent=1), encoding="utf-8")
print({k: len(x) for k, x in KULLANILAN.items()})
