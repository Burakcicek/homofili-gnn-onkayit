# -*- coding: utf-8 -*-
"""Kanıt defteri üreticisi — evidence/evidence.json (evidence-contract.md şeması).

Her kayıt yazılımın GERÇEK çıktısından okunur (kaynak_dosya + kaynak_konum). Sayılar TAM değerle saklanır; "sunum" alanı
makalede kullanılacak yuvarlanmış biçimdir (ρ/Δρ/GA iki ondalık — BLAS/pinv duyarlılığı ±0.03; p üç ondalık; güç iki ondalık).
Türetilmiş kayıtlar ("tur": "turetim") figures/scripts/*.py tarafından evidence/derived/*.json'a yazılan ve kaynakla doğrulanan
hesaplardan gelir; formülleri notes/derivations.md'dedir. Literatür değerleri kaynak="literatur" + atif (paper/references.bib).

İstatistik aileleri yeniden adlandırıldı (figür adlarıyla çakışmasın diye):
  Aile-D = doğrulayıcı, ön-kayıtlı (ANALIZ-PLANI "F3": H01–H04) · Aile-P = protokol ("F4": H05) · Aile-K = keşif ("F5": ablasyonlar)
Test hedefi her kayıtta "test (kör değil)" diye işaretlenir.

Çalıştırma: <DW>\\env\\.venv\\Scripts\\python.exe evidence\\scripts\\build_evidence.py   (önce figures/scripts/f*.py)
Önceki defterde "durum": "terk" işaretli kayıtlar korunur (evidence-contract).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "figures" / "scripts"))
from ortak import DW, HA, SON, np, oku_json, pd, rel  # noqa: E402

KOK = WS.parents[1]
CACHE = KOK / "codebase_cache" / "7_6_homofili_a641e4c73a"
DER = WS / "evidence" / "derived"
CIPA = DW / "notlar" / "literatur-cipa.md"

KAYIT: list[dict] = []
_ids: set[str] = set()


def sun(v, tip):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    if tip == "rho":
        s = f"{v:.2f}"
    elif tip == "rho3":  # 0.025 adımlı benzetim ızgarası değerleri (ör. maks_delta 0.425): iki ondalık bilgi kaybettirir
        s = f"{v:.3f}"
    elif tip == "p":
        s = f"{v:.3f}"
    elif tip == "guc":
        s = f"{v:.2f}"
    elif tip == "pp1":
        s = f"{v:.1f}"
    elif tip == "pp2":
        s = f"{v:.2f}"
    elif tip == "int":
        s = f"{int(round(v))}"
    elif tip == "h":
        s = f"{v:.2f}"
    elif tip == "oran":
        s = f"{v:.3f}"
    else:
        s = str(v)
    return s.replace("-0.00", "0.00") if s in ("-0.00", "-0.000") else s


def ekle(id_, metrik, yontem, veri_seti, deger, kaynak_dosya, kaynak_konum, *, tip="rho", birim="", aile=None, hedef=None,
         kaynak="yazilim", atif=None, tur="olcum", turetim=None, uyari=None, notlar=None):
    assert id_ not in _ids, id_
    _ids.add(id_)
    if isinstance(deger, (np.floating, np.integer)):
        deger = deger.item()
    if isinstance(deger, (bool, np.bool_)):
        deger = bool(deger)
        sunum = "evet" if deger else "hayır"
    elif isinstance(deger, (int, float)):
        sunum = sun(float(deger), tip)
    else:
        sunum = str(deger)
    k = dict(id=id_, metrik=metrik, yontem=yontem, veri_seti=veri_seti, deger=deger, birim=birim, sunum=sunum,
             kaynak=kaynak, kaynak_dosya=kaynak_dosya, kaynak_konum=kaynak_konum, atif=atif, durum="gecerli", tur=tur)
    if aile:
        k["aile"] = aile
    if hedef:
        k["hedef"] = hedef
    if turetim:
        k["turetim"] = turetim
    if uyari:
        k["uyari"] = uyari
    if notlar:
        k["notlar"] = notlar
    KAYIT.append(k)


def satir_bul(p: Path, desen: str) -> int:
    for i, s in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if re.search(desen, s):
            return i
    raise SystemExit(f"{p.name}: '{desen}' bulunamadı")


HEDEF_V, HEDEF_T, HEDEF_H5 = "val", "test (kör değil)", "H05 protokolü (val)"
U_I = ("I-aşırı etki / İNCELE ruhu: |ρ_val| ≥ 0.80 eşiği (literatur-cipa §5) aşıldı; Pearson 0.90, Zheng 2024 h_KR "
       "Pearson 0.36'nın ≈2.5 katı. Şüpheci denetim (k5_abl_i_denetim.json a–e) sızıntı/vekil/kaldıraç bulmadı; seçim "
       "düzeltmeli p 0.056–0.36 → KEŞİF statüsü, TUT değil; 'önerilen yöntem' diye sunulamaz.")
U_BLAS = ("G5 (aynı matematik, farklı sonuç): CPM-KR pinv kötü koşullu, BLAS iş parçacığı sayısı 3. ondalığı oynatıyor "
          "(roman-empire s0 0.44732/0.44813/0.44742; günlük satır 79). Tüm hesaplar BLAS=2; ρ iki ondalıkla sunulur (±0.03).")

# =============================================================================================== 0. meta
DEN = dict(
    donanim="tek NVIDIA GTX 1650 Ti 4 GB (sürücü 512.89), Intel i7-10750H, 15.8 GB RAM, Windows 10; AMP yok",
    yazilim="Python 3.12.10, torch 2.7.1+cu118, torch_geometric 2.8.1, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.0.6",
    tarih="2026-10-14 … 2026-10-19 (K5 test kilidi 2026-10-19 19:41:40)",
    tekrar_sayisi="graf başına 5 split (roman-empire, minesweeper 10); seed = split; öngörücüler split başına deterministik (100 iç tekrar)",
    kosul=("Platonov vd. ICLR 2023 protokolü (resmî kod a431395 PyG portu), 1000 adım, en iyi val adımı; ana hedef 315 koşum "
           "(k3-baseline-v4, aşama 3, rc=0); CPU hesapları OMP/MKL/OPENBLAS=2"),
    yazilim_yolu="<DW> = deney_workspace/7-6-homofili",
    kaynak="evidence/software_manifest.md 'Genel Bakış' (env/ortam-yerel.md, env/requirements.lock, rakip/KURULUM.md §1–3)",
    istatistik_aileleri={"Aile-D": "doğrulayıcı, ön-kayıtlı (ANALIZ-PLANI F3: H01–H04; Holm m=4)",
                         "Aile-P": "protokol (ANALIZ-PLANI F4: H05)", "Aile-K": "keşif (ANALIZ-PLANI F5: H02 ablasyonları; karar yok)"},
    test_beyani="Δ*_test K3 replikasyonunda ve K3.5'te görüldü → test KÖR DEĞİL; kararlar yalnız val'den (karar.md §1).",
    sunum_kurali="ρ, Δρ, GA iki ondalık (defterde tam değer); p üç ondalık; güç iki ondalık; Δ* [pp] bir/iki ondalık",
)

# =============================================================================================== 1. replikasyon (T1)
REP = SON / "replikasyon.md"
rep_satir = REP.read_text(encoding="utf-8").splitlines()
G = pd.read_csv(HA / "delta_graf.csv").set_index("graf")
REP_ANAH = {"SAGE roman-empire acc": ("sage", "roman-empire", "sage_test", "Tablo 4"),
            "ResNet roman-empire acc": ("resnet", "roman-empire", "resnet_test", "Tablo 4"),
            "GCN minesweeper AUC": ("gcn", "minesweeper", "gcn_test", "Tablo 4"),
            "ResNet minesweeper AUC": ("resnet", "minesweeper", "resnet_test", "Tablo 4"),
            "GCN chameleon-filtered acc (yalnız bilgi)": ("gcn", "chameleon-filtered", "gcn_test", "Tablo 2")}
LIT_SATIR = {"sage": satir_bul(CIPA, r"^\| SAGE \| 85\.74"), "resnet": satir_bul(CIPA, r"^\| ResNet \(MLP\) \| 65\.88"),
             "gcn": satir_bul(CIPA, r"^\| GCN \| 73\.69"), "gcn-ch": satir_bul(CIPA, r"^\| GCN \| 39\.47")}
n_rep = 0
for i, s in enumerate(rep_satir, 1):
    m = re.match(r"\|\s*([^|]+?)\s*\|\s*([\d.]+) ± ([\d.]+) \((\d+)\)\s*\|\s*([\d.]+)(?: ± ([\d.]+))?(?:–([\d.]+))?[^|]*\|\s*±([\d.]+)\s*\|\s*(\S+)", s)
    if m and m.group(1) in REP_ANAH:
        ad = m.group(1)
        model, graf, kol, tab = REP_ANAH[ad]
        ort, std, n = float(m.group(2)), float(m.group(3)), int(m.group(4))
        assert abs(round(float(G.loc[graf, kol]), 2) - ort) <= 0.006, (ad, G.loc[graf, kol])
        kk = f"{model}-{graf}"
        konum = f"satır {i}, '{ad}'"
        ekle(f"E-REP-{kk}-ort", "test skoru ort [%]", model, graf, ort, rel(REP), konum + " sütun 'Bizim'", tip="pp2", birim="%",
             aile="replikasyon", hedef="test (replikasyon kapısı)", notlar=f"delta_graf.csv {kol} ile çapraz doğrulandı")
        ekle(f"E-REP-{kk}-std", "test skoru std [%]", model, graf, std, rel(REP), konum, tip="pp2", birim="%", aile="replikasyon")
        ekle(f"E-REP-{kk}-n", "split sayısı", model, graf, n, rel(REP), konum, tip="int", aile="replikasyon")
        ekle(f"E-REP-{kk}-tol", "tolerans [%]", model, graf, float(m.group(8)), rel(REP), konum + " sütun 'Tolerans'",
             tip="pp2", birim="%", aile="replikasyon", notlar="tek değerli literatür → 2σ (literatur-cipa §3c)")
        ekle(f"E-REP-{kk}-karar", "replikasyon kararı", model, graf, m.group(9), rel(REP), konum, tip="str", aile="replikasyon")
        lit = float(m.group(5))
        ekle(f"L-REP-{kk}-ort", "literatür test skoru [%]", model, graf, lit, rel(CIPA), f"satır {LIT_SATIR['gcn-ch' if graf == 'chameleon-filtered' else model]} ({tab}, sütun {graf})",
             tip="pp2", birim="%", kaynak="literatur", atif="platonov_2023_critical",
             notlar=f"Platonov vd. 2023 ICLR {tab}; aynı protokol/kod (a431395) → replikasyon kapısı karşılaştırması")
        if m.group(6):
            ekle(f"L-REP-{kk}-std", "literatür std [%]", model, graf, float(m.group(6)), rel(CIPA), f"{tab}", tip="pp2", birim="%",
                 kaynak="literatur", atif="platonov_2023_critical")
        if m.group(7):
            ekle(f"L-REP-{kk}-ust", "literatür üst değer [%]", model, graf, float(m.group(7)), rel(CIPA),
                 f"satır {satir_bul(CIPA, 'Luo 41.31')}", tip="pp2", birim="%", kaynak="literatur", atif="luo_2024_classic",
                 notlar="Luo vd. 2024 Tablo 3 (41.31±3.05); aralık alt ucu Platonov 2023 Tablo 2 (40.89)")
        ekle(f"E-REP-{kk}-fark", "|bizim − literatür| [%]", model, graf, abs(ort - lit), rel(REP), konum, tip="pp2", birim="%",
             aile="replikasyon", tur="turetim", turetim=f"|E-REP-{kk}-ort − L-REP-{kk}-ort|")
        n_rep += 1
    m2 = re.match(r"\|\s*Türetilmiş fark SAGE−ResNet roman-empire\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*±([\d.]+)\s*\|\s*(\S+)", s)
    if m2:
        konum = f"satır {i}, 'Türetilmiş fark'"
        ekle("E-REP-fark-sage-resnet-roman", "SAGE − ResNet test farkı [pp]", "SAGE−ResNet", "roman-empire", float(m2.group(1)),
             rel(REP), konum, tip="pp2", birim="pp", aile="replikasyon")
        ekle("L-REP-fark-sage-resnet-roman", "literatür SAGE − ResNet [pp]", "SAGE−ResNet", "roman-empire", float(m2.group(2)),
             rel(CIPA), f"satır {satir_bul(CIPA, 'gap_sage_resnet_roman_empire')}", tip="pp2", birim="pp", kaynak="literatur",
             atif="platonov_2023_critical", tur="turetim", turetim="85.74 − 65.88 (Platonov 2023 ICLR Tablo 4)")
        ekle("E-REP-fark-tol", "tolerans [pp]", "SAGE−ResNet", "roman-empire", float(m2.group(3)), rel(REP), konum, tip="pp2",
             birim="pp", aile="replikasyon", notlar="2·sqrt(0.67²+0.38²)")
        ekle("E-REP-fark-karar", "replikasyon kararı", "SAGE−ResNet", "roman-empire", m2.group(4), rel(REP), konum, tip="str", aile="replikasyon")
assert n_rep == 5, n_rep
OR = pd.read_csv(SON / "olcu-replikasyon.csv")
ekle("E-REP-olcu-yesil", "ölçü replikasyonu YEŞİL sayısı", "homofili ölçüleri", "K1 kontrolleri", int((OR.durum == "YEŞİL").sum()),
     rel(SON / "olcu-replikasyon.csv"), "sütun durum = YEŞİL sayımı", tip="int", aile="replikasyon")
ekle("E-REP-olcu-toplam", "ölçü replikasyonu kontrol sayısı", "homofili ölçüleri", "K1 kontrolleri", int(len(OR)),
     rel(SON / "olcu-replikasyon.csv"), "satır sayısı", tip="int", aile="replikasyon",
     notlar="4 KIRMIZI önişleme farkı olarak teşhis edildi (olcu-replikasyon.md; günlük satır 76–77)")

# =============================================================================================== 2. graflar (T2, T2b)
DM = DW / "data" / "data_manifest.md"
dm = DM.read_text(encoding="utf-8").splitlines()
sema = {}
for i, s in enumerate(dm, 1):
    m = re.match(r"\|\s*([a-z-]+)\s*\|\s*([a-z0-9-]+) \*\*\(varsayılan\)\*\*\s*\|[^|]*\|\s*(\d+)\s*\|", s)
    if m:
        sema[m.group(1)] = (m.group(2), int(m.group(3)), i)
O = oku_json(HA / "ozet.json")
for g in G.index:
    r = G.loc[g]
    kd = rel(HA / "delta_graf.csv")
    kn = f"satır graf={g}"
    ekle(f"E-GRF-{g}-n", "düğüm sayısı", "—", g, int(r.n), kd, kn + ", sütun n", tip="int", aile="betimsel")
    ekle(f"E-GRF-{g}-m", "yönsüz kenar sayısı", "—", g, int(r.kenar_yonsuz), kd, kn + ", sütun kenar_yonsuz", tip="int", aile="betimsel")
    ekle(f"E-GRF-{g}-dort", "ortalama derece", "—", g, float(r.ort_derece), kd, kn + ", sütun ort_derece", tip="pp1", aile="betimsel")
    ekle(f"E-GRF-{g}-C", "sınıf sayısı", "—", g, int(r.C), kd, kn + ", sütun C", tip="int", aile="betimsel")
    ekle(f"E-GRF-{g}-oz", "öznitelik boyutu", "—", g, int(r.oznitelik), kd, kn + ", sütun oznitelik", tip="int", aile="betimsel")
    ekle(f"E-GRF-{g}-etiket", "train etiket oranı", "—", g, float(r.etiket_orani), kd, kn + ", sütun etiket_orani", tip="oran", aile="betimsel")
    ekle(f"E-GRF-{g}-metrik", "metrik", "—", g, str(r.metrik), kd, kn + ", sütun metrik", tip="str", aile="betimsel")
    ekle(f"E-GRF-{g}-aile", "graf ailesi", "—", g, str(r.aile), kd, kn + ", sütun aile", tip="str", aile="betimsel")
    ekle(f"E-GRF-{g}-nsplit", "Δ* için split sayısı |S_g|", "—", g, int(r.n_split), kd, kn + ", sütun n_split", tip="int", aile="betimsel")
    sm, ns, sl = sema[g]
    ekle(f"E-GRF-{g}-sema", "varsayılan split şeması", "—", g, sm, rel(DM), f"satır {sl}", tip="str", aile="betimsel")
    # hedef Δ*
    ekle(f"E-DST-{g}-val", "Δ*_val [pp]", "m*−ResNet", g, float(r.d_best_val), kd, kn + ", sütun d_best_val", tip="pp1", birim="pp",
         hedef=HEDEF_V)
    ekle(f"E-DST-{g}-test", "Δ*_test [pp]", "m*−ResNet", g, float(r.d_best_test), kd, kn + ", sütun d_best_test", tip="pp1", birim="pp",
         hedef=HEDEF_T, notlar=("ortalama tam 0.000: split farkları +5.41, +5.41, 0, −5.41, −5.41 (delta_split.csv); tesadüfi "
                                "simetri, bit-düzeyi özdeşlik değil") if g == "texas" else None)
    ekle(f"E-DST-{g}-test-std", "Δ*_test split std [pp]", "m*−ResNet", g, float(r.d_best_test_std), kd, kn + ", sütun d_best_test_std",
         tip="pp1", birim="pp", hedef=HEDEF_T)
    ekle(f"E-DST-{g}-val-std", "Δ*_val split std [pp]", "m*−ResNet", g, float(r.d_best_val_std), kd, kn + ", sütun d_best_val_std",
         tip="pp1", birim="pp", hedef=HEDEF_V)
    ekle(f"E-DST-{g}-p", "split-eşli t-testi p (Δ*_test)", "m*−ResNet", g, float(r.p_dbest_test_t), kd, kn + ", sütun p_dbest_test_t",
         tip="p", hedef=HEDEF_T)
    ekle(f"E-DST-{g}-mstar", "m* (val ile seçilen GNN)", "—", g, O["gnn_secim"][g], rel(HA / "ozet.json"), f"gnn_secim.{g}", tip="str")
Z = oku_json(SON / "k5_test_ozet.json")
gd = Z["graf_duzeyi"]
KZ = rel(SON / "k5_test_ozet.json")
for a, tip, h in (("n_pozitif_val", "int", HEDEF_V), ("n_pozitif_test", "int", HEDEF_T), ("n_p_t_test_lt_005", "int", HEDEF_T),
                  ("spearman_val_test", "rho", None), ("pearson_val_test", "rho", None), ("ort_val", "pp2", HEDEF_V),
                  ("ort_test", "pp2", HEDEF_T), ("ort_val_eksi_test", "pp2", None)):
    ekle(f"E-DST-ozet-{a}", a, "m*−ResNet", "19 graf", gd[a], KZ, f"graf_duzeyi.{a}", tip=tip, hedef=h,
         birim="pp" if a.startswith("ort") else "")
ekle("E-DST-ozet-sage", "m* = SAGE graf sayısı", "—", "19 graf", sum(v == "sage" for v in O["gnn_secim"].values()),
     rel(HA / "ozet.json"), "gnn_secim sayımı", tip="int", notlar="hata-analizi.md metnindeki 15/19 yanlış; ozet.json esastır (Ü2)")
ekle("E-DST-ozet-gcn", "m* = GCN graf sayısı", "—", "19 graf", sum(v == "gcn" for v in O["gnn_secim"].values()),
     rel(HA / "ozet.json"), "gnn_secim sayımı", tip="int")
for mod, L in (("resnet", 3), ("sage", 5), ("gcn", 1)):
    ekle(f"E-KAT-{mod}", "katman sayısı L (val kuralı)", mod, "17 graf (minesweeper GCN L=2)", O["katman"][f"cora|{mod}"][0],
         rel(HA / "ozet.json"), f"katman.<graf>|{mod}", tip="int")
ekle("E-KAT-gcn-minesweeper", "katman sayısı L", "gcn", "minesweeper", O["katman"]["minesweeper|gcn"][0], rel(HA / "ozet.json"),
     "katman.minesweeper|gcn", tip="int")
ekle("E-KOS-ana", "Δ*'a giren koşum sayısı", "ResNet/GCN/SAGE", "19 graf", O["kosum_ana"], rel(HA / "ozet.json"), "kosum_ana", tip="int")
ekle("E-KOS-gat-a3", "aşama-3 GAT koşumu", "GAT", "19 graf", O["gat_asama3"], rel(HA / "ozet.json"), "gat_asama3", tip="int",
     notlar="GAT yalnız aşama 1–2 duman/tarama; Δ*'a girmez")
ekle("E-KOS-gat-diger", "aşama 1–2 GAT koşumu", "GAT", "duman/tarama", len(O["gat_diger"]), rel(HA / "ozet.json"), "gat_diger uzunluğu", tip="int")

# =============================================================================================== 3. rakip ölçüler (T3)
T = pd.read_csv(SON / "k5_test_tablo.csv").set_index("olcu")
KOR = pd.read_csv(HA / "korelasyon.csv")
for olcu in [o for o in T.index if T.loc[o, "aile"] == "R"]:
    mod, ad = olcu.split(":")
    rv, rt = float(T.loc[olcu, "rho_val"]), float(T.loc[olcu, "rho_test"])
    kv = KOR[(KOR["mod"] == mod) & (KOR.olcu == ad) & (KOR.hedef == "d_best_val")].iloc[0]
    kt = KOR[(KOR["mod"] == mod) & (KOR.olcu == ad) & (KOR.hedef == "d_best_test")].iloc[0]
    assert abs(kv.spearman - rv) < 1e-9 and abs(kt.spearman - rt) < 1e-9, olcu
    ui = U_BLAS if ad in ("h_kr", "h_gnb") else None
    if olcu == "train:h_kr":
        ui = (ui + " | Doygunluk: train h_KR 19 grafın 9'unda tam 0 (bağlı sıralar; tahlil-tur1.md §1).")
    for hd, rr, kk, etk in (("val", rv, kv, HEDEF_V), ("test", rt, kt, HEDEF_T)):
        ekle(f"E-RKP-{mod}-{ad}-{hd}-rho", f"Spearman ρ(ölçü, Δ*_{hd})", olcu, "19 graf", rr, rel(SON / "k5_test_tablo.csv"),
             f"satır olcu={olcu}, sütun rho_{hd}", aile="rakip", hedef=etk, uyari=ui)
        ekle(f"E-RKP-{mod}-{ad}-{hd}-ga-alt", "ρ %95 GA alt (graf-bootstrap B=5000)", olcu, "19 graf", float(kk.spearman_ga_alt),
             rel(HA / "korelasyon.csv"), f"mod={mod}, olcu={ad}, hedef=d_best_{hd}, sütun spearman_ga_alt", aile="rakip", hedef=etk)
        ekle(f"E-RKP-{mod}-{ad}-{hd}-ga-ust", "ρ %95 GA üst", olcu, "19 graf", float(kk.spearman_ga_ust),
             rel(HA / "korelasyon.csv"), f"mod={mod}, olcu={ad}, hedef=d_best_{hd}, sütun spearman_ga_ust", aile="rakip", hedef=etk)
    ekle(f"E-RKP-{mod}-{ad}-val-pearson", "Pearson r(ölçü, Δ*_val)", olcu, "19 graf", float(kv.pearson), rel(HA / "korelasyon.csv"),
         f"mod={mod}, olcu={ad}, hedef=d_best_val, sütun pearson", aile="rakip", hedef=HEDEF_V)
dum = oku_json(SON / "karar_duman.json")["karsilastirma"]
KD = rel(SON / "karar_duman.json")
ekle("E-RKP-duman-rho", "duman: train h_KR ρ_val (K3.5'i yeniden üretim)", "train:h_kr", "19 graf", dum["rho"]["yeni"], KD,
     "karsilastirma.rho.yeni", aile="rakip", hedef=HEDEF_V, notlar=f"K3.5 dosyasıyla fark {dum['rho']['fark']:.1e}")
ekle("E-RKP-loo-mae", "LOO-izotonik MAE [pp]", "train:h_kr", "19 graf", dum["loo_mae"]["yeni"], KD, "karsilastirma.loo_mae.yeni",
     tip="pp2", birim="pp", aile="rakip", hedef=HEDEF_V)
ekle("E-RKP-loo-mae-sabit", "LOO MAE sabit taban [pp]", "sabit (ortalama)", "19 graf", dum["loo_mae_sabit"]["yeni"], KD,
     "karsilastirma.loo_mae_sabit.yeni", tip="pp2", birim="pp", aile="rakip", hedef=HEDEF_V)
ekle("E-RKP-loo-karar", "LOGO işaret kararı doğru (/19)", "train:h_kr", "19 graf", dum["loo_karar"]["yeni"], KD,
     "karsilastirma.loo_karar.yeni", tip="int", aile="rakip", hedef=HEDEF_V)
K2 = oku_json(SON / "karar_H02.json")
ekle("E-RKP-cogunluk", "çoğunluk tabanı (Δ*_val > 0 graf sayısı)", "sabit karar", "19 graf", K2["cogunluk_tabani"],
     rel(SON / "karar_H02.json"), "cogunluk_tabani", tip="int", hedef=HEDEF_V)
f1 = oku_json(DER / "f1_sacilim.json")
ekle("E-RKP-train-h_kr-sifir", "train h_KR = 0 olan graf sayısı", "train:h_kr", "19 graf", f1["rakip_sifir_graf"],
     "<WS>/evidence/derived/f1_sacilim.json", "rakip_sifir_graf (olculer_train.csv S_g ortalamasından sayım)", tip="int",
     aile="rakip", tur="turetim", turetim="#{g : mean_{s∈S_g} h_kr^train(g,s) == 0}", uyari="doygunluk (tahlil-tur1.md §1 ile aynı: 9/19)")
ekle("E-RKP-pearson-H02dosya", "Pearson r rakip (karar.py eşleştirilmiş)", "train:h_kr", "19 graf",
     K2["pearson_kendall"]["pearson"]["rho_rakip"], rel(SON / "karar_H02.json"), "pearson_kendall.pearson.rho_rakip", aile="rakip",
     hedef=HEDEF_V)

# =============================================================================================== 4. Aile-D kartları (T4, T5)
TANIM = {"H01": "CPM-KR sürekli doğruluk farkı (p-skoru yerine)", "H02": "ego-ayrık CPM, φ=[X‖D⁻¹A·X]",
         "H03": "h_adj^train × (1 − â_norm) kalan-pay çarpanı", "H04": "çoğunluk homofilisi P(h_v > 0.5)"}
ALAN = [("rho", "Spearman ρ(öngörücü, Δ*)", "rho"), ("rho_ga_alt", "ρ %95 GA alt", "rho"), ("rho_ga_ust", "ρ %95 GA üst", "rho"),
        ("rho_rakip", "rakip ρ", "rho"), ("r_xz", "r_xz (öngörücü–rakip sıra korelasyonu)", "rho"),
        ("delta_rho", "Δρ = ρ − |ρ_rakip|", "rho"), ("delta_rho_ga_alt", "Δρ %95 GA alt", "rho"), ("delta_rho_ga_ust", "Δρ %95 GA üst", "rho"),
        ("williams_t", "Williams T2", "pp2"), ("p_williams", "p (Williams, ham)", "p"), ("p_boot", "p (bootstrap, ham)", "p"),
        ("p_williams_holm_F3", "Holm-düzeltmeli p (Williams, Aile-D m=4)", "p"), ("p_boot_holm_F3", "Holm-düzeltmeli p (bootstrap, Aile-D m=4)", "p"),
        ("loo_mae", "LOO-izotonik MAE [pp]", "pp2"), ("loo_mae_rakip", "LOO MAE rakip [pp]", "pp2"), ("loo_mae_sabit", "LOO MAE sabit [pp]", "pp2"),
        ("loo_karar", "LOGO karar doğru (/19)", "int"), ("lofo_pozitif", "LOFO Δρ>0 (/8)", "int"), ("aile_saglam", "aile sağlamlığı (§7-a)", None),
        ("split_saglam", "split sağlamlığı (§7-c)", None), ("split_rho_ort", "split-içi ρ ortalaması", "rho"), ("karar", "karar (§6.3)", "str")]
for h in ("H01", "H02", "H03", "H04"):
    for hd, dosya, etk in (("val", f"karar_{h}.json", HEDEF_V), ("test", f"karar_{h}_K5test.json", HEDEF_T)):
        J = oku_json(SON / dosya)
        for a, met, tip in ALAN:
            if a not in J:
                continue
            ekle(f"E-D-{h}-{hd}-{a}", met, h, "19 graf", J[a], rel(SON / dosya), a, tip=tip or "str", aile="Aile-D", hedef=etk,
                 birim="pp" if "mae" in a else "",
                 notlar=f"{TANIM[h]}; Holm m=4 (Aile-D)" if a == "karar" else None)
        if hd == "val":
            pk = J["pearson_kendall"]
            ekle(f"E-D-{h}-val-pearson", "Pearson r(öngörücü, Δ*_val)", h, "19 graf", pk["pearson"]["rho"], rel(SON / dosya),
                 "pearson_kendall.pearson.rho", aile="Aile-D", hedef=etk)
            ekle(f"E-D-{h}-val-ebeveyn-r", "ebeveyn ölçüyle sıra korelasyonu", h, "19 graf", J["ebeveyn"]["r_x_ebeveyn"], rel(SON / dosya),
                 "ebeveyn.r_x_ebeveyn", aile="Aile-D", hedef=etk, notlar=f"ebeveyn = {J['ebeveyn']['ad']} (ρ {J['ebeveyn']['rho']:.3f})",
                 uyari=("G7-yakın: varyant ebeveynle r = 0.98 → sıralama neredeyse aynı; devrede olduğu ek ölçülerle gösterildi "
                        "(H04_hv_var ρ 0.34 ≠ ebeveyn; ebeveyn yeniden hesabı 105/105 hücre |fark| ≤ 5e-7). Mekanizma bulgusu: "
                        "indirgeme biçimi sıralamayı değiştirmiyor.") if h == "H04" else None)
            ekle(f"E-D-{h}-val-ebeveyn-rho", "ebeveyn ölçünün ρ_val'i", J["ebeveyn"]["ad"], "19 graf", J["ebeveyn"]["rho"], rel(SON / dosya),
                 "ebeveyn.rho", aile="Aile-D", hedef=etk)
            ak = J["alt_kumeler"]["h_adj>=0.5(homofilik)"]
            ek = J["ebeveyn"]["alt_kumeler"]["h_adj>=0.5(homofilik)"]
            ekle(f"E-D-{h}-val-homofilik-rho", "ρ, homofilik altküme (h_adj ≥ 0.5, n=8)", h, "8 graf", ak["rho"], rel(SON / dosya),
                 "alt_kumeler['h_adj>=0.5(homofilik)'].rho", aile="Aile-D", hedef=etk, notlar="post-hoc altküme; doğrulayıcı değil")
            ekle(f"E-D-{h}-val-homofilik-ebeveyn-rho", "ebeveyn ρ, homofilik altküme (n=8)", J["ebeveyn"]["ad"], "8 graf", ek["rho_ebeveyn"],
                 rel(SON / dosya), "ebeveyn.alt_kumeler['h_adj>=0.5(homofilik)'].rho_ebeveyn", aile="Aile-D", hedef=etk)
            for eo, ev in (J.get("ek_olcular") or {}).items():
                ekle(f"E-D-{h}-val-ek-{eo}", f"ek ölçü ρ_val ({eo})", eo, "19 graf", ev["rho"], rel(SON / dosya), f"ek_olcular.{eo}.rho",
                     aile="Aile-K" if eo == "H03_kalan_pay" else "Aile-D", hedef=etk,
                     notlar="betimsel (ANALIZ-PLANI F5)" if eo == "H03_kalan_pay" else None)
J2 = oku_json(SON / "karar_H02.json")
for s, ad in (("S1:d_gcn_val", "S1-gcn"), ("S2:d_sage_val", "S2-sage"), ("S3:dn_best_val", "S3-norm")):
    ekle(f"E-D-H02-val-ikincil-{ad}", f"ρ ikincil hedef {s}", "H02", "19 graf", J2["ikincil_hedefler"][s]["rho"], rel(SON / "karar_H02.json"),
         f"ikincil_hedefler['{s}'].rho", aile="Aile-D", hedef=HEDEF_V,
         notlar="ön-kayıtlı (b) öngörüsü ρ(H02,Δ_SAGE) > ρ(H02,Δ_GCN) tutmadı" if ad != "S3-norm" else None)
ekle("E-D-H02-val-platonov7", "ρ, platonov_7 altkümesi (n=7)", "H02", "7 graf", J2["alt_kumeler"]["platonov_7"]["rho"], rel(SON / "karar_H02.json"),
     "alt_kumeler.platonov_7.rho", aile="Aile-D", hedef=HEDEF_V, uyari="döngüsel/post-hoc altküme; doğrulayıcı kanıt olarak sunulamaz (karar.md §5-5)")
ekle("E-D-H02-val-10split", "ρ, 10-split ortalaması (§7-d)", "H02", "19 graf", J2["on_split_duyarlilik"]["rho"], rel(SON / "karar_H02.json"),
     "on_split_duyarlilik.rho", aile="Aile-D", hedef=HEDEF_V, uyari="çapraz-split kanalı; doğrulayıcı değil (karar.md §5-5)")
TT = DW / "sonuclar" / "tahlil-tur1.md"
ekle("E-D-H02-boot-se", "bootstrap SE(Δρ)", "H02", "19 graf", 0.244, rel(TT), f"satır {satir_bul(TT, 'SE\\(Δρ\\): H02 0.244')}", tip="oran",
     aile="Aile-D", hedef=HEDEF_V, notlar="metin kaynağı (tahlil-tur1.md §4.1); makinece okunur dosyada yok")
ekle("E-D-H01-boot-se", "bootstrap SE(Δρ)", "H01", "19 graf", 0.130, rel(TT), f"satır {satir_bul(TT, 'SE\\(Δρ\\): H02 0.244')}", tip="oran",
     aile="Aile-D", hedef=HEDEF_V, notlar="metin kaynağı (tahlil-tur1.md §4.1)")

# =============================================================================================== 5. Aile-K ablasyonları (T6) + H05 sütunu
AB = pd.read_csv(SON / "ablasyon.csv").set_index("satir")
for kk, et in (("i_birlestirme", "i"), ("ii_normalizasyon", "ii")):
    for hd, etk in (("d_best_val", HEDEF_V), ("d_best_test", HEDEF_T)):
        J = Z["F5_ablasyon"][kk][hd]
        h = "val" if hd == "d_best_val" else "test"
        for a, met, tip in ALAN + [("pearson", "Pearson r", "rho"), ("kendall", "Kendall τ-b", "rho"),
                                    ("yalniz_accuracy_delta_rho", "Δρ yalnız-accuracy (16 graf)", "rho")]:
            if a not in J:
                continue
            ekle(f"E-K-{et}-{h}-{a}", met.replace(", Aile-D m=4", ""), f"[X‖A·X] (keşif)" if et == "i" else "D⁻¹A·X (keşif)", "19 graf",
                 J[a], KZ, f"F5_ablasyon.{kk}.{hd}.{a}", tip=tip or "str", aile="Aile-K", hedef=etk, birim="pp" if "mae" in a else "",
                 uyari=U_I if (et == "i" and a in ("rho", "pearson")) else None)
        vr = J["vs_R_maks"]
        for a in ("delta_ga_alt", "delta_ga_ust", "p_boot"):
            if a in vr:
                ekle(f"E-K-{et}-{h}-vsRmaks-{a}", f"20 rakibin maksimumuna karşı {a}", "[X‖A·X] (keşif)" if et == "i" else "D⁻¹A·X (keşif)",
                     "19 graf", vr[a], KZ, f"F5_ablasyon.{kk}.{hd}.vs_R_maks.{a}", tip="p" if a == "p_boot" else "rho", aile="Aile-K", hedef=etk)
satir_ab = {"rakip train h_KR": "rakip", "H01": "H01", "H02": "H02", "H03": "H03", "H04": "H04", "H02-abl (i)": "i", "H02-abl (ii)": "ii"}
for s, et in satir_ab.items():
    for a, met in (("rho_H05", "ρ, H05 protokolü (Planetoid %60/20/20)"), ("delta_rho_H05", "Δρ, H05 protokolü")):
        v = AB.loc[s, a]
        if pd.notna(v):
            aile = "rakip" if et == "rakip" else ("Aile-K" if et in ("i", "ii") else "Aile-D")
            ekle(f"E-ABL-{et}-{a}", met, s, "19 graf", float(v), rel(SON / "ablasyon.csv"), f"satır '{s}', sütun {a}", aile=aile,
                 hedef=HEDEF_H5, notlar="ablasyon.csv 4 ondalık; tam değer h05_sonuc.json f3_7g / k5_abl_i_denetim.json e_H05_protokol",
                 uyari=U_I if et == "i" and a == "rho_H05" else None)
    ekle(f"E-ABL-{et}-phi", "φ / tanım", s, "—", str(AB.loc[s, "phi"]), rel(SON / "ablasyon.csv"), f"satır '{s}', sütun phi", tip="str")
ekle("E-ABL-H03carpan-rho", "ρ_val, H03 kalan-pay çarpanı tek başına", "1 − â_norm", "19 graf", float(AB.loc["H03 çarpanı (1 − â_norm)", "rho_val"]),
     rel(SON / "ablasyon.csv"), "satır 'H03 çarpanı (1 − â_norm)', sütun rho_val", aile="Aile-K", hedef=HEDEF_V)
A2 = oku_json(SON / "ablasyon_H02.json")
ekle("E-K-i-val-r-H02", "sıra korelasyonu ρ((i), H02)", "[X‖A·X] (keşif)", "19 graf", A2["i_birlestirme"]["r_x_H02"], rel(SON / "ablasyon_H02.json"),
     "i_birlestirme.r_x_H02", aile="Aile-K", hedef=HEDEF_V)

# =============================================================================================== 6. (i) şüpheci denetim (T8)
AD = oku_json(SON / "k5_abl_i_denetim.json")
KA = rel(SON / "k5_abl_i_denetim.json")
KAR_AD = {"log10_n": "log₁₀ n", "d_ort": "ortalama derece", "d_medyan": "medyan derece", "d_cv": "derece CV",
          "log10_d_maks": "log₁₀ maks derece", "izole_oran": "izole oranı", "C": "sınıf sayısı C", "auc_mi": "metrik = ROC AUC",
          "log10_oz_boyut": "log₁₀ öznitelik boyutu", "oz_yogunluk": "öznitelik yoğunluğu", "wA_medyan": "w_A (medyan)",
          "wD_medyan": "w_D (medyan)", "log_oran_AX_X": "log ‖AX‖/‖X‖ (medyan)", "etiket_orani": "train etiket oranı",
          "resnet_val_norm(TANI; hedef-modeli skoru)": "ResNet_norm (yalnız tanı)"}
for c, v in AD["a_vekil"]["tekli"].items():
    kc = re.sub(r"[^A-Za-z0-9_]+", "", c.split("(")[0])
    for a, met in (("rho_c_hedef", "ρ(c, Δ*_val)"), ("rho_c_i", "ρ(c, (i))"), ("rho_c_H02", "ρ(c, H02)"), ("rho_c_rakip", "ρ(c, rakip)"),
                   ("kismi_i", "kısmi ρ((i), Δ* | c)"), ("kismi_rakip", "kısmi ρ(rakip, Δ* | c)"), ("kismi_H02", "kısmi ρ(H02, Δ* | c)")):
        ekle(f"E-K-a-{kc}-{a}", met, KAR_AD[c], "19 graf", v[a], KA, f"a_vekil.tekli['{c}'].{a}", aile="Aile-K", hedef=HEDEF_V,
             uyari=("post-hoc yan bulgu: 14 karıştırıcı arasından en büyük |ρ|; iddia değil, uyarı olarak verilir (karar.md §2.1)"
                    if (c == "log10_oz_boyut" and a == "rho_c_hedef") else None))
    if "kismi_i_ga" in v:
        ekle(f"E-K-a-{kc}-kismi_i-ga-alt", "kısmi ρ((i)|c) %95 GA alt", KAR_AD[c], "19 graf", v["kismi_i_ga"][0], KA,
             f"a_vekil.tekli['{c}'].kismi_i_ga[0]", aile="Aile-K", hedef=HEDEF_V)
        ekle(f"E-K-a-{kc}-kismi_i-ga-ust", "kısmi ρ((i)|c) %95 GA üst", KAR_AD[c], "19 graf", v["kismi_i_ga"][1], KA,
             f"a_vekil.tekli['{c}'].kismi_i_ga[1]", aile="Aile-K", hedef=HEDEF_V)
for c, v in AD["a_vekil"]["coklu"].items():
    kc = re.sub(r"[^A-Za-z0-9_+]+", "", c).replace("+", "-")
    ekle(f"E-K-a-coklu-{kc}-kismi_i", "kısmi ρ((i), Δ* | Z) çoklu", c, "19 graf", v["kismi_i"], KA, f"a_vekil.coklu['{c}'].kismi_i",
         aile="Aile-K", hedef=HEDEF_V)
    ekle(f"E-K-a-coklu-{kc}-ga-alt", "çoklu kısmi ρ %95 GA alt", c, "19 graf", v["kismi_i_ga"][0], KA, f"a_vekil.coklu['{c}'].kismi_i_ga[0]",
         aile="Aile-K", hedef=HEDEF_V)
    ekle(f"E-K-a-coklu-{kc}-ga-ust", "çoklu kısmi ρ %95 GA üst", c, "19 graf", v["kismi_i_ga"][1], KA, f"a_vekil.coklu['{c}'].kismi_i_ga[1]",
         aile="Aile-K", hedef=HEDEF_V)
    ekle(f"E-K-a-coklu-{kc}-kismi_rakip", "çoklu kısmi ρ(rakip, Δ* | Z)", c, "19 graf", v["kismi_rakip"], KA,
         f"a_vekil.coklu['{c}'].kismi_rakip", aile="Aile-K", hedef=HEDEF_V)
bd = AD["b_disarida_birakma"]
for o in ("i", "H02", "rakip"):
    for d in ("lofo_dag", "logo_dag", "l2o_dag", "lofo_delta_dag", "logo_delta_dag", "l2o_delta_dag"):
        if d not in bd[o]:
            continue
        for a in ("n", "min", "q05", "medyan", "maks", "pozitif"):
            ekle(f"E-K-b-{o}-{d}-{a}", f"{d.replace('_dag', '')} {('Δρ' if 'delta' in d else 'ρ')} {a}", o, "19 graf", bd[o][d][a], KA,
                 f"b_disarida_birakma.{o}.{d}.{a}", tip="int" if a in ("n", "pozitif") else "rho", aile="Aile-K", hedef=HEDEF_V)
    if "en_etkili_graf_rho" in bd[o]:
        ekle(f"E-K-b-{o}-en-etkili", "çıkarılınca ρ'yu en çok düşüren graf", o, "19 graf", bd[o]["en_etkili_graf_rho"], KA,
             f"b_disarida_birakma.{o}.en_etkili_graf_rho", tip="str", aile="Aile-K")
    for a, v in bd[o]["lofo"].items():
        ekle(f"E-K-b-{o}-lofo-{a}", f"LOFO ρ ({a} çıkarıldı)", o, f"19 − {a}", v, KA, f"b_disarida_birakma.{o}.lofo.{a}", aile="Aile-K", hedef=HEDEF_V)
cc = AD["c_catallanma"]
for o in ("H01", "H02", "H03", "H04", "i", "ii"):
    for a in ("p_williams", "p_boot"):
        ekle(f"E-K-c-ham-{o}-{a}", f"ham {a} (Δρ vs rakip)", o, "19 graf", cc["ham_p"][o][a], KA, f"c_catallanma.ham_p.{o}.{a}", tip="p",
             aile="Aile-K" if o in ("i", "ii") else "Aile-D", hedef=HEDEF_V)
        ekle(f"E-K-c-holm6-{o}-{a}", f"Holm m=6 {a}", o, "19 graf", cc["holm_m6"][a][o], KA, f"c_catallanma.holm_m6.{a}.{o}", tip="p",
             aile="Aile-K", hedef=HEDEF_V, notlar="betimsel genişletilmiş aile (H01–H04 + (i) + (ii)); ön-kayıtlı karar Holm m=4'tür")
    mt = cc["maxT_merkezli_bootstrap"]["sonuc"][o]
    ekle(f"E-K-c-maxT-{o}-p", "merkezlenmiş max-|T| bootstrap p (6 aday)", o, "19 graf", mt["p_maxT"], KA,
         f"c_catallanma.maxT_merkezli_bootstrap.sonuc.{o}.p_maxT", tip="p", aile="Aile-K", hedef=HEDEF_V)
    ekle(f"E-K-c-maxT-{o}-ga-alt", "eşzamanlı %95 GA alt", o, "19 graf", mt["eszamanli_ga"][0], KA,
         f"c_catallanma.maxT_merkezli_bootstrap.sonuc.{o}.eszamanli_ga[0]", aile="Aile-K", hedef=HEDEF_V)
    ekle(f"E-K-c-maxT-{o}-ga-ust", "eşzamanlı %95 GA üst", o, "19 graf", mt["eszamanli_ga"][1], KA,
         f"c_catallanma.maxT_merkezli_bootstrap.sonuc.{o}.eszamanli_ga[1]", aile="Aile-K", hedef=HEDEF_V,
         notlar="1.0 üst sınırı ρ farkının tanım aralığı nedeniyle kırpılmış olabilir" if mt["eszamanli_ga"][1] >= 0.999 else None)
for a in ("m6_williams", "m6_boot", "m_genis_williams", "m_genis_boot"):
    ekle(f"E-K-c-bonf-{a}", f"Bonferroni p ((i); {a})", "[X‖A·X] (keşif)", "19 graf", cc["bonferroni_i"][a], KA, f"c_catallanma.bonferroni_i.{a}",
         tip="p", aile="Aile-K", hedef=HEDEF_V)
ekle("E-K-c-m-genis", "Δ*_val'e karşı puanlanan aday nicelik sayısı", "K4", "19 graf", cc["m_genis"], KA, "c_catallanma.m_genis", tip="int", aile="Aile-K")
ekle("E-K-c-maxT-q95", "max-|T| %95 nicelik", "6 aday", "19 graf", cc["maxT_merkezli_bootstrap"]["q95"], KA, "c_catallanma.maxT_merkezli_bootstrap.q95",
     aile="Aile-K")
ekle("E-K-c-maxT-B", "geçerli bootstrap örneği", "6 aday", "19 graf", cc["maxT_merkezli_bootstrap"]["B_gecerli"], KA,
     "c_catallanma.maxT_merkezli_bootstrap.B_gecerli", tip="int", aile="Aile-K")
dm_ = AD["d_mekanizma"]
for a in ("rho_i_H01", "rho_i_H02", "rho_i_ii", "rho_fark_i_H02_vs_H01", "kismi_i_hedef_given_H02", "kismi_i_hedef_given_H01",
          "kismi_i_hedef_given_rakip", "kismi_H02_hedef_given_i", "wA_gt_wD_graf"):
    ekle(f"E-K-mek-{a}", a, "[X‖A·X] (keşif)", "19 graf", dm_[a], KA, f"d_mekanizma.{a}", tip="int" if a == "wA_gt_wD_graf" else "rho",
         aile="Aile-K", hedef=HEDEF_V, notlar="post-hoc mekanizma; hipotez, test edilmedi (karar.md §2.4)")
for c, v in dm_["rho_fark_i_H02_vs"].items():
    ekle(f"E-K-mek-fark-vs-{c}", f"ρ((i) − H02, {c})", "[X‖A·X] − H02", "19 graf", v, KA, f"d_mekanizma.rho_fark_i_H02_vs.{c}", aile="Aile-K",
         notlar="post-hoc mekanizma (F6 elendi; bkz. figure-plan §2)")
for w in ("wA_medyan_ozet", "wD_medyan_ozet"):
    for a in ("min", "medyan", "maks"):
        ekle(f"E-K-mek-{w}-{a}", f"{w.split('_')[0]} medyanı ({a}, 19 graf üzerinde)", "blok ağırlığı", "19 graf", dm_[w][a], KA,
             f"d_mekanizma.{w}.{a}", tip="rho", aile="Aile-K")
for g in dm_["graf"]:
    for a in ("i", "H02", "H01", "ii"):
        ekle(f"E-K-mek-graf-{g['graf']}-{a}", f"öngörücü değeri [pp] ({a})", a, g["graf"], g[a], KA,
             f"d_mekanizma.graf[graf={g['graf']}].{a} (4 ondalık)", tip="pp1", birim="pp", aile="Aile-K" if a in ("i", "ii") else "Aile-D")
    ekle(f"E-K-mek-graf-{g['graf']}-rakip", "train h_KR (S_g ort.)", "train:h_kr", g["graf"], g["rakip_h_kr"], KA,
         f"d_mekanizma.graf[graf={g['graf']}].rakip_h_kr", tip="rho", aile="rakip")
e5 = AD["e_H05_protokol"]
for et in ("i", "ii"):
    for a in ("rho_H05", "delta_rho_H05", "rho_rakip_H05"):
        ekle(f"E-K-e-{et}-{a}", a, "[X‖A·X] (keşif)" if et == "i" else "D⁻¹A·X (keşif)", "19 graf (Planetoid H05)", e5[et][a], KA,
             f"e_H05_protokol.{et}.{a}", aile="Aile-K", hedef=HEDEF_H5)
    for g, v in e5[et]["planetoid"].items():
        for p_, pv in v.items():
            ekle(f"E-K-e-{et}-{g}-{p_}", f"öngörücü değeri [pp] ({p_})", et, g, pv, KA, f"e_H05_protokol.{et}.planetoid.{g}.{p_}",
                 tip="pp1", birim="pp", aile="Aile-K", hedef=HEDEF_H5 if p_ == "H05" else HEDEF_V)

# =============================================================================================== 7. H05 (T7) — Aile-P
H5 = oku_json(SON / "h05_sonuc.json")
KH = rel(SON / "h05_sonuc.json")
ekle("E-P-karar", "H05 kararı", "H05", "Planetoid", H5["karar"], KH, "karar", tip="str", aile="Aile-P")
for g, v in H5["graflar"].items():
    for a, met, tip in (("d_star_val_random20", "Δ*_val random20 [pp]", "pp1"), ("d_star_val_H05", "Δ*_val %60/20/20 [pp]", "pp1"),
                        ("dd_star", "ΔΔ* [pp]", "pp1"), ("split_std_random20", "split std random20 [pp]", "pp2"),
                        ("split_std_H05", "split std H05 [pp]", "pp2"), ("esik_2std", "BULGU eşiği 2·std [pp]", "pp2"),
                        ("m_star_H05", "m* (H05)", "str"), ("bulgu_kosulu_i", "BULGU koşulu (i): |ΔΔ*| > 2σ ve GA 0'ı dışlar", "str")):
        ekle(f"E-P-{g}-{a}", met, "m*−ResNet", g, v[a], KH, f"graflar.{g}.{a}", tip=tip, birim="pp" if tip != "str" else "", aile="Aile-P",
             hedef=HEDEF_H5 if "H05" in a or a == "dd_star" else HEDEF_V)
    ekle(f"E-P-{g}-dd_star-ga-alt", "ΔΔ* %95 GA alt [pp]", "m*−ResNet", g, v["dd_star_ga"][0], KH, f"graflar.{g}.dd_star_ga[0]", tip="pp1",
         birim="pp", aile="Aile-P", hedef=HEDEF_H5)
    ekle(f"E-P-{g}-dd_star-ga-ust", "ΔΔ* %95 GA üst [pp]", "m*−ResNet", g, v["dd_star_ga"][1], KH, f"graflar.{g}.dd_star_ga[1]", tip="pp1",
         birim="pp", aile="Aile-P", hedef=HEDEF_H5)
    for mdl, mv in v["modeller"].items():
        for a in ("val_random20", "val_H05"):
            ekle(f"E-P-{g}-{mdl}-{a}", f"val skoru [%] ({a})", mdl, g, mv[a], KH, f"graflar.{g}.modeller.{mdl}.{a}", tip="pp1", birim="%",
                 aile="Aile-P", hedef=HEDEF_H5 if a == "val_H05" else HEDEF_V)
for olcu, v in H5["rho_degisimi"].items():
    mod, ad = olcu.split(":")
    for a in ("rho_K35", "rho_H05", "delta_rho", "rho_H05_yalniz_hedef", "rho_H05_yalniz_olcu"):
        ekle(f"E-P-rho-{mod}-{ad}-{a}", a, olcu, "19 graf", v[a], KH, f"rho_degisimi['{olcu}'].{a}", aile="Aile-P",
             hedef=HEDEF_H5 if a != "rho_K35" else HEDEF_V,
             uyari=("|Δρ| ≥ 0.10 (ANALIZ-PLANI §9 BULGU ölçütü ii)" if (a == "delta_rho" and olcu in H5["rho_degisimi_010_ustu"]) else None))
ekle("E-P-maks-abs-drho", "maks |Δρ| (20 rakip)", "20 rakip", "19 graf", H5["maks_abs_delta_rho"], KH, "maks_abs_delta_rho", aile="Aile-P")
ekle("E-P-drho-010-sayi", "|Δρ| ≥ 0.10 olan rakip sayısı", "20 rakip", "19 graf", len(H5["rho_degisimi_010_ustu"]), KH,
     "len(rho_degisimi_010_ustu)", tip="int", aile="Aile-P")
ekle("E-P-en-iyi-rakip-degisti", "en iyi rakip kimliği değişti mi", "20 rakip", "19 graf", H5["en_iyi_rakip"]["degisti_R20"], KH,
     "en_iyi_rakip.degisti_R20", aile="Aile-P", notlar="K3.5 ve H05'te en iyi rakip train:h_kr")
for a in ("K3_random20", "H05", "hucre"):
    ekle(f"E-P-nan-{a}", f"NaN train-ölçü hücresi ({a})", "train ölçüleri", "Planetoid", H5["nan_B5"][a], KH, f"nan_B5.{a}", tip="int", aile="Aile-P")
for g in ("cora", "citeseer", "pubmed"):
    ekle(f"E-P-trainkenar-K3-{g}", "train-indüklenmiş altgraf kenar ort. (random20)", "—", g, H5["nan_B5"]["train_kenar_K3"][g], KH,
         f"nan_B5.train_kenar_K3.{g}", tip="pp1", aile="Aile-P")
    ekle(f"E-P-trainkenar-H05-{g}", "train-indüklenmiş altgraf kenar ort. (H05)", "—", g, H5["nan_B5"]["train_kenar_H05"][g], KH,
         f"nan_B5.train_kenar_H05.{g}", tip="pp1", aile="Aile-P")
for h, v in H5["f3_7g"].items():
    for a in ("rho_H05", "delta_rho_H05", "rho_rakip_H05"):
        ekle(f"E-P-f37g-{h}-{a}", a, h, "19 graf", v[a], KH, f"f3_7g.{h}.{a}", aile="Aile-D", hedef=HEDEF_H5)
pl_r = [H5["graflar"][g]["d_star_val_random20"] for g in ("cora", "citeseer", "pubmed")]
pl_h = [H5["graflar"][g]["d_star_val_H05"] for g in ("cora", "citeseer", "pubmed")]
for g, r_, h_ in zip(("cora", "citeseer", "pubmed"), pl_r, pl_h):
    ekle(f"E-TUR-H05-{g}-kuculme", "Δ*_val göreli küçülme (1 − H05/random20)", "m*−ResNet", g, 1 - h_ / r_, KH,
         f"graflar.{g}.d_star_val_H05 / d_star_val_random20", tip="oran", aile="Aile-P", tur="turetim",
         turetim=f"1 − E-P-{g}-d_star_val_H05 / E-P-{g}-d_star_val_random20",
         uyari=("cora'da küçülme %49 (yarıdan AZ); 'yarıdan fazla' ifadesi yalnız Planetoid ortalaması ve citeseer/pubmed için doğru"
                if g == "cora" else None))
ekle("E-TUR-H05-planetoid-kuculme", "Planetoid ortalama Δ*_val göreli küçülme", "m*−ResNet", "cora+citeseer+pubmed",
     1 - sum(pl_h) / sum(pl_r), KH, "graflar.*.d_star_val_* (3 graf ortalaması)", tip="oran", aile="Aile-P", tur="turetim",
     turetim="1 − mean(Δ*_H05) / mean(Δ*_random20)")
ekle("E-TUR-i-pearson-zheng-orani", "(i) Pearson / Zheng 2024 h_KR Pearson", "[X‖A·X] (keşif)", "—",
     Z["F5_ablasyon"]["i_birlestirme"]["d_best_val"]["pearson"] / 0.3582, KZ, "F5_ablasyon.i_birlestirme.d_best_val.pearson / L-ZHENG-h_KR",
     tip="pp2", aile="Aile-K", tur="turetim", turetim="E-K-i-val-pearson / L-ZHENG-h_KR-gcn-mlp-pearson",
     uyari=("yalnız bağlam: farklı hedef (GNN−ResNet vs GCN−MLP), protokol ve n (19 vs 31) → sayısal 'kat' iddiası yapılamaz "
            "(karar.md §5-10); aynı kurulumda rakibin Pearson'ı da 0.56"))
f3 = oku_json(DER / "f3_planetoid.json")
ekle("E-TUR-F3-azalan", "Δ*_val'i H05'te azalan Planetoid split'i", "m*−ResNet", "cora/citeseer/pubmed × 5 split", f3["toplam_azalan_split"],
     "<WS>/evidence/derived/f3_planetoid.json", "toplam_azalan_split (/15)", tip="int", aile="Aile-P", tur="turetim",
     turetim="#{(g,s): Δ*_H05(g,s) < Δ*_random20(g,s)}; delta_split.csv × delta_split_H05.csv, dd_star_splitler ile doğrulandı")

# =============================================================================================== 8. güç (F4)
GA_ = pd.read_csv(SON / "tahlil-tur1" / "guc_analizi.csv")
for i_, r in GA_.iterrows():
    sk = "gozlenen" if r.senaryo.startswith("gozlenen") else "yari" if r.senaryo.startswith("yari") else \
        "rxz080" if r.senaryo.startswith("ayni") else "drho030"
    for a in ("guc_alpha05", "guc_holm_m4_en_iyi"):
        ekle(f"E-GUC-H02-{sk}-n{int(r.n_graf)}-{a}", f"güç ({a})", "H02", f"n={int(r.n_graf)}", float(r[a]),
             rel(SON / "tahlil-tur1" / "guc_analizi.csv"), f"satır {i_ + 2} (senaryo '{r.senaryo}'), sütun {a}", tip="guc", aile="Aile-D",
             notlar="Gauss kopulası, 4000 tekrar, Williams çift yönlü (tahlil-tur1.md §4.1)")
GI = pd.read_csv(SON / "k5_guc_abl_i.csv")
for i_, r in GI.iterrows():
    for a in ("guc_cift_005", "guc_tek_005"):
        ekle(f"E-GUC-i-{r.senaryo}-n{int(r.n_graf)}-{a}", f"güç ({a})", "[X‖A·X] (keşif)", f"n={int(r.n_graf)}", float(r[a]),
             rel(SON / "k5_guc_abl_i.csv"), f"satır {i_ + 2} (senaryo {r.senaryo}), sütun {a}", tip="guc", aile="Aile-K",
             notlar="Gauss kopulası, R=4000 (k5_guc_abl_i.py:23)")
f4 = oku_json(DER / "f4_guc.json")
for ad, v in f4.items():
    if ad in ("kaynak", "formul", "guc_n19"):
        continue
    ekle(f"E-TUR-F4-n80-{ad}", "%80 güç için gereken n (doğrusal ara değer)", ad, "güç ızgarası", v["n80_dogrusal"],
         "<WS>/evidence/derived/f4_guc.json", ad, tip="int" if v["n80_dogrusal"] else "str", aile="Aile-K" if ad.startswith("i") else "Aile-D",
         tur="turetim", turetim=f4["formul"] + (f"; aralık {v['aralik']}" if v["aralik"] else "; ızgarada 0.8'e ulaşılmıyor (n ≤ 1000)"),
         notlar=("tahlil-tur1.md §4.1 metni '≈ 450' (Holm '≈ 630') diyor; ızgaradan doğrusal ara değer ≈ 469 (643). "
                 "Makalede '400–600 graf arası (≈ 470)' ifadesi önerilir.") if ad.startswith("H02_gozlenen") else None)

# =============================================================================================== 9. türetilmiş: L2O (F5), bütçe (F7), koşum envanteri
f5 = oku_json(DER / "f5_l2o.json")
for o, v in f5["ozet"].items():
    for d in ("lofo", "logo", "l2o", "l2o_delta"):
        if d in v:
            for a in ("n", "min", "medyan", "maks", "pozitif"):
                ekle(f"E-TUR-F5-{o}-{d}-{a}", f"{d} {'Δρ' if 'delta' in d else 'ρ'} {a} (yeniden hesap)", o, "19 graf", v[d][a],
                     "<WS>/evidence/derived/f5_l2o.json", f"ozet.{o}.{d}.{a}", tip="int" if a in ("n", "pozitif") else "rho",
                     aile="Aile-K", hedef=HEDEF_V, tur="turetim",
                     turetim="k5_abl_i_denetim.py:184–197 tanımıyla 171 iki-graf-dışarıda-bırakma (figures/scripts/f5_disarida.py); "
                             "kayıtlı l2o_dag özetiyle |fark| < 1e-12")
ekle("E-TUR-F5-i-min-198", "(i) ρ'nun 198 alt örnekteki minimumu", "[X‖A·X] (keşif)", "LOFO+LOGO+L2O", f5["i_min_198"],
     "<WS>/evidence/derived/f5_l2o.json", "i_min_198", aile="Aile-K", hedef=HEDEF_V, tur="turetim", turetim="min(LOFO ∪ LOGO ∪ L2O)")
ekle("E-TUR-F5-rakip-maks-198", "rakip ρ'nun 198 alt örnekteki maksimumu", "train:h_kr", "LOFO+LOGO+L2O", f5["rakip_maks_198"],
     "<WS>/evidence/derived/f5_l2o.json", "rakip_maks_198", aile="rakip", hedef=HEDEF_V, tur="turetim", turetim="max(LOFO ∪ LOGO ∪ L2O)")
f7 = oku_json(DER / "f7_butce.json")
for a, v in f7["saat"].items():
    if isinstance(v, list):
        val, konum = v
        dosya = rel(SON / "karar.md") if "karar.md" in konum else rel(DW / "gunluk" / "deney-gunlugu.md")
        ekle(f"E-BUT-{a}", f"hesaplama saati ({a}) [sa]", "süreç", "—", val, dosya, konum, tip="h", birim="sa",
             notlar="metin kaynağı (makinece okunur bütçe dosyası yok; Ü3-1); regex ile okundu (f7_butce.py)")
    else:
        ekle(f"E-BUT-{a}", "kümülatif saat Tur 1 sonu [sa]", "süreç", "—", v, "<WS>/evidence/derived/f7_butce.json", f"saat.{a}", tip="h",
             birim="sa", tur="turetim", turetim="E-BUT-K3_K35 + E-BUT-tur1")
ekle("E-BUT-tur-sayisi", "tur sayısı (üst sınır 8)", "süreç", "—", int(f7["tur_sayisi"][0]), rel(DW / "gunluk" / "deney-gunlugu.md"),
     f7["tur_sayisi"][1], tip="int")
kos = {}
for d in sorted((DW / "runs").iterdir()):
    if not d.is_dir() or d.name == "kuyruklar":
        continue
    try:
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    except Exception:
        cfg = {}
    try:
        dn = json.loads((d / ".done").read_text(encoding="utf-8"))
    except Exception:
        dn = {}
    k = (cfg.get("kuyruk") or "kuyruksuz", str(cfg.get("asama")), str(dn.get("rc")))
    a = kos.setdefault(k, [0, 0.0])
    a[0] += 1
    a[1] += float(dn.get("sure_sn") or 0)
ekle("E-KOS-toplam", "runs/ altındaki koşum dizini", "tümü", "—", sum(v[0] for v in kos.values()), "<DW>/runs/*/config.json + .done",
     "dizin sayımı (kuyruklar/ hariç)", tip="int", tur="turetim", turetim="len(runs/*) − kuyruklar")
for (ku, asm, rc), (n_, s_) in sorted(kos.items()):
    kid = f"{ku}-a{asm}-rc{rc}"
    ekle(f"E-KOS-{kid}-n", f"koşum sayısı ({ku}, aşama {asm}, rc {rc})", ku, "—", n_, "<DW>/runs/*/config.json + .done",
         "config.json kuyruk/asama, .done rc sayımı", tip="int", tur="turetim", turetim="sayım")
    ekle(f"E-KOS-{kid}-saat", f"toplam koşum süresi ({ku}, aşama {asm}, rc {rc}) [sa]", ku, "—", s_ / 3600, "<DW>/runs/*/.done",
         "Σ sure_sn / 3600", tip="h", birim="sa", tur="turetim", turetim="Σ .done.sure_sn / 3600",
         notlar="koşum içi süre; günlükteki duvar saatinden (ör. v4 16.15 sa) kuyruk ek yükü kadar küçük olabilir")

# =============================================================================================== 10. literatür bağlamı
z_sat = satir_bul(CIPA, r"zheng_2024_missing, Ek D\.9 Tablo 5\]")
for ad, v in (("h_KR", 0.3582), ("h_GNB", 0.2740), ("h_edge", 0.2937), ("h_adj", 0.1420), ("h_agg", 0.1220), ("Tri-Hom", 0.2903)):
    ekle(f"L-ZHENG-{ad}-gcn-mlp-pearson", "Pearson r(ölçü, GCN−MLP farkı)", ad, "31 gerçek set (Zheng 2024)", v, rel(CIPA),
         f"satır {z_sat}", kaynak="literatur", atif="zheng_2024_missing", tip="oran",
         notlar="Ek D.9 Tablo 5 (arXiv HTML numarası); farklı hedef/protokol/n → yalnız bağlam, sayısal 'kat' iddiası yapılamaz (karar.md §5-10)")
ekle("L-ZHENG-h_KR-p", "p (h_KR, GCN−MLP)", "h_KR", "31 gerçek set", 0.048, rel(CIPA), f"satır {z_sat}", kaynak="literatur",
     atif="zheng_2024_missing", tip="p")
ekle("L-ZHENG-n", "veri seti sayısı", "Zheng 2024", "—", 31, rel(CIPA), f"satır {z_sat}", kaynak="literatur", atif="zheng_2024_missing", tip="int")
ekle("L-INCELE-esik", "İNCELE eşiği |ρ|", "ön-kayıt", "—", 0.80, rel(CIPA), f"satır {satir_bul(CIPA, 'ρ\\| ≥ 0.80')}", kaynak="literatur",
     atif=None, tip="rho", notlar="literatür çıpasından türetilmiş ön-kayıtlı tavan (ANALIZ-PLANI §6.3-3)")
l_sat = satir_bul(CIPA, r"luan_2023_when, Tablo 1\]")
ekle("L-LUAN-kr-hata", "ikili karar hatası (CPM KR/GNB)", "CPM", "9 set × 2 çift = 18", 1, rel(CIPA), f"satır {l_sat}", kaynak="literatur",
     atif="luan_2023_when", tip="int", notlar="/18; homofili ölçüleri ≥ 5/18")
ekle("L-LUAN-hom-hata", "ikili karar hatası (homofili ölçüleri, en az)", "homofili", "18", 5, rel(CIPA), f"satır {l_sat}", kaynak="literatur",
     atif="luan_2023_when", tip="int")
k_sat = satir_bul(CIPA, r"GCN 81\.5 / 70\.3 / 79\.0")
ekle("L-KIPF-cora", "GCN Cora test doğruluğu (public split) [%]", "GCN (Kipf)", "cora", 81.5, rel(CIPA), f"satır {k_sat}", kaynak="literatur",
     atif="kipf_2017_gcn", tip="pp1", birim="%")
TC = pd.read_csv(HA / "tani_cora_gcn.csv").set_index("kosum")
for kk in TC.index:
    ekle(f"E-TANI-cora-{kk}-test", f"tanı koşumu test doğruluğu [%] ({kk})", "GCN", "cora (random20 s0)", float(TC.loc[kk, "test"]),
         rel(HA / "tani_cora_gcn.csv"), f"satır kosum={kk}, sütun test", tip="pp1", birim="%",
         uyari="beklenti ihlali (K3 aşama 2): 69.1 ∉ [70, 90] Kipf sağlık aralığı; teşhis: Platonov mimarisi az etiketli rejimde zayıf "
               "(beklenti-ihlali-k3-v3-cora-gcn.md); boru hattı hatası yok" if kk == "A_platonov_L1" else None)
BI = SON / "beklenti-ihlali-k3-v3-cora-gcn.md"
ekle("E-TANI-cora-pyg-alt", "referans PyG GCN (Kipf ayarı) aynı split, alt [%]", "PyG GCNConv", "cora (random20 s0)", 78.5, rel(BI),
     f"satır {satir_bul(BI, '78.5–82.5')}", tip="pp1", birim="%", notlar="tanı koşumu (sonuçlara girmez)")
ekle("E-TANI-cora-pyg-ust", "referans PyG GCN, üst [%]", "PyG GCNConv", "cora", 82.5, rel(BI), f"satır {satir_bul(BI, '78.5–82.5')}",
     tip="pp1", birim="%", notlar="tanı koşumu")
ekle("E-BLAS-1", "roman-empire s0 h_kr_acc_ham (BLAS 1 iş parçacığı)", "CPM-KR", "roman-empire", 0.44732, rel(DW / "gunluk" / "deney-gunlugu.md"),
     "satır 79", tip="oran", uyari=U_BLAS)
ekle("E-BLAS-2", "roman-empire s0 h_kr_acc_ham (BLAS 2)", "CPM-KR", "roman-empire", 0.44813, rel(DW / "gunluk" / "deney-gunlugu.md"), "satır 79",
     tip="oran", uyari=U_BLAS)
ekle("E-BLAS-4", "roman-empire s0 h_kr_acc_ham (BLAS 4)", "CPM-KR", "roman-empire", 0.44742, rel(DW / "gunluk" / "deney-gunlugu.md"), "satır 79",
     tip="oran", uyari=U_BLAS)
ekle("E-SURE-K5", "K5 test kilidi açılışı", "süreç", "—", Z["acilis"], KZ, "acilis", tip="str")

# =============================================================================================== F1 türetimleri
for k, kid in (("rho_rakip", "rakip"), ("rho_H02", "H02"), ("rho_i", "i")):
    ekle(f"E-F1-rho-{kid}", "F1 panel ρ_val (yeniden hesap)", kid, "19 graf", f1[k], "<WS>/evidence/derived/f1_sacilim.json", k,
         aile={"rakip": "rakip", "H02": "Aile-D", "i": "Aile-K"}[kid], hedef=HEDEF_V, tur="turetim",
         turetim="Spearman(öngörücü, d_best_val); karar_H02.json / ablasyon_H02.json ile < 1e-12", uyari=U_I if kid == "i" else None)
ekle("E-F1-rakip-sifir", "F1: train h_KR = 0 graf sayısı", "train:h_kr", "19 graf", f1["rakip_sifir_graf"], "<WS>/evidence/derived/f1_sacilim.json",
     "rakip_sifir_graf", tip="int", aile="rakip", tur="turetim", turetim="sayım")

# =============================================================================================== 11. Hakem tur 1 (Faz 5) ekleri
# Önekler: E-S7-* (ön-kayıtlı ikincil/duyarlılık, ANALIZ-PLANI §7; B1) · E-H6-M1/M3/M5/M6/B2-* (k6_hakem CPU tahlili; Aile-K,
# betimsel, karar yok) · E-OLC-tam-* (tam-mod ölçü değerleri) · L-LUAN23-* / L-ZHENG24-* (literatür, B2) · E-REP2-* (B2 karar
# düzeyi eşleşme, türetim) · E-HP-* (hiperparametreler, M9).
K6 = SON / "k6_hakem"
U_POSTHOC = "post-hoc, aynı 19 grafta; Aile-K betimsel — karar için kullanılamaz (k6-hakem-tahlil.md §6)"

# ---- B1: ön-kayıtlı ikincil analizler (§7) — H01–H04 kartları ve rakip, val ve test
for h in ("H01", "H02", "H03", "H04"):
    for hd, dosya, etk in (("val", f"karar_{h}.json", HEDEF_V), ("test", f"karar_{h}_K5test.json", HEDEF_T)):
        J = oku_json(SON / dosya)
        kd = rel(SON / dosya)
        ah = "Aile-D"
        for s, sv in J["ikincil_hedefler"].items():
            sk = s.split(":")[0]
            ekle(f"E-S7-{h}-{hd}-{sk}-rho", f"ρ ikincil hedef {s}", h, "19 graf", sv["rho"], kd, f"ikincil_hedefler['{s}'].rho", aile=ah, hedef=etk,
                 notlar="ANALIZ-PLANI §2.2 ikincil, betimsel")
            ekle(f"E-S7-{h}-{hd}-{sk}-delta", f"Δρ ikincil hedef {s}", h, "19 graf", sv["delta_rho"], kd, f"ikincil_hedefler['{s}'].delta_rho",
                 aile=ah, hedef=etk)
            if h == "H01":
                ekle(f"E-S7-rakip-{hd}-{sk}-rho", f"rakip ρ ikincil hedef {s}", "train:h_kr", "19 graf", sv["rho_rakip"], kd,
                     f"ikincil_hedefler['{s}'].rho_rakip", aile="rakip", hedef=etk)
        ya = J["yalniz_accuracy"]
        ekle(f"E-S7-{h}-{hd}-yacc-rho", "ρ, yalnız-accuracy altkümesi (16 graf, §7-e)", h, "16 graf", ya["rho"], kd, "yalniz_accuracy.rho", aile=ah, hedef=etk)
        ekle(f"E-S7-{h}-{hd}-yacc-delta", "Δρ, yalnız-accuracy altkümesi (16 graf)", h, "16 graf", ya["delta_rho"], kd, "yalniz_accuracy.delta_rho",
             aile=ah, hedef=etk)
        if h == "H01":
            ekle(f"E-S7-rakip-{hd}-yacc-rho", "rakip ρ, yalnız-accuracy (16 graf)", "train:h_kr", "16 graf", ya["rho_rakip"], kd,
                 "yalniz_accuracy.rho_rakip", aile="rakip", hedef=etk)
        for kor in ("pearson", "kendall"):
            pk = J["pearson_kendall"][kor]
            for a, met in (("rho", f"{kor} katsayısı"), ("delta", f"{kor} farkı (öngörücü − rakip)"), ("delta_ga_alt", f"{kor} farkı %95 GA alt"),
                           ("delta_ga_ust", f"{kor} farkı %95 GA üst")):
                ekle(f"E-S7-{h}-{hd}-{kor}-{a}", met, h, "19 graf", pk[a], kd, f"pearson_kendall.{kor}.{a}", aile=ah, hedef=etk)
            if h == "H01":
                ekle(f"E-S7-rakip-{hd}-{kor}-rho", f"rakip {kor} katsayısı", "train:h_kr", "19 graf", pk["rho_rakip"], kd,
                     f"pearson_kendall.{kor}.rho_rakip", aile="rakip", hedef=etk)
        ab = J["aile_blok_bootstrap"]
        for a in ("ga_alt", "ga_ust", "p_boot"):
            ekle(f"E-S7-{h}-{hd}-aileblok-{a}", f"aile-blok bootstrap Δρ {a} (§7-b)", h, "8 aile", ab[a], kd, f"aile_blok_bootstrap.{a}",
                 tip="p" if a == "p_boot" else "rho", aile=ah, hedef=etk)
        os_ = J["on_split_duyarlilik"]
        if isinstance(os_, str):
            ekle(f"E-S7-{h}-{hd}-10split-yok", "10-split öngörücü ortalaması (§7-d) hesaplanamadı", h, "19 graf", os_, kd, "on_split_duyarlilik",
                 tip="str", aile=ah, hedef=etk, notlar="öngörücü yalnız S_g split'lerinde hesaplandı → tabloda '--'")
            os_ = None
        if os_ is not None:
            ekle(f"E-S7-{h}-{hd}-10split-rho", "ρ, 10-split öngörücü ortalaması (§7-d)", h, "19 graf", os_["rho"], kd, "on_split_duyarlilik.rho", aile=ah,
                 hedef=etk, uyari="çapraz-split kanalı (graf ortalaması başka split'in val düğümlerini train olarak görebilir); doğrulayıcı değil (karar.md §5-5)")
            ekle(f"E-S7-{h}-{hd}-10split-delta", "Δρ, 10-split öngörücü vs 10-split rakip", h, "19 graf", os_["delta_rho_vs_rakip_10"], kd,
                 "on_split_duyarlilik.delta_rho_vs_rakip_10", aile=ah, hedef=etk, uyari="çapraz-split kanalı; doğrulayıcı değil")
        if h == "H01":
            ekle(f"E-S7-rakip-{hd}-10split-rho", "rakip ρ, 10-split ortalaması", "train:h_kr", "19 graf", os_["rho_rakip_10"], kd,
                 "on_split_duyarlilik.rho_rakip_10", aile="rakip", hedef=etk)
        vg = J["vs_tam_h_gnb"]
        for a in ("delta_rho", "ga_alt", "ga_ust"):
            ekle(f"E-S7-{h}-{hd}-vsgnb-{a}", f"tam-mod CPM-GNB'ye karşı Δρ {a} (§4 ikincil)", h, "19 graf", vg[a], kd, f"vs_tam_h_gnb.{a}", aile=ah, hedef=etk)
        vr = J["vs_R_maks"]
        for a in ("delta_ga_alt", "delta_ga_ust", "p_boot"):
            ekle(f"E-S7-{h}-{hd}-vsRmaks-{a}", f"20 rakibin bootstrap maksimumuna karşı {a} (§4 ikincil)", h, "19 graf", vr[a], kd, f"vs_R_maks.{a}",
                 tip="p" if a == "p_boot" else "rho", aile=ah, hedef=etk)
        ekle(f"E-S7-{h}-{hd}-loo_mae_destek", "LOO-MAE < rakip LOO-MAE (§5.4)", h, "19 graf", J["loo_mae_destek"], kd, "loo_mae_destek", aile=ah, hedef=etk,
             notlar="yalnız TUT alan kart için nitelik; hiçbir kart TUT almadı → kalibrasyon iddiası kurulamaz")
        if h == "H01":
            ekle(f"E-S7-rakip-{hd}-loo_mae", "rakip LOO-izotonik MAE [pp]", "train:h_kr", "19 graf", J["loo_mae_rakip"], kd, "loo_mae_rakip", tip="pp2",
                 birim="pp", aile="rakip", hedef=etk)
            ekle(f"E-S7-sabit-{hd}-loo_mae", "sabit taban LOO MAE [pp]", "sabit (ortalama)", "19 graf", J["loo_mae_sabit"], kd, "loo_mae_sabit", tip="pp2",
                 birim="pp", hedef=etk)
            ekle(f"E-S7-rakip-{hd}-rho", "rakip ρ", "train:h_kr", "19 graf", J["rho_rakip"], kd, "rho_rakip", aile="rakip", hedef=etk)
            ekle(f"E-S7-rakip-{hd}-split-rho", "rakip split-içi ρ ortalaması (§7-c)", "train:h_kr", "19 graf", J["split_duzeyi"]["split_rho_rakip_ort"], kd,
                 "split_duzeyi.split_rho_rakip_ort", aile="rakip", hedef=etk)

# ---- M1: MDE (benzetim + bootstrap-SE) ve TOST benzeri aşağı kalmama
M1 = oku_json(K6 / "m1_mde.json")
KM1 = rel(K6 / "m1_mde.json")
SEN = {0.155: "rxz0155", 0.5: "rxz050", 0.548: "rxz0548", 0.8: "rxz080", 0.834: "rxz0834"}
for s, v_ in M1["mde_benzetim"].items():
    sk = SEN[float(s.split("|")[0][len("r_xz="):].split()[0])]
    bg = s.split("|")[1]
    for a in ("mde80_alpha05", "mde80_holm_m4"):
        ekle(f"E-H6-M1-{sk}-{bg}-{a}", f"MDE (%80 güç) {a}", f"r_xz senaryosu {s.split('|')[0]}", "n=19", v_[a], KM1, f"mde_benzetim['{s}'].{a}",
             tip="rho", aile="Aile-K", uyari=None if v_[a] is not None else "ızgarada (Δρ ≤ maks_delta_pd) %80 güce ulaşılmıyor",
             notlar="Gauss kopulası, Williams T2 çift yönlü, R=4000; None = ulaşılamıyor")
    ekle(f"E-H6-M1-{sk}-{bg}-maks_delta", "geçerli korelasyon matrisi veren en büyük Δρ", f"r_xz senaryosu {s.split('|')[0]}", "n=19",
         v_["maks_delta_pd"], KM1, f"mde_benzetim['{s}'].maks_delta_pd", tip="rho3", aile="Aile-K")  # hakem tur 2 N13: sunum 0.425
    if bg == "bag0":
        ekle(f"E-H6-M1-{sk}-rxz", "r_xz", s.split("|")[0], "n=19", v_["r_xz"], KM1, f"mde_benzetim['{s}'].r_xz", aile="Aile-K")
ekle("E-H6-M1-rho_zy", "rakip ρ_zy (benzetim girdisi)", "train:h_kr", "19 graf", M1["rho_zy"], KM1, "rho_zy", aile="rakip", hedef=HEDEF_V)
GI1 = pd.read_csv(K6 / "m1_guc_izgara.csv")
for bg in (0, 9):
    r_ = GI1[(GI1.r_xz.round(3) == 0.155) & (GI1.bag_rakip == bg) & (GI1.delta_rho.round(3) == 0.425)].iloc[0]
    ekle(f"E-H6-M1-rxz0155-bag{bg}-guc-maks", "güç (α=0.05), Δρ = 0.425 (r_xz 0.155)", "H02 senaryosu", "n=19", float(r_.guc_alpha05),
         rel(K6 / "m1_guc_izgara.csv"), f"satır {int(r_.name) + 2}, sütun guc_alpha05", tip="guc", aile="Aile-K")
    ekle(f"E-H6-M1-rxz0155-bag{bg}-guc-maks-holm", "güç (Holm m=4), Δρ = 0.425 (r_xz 0.155)", "H02 senaryosu", "n=19", float(r_.guc_holm_m4),
         rel(K6 / "m1_guc_izgara.csv"), f"satır {int(r_.name) + 2}, sütun guc_holm_m4", tip="guc", aile="Aile-K")
for sk in ("rxz050", "rxz0548", "rxz080", "rxz0834"):
    mv = KAYIT[[k_["id"] for k_ in KAYIT].index(f"E-H6-M1-{sk}-bag0-mde80_alpha05")]["deger"]
    ekle(f"E-H6-M1-{sk}-rhoxy-gereken", "gereken ρ_xy = ρ_zy + MDE80 (α=0.05, bağsız)", sk, "n=19", M1["rho_zy"] + mv, KM1,
         f"rho_zy + mde_benzetim[{sk}|bag0].mde80_alpha05", aile="Aile-K", tur="turetim", turetim=f"E-H6-M1-rho_zy + E-H6-M1-{sk}-bag0-mde80_alpha05")
ekle("E-H6-M1-rxz0155-rhoxy-gereken", "gereken ρ_xy alt sınırı = ρ_zy + 0.425 (güç 0.77'de, %80'e ulaşılmadı)", "rxz0155", "n=19",
     M1["rho_zy"] + KAYIT[[k_["id"] for k_ in KAYIT].index("E-H6-M1-rxz0155-bag0-maks_delta")]["deger"], KM1, "rho_zy + maks_delta_pd", aile="Aile-K", tur="turetim", turetim="E-H6-M1-rho_zy + E-H6-M1-rxz0155-bag0-maks_delta")
TOST_AD = {"H01": "H01", "H02": "H02", "H03": "H03", "H04": "H04", "(i)": "i", "(ii)": "ii"}
for hd, etk in (("d_best_val", HEDEF_V), ("d_best_test", HEDEF_T)):
    h_ = "val" if hd == "d_best_val" else "test"
    for kk, kv in M1["tost_bootstrap"][hd].items():
        et = TOST_AD[kk]
        ah = "Aile-K" if et in ("i", "ii") else "Aile-D"
        for a, met, tip in (("ga90", "Δρ %90 GA", "rho"), ("se_boot", "bootstrap SE(Δρ)", "rho"), ("mde80_se_alpha05", "MDE80 bootstrap-SE (α=0.05)", "rho"),
                            ("mde80_se_holm_m4", "MDE80 bootstrap-SE (Holm)", "rho"), ("ustun_olmama_d0.1", "aşağı kalmama δ=0.1", None),
                            ("ustun_olmama_d0.2", "aşağı kalmama δ=0.2", None), ("esdegerlik_d0.2", "eşdeğerlik δ=0.2", None),
                            ("ustun_olmama_icin_gereken_marj", "aşağı kalmama için gereken marj (−q05)", "rho"),
                            ("esdegerlik_icin_gereken_marj", "eşdeğerlik için gereken marj", "rho")):
            if a == "ga90":
                ekle(f"E-H6-M1-tost-{et}-{h_}-ga90-alt", met + " alt (q05)", kk, "19 graf", kv[a][0], KM1, f"tost_bootstrap.{hd}['{kk}'].ga90[0]", aile=ah,
                     hedef=etk, notlar="karar.py bootstrap matrisi (B=5000); %95 GA karar JSON'larıyla eşleşti")
                ekle(f"E-H6-M1-tost-{et}-{h_}-ga90-ust", met + " üst (q95)", kk, "19 graf", kv[a][1], KM1, f"tost_bootstrap.{hd}['{kk}'].ga90[1]", aile=ah, hedef=etk)
            else:
                ekle(f"E-H6-M1-tost-{et}-{h_}-{a.replace('.', '')}", met, kk, "19 graf", kv[a], KM1, f"tost_bootstrap.{hd}['{kk}'].{a}",
                     tip=tip or "str", aile=ah, hedef=etk, uyari=U_POSTHOC if et in ("i", "ii") else None)

# ---- M3: protokol-içi plasebo
M3 = oku_json(K6 / "m3_plasebo.json")
KM3 = rel(K6 / "m3_plasebo.json")
for a in ("sayi_010", "maks", "medyan", "H02_delta_degisim", "rakip_rho_degisim", "i_delta_degisim"):
    ekle(f"E-H6-M3-gozlenen-{a}", f"H05 gözlenen: {a}", "20 rakip / kartlar", "19 graf", M3["gozlenen_H05"][a], KM3, f"gozlenen_H05.{a}",
         tip="int" if a == "sayi_010" else "rho", aile="Aile-P", hedef=HEDEF_H5)
PLS = {"P_a_planetoid_3v2": "Pa", "P_b_tum_graflar_60_40": "Pb", "P_c_planetoid_bootstrap": "Pc"}
for pk_, pa in PLS.items():
    P = M3["plasebo"][pk_]
    yer = f"plasebo.{pk_}"
    ekle(f"E-H6-M3-{pa}-cekilis", "plasebo çekiliş sayısı", pa, "split alt kümeleri", P["cekilis"], KM3, f"{yer}.cekilis", tip="int", aile="Aile-K")
    for blok, alanlar in (("sayi_010", ("medyan", "q95", "P_ge_gozlenen")), ("maks_abs", ("medyan", "q95", "P_ge_gozlenen")),
                          ("medyan_abs", ("medyan", "q95", "P_ge_gozlenen")), ("H02_delta_degisim", ("medyan_abs", "q95_abs", "P_abs_ge_gozlenen")),
                          ("i_delta_degisim", ("medyan_abs", "q95_abs", "P_abs_ge_gozlenen")), ("rakip_rho_degisim", ("medyan_abs", "q95_abs"))):
        for a in alanlar:
            if a not in P[blok]:
                continue
            ekle(f"E-H6-M3-{pa}-{blok}-{a}", f"plasebo {blok} {a}", pa, "19 graf", P[blok][a], KM3, f"{yer}.{blok}.{a}",
                 tip="p" if a.startswith("P_") else ("int" if blok == "sayi_010" else "rho"), aile="Aile-K",
                 uyari=("P-b 19 grafı birden yeniden örnekler; H05 (yalnız 3 graf değişir) ile doğrudan kıyaslanamaz" if pa == "Pb" else None))
    if pa == "Pa":
        for olcu, q in P["olcu_q95_abs"].items():
            mod, ad = olcu.split(":")
            ekle(f"E-H6-M3-Pa-q95-{mod}-{ad}", "plasebo P-a %95 |Δρ| (ölçü başına)", olcu, "19 graf", q, KM3, f"{yer}.olcu_q95_abs['{olcu}']",
                 aile="Aile-K", notlar="H05-eşi plasebo: Planetoid {3 split} vs {kalan 2}, 1000 kombinasyon; muhafazakâr (varyans ≈ 2×)")
        for olcu, d_ in M3["gozlenen_H05_olcu"].items():
            mod, ad = olcu.split(":")
            ekle(f"E-H6-M3-gozlenen-{mod}-{ad}", "H05 gözlenen Δρ (plasebo betiğiyle yeniden hesap)", olcu, "19 graf", d_, KM3,
                 f"gozlenen_H05_olcu['{olcu}']", aile="Aile-P", hedef=HEDEF_H5, notlar="h05_sonuc.json rho_degisimi ile aynı tanım")
    ekle(f"E-H6-M3-{pa}-kendi_q95_ustu","kendi plasebo %95'ini aşan ölçü sayısı (/20)", pa, "20 rakip", P["gozlenen_kendi_q95_ustu"], KM3,
         f"{yer}.gozlenen_kendi_q95_ustu", tip="int", aile="Aile-K")
for g, gv in M3["planetoid_hedef_gurultu"].items():
    ekle(f"E-H6-M3-{g}-split-sd", "Δ*_val split std (random20) [pp]", "m*−ResNet", g, gv["sd"], KM3, f"planetoid_hedef_gurultu.{g}.sd", tip="pp2", birim="pp")

# ---- M5: 2×2 {D⁻¹} × {ego}
M5 = oku_json(K6 / "m5_2x2.json")
KM5 = rel(K6 / "m5_2x2.json")
KON = {"Dinv_egosuz": "Dinv-egosuz", "Dinv_egolu": "Dinv-egolu", "ego_ham": "ego-ham", "ego_Dinv": "ego-Dinv", "ana_etki_Dinv": "ana-Dinv",
       "ana_etki_ego": "ana-ego", "etkilesim": "etkilesim"}
for hd, etk in (("d_best_val", HEDEF_V), ("d_best_test", HEDEF_T)):
    h_ = "val" if hd == "d_best_val" else "test"
    B = M5[hd]
    for c, rv in B["rho"].items():
        ekle(f"E-H6-M5-{h_}-hucre-{c}", f"2×2 hücre ρ ({c})", c, "19 graf", rv, KM5, f"{hd}.rho.{c}", aile="Aile-K", hedef=etk,
             notlar="ablasyon.csv ile 4/4 eşleşti (dogrulama_ablasyon_csv)")
    for kad, kv in B["kontrast"].items():
        kid = KON[kad.split(" ")[0]]
        for a, tip in (("gozlenen", "rho"), ("p_boot", "p"), ("se_boot", "rho")):
            ekle(f"E-H6-M5-{h_}-{kid}-{a}", f"2×2 kontrast {kad} {a}", "2×2", "19 graf", kv[a], KM5, f"{hd}.kontrast['{kad}'].{a}", tip=tip, aile="Aile-K",
                 hedef=etk, uyari=(U_POSTHOC + "; p ham (seçim düzeltmesiz)") if a == "p_boot" else None)
        ekle(f"E-H6-M5-{h_}-{kid}-ga-alt", f"2×2 kontrast {kad} %95 GA alt", "2×2", "19 graf", kv["ga"][0], KM5, f"{hd}.kontrast['{kad}'].ga[0]", tip="oran", aile="Aile-K", hedef=etk)
        ekle(f"E-H6-M5-{h_}-{kid}-ga-ust", f"2×2 kontrast {kad} %95 GA üst", "2×2", "19 graf", kv["ga"][1], KM5, f"{hd}.kontrast['{kad}'].ga[1]", tip="oran", aile="Aile-K", hedef=etk)
for c, rv in M5["d_best_val"]["r_ongorucu"].items():
    ekle(f"E-H6-M5-r-{c.replace('~', '-')}", f"öngörücüler arası sıra korelasyonu {c}", c, "19 graf", rv, KM5, f"d_best_val.r_ongorucu['{c}']", aile="Aile-K")

# ---- M6: (i) yapaylık denetimi ve α taraması
RT = pd.read_csv(K6 / "m6_rho_tablo.csv")
for i_, r in RT.iterrows():
    h_ = "val" if r.hedef == "d_best_val" else "test"
    var = str(r.olcu).replace("_", "-").replace(".", "")
    etk = HEDEF_V if h_ == "val" else HEDEF_T
    for a in ("rho", "rho_ga_alt", "rho_ga_ust", "delta_rho", "delta_rho_ga_alt", "delta_rho_ga_ust", "r_xz"):
        ekle(f"E-H6-M6-{var}-{h_}-{a.replace('_', '-')}", f"{a} ({r.olcu})", f"M6 varyantı {r.olcu}", "19 graf" if not str(r.olcu).startswith("izolesiz_") else "4 graf (izoleli)",
             float(r[a]), rel(K6 / "m6_rho_tablo.csv"), f"satır {i_ + 2} (olcu={r.olcu}, hedef={r.hedef}), sütun {a}", aile="Aile-K", hedef=etk,
             uyari=(U_POSTHOC + "; α taraması (i)'nin dar bir tepede olduğunu gösterir — kırılganlık kanıtı, ikinci keşif değil")
             if (str(r.olcu).startswith("alfa") and a == "rho") else
             ("n = 4 graf; Spearman GA'sı anlamsız ([−1, 1]) — yalnız izoleli graflar alt kümesi" if str(r.olcu).startswith("izolesiz_") else None))
KO = oku_json(K6 / "m6_kosul_ozet.json")
KKO = rel(K6 / "m6_kosul_ozet.json")
for m_, vv in KO["medyan_log10_kosul"].items():
    ekle(f"E-H6-M6-kosul-{m_.replace('_', '-')}-medyan", "K_TT medyan log10 koşul sayısı (split 0, ilk 5 tekrar)", m_, "19 graf", vv, KKO,
         f"medyan_log10_kosul.{m_}", tip="pp1", aile="Aile-K")
    ekle(f"E-H6-M6-kosul-{m_.replace('_', '-')}-tekil", "sayısal tekil graf sayısı (log10 koşul > 15)", m_, "19 graf", len(KO["tekil_15_ustu"][m_]), KKO,
         f"len(tekil_15_ustu.{m_})", tip="int", aile="Aile-K")
for a, tip in (("fark_i_H01_medyan_tekil", "pp1"), ("fark_i_H01_medyan_diger", "pp1"), ("rho_dlogkosul_fark", "rho"), ("mannwhitney_p", "p")):
    ekle(f"E-H6-M6-kosul-{a.replace('_', '-')}", a, "(i) − H01", "19 graf", KO[a], KKO, a, tip=tip, aile="Aile-K", birim="pp" if tip == "pp1" else "",
         uyari=U_POSTHOC if a == "mannwhitney_p" else None)
M6T = oku_json(K6 / "m6_tahlil.json")
KM6 = rel(K6 / "m6_tahlil.json")
so = M6T["sayac_ozet"]
for a, vv in (("izoleli-graf", len(so["izoleli_graf"])), ("AX-sifir-satirli-graf", len(so["AX_sifir_satirli_graf"])),
              ("X-sifir-satirli-graf", len(so["X_sifir_satirli_graf"])), ("eps-etkin-graf", len(so["eps_etkin_graf"]))):
    ekle(f"E-H6-M6-sayac-{a}", f"sayaç: {a}", "veri yolu", "19 graf", vv, KM6, f"len(sayac_ozet.{a.replace('-', '_')})", tip="int", aile="Aile-K")
ekle("E-H6-M6-sayac-eps-etkin-tekrar", "EPS kırpmasının devreye girebildiği tekrar", "veri yolu", "19 graf", so["eps_etkin_tekrar"], KM6,
     "sayac_ozet.eps_etkin_tekrar", tip="int", aile="Aile-K", notlar=f"toplam {so['toplam_tekrar']} tekrar")
mk = M6T["mekanizma"]
for a, vv, yer in (("uy-egoA-AX-medyan", mk["uy_ozet"]["uy_egoA_AX"]["medyan"], "mekanizma.uy_ozet.uy_egoA_AX.medyan"),
                   ("uy-egoA-AX-maks", mk["uy_ozet"]["uy_egoA_AX"]["maks"], "mekanizma.uy_ozet.uy_egoA_AX.maks"),
                   ("aci-oran-medyan", mk["aci_oran_ozet"]["medyan"], "mekanizma.aci_oran_ozet.medyan"),
                   ("rho-aci-oran-fark", mk["rho_aci_oran__fark_i_H01"], "mekanizma.rho_aci_oran__fark_i_H01"),
                   ("r-AXdw-DA", mk["r_ozdeslik"]["AX_dw__DA"], "mekanizma.r_ozdeslik.AX_dw__DA"),
                   ("r-DA-AX", mk["r_ozdeslik"]["DA__AX"], "mekanizma.r_ozdeslik.DA__AX"),
                   ("DA-vs-AX-maks-fark", mk["ozdeslik_fark_puan"]["DA_vs_AX_maks"], "mekanizma.ozdeslik_fark_puan.DA_vs_AX_maks")):
    ekle(f"E-H6-M6-mek-{a}", a, "(i)/(ii) mekanizma", "19 graf", vv, KM6, yer, tip="pp1" if "fark" in a and "rho" not in a else ("oran" if a.startswith("uy") else "rho"),
         aile="Aile-K", notlar="uy = val tahmin uyuşmazlık payı; post-hoc mekanizma (k6-hakem-tahlil.md §1–§2)")

# ---- B2: tam-mod CPM-KR / CPM-GNB / h_agg ölçü replikasyonu (Luan 2023 T1, Zheng 2024 Ek T3)
OT = pd.read_csv(SON / "olculer_tam.csv")
OTi = {(r.graf, r.olcu): (float(r.deger), i_ + 2) for i_, r in OT.iterrows() if r.split == "tam"}
LT = WS / "notes" / "luan2023-tablo1.md"
lt = LT.read_text(encoding="utf-8").splitlines()


def kat(p):
    return "0" if p < 0.05 else ("1" if p > 0.95 else "B")


def lsay(s):
    s = s.strip().replace("**", "")
    return None if s in ("—", "-", "") else float(s)


REP2 = {}
for i_, s in enumerate(lt, 1):
    m = re.match(r"\|\s*([a-z-]+)(?: \(Film\))?\s*\|\s*([—\d.]+)\s*\|\s*([—\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", s)
    if not m or i_ > 95:
        continue
    g = m.group(1)
    lkr, lgnb, zkr, zgnb, bkr, bgnb = (lsay(m.group(k_)) for k_ in range(2, 8))
    REP2[g] = {}
    for ol, biz_not, z_, l_ in (("h_kr", bkr, zkr, lkr), ("h_gnb", bgnb, zgnb, lgnb)):
        biz, sat = OTi[(g, ol)]
        assert abs(biz - biz_not) < 1e-6, (g, ol, biz, biz_not)
        ekle(f"E-OLC-tam-{g}-{ol}", f"tam-mod {ol} (p-tabanlı skor)", f"tam:{ol}", g, biz, rel(SON / "olculer_tam.csv"), f"satır {sat} (graf={g}, olcu={ol})",
             tip="oran", aile="replikasyon", uyari=U_BLAS)
        ekle(f"L-ZHENG24-T3-{g}-{ol}", f"Zheng 2024 Ek T3 {ol}", ol, g, z_, rel(LT), f"satır {i_} (§2.1)", tip="oran", kaynak="literatur",
             atif="zheng_2024_missing", notlar="arXiv 2406.18854 HTML Tablo 3; tam-mod, ölçek p-değeri; ≥2 okuma (luan2023-tablo1.md §2)")
        if l_ is not None:
            ekle(f"L-LUAN23-T1-{g}-{ol}", f"Luan 2023 Tablo 1 {'KR_NNGP' if ol == 'h_kr' else 'GNB'}", ol, g, l_, rel(LT), f"satır {i_} (§2.1)", tip="h",
                 kaynak="literatur", atif="luan_2023_when", notlar="arXiv 2304.14274v4 Tablo 1; p-değeri, 2 ondalık; 4 okuma (PubMed = 1.00; hakem okuması yanlış)")
        REP2[g][ol] = (biz, z_, l_)
        ekle(f"E-REP2-{g}-{ol}-zheng", f"karar düzeyi eşleşme (Zheng) {ol}", ol, g, kat(biz) == kat(z_), rel(LT), f"satır {i_}", aile="replikasyon",
             tur="turetim", turetim=f"kat(E-OLC-tam-{g}-{ol}) == kat(L-ZHENG24-T3-{g}-{ol}); kat: p<0.05→0, p>0.95→1, aksi B (Luan Ek H SST0.05)")
        if l_ is not None:
            ekle(f"E-REP2-{g}-{ol}-luan", f"karar düzeyi eşleşme (Luan) {ol}", ol, g, kat(biz) == kat(l_), rel(LT), f"satır {i_}", aile="replikasyon",
                 tur="turetim", turetim=f"kat(E-OLC-tam-{g}-{ol}) == kat(L-LUAN23-T1-{g}-{ol})")
            ekle(f"E-REP2-{g}-{ol}-luanzheng", f"literatür içi eşleşme (Luan–Zheng) {ol}", ol, g, kat(l_) == kat(z_), rel(LT), f"satır {i_}",
                 aile="replikasyon", tur="turetim", turetim=f"kat(L-LUAN23-T1-{g}-{ol}) == kat(L-ZHENG24-T3-{g}-{ol})")
assert len(REP2) == 19, sorted(REP2)
for ol in ("h_kr", "h_gnb"):
    for kay, idx in (("zheng", 1), ("luan", 2)):
        n_ = [g for g in REP2 if REP2[g][ol][idx] is not None]
        ok = sum(kat(REP2[g][ol][0]) == kat(REP2[g][ol][idx]) for g in n_)
        ekle(f"E-REP2-{ol}-{kay}-eslesen", f"karar düzeyi eşleşen graf sayısı ({kay}) {ol}", ol, f"{len(n_)} graf", ok, rel(LT), "§2.1 tablo",
             tip="int", aile="replikasyon", tur="turetim", turetim=f"Σ E-REP2-*-{ol}-{kay}", notlar=f"/{len(n_)}")
        ekle(f"E-REP2-{ol}-{kay}-n", f"kıyaslanan graf sayısı ({kay}) {ol}", ol, "—", len(n_), rel(LT), "§2.1 tablo", tip="int", aile="replikasyon",
             tur="turetim", turetim="sayım")
    n_ = [g for g in REP2 if REP2[g][ol][2] is not None]
    ekle(f"E-REP2-{ol}-luanzheng-eslesen", f"literatür içi eşleşen graf sayısı (Luan–Zheng) {ol}", ol, f"{len(n_)} graf",
         sum(kat(REP2[g][ol][1]) == kat(REP2[g][ol][2]) for g in n_), rel(LT), "§2.1 tablo", tip="int", aile="replikasyon", tur="turetim",
         turetim=f"Σ E-REP2-*-{ol}-luanzheng")
# h_agg (§3): sınandı, eşleşmedi
for i_, s in enumerate(lt, 1):
    m = re.match(r"\|\s*([a-z-]+)\s*\|\s*([—\d.]+)\s*\|\s*(−?[\d.]+)\s*\|\s*([\d.]+)\s*\|\s*$", s)
    if not m or i_ < 100:
        continue
    g = m.group(1)
    biz, sat = OTi[(g, "h_agg")]
    assert abs(biz - float(m.group(4))) < 1e-6, g
    ekle(f"E-OLC-tam-{g}-h_agg", "tam-mod h_agg", "tam:h_agg", g, biz, rel(SON / "olculer_tam.csv"), f"satır {sat} (graf={g}, olcu=h_agg)", tip="oran",
         aile="replikasyon")
    ekle(f"L-ZHENG24-T3-{g}-h_agg", "Zheng 2024 Ek T3 h_agg", "h_agg", g, float(m.group(3).replace("−", "-")), rel(LT), f"satır {i_} (§3)", tip="oran",
         kaynak="literatur", atif="zheng_2024_missing", uyari="tanım farkı olası (Zheng değerleri negatif olabiliyor); 'uyumsuzluk = hata' denemez")
    if lsay(m.group(2)) is not None:
        ekle(f"L-LUAN23-T1-{g}-h_agg", "Luan 2023 Tablo 1 H_agg", "h_agg", g, lsay(m.group(2)), rel(LT), f"satır {i_} (§3)", tip="oran", kaynak="literatur",
             atif="luan_2023_when")
B2L = pd.read_csv(K6 / "b2_luan_karsilastirma.csv")
for i_, r in B2L.iterrows():
    ekle(f"E-H6-B2-{r.graf}-ozdongu-luan", "Luan resmî kodunda korunan / bizde çıkarılan öz-döngü sayısı", "Luan 399b09a öykünmesi", r.graf,
         int(r.luan_oz_dongu), rel(K6 / "b2_luan_karsilastirma.csv"), f"satır {i_ + 2}, sütun luan_oz_dongu", tip="int", aile="replikasyon")
    ekle(f"E-H6-B2-{r.graf}-kosegendisi-fark", "köşegen dışı komşuluk girdisi farkı (Luan − bizim)", "Luan 399b09a öykünmesi", r.graf,
         int(r.kosegen_disi_fark_girdi), rel(K6 / "b2_luan_karsilastirma.csv"), f"satır {i_ + 2}, sütun kosegen_disi_fark_girdi", tip="int", aile="replikasyon")
B2S = pd.read_csv(K6 / "b2_simetri.csv")
for i_, r in B2S.iterrows():
    if r.simetri_eklenen_girdi > 0:
        ekle(f"E-H6-B2-{r.graf}-simetri-pay", "simetrikleştirmenin eklediği yönlü girdi payı", "veri_yukle.standardize", r.graf, float(r.simetri_eklenen_pay),
             rel(K6 / "b2_simetri.csv"), f"satır {i_ + 2}, sütun simetri_eklenen_pay", tip="oran", aile="replikasyon",
             notlar="Luan resmî kodu da nx.Graph ile simetrikleştirir (k6-hakem-tahlil.md §5)")
    if r.ham_oz_dongu > 0:
        ekle(f"E-H6-B2-{r.graf}-ham-ozdongu", "ham PyG öz-döngü (çıkarıldı)", "veri_yukle.standardize", r.graf, int(r.ham_oz_dongu),
             rel(K6 / "b2_simetri.csv"), f"satır {i_ + 2}, sütun ham_oz_dongu", tip="int", aile="replikasyon")

# ---- M9: hiperparametreler (rakip/KURULUM.md + scripts/rakip_kos.py varsayılanları)
KUR = DW / "rakip" / "KURULUM.md"
RK = DW / "scripts" / "rakip_kos.py"
rk = RK.read_text(encoding="utf-8")


def rk_vars(arg):
    m = re.search(rf'add_argument\("--{arg}", type=\w+, default=([^)]+)\)', rk)
    return m.group(1), satir_bul(RK, rf'"--{arg}"')


for hid, met, arg, kur_desen, deger in (("hidden", "gizli boyut", "hidden", r"^\| hidden / heads", 512), ("heads", "GAT başlık sayısı", "heads", r"^\| hidden / heads", 8),
                                        ("dropout", "dropout", "dropout", r"^\| hidden / heads", 0.2), ("lr", "öğrenme oranı (AdamW)", "lr", r"^\| optimizer / lr", 3e-5),
                                        ("wd", "ağırlık azaltımı", "wd", r"^\| optimizer / lr", 0.0), ("adim", "eğitim adımı", "adim", r"^\| adım \| 1000", 1000)):
    dv, ds = rk_vars(arg)
    assert float(dv) == float(deger), (hid, dv)
    ekle(f"E-HP-{hid}", met, "ResNet/GCN/SAGE/GAT (Platonov 2023 protokolü)", "19 graf", deger, rel(KUR), f"satır {satir_bul(KUR, kur_desen)}; "
         f"{rel(RK)} satır {ds} (varsayılan {dv})", tip="str" if hid == "lr" else ("int" if isinstance(deger, int) else "pp1"))
for hid, met, deger, desen_k, desen_r in (
        ("norm", "normalizasyon", "LayerNorm", r"^\| hidden / heads", r'normalization="LayerNorm"'),
        ("ffcarpan", "FF gizli çarpanı", 1, r"hidden_dim_multiplier=1\)", r"hidden_dim_multiplier=1"),
        ("aktivasyon", "aktivasyon", "GELU", r"FeedForwardModule. \(lin → drop → GELU", r"model\.py.*GELU"),
        ("optim", "optimizasyon algoritması", "AdamW (sabit lr, ısınma yok)", r"^\| optimizer / lr", r"torch\.optim\.AdamW"),
        ("secim", "model seçimi", "en iyi val adımı (kesin >), o adımın testi", r"^\| adım \| 1000", r"if v > best_val"),
        ("tohum", "tohum düzeni", "her (graf, model, split) ayrı süreç, torch.manual_seed(split); resmî kod tek süreçte manual_seed(0)",
         r"^\| seed \|", r"torch\.manual_seed\(a\.split\)")):
    ekle(f"E-HP-{hid}", met, "ResNet/GCN/SAGE/GAT", "19 graf", deger, rel(KUR), f"satır {satir_bul(KUR, desen_k)}; {rel(RK)} satır {satir_bul(RK, desen_r)}"
         if hid not in ("aktivasyon",) else f"satır {satir_bul(KUR, desen_k)}; {rel(DW / 'scripts' / 'rakip_model.py')} satır 5",
         tip="int" if isinstance(deger, int) else "str")
ekle("E-HP-port-maks-fark", "port ↔ resmî kod birim testi en büyük sayısal fark", "rakip_model.py (PyG portu)", "birim testleri", 5e-7, rel(KUR),
     f"satır {satir_bul(KUR, r'grad_x 5e-7')} (GAT grad_x 5e-7; GCN/SAGE 1.2e-7; ileri 3e-8)", tip="str")

# =============================================================================================== 12. Faz 5 tur 1 sonrası ekler
# Önekler: L-G1-* (G1 aday havuzu, literature.md §11.4; M16) · E-DOY-* (doymamış eğitim, M8a; k3-baseline-v4 aşama 3) ·
# E-K35-* (K3.5 keşif korelasyonları) · E-BUT-tavan-*/E-BUT-K6-* (bütçe tavanı ve K6 hakem CPU süresi). Türetimler: derivations.md D9.

# ---- L-G1: G1 aday graf havuzu (literature.md §11.4; değerler kaynağın bildirdiği gibi, birebir)
LIT = WS / "notes" / "literature.md"
lit = LIT.read_text(encoding="utf-8").splitlines()
LITR = "<WS>/notes/literature.md"
g1_bas = satir_bul(LIT, r"^### 11\.4 M16")
g1_son = satir_bul(LIT, r"^### 11\.5 ")
G1_ATIF = ((r"platonov_2023_characterizing|Platonov T5", "platonov_2023_characterizing"), (r"bazhenov_2025_graphland|GraphLand", "bazhenov_2025_graphland"),
           (r"luan_2024_revealing|Luan 2024", "luan_2024_revealing"), (r"zheng_2024_missing|Zheng", "zheng_2024_missing"),
           (r"lim_2021_large|LINKX", "lim_2021_large"), (r"hu_2020_ogb|OGB", "hu_2020_ogb"))


def g1_sayi(s):
    """'27,806' → 27806 (int); '50.4K', '1.2M' gibi yuvarlanmış biçimler kaynağın yazdığı gibi metin kalır."""
    s = s.strip()
    return int(s.replace(",", "")) if re.fullmatch(r"[\d,]+", s) else s


G1 = []
for i_ in range(g1_bas, g1_son):
    s = lit[i_ - 1]
    m = re.match(r"^\|\s*(\d+|S\d)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|$", s)
    if not m:
        continue
    no, graf, kay, dug, ken, c_, aile_ = m.groups()
    atif = []
    for desen, anahtar in G1_ATIF:
        if re.search(desen, kay) and anahtar not in atif:
            atif.append(anahtar)
    assert atif, (no, kay)
    ken_ana = ken.split(" (")[0]
    G1.append(dict(no=no, graf=graf, kay=kay, dug=g1_sayi(dug), ken=g1_sayi(ken_ana), ken_ham=ken, c=c_, aile=aile_, satir=i_))
    nid = f"{int(no):02d}" if no.isdigit() else no
    sinirda = not no.isdigit()
    atf = ",".join(atif)
    for alan, met, v, ek_not in (("dugum", "düğüm sayısı (kaynağın bildirdiği)", g1_sayi(dug), None),
                                 ("kenar", "yönsüz kenar sayısı (kaynağın bildirdiği)", g1_sayi(ken_ana),
                                  f"tablo hücresi: '{ken}'" if ken != ken_ana else None),
                                 ("sinif", "sınıf sayısı C", int(c_) if c_.isdigit() else c_, None)):
        notlar_ = "; ".join(x for x in (f"kaynak sütunu: '{kay}'", "sınırda aday (1.17–1.36M kenar), 18'e dahil değil" if sinirda else None,
                                        ek_not, f"aile: {aile_}" if aile_ != "—" else None) if x)
        ekle(f"L-G1-aday-{nid}-{alan}", met, "G1 aday havuzu", graf, v, LITR, f"satır {i_} (§11.4 tablo, # {no}, sütun "
             f"{ {'dugum': 'Düğüm', 'kenar': 'Kenar', 'sinif': 'C'}[alan] })", tip="int" if isinstance(v, int) else "str",
             kaynak="literatur", atif=atf, notlar=notlar_)
kesin = [a for a in G1 if a["no"].isdigit()]
sinir = [a for a in G1 if not a["no"].isdigit()]
twitch = [a for a in kesin if a["aile"] == "Twitch"]
ikili = [a for a in kesin if a["c"] == "2"]
ozet_sat = satir_bul(LIT, r"^\*\*Kesin sayım: 18 aday\*\*")
oz = lit[ozet_sat - 1]
m_oz = re.search(r"Kesin sayım: (\d+) aday\*\* \(Platonov T5: (\d+); GraphLand: (\d+); Luan 2024: (\d+); Zheng 2024: (\d+)\)\. \*\*Sınırda (\d+) aday "
                 r"daha\*\* var \(([\d.]+)–([\d.]+)M kenar\), toplam (\d+)\. .*?\*\*(\d+) aileye\*\* iner: (\d+) Twitch .*?18'in (\d+)'si ikili", oz)
n18, nP, nGL, nL, nZ, n_s, s_alt, s_ust, n21, n_aile, n_tw, n_ik = m_oz.groups()
assert int(n18) == len(kesin) == 18 and int(n_s) == len(sinir) == 3 and int(n21) == len(G1) == 21, (len(kesin), len(sinir))
assert int(n_tw) == len(twitch) == 7 and int(n_aile) == len(kesin) - len(twitch) + 1 == 12 and int(n_ik) == len(ikili) == 12
assert int(nP) + int(nGL) + int(nL) + int(nZ) == 18
s_ken = sorted(a["ken"] for a in sinir if isinstance(a["ken"], int))
assert f"{s_ken[0] / 1e6:.2f}" == s_alt and f"{s_ken[-1] / 1e6:.2f}" == s_ust, (s_ken, s_alt, s_ust)
OZK = f"satır {ozet_sat} (§11.4 'Kesin sayım')"
G1T = f"§11.4 tablo satır {G1[0]['satir']}–{G1[-1]['satir']}"
ekle("L-G1-aday-sayisi", "G1 kesin aday graf sayısı (≤ ~1M yönsüz kenar, 19 grafta yok, kamuya açık)", "G1 aday havuzu", "—", int(n18), LITR, OZK,
     tip="int", kaynak="literatur", atif="platonov_2023_characterizing,bazhenov_2025_graphland,luan_2024_revealing,zheng_2024_missing",
     notlar=f"{G1T} satır sayımıyla doğrulandı (18 numaralı satır)")
for k_, v_, atf in (("platonov", nP, "platonov_2023_characterizing"), ("graphland", nGL, "bazhenov_2025_graphland"),
                    ("luan2024", nL, "luan_2024_revealing"), ("zheng2024", nZ, "zheng_2024_missing")):
    ekle(f"L-G1-kaynak-{k_}", f"G1 aday sayısı (kaynak tablosuna göre: {k_})", "G1 aday havuzu", "—", int(v_), LITR, OZK, tip="int",
         kaynak="literatur", atif=atf)
ekle("L-G1-sinirda-sayisi", "sınırda aday sayısı (1.17–1.36M kenar)", "G1 aday havuzu", "—", int(n_s), LITR, OZK, tip="int", kaynak="literatur",
     atif="hu_2020_ogb,lim_2021_large,luan_2024_revealing,bazhenov_2025_graphland", notlar=f"{G1T} S1–S3 satırlarıyla doğrulandı")
ekle("L-G1-sinirda-kenar-alt", "sınırda adayların en küçük kenar sayısı [M]", "G1 aday havuzu", "—", float(s_alt), LITR, OZK, tip="pp2", birim="M",
     kaynak="literatur", atif="hu_2020_ogb", notlar=f"S1 ogbn-arxiv {s_ken[0]:,} kenar (OGB sayfası); Platonov T5: 1,157,799")
ekle("L-G1-sinirda-kenar-ust", "sınırda adayların en büyük kenar sayısı [M]", "G1 aday havuzu", "—", float(s_ust), LITR, OZK, tip="pp2", birim="M",
     kaynak="literatur", atif="lim_2021_large", notlar=f"S3 Penn94 {s_ken[-1]:,} kenar")
ekle("L-G1-sinir-dahil-toplam", "aday sayısı, sınırdakiler dahil", "G1 aday havuzu", "—", int(n21), LITR, OZK, tip="int", kaynak="literatur",
     tur="turetim", turetim="L-G1-aday-sayisi (18) + L-G1-sinirda-sayisi (3)")
ekle("L-G1-twitch-sayisi", "tek Twitch ailesinden aday sayısı", "G1 aday havuzu", "—", int(n_tw), LITR, OZK, tip="int", kaynak="literatur",
     atif="platonov_2023_characterizing,zheng_2024_missing", notlar=f"{G1T} 'Aile' sütunu sayımıyla doğrulandı (# 7, 8, 14–18)")
ekle("L-G1-aile-sayisi", "bağımsız aile sayısı (aile bağımlılığı hesaba katılınca)", "G1 aday havuzu", "—", int(n_aile), LITR, OZK, tip="int",
     kaynak="literatur", tur="turetim", turetim="L-G1-aday-sayisi − L-G1-twitch-sayisi + 1 = 18 − 7 + 1",
     notlar="7 Twitch alt-grafı aynı platform/öznitelik şeması → aile-blok yeniden örnekleme gerekir")
ekle("L-G1-ikili-sinif-sayisi", "18 kesin adaydan ikili sınıflı (C = 2) olanların sayısı", "G1 aday havuzu", "—", int(n_ik), LITR, OZK, tip="int",
     kaynak="literatur", notlar=f"{G1T} 'C' sütunu sayımıyla doğrulandı; ROC AUC metrik karışımını büyütür (hakem M8b)")
ekle("L-G1-kenar-siniri", "G1 aday ölçütü: kenar sınırı", "G1 aday havuzu", "—", "≤ ~1M yönsüz kenar", LITR, f"satır {g1_bas} (§11.4 başlığı)", tip="str",
     kaynak="literatur", notlar="Zheng T2 bazı setlerde yönlü sayar; sınır yönsüz sayıma göre uygulandı (satır %d)" % satir_bul(LIT, r"^Sayılar kaynağın bildirdiği gibidir"))
n_graf19 = int(len(G))
ekle("L-G1-havuz-toplam", "G1 için ulaşılabilir graf sayısı (mevcut 19 + 18 kesin aday)", "G1 aday havuzu", "—", n_graf19 + int(n18), LITR,
     f"satır {satir_bul(LIT, r'19 \+ 18 = 37')} (önerilen cümle)", tip="int", kaynak="literatur", tur="turetim",
     turetim=f"len(delta_graf.csv) ({n_graf19}) + L-G1-aday-sayisi ({n18})",
     notlar="literature.md '40'lık hedefin sınırında' der; 40, karar.md G1 güç tablosundaki n = 40 sütunudur (E-TUR-F4-*)")
assert n_graf19 + int(n18) == 37

# ---- E-DOY: doymamış eğitim (hakem M8a) — k3-baseline-v4 aşama 3, rc 0; en iyi val adımı ≥ 950 / 1000
DOY_ESIK, DOY_TOPLAM = 950, 1000
doy = []
for d in sorted((DW / "runs").iterdir()):
    if not d.is_dir() or d.name == "kuyruklar":
        continue
    try:
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    except Exception:
        continue
    if cfg.get("kuyruk") != "k3-baseline-v4" or cfg.get("asama") != 3:
        continue
    dn = json.loads((d / ".done").read_text(encoding="utf-8"))
    if dn.get("rc") != 0:
        continue
    mt = dn.get("metrics") or json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    assert int(mt["adim_sayisi"]) == DOY_TOPLAM, (d.name, mt["adim_sayisi"])
    doy.append(dict(graf=cfg["etiket"], model=cfg["varyant"].replace("baseline-", ""), adim=int(mt["en_iyi_adim"]), run=d.name))
DD = pd.DataFrame(doy)
assert len(DD) == 315, len(DD)
DOYK = "<DW>/runs/*/{config.json,.done}"
DOYKON = "config.json kuyruk='k3-baseline-v4', asama=3; .done rc=0; .done.metrics.en_iyi_adim (adim_sayisi = 1000)"
SB = pd.read_csv(HA / "sure_bellek.csv")
sb = {(r.graf, r.model): (float(r.en_iyi_adim_ort), int(r.en_iyi_adim_min), i_ + 2) for i_, r in SB.iterrows()}
HAM = SON / "hata-analizi.md"
U_DOY = ("doymamış eğitim (hakem M8a): en iyi val adımı 1000 adımın son %5'inde → Δ* bu hücrede yapıdan çok eğitim hızı tavanı "
         "taşıyabilir; Platonov protokolüyle aynı (replikasyon YEŞİL), hata değil, sınırlılık (hata-analizi.md B4)")
ekle("E-DOY-kosum-n", "değerlendirilen baseline koşumu", "ResNet/GCN/SAGE", "19 graf", len(DD), DOYK, DOYKON, tip="int", tur="turetim", turetim="sayım",
     notlar="= E-KOS-k3-baseline-v4-a3-rc0-n")
ekle("E-DOY-adim-toplam", "eğitim adımı (toplam)", "ResNet/GCN/SAGE", "19 graf", DOY_TOPLAM, DOYK, ".done.metrics.adim_sayisi (315/315 koşumda 1000)", tip="int")
ekle("E-DOY-esik", "doymamışlık eşiği: en iyi val adımı ≥", "M8a tanımı", "—", DOY_ESIK, rel(HAM), f"satır {satir_bul(HAM, r'Eğitim doymamış')} (B4)", tip="int",
     notlar="eşik hata-analizi.md B4 / hakem-tur1.md M8a'dan (K3.5 tahlilinde konmuş, post-hoc; ön-kayıtlı değil)")
n950 = int((DD.adim >= DOY_ESIK).sum())
n1000 = int((DD.adim == DOY_TOPLAM).sum())
ekle("E-DOY-kosum-n950", "en iyi val adımı ≥ 950 olan koşum", "ResNet/GCN/SAGE", "19 graf", n950, DOYK, DOYKON, tip="int", tur="turetim",
     turetim="Σ [en_iyi_adim ≥ 950]")
ekle("E-DOY-kosum-oran950", "en iyi val adımı ≥ 950 olan koşum oranı", "ResNet/GCN/SAGE", "19 graf", n950 / len(DD), DOYK, DOYKON, tip="oran",
     tur="turetim", turetim="E-DOY-kosum-n950 / E-DOY-kosum-n")
ekle("E-DOY-kosum-n1000", "en iyi val adımı = 1000 (son adım) olan koşum", "ResNet/GCN/SAGE", "19 graf", n1000, DOYK, DOYKON, tip="int",
     tur="turetim", turetim="Σ [en_iyi_adim = 1000]")
ekle("E-DOY-medyan-adim", "en iyi val adımı medyanı (315 koşum)", "ResNet/GCN/SAGE", "19 graf", float(DD.adim.median()), DOYK, DOYKON, tip="pp1",
     tur="turetim", turetim="median(en_iyi_adim)")
for mo, gm in DD.groupby("model"):
    k_ = int((gm.adim >= DOY_ESIK).sum())
    ekle(f"E-DOY-{mo}-n950", f"en iyi val adımı ≥ 950 olan koşum ({mo})", mo, "19 graf", k_, DOYK, DOYKON, tip="int", tur="turetim",
         turetim="Σ [en_iyi_adim ≥ 950]", notlar=f"/{len(gm)}")
    ekle(f"E-DOY-{mo}-oran950", f"≥ 950 oranı ({mo})", mo, "19 graf", k_ / len(gm), DOYK, DOYKON, tip="oran", tur="turetim", turetim=f"n950 / {len(gm)}")
    ekle(f"E-DOY-{mo}-medyan-adim", f"en iyi val adımı medyanı ({mo})", mo, "19 graf", float(gm.adim.median()), DOYK, DOYKON, tip="pp1",
         tur="turetim", turetim="median(en_iyi_adim)")
doy_hucre = []
for (g, mo), gm in DD.groupby(["graf", "model"]):
    k_ = int((gm.adim >= DOY_ESIK).sum())
    ort = float(gm.adim.mean())
    sbo, sbm, sbs = sb[(g, mo)]
    assert abs(ort - sbo) < 0.051 and int(gm.adim.min()) == sbm, (g, mo, ort, sbo)
    doymamis = ort >= DOY_ESIK
    if doymamis:
        doy_hucre.append((g, mo))
    kk = f"E-DOY-{g}-{mo}"
    ekle(f"{kk}-n", "koşum (split) sayısı", mo, g, len(gm), DOYK, DOYKON, tip="int", tur="turetim", turetim="sayım")
    ekle(f"{kk}-n950", "en iyi val adımı ≥ 950 olan split", mo, g, k_, DOYK, DOYKON, tip="int", tur="turetim", turetim="Σ [en_iyi_adim ≥ 950]",
         notlar=f"/{len(gm)}")
    ekle(f"{kk}-oran950", "≥ 950 oranı", mo, g, k_ / len(gm), DOYK, DOYKON, tip="oran", tur="turetim", turetim=f"n950 / {len(gm)}")
    ekle(f"{kk}-medyan-adim", "en iyi val adımı medyanı", mo, g, float(gm.adim.median()), DOYK, DOYKON, tip="pp1", tur="turetim",
         turetim="median(en_iyi_adim)")
    ekle(f"{kk}-ort-adim", "en iyi val adımı ortalaması", mo, g, ort, DOYK, DOYKON, tip="pp1", tur="turetim", turetim="mean(en_iyi_adim)",
         notlar=f"sure_bellek.csv satır {sbs} en_iyi_adim_ort {sbo} ile eşleşti", uyari=U_DOY if doymamis else None)
dg = sorted({g for g, _ in doy_hucre})
ekle("E-DOY-hucre-ort950-n", "ortalama en iyi adımı ≥ 950 olan graf×model hücresi", "ResNet/GCN/SAGE", "57 hücre", len(doy_hucre), DOYK, DOYKON,
     tip="int", tur="turetim", turetim="Σ_hücre [mean(en_iyi_adim) ≥ 950]", notlar="; ".join(f"{g}/{m}" for g, m in doy_hucre))
ekle("E-DOY-graf-ort950-n", "en az bir hücresi doymamış (ort. ≥ 950) graf sayısı", "ResNet/GCN/SAGE", "19 graf", len(dg), DOYK, DOYKON, tip="int",
     tur="turetim", turetim="|{graf : ∃ model, mean(en_iyi_adim) ≥ 950}|")
ekle("E-DOY-graf-ort950-liste", "doymamış graflar (hücre ort. ≥ 950)", "ResNet/GCN/SAGE", "19 graf", ", ".join(dg), DOYK, DOYKON, tip="str",
     tur="turetim", turetim="E-DOY-graf-ort950-n kümesi", notlar="hata-analizi.md B4 ve hakem-tur1.md M8a listesiyle aynı")
assert dg == ["amazon-ratings", "questions", "roman-empire", "tolokers"], dg
dk = DD[DD.graf.isin(dg)]
ekle("E-DOY-graf4-kosum-n950", "4 doymamış graftaki ≥ 950 koşum", "ResNet/GCN/SAGE", "4 graf", int((dk.adim >= DOY_ESIK).sum()), DOYK, DOYKON,
     tip="int", tur="turetim", turetim="Σ [en_iyi_adim ≥ 950], graf ∈ E-DOY-graf-ort950-liste", notlar=f"/{len(dk)}")

# ---- E-K35: K3.5 keşif korelasyonları (hata-analizi/korelasyon.csv)
KORP = HA / "korelasyon.csv"
KR = pd.read_csv(KORP)
n_olc, n_hed, n_mod = KR.olcu.nunique(), KR.hedef.nunique(), KR["mod"].nunique()
assert len(KR) == n_olc * n_hed * n_mod == 240, (len(KR), n_olc, n_hed, n_mod)
assert not KR.duplicated(["mod", "olcu", "hedef"]).any()
b9 = satir_bul(HAM, r"240 korelasyon, p değerleri düzeltilmedi")
ekle("E-K35-kesif-korelasyon-sayisi", "K3.5 keşif korelasyonu sayısı (ölçü × hedef × mod)", "K3.5 hata analizi", "19 graf", len(KR), rel(KORP),
     f"veri satırı sayısı (başlık hariç; {len(KR) + 1} satır)", tip="int", aile="Aile-K", tur="turetim",
     turetim=f"{n_olc} ölçü × {n_hed} hedef × {n_mod} mod", notlar=f"hata-analizi.md satır {b9} (B9) '240 korelasyon' ile eşleşti",
     uyari="p değerleri çoklu karşılaştırma için düzeltilmedi; yalnız keşif (hata-analizi.md B9)")
for a, v in (("olcu", n_olc), ("hedef", n_hed), ("mod", n_mod)):
    ekle(f"E-K35-kesif-{a}-sayisi", f"K3.5 keşif ızgarası: {a} sayısı", "K3.5 hata analizi", "19 graf", int(v), rel(KORP), f"nunique(sütun {a})",
         tip="int", aile="Aile-K", tur="turetim", turetim="sayım")
imx = KR.spearman.abs().idxmax()
ekle("E-K35-kesif-maks-abs-rho", "240 keşif korelasyonu içinde en büyük |Spearman ρ|", f"{KR.loc[imx, 'mod']}:{KR.loc[imx, 'olcu']}", KR.loc[imx, "hedef"],
     float(abs(KR.loc[imx, "spearman"])), rel(KORP), f"satır {imx + 2}, sütun spearman", aile="Aile-K", tur="turetim", turetim="max |spearman|",
     notlar=f"hata-analizi.md satır {satir_bul(HAM, r'240 korelasyon içinde en büyük')} '0.558' ile eşleşti; İNCELE tavanı 0.80 aşılmadı")
assert f"{abs(KR.loc[imx, 'spearman']):.3f}" == "0.558"

# ---- E-BUT: hesap bütçesi tavanı ve K6 hakem CPU tahlili süresi
KONU = DW / "konu.md"
kb = satir_bul(KONU, r"≤24 hesaplama saati")
kt = satir_bul(KONU, r"\*\*8 tur\*\*")
assert re.search(r"≤24 hesaplama saati", KONU.read_text(encoding="utf-8").splitlines()[kb - 1])
ekle("E-BUT-tavan-saat", "hesaplama bütçesi tavanı [sa]", "süreç (ön-kayıt)", "—", 24.0, rel(KONU), f"satır {kb} ('≤24 hesaplama saati')", tip="h", birim="sa")
ekle("E-BUT-tavan-tur", "tur sayısı üst sınırı", "süreç (ön-kayıt)", "—", 8, rel(KONU), f"satır {kt} ('8 tur')", tip="int")
M6LOG = K6 / "m6_kosum.log"
m6s = satir_bul(M6LOG, r"^\[k6-m6\] bitti \d+ s")
m6_sn = int(re.search(r"bitti (\d+) s", M6LOG.read_text(encoding="utf-8").splitlines()[m6s - 1]).group(1))
M3J = oku_json(K6 / "m3_plasebo.json")
TAH = K6 / "k6-hakem-tahlil.md"
ts = satir_bul(TAH, r"M6 varyantları 2885 s ile M3 plaseboları 2908 s paralel")
tsat = TAH.read_text(encoding="utf-8").splitlines()[ts - 1]
m_t = re.search(r"Duvar saati yaklaşık ([\d.]+) sa \(M6 varyantları (\d+) s ile M3 plaseboları (\d+) s paralel", tsat)
ts2 = satir_bul(TAH, r"diğerleri toplam \d+ dk")
dig_dk = int(re.search(r"diğerleri toplam (\d+) dk", TAH.read_text(encoding="utf-8").splitlines()[ts2 - 1]).group(1))
assert int(m_t.group(2)) == m6_sn
ekle("E-BUT-K6-M6-sn", "K6 hakem tahlili M6 varyant koşumu süresi [s]", "k6_hakem_m6_varyant.py (CPU, BLAS 2)", "19 graf", m6_sn, rel(M6LOG),
     f"satır {m6s} ('bitti {m6_sn} s')", tip="int", birim="s", notlar=f"k6-hakem-tahlil.md satır {ts} metniyle aynı")
ekle("E-BUT-K6-M3-sn", "K6 hakem tahlili M3 plasebo koşumu süresi [s]", "k6_hakem_m3_plasebo.py (CPU, BLAS 2)", "19 graf", float(M3J["sure_sn"]),
     rel(K6 / "m3_plasebo.json"), "sure_sn", tip="pp1", birim="s",
     notlar=f"betik içi time.time() ölçümü; k6-hakem-tahlil.md satır {ts} metni {m_t.group(3)} s der (fark {int(m_t.group(3)) - M3J['sure_sn']:.1f} s, "
            "süreç başlatma/yükleme payı olası) → bkz. E-BUT-K6-M3-sn-metin")
ekle("E-BUT-K6-M3-sn-metin", "K6 M3 plasebo süresi, tahlil metnindeki [s]", "k6_hakem_m3_plasebo.py", "19 graf", int(m_t.group(3)), rel(TAH),
     f"satır {ts}", tip="int", birim="s", notlar="makinece okunur kaynağı yok; ölçülen değer E-BUT-K6-M3-sn")
ekle("E-BUT-K6-diger-dk", "K6 diğer CPU analizleri (M5, M1, B2, M6 tahlil) toplam [dk]", "k6_hakem_*", "19 graf", dig_dk, rel(TAH), f"satır {ts2}",
     tip="int", birim="dk", notlar="metin kaynağı; ayrı damga yok")
ekle("E-BUT-K6-duvar-metin", "K6 hakem tahlili duvar saati, tahlil metnindeki [sa]", "k6_hakem_*", "—", float(m_t.group(1)), rel(TAH), f"satır {ts}",
     tip="h", birim="sa", notlar="'yaklaşık'; M6 ile M3 paralel koştu")
k6_is = (m6_sn + float(M3J["sure_sn"])) / 3600 + dig_dk / 60
k6_duvar = max(m6_sn, float(M3J["sure_sn"])) / 3600 + dig_dk / 60
ekle("E-BUT-K6-is-saat", "K6 hakem tahlili süreç-saati toplamı [sa]", "k6_hakem_*", "—", k6_is, rel(TAH), f"satır {ts}; {rel(M6LOG)} satır {m6s}; m3_plasebo.json sure_sn",
     tip="h", birim="sa", tur="turetim", turetim="(E-BUT-K6-M6-sn + E-BUT-K6-M3-sn)/3600 + E-BUT-K6-diger-dk/60",
     notlar="günlük bütçe sayacının sözleşmesi (paralel işlerin süreleri toplanır; deney-gunlugu.md satır 85–87, K4 Tur 2)")
ekle("E-BUT-K6-duvar-saat", "K6 hakem tahlili duvar saati (paralel → en uzun iş + diğerleri) [sa]", "k6_hakem_*", "—", k6_duvar, rel(TAH),
     f"satır {ts}", tip="h", birim="sa", tur="turetim", turetim="max(E-BUT-K6-M6-sn, E-BUT-K6-M3-sn)/3600 + E-BUT-K6-diger-dk/60",
     notlar="tahlil metnindeki 'yaklaşık 1.0 sa' ile tutarlı")
gt = float(f7["saat"]["genel_toplam"][0])
U_BUT = (f"bütçe tavanı aşıldı: K5 sonu {gt} sa + K6 hakem CPU tahlili > 24 sa (E-BUT-tavan-saat). Hakem revizyonu ön-kayıtlı bütçe "
         "dışında; makalede 'bütçe içinde kalındı' denemez, K6 ayrıca beyan edilmeli")
for kid, kv, ad in (("is", k6_is, "süreç-saati"), ("duvar", k6_duvar, "duvar saati")):
    tt = gt + kv
    ekle(f"E-BUT-K6-sonrasi-toplam-{kid}", f"K6 dahil kümülatif hesap saati ({ad} sözleşmesi) [sa]", "süreç", "—", tt, "<WS>/evidence/derived/f7_butce.json",
         "saat.genel_toplam + K6", tip="h", birim="sa", tur="turetim", turetim=f"E-BUT-genel_toplam ({gt}) + E-BUT-K6-{kid}-saat",
         uyari=U_BUT if tt > 24.0 else None)

# =============================================================================================== yaz
evp = WS / "evidence" / "evidence.json"
eski_terk = {}
if evp.exists():
    try:
        for k in json.loads(evp.read_text(encoding="utf-8")).get("kayitlar", []):
            if k.get("durum") == "terk":
                eski_terk[k["id"]] = k
    except Exception:
        eski_terk = {}
for k in KAYIT:
    if k["id"] in eski_terk:
        k["durum"] = "terk"
        k["paradigma"] = eski_terk[k["id"]].get("paradigma")
for i_, k in eski_terk.items():
    if i_ not in _ids:
        KAYIT.append(k)
out = dict(deney_meta=DEN, kayit_sayisi=len(KAYIT),
           ozet=dict(yazilim=sum(k["kaynak"] == "yazilim" and k["tur"] == "olcum" for k in KAYIT),
                     turetim=sum(k["tur"] == "turetim" for k in KAYIT), literatur=sum(k["kaynak"] == "literatur" for k in KAYIT),
                     uyarili=sum("uyari" in k for k in KAYIT)),
           kayitlar=KAYIT)
evp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
if CACHE.exists():
    (CACHE / "evidence_base.json").write_text(json.dumps(dict(out, not_="kapsamsız süperküme; homofili-gnn-onkayit Faz 2 (2026-10-19)"),
                                                          ensure_ascii=False, indent=1), encoding="utf-8")
print("kayıt:", len(KAYIT), out["ozet"])
