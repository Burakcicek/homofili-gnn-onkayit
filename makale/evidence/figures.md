# Figür ve Tablo Envanteri — homofili-gnn-onkayit (Faz 2 + Faz 5 hakem tur 1 revizyonu)

*Plan: `notes/figure-plan.md` (F6 elendi, nitel panel uygulanamaz — gerekçeleri orada; hakem tur 1 değişiklikleri §6). Her float
kod-tabanlı ve yeniden üretilebilir; raster yok. Sayıların kanıt id'leri her `.tex` dosyasının başındaki `% ev:` satırında; tabloların
tam id listesi `evidence/tables/_kullanilan_kanit.json`. `<DW>` = deney_workspace/7-6-homofili. Hakem-öncesi sürümler
`evidence/_arsiv/hakem1-oncesi/` altında.*

## Yeniden üretim (sıra önemli)
```powershell
$py = "<kök>\deney_workspace\7-6-homofili\env\.venv\Scripts\python.exe"; $env:PYTHONIOENCODING='utf-8'; $env:PYTHONDONTWRITEBYTECODE='1'
foreach($f in "f1_sacilim","f2_orman","f3_planetoid","f4_guc","f5_disarida","f7_butce","f8_alfa"){ & $py figures\scripts\$f.py }
& $py evidence\scripts\build_evidence.py      # evidence.json (+ codebase_cache\...\evidence_base.json)
& $py evidence\scripts\build_tables.py        # evidence\tables\*.tex (T7b artık boş taslak; içerik T3'te)
python figures\scripts\onizleme.py            # tek-float sn-jnl önizlemeleri + Overfull + pdf_denetim (figür VE tablo; sistem python: PyMuPDF)
python <kök>\.claude\skills\makale-uret\scripts\tablo_duzen.py --ws . --md notes\tablo-duzen-raporu.md
```
Son koşum (2026-10-20, hakem tur 2 düzeltmeleri N1/N2/N3/N13/N14): 7 figür + 15 tablo önizlemesi rc 0, Overfull \hbox 0,
`pdf_denetim` metin çakışması 0, `tablo_duzen.py` rc 0; evidence.json 3401 kayıt, id ve `deger` önce/sonra özdeş (yalnız 10
`E-H6-M1-*-maks_delta` kaydının `sunum`u üç ondalığa geçti: 0.42→0.425, 0.38→0.375, 0.50→0.500, 0.40→0.400).
Önceki koşum (2026-10-20, hakem tur 1): 7 figür + 15 tablo önizlemesi rc 0, Overfull \hbox 0, `pdf_denetim` metin çakışması 0
(tablolar dahil), `tablo_duzen.py` rc 0 (16 tablo, hepsi `\small`, tam genişlik), başlık bütçesi aşımı 0, paradigma desen taraması
(P-006…P-008 + "TUT almış", "Family", "KILLED") 0.

## Hakem tur 1 — etiket eşlemesi (metin yazarı için)
| Eski etiket | Yeni durum |
|---|---|
| `tab:t3-rakip` | **T3 + eski T7b birleşti** (`T3_rakip.tex`); iki etiket de bu tabloda: `tab:t3-rakip`, `tab:t7b-h05-rho`. `T7b_h05_rho.tex` boş taslak → bulgular.tex'teki `\input{…T7b_h05_rho}` silinebilir (silinmezse hiçbir şey dizmez). |
| `tab:t6-ablasyon` | **T6 + T11 (2×2) birleşti** (`T6_ablasyon.tex`); etiketler `tab:t6-ablasyon` ve `tab:t11-2x2`. Satır sırası 2×2 hücre sırasına göre değişti: H01, (ii), (i), H02. |
| yeni | `tab:t8d-plasebo` (`T8d_plasebo.tex`), `tab:t8e-mde` (`T8e_mde.tex`), `tab:t9-ikincil` (`T9_ikincil.tex`, Ek), `tab:t10-olcu-replikasyon` (`T10_olcu_replikasyon.tex`), `fig:f8-alfa` (`f8_alfa.tex`) |
| değişen başlık/dipnot | T3 (renk kaldırıldı, B5), T5 ((ii) ve H02 satırı), T6 (B3 p aralığı), F2/F4/F5/F7 (M13, B4, M14) |
| hakem tur 2 | T3 Δρ sütunu renksiz (§ / * işaretleri, N1); T8d dipnotu tohum gürültüsü (N2) ve satır/başlıkta "split" → "bölünme"; T8c başlığı "düzeltmesiz ve üç düzeltme" (N13); T9 LOFO hücresi "6/8; 7/8" (N13); T10 dipnotunda CPM skoru = eq:cpm (N14); F8'e $[d_{\mathrm{med}}X\|AX]$ noktası, başlıkta ızgara/limit niteleyicileri (N3). Etiketler değişmedi. |

## main.tex için önsöz gereksinimi (bas-editor)
`\usepackage{xcolor,booktabs,tabularx,array}`, `\usepackage{pgfplots}\pgfplotsset{compat=1.18}`,
`\usepgfplotslibrary{groupplots,statistics}`, `\usetikzlibrary{arrows.meta,calc,plotmarks}`, `\iyi/\kotu` makroları
(figure-style §D), `\newcolumntype{Y}{>{\centering\arraybackslash}X}`, ve `\newcommand{\figdatadir}{<main.tex'e göre>/figures/data}`
(figür dosyaları `\providecommand{\figdatadir}{figures/data}` taşır). XeTeX/tectonic'te Türkçe karakterler için `fontspec`
(önizlemede `\ifXeTeX\usepackage{fontspec}\fi`). Figürler `figure` + `\resizebox{\textwidth}{!}`; tablolar `table` +
`tabular*`/`tabularx{\textwidth}`. Not: `pdf_denetim.py` üst+alt indis istifini (Δ^*_val, h^train_adj) çakışma sayar; üreticiler
alt indisi `{}_{…}` ile kaydırır — yazarlar gövdede de `\Delta^{*}{}_{\mathrm{val}}` kullanmalı.

---

## Figürler (7)

### F1 — `figures/f1_sacilim.tex` (`fig:f1-sacilim`)
- Üretici: `figures/scripts/f1_sacilim.py` · veri: `figures/data/f1_sacilim.dat`
- Kaynak: `<DW>/sonuclar/hata-analizi/delta_graf.csv`, `olculer_train.csv`, `ongorucu_H02.csv`, `ongorucu_H02abl.csv`
  (k5_abl_i_denetim.py ile aynı yükleyici; `d_mekanizma.graf` ile < 1e-4 doğrulandı)
- İçerik: 1×3 saçılım, Δ*_val'e karşı (a) rakip train CPM-KR, (b) H02 (Aile-D), (c) [X‖AX] (Aile-K, keşif); graf ailesi renk+şekil.
- Desteklediği iddia: hata-analizi kırılımı; rakibin doygunluğu (İ7), keşif haritasının sıralama yapısı (İ8).
- ana_mesaj (gövdede anlatılacak): "Rakip train CPM-KR 19 grafın 9'unda tam 0'da bağlanıyor (ρ_val 0.49); H02 (0.62) ve
  keşif haritası [X‖AX] (0.86) aynı graflara sürekli değer veriyor — ama yalnız H02 ön-kayıtlıdır ve rakibi geçemedi." (E-F1-rho-*, E-F1-rakip-sifir)
- Başlık: 30 kelime · önizleme: Overfull 0, metin çakışması 0.

### F2 — `figures/f2_orman.tex` (`fig:f2-orman`)
- Üretici: `figures/scripts/f2_orman.py` · veri: `figures/data/f2_orman.dat`
- Kaynak: `<DW>/sonuclar/ablasyon.csv` (val), `k5_test_tablo.csv` (test); karar JSON'larıyla çapraz denetim.
- İçerik: Δρ (öngörücü − train CPM-KR) orman grafiği, %95 graf-bootstrap GA; Aile-D (H01–H04) ve Aile-K ((i), (ii)); val dolu, test (kör değil) boş.
- Desteklediği iddia: İ2+İ3 (ana negatif sonuç), val–test tutarlılığı.
- ana_mesaj: "Dört Aile-D kartının Δρ GA'sı hem val'de hem testte 0'ı içeriyor (Holm p 0.952–1.000); yalnız Aile-K'daki
  [X‖AX]'in val GA'sı düzeltmesiz olarak 0'ı dışlıyor (+0.37 [0.03, 0.80]), testte artık dışlamıyor (+0.34 [−0.01, 0.77])."
  (E-D-H0x-*-delta_rho*, E-D-H0x-val-p_*_holm_F3, E-K-i-*-delta_rho*)
- Başlık: 29 kelime ("D/K: Aile-D/Aile-K" eklendi; figür içi "Family D/K" → "D/K", M13) · önizleme: Overfull 0, çakışma 0.

### F3 — `figures/f3_planetoid.tex` (`fig:f3-planetoid`)
- Üretici: `figures/scripts/f3_planetoid.py` · veri: `figures/data/f3_cora.dat`, `f3_citeseer.dat`, `f3_pubmed.dat`
- Kaynak: `<DW>/sonuclar/hata-analizi/delta_split.csv` (random20), `delta_split_H05.csv` (%60/20/20), `h05_sonuc.json` (ΔΔ*, GA).
- İçerik: üç Planetoid grafında split-eşli Δ*_val, random20 (K3) → %60/20/20 (Aile-P, H05); ortalama ve ΔΔ* [%95 GA].
- Desteklediği iddia: İ5 (protokol duyarlılığı).
- ana_mesaj: "Tek split şeması değişikliği 15/15 Planetoid split'inde Δ*'ı küçültüyor: cora 27.4 → 13.9 (ΔΔ* −13.5
  [−16.3, −10.7]), citeseer 13.2 → 3.3, pubmed 6.5 → 1.6; üç grafın ortalamasında %60 (cora'da %49 — 'yarıdan fazla' ifadesini
  cora için kullanmayın)." (E-P-*-d_star_val_*, E-P-*-dd_star*, E-TUR-F3-azalan, E-TUR-H05-*-kuculme)
- Başlık: 33 kelime · önizleme: Overfull 0, çakışma 0.

### F4 — `figures/f4_guc.tex` (`fig:f4-guc`)
- Üretici: `figures/scripts/f4_guc.py` · veri: `figures/data/f4_h02.dat`, `f4_i.dat`
- Kaynak: `<DW>/sonuclar/tahlil-tur1/guc_analizi.csv`, `k5_guc_abl_i.csv` (simülasyon yeniden koşulmadı).
- İçerik: Williams T2 (çift yönlü α 0.05) gücü, log-n; H02 gözlenen/yarı etki; [X‖AX] val/test gözlenen ve yarı etki.
- Desteklediği iddia: İ4 (varyans > etki) ve G1 doğrulama tasarımı.
- ana_mesaj (hakem M1 sonrası, YALNIZ PLANLAMA): "Gözlenen fark gerçekse H02'yi %80 güçle ayırt etmek 400–600 graf (≈ 470)
  ister; [X‖AX] için ≈ 23 (val) / ≈ 32 (test), etki yarıya inerse ≈ 125 graf." Gözlenen-etki gücü (0.08) neden olarak
  anlatılmaz (Hoenig & Heisey 2001); çözünürlük için T8e'deki MDE kullanılır. (E-TUR-F4-n80-*, E-GUC-*)
- Başlık: 36 kelime ("Yalnız planlama içindir; D/K: Aile-D/Aile-K" eklendi) · önizleme: Overfull 0, çakışma 0.

### F5 — `figures/f5_disarida.tex` (`fig:f5-disarida`)
- Üretici: `figures/scripts/f5_disarida.py` · veri: `figures/data/f5_lofo.dat`, `f5_logo.dat`, `f5_l2o.dat` (171 satır, **türetildi**, D1)
- Kaynak: `<DW>/sonuclar/k5_abl_i_denetim.json: b_disarida_birakma` + aynı girdi CSV'leri.
- İçerik: (a) LOFO/LOGO/L2O ρ kutu grafikleri (rakip, H02, [X‖AX]); (b) L2O Δρ (H02, [X‖AX]).
- Desteklediği iddia: İ8 (keşif bulgusu kaldıraçsız) — betimsel, Aile-K.
- ana_mesaj (hakem M14 sonrası): "Etkili gözlem analizi: [X‖AX]'in sıralaması tek bir aileye, grafa ya da graf çiftine
  dayanmıyor (LOFO/LOGO/L2O ρ en az 0.82/0.84/0.81). Alt örnekler %89 örtüştüğü için bu bağımsız kanıt değildir ve seçim
  düzeltmesinin yerini tutmaz (seçim düzeltmeli p 0.056–0.355)." Min–maks kıyası (0.81 vs 0.68) ve "171/171" bir test gibi
  sunulmaz. (E-K-b-i-*-min, E-K-c-*)
- Başlık: 40 kelime ("Alt örnekler örtüşür, bağımsız kanıt değildir. D/K: Aile-D/Aile-K." eklendi) · önizleme: Overfull 0, çakışma 0.

### F7 — `figures/f7_butce.tex` (`fig:f7-butce`)
- Üretici: `figures/scripts/f7_butce.py` · veri: `figures/data/f7_butce.dat`, `f7_aday.dat`, `f7_enD.dat`
- Kaynak: `<DW>/gunluk/deney-gunlugu.md` satır 11–19, 86–91; `<DW>/sonuclar/karar.md` satır 7; `karar_duman.json`,
  `karar_H0x.json`, `ablasyon_H02.json` (regex ile okunur, D3).
- İçerik: tur (0/1/2, tick'te kümülatif saat) × ρ_val; en iyi geçerli öngörücü (siyah basamak), tur başına adaylar.
- Desteklediği iddia: Deney kaydı (2 tur, TUT yok, §10 durma kuralı).
- ana_mesaj: "Tur 0'dan Tur 2'ye (kümülatif 21.4 → 23.7 sa) en iyi geçerli ρ_val 0.49'da sabit kaldı; tur başına en iyi
  Aile-D adayı 0.62 (Tur 1, H02) ve 0.15 (Tur 2, H04), hepsi ÖLDÜR; Aile-K keşfi 0.86 karar almadı." (E-BUT-*, E-D-H0x-val-rho, E-K-i-val-rho)
- Başlık: 39 kelime. **B4 düzeltildi:** "TUT almış" kaldırıldı → "Siyah basamak: her tur sonunda geçerli en iyi öngörücü; hiçbir kart
  TUT almadığından her turda rakip train CPM-KR (ρ_val = 0.49)"; lejant "best valid predictor (rival train CPM-KR; no card kept)".
  M13: "D/K = Aile-D/K, killed = ÖLDÜR, Round = Tur" başlıkta. · önizleme: Overfull 0, çakışma 0.

### F8 — `figures/f8_alfa.tex` (`fig:f8-alfa`) — YENİ (hakem tur 1, M6)
- Üretici: `figures/scripts/f8_alfa.py` · veri: `figures/data/f8_alfa.dat`, `f8_birim.dat`, `f8_dmed.dat` (hakem tur 2) · türetim özeti `evidence/derived/f8_alfa.json`
- Kaynak: `<DW>/sonuclar/k6_hakem/m6_rho_tablo.csv` (k6_hakem_m6_tahlil.py; karar.analiz() ile aynı hedef, rakip ve bootstrap).
  α = 0 ≡ `ego0_A` (= H01, A·X; ρ AX ile aynı, betikte assert), α = 1 ≡ `ego_A` (= (i); ablasyon.csv ile < 1e-3, assert).
- İçerik: [αX‖AX] haritasının ρ'su, α ∈ {0, 0.1, 0.3, 1, 3, 10} (kategorik eksen) + ayrı blok-birim noktası + **(hakem tur 2, N3)**
  ayrı $[d_{\mathrm{med}}X\|AX]$ noktası (`alfa_dmed`; α = grafın medyan derecesi; H02 ≡ düğüm başına α_v = d_v'nin medyan-derece özeti;
  ρ_val 0.54 [0.11, 0.82], test 0.43; E-H6-M6-alfa-dmed-*). Başlık: "ızgara ≈3 kat aralıklı, tepe α = 1 yalnız taranan ızgarada"
  ve büyük-α limiti (α → ∞'da ego bloğu baskın, komşu katkısı ve kazanç sinyali sıfıra gider; betikte ızgara oranı assert); val dolu + %95 GA,
  test boş (kör değil); rakip train CPM-KR val (düz) / test (kesikli) yatay çizgiler. Figür içi metin İngilizce.
- Desteklediği iddia: P-006 — (i)'nin 0.86'sı taranan ızgarada ham ölçeğin (α = 1) tepesidir; yapaylık elendi ama ölçeğe duyarlı.
  α = 10'daki düşüş kısmen yapısaldır (büyük-α limiti); kırılganlığın bilgi taşıyan kanıtı α = 0.3 / 3 komşuları ve blok-birimdir.
  H02, eğrinin sağ koluna düşer ($[d_{\mathrm{med}}X\|AX]$ 0.54) — etkileşimin yönüyle betimsel olarak tutarlı (hakem N3-4).
- ana_mesaj (gövdede anlatılacak): "Taranan (≈3 kat aralıklı) ızgarada 0.86 α = 1'de tepe yapar: ρ_val α = 0/0.1/0.3/1/3/10 için
  0.49/0.47/0.70/0.86/0.44/0.19 (test 0.54/0.52/0.74/0.79/0.32/0.09); blokları ayrı ayrı birim norma getirmek ρ'yu 0.50'ye,
  ego ağırlığını grafın medyan derecesine çekmek ([d_med·X‖AX], H02'nin özeti) 0.54'e indirir; α = 10'daki 0.19 kısmen büyük-α
  limitidir (kazanç sinyali → 0), kırılganlığın asıl göstergesi α = 0.3 ve 3 komşularıdır; GA'lar geniştir (α = 1 ile α = 3
  örtüşür), α taraması aynı 19 grafta post-hoc olduğundan ikinci bir keşif değil, kırılganlık kanıtıdır."
  (E-H6-M6-ego0-A-*-rho, E-H6-M6-alfa-{01,03,3,10}-*-rho, E-H6-M6-ego-A-*-rho, E-H6-M6-blok-birim-*-rho, E-H6-M6-alfa-dmed-*-rho)
- Başlık: 39 kelime · önizleme: Overfull 0, metin çakışması 0 (pdf_denetim); görsel denetimde iki sağ çentik etiketi çakışmıyor.

### Elenen / uygulanamayan
- F6 (w_A/w_D mekanizma): ELENDİ — post-hoc mekanizma, ayrı figür ana bulgu gibi öne çıkarır; iki sayı (19/19 w_A > w_D,
  ρ((i)−H02, w_D) = −0.63; `E-K-mek-wA_gt_wD_graf`, `E-K-mek-fark-vs-wD_medyan`) gövdede verilir. Ayrıntı: figure-plan §2.
- Nitel panel: uygulanamaz (görüntü çıktısı yok); figure-plan §3.

---

## Tablolar (15 dosya + 1 boş taslak; hepsi `table` + `\textwidth`, `\small`, caption üstte, booktabs/`\botrule`; tablo_duzen rc 0)

| Dosya | Etiket(ler) | Başlık kelime | Renk kodlaması (yön) | ana_mesaj (gövdede anlatılacak) |
|---|---|---|---|---|
| `T1_replikasyon.tex` | tab:t1-replikasyon | 23 | yok (hepsi tolerans içinde) | "Platonov protokolü 5/5 kapıda tolerans içinde tekrarlandı (SAGE roman-empire 85.73 ± 0.78 vs 85.74 ± 0.67; fark SAGE−ResNet 19.92 vs 19.86); etiket–yapı ölçüleri 95/99. Sınıflandırıcı tabanlı ölçüler için T10." |
| `T2_graflar.tex` | tab:t2-graflar | 23 | yok (betimsel) | "19 graf, 8 aile; etiket oranı %0.3 (pubmed) ile %60 arası — Planetoid'in az etiketli rejimi karıştırıcıdır." |
| `T2b_hedef.tex` | tab:t2b-hedef | 19 | yok (betimsel) | "Δ*_test 16/19 grafta pozitif, 13/19'da p < 0.05; val–test Spearman 0.95; negatifler yalnız WebKB." (test kör değil) |
| `T3_rakip.tex` **(T3 + eski T7b)** | tab:t3-rakip, tab:t7b-h05-rho | 19 | **B5:** ρ sütunlarında renk YOK; ön-kayıtlı rakip renksiz ‡. **N1 (hakem tur 2):** Δρ_H05 sütununda da renk YOK (yön iyi/kötü değil, protokol duyarlılığı); renksiz işaretler, tam değere göre: § = ön-kayıtlı |Δρ| ≥ 0.10 eşiği aşıldı (8/20, `E-P-drho-010-sayi` ile assert), * = |Δρ| kendi P-a plasebo %95'inin üstünde (13/20, `E-H6-M3-Pa-kendi_q95_ustu` ile assert; kural k6_hakem_m3_plasebo.py:133 ile aynı, kesin >). Eğitim-modu h_adj −0.15 yalnız § taşır (plasebo %95 0.16) | "20 rakip ölçünün hiçbirinin ρ_val GA'sı 0'ı dışlamıyor; ön-kayıtlı rakip train CPM-KR 0.49 [−0.01, 0.82] (test 0.45). H05 şeması 8/20 ölçünün ρ'sunu ≥ 0.10 oynatıyor (en çok 0.22) ve 13/20 ölçü kendi plasebo %95'ini aşıyor; eşiği aşan 8 ölçünün biri (eğitim-modu h_adj, −0.15) kendi plasebo %95'inin (0.16) altında kalıyor; en iyi rakibin kimliği değişmiyor." (E-RKP-*, E-P-rho-*, E-H6-M3-Pa-q95-*) |
| `T4_aileD.tex` | tab:t4-aileD | 21 | Δρ yalnız Holm-anlamlıysa (yok → nötr); \kotu{ÖLDÜR} | "Dört ön-kayıtlı kartın hiçbiri Holm sonrası rakipten ayırt edilemiyor (p 0.952–1.000, val ve test); LOGO işaret kararı çoğunluk tabanını (17/19) aşmıyor." |
| `T5_basarisiz.tex` | tab:t5-basarisiz | 17 | \kotu{ÖLDÜR} | "Her başarısızlık ölçülmüş bir mekanizmaya bağlandı: H01 r_xz 0.83; H02 bu r_xz'de Δρ = 0.425'te bile ancak 0.77 güçle saptanır (MDE, T8e); H03 homofilik altkümede −0.29 → 0.81; H04 ebeveynle r 0.98; (ii): D⁻¹ tek blokta yalnız etiketleri dereceyle ağırlıklar, etkileşim T6/T11." **Değişti (hakem M1/M5/P-007):** H02 satırında gözlenen-etki gücü (0.08) yerine MDE; (ii) satırında "birleştirmeden geliyor" yerine 2×2 okuması. |
| `T6_ablasyon.tex` **(T6 + T11)** | tab:t6-ablasyon, tab:t11-2x2 | 20 | yok (Aile-K, post-hoc, p ham) | "Ablasyon merdiveni bir 2×2 etkileşimidir: D⁻¹'in etkisi egosuz +0.01 [−0.33, 0.39], egolu −0.24 [−0.58, 0.06]; ego bloğunun etkisi ham toplamda +0.38 [0.02, 0.85], D⁻¹ altında +0.12 [−0.25, 0.57]; etkileşim val'de −0.25 [−0.55, −0.004] (ham p 0.047), testte −0.21 [−0.53, 0.08]." Hücre ρ'ları: H01 0.49, (ii) 0.50, (i) 0.86, H02 0.62. **B3 düzeltildi:** dipnot seçim düzeltmeli p aralığı T8c'nin üç düzeltmesinin (ham satır hariç) min–maks'ı: **0.056–0.355** (Holm m=6, Bonferroni m=12, max-|T|; aynı kayıtlar). Etkileşim üst ucu üç ondalıkla (−0.004) verilir. (E-H6-M5-*) |
| `T7a_h05.tex` | tab:t7a-h05 | 18 | \kotu = ön-kayıtlı BULGU (i) sağlandı (`bulgu_kosulu_i`) | "Cora ve citeseer'da ΔΔ* ön-kayıtlı 2σ eşiğini aşıyor (−13.5, −9.9); pubmed'de (−4.9) eşik 6.3 aşılmıyor." |
| `T7b_h05_rho.tex` | — (etiket T3'te) | — | — | **BOŞ TASLAK** (yalnız yorum satırı). İçerik T3'e taşındı; `\input` satırı bölüm dosyasından kaldırılabilir. |
| `T8a_vekil.tex` | tab:t8a-vekil | 19 | yok (betimsel) | "Hiçbir etiketsiz istatistik (i) ile mutlak değerce 0.40'tan büyük ilişki göstermiyor (en büyük log₁₀ öznitelik boyutu −0.401 → 'en çok 0.40' yazın); kısmi ρ 0.84–0.88 bandında. log₁₀ öznitelik boyutu Δ* ile −0.64 — post-hoc uyarı." |
| `T8b_disarida.tex` | tab:t8b-disarida | 18 | yok (betimsel) | "(i)'nin LOFO/LOGO/L2O minimumları 0.82/0.84/0.81 — etkili gözlem analizi; alt örnekler örtüşür, bağımsız kanıt değildir (M14)." |
| `T8c_catallanma.tex` | tab:t8c-catallanma | 19 (N13: "düzeltmesiz ve üç düzeltme altında"; sayı satırlardan üretilir) | yok (anlamlılık yalnız düzeltmesiz satırda) | "(i)'nin üstünlüğü düzeltmesiz p 0.009 (W) iken seçim düzeltmesi altında 0.056–0.355 (Holm-6 W 0.056 … Bonferroni-12 bootstrap 0.355) → anlamlı değil." |
| `T8d_plasebo.tex` **YENİ** | tab:t8d-plasebo | 16 (N2: dipnot — K3'te model tohumu = bölünme indeksi, plasebo bölünme ve tohum gürültüsünü birlikte, ayrıştırmadan içerir; üçe iki alt küme → muhafazakâr) | yok (Aile-K, betimsel; P'ler hücrede) | "Planetoid şema değişikliği ölçü ρ'larını aynı şemadaki split örneklemesinin ürettiğinden fazla oynattı: ≥ 0.10 olan ölçü sayısı 8 (muhafazakâr plasebo P-a %95'i 7, P 0.039), en büyük |Δρ| 0.22 (%95 0.19, P 0.007), medyan 0.096 (P < 0.001). Ama H02'nin rakibe farkındaki değişim (−0.07) gürültü tabanının içinde (P 0.097; liberal P-c'de 0.018)." (E-H6-M3-*) |
| `T8e_mde.tex` **YENİ** | tab:t8e-mde | 18 | yok (Aile-K, betimsel) | "n = 19'da %80 güçle saptanabilir en küçük Δρ, rakiple korelasyona göre 0.29–0.40 (Holm m=4: 0.32–0.44); H02'nin r_xz'sinde (0.155) geçerli en büyük farkta (0.425) bile güç 0.77 → ulaşılamaz (gereken ρ_xy ≥ 0.92). Üstün-olmama için gereken marj val'de 0.22 (H01), 0.25 (H02), 0.51 (H03), 0.78 (H04); δ = 0.2'de val'de hiçbir kart, testte yalnız H01. Veri kartların rakipten ne iyi ne kötü olduğunu söylemeye yetmez." (E-H6-M1-*) |
| `T9_ikincil.tex` **YENİ (Ek)** | tab:t9-ikincil | 17 (N13: LOFO hücresi "val; test" biçiminde "6/8; 7/8"; kaynak karar_H0x.json / karar_H0x_K5test.json `lofo_pozitif` ile doğrulandı) | yok (§6.1 F5 betimsel) | "Ön-kayıtlı ikincil ve duyarlılık analizlerinin (plan §7: S1–S3, yalnız-doğruluk, Pearson/Kendall, aile-blok bootstrap, 10-split, split-içi, tam-GNB ve maks-R karşılaştırmaları, LOO-MAE, LOFO, sağlamlık nitelikleri) hiçbiri bir kartın kararını değiştirmedi. H02'nin LOO hatası rakibinkinden küçük (5.69'a karşı 6.14 pp) ama TUT olmadığı için kalibrasyon iddiasına dönüşmez; H04'ün 20 ölçünün maksimumuna karşı GA'sı 0'ın altında kalır ([−0.86, −0.02])." 10-split döngüsellik uyarısı dipnotta. (E-S7-*, E-D-*) |
| `T10_olcu_replikasyon.tex` **YENİ** | tab:t10-olcu-replikasyon | 19 (N14: dipnotta ölçek tanımı = Yöntem eq:cpm — Welch t-testinin çift yönlü p'si, çoğunluk yönüne göre 1−p/2 ya da p/2; Luan'ın tek yönlü p'siyle denkliği koşullu) | yok; ˣ = karar düzeyinde ayrışma (renksiz işaret) | "Tam-mod CPM-KR ve CPM-GNB, 19 grafı kapsayan Zheng vd. değerleriyle karar düzeyinde 18/19 ve 18/19 eşleşti (tolokers KR, amazon-ratings GNB ayrışır); Luan vd.'nin 7 ortak grafına karşı 5/7 ve 6/7. Ayrışan Luan hücreleri (citeseer KR, pubmed KR/GNB), iki yayının da birbirinden ayrıştığı hücrelerdir (Luan–Zheng 5/7, 6/7). Tek önişleme farkı öz-döngüler (citeseer 124, actor 93, texas 16, wisconsin 16, cornell 3, pubmed 3); h_agg iki kaynakla da eşleşmedi (tanım farkı)." Literatür sütunları `kaynak: literatur` (zheng_2024_missing, luan_2023_when). (E-OLC-tam-*, L-ZHENG24-T3-*, L-LUAN23-T1-*, E-REP2-*, E-H6-B2-*) |

Test sütunları her tabloda "†test (kör değil)" dipnotuyla işaretlidir. İstatistik aileleri: Aile-D (H01–H04, ön-kayıtlı),
Aile-P (H05, protokol), Aile-K (ablasyonlar, keşif, hakem tur 1 tahlilleri). [X‖AX] hiçbir başlıkta "önerilen yöntem" değildir.

## Hakem tur 1 kanıt önekleri (evidence.json; mevcut id'ler korunmuştur)
| Önek | Sayı | İçerik / kaynak |
|---|---|---|
| `E-S7-*` | 244 | ANALIZ-PLANI §7 ön-kayıtlı ikincil/duyarlılık (B1): `karar_H0x.json`, `karar_H0x_K5test.json` (ikincil_hedefler, yalniz_accuracy, pearson_kendall, aile_blok_bootstrap, on_split_duyarlilik, vs_tam_h_gnb, vs_R_maks, loo_mae_destek) + rakip/sabit taban |
| `E-H6-M1-*` | 165 | MDE benzetimi, gereken ρ_xy (türetim), TOST benzeri %90 GA ve marjlar: `k6_hakem/m1_mde.json`, `m1_guc_izgara.csv` |
| `E-H6-M3-*` | 106 | plasebo P-a/P-b/P-c ve ölçü başına %95: `k6_hakem/m3_plasebo.json` |
| `E-H6-M5-*` | 82 | 2×2 hücre ρ'ları, 7 kontrast × {val, test} (gözlenen, GA, p, SE), öngörücüler arası r: `k6_hakem/m5_2x2.json` |
| `E-H6-M6-*` | 406 | 27 varyant × {val, test} × 7 alan (α taraması, EPS, izole-hariç, blok-birim…), koşul sayısı, sayaçlar, mekanizma: `k6_hakem/m6_rho_tablo.csv`, `m6_kosul_ozet.json`, `m6_tahlil.json` |
| `E-H6-B2-*` | 25 | Luan resmî kodu öykünmesi: öz-döngü ve köşegen dışı fark; simetrikleştirme payı: `k6_hakem/b2_luan_karsilastirma.csv`, `b2_simetri.csv` |
| `E-OLC-tam-*` | 47 | tam-mod h_KR/h_GNB (19 graf) ve h_agg (9 graf): `sonuclar/olculer_tam.csv` |
| `L-ZHENG24-T3-*` / `L-LUAN23-T1-*` | 47 / 21 | literatür (`kaynak: literatur`; atıf zheng_2024_missing / luan_2023_when): `notes/luan2023-tablo1.md` §2.1, §3 |
| `E-REP2-*` | 76 | karar düzeyi eşleşme (türetim; eşik SST0.05) ve sayımlar |
| `E-HP-*` | 13 | hiperparametreler (M9): `rakip/KURULUM.md` satırı + `scripts/rakip_kos.py` varsayılanı (gizli 512, başlık 8, dropout 0.2, AdamW lr 3e-5, wd 0, 1000 adım, LayerNorm, GELU, FF çarpanı 1, en iyi val adımı, tohum düzeni, port farkı ≤ 5e-7) |
