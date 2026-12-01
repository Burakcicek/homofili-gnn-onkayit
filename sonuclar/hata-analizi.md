# Hata Analizi (K3.5): rakip homofili ölçüleri Δ = GNN − ResNet'i nerede yanlış öngörüyor?

*Tarih: 2026-10-19. Hazırlayan: deney-tahlilci (hata-analizi modu). Bütün sayılar `scripts/hata_analizi.py` çıktısıdır
(`sonuclar/hata-analizi/*.csv`, `ozet.json`; tek dosyalık graf × artık özeti `sonuclar/hata-kirilim.csv`). İki kez koşuldu, sayılar aynı çıktı. Betik seed = 20261019, bootstrap B = 5000 (kısmi korelasyonlarda 2000).*

```powershell
$env:PYTHONIOENCODING='utf-8'; env\.venv\Scripts\python.exe scripts\hata_analizi.py   # workspace kökünden, yaklaşık 2 dk
```

**Girdi.** `runs/*` içinde aşama 3, rc = 0 ve katman taraması olmayan **315 koşum** (kuyruk `k3-baseline-v4`): 19 graf ×
{ResNet, GCN, SAGE}. Ölçüler `olculer_tam.csv` (tüm etiketler) ve `olculer_train.csv` (yalnız eğitim etiketleri; koşulan
split'lerin ortalaması).
**Hedef tanımları** (literatur-cipa §4): Δ_g = skor(g) − skor(ResNet) aynı split'te, puan cinsinden; Δ\* = graf başına
**val** ortalaması yüksek olan GNN (GCN ya da SAGE) − ResNet (H01 kartındaki tanım); Δnorm = Δ/(100 − ResNet).
**Val/test.** Bütün korelasyonlar hem val-Δ hem test-Δ için hesaplandı. **Test sütunları yalnız raporlama içindir; K4'teki
seçim/eleme val-Δ ile yapılmalı.** Graf düzeyinde val-Δ\* ile test-Δ\* arasında Spearman 0.954, Pearson 0.990
(`ozet.json`). Yani val iyi bir vekil ve K4'ün test'e bakması gerekmiyor.
**Ön-kayıt koruması.** H01 adayı (sürekli KR farkı) ve düğüm kovalarından türetilebilecek yeni ölçüler bu fazda Δ ile
**korelasyona sokulmadı**. Burada yalnız rakip ölçüler ve teşhis kırılımları var.

---

## 1. Kapsam ve kırmızı bayraklar

| # | Bayrak | Ölçülen | Etki / öneri |
|---|---|---|---|
| B1 | **GAT kapsamı 0/19.** Aşama 3'te hiç GAT koşumu yok | GAT yalnız aşama 1 (50 adımlık duman), aşama 2 tarama (roman-empire, minesweeper, split 0, L1–5) ve aşama 2 tekil koşumları (roman-empire s1, minesweeper s1, cora s0, texas s0) içinde var (`ozet.json: gat_diger`) | Δ_GAT analizi yapılamaz. Zheng 2024 Ek D.9'daki GAT−MLP sütununun karşılığı yok. K6 sınırlılıklarına yazılmalı ya da K4'te ucuz graflar için ayrı bir kart açılmalı |
| B2 | **Split sayısı eşit değil** | roman-empire ve minesweeper 10 split, diğer 17 graf 5 split (`kapsam_graf_model.csv`) | Yalnız split 0–4 kullanılınca 40 (ölçü × mod × hedef) Spearman değerinin hepsi aynı çıktı (`ozet.json: split04_duyarlilik`) → sıralama etkilenmiyor |
| B3 | **GCN katmanı neredeyse her yerde L = 1** | GCN 17 grafta L = 1, minesweeper'da L = 2. ResNet her yerde L = 3, SAGE her yerde L = 5 (`ozet.json: katman`). Kural iki **heterofilik** tarama grafından aktarıldı. Roman-empire GCN'de val L1 74.26 → L5 70.26 (`katman_taramasi.csv`). Cora'da GCN L1 test 69.1, L2 test 75.5 (`tani_cora_gcn.csv`) | Ön-kayıtlı kuraldan kaynaklanan sistematik bir protokol yanlılığı. Homofilik graflarda Δ_GCN olduğundan düşük çıkıyor olabilir. Bkz. hipotez HM-6 |
| B4 | **Eğitim doymamış** (en iyi adım ≥ 950 / 1000) | amazon-ratings'te üç model de (ort. 983–994), roman-empire GCN/SAGE (982/967), questions GCN (998), tolokers GCN (998) (`sure_bellek.csv`) | Platonov protokolüyle (1000 adım) birebir aynı ve replikasyon YEŞİL olduğu için hata değil. Bu graflarda Δ bir protokol tavanı taşır; sınırlılık olarak yazılmalı |
| B5 | **Train-modu ölçüler Planetoid'de bozuk** | Train ile indüklenen altgrafta kenar sayısı: pubmed 0–4 (ort 0.4), cora ort 18.6, citeseer ort 5.4. pubmed'de 7 etiket ölçüsü 5 split'in 3'ünde NaN. Kalan iki split'in ortalaması train-h_adj = −1.000, train-LI_edge = 1.000 gibi dejenere değerler veriyor (`olculer_graf.csv`, `ozet.json: train_olcu_nan`) | "Yalnız train etiketi" sürümü düşük etiket oranında anlamsızlaşıyor. Train sütunlarındaki korelasyonlar Planetoid nedeniyle güvenilmez. HM-5 |
| B6 | **İNCELE eşiği harfiyen tetiklendi: LOO karar 19/19** | Tam-mod h_adj ile "Δ\*_test > 0" kararı LOO'da 19/19 doğru (çoğunluk tabanı 16/19) (`loo_ongoru.csv`) | **Teşhis: sızıntı değil, aile karıştırıcısı ve gürültü.** Δ\* ≤ 0 olan üç graf da WebKB (wisconsin −3.53, cornell −1.08, texas tam 0.000). h_adj'ı negatif olan graflar da yalnız bu üçü. Hiçbirinin Δ'sı split gürültüsünü aşmıyor (eşleştirilmiş t p = 0.18 / 0.69 / 1.00). Texas'ın Δ'sı tam olarak 0 çünkü 5 split'te toplam doğru sayısı iki modelde aynı. Bit-bit aynı tahmin yok (`esit_tahmin_kontrol.csv`: 210 karşılaştırmanın 0'ı). Val hedefinde aynı kural 16/19 veriyor. Ayrıca tam-mod h_adj test etiketlerini içeriyor. **Bulgu diye raporlanmamalı** |
| B7 | Aykırı split'ler (robust z > 3.5) | chameleon-f split 0 Δ_GCN = 9.79 (medyan 2.17), amazon-ratings s1 Δ_GCN, wisconsin s4 Δ_GCN (`aykiri_split.csv`) | Graf ortalamalarını değiştirecek büyüklükte değil. LOGO etkisi en çok ±0.17 (§3.3) |
| B8 | **WikiCS test maskesi split'ler arasında ortak** | data_manifest: tek test maskesi | WikiCS'de split std'si gerçek belirsizliği eksik gösteriyor. Düğüm kovalarındaki n = düğüm × split |
| B9 | **Çoklu karşılaştırma** | 10 ölçü × 12 hedef × 2 mod = 240 korelasyon, p değerleri düzeltilmedi | §2'deki p < 0.05 değerleri Holm düzeltmesinden sağ çıkmaz. Yalnız keşif amaçlı |
| B10 | `hipotezler/ANALIZ-PLANI.md` **yok** | H01 kartı ana metriği ve öldürme kuralını bu dosyaya bağlıyor (`delta_rho`, `p_williams_holm_F3`) | K4a başlamadan şef ya da hipotez-üreticinin bu dosyayı yazması gerekiyor. Yoksa H01'in kill kuralı uygulanamaz |

Kırmızı bayrak sayısı: **10** (B6 İNCELE niteliğinde, teşhisi yapıldı; diğerleri kapsam, protokol ya da sınırlılık).

---

## 2. Δ tablosu ve rakip ölçülerin öngörü gücü

### 2.1 Graf başına Δ (test, puan; ort, n split) — `delta_graf.csv`, split düzeyi `delta_split.csv`

| graf | aile | metrik | n | ResNet | GCN | SAGE | Δ_GCN | Δ_SAGE | Δ\* (seçilen) | std Δ\* | Δ\*_val | Δ\*norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| minesweeper | platonov-yeni | AUC | 10 | 50.74 | 89.82 | 93.55 | 39.09 | 42.82 | 42.82 (sage) | 1.22 | 41.42 | 0.87 |
| cora | planetoid | acc | 5 | 50.38 | 72.56 | 74.84 | 22.18 | 24.46 | 24.46 (sage) | 2.88 | 27.36 | 0.49 |
| roman-empire | platonov-yeni | acc | 10 | 65.81 | 73.58 | 85.73 | 7.77 | 19.92 | 19.92 (sage) | 0.86 | 20.16 | 0.58 |
| citeseer | planetoid | acc | 5 | 48.28 | 60.16 | 61.82 | 11.88 | 13.54 | 13.54 (sage) | 2.39 | 13.16 | 0.26 |
| tolokers | platonov-yeni | AUC | 5 | 73.22 | 79.42 | 82.59 | 6.20 | 9.36 | 9.36 (sage) | 0.99 | 8.44 | 0.35 |
| pubmed | planetoid | acc | 5 | 67.66 | 72.46 | 74.44 | 4.80 | 6.78 | 6.78 (sage) | 3.38 | 6.48 | 0.21 |
| amazon-ratings | platonov-yeni | acc | 5 | 46.09 | 45.49 | 52.63 | −0.60 | 6.54 | 6.54 (sage) | 0.80 | 7.00 | 0.12 |
| amazon-computers | amazon | acc | 5 | 85.31 | 91.69 | 91.77 | 6.39 | 6.47 | 6.39 (gcn) | 0.54 | 6.70 | 0.43 |
| questions | platonov-yeni | AUC | 5 | 70.72 | 73.12 | 76.43 | 2.40 | 5.72 | 5.72 (sage) | 0.69 | 4.89 | 0.20 |
| wikics | wikics | acc | 5 | 72.96 | 78.43 | 78.66 | 5.47 | 5.70 | 5.70 (sage) | 0.49 | 6.68 | 0.21 |
| amazon-photo | amazon | acc | 5 | 91.08 | 94.45 | 95.19 | 3.37 | 4.11 | 4.11 (sage) | 0.55 | 4.10 | 0.46 |
| actor | actor | acc | 5 | 33.04 | 30.01 | 36.49 | −3.03 | 3.45 | 3.45 (sage) | 1.14 | 2.99 | 0.05 |
| chameleon-filtered | platonov-f | acc | 5 | 38.28 | 40.83 | 39.74 | 2.55 | 1.46 | 2.55 (gcn) | 4.57 | 3.83 | 0.04 |
| coauthor-physics | coauthor | acc | 5 | 96.15 | 96.77 | 96.92 | 0.62 | 0.77 | 0.77 (sage) | 0.10 | 0.89 | 0.20 |
| squirrel-filtered | platonov-f | acc | 5 | 38.23 | 38.89 | 36.81 | 0.66 | −1.42 | 0.66 (gcn) | 1.47 | 1.34 | 0.01 |
| coauthor-cs | coauthor | acc | 5 | 94.47 | 94.55 | 94.66 | 0.09 | 0.19 | 0.19 (sage) | 0.60 | 0.11 | 0.03 |
| texas | webkb | acc | 5 | 76.76 | 57.84 | 76.76 | −18.92 | 0.00 | 0.00 (sage) | 5.41 | 4.07 | −0.01 |
| cornell | webkb | acc | 5 | 73.51 | 51.89 | 72.43 | −21.62 | −1.08 | −1.08 (sage) | 5.60 | −3.73 | −0.06 |
| wisconsin | webkb | acc | 5 | 83.53 | 66.67 | 80.00 | −16.86 | −3.53 | −3.53 (sage) | 4.88 | −1.00 | −0.20 |

### 2.2 Graflar arası öngörü gücü (n = 19; bootstrap %95 GA, graflar yeniden örneklendi) — `korelasyon.csv`

**Birincil hedef Δ\* (test | val):**

| mod | ölçü | Spearman ρ test [GA] | Pearson r test [GA] | Kendall τ test | Spearman ρ val [GA] |
|---|---|---|---|---|---|
| tam | h_edge | 0.281 [−0.260, 0.733] | 0.233 [−0.186, 0.626] | 0.205 | 0.153 [−0.361, 0.640] |
| tam | h_node | 0.253 [−0.286, 0.723] | 0.231 [−0.182, 0.625] | 0.181 | 0.130 [−0.385, 0.637] |
| tam | h_class | 0.149 [−0.380, 0.610] | −0.029 | 0.099 | 0.058 |
| tam | h_adj | 0.286 [−0.307, 0.709] | 0.055 [−0.342, 0.605] | 0.181 | 0.175 [−0.376, 0.653] |
| tam | LI_edge | −0.119 [−0.529, 0.368] | −0.098 | −0.053 | −0.121 |
| tam | LI_node | −0.165 [−0.561, 0.315] | −0.139 | −0.099 | −0.153 |
| tam | h_unb | 0.177 [−0.408, 0.661] | 0.054 | 0.099 | 0.091 |
| tam | h_agg | 0.011 [−0.414, 0.433] | 0.089 | −0.041 | −0.002 |
| tam | h_KR | 0.256 [−0.282, 0.695] | 0.423 [−0.242, 0.832] | 0.213 | 0.274 [−0.264, 0.711] |
| tam | h_GNB | **0.383** [−0.101, 0.759] | 0.458 [−0.079, 0.790] | 0.322 | **0.385** [−0.101, 0.759] |
| train | h_KR | **0.450** [−0.063, 0.806] | **0.543** [−0.099, 0.908] | 0.357 | **0.491** [−0.011, 0.825] |
| train | h_GNB | 0.318 [−0.182, 0.724] | 0.453 | 0.249 | 0.320 |
| train | h_adj | 0.207 [−0.345, 0.649] | 0.070 | 0.111 | 0.184 |
| train | LI_edge | 0.016 [−0.463, 0.523] | −0.040 | 0.041 | −0.009 |

- **En iyi rakip:** train-modu h_KR, ρ = 0.450, %95 GA [−0.063, 0.806], p = 0.053 (val: 0.491 [−0.011, 0.825]).
  Tam modda en iyisi h_GNB, ρ = 0.383 [−0.101, 0.759]. **Δ\* için Spearman GA'larının hiçbiri 0'ı dışlamıyor.**
- **Literatürle karşılaştırma:** Zheng 2024 Ek D.9'daki en iyi değer h_KR için |r| ≈ 0.36 (GCN−MLP, n = 31, p = 0.048).
  Bizdeki Pearson: tam h_KR–Δ_GCN 0.451, train h_KR–Δ_GCN 0.541 [0.062, 0.843]. **Aynı mertebe, biraz yukarıda**, n = 19 ve
  GA geniş. İNCELE tavanı |ρ| ≥ 0.80 hiçbir hedefte aşılmadı: 240 korelasyon içinde en büyük |ρ| = 0.558
  (tam h_adj, Δnorm_GCN).
- **Etiket bilgilendiriciliği (LI), Platonov 2023'ün gerçek veride önerdiği ölçü, Δ\* ile negatif işaretli**
  (−0.12 / −0.17). Mekanizma §3.1'de.
- **Eşleştirilmiş bootstrap farkı** (`eniyi_vs_diger_bootstrap.csv`): train h_KR'ın ana rakiplere göre Δρ GA'sı 0'ı
  içeriyor (h_adj'a karşı +0.243 [−0.405, 0.923]). Yalnız h_agg'a (+0.727 [0.006, 1.253]) ve h_GNB'ye karşı (val'de
  +0.171 [0.016, 0.347]) ayrışıyor. **Rakipler arasında istatistiksel olarak tek bir şampiyon yok.**
- **LOO-izotonik öngörü** (`loo_ongoru.csv`, Δ\*_test): tam moddaki 10 ölçünün **hepsi** (LOO-MAE 8.02–8.83 puan),
  sabit-ortalama tahmininden (7.90) kötü. Yalnız train h_KR sabit tahmini geçiyor: 6.97 (val'de 6.14'e karşı 7.75).

### 2.3 Hedef tanımına duyarlılık: GCN ile SAGE farklı ölçülerle öngörülüyor

| hedef (test) | en iyi tam-mod ölçü, Spearman [GA] | not |
|---|---|---|
| Δ_GCN | h_adj 0.391 [−0.169, 0.792]; Pearson h_edge 0.531 **[0.212, 0.790]** | Etiket homofilisi GCN'in kazancını izliyor |
| Δnorm_GCN | h_adj **0.558 [0.088, 0.842]**, h_edge 0.540 [0.102, 0.831] | Spearman GA'sı 0'ı dışlayan tek hedef ailesi (düzeltmesiz) |
| Δ_SAGE | h_GNB 0.318; h_adj 0.289 [−0.295, 0.671] | Etiket ölçüleri SAGE kazancını açıklamıyor |
| Δnorm_SAGE | h_adj 0.446 [−0.079, 0.804] | |
| Δ\* (15/19 grafta SAGE seçildi) | h_GNB 0.383 / train h_KR 0.450 | Kazanan ölçü hedefe göre değişiyor |

**Sonuç:** Homofili ölçüleri **ortalama toplayan, egoyu komşuyla karıştıran GCN'in** kazancını kısmen öngörüyor. Ego ile
komşuyu ayrı tutan SAGE'in kazancını (yani Δ\*'ı) öngöremiyorlar. WebKB'de Δ_GCN −17 ile −22 arasında, Δ_SAGE ise −3.5 ile
0 arasında. Roman-empire'da Δ_GCN 7.8, Δ_SAGE 19.9.

---

## 3. Kırılım: rakip ölçüler nerede yanılıyor?

### 3.1 Aileye göre (tam mod, Δ\*_test; artık = Δ − LOO-izotonik tahmin, puan) — `aile_ozet.csv`

| aile (n) | Δ\* | ResNet | etiket oranı | h_adj | LI_edge | h_KR | artık h_adj | artık h_edge | artık LI_edge | artık h_KR |
|---|---|---|---|---|---|---|---|---|---|---|
| platonov-yeni (5) | 16.87 | 61.31 | 0.50 | 0.04 | 0.03 | 0.40 | **+9.29** | **+11.10** | **+10.32** | +8.75 |
| planetoid (3) | 14.93 | 55.44 | 0.03 | 0.71 | 0.48 | 0.33 | +5.43 | +3.70 | +7.48 | +6.68 |
| amazon-copurchase (2) | 5.25 | 88.19 | 0.60 | 0.73 | 0.60 | 0.00 | −5.06 | −7.19 | −3.60 | +0.16 |
| wikics (1) | 5.70 | 72.96 | 0.05 | 0.58 | 0.37 | 0.00 | −4.57 | −5.21 | −2.07 | +0.65 |
| actor (1) | 3.45 | 33.04 | 0.48 | 0.00 | 0.00 | 0.00 | −6.52 | +0.36 | −4.51 | −1.77 |
| platonov-filtered (2) | 1.61 | 38.26 | 0.48 | 0.02 | 0.01 | 1.00 | −8.74 | −2.08 | −6.50 | **−21.36** |
| coauthor (2) | 0.48 | 95.31 | 0.60 | 0.83 | 0.68 | 0.00 | **−10.22** | **−12.55** | −9.31 | −4.97 |
| webkb (3) | −1.54 | 77.93 | 0.48 | −0.23 | 0.16 | 0.00 | −0.77 | −5.45 | **−9.86** | −7.14 |

Graf düzeyinde en büyük ortalama |LOO artığı| (10 ölçünün ortalaması, `artik_uzlasi.csv`):
**minesweeper +36.7** (10/10 ölçüde pozitif), **roman-empire +16.5** (10/10), **cora +14.7** (10/10), **wisconsin −10.2**
(0/10), **coauthor-cs −9.6**, **coauthor-physics −9.4**, **squirrel-f −9.4** (her biri 0/10).

**Rakip ölçülerin çöktüğü rejimler:**
1. **Yapılı heterofili (platonov-yeni: minesweeper, roman-empire, tolokers):** Etiket homofilisi 0'a yakın
   (h_adj ≤ 0.09, LI ≤ 0.11), Δ ise büyük. Bütün ölçüler Δ'yı **küçümsüyor**. Kazanç, aynı etiketli komşulardan değil
   komşu özniteliklerinden geliyor (§3.5).
2. **Öznitelik doygunluğu (coauthor, amazon-photo):** Homofili en yüksek değerlerinde (h_adj 0.79–0.87), ResNet 91–96.
   Ölçüler Δ'yı **abartıyor**, çünkü öznitelik grafın vereceği bilgiyi zaten taşıyor.
3. **CPM p-skoru doygunluğu (squirrel-f, chameleon-f, amazon-ratings):** Tam-mod h_KR = 1, ama Δ\* 0.66 / 2.55 / 6.54.
   Artık −20 ile −23 arasında: yanlış pozitif. h_KR tam modda ikili: 5 grafta 1, 14 grafta 0 (`olculer_graf.csv`).
4. **Küçük, gürültülü WebKB:** LI_edge 0.13–0.19 (ikili Platonov graflarındaki ~0 değerinden **yüksek**), Δ\* ≤ 0.
   LI sıralamayı **tersine** çeviriyor (artık −9.9).
5. **Metrik karışımı:** Üç AUC grafı (ikili, dengesiz) için h_class/h_adj/LI ≈ 0 ama Δ 5.7–42.8. `auc_mi` göstergesi
   ile Δ\* arasında ρ = 0.395. Yalnız accuracy kullanan 16 grafta h_adj ρ 0.286'dan 0.385'e çıkıyor (`rejim_altkume.csv`).

### 3.2 Homofili rejimine göre işaret dönmesi — `rejim_altkume.csv`, `rejim_karistirici.csv`

| alt küme (n) | h_adj | h_edge | h_unb | LI_node | h_agg | h_GNB | h_KR | Δ\* ile ResNet_norm | Δ\* ile log etiket oranı |
|---|---|---|---|---|---|---|---|---|---|
| tümü (19) | 0.29 | 0.28 | 0.18 | −0.16 | 0.01 | 0.38 | 0.26 | −0.38 | −0.03 |
| heterofilik, h_adj < 0.5 (11) | **0.58** | 0.48 | 0.36 | **−0.62** | −0.07 | 0.26 | 0.21 | −0.40 | 0.83\* |
| homofilik, h_adj ≥ 0.5 (8) | **−0.52** | −0.36 | **−0.71** | **−0.71** | **−0.74** | 0.76 | 0.58 | **−0.98** | −0.55 |

(Değerler Spearman ρ, Δ\*_test. \*Heterofilik altkümede etiket oranı yalnız 0.47–0.50 aralığında değişiyor. Bu ρ, Geom-GCN
split'li küçük klasik graflarla Platonov'un %50 split'li büyük graflarının **aile farkını** taşıyor. Aynı altkümede log n
ile ρ = 0.79.)

- **Homofilik rejimde etiket ölçüleri ters işaret veriyor.** Homofili arttıkça GNN kazancı azalıyor. Bu rejimde Δ\*
  neredeyse tamamen ResNet'in bıraktığı payla belirleniyor (ρ = −0.98; val-ResNet ile de −0.98). **Uyarı:** ResNet skoru
  Δ'nın içinde eksi işaretle yer alıyor. GNN skoru tavana yakın sabit kaldığında bu ilişki kısmen mekaniktir. Δnorm bu
  ortak terimi büyük ölçüde temizliyor: homofilik altkümede h_adj–Δnorm\* = −0.17.
- **Heterofilik rejimde** etiket ölçüleri beklenen yönde (h_adj 0.58), LI ise **ters** yönde (−0.57 / −0.62).
- **Graf çıkarma (LOGO) etkisi** (`logo_etki.csv`): Tek bir graf çıkarıldığında ρ en çok ±0.17 değişiyor (roman-empire
  çıkınca h_edge/h_node +0.17). Zayıflık tek bir aykırı graftan kaynaklanmıyor, yapısal.

### 3.3 Karıştırıcılar ve kısmi korelasyon (sıra tabanlı) — `karistirici_korelasyon.csv`, `kismi_korelasyon.csv`

Δ\*_test ile karıştırıcılar arasındaki Spearman: log etiket oranı −0.034 (p 0.89); ResNet_norm (şans düzeltmeli ResNet
skoru) −0.375; log n +0.422 (p 0.07); sınıf sayısı C −0.034; normalize entropi 0.035; ortalama derece −0.046; AUC
göstergesi 0.395.

Ölçülerin karıştırıcılarla ilişkisi (tam mod, Spearman): **h_KR / h_GNB ile ResNet_norm −0.70 / −0.74**,
**LI_edge / LI_node ile ResNet_norm +0.73 / +0.76**, LI ile C +0.60 / +0.64, LI ile AUC göstergesi −0.55 / −0.58.

| ölçü (tam) | ham ρ | kısmi \| etiket oranı [GA] | kısmi \| ResNet_norm | kısmi \| etiket + ResNet [GA] | kısmi \| log n |
|---|---|---|---|---|---|
| h_edge | 0.281 | 0.299 [−0.254, 0.762] | 0.416 | 0.402 [−0.241, 0.869] | 0.070 |
| h_adj | 0.286 | 0.304 [−0.257, 0.719] | **0.486** | 0.478 [−0.136, 0.838] | 0.099 |
| h_class | 0.149 | 0.160 | **0.440** | 0.444 [−0.193, 0.835] | −0.027 |
| LI_edge | −0.119 | −0.116 | **0.246** | 0.307 [−0.212, 0.714] | −0.174 |
| h_KR | 0.256 | 0.254 | **−0.007** | −0.035 [−0.605, 0.495] | 0.396 |
| h_GNB | 0.383 | 0.392 [−0.101, 0.770] | **0.167** | 0.170 [−0.484, 0.637] | 0.503 |
| h_KR (train) | 0.450 | 0.468 [−0.025, 0.818] | 0.278 | 0.294 [−0.305, 0.748] | 0.551 |

- **CPM ölçülerinin (h_KR/h_GNB) öngörü gücünün çoğu "öznitelik zayıf → graf yardım eder" bilgisinden geliyor.**
  ResNet_norm kontrol edilince h_KR −0.007'ye, h_GNB 0.167'ye düşüyor.
- **Etiket ölçülerinde tersi oluyor:** öznitelik bilgisi kontrol edilince güçleniyorlar (h_adj 0.286 → 0.486, LI işaret
  değiştirip +0.246). İki bilgi kaynağı **tamamlayıcı**. Hiçbiri tek başına yetmiyor.
- **Etiket oranı kontrolü sonucu neredeyse değiştirmiyor** (bütün ölçülerde |değişim| ≤ 0.04, train h_agg hariç).

### 3.4 Etiket oranı (K2 kararı) ve Cora / ResNet düşüklüğü

- Etiket oranı graf düzeyinde Δ ile ilişkisiz (ρ = −0.03; Pearson −0.16). Kısmi korelasyonlar §3.3'te. **Küresel bir
  karıştırıcı değil**, ama **homofilik rejimde etkili**: o rejimde log etiket oranı ile Δ\* arasında ρ = −0.55. Düşük
  etiketli Planetoid ve WikiCS'nin Δ'sı, %60 etiketli Amazon/Coauthor'dan büyük.
- **Cora:** ResNet 50.38, SAGE 74.84, Δ\* 24.46. 10/10 ölçüde pozitif artık (+14.7). Platonov ResNet'i 140 etiketle aç
  kalıyor (ECE 0.331, modeller arasında en kötü kalibrasyon: `kalibrasyon.csv`). GNN etiketsiz komşuların özniteliklerini
  yayarak bu açığı kapatıyor. Cora'da kazancın 20.5 puanı yerel homofilisi > 0.8 olan test düğümlerinden geliyor (§3.5).
  Citeseer de benzer (ResNet 48.28, Δ\* 13.54, artık +3.8). Pubmed (60 etiket) beklenenin altında kalıyor (artık −2.1).
- **GCN-Cora (aşama 2'de 69.1; aşama 3'te ort. 72.56):** Bunun iki bileşeni var. (i) Mimari ve ayar
  (beklenti-ihlali raporu, H4: Platonov mimarisiyle ~8 puan altında). (ii) **L = 1 seçimi** (L = 2 ile +6.4, B3). Δ_GCN
  (Cora) bu yüzden olduğundan **düşük**, Δ\* ise SAGE seçildiği için (L = 5) bu yanlılıktan etkilenmiyor.
- Protokol karşılaştırması (türetilmiş, farklı protokol): Geom-GCN 48/32/20 split'inde Cora MLP 74.75, GCN 87.28 →
  fark 12.53 [zhu_2020_beyond, Tablo 5]. Bizim random20 Δ_GCN'imiz (22.18) bunun yaklaşık iki katı. Etiket oranı Planetoid
  içinde Δ'yı büyütüyor (yön tutarlı; büyüklük bizim protokolümüzde ölçülmedi → HM-5).

### 3.5 Düğüm düzeyi: yerel homofili kovalarında GNN − ResNet doğru-tahmin farkı (test düğümleri, split'ler toplanmış, seçilen GNN) — `dugum_kova.csv`

*Yerel homofili h_v = aynı etiketli komşu oranı, **tüm etiketlerle** hesaplandı. Yalnız teşhis içindir, öngörücü değildir.
"pay" = test düğümlerindeki oran, "katkı" = graf düzeyindeki Δ_acc'ye katkı (puan).*

| graf | h_v ∈ [0, 0.2] pay / fark / katkı | (0.2, 0.6] pay / fark | (0.6, 1] pay / fark / katkı | yorum |
|---|---|---|---|---|
| roman-empire (SAGE) | 0.90 / **+18.9** / +16.9 | 0.09 / +32.8, +17.7 | 0.01 / +44.9, +36.4 / +0.4 | Kazancın %85'i heterofilik düğümlerden geliyor. Etiket homofilisi bunu göremiyor |
| minesweeper (SAGE)\* | 0.10 / **+70.8** / +7.0 | 0.15 / +61.4, +2.7 | 0.75 / −8.9, −4.6 / −5.0 | Kazanç düşük-h_v azınlık düğümlerinde (eşik-doğruluğu) |
| cora (SAGE) | 0.07 / −13.1 / −0.9 | 0.13 / −0.4, +15.4 | 0.81 / +30.9, +30.0 / **+24.1** | Klasik homofili mekanizması |
| coauthor-cs (SAGE) | 0.03 / **−45.0** / −1.4 | 0.13 / −13.4, +3.5 | 0.83 / +4.7, +1.6 / +1.8 | Tavan: yüksek h_v'de ResNet zaten 94–98 |
| squirrel-f (GCN) | 0.60 / −7.1 / −4.2 | 0.38 / +11.9, +13.7 | 0.02 / +2.6, +41.7 / +0.3 | Kazanç ve kayıp birbirini götürüyor → Δ ≈ 0.7 |
| amazon-ratings (SAGE) | 0.37 / −1.3 / −0.5 | 0.45 / +5.7, +11.1 | 0.17 / +17.2, +24.6 / +3.3 | Kazanç h_v ile monoton artıyor |
| wisconsin (SAGE) | 0.71 / −5.5 / −3.9 | 0.20 / +23.5, −3.1 | 0.10 / −13.3, 0.0 / −0.8 | Küçük n, gürültü |

\*AUC graflarında kovalar 0 eşikli doğrulukla hesaplandı. Dengesiz ikili graflarda h_v sınıfla güçlü biçimde bağlantılı
(yüksek h_v ≈ çoğunluk sınıfı). Bu kovalar AUC kazancının dağılımını yalnız yaklaşık olarak gösteriyor (sınırlılık).

Homofilik graflarda h_v ≤ 0.2 kovasındaki kayıplar (seçilen GNN): coauthor-cs −45.0, coauthor-physics −37.6, pubmed −20.8,
amazon-photo −18.2, wikics −18.1, amazon-computers (GCN) −13.8, cora −13.1. Bu, Mao 2023'teki yapısal farklılık
bulgusunun bizim protokolümüzde tekrarı. **Graf düzeyindeki tek sayılık ölçü, kazanç ve kaybın düğümler arasındaki
karışımını gizliyor.** Derece kovalarında (`dugum_kova.csv`, tur = derece) belirgin bir desen yok. Cora'da kazanç bütün
derecelerde +18 ile +30 arasında. Coauthor-cs'de derece 1 kovası −8.6.

### 3.6 Diğer ikincil ölçümler
- Süre (koşum başına ortalama, saniye; 19 grafın toplamı): GCN 1405, ResNet 2475, SAGE 5967 (`sure_bellek.csv`).
- Kalibrasyon (`kalibrasyon.csv`): az etiketli graflarda ResNet en kötü (cora 0.331, citeseer 0.307, pubmed 0.242).
  Ölçü kırılımını değiştirmiyor.

---

## 4. Hipotez hammaddesi (K4a için; kart değil, kullanıcı/hipotez-üretici seçer)

Biçim: **gözlem → olası mekanizma → test edilebilir manipülasyon → beklenen etki** (aile: manipülasyon kütüphanesi).
Bütün manipülasyonlar **yalnız train etiketi** kullanmalı (literatur-cipa §7-1). Seçim val-Δ ile yapılmalı.

**HM-1. Öznitelik-tavanı / kalan-pay düzeltmesi (A13, rejim-bilinçli öngörücü).**
Gözlem: homofilik rejimde etiket ölçüleri ters işaretli (h_adj −0.52, n = 8). Aynı rejimde Δ\* ile ResNet_norm arasında
ρ = −0.98. Coauthor artığı −10 ile −13 arası. ResNet_norm kontrol edilince h_adj 0.286'dan 0.486'ya çıkıyor.
Mekanizma: GNN kazancı ≈ (özniteliğin çözemediği pay) × (grafın o payı kapatma gücü). Homofili ölçüleri yalnız ikinci
çarpanı görüyor.
Manipülasyon: Homofili ölçüsü × (1 − â). Burada â, **train etiketleriyle iç çapraz doğrulamada** ölçülen yalnız-öznitelik
sınıflandırıcı doğruluğu (ResNet test skoru **kullanılmamalı**; ortak terim nedeniyle mekanik korelasyon üretir). Bir
alternatif: koşullu homofili, yani yalnız öznitelik modelinin yanıldığı train düğümleri üzerinde homofili.
Beklenen etki: Δ\* üzerinde ρ yaklaşık 0.29'dan 0.40–0.55'e (h_adj'ın ResNet_norm'a göre kısmi korelasyonu 0.486
olası düzeyi gösteriyor; literatür kaynağı yok, tahmin). Homofilik altkümede işaretin düzelmesi beklenir. Risk: Planetoid'de â iç CV'si 60–140 etiketle gürültülü.

**HM-2. Ego-komşu ayrık öznitelik bilgilendiriciliği (A12; H01 → H02 merdiveni).**
Gözlem: Kazancın %85'i roman-empire'ın h_v ≤ 0.2 düğümlerinden (+18.9) geliyor. Minesweeper'da en düşük kovalar
+61 ile +71. Etiket ölçüleri bu graflarda ≈ 0 ve artıklar +16.5 / +36.7. Ölçüler Δ_GCN'i (Pearson h_edge 0.531
[0.212, 0.790]) Δ_SAGE'den (0.247) iyi izliyor.
Mekanizma: Etiket–etiket uyumu GCN'in ego karıştıran toplamasını modelliyor. SAGE ise ego bilgisini koruyarak
**komşu özniteliklerinin ego etiketi hakkında taşıdığı ek bilgiyi** kullanıyor. Tam-mod h_KR, ÂX'i ham X'le kıyaslıyor ve
ego özniteliğini siliyor (H01 kartındaki mekanizma).
Manipülasyon: CPM'nin [X ‖ ÂX] ile X'i karşılaştıran sürümü (sürekli doğruluk farkı, train-CV). Ya da doğrusal bir
sondanın komşu-ortalama öznitelikten elde ettiği kazanç.
Beklenen etki: minesweeper/roman-empire artıklarının küçülmesi, Δ\* üzerinde ρ yaklaşık 0.45–0.65 (tahmin, kaynak yok).
SAGE hedefinde kazanç GCN hedefindekinden büyük olmalı.

**HM-3. CPM'nin sürekli hâli (H01 zaten ön-kayıtlı, bu analiz öncülünü destekliyor).**
Gözlem: Tam-mod h_KR ikili (5 tane 1, 14 tane 0). squirrel-f / chameleon-f yanlış pozitif (h_KR artığı −22.6 / −20.1). Split
ortalaması alınmış train h_KR, sürekliliği kısmen geri getiriyor ve ρ 0.256'dan 0.450'ye çıkıyor (val 0.491). LOO-MAE
6.97, bu da sabit tahmini (7.90) geçen tek ölçü.
Uyarı: train h_KR'ın üstünlüğünün bir kısmı Planetoid'deki küçük örneklemden (citeseer 0.393, pubmed 0.216, tam modda 0)
ve chameleon-f'den (0.265, tam modda 1.0) geliyor. Kırılgan. H01 kartı değiştirilmeden koşulmalı. **H01'in bağlı olduğu
ANALIZ-PLANI.md eksik (B10).**

**HM-4. Yerel-homofili dağılımı farkındalığı (A12).**
Gözlem: Homofilik graflarda h_v ≤ 0.2 kovası 13 ile 45 puan arasında kaybediyor, h_v > 0.6 kovası kazanıyor.
Squirrel/chameleon-f'de test düğümlerinin %45–60'ı kaybeden kovada ve orta kovalardaki +9 ile +14'lük kazancı götürüyor.
Mekanizma: Graf düzeyindeki ortalama homofili, kazanç fonksiyonunun h_v'ye göre doğrusal olmayışını ve karışım oranını
gizliyor.
Manipülasyon: Train düğümlerinin (train komşuları üzerinden) h_v dağılımından türetilen kuyruk ölçüleri: düşük-h_v
oranı, h_v'nin 0.5 eşiğini aşma oranı, h_v varyansı.
Beklenen etki: Heterofilik-filtered ve homofilik-tavan graflarında artığın azalması. Etki büyüklüğü belirsiz (0 ile +0.15
ρ arası, tahmin). Risk: B5, yani Planetoid'de train-train kenarı neredeyse yok.

**HM-5. Etiket oranı / split protokolü duyarlılığı (A12, protokol çalışması; "kazanç" değil "bulgu").**
Gözlem: Planetoid'de random20 Δ_GCN (Cora 22.18), Geom-GCN protokolündeki farkın (12.53, türetilmiş, Zhu 2020 T5)
yaklaşık iki katı. Homofilik rejimde etiket oranı ile ρ = −0.55. Train-mod ölçüler Planetoid'de dejenere (B5).
Manipülasyon: Planetoid'i `strat602020` şemasıyla koşmak. Bu şema manifestte zaten var, sızıntı denetimi 0 (aynı 3
model, 5 split). Δ ve ρ'nun bu değişikliğe duyarlılığı ölçülür.
Maliyet: Cora/citeseer/pubmed × 3 model × 5 split = 45 koşum. `sure_bellek.csv` ortalamalarına göre split başına
(GCN + ResNet + SAGE) pubmed 668 sn, citeseer 154 sn, cora 119 sn → yaklaşık 1.3 saat GPU. Tam-graf eğitimi zaten
yapıldığı için daha büyük train kümesi süreyi az değiştirir.
Beklenen etki: Cora/Citeseer Δ'sının düşmesi (yön literatürle tutarlı; büyüklük ölçülecek). ρ'nun değişimi raporlanır.
Train-modu ölçüler Planetoid'de anlam kazanır.

**HM-6. GCN için graf-özel katman seçimi (A12 protokol / A1 adil ayar).**
Gözlem: GCN 17 grafta L = 1 (B3). Cora'da L = 2 ile +6.4. Δ_GCN homofilik graflarda sistematik olarak düşük
olabilir. Etiket ölçüleri en iyi Δ_GCN hedefinde çalışıyor, dolayısıyla bu yanlılık doğrudan rakibin başarımına giriyor.
Manipülasyon: Platonov'un asıl kuralı olan "(graf, model) başına argmax val" ile GCN'de L ∈ {1..5} taraması (split 0,
yalnız val). GCN aşama-3 süre toplamı L = 1'de split başına 1405 sn. L = 2–5 taraması kabaca birkaç saat (ölçeklendirme
tahmini, ölçülmedi).
Beklenen etki: Homofilik graflarda Δ_GCN artar, Δ_GCN üzerindeki ρ'nun yükselmesi olası. Δ\* (çoğunlukla SAGE)
etkilenmez. Bu yüzden düşük öncelikli ama makalenin sınırlılık bölümü için gerekli.

**HM-7. Hedef ve metrik tanımının ön-kaydı (A12, analiz kararı).**
Gözlem: Kazanan ölçü hedefe göre değişiyor: Δ\* → CPM, Δnorm_GCN → h_adj (0.558 [0.088, 0.842]). AUC graflarında etiket
ölçüleri ≈ 0, `auc_mi` ile ρ = 0.395.
Öneri: K4 kartlarında birincil hedefi (Δ\* ya da Δnorm\*) ve metrik ayrımını (accuracy/AUC ayrı ya da Δnorm) ön-kayda
sabitlemek. Aksi hâlde "hedef avcılığı" riski doğar. Kazanç değil, geçerlilik maddesi.

---

## 5. Bütçe ve sonraki tur görüşü
- Hiçbir rakip ölçü Δ\*'ı istatistiksel olarak anlamlı biçimde öngörmüyor (Spearman GA'larının hepsi 0'ı içeriyor).
  "Pozitif sonuç" için gereken eşik, ön-kayıtlı bağımlı-korelasyon testiyle en iyi rakibi (train h_KR 0.450 / tam h_GNB
  0.383) geçmek. n = 19'da bunun için Δρ ≳ 0.3 gerekir (literatur-cipa §5, türetilmiş yorum). Bu, en iyimser HM-2
  senaryosunda bile **sınırda** kalıyor.
- Önerilen sıra: HM-3 (H01, sıfır GPU) → HM-2 (CPU, düşük maliyet) → HM-1 (CPU) → HM-5 (~1.3 saat GPU, protokol bulgusu)
  → HM-6/B1 (GPU, sınırlılıkları kapatmak için).
- Durma kuralına (ardışık 2 turda ρ / LOO-MAE değişimi < 0.02) henüz başlanmadı (K4 başlamadı).

## 6. Günlük arıza tablosu için satır önerisi
| 2026-10-19 (K3.5) | LOO karar doğruluğu 19/19 (tam h_adj, Δ\*_test > 0) — İNCELE eşiği | sızıntı / aile karıştırıcısı | negatif Δ'lı grafların listesi, eşleştirilmiş t, bit-bit aynı tahmin kontrolü (210 karşılaştırmada 0) | Δ ≤ 0 olan 3 graf = WebKB = negatif h_adj'lı tek graflar. Δ'lar gürültü içinde (p ≥ 0.18). Texas Δ = 0.000 | bulgu olarak raporlanmaz. Val hedefinde 16/19 | yok |
