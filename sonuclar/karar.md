# K5 Karar Taslağı — 7.6 Homofili ölçüsü → GNN − ResNet farkı

*Yazan: deney-tahlilci (karar modu), 2026-10-19. **Bu belge karar vermez.** Üç çıkışı kanıtla tartar, birini önerir;
seçim kullanıcının (kullanıcı adına şefin). Her sayının kaynağı satırında yazılı; yeni sayılar `varyantlar/_analiz/k5_*.py`
betiklerinden. Bağlayıcı kurallar: `hipotezler/ANALIZ-PLANI.md` (§6 karar, §11 test), `deney-sozlesmesi.md` §K5 (D1–D5).*

**K5'te koşulanlar (hepsi CPU, BLAS 2 iş parçacığı; toplam ≈ 0.17 sa, K5 rezervi 0.2 sa içinde):**

| Betik | Ne yapar | Çıktı | Süre |
|---|---|---|---|
| `varyantlar/_analiz/k5_test_kilidi.py` | Plan §11 test kilidi: `karar.py --hedef d_best_test --k5-test-kilidi-acik` H01–H04 için **bir kez** (K4 argümanlarıyla aynen); 20 rakip ve H02 ablasyonları (i)/(ii) için betimsel ρ_test | `sonuclar/karar_H0{1..4}_K5test.json`, `sonuclar/k5_test_ozet.json`, `sonuclar/k5_test_tablo.csv` | 42 s (kilit açılışı 2026-10-19 19:41:40) |
| `varyantlar/_analiz/k5_abl_i_h05.py` | Ablasyon (i)/(ii)'nin H05 protokolünde (Planetoid strat602020) yeniden hesabı; `ablasyon.py` aynen, yalnız split şeması | `sonuclar/ongorucu_H02abl_H05.csv` | 162 s |
| `varyantlar/_analiz/k5_abl_i_denetim.py` | (i) için şüpheci denetim (a)–(e) | `sonuclar/k5_abl_i_denetim.json`, `sonuclar/k5_graf_istatistik.csv` | ≈ 140 s |
| `varyantlar/_analiz/k5_guc_abl_i.py` | (i) için ön-kayıtlı doğrulama testinin güç/örneklem hesabı | `sonuclar/k5_guc_abl_i.csv` | 260 s |

Bütünlük: `karar.py` sha256 = KILIT §B2 v3 (74648289…); `kilit_denetle()` sorunsuz (`k5_test_ozet.json: kilit`). K4 val karar
dosyaları dokunulmadı (`karar_H02.json` mtime 15:59:08). Bütçe: 23.7 + 0.17 ≈ **23.9 / 24 sa**.

---

## 1. Test kilidi (plan §11) — sonuçlar

**Beyan (D1, plan §0/§11):** Δ\*_test değerleri K3 replikasyonunda ve K3.5 hata analizinde görüldü. Bu yüzden bu hesap **kör
kilitli test değildir**, "ikinci hedef"tir; makalede bu ifadeyle yazılır. m\*(g) seçimi val'den dondurulmuştur (16 SAGE, 3 GCN;
`ozet.json: gnn_secim`). Test sonrası hiçbir seçim, eşik ya da formül değişmedi. **Kararlar val'den gelir; test yalnız tutarlılık
denetimidir.**

### 1.1 F3 kartları (n = 19 graf; rakip = train-modu h_KR; GA = graf-bootstrap %95, B = 5000)

| Kart | ρ_val [GA] | Δρ_val [GA] | Holm-F3 val (W / B) | ρ_test [GA] | Δρ_test [GA] | ham p_test (W / B) | Holm-F3 test (W / B) | K4 kararı | §11 etiketi |
|---|---|---|---|---|---|---|---|---|---|
| H01 | 0.488 [−0.076, 0.862] | −0.003 [−0.261, 0.263] | 1.0 / 1.0 | 0.540 [−0.018, 0.882] | +0.090 [−0.192, 0.406] | 0.467 / 0.550 | 1.0 / 1.0 | ÖLDÜR | K4 ÖLDÜR (test yalnız tutarlılık) |
| H02 | 0.621 [0.247, 0.864] | +0.130 [−0.324, 0.650] | 1.0 / 1.0 | 0.570 [0.173, 0.821] | +0.120 [−0.309, 0.587] | 0.643 / 0.623 | 1.0 / 1.0 | ÖLDÜR | aynı |
| H03 | 0.418 [−0.048, 0.767] | −0.073 [−0.603, 0.454] | 1.0 / 1.0 | 0.382 [−0.105, 0.782] | −0.068 [−0.648, 0.510] | 0.811 / 0.818 | 1.0 / 1.0 | ÖLDÜR | aynı |
| H04 | 0.147 [−0.322, 0.603] | −0.343 [−0.855, 0.255] | 1.0 / 0.952 | 0.186 [−0.296, 0.630] | −0.264 [−0.830, 0.338] | 0.426 / 0.364 | 1.0 / 1.0 | ÖLDÜR | aynı |
| rakip train h_KR | 0.491 [−0.011, 0.825] | 0 | — | 0.450 | 0 | — | — | — | en iyi rakip testte de aynı (20 ölçü arasında en yüksek ρ_test) |

Kaynak: val `sonuclar/karar_H0x.json`; test `sonuclar/karar_H0x_K5test.json`; rakip `sonuclar/k5_test_ozet.json: rakipler`.
Test ikincilleri (aynı dosyalar): LOO-MAE test H01 5.72, H02 6.31, H03 7.65, H04 8.20, rakip 6.97, sabit 7.90; LOGO karar
H01 16, H02 15, H03 16, H04 13 / 19 (çoğunluk tabanı 16); aile_saglam testte yalnız H02; split_saglam H01 ve H02.

**Okuma.** Val→test tutarlı: H01–H04'ün hiçbiri testte de Holm altında rakibi geçmiyor; Δρ işaretleri H01 dışında aynı.
H01'in Δρ'sı −0.003 → +0.090 oynuyor. Bu, n = 19'da hedef değişince Δρ'nın ±0.1 kadar oynayabildiğini gösteriyor; GA
genişlikleriyle de uyumlu. Val→test düşüşü küçük ve beklenen yönde (m\* val ile seçildi): ortalama Δ\* 8.15 → 7.81 puan;
rakip ρ 0.491 → 0.450; H02 0.621 → 0.570. Spearman(Δ\*_val, Δ\*_test) = 0.954 (`k5_test_ozet.json: graf_duzeyi`).

### 1.2 Graf düzeyi Δ\*_test (D2: ort ± std, n, eşleştirilmiş test)
19 grafın 16'sında Δ\*_test > 0. Negatif ya da sıfır olanlar: wisconsin −3.53, cornell −1.08, texas 0.000. 13/19 grafta
split-eşli t-testi p < 0.05 (`delta_graf.csv: p_dbest_test_t`, std sütunu `d_best_test_std`; graf başına 5 split, roman-empire
ve minesweeper 10). Tam tablo: `k5_test_ozet.json: graf_duzeyi.graf`.

### 1.3 Betimsel (F5, karar yok): H02 ablasyonları testte

| Ölçü | ρ_val [GA] | Δρ_val [GA] | ρ_test [GA] | Δρ_test [GA] | ham p_test (W / B) | LOO-MAE test (rakip / sabit) |
|---|---|---|---|---|---|---|
| (i) [X ‖ A·X] | 0.863 [0.605, 0.966] | +0.372 [+0.029, +0.800] | **0.795 [0.473, 0.947]** | **+0.345 [−0.008, +0.767]** | 0.034 / 0.056 | 5.61 (6.97 / 7.90) |
| (ii) D⁻¹A·X | 0.498 [−0.031, 0.854] | +0.007 [−0.385, +0.413] | 0.528 [−0.007, 0.856] | +0.078 [−0.362, +0.485] | 0.726 / 0.670 | 7.30 |

Kaynak: `k5_test_ozet.json: F5_ablasyon`. (i)'nin testteki Δρ GA'sı 0'ı artık **dışlamıyor**. R'deki 20 ölçünün maksimumuna
karşı da GA 0'ı içeriyor: val [−0.004, +0.672] (p 0.052), test [−0.143, +0.598] (p 0.181).

---

## 2. Ablasyon (i) [X ‖ A·X] için şüpheci denetim

Neden denetim: (i)'nin ρ_val'i 0.863. Bu, plan §6.3-3'ün İNCELE eşiğini (|ρ| ≥ 0.80; `literatur-cipa.md` §5 tavanı) geçiyor.
Literatürde GNN−MLP farkı için bildirilen en yüksek korelasyon h_KR'nin Pearson r = 0.3582'si (n = 31; [zheng_2024_missing,
Ek D.9 Tablo 5]). (i)'nin Pearson'ı val'de 0.903, testte 0.875 (`k5_test_ozet.json`), yani bunun yaklaşık 2.5 katı.
Sonuç-tahlili I-aşırı etki kuralı burada geçerli. (i) F5 olduğu için plan İNCELE'yi mekanik olarak tetiklemiyor; denetim
kuralın ruhuna uygun olarak yapıldı. Bütün sayılar `sonuclar/k5_abl_i_denetim.json`'dan.

### 2.0 Önceden bilinenler (yeniden yapılmadı)
- §8-1 permütasyon testi geçti (`permutasyon_H02abl.json`): val∪test ve train-dışı etiket permütasyonunda roman-empire ve
  cora split 0 değeri bit-bit aynı, train permütasyonunda değişiyor. §8-2 kod denetimi temiz.
- Ayrı bir koşumda üretilen permütasyon referansları (roman-empire 6.227272727272731, cora 17.5892857142857) birincil CSV'nin
  split-0 satırlarıyla bit-bit aynı. Yani iki koşum arasında tekrar üretim var.
- `ablasyon.py --duman` sadakati: φ = ego_ort H02 `cpm_phi` ile, φ = A·X rakip `cpm` ile bit-bit aynı (kod docstring'i,
  KILIT §A3 betik satırı).

### 2.1 (a) Derece / boyut / ölçek / metrik vekili mi?
Etiketsiz graf istatistikleri `H02.hazirla` ile aynı X ve A'dan hesaplandı (`k5_graf_istatistik.csv`). w_A, komşu bloğunun
kare-norm payıdır: ‖(A·X)_v‖² / (‖x_v‖² + ‖(A·X)_v‖²), düğümler üzerinde medyan. w_D aynı tanımın D⁻¹A·X ile hesaplananı.

| Karıştırıcı c | ρ(c, Δ\*_val) | ρ(c, (i)) | kısmi ρ((i), Δ\* \| c) | kısmi ρ(rakip, Δ\* \| c) |
|---|---|---|---|---|
| log₁₀ n | +0.301 | +0.108 | 0.876 | 0.553 |
| ortalama derece | −0.051 | +0.012 | 0.865 | 0.489 |
| medyan derece | +0.112 | +0.185 | 0.863 | 0.523 |
| derece CV | −0.437 | −0.386 | 0.837 [0.534, 0.956] | 0.418 |
| log₁₀ maks derece | −0.084 | −0.104 | 0.862 | 0.488 |
| izole oranı | +0.224 | +0.248 | 0.855 | 0.546 |
| sınıf sayısı C | +0.029 | +0.079 | 0.864 | 0.520 |
| metrik = ROC AUC | +0.369 | +0.290 | 0.850 [0.563, 0.961] | 0.482 |
| log₁₀ öznitelik boyutu | **−0.639** | −0.401 | 0.861 [0.621, 0.965] | 0.588 |
| öznitelik yoğunluğu | +0.486 | +0.274 | 0.869 [0.618, 0.968] | 0.608 |
| w_A (medyan) | −0.004 | +0.056 | 0.865 | 0.512 |
| w_D (medyan) | −0.047 | −0.047 | 0.863 | 0.571 |
| train etiket oranı | −0.053 | +0.071 | 0.870 | 0.505 |
| ResNet_norm (yalnız tanı; hedef modelin skoru) | −0.351 | −0.239 | 0.857 | 0.367 |

Çoklu kontrol (kısmi ρ((i), Δ\* | Z) [bootstrap GA]): {log n, ort. derece, C, AUC} 0.849 [0.539, 0.975];
{w_A, log n} 0.880 [0.642, 0.974]; {ort. derece, derece CV, log maks derece} 0.851 [0.520, 0.961];
{log boyut, yoğunluk, AUC} 0.861 [0.578, 0.970].

**Hüküm (a): vekil değil.** Hiçbir etiketsiz istatistik (i) ile |ρ| > 0.41 ilişki göstermiyor. Ortalama derece ile ilişki
0.012, w_A ile 0.056. Tekli ya da çoklu her kontrolde kısmi ρ 0.84–0.88 aralığında kalıyor. A·X normalize edilmemiş olsa da
(i) grafın derecesini ya da boyutunu taşımıyor.

**Yan bulgu (sarı bayrak, post-hoc):** Etiketsiz bir meta-öznitelik olan log₁₀ öznitelik boyutu Δ\*_val ile ρ = −0.639
ilişki gösteriyor. Bu, en iyi rakip homofili ölçüsünden (0.491) mutlak değerce yüksek. Ancak bu değer K5'te 14 karıştırıcı
arasından en büyüğü olarak bulundu (F2/F5 keşif). Makalede "önemsiz bir meta-öznitelik bütün homofili ölçülerinden iyi
sıralıyor olabilir" uyarısı olarak verilmeli; iddia olarak değil. Doğrulama testinde sabit bir karşılaştırma tabanı olarak
ön-kayda alınmalı (§6).

### 2.2 (b) Aile, tek graf ve iki graf dışarıda bırakma
| Ölçü | LOFO ρ (8) min / medyan | LOGO ρ (19) min / medyan | L2O ρ (171) min / %5 | LOFO Δρ min | LOGO Δρ min | L2O Δρ min / pozitif |
|---|---|---|---|---|---|---|
| (i) | 0.824 (coauthor çıkınca) / 0.866 | 0.839 (cora çıkınca) / 0.860 | 0.809 / 0.819 | +0.273 (platonov-filtered çıkınca) | +0.259 | +0.144 / **171/171** |
| H02 | 0.468 (planetoid çıkınca) / 0.617 | 0.554 / 0.616 | 0.471 / 0.531 | −0.007 | +0.001 | −0.089 / 158/171 |
| rakip | 0.347 / 0.499 | 0.396 / 0.501 | 0.273 / 0.344 | — | — | — |

**Hüküm (b): kaldıraç etkisi yok.** (i)'nin sıralaması hiçbir aileye ya da graf çiftine bağlı değil. B6'daki WebKB
karıştırıcısının karşılığı burada yok: webkb çıkınca ρ 0.826, Δρ +0.386. Yalnız-accuracy altkümesinde (16 graf) Δρ val
+0.340, test +0.307.

### 2.3 (c) Çatallanan yollar (forking paths)
- **Formül ön-kayıtlı:** (i) ve (ii), H02 kartının "Ablasyon planı" satırında H02 değerleri hesaplanmadan önce yazılmıştı
  (KILIT §A H02.md e6cb742f…, 15:19:39; §A2 ön-kayıt bölümü a56f1f2d…). Serbest parametre yok, ayar yapılmadı.
  Post-hoc olan formül değil: **(i)'yi öne çıkarma kararı** ve (i)'nin H02 ÖLDÜR aldıktan sonra koşulmuş olması.
- **Tur 1'den sonra Δ\*_val'e karşı denenen yeni öngörücü varyantı: 2** ((i), (ii)). H04 de Tur 1'den sonra koşuldu ama
  ondan önce yazılmıştı. K4 boyunca Δ\*_val'e karşı ρ'su hesaplanan aday nicelik sayısı **12**: 4 kart, 2 ablasyon ve 6 ek
  ölçü (`k5_abl_i_denetim.json: c_catallanma`). Bunlara K3.5'in 240 keşif korelasyonu (F2) ve bu K5'teki 14 karıştırıcı
  (tanı) eklenir.
- **Kaba düzeltmeler (yalnız (i) için; hepsi betimsel):**

| Düzeltme | p (Williams) | p (bootstrap) |
|---|---|---|
| ham (düzeltmesiz) | 0.009 | 0.030 |
| Holm, m = 6 (H01–H04 + (i) + (ii)) | 0.056 | 0.178 |
| Bonferroni, m = 12 (bütün aday nicelikler) | 0.112 | 0.355 |
| merkezlenmiş max-\|T\| bootstrap (6 aday, aynı indeks matrisi) | — | **0.327**; eşzamanlı %95 GA [−0.257, +1.00] |

**Hüküm (c):** Seçim düzeltmesinden sonra (i)'nin rakibe üstünlüğü **anlamlı değil** (p 0.056–0.36). Test hedefinde de ham
p_boot 0.056 ve GA 0'ı içeriyor. Kazananın laneti beklenmeli: H02'nin Δρ'sı val'den protokol değişikliğine 0.130 → 0.059
düştü.

### 2.4 (d) Mekanizma: D⁻¹ normalizasyonu ρ'yu neden düşürüyor? SAGE ile çelişiyor mu?
Ölçümler: w_A medyanı 0.96 (aralık 0.63–0.999), w_D medyanı 0.40 (0.17–0.49). 19 grafın 19'unda w_A > w_D. Yani D⁻¹ ile komşu
bloğu bütün graflarda kare-normun yarısından azını taşıyor ve çekirdek ego bloğuna yaslanıyor. Ham toplamda ise komşu bloğu
baskın ama ego bloğu sıfırlanmıyor. Ek ölçümler:
- ρ((i) − H02, w_D) = −0.632: (i)'nin H02'den farkı, normalizasyonun komşu bloğunu en çok küçülttüğü graflarda en büyük.
- ρ((i) − H02, H01) = 0.709: aradaki fark A·X'in (H01) taşıdığı bilgiyle ilişkili.
- Kısmi ρ((i), Δ\* | H02) = 0.766, ama kısmi ρ(H02, Δ\* | (i)) = 0.075: H02'nin öngörü bilgisi (i)'nin içinde.
  ρ((i), H01) = 0.50, ρ((i), H02) = 0.688.
- Somut örnekler (`k5_abl_i_denetim.json: d_mekanizma.graf`). Homofilik ve öznitelik açısından güçlü graflarda H02
  kazancı abartıyor: amazon-computers 16.3, amazon-photo 10.6, coauthor-cs 5.5, wikics 8.2; Δ\* sırasıyla 6.7, 4.1, 0.1, 6.7.
  (i) bu graflarda düşük: 11.3, 3.6, −0.5, −0.5. Heterofilik roman-empire'da H01 −25.3 iken (i) +6.2. Ego bloğu korunduğu
  için A·X'in ego bilgisini silmesi telafi ediliyor.

**Yorum (hipotez, test edilmedi):** Çelişki yok. GraphSAGE'de ego ve komşu blokları ayrı, öğrenilen ağırlık matrisleriyle
dönüştürülür [hamilton_2017_graphsage]. Bu yüzden ortalama mı toplam mı alındığı blokların göreli ağırlığını belirlemez;
model ölçeği öğrenir. CPM'nin NNGP-KR'si ise parametresiz, sabit bir arc-cos çekirdeği kullanıyor (`homofili_olculer._arccos_kernel`).
Orada blokların göreli ağırlığını öğrenilebilir bir ağırlık değil, doğrudan blok normları belirliyor. Gözlenen desen
(ρ: H01 tam komşu 0.488 < (ii) 0.498 < H02 ego-baskın 0.621 < (i) komşu-baskın ama egolu 0.863) "doğru blok ağırlığı" hipotezini
düşündürüyor. Ancak bu hipotez post-hoc ve tek veri kümesinden çıktı. Sınamak için ön-kayıtlı, sabit küresel ölçekli bir
varyant gerekir (§6). **Makale "D⁻¹ normalizasyonu kötü" demez.** Söyleyebileceği yalnız şu: "parametresiz çekirdekte blok
ağırlığı sonucu belirliyor".

### 2.5 (e) Protokol duyarlılığı (H05) ve test
- H05 hedef tablosu (Planetoid strat602020; öngörücü yeni split'lerde yeniden hesaplandı): (i) ρ 0.863 → **0.796**,
  Δρ +0.372 → **+0.339** (rakip 0.457). (ii) Δρ +0.007 → −0.040. Karşılaştırma için H02 aynı geçişte +0.130 → +0.059
  (`h05_sonuc.json: f3_7g`). (i)'nin Planetoid değerleri Δ\*'ın yönünde düşüyor: cora 21.3 → 16.9, citeseer 8.5 → 2.6,
  pubmed 3.1 → 1.6 (`k5_abl_i_denetim.json: e_H05_protokol`).
- Test: ρ 0.795, Δρ +0.345 [−0.008, +0.767] (§1.3).

### 2.6 Şüpheci denetim hükmü
**İNCELE-sonrası: sızıntı, vekil ya da kaldıraç bulunmadı; keşif bulgusu olarak kalır, TUT sayılamaz.**
- Lehine: permütasyon testi ve sadakat denetimleri geçti; derece, boyut, sınıf sayısı, metrik ve ResNet vekilliği yok
  (kısmi ρ ≥ 0.84); 171/171 iki-graf-dışarıda-bırakma kombinasyonunda Δρ > 0; protokol (H05) ve test hedefinde korunuyor
  (Δρ +0.34); formül önceden yazılmış ve parametresiz.
- Aleyhine: koşum kararı H02 ÖLDÜR aldıktan sonra verildi; seçim düzeltmesiyle p 0.056–0.36; test kör değil ve testte
  GA 0'ı içeriyor; aynı 19 graf; mekanizma açıklaması post-hoc; literatürün 2.5 katı bir Pearson değeri. I-aşırı etki
  için iki olasılık var. (a) Hedef ve protokol farkı: aynı veride rakibin Pearson'ı da 0.564 (`karar_H02.json:
  pearson_kendall`), yani bu kurulumda korelasyonlar genel olarak literatürden yüksek. (b) Hesap hatası. Sadakat ve
  permütasyon denetimleri (b)'yi zayıflatıyor ama dışlamıyor; ablasyon değerleri bağımsız bir uygulamayla yeniden
  hesaplanmadı.
- **Makaledeki statüsü:** "hipotez-üreten keşif bulgusu" + ön-kayıtlı doğrulama planı. Ana iddia olamaz (plan §6.4).

**Günlük için önerilen arıza/İNCELE satırı** (deney-yurutucu ya da şef yazsın; bu ajan `gunluk/`'e yazmadı):
"2026-10-19 K5 | H02abl (i) [X‖A·X] ρ_val 0.863 ≥ 0.80 (F5; İNCELE ruhu) | sızıntı / derece-boyut-metrik vekili / aile
kaldıracı / seçim yanlılığı | k5_abl_i_denetim.py (a)–(e): 14 karıştırıcıyla kısmi ρ, LOFO/LOGO/L2O, Holm-6/Bonf-12/max-T,
H05 yeniden hesap | sızıntı/vekil yok; seçim düzeltmeli p 0.056–0.36 | keşif statüsü; ANALIZ-PLANI-v2 + bağımsız graf
kümesiyle doğrulama | yok".

---

## 3. Üç çıkışın değerlendirmesi

### A — GEÇTİ: **karşılanmıyor**
| Ölçüt | Durum | Kanıt |
|---|---|---|
| Anlamlı (Holm-F3 < 0.05, val) | Hayır: dört kartın düzeltilmiş p'leri 0.952–1.0 | `karar_H0x.json` |
| Testte doğrulama (§11) | Uygulanmaz (TUT yok); test Holm'u da 1.0 | `karar_H0x_K5test.json` |
| Pratik marj | En iyi F3 kartı H02 Δρ +0.13, GA 0'ı içeriyor | aynı |
| Bayraksız | (i) İNCELE-ruhu bayrağı; (i) F3 değil | §2 |
| Ablasyon tutarlı | (i) > H02 > (ii) ≈ H01; ama ablasyon F5 | `ablasyon_H02.json` |

(i) A çıkışını taşıyamaz: plan dışı (F5), post-hoc koşuldu, seçim düzeltmesi sonrası anlamlı değil. Onu F3'e almak
ANALIZ-PLANI-v2 gerektirir (§6.2) ve aynı 19 grafta bu döngüsel olur. **A önerilmez.** Bu çıpa ilkesinin doğrudan sonucu:
eşik, sonucu geçirmek için gevşetilmez.

### B — ANLAŞILDI, GEÇİLEMEDİ: **en güçlü**
Mekanizmalar ölçüldü; her biri dosyalı:
1. **Varyans > etki (güç).** En iyi ön-kayıtlı adayın (H02) gözlenen farkı için n = 19'da güç %8 (Holm %2). %80 güç için
   yaklaşık 450 graf gerekir (Holm'da 630) (`tahlil-tur1/guc_analizi.csv`). Bootstrap SE(Δρ) H02 için 0.244.
2. **Rakip ölçünün doygunluğu ve A·X haritası.** Train h_KR 19 grafın 9'unda tam 0. H01 doygunluğu kaldırıyor ama sıralama
   değişmiyor (r_xz 0.834, Δρ −0.003). Zayıflık p-skorunda değil, A·X haritasında (`tahlil-tur1.md` §1, §3).
3. **Protokol duyarlılığı (H05 BULGU).** Planetoid'de split şeması random20 → %60/20/20 olunca Δ\*_val cora 27.4 → 13.9
   (ΔΔ −13.5 [−16.3, −10.7]), citeseer 13.2 → 3.3 (−9.9 [−14.5, −5.3]), pubmed 6.5 → 1.6 (−4.9 [−8.8, −0.9]). Rakip
   ölçülerin 8/20'sinde |Δρ| ≥ 0.10 (en çok 0.219); en iyi rakibin kimliği değişmiyor (0.491 → 0.457). H02 Δρ 0.130 → 0.059
   (`h05_sonuc.json`).
4. **İkili karar öngörülemiyor.** Hiçbir ölçü LOGO işaret kararında çoğunluk tabanını (val 17/19) geçmiyor; Δ\* ≤ 0 olan
   graflar yalnız WebKB ve gürültü içinde (B6; `hata-analizi.md`).
5. **Öznitelik tavanı ve rejim ofseti.** Homofilik ve öznitelik açısından güçlü graflarda kazanç sıkışıyor. H03'ün kalan-pay
   çarpanı tek başına ρ 0.495, yani rakip düzeyinde (F5). Gruplar içinde ρ yüksek, birleşik veride düşük (H02 platonov_7
   0.964; `tahlil-tur1.md` §4.3). Etiketsiz öznitelik boyutu tek başına ρ −0.639 (§2.1, post-hoc).
6. **Keşif ipucu.** (i) [X‖A·X] bütün duyarlılıklarda sağlam ama seçim düzeltmeli kanıt yok (§2). Bu, B çıkışını "boş
   negatif sonuç" olmaktan çıkarıp somut ve ön-kayda alınabilir bir sonraki adım veriyor.

### C — TEKRARLANAMADI: **geçerli değil**
- Replikasyon kapısı YEŞİL 5/5 + türetilmiş fark: SAGE roman-empire 85.73 ± 0.78 (lit. 85.74 ± 0.67), ResNet roman-empire
  65.81 ± 0.40 (65.88 ± 0.38), GCN minesweeper 89.82 ± 0.56 (89.75 ± 0.52), ResNet minesweeper 50.74 ± 1.41 (50.89 ± 1.39),
  GCN chameleon-f 40.83 ± 3.57 (40.89–41.31), SAGE−ResNet roman-empire 19.92 (19.86) [platonov_2023_critical, Tablo 4]
  (`sonuclar/replikasyon.md`). Ölçü replikasyonu 95/99 YEŞİL; 4 KIRMIZI'nın hepsi önişleme farkı olarak teşhis edildi
  (`olcu-replikasyon.md`).
- Kısmi "tekrarlanamayan" öğeler sonuç değil, süreç ya da kapsam öğeleri ve sınırlılık olarak yazılır: (1) KILIT §A2 ↔ §A
  köprüsü H01–H03 için yeniden kurulamıyor (KILIT §A3); (2) GCN-Cora 69.1, Kipf 81.5 ± 10 sağlık aralığının dışında.
  Teşhise göre (`beklenti-ihlali-k3-v3-cora-gcn.md`) aynı split'te referans PyG GCN 78.5–82.5; yani sapma boru hattının
  değil, Platonov mimarisinin az etiketli rejimdeki davranışı.

### Önerilen çıkış: **B — ANLAŞILDI, GEÇİLEMEDİ** (kullanıcı adına şef seçer)

> **SEÇİLDİ (şef, 2026-10-19, kullanıcı adına önerilen; kullanıcı soru istemiyor): B — ANLAŞILDI, GEÇİLEMEDİ.** D5 eksikleri giderildi: sonuclar/ablasyon.csv, ONCELIK §6, günlük Tur 0/K5/İNCELE satırları, KILIT §C.
Gerekçe: A ön-kayıtlı kuralla kesin olarak düşüyor (Holm 0.95–1.0, val ve test). C'nin dayanağı yok (YEŞİL 5/5). B'nin
mekanizmalarının her biri sayıyla ve dosyayla belgeli. (i) keşfi B'nin içinde "gelecek çalışma" olarak bu çıkışı
güçlendiriyor, ama başka bir çıkışa dönüştürmüyor.

**Tez cümlesi (B):**
> "On dokuz gerçek graf üzerinde, ön-kayıtlı ve test etiketi sızıntısız bir protokolle, mevcut yirmi homofili ölçüsü ve dört
> yeni ön-kayıtlı CPM türevinin hiçbiri, güçlü ve sabit protokollü GNN ile ResNet arasındaki farkı en iyi mevcut ölçüden
> (eğitim-etiketli CPM-KR, ρ = 0.49) çoklu karşılaştırma düzeltmesinden sonra daha iyi öngörmüyor. Darboğaz ölçülerden
> çok benchmark'ın kendisinde: en iyi adayın farkını ayırt etmek yüzlerce graf gerektiriyor ve tek bir split şeması
> değişikliği hedefi yarıdan fazla küçültüyor. Ego özniteliğini ham komşu toplamıyla birleştiren bir CPM haritası, plan
> dışı bir ablasyonda belirgin biçimde daha yüksek uyum gösterdi (ρ_val = 0.86, ρ_test = 0.79). Bu sonuç seçim
> düzeltmesinden sonra anlamlı değil ve bağımsız graflarda ön-kayıtlı doğrulama bekliyor."

Kısa sürüm (özet/başlık altı): *"Homofili ölçüleri GNN kazancını n = 19 grafta rakipten iyi öngöremiyor; sorun ölçü kadar
benchmark gücü ve protokol."*

---

## 4. Ana iddialar (her biri kanıt dosyası + sayı)

| # | İddia | Sayı | Kanıt |
|---|---|---|---|
| İ1 | Kurulum literatürü tekrarlıyor | Replikasyon 5/5 YEŞİL; ölçü replikasyonu 95/99 | `sonuclar/replikasyon.md`, `olcu-replikasyon.md` |
| İ2 | Mevcut 20 ölçünün hiçbiri Δ\*'ı GA'sı 0'ı dışlayacak biçimde öngörmüyor; en iyisi train-modu h_KR | ρ_val 0.491 [−0.011, 0.825], ρ_test 0.450; tam h_GNB 0.385 | `hata-analizi.md`, `karar_duman.json`, `k5_test_tablo.csv` |
| İ3 | Dört ön-kayıtlı F3 kartının hiçbiri rakibi Holm altında geçmiyor (val ve test) | Holm-F3 val 0.952–1.0, test 1.0 (§1.1) | `karar_H0x.json`, `karar_H0x_K5test.json` |
| İ4 | En iyi ön-kayıtlı aday (ego-ayrık CPM, H02) betimsel olarak önde, ama fark n = 19'da ölçülemez | ρ_val 0.621 [0.247, 0.864], Δρ +0.130 [−0.324, 0.650]; test 0.570 / +0.120; güç %8, %80 için ≈ 450–630 graf | `karar_H02.json`, `karar_H02_K5test.json`, `tahlil-tur1/guc_analizi.csv` |
| İ5 | Split şeması (protokol) Planetoid Δ\*'ını yarıdan fazla küçültüyor; ölçü ρ'ları ±0.2 oynuyor, en iyi rakip kimliği korunuyor | cora −13.5 [−16.3, −10.7] vb.; 8/20 ölçüde \|Δρ\| ≥ 0.10 | `h05_sonuc.json`, `delta_graf_H05.csv` |
| İ6 | "GNN'e değer mi?" ikili kararı hiçbir ölçüyle çoğunluk tabanının üstünde öngörülemiyor | LOGO ≤ 17/19 (val çoğunluk 17) | `tahlil-tur1.md` §1, `karar_H0x.json: loo_karar` |
| İ7 | Rakibin zayıflığı p-skoru doygunluğundan değil öznitelik haritasından geliyor | H01 r_xz 0.834, Δρ −0.003; h_KR 9/19 grafta 0 | `karar_H01.json`, `tahlil-tur1.md` §1 |
| İ8 (keşif) | [X‖A·X] haritası duyarlılıklarda sağlam ama seçim düzeltmeli kanıt yok | ρ_val 0.863, ρ_test 0.795, ρ_H05 0.796; L2O Δρ 171/171 > 0; Holm-6 p 0.056, max-T p 0.327 | `ablasyon_H02.json`, `k5_test_ozet.json`, `k5_abl_i_denetim.json` |
| İ9 | Başarısız denemeler mekanizmayla açıklandı (D4) | H01 (doygunluk değil harita), H03 (kalan pay rakip düzeyinde, ρ 0.495), H04 (indirgeme sıralamayı değiştirmiyor, r = 0.98) | `gunluk/deney-gunlugu.md` tur tablosu |

## 5. Açıkça söylenemeyecekler
1. "Yeni ölçü X rakiplerden daha iyi öngörüyor." Ne H02 ne (i) için. Plan §6.4'e göre ana iddia TUT + aile + split sağlamlığı ister.
2. "[X‖A·X] doğrulandı / test setinde doğrulandı." Test kör değil; testte GA 0'ı içeriyor; seçim düzeltmeli p ≥ 0.056.
3. "Homofili ölçüleri işe yaramaz." Yalnız şu söylenebilir: n = 19'da en iyi mevcut ölçüden ayırt edilemiyorlar; güç düşük.
4. "D⁻¹ (ortalama) normalizasyonu yanlış" ya da "SAGE'in mekanizması budur." Mekanizma post-hoc (§2.4); H02'nin nitel
   öngörüsü (b) (ρ(H02, Δ_SAGE) > ρ(H02, Δ_GCN)) gözlenmedi (0.628 < 0.656).
5. platonov_7 altkümesindeki ρ 0.964 ya da 10-split ρ 0.675 doğrulayıcı kanıt olarak sunulamaz (döngüsellik, çapraz-split
   kanalı; `tahlil-tur1.md` §2.1, §4.2).
6. "Öznitelik boyutu Δ\*'ı öngörür." Post-hoc, 14 karıştırıcı arasından seçilmiş maksimum (§2.1).
7. "GNN'ler (genel olarak) …" GAT yok; GCN katman kuralı aktarılmış (B3); yalnız Platonov mimarisi ve ResNet tabanı var.
8. B6 (tam-mod h_adj LOO 19/19) bulgu olarak verilemez: WebKB aile karıştırıcısı, test etiketi içeriyor.
9. ρ üçüncü ondalıkla verilemez (BLAS/pinv duyarlılığı yaklaşık ±0.03; `tahlil-tur1.md` §2.2). İki ondalık kullanılmalı.
10. Zheng 2024 ile sayısal "kat" karşılaştırması iddia olarak yapılamaz (farklı hedef: GNN−ResNet / GCN−MLP, farklı
    protokol, n 19 / 31). Yalnız bağlam olarak verilebilir.

## 6. Sınırlılıklar (taslak)
1. **GAT yok.** Aşama 3'te 0/19 (bütçe; B1). Zheng 2024'ün GAT−MLP sütununun karşılığı yok.
2. **n = 19, düşük güç.** Gözlenen H02 farkı için güç %8. Graf birimi olduğu için seed sayısını artırmak gücü artırmaz.
3. **H06 ertelendi** (GCN katman kuralı, bütçe dışı 2.7–3.4 sa). GCN 17 grafta L = 1, kural iki heterofilik tarama
   grafından aktarıldı (B3). Δ\*'ın 16/19'u SAGE'den geldiği için birincil hedefe etkisi küçük beklenir, ama ölçülmedi.
4. **Test kör değil.** Δ\*_test K3/K3.5'te görüldü; K5 testi "ikinci hedef"tir (plan §0, §11).
5. **BLAS/pinv duyarlılığı.** NNGP-KR `pinv` kötü koşullu; acc_X iş parçacığı sayısına göre 3. ondalıkta oynuyor (roman-empire
   s0: 1/2/4 iş parçacığında 0.44732 / 0.44813 / 0.44742). Bütün hesaplar 2 iş parçacığıyla yapıldı ve yöntem bölümünde yazılmalı.
6. **KILIT §A2 köprüsü H01–H03 için tekrarlanamıyor.** Yer tutucu baytlar kaydedilmemiş. Ön-kayıt bölümleri §A2 ile 6/6
   eşleşiyor, ONCELIK.md (15:16:45) beklenti aralıklarını bağımsız olarak doğruluyor, kararlar plan tanımlarından geliyor
   (KILIT §A3, `tahlil-tur1.md` §2.3-b).
7. **Platonov mimarisinin Planetoid'deki zayıflığı.** GCN-Cora (L = 1) test 69.1; aynı split'te Kipf ayarlı PyG GCN 78.5–82.5;
   Platonov L = 2 75.5, Platonov mimarisi + Kipf ayarı 71.7 (`hata-analizi/tani_cora_gcn.csv`). Planetoid Δ\*'ı protokole
   duyarlı (H05). Etiket oranı karıştırıcı.
8. **Hipotezler hedefi görülmüş aynı 19 graftan türetildi** (plan §0). Bağımsız graf kümesi yok.
9. **Metrik karışımı.** 16 accuracy + 3 ROC AUC aynı puan ölçeğinde (plan §3.4). Yalnız-accuracy duyarlılığı raporlandı.
10. **Eğitim doymamış graflar** (B4: amazon-ratings, roman-empire, questions/tolokers GCN). Protokol tavanı; Platonov ile aynı.
11. **Train-modu ölçüler Planetoid random20'de dejenere** (B5; pubmed train-altgrafı 0–4 kenar).
12. Donanım ve veri: tek GTX 1650 Ti 4 GB (DGL yerine PyG portu, fark ≤ 5e-7); veri sürümleri `data_manifest.md`'de.

## 7. Gelecek çalışma
**G1 — [X‖A·X] için ön-kayıtlı doğrulayıcı test (öncelikli).**
- *Tasarım:* `ANALIZ-PLANI-v2.md` dosyası, yeni graflar görülmeden önce yazılmalı. Tek hipotez: ρ((i), Δ\*) > ρ(train h_KR, Δ\*).
  Williams T2 + graf-bootstrap, α = 0.05, tek test (Holm yok). Yön ve formül aynen bu çalışmadaki gibi (`ablasyon.py`, φ = ego_A,
  100 tekrar, 500 alt örnek, BLAS 2). İkincil karşılaştırmalar da ön-kayda alınmalı: H02, log₁₀ öznitelik boyutu (önemsiz
  taban, §2.1) ve "doğru blok ağırlığı" varyantı. Sonuncusu, (ii)'deki komşu bloğunun küresel bir sabitle ölçeklenmesi olur;
  sabit yeni graflardan önce bu 19 graftan sabitlenmeli.
- *Hedef protokol aynen dondurulur:* Platonov ResNet/GCN/SAGE, aynı katman kuralı, split şeması kayıtlı.
- *Gereken graf sayısı* (`sonuclar/k5_guc_abl_i.csv`; Gauss kopulası, 4000 tekrar, Williams, çift yönlü α 0.05):

| Senaryo | Δρ | n = 19 | n = 30 | n = 40 | n = 60 | n = 100 | n = 150 |
|---|---|---|---|---|---|---|---|
| val gözlenen (0.863 / 0.491) | +0.372 | 0.70 | 0.91 | 0.97 | 1.00 | 1.00 | 1.00 |
| test gözlenen (0.795 / 0.450) | +0.345 | 0.53 | 0.77 | 0.89 | 0.98 | 1.00 | 1.00 |
| H05 protokolü (0.796 / 0.457) | +0.339 | 0.53 | 0.78 | 0.88 | 0.97 | 1.00 | 1.00 |
| yarı etki (kazananın laneti) | +0.186 | 0.16 | 0.27 | 0.35 | 0.50 | 0.72 | 0.88 |
| rakip 0.36 (Zheng düzeyi), aynı fark | +0.372 | 0.54 | 0.77 | 0.88 | 0.98 | 1.00 | 1.00 |
| rakip 0.36, yarı fark | +0.186 | 0.14 | 0.23 | 0.29 | 0.41 | 0.60 | 0.79 |

  **Öneri:** en az **40 bağımsız graf** (gözlenen düzeydeki etkiler için güç ≈ 0.88–0.97). Etki yarıya inerse %80 güç için
  ≈ 120–150 graf gerekir (tek yönlü testte n = 100'de 0.81). Bu 19 graf doğrulama kümesine girmez.
- *Bağımsız graf havuzu:* (1) Platonov vd. 2023 Ek Tablo 5'te olup bu çalışmanın 19 grafında olmayan 15 set: flickr,
  deezer-europe, lastfm-asia, facebook, github, twitter-hate, ogbn-arxiv, ogbn-products, twitch-de, twitch-pt,
  twitch-gamers, genius, arxiv-year, snap-patents, wiki [platonov_2023_characterizing; `literatur-cipa.md` §3a]. (2) LINKX
  setleri [lim_2021_large]; listesi K6'da künyeden çekilmeli, (1) ile kesişimi düşülmeli. (3) GraphLand setleri
  [bazhenov_2025_graphland]; sayısı künyeden doğrulanmalı. (4) İkincil kol olarak yarı-sentetik GraphWorld
  [palowitch_2022_graphworld]. Sentetikte ρ 0.9+ olağan olduğu için bu kol "görülmemiş" sayılmaz ve birincil analize girmez
  (`literatur-cipa.md` §5). Kısıt: 4 GB GPU büyük graflarda (ogbn-products, snap-patents, wiki) yetmez; ya donanım ya alt
  örnekleme protokolü gerekir ve ön-kayda alınmalı.

**G2 — H06 (GCN katman kuralı) ve GAT kolu.** Protokol duyarlılığının ikinci ekseni; bütçe 2.7–3.4 sa + GAT.
**G3 — Aile-içi (tabakalı) Spearman'ın ikincil ölçüt yapılması.** Simpson deseni için; `tahlil-tur1.md` §5-3.
**G4 — Süreç:** kart ön-kaydı ile Sonuç bölümünü ayrı dosyalarda tutmak (§A2 köprüsüne gerek kalmaz; `tahlil-tur1.md` §5-4).

---

## 8. Deney kanıt paketi denetimi (D5)

| # | Öğe | Durum | Eksik / yapılacak | Kim (K6 öncesi) |
|---|---|---|---|---|
| 1 | Deney günlüğü | VAR (`gunluk/deney-gunlugu.md`, tur 1–2, arıza tablosu, bütçe) | Başlıktaki yer tutucu (`<konu kodu · kısa ad>`) ve boş Tur 0 satırı doldurulmalı; K5 satırı (test kilidi 19:41:40, k5_* betikleri, 0.17 sa) ve §2.6'daki İNCELE satırı eklenmeli | deney-yurutucu / şef |
| 2 | Baseline replikasyon tablosu | VAR (`sonuclar/replikasyon.md`, `replikasyon/*.md`, `olcu-replikasyon.md`) | — | — |
| 3 | Ablasyon tablosu | KISMİ: `ablasyon_H02.json` (val), `k5_test_ozet.json: F5_ablasyon` (test), `k5_abl_i_denetim.json: e_H05_protokol` (H05), H03 kalan-pay çarpanı `karar_H03.json: ek_olcular` | Birleşik `sonuclar/ablasyon.csv` yok. Satırlar: H01 → H02 → (i)/(ii); val/test/H05 ρ ve Δρ; H03 çarpanı | deney-yurutucu (yalnız mevcut JSON'lardan; yeni hesap yok) |
| 4 | ≥ 3 seed istatistik | VAR: graf başına 5 split (roman-empire, minesweeper 10), split-eşli Δ, std ve t-testi (`delta_graf.csv`, `delta_split.csv`); öngörücüler split başına deterministik (100 iç tekrar), §8-5 ikinci koşum bit-bit aynı | Yöntemde "seed = split" eşlemesi açık yazılmalı | K6 yazarı |
| 5 | Başarısız denemeler analizi | KISMİ: günlükte tur tablosu "Öğrenilen" sütunu (H01–H04, ablasyon) var | `hipotezler/ONCELIK.md` §6 "Kapanan kartlar" boş ("henüz yok"); H01–H04 satırları Δρ ve mekanizmayla doldurulmalı | hipotez-tasarimcisi / şef |

**KILIT için önerilen ek kayıt** (append-only; §B biçimi, `kilit_denetle` regex'ine takılmaz). Şef eklesin:
`## C. K5 test kilidi (2026-10-19 19:41:40)`. Satırlar: `k5_test_kilidi.py` (be2f9bfc8856711b…), `karar_H01_K5test.json`
(4135191ee44b8950…), `karar_H02_K5test.json` (830a97f0186e44c2…), `karar_H03_K5test.json` (07e5eaa6662a352c…),
`karar_H04_K5test.json` (d11039c2fee89518…), `k5_test_ozet.json` (8b9f975362e6471d…), `ongorucu_H02abl_H05.csv`
(2f52b8a48ded5ef6…), `k5_abl_i_denetim.json` (2a97e3343798ca88…). Kısaltılmış hash; tam değer `Get-FileHash` ile.

---

## 9. K6 devri — `/makale-uret` kapsam önerisi

**Başlık önerileri**
- TR: "Homofili ölçüleri GNN kazancını öngörebilir mi? On dokuz grafta ön-kayıtlı ve sızıntısız bir değerlendirme"
- EN: "Do Homophily Measures Predict When GNNs Help? A Pre-registered, Leakage-free Evaluation on 19 Graphs"
- Alternatif (B vurgusu): "The Bottleneck Is the Benchmark: Homophily Measures, GNN Gains and Statistical Power"

**Bölüm başına ana içerik**
1. *Özet:* B tez cümlesi; sayılar (ρ 0.49 rakip; Holm 1.0; güç %8; H05 −13.5 puan); (i) keşfi tek cümleyle, "doğrulama bekliyor" kaydıyla.
2. *Giriş:* Soru "GNN'e değer mi?"; literatür boşluğu (`literatur-cipa.md` §5: Zheng 2024 ≤ 0.36, ekte ve Pearson; ön-kayıt
   ve bağımlı korelasyon testi yok); katkılar: K1 ön-kayıtlı + sızıntısız protokol, K2 negatif sonuç + güç analizi, K3
   protokol duyarlılığı, K4 keşif + doğrulama planı.
3. *İlgili çalışma:* homofili ölçüleri (h_edge…h_unb, CPM), ölçü–performans çalışmaları, değerlendirme tuzakları
   [platonov_2023_critical, shchur_2018_pitfalls, luo_2024_classic].
4. *Yöntem:* hedef Δ\* (val ile m\*, split-eşli), rakip 20 ölçü × {tam, train}, sızıntı yasağı (§3.1), istatistik (Spearman,
   graf-bootstrap, Williams T2, Holm F3), ön-kayıt zinciri (KILIT, sha256), permütasyon testi.
5. *Deney düzeneği:* 19 graf / 8 aile, Platonov protokolü (PyG portu), donanım, bütçe, BLAS 2.
6. *Sonuçlar:* 6.1 replikasyon; 6.2 rakip ölçüler (K3.5); 6.3 F3 kartları val + test; 6.4 protokol (H05); 6.5 ablasyon ve
   keşif (i) + şüpheci denetim.
7. *Tartışma:* B mekanizmaları 1–6 (§3); I-aşırı etki tartışması; Simpson deseni.
8. *Başarısız denemeler* (D4): H01–H04 + (ii), ne denendi / Δρ / mekanizma.
9. *Sınırlılıklar* (§6) ve *gelecek çalışma* (§7, G1'in güç tablosu).
10. *Tekrarlanabilirlik ekleri:* komutlar (günlük), KILIT, betik hash'leri, test-kör-değil beyanı.

**Tablolar**
| T | İçerik | Kanıt dosyası |
|---|---|---|
| T1 | Replikasyon (5 kapı + türetilmiş fark) | `sonuclar/replikasyon.md` |
| T2 | 19 graf: n, kenar, C, metrik, aile, öznitelik boyutu, ortalama derece, etiket oranı | `data/data_manifest.md`, `hata-analizi/delta_graf.csv`, `k5_graf_istatistik.csv` |
| T3 | 20 rakip ölçü: ρ_val, ρ_test | `sonuclar/k5_test_tablo.csv` |
| T4 | F3 kartları val + test (§1.1) | `karar_H0x.json`, `karar_H0x_K5test.json` |
| T5 | Başarısız denemeler | `gunluk/deney-gunlugu.md`, kart Sonuç bölümleri |
| T6 | Ablasyon merdiveni H01 → H02 → (i)/(ii), val/test/H05 | `ablasyon_H02.json`, `k5_test_ozet.json`, `k5_abl_i_denetim.json` |
| T7 | H05 protokol etkisi (Planetoid ΔΔ\*, ρ değişimi) | `h05_sonuc.json` |
| T8 | (i) şüpheci denetimi: karıştırıcılar, dışarıda bırakma, çoklu karşılaştırma | `k5_abl_i_denetim.json` |

**Figürler**
| F | İçerik | Kanıt dosyası |
|---|---|---|
| F1 | Δ\*_val'e karşı train h_KR, H02 ve (i) saçılımları (aile renkli) | `k5_abl_i_denetim.json: d_mekanizma.graf` |
| F2 | Δρ orman grafiği (val ve test, %95 GA): H01–H04, (i), (ii) | `k5_test_tablo.csv`, `karar_H0x*.json`, `ablasyon_H02.json` |
| F3 | Planetoid split şeması öncesi/sonrası Δ\* (eşleştirilmiş, split noktaları) | `h05_sonuc.json`, `delta_split_H05.csv` |
| F4 | Güç eğrileri: H02 ve (i) senaryoları | `tahlil-tur1/guc_analizi.csv`, `k5_guc_abl_i.csv` |
| F5 | (i), H02 ve rakip için LOFO/LOGO/L2O ρ dağılımları | `k5_abl_i_denetim.json: b_disarida_birakma` |
| F6 | Blok ağırlığı w_A / w_D ve (i) − H02 farkı | `k5_graf_istatistik.csv`, `k5_abl_i_denetim.json: d_mekanizma` |

**K6 yazarına uyarılar:** (i) hiçbir yerde "yöntemimiz" diye sunulmamalı; "keşif" ve "doğrulama bekliyor" ifadeleri
özette ve sonuçta birlikte geçmeli. Test bölümünün başında kör-olmayan-test beyanı yer almalı. ρ iki ondalıkla verilmeli.
Bib'e Baranwal 2021, Steiger 1980, Holm 1979 eklenecek (orkestrasyon K4a notu). LINKX ve GraphLand set listeleri künyeden
doğrulanmadan sayı verilmemeli.
