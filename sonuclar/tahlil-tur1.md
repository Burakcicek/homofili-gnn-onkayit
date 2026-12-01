# Tur 1 tahlili (K4c) — H01, H02, H03 (F3)

*Yazan: deney-tahlilci, 2026-10-19 (Tur 2 = H04 + H05 paralel koşarken). Kararı bu belge vermez. Karar ANALIZ-PLANI
§6.3'ün mekanik çıktısıdır; burada o kararın denetimi ve yorumu yer alıyor.
Yardımcı dosyalar: `sonuclar/tahlil-tur1/leaderboard_tur1.csv` (23 ölçü), `bagimsiz_yeniden_hesap.csv` (karar alanlarının
karar.py'den bağımsız yeniden hesabı), `guc_analizi.csv` (kaba güç simülasyonu). Betikler bu dosyaların üretimi
için yazıldı ve karar.py'yi içe aktarmaz. Hedef yalnız Δ\*_val, test okunmadı.*

## 0. Özet

| Kart | ρ_val [%95 GA] | Δρ vs train h_KR [GA] | p_W / p_boot (ham) | Holm-F3 | Plan kararı | Tahlilci önerisi | Uyum |
|---|---|---|---|---|---|---|---|
| H01 | 0.488 [−0.076, 0.862] | −0.003 [−0.261, 0.263] | 0.980 / 0.964 | 1.0 / 1.0 | ÖLDÜR | **ÖLDÜR** (etkisiz; gürültü içinde) | evet |
| H02 | 0.621 [0.247, 0.864] | +0.130 [−0.324, 0.650] | 0.593 / 0.605 | 1.0 / 1.0 | ÖLDÜR | **ÖLDÜR** (plan). Betimsel olarak en güçlü aday, K5 B-çıkışının merkez kanıtı | evet |
| H03 | 0.418 [−0.048, 0.767] | −0.073 [−0.603, 0.454] | 0.789 / 0.776 | 1.0 / 1.0 | ÖLDÜR | **ÖLDÜR** (rakibi geçmiyor; ebeveyni geçiyor) | evet |

- Kararı etkileyen kırmızı bayrak: **0.** İNCELE tetikleyicisi yok: |ρ| < 0.80, LOGO < n_graf, permütasyon ve kod
  denetimi 3/3 geçti, beklenti ihlali yok.
- Süreç bayrağı (sarı): **5** (§2.4). En önemlisi şu: KILIT §A2'de "H01 ve H03 için orijinal yeniden kuruldu" deniyor
  ama bu adım bağımsız olarak tekrarlanamıyor, çünkü yer tutucu metin kaydedilmemiş. Kararları etkilemiyor (§2.3).
- Kararlar **kesin**. Üç kartın da ham p'si 0.05'ten büyük. Holm'da H04'ün yer tutucu değerinin (p = 1) gerçek değerle
  değişmesi düzeltilmiş p'leri yalnız küçültebilir, ama ham p'si 0.05'ten büyük bir kart hiçbir m ≥ 1 için Holm altında
  0.05'in altına inemez. Tur 2 bu üç kararı değiştiremez.

---

## 1. Leaderboard (hedef Δ\*_val, n = 19 graf, deterministik CPU ölçüleri; seed boyutu yok)

Birincil ölçüt Spearman ρ(Δ\*_val). Karşılaştırma ölçütü Δρ = ρ − |ρ(train h_KR)|. İkincil ölçütler: S1 = Δ_GCN,
S2 = Δ_SAGE, S3 = Δ\*norm, Pearson, Kendall, LOO-izotonik MAE (puan; sabit tahminci 7.75) ve LOGO işaret kararı
(çoğunluk tabanı 17/19). Tam tablo `tahlil-tur1/leaderboard_tur1.csv`'de; burada ilk 10 satır ve kartlar.

| # | Ölçü | ρ_val | GA | Δρ | S1 | S2 | S3 | Pearson | Kendall | r_xz | LOO-MAE | LOGO |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **H02** ego-ayrık CPM-KR | **0.621** | [0.247, 0.864] | **+0.130** | 0.656 | 0.628 | 0.781 | 0.749 | 0.474 | 0.155 | 5.69 | 16 |
| 2 | train h_KR (**en iyi rakip**, §4) | 0.491 | [−0.011, 0.825] | 0 | 0.391 | 0.461 | 0.193 | 0.564 | 0.370 | 1 | 6.14 | 17 |
| 3 | H01 sürekli CPM-KR | 0.488 | [−0.076, 0.862] | −0.003 | 0.481 | 0.467 | 0.254 | 0.606 | 0.368 | 0.834 | **4.99** | 17 |
| 4 | H03 kalan-pay × h_adj^train | 0.418 | [−0.048, 0.767] | −0.073 | 0.502 | 0.428 | 0.425 | 0.245 | 0.287 | 0.172 | 7.86 | 15 |
| 5 | tam h_GNB | 0.385 | — | −0.106 | 0.420 | 0.363 | 0.099 | 0.474 | 0.322 | 0.857 | 7.93 | 17 |
| 6 | train h_GNB | 0.320 | — | −0.171 | 0.298 | 0.306 | 0.086 | 0.472 | 0.263 | 0.924 | 8.52 | 17 |
| 7 | tam h_KR | 0.274 | — | −0.217 | 0.296 | 0.251 | 0.085 | 0.454 | 0.231 | 0.778 | 8.46 | 17 |
| 8 | train h_adj (H03 ebeveyni) | 0.184 | — | −0.307 | 0.340 | 0.204 | 0.340 | 0.083 | 0.111 | −0.013 | 9.47 | 15 |
| 9 | tam h_adj | 0.175 | — | −0.315 | 0.370 | 0.195 | 0.347 | 0.052 | 0.111 | 0.027 | 8.63 | 16 |
| 10 | train h_edge | 0.168 | — | −0.322 | 0.309 | 0.186 | 0.326 | 0.231 | 0.146 | 0.059 | 8.84 | 17 |
| … | (13 ölçü daha; en kötüsü train h_agg −0.251) | | | | | | | | | | | |

Okuma:
- **H02 iki şeyde ilk.** ρ GA'sı 0'ı dışlayan tek ölçü o (alt sınır 0.247; K3.5'te 20 rakibin hiçbirinde böyle bir
  GA yoktu). Bütün ikincil ölçütlerde de rakibin önünde (S1/S2/S3, Pearson, Kendall, LOO-MAE −%7.3). Ama karar
  ölçütü olan *eşleştirilmiş Δρ*'nın GA'sı 0'ı rahatça içeriyor. Tek bir korelasyonun 0'dan farklı olması, ölçünün
  rakipten iyi olduğu anlamına gelmez. 23 ölçü arasından seçilmiş bir maksimum olduğu da unutulmamalı (§4.4).
- **LOGO işaret kararında hiçbir ölçü çoğunluk tabanını (17/19, "GNN her zaman kazanır") geçmiyor.** Δ\*_val < 0
  olan iki graf var: cornell ve wisconsin. İkili "GNN'e değer mi?" kararı bu veri setinde öngörülemiyor; bu doğrudan
  makaleye girecek bir bulgu.
- **Rakip ölçünün kendisi doygun.** train h_KR'ın S_g ortalaması 19 grafın 9'unda tam 0.000 (sıra 5'te 9'lu bağ),
  2'sinde 1.000. Yani rakibin ρ 0.491'i, birkaç uç grafın (cora, minesweeper = 1.0) taşıdığı bir sıralamadan geliyor.
  H01 bu doygunluğu kaldırıyor ama ρ değişmiyor (0.488, r_xz 0.834). Demek ki rakibin zayıflığı p-skorunda değil,
  A·X haritasında.
- H01'in LOO-MAE'si (4.99) tablonun en iyisi, ama sıralaması rakiple aynı. Karar kuralına girmez (§5.4); kalibrasyon
  için betimsel bir not olarak kalır.

---

## 2. S / D / I denetimi

### 2.1 S — Sızıntı
| Kontrol | Sonuç | Kanıt |
|---|---|---|
| §8-1 permütasyon (roman-empire, cora; split 0) | 3/3 GEÇTİ. val∪test ve train-dışı permütasyonda bit-bit aynı, train permütasyonunda değer değişti | `permutasyon_H0x.json`; H02 referans değerleri birincil CSV'nin split-0 satırlarıyla birebir aynı (5.979797979797979; 20.678571428571395) |
| §8-2 Grep (varyant betikleri) | temiz. Bağımsız Grep'imde (desenlere `olculer_tam` de eklendi) eşleşme yok | `varyantlar/H0[123]*/*.py` |
| §3.1 okunan dosyalar | H01/H03 yalnız `olculer_train.csv` okuyor. H03 `load_graph`'ı yalnız C (meta) için kullanıyor. H02 `cand = known = train_mask[:, s]` | kod okuması |
| ResNet skorunun mekanik vekili mi? | Hayır. Yalnız train etiketiyle hesaplanan öznitelik-KR doğruluğu acc_X'in hedefle ilişkisi ρ = −0.43, ama Spearman(H02, acc_X) = **+0.28** (pozitif). Yani H02 bir "öznitelik tavanı" vekili değil | `karar_H02.json: ek_olcular`; öngörücüler arası korelasyon (hedef içermez) |
| Çapraz-split kanalı (§7-c gerekçesi) | Katı split-düzeyi analizde H02'nin ρ_s ortalaması 0.495 (rakip 0.411), Δρ_s > 0 5 split'in 4'ünde. Graf düzeyinde Δρ 0.130, split düzeyinde ortalama 0.085: aynı yön, daha küçük | `karar_H02.json: split_duzeyi` |
| §7-d 10-split sürümü | H02 ρ 0.675 (rakip 0.454). **Destekleyici kanıt olarak kullanılmamalı.** Split 5–9'un train etiketleri S_g'deki split'lerin val düğümlerini içerebilir; çapraz-split kanalı burada daha geniş. Raporlansın ama "Δρ 0.22'ye çıkıyor" diye sunulmasın | plan §7-c/§7-d |

### 2.2 D — Determinizm ve tekrar üretim
- **Bağımsız yeniden hesap.** karar.py'yi içe aktarmayan bir betikle (scipy rankdata/spearmanr, aynı
  `default_rng(20261019)` indeks matrisi, plan §5.3'teki Williams formülü ve §6.2'deki Holm) şu 13 alan yeniden
  hesaplandı: ρ, ρ GA, ρ_rakip, r_xz, Δρ, Δρ GA, t, p_W, p_boot, Holm-W ve Holm-B. 39 karşılaştırmada en büyük fark
  **1.1e-16** (`tahlil-tur1/bagimsiz_yeniden_hesap.csv`). Rakip skorundaki 9'lu bağ da doğru işleniyor (ortalama sıra).
- §8-5: H01 ve H03'ün ikinci koşumu aynı sha256'yı verdi. H02'de 372/372 satır bit-bit aynı (`H02-tekrar_s0`).
  KILIT §A ve §B'deki 17 dosyanın hepsinin sha256'sı şu an kayıtla aynı (bağımsız olarak hesapladım).
- **Sayısal duyarlılık (BLAS / pinv).** Günlükte kayıtlı: acc_X değeri iş parçacığı sayısına göre 3. ondalıkta
  oynuyor. Bunu ölçmek için H02'nin graf değerlerine ±0.1 puanlık düzgün gürültü ekledim (gözlenen sapma ≤ 0.085
  puan; 2000 tekrar). ρ_H02 [0.604, 0.656] aralığında kaldı. Yakın çiftler: actor–cornell 0.043 puan,
  questions–amazon-ratings 0.057 puan. Δρ'nın işareti sağlam, ama **ρ iki ondalıkla raporlanmalı**; üçüncü ondalık
  anlam taşımıyor.

### 2.3 I — İç tutarlılık

**(a) karar.py ile plan §5–§6'nın satır satır karşılaştırması** (betik sha256 `0ff02689…` = KILIT §B2)

| Plan maddesi | karar.py | Uyum |
|---|---|---|
| §6.3-1 bütünlük → İNCELE | `permutasyon_ok is not True or kod_denetimi_ok is not True` → İNCELE (eksik dosya da İNCELE sayılıyor) | ✓ (katı) |
| §6.3-2 n_graf < 17 → YETERSİZ | aynı | ✓ |
| §6.3-3 \|ρ\| ≥ 0.80 veya loo_karar = n_graf → İNCELE | aynı. "Soruşturma sonrası 4. adıma dön" mekanik değil, elle yapılıyor; plan da bunu öngörüyor | ✓ |
| §6.3-4 ÖLDÜR ⇔ Δρ ≤ 0 ∨ Holm-W ≥ .05 ∨ Holm-B ≥ .05 | `not Δρ > 0` (NaN da ÖLDÜR'e düşüyor), Holm alanı yoksa ÖLDÜR | ✓ (katı) |
| §6.3-5 aksi hâlde TUT; §6.4 nitelikleri kararı değiştirmez | TUT gerekçesine yalnız nitelik ekleniyor | ✓ |
| §6.2 Holm, m = 4, koşulmamış kart p = 1, Williams ve bootstrap ayrı | `F3 = [H01..H04]`, `holm()` formülü birebir | ✓ |
| §5.2 B = 5000, seed 20261019, ptp = 0 olan örnek atlanıyor | aynı. Ek olarak sonlu olmayan ρ_b de atlanıyor (bütün kartlarda boot_atlanan = 0) | ✓ |
| §5.3 Δρ = ρ − \|ρ_z\|, Δρ_b = ρ_b − s·ρ_zb, p_boot formülü, Williams (r13 = s·ρ_zy, r23 = s·ρ_xz, sd = n−3) | birebir | ✓ |
| §5.4 LOO-izotonik, sabit = diğer grafların ortalaması | K3.5 `loo_isotonik` içe aktarılıyor (duman testinde K3.5 değerleri 1e-15 farkla üretildi) | ✓ |
| §5.5 çoğunluk tabanı "Δ > 0 olan graf oranı" | `max(pozitif, negatif)` kullanılıyor | küçük fark, bu veride etkisiz (17 = 17) |
| §7-a aile_saglam ⇔ 3 altkümenin hepsinde Δρ > 0 ∧ LOFO'nun ≥ 6/8'inde Δρ > 0 | aynı | ✓ |
| §7-c split_saglam ⇔ ortalama Δρ_s > 0 ∧ 5 split'in ≥ 4'ünde Δρ_s > 0 | aynı | ✓ |
| §8-3 kilit denetimi | `kilit_denetle()`: §A satırlarını sha ile, kartları §A2 ön-kayıt bölümüyle karşılaştırıyor; öngörücü sha'sı KILIT'te yoksa DURUYOR | ✓, ama bir delik var: **`if not p.exists(): continue`**. Kilitli bir dosya silinirse sorun sayılmıyor (sarı bayrak 2) |
| §2.2 test hedefi K4'te yasak | `--hedef *_test` yalnız `--k5-test-kilidi-acik` ile çalışıyor | ✓ |

**(b) KILIT §A2 sapmasının bağımsız doğrulaması**

| Kontrol | Sonuç |
|---|---|
| 6 kartın şu anki ön-kayıt bölümü (baştan "## Sonuç" satırının sonuna kadar, UTF-8, LF) | **6/6 §A2 sha256'sıyla birebir aynı** (H01 102f37…, H02 a56f1f…, H03 c4d4b6…, H04 13dc0e…, H05 a64fac…, H06 8746ab…; bayt sayıları 5438 / 7253 / 6497 / 5169 / 6080 / 5400) |
| H04–H06 tam dosya | hâlâ §A tam-dosya sha'sıyla aynı (H04 c69ee1…; Tur 2 henüz H04 Sonuç'unu yazmamış) |
| ANALIZ-PLANI.md | §A ile aynı (bdf5ab…); mtime 15:12:18, yani H02 kartından (15:12:58) önce |
| §A2 ↔ §A köprüsü (önceki tam dosyanın yeniden kurulması) | **Bağımsız tekrarlanamadı.** Kart şablonu (`templates/hipotez-karti.md`) ve H04 yer tutucusu temel alınarak 8 aday Sonuç metni denendi, hiçbiri §A sha'sını vermedi. Gereken kuyruk uzunlukları: H01 299, H02 324, H03 329 bayt. H04–H06'daki yer tutucular 304–309 bayt, yani uzunluklar makul, ama içerik kaydedilmemiş |
| Zamanlama | H02'nin §A2 hash'i 15:37:15'te alındı. H02 öngörücüsü 15:40:24'te oluştu, yani **H02'nin ön-kaydı sonucundan önce kilitlendi.** H01/H03'ün §A2 hash'leri ise Sonuç bölümleri yazıldıktan sonra alındı (mtime 15:36:50). Açık kalan aralık tam olarak burası: H01/H03 için 15:19:39–15:37:15 arası |
| Bağımsız tanık | `ONCELIK.md` (mtime 15:16:45, sonuçlardan önce) H01/H02/H03'ün beklenti aralıklarını ve P(TUT) değerlerini veriyor. Bunlar şu anki ön-kayıt bölümleriyle birebir aynı (ρ 0.10–0.50 / 0.30–0.70 / 0.10–0.55; Δρ −0.30…+0.10 / −0.20…+0.25 / −0.40…+0.05; P 0.10 / 0.15 / 0.05). Ön-kayıt bölümlerinde sonuç sayısı da geçmiyor |
| Kararı etkiler mi? | Hayır. Karar kuralı ve tanımlar §A'da kilitli ve değişmemiş olan ANALIZ-PLANI'nda; kartlar "plan geçerlidir" diyor (plan §0 bağlayıcılık). Kart metni değişmiş olsaydı bile §6.3 çıktısı aynı kalırdı |

Sonuç olarak §A2 ön-kaydı zedelemiyor: yerinde bir prosedür düzeltmesi. Doğrulanabilirliği tamamlamak için öneri
(K6 öncesi, deney-yurutucu): yeniden kurulumda kullanılan yer tutucu baytlar KILIT.md'ye yeni bir satır olarak ya da
`sonuclar/kilit-yeniden-kurulum/` altına eklensin. Böylece §A2 ↔ §A köprüsü üçüncü kişi tarafından tekrarlanabilir.

**(c) Beklenti ↔ gözlem (beklenti-ihlali taraması)**

| Kart | ρ beklenti | ρ gözlenen | Δρ beklenti | Δρ gözlenen | Durum |
|---|---|---|---|---|---|
| H01 | [0.10, 0.50] | 0.488 | [−0.30, +0.10] | −0.003 | aralık içinde |
| H02 | [0.30, 0.70] | 0.621 | [−0.20, +0.25] | +0.130 | aralık içinde (noktanın, +0.02'nin, üstünde) |
| H03 | [0.10, 0.55] | 0.418 | [−0.40, +0.05] | −0.073 | aralık içinde |

İhlal yok, "görülmemiş kadar iyi" sonuç da yok. Literatürde GNN−MLP farkıyla bildirilen en yüksek korelasyon h_KR
p-skoru için r = 0.3582 (n = 31; Zheng vd. 2024, Ek D.9 Tablo 5 [zheng_2024_missing]). H02'nin Pearson'ı 0.749,
bunun yaklaşık 2.1 katı. İNCELE eşiği ise |ρ| ≥ 0.80 (`literatur-cipa.md` §5). H02'nin Spearman'ı (0.621) bu eşiğin
altında, ama GA üst sınırı (0.864) eşiği aşıyor. Bu, n = 19'un ne kadar az şey söylediğinin bir başka göstergesi.
Hedef ve protokol farklı olduğu için (Δ = GNN − ResNet, 19 graf, Platonov protokolü; Zheng'de GCN − MLP, 31 graf)
literatürle doğrudan bir sayı karşılaştırması yapılmamalı.

**(d) Kart Sonuç metni ↔ JSON.** Üç kartın Sonuç bölümündeki bütün sayısal iddialar ilgili `karar_H0x.json` ile
tutarlı. Kontrol edilenler: ρ, GA, Δρ, p, Holm, LOO-MAE, LOGO, LOFO, altkümeler, S1–S3, Pearson/Kendall, vs tam
h_GNB, R-maks, aile-blok, split-düzeyi.

### 2.4 Süreç bayrakları (sarı; kararı etkilemiyor)
1. **§A2 köprüsü bağımsız tekrarlanamıyor** (yukarıda (b)). Düzeltme: yer tutucu baytlarını arşivlemek.
   Gelecekteki kartlar için ANALIZ-PLANI-v2 adayı: Sonuç bölümünü ayrı bir dosyada tutmak (`H0x-sonuc.md`). Böylece
   §A'daki tam-dosya sha'sı hiç bozulmaz.
2. **`kilit_denetle()` silinmiş kilitli dosyayı atlıyor.** Bir sonraki karar.py sürümünde `not p.exists()` →
   sorun sayılmalı; sürüm KILIT §B'ye kaydedilmeli. Şu an bütün kilitli dosyalar mevcut ve sha'ları eşleşiyor, yani
   etkisi yok.
3. **BLAS/pinv duyarlılığı** ρ'da yaklaşık ±0.03 belirsizlik yaratıyor (§2.2). Makalede ρ iki ondalıkla verilmeli ve
   iş parçacığı sayısı (2) yöntemde yazılmalı.
4. **H02'nin ön-kayıtlı nitel öngörüsü (b) gözlenmedi:** ρ(H02, S2 = Δ_SAGE) 0.628 < ρ(H02, S1 = Δ_GCN) 0.656. Bu
   yüzden "H02, SAGE'in kazancını özellikle izliyor" mekanizma iddiası desteklenmiyor. Makale "ego-komşu ayrık
   bilgi" der, "SAGE'e özgü" demez.
5. **Hipotez ile veri arasında döngüsellik** (plan §0 dürüstlük notu). H02'nin mekanizması roman-empire ve
   minesweeper'ın K3.5 artıklarından türetildi. platonov_7'deki ρ 0.964'ün bir kısmı bu yüzden döngüsel (§4.2).

---

## 3. Kart başına tahlil

### H01 — sürekli CPM-KR kazancı (p-skoru → doğruluk farkı)
1. **Ölçüm:** n = 19, deterministik. ρ 0.488 [−0.076, 0.862]. Ebeveynle (train h_KR) Δρ −0.003 [−0.261, 0.263].
   p_W 0.980, p_boot 0.964. r_xz 0.834. LOO-MAE 4.99 (rakip 6.14). LOGO 17/19 = çoğunluk.
   aile_saglam = split_saglam = false. Yalnız-accuracy Δρ −0.113.
2. **Bayraklar:** "Ebeveynle bit-bit aynı" bayrağı yok: değerler farklı, permütasyon referansları farklı, r_xz 0.83 < 1.
   Yani değişiklik devreye girdi ama sıralamayı değiştirmedi. Δρ seed/bootstrap gürültüsünün tam ortasında, yani
   "ayrım yok".
3. **Öneri: ÖLDÜR** (plan ile aynı). Öğrenilen: CPM-KR'ın zayıflığı p-skoru doygunluğundan değil, A·X öznitelik
   haritasından geliyor. Sürekli sürüm 19 grafın 15'inde negatif ve roman-empire'da −25.3 puan, oysa Δ\*_val +20.2.
   Kartın ön-kayıtlı kötümser öngörüsü doğrulandı.

### H02 — ego-ayrık CPM-KR, φ = [X ‖ D⁻¹A·X]
1. **Ölçüm:** ρ 0.621 [0.247, 0.864]. Δρ +0.130 [−0.324, 0.650]. Williams t 0.545, p 0.593. p_boot 0.605. r_xz 0.155.
   LOO-MAE 5.69 (−%7.3). LOGO 16/19 (rakip 17). LOFO'nun 7/8'inde Δρ > 0 (en küçük −0.007, platonov-filtered
   çıkınca). Üç altkümenin üçünde de Δρ > 0, yani aile_saglam = true. Split'lerin 4/5'inde Δρ > 0, yani
   split_saglam = true. Aile-blok bootstrap Δρ GA [−0.339, 0.777]. Ebeveyn H01'e göre ρ +0.133 (tek değişken:
   A·X → [X ‖ D⁻¹A·X]). CPU 712 s (bütçe tahmini ≈ 0.3 sa içinde).
2. **Bayraklar:** İNCELE tetikleyicisi yok. İkincil bedeller (ödünleşim notu olarak raporlanmalı):
   - Homofilik altkümede (8 graf) ρ 0.786, rakipte 0.824 (Δρ −0.039).
   - amazon-computers LOO artığı −13.5 (rakipte +2.3). amazon-photo −7.6 (rakipte −0.2).
   - LOGO'da bir graf daha az doğru.

   H02 homofilik ve öznitelik açısından güçlü graflarda (amazon-photo/computers, coauthor-cs) GNN kazancını abartıyor;
   kazanç büyük olan heterofilik Platonov graflarındaysa ölçeği düşük kalıyor (§4.3).
3. **Öneri: ÖLDÜR** (plan ile aynı; çıpa ilkesi). Tahlilci şablonundaki "küçük n'de tutarlı yön + pratik marj" ölçütü
   bu kartta karşılanıyor: bütün ikincil ölçütler aynı yönde, aile ve split sağlam. Ama bağlayıcı ön-kayıt (§6.3-4)
   Holm-düzeltilmiş p < 0.05 istiyor ve plan kart şablonuna üstün. TUT önerilmez. Öğrenilen: ego-komşu ayrık harita
   Tur 1'in tek pozitif Δρ'lu ve aile/split sağlam ölçüsü, ama n = 19'da bu büyüklükte bir fark ayırt edilemiyor
   (güç ≈ %8; §4.1).

### H03 — kalan-pay × h_adj^train
1. **Ölçüm:** ρ 0.418 [−0.048, 0.767]. Δρ −0.073 [−0.603, 0.454]. p_W 0.789. LOO-MAE **7.86, sabit tahminciden
   (7.75) kötü.** LOGO 15/19. LOFO 2/8. aile_saglam = split_saglam = false. Ebeveyn h_adj^train'e göre ρ +0.234.
   Homofilik rejimde işaret düzeliyor (−0.286 → 0.810, n = 8). Ön-kayıtlı nitel öngörülerin ikisi de gözlendi.
2. **Bayraklar:** Kalibrasyon bedeli var: LOO-MAE sabitten kötü, Pearson 0.245 (rakip 0.564). Yani sıra bilgisi var
   ama ölçek bozuk. Bunun dışında bayrak yok.
3. **Öneri: ÖLDÜR** (plan ile aynı). Öğrenilen: Çarpanın tek başına (1 − â_norm; F5, karta kayıtlı ablasyon (i))
   ρ'su 0.495, rakiple (0.491) aynı düzeyde. Yalnız öznitelik zorluğu, yani grafın hiç kullanılmadığı bir ölçü, en iyi
   homofili ölçüsü kadar öngörü taşıyor. Bu, K5 B-çıkışının "öznitelik tavanı" mekanizmasının betimsel kanıtı (F5,
   iddia değil).

---

## 4. H02'nin makale için anlamı (betimsel; K5 tartışması için, TUT önerisi değil)

### 4.1 Kaba güç analizi (`tahlil-tur1/guc_analizi.csv`)
Kurgu: Gauss kopulası. Spearman hedefleri Pearson'a r = 2·sin(πρ/6) ile çevrildi. Gözlenen değerler doğru kabul
edildi (ρ_xy 0.621, ρ_zy 0.491, ρ_xz 0.155). Her n için 4000 tekrar, Williams T2 Spearman üzerinde, çift yönlü,
"doğru yönde anlamlı" sayıldı. Holm m = 4'te en iyi kartın eşiği α/4 = 0.0125 (en iyimser durum).

| Senaryo | n = 19'da güç (α .05 / Holm) | %80 güç için gereken n_graf (α .05) | (Holm m = 4) |
|---|---|---|---|
| **Gözlenen: Δρ 0.13, r_xz 0.155** | **0.08 / 0.02** | **≈ 450** (400 → 0.75; 600 → 0.89) | **≈ 630** (600 → 0.77; 800 → 0.89) |
| Yarı etki (kazananın laneti): Δρ 0.065 | 0.05 / 0.01 | > 1000 (1000 → 0.52) | > 1000 |
| Aynı Δρ 0.13, r_xz 0.80 (H01 gibi rakiple yüksek korelasyonlu ölçü) | 0.17 / 0.06 | ≈ 135 | ≈ 180 |
| Δρ 0.30, r_xz 0.155 | 0.30 / 0.13 | ≈ 70 | ≈ 90 |

Analitik sağlama (t ∝ √n): n ≈ 19·(2.80/0.545)² ≈ 500; Holm için 19·(3.34/0.545)² ≈ 710. Simülasyonla aynı
büyüklük mertebesi (yaklaşık 500–700 graf).

Bunun makale için anlamı:
- **F3 tasarımı n = 19'da bu büyüklükteki etkiler için baştan güçsüz.** Kartın kendi ön-kaydındaki "n = 19'da
  anlamlılık için Δρ ≳ 0.3 gerekir" cümlesi bile iyimser kalıyor: Δρ 0.30'da güç yalnız %30 (Holm'da %13).
  Dolayısıyla "H02 rakipten iyi değil" denemez. Söylenebilecek olan şu: "aradaki fark n = 19 grafta ölçülebilir
  değil". Bu, B çıkışının "varyans > etki" mekanizmasının sayısal karşılığı.
- **Düşük r_xz bir artı değil, ölçüm açısından bir handikap.** İki öngörücü bağımsız sıralama bilgisi taşıdığında
  eşleştirilmiş farkın varyansı büyüyor (bootstrap SE(Δρ): H02 0.244, H01 0.130). Aynı Δρ 0.13, H01 gibi rakiple
  korelasyonlu bir ölçüde yaklaşık 135 grafla saptanabilirdi. Öte yandan düşük r_xz, H02'nin rakipten farklı bir bilgi
  taşıdığını gösteriyor, bu da birleşim fikrini doğuruyor (§5, yalnız v2 adayı).
- Gözlenen 0.13 iyimser bir nokta tahmini. Üç yeni öngörücünün en iyisi seçildi ve hipotez hedefi görülmüş graflardan
  türetildi. Gerçek etki küçükse (yarı etki senaryosu) bin graf bile yetmiyor. **Bağımsız bir graf kümesi olmadan
  doğrulama mümkün değil.** Bu küme ya mevcut benchmark'ların genişletilmesiyle ya da sentetik bir üreteçle
  (GraphWorld [palowitch_2022_graphworld], H03 kartında zaten kaynak olarak geçiyor) kurulabilir. K6'da gelecek
  çalışma ve sınırlılık olarak yazılmalı.

### 4.2 platonov_7: ρ 0.964 (rakip −0.018)
- Bu altküme K3.5'te `ozet.json`'da tanımlandı (H02'den önce, kilitli), ama analizi karta değil F5'e (betimsel)
  ait. n = 7. Kesin permütasyon p = 0.0028 (5040 sıralama; betimsel). Bu p yaklaşık 10 altküme × 3 kart üzerinden
  okunuyor, çoklu karşılaştırma düzeltmesi yapılmadı.
- Sıralama tek bir yer değişimi dışında kusursuz (chameleon-f ↔ squirrel-f; ikisinde de H02 < 0). Rakip bu
  altkümede tamamen doygun: h_KR değerleri {0, 0, 0, 0.265, 0.989, 0.994, 1.0}. Yani rakibin −0.018'i ölçünün
  bilgisizliğini gösteriyor, Platonov graflarının doğasını değil.
- Mekanizma açısından anlamlı: ego-ayrık bilgi tam da yapılı heterofilinin baskın olduğu graflarda sıralamayı
  kuruyor (H01 aynı altkümede −0.143). Ama döngüsel (§2.4-5): hipotez bu graflardaki artıklardan türetildi. Makalede
  "keşifsel, hipotez-üreten altküme bulgusu" olarak, döngüsellik beyanıyla birlikte verilmeli.

### 4.3 Simpson benzeri desen: aile/rejim ofseti
Gruplar içinde ρ yüksek, birleşik veride düşük: platonov_7 0.964, Platonov dışı 12 graf 0.846, hepsi birlikte 0.621.
Graf tablosundan (`karar_H02.json: x_graf`, `delta_graf.csv`) görülen şu: platonov-yeni graflarında (minesweeper hariç)
H02 küçük kalıyor (0.9–5.8 puan) ama Δ\* büyük (4.9–20.2). platonov-filtered'da H02 negatif (−4.8, −1.4), Δ\* küçük ama pozitif. Homofilik amazon/coauthor graflarında ise tersi: H02
5–16 puan, Δ\* 0.1–6.7. H02 "grafın özniteliğe kattığı bilgiyi" gruplar içinde iyi sıralıyor, ama gruplar arasında
ölçek kayıyor. Muhtemel nedenler (doğrulanmadı): 1-hop haritası, Platonov'daki derin (SAGE L = 5) kazancı görmüyor;
öznitelik tavanı da homofilik graflarda kazancı sıkıştırıyor. Bu desen, birleşik ρ'nun H02'nin grup-içi gücünü
olduğundan düşük gösterdiğini ve tek bir küresel ölçünün "tek şampiyon" olmasının zor olduğunu düşündürüyor. B
çıkışının ikinci mekanizma adayı bu. Hipotez olarak not edildi, hesaplanmadı.

### 4.4 Makalede söylenebilecekler ve söylenemeyecekler
- **Söylenebilir:** "Ön-kayıtlı ve sızıntısız ego-ayrık CPM ölçüsü 19 grafta Δ\*_val ile ρ = 0.62 [0.25, 0.86]
  ilişki gösterdi. 23 ölçü arasında GA'sı 0'ı dışlayan tek ölçü bu. Bütün ikincil ölçütlerde ve aile/split
  duyarlılıklarında en iyi mevcut ölçünün (train-modu CPM-KR, ρ = 0.49) önünde. Ancak eşleştirilmiş fark
  (Δρ = 0.13 [−0.32, 0.65]) Holm-düzeltilmiş testte anlamlı değil. Bu büyüklükte bir fark %80 güçle yaklaşık
  450–630 graf gerektirir."
- **Söylenemez:** "H02 rakiplerden daha iyi öngörüyor" (§6.4 ana iddia koşulu TUT gerektirir). "SAGE kazancının
  mekanizması" (nitel öngörü (b) tutmadı). 10-split ρ 0.675'in destek olarak kullanılması (§2.1). platonov_7'nin
  doğrulayıcı kanıt olarak sunulması.

---

## 5. ANALIZ-PLANI-v2 adayları (hesaplanmadı; hepsi H02 sonucu görüldükten sonra doğdu, v2 §0'da böyle beyan edilmeli)

1. **H02 ⊕ train h_KR birleşimi** (graf başına sıra ortalaması, parametresiz). Gerekçe: r_xz 0.155, yani iki ölçü
   farklı sıralama bilgisi taşıyor. Uyarılar: (i) ONCELIK §4'teki birleşim koşulu ("iki F3 kartı ayrı ayrı TUT")
   karşılanmadı. (ii) Hedef görüldükten sonra tasarlanıyor, F3'e eklenirse m = 5 olur ve önceki kartların K5 Holm'u
   değişir. (iii) §4.1'e göre Δρ 0.30'a çıksa bile n = 19'da güç yaklaşık %13–30. **Öneri:** F3 yerine F5 keşif
   olarak ön-kayıt edilsin ya da hiç koşulmasın.
2. **Çok-hop ego-ayrık harita** φ = [X ‖ D⁻¹AX ‖ (D⁻¹A)²X]. Gerekçe: §4.3'teki Platonov ölçek kayması (SAGE L = 5).
   Yeni F3 kartı olur (H07, m artar). Bütçe ≈ 0.4 sa CPU.
3. **Aile-içi (tabakalı) Spearman'ı ikincil karşılaştırma ölçütü yapmak** (aile sabit etkisi, ya da ailelere göre
   tabakalanmış ρ ortalaması). Gerekçe: Simpson deseni. Yalnız F5 betimsel olarak.
4. **Kart dosyası ile sonuç dosyasını ayırmak** (`H0x-sonuc.md`). Gerekçe: §A2 köprüsü hiç gerekmesin (süreç
   değişikliği).
5. **Bağımsız graf kümesi veya sentetik üreteçle doğrulama kolu.** Gerekçe: §4.1. Bütçe dışı, bu yüzden K6'da gelecek
   çalışma olarak.

---

## 6. Sonraki tur önerisi
- **Tur 2 (koşuyor: H04 + H05).** H04'ün beklentisi Δρ −0.45…−0.15, P(TUT) ≈ 0.02, büyük olasılıkla ÖLDÜR. Hangi
  sonuç gelirse gelsin H01–H03 kararları değişmez (§0). H05 (F4) protokol bulgusudur, TUT üretemez. Plan §7-g'ye göre
  H05 koşulursa F3 kartları H05 hedef tablosunda yeniden hesaplanmalı. **H02'nin Δρ'sının protokole duyarlılığı en
  çok buradan öğrenilir** (cora Δ\* 27 → 6–16 beklentisi, LOO artığı en büyük graflardan biri).
- **Hata kütlesi hâlâ nerede?** H02'den sonra en büyük LOO artıkları minesweeper +14.1 (izotonik tavan kırpması),
  roman-empire +13.7, amazon-computers −13.5 ve cora −9.7. Bunlar yapılı heterofilinin ölçeği ve öznitelik tavanı.
  Plan dışı yeni bir F3 kartı yalnız v2 ile açılabilir (§5-2).
- **Bütçe kalırsa (Tur 3, plan/kart izinli, F5 betimsel):** H02 ablasyonları (i) [X ‖ A·X] ve (ii) D⁻¹A·X (≈ 0.3 sa
  CPU). Kart "ÖLDÜR alırsa (i)–(ii) başarısız denemeler tablosu için koşulabilir" diyor; ONCELIK §4'te de var.
  Değeri şu: H01 → H02 merdiveninde kazancın ego bloğundan mı yoksa normalizasyondan mı geldiğini ayırır. Bu, makalenin
  "başarısız denemeler" bölümünün en öğretici satırı olur. Ek olarak, sıfır maliyetli ve karta kayıtlı H01 GNB keşif
  sürümü (`h_gnb_acc_*` mevcut).

## 7. Bütçe görüşü ve durma kuralı
- Harcanan ≈ 21.8 sa / 24, tur 1 / 8 (günlük). Tur 2 tahmini ≈ 1.5 sa (H04 0.1 + H05 1.4). Sonrasında kalan
  ≈ 0.7 sa; K5 rezervi 0.2 sa düşülünce ≈ 0.5 sa.
- **Durma (§10):** Tur 1'de en iyi geçerli ölçü değişmedi (TUT yok; ρ 0.491, LOO-MAE 6.14). Bu, iyileşmesiz
  ardışık iki turun ilki. Tur 2'de H04 TUT almazsa (beklenen bu) kural Tur 2 sonunda tetiklenir ve **K5'e geçilir.**
  Kalan ≈ 0.5 sa en iyi H02 ablasyonlarına (i)–(ii) harcanır (≈ 0.3 sa). Yeni bir F3 kartı bu bütçeye ve güç
  analizine göre değersiz: n = 19'da Δρ 0.3 için bile güç ≤ %30.

## 8. K5 için çıkış eğilimi (taslak; karar kullanıcının)
- **Eğilim: B — ANLAŞILDI, GEÇİLEMEDİ.** Mekanizma adayları: (1) varyans > etki. n = 19 grafta Δρ'nın bootstrap
  SE'si ≈ 0.13–0.26, gözlenen en iyi fark 0.13; %80 güç ≈ 450–630 graf gerektiriyor. (2) Rakip ölçünün doygunluğu ve
  A·X haritası. Train h_KR 9/19 grafta 0; H01 doygunluğu kaldırıyor ama sıralama değişmiyor. (3) Aile/rejim ofseti ve
  öznitelik tavanı. Simpson deseni var; kalan-pay çarpanı tek başına rakip düzeyinde (F5). (4) İkili kararda hiçbir
  ölçü çoğunluk tabanını (17/19) geçmiyor.
- **A (GEÇTİ)** mevcut planla mümkün değil: H01–H03 kesin ÖLDÜR, H04'ün P(TUT)'u ≈ 0.02.
- **C (TEKRARLANAMADI)** geçerli değil: replikasyon YEŞİL 5/5.
- **Tez cümlesi taslağı (B):** "19 gerçek graf üzerinde, ön-kayıtlı ve sızıntısız bir protokolle, mevcut 20 homofili
  ölçüsü ve üç yeni CPM türevinin hiçbiri GNN − ResNet farkını en iyi mevcut ölçüden (train-modu CPM-KR, ρ = 0.49)
  istatistiksel olarak daha iyi öngörmüyor. Ego-ayrık CPM betimsel olarak en yüksek uyumu gösteriyor (ρ = 0.62
  [0.25, 0.86]; aile ve split duyarlılıklarında sağlam), ancak bu büyüklükteki bir farkı ayırt etmek yüzlerce graf
  gerektiriyor. Darboğaz ölçünün kendisinden çok benchmark'ın graf sayısı."
- Bu turdan K5 kanıt paketine girenler: `karar_H0x.json` (3), permütasyon JSON'ları (3), §8-5 tekrar kayıtları,
  `bagimsiz_yeniden_hesap.csv` (1e-16), `guc_analizi.csv`, başarısız denemeler satırları (günlük).
  Eksik: §A2 köprü baytları (§2.4-1).

## 9. Günlük için öneri (deney-yurutucu yazsın; bu ajan `gunluk/`'e yazmadı)
Arıza/sapma tablosuna önerilen satır: "2026-10-19 K4c | KILIT §A2 ↔ §A köprüsü bağımsız tekrarlanamadı (yer tutucu
metin kaydedilmemiş) | — | şablon ve H04 yer tutucusundan 8 aday denendi, sha eşleşmedi; ön-kayıt bölümleri 6/6
§A2 ile aynı; ONCELIK.md (15:16:45) beklenti aralıklarını doğruluyor | belgeleme eksikliği | yer tutucu baytlarını
arşivle; karar.py'de silinmiş kilitli dosya = sorun | yok (kararlar plan tanımlarından, değişmez)".
