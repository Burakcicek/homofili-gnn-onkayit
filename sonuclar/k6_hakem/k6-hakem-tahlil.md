# K6 hakem revizyonu (tur 1): CPU tahlili (M6, M5, M3, M1, B2)

*Yazan: deney-tahlilci, 2026-10-20. **Bu belge karar üretmez.** Hepsi plan dışı (Aile-K, betimsel) analizlerdir. K4/K5
kararları ve kilitli dosyalar değişmedi (her betik başında `karar.kilit_denetle()` sorunsuz geçti). Yeni GPU koşumu yok.
CPU, BLAS 2 iş parçacığı. Duvar saati yaklaşık 1.0 sa (M6 varyantları 2885 s ile M3 plaseboları 2908 s paralel koştu;
diğerleri toplam 6 dk). Bütün sayılar aşağıdaki dosyalardan geliyor. ρ'lar iki ondalıkla okunmalı (BLAS/pinv ±0.03).*

| Betik (`varyantlar/_analiz/`) | Çıktı (`sonuclar/k6_hakem/`) |
|---|---|
| `k6_hakem_m6_varyant.py` | `m6_varyant_split.csv`, `m6_ongorucu.csv`, `m6_sayac.json`, `m6_duman.json`, `m6_kosum.log` |
| `k6_hakem_m6_tahlil.py` | `m6_tahlil.json`, `m6_rho_tablo.csv`, `m6_graf_tablo.csv` |
| `k6_hakem_m6_kosul.py` | `m6_kosul.csv`, `m6_kosul_ozet.json` |
| `k6_hakem_m5_2x2.py` | `m5_2x2.json` |
| `k6_hakem_m3_plasebo.py` | `m3_plasebo.json`, `m3_plasebo_olcu.csv` |
| `k6_hakem_m1_mde.py` | `m1_mde.json`, `m1_guc_izgara.csv` |
| `k6_hakem_b2_simetri.py` | `b2_simetri.csv`, `b2_simetri.json`, `b2_luan_karsilastirma.csv` |

---

## 1. M6: (i) [X‖A·X] ile H01 (A·X) arasındaki sıçrama (beklenti-ihlali adayı)

### Yöntem
`homofili_olculer.cpm` / `ablasyon.cpm_phi` akışı birebir korundu: aynı `_rds` alt örnekleri, seed 1000·(s+1), 100
tekrar, pinv-KR. Her tekrarda aynı alt örnek üzerinde 18 harita hesaplandı. Kapsam 19 graf × S_g (105 görev) ve izole
düğümü olan 4 grafta (20 görev) izole-hariç kol. Her varyantın ρ'su `karar.analiz()` ile **aynen** hesaplandı: aynı hedef,
aynı rakip (train h_KR), aynı bootstrap matrisi.

**Sadakat denetimi:**
- Duman testi bit-bit geçti (`m6_duman.json`).
- Tam koşumda (i), (ii) ve H02 split değerleri orijinal CSV'lerle 105/105 bit-bit aynı.
- A·X ile H01 arasındaki fark en çok 0.20 puan. Bunun nedeni H01'in `olculer_train.csv`'deki 6 ondalıklı değerlerden
  türetilmiş olması.

### Sayılar (ρ_val; parantezde ρ_test, ikinci hedef)

| Harita | ρ_val | Δρ_val [GA] | ρ_test |
|---|---|---|---|
| H01 = A·X | 0.49 | −0.00 [−0.26, 0.26] | 0.54 |
| [0 ‖ A·X] (ego sıfırlanmış) | 0.49 | aynı (split farkı en çok 0.09 puan) | 0.54 |
| (i) = [X ‖ A·X] | 0.86 | +0.37 [+0.03, +0.80] | 0.79 |
| A·X, EPS ×10 / ÷10 | 0.49 / 0.49 | 6 ondalıkta değişmedi | 0.54 |
| (i), EPS ×10 / ÷10 | 0.86 / 0.86 | 6 ondalıkta değişmedi | 0.79 |
| A·X, izole hariç | 0.54 | +0.05 [−0.20, 0.30] | 0.59 |
| (i), izole hariç | 0.86 | +0.37 | 0.79 |
| [X/‖X‖ ‖ A·X/‖A·X‖] (blok-birim) | 0.50 | +0.01 [−0.51, 0.54] | 0.47 |
| A·X/‖A·X‖ (tek blok, satır-birim) | 0.49 | −0.00 | 0.52 |
| [αX ‖ A·X], α = 0.1 / 0.3 / **1** / 3 / 10 | 0.47 / 0.70 / **0.86** / 0.44 / 0.19 | — | 0.52 / 0.74 / 0.79 / 0.32 / 0.09 |
| [d_med·X ‖ A·X] | 0.54 | — | 0.43 |

**Sayaçlar** (`m6_tahlil.json: sayac_ozet`, `m6_graf_tablo.csv`):
- İzole düğüm yalnız 4 grafta var: amazon-computers 281, amazon-photo 115, citeseer 48, wikics 337.
- A·X'te sıfır satır 7 grafta var. Bunlar izolelerle neredeyse aynı; ek olarak chameleon-f 5, questions 1, squirrel-f 1.
- X'te sıfır satır 6 grafta var: chameleon-f 94, squirrel-f 113, roman-empire 62, citeseer 15, questions 13, wikics 1.
- **roman-empire'da izole düğüm ve A·X sıfır satırı yok.** Hakemin örneği (H01 −25.3, (i) +6.2) sıfır satırla
  açıklanamaz.
- EPS kırpmasının devreye girebildiği tekrar: 10500 tekrarın 3564'ü, 8 grafta. Kırpma gerçekten devrede: EPS ×10/÷10
  bazı split değerlerini A·X'te en çok 0.91 / 2.07 puan, (i)'de en çok 0.16 / 0.22 puan değiştiriyor. Graf düzeyi ρ ise
  değişmiyor.
- Kernel satırı hakkında küçük bir düzeltme: sıfır satırlı bir düğümün çekirdek satırı "neredeyse sıfır" değil, sabit
  EPS/(2π) ≈ 1.6·10⁻⁹ değeridir (`_arccos_kernel`'de N → EPS, G = 0).

**Mekanizma ölçümleri:**
- **Norm payı doğru ölçüt değil (türetim).** Arc-cos çekirdeği K(af, bg) = ab·K(f, g) eşitliğini sağlar. Bu yüzden tek
  bloklu bir haritada satır ölçeği argmax'a yalnız eğitim etiketlerinin ağırlığı olarak girer (§2). Sayısal karşılığı:
  A·X/‖A·X‖ ile A·X'in ρ'su aynı (0.49). Ego bloğu kararı norm payıyla değil, açı ve spektrum üzerinden etkiler.
  w_A medyanı (0.96) bu nedenle yanıltıcı bir özet.
- **Ego payı graflar arasında çok değişken.** w_A'nın %10'luk yüzdeliği 0.23 (questions) ile 0.95 (amazon) arasında
  (`m6_graf_tablo.csv: wA_p10`). Farkın büyük olduğu graflarda ego bloğu küçük değil. Medyan düğümdeki ego payı:
  roman-empire %15, cornell %25, texas %24, citeseer %31. Ego payının gerçekten küçük olduğu graflar amazon-computers ve
  amazon-photo (%0.2) ile wikics (%0.7).
- **Spektral kaldırma.** Split 0'ın ilk 5 tekrarında K_tt'nin log10 koşul sayısına bakıldı (`m6_kosul_ozet.json`):

  | Harita | medyan log10 koşul | sayısal tekil graf (> 15) |
  |---|---|---|
  | A·X | 19.0 | 11/19 (WebKB ×3, actor, amazon ×2, chameleon-f, minesweeper, questions, tolokers, wikics) |
  | [X‖A·X] | 6.4 | 1/19 (minesweeper) |
  | blok-birim | 4.7 | 1/19 |

  Normun %0.2'sini taşıyan bir ego bloğu (amazon) bile koşul sayısını 22'den 6.5'e indiriyor. (i)−H01 farkının medyanı
  tekil-çekirdekli 11 grafta 14.7 puan, diğer 8 grafta 5.5 puan. Ancak fark anlamlı değil (Mann-Whitney p = 0.31;
  ρ(Δlog koşul, fark) = 0.41). Mekanizma var, ama farkın büyüklüğünü tek başına açıklamıyor. Örneğin roman-empire'ın
  çekirdeği tekil değil (10.8) ve en büyük fark (31.4 puan) orada.
- **Tahmin uyuşmazlığı.** Ego eklenince val tahminlerinin medyan %27'si değişiyor (en çok %65, roman-empire). Açısal
  yayılım (çiftler arası medyan 1−cos) ego eklenince medyan 1.07 katına çıkıyor (en çok 1.41). Bu oran ile fark
  arasında ρ = 0.43.

### Hüküm (beklenti-ihlali §4(5) üç koşulu)
- **(a) Mekanizma devrede: EVET.** Ego sıfırlanınca sonuç tam olarak H01'e dönüyor. Ego bloğu tahminlerin %27'sini
  değiştiriyor. EPS kırpması da devrede: split değerlerini oynatıyor.
- **(b) Yapaylık adayları elenince etki sürüyor: EVET.** EPS ×10/÷10 sonrası (i) 0.86, H01 0.49. İzole düğümler
  çıkarılınca (i) 0.86, H01 0.54; fark +0.32 kalıyor. "Sıfır satır, EPS, pinv kararsızlığı" hipotezi (i)–H01 farkını
  açıklamıyor.
- **(c) Neden: KISMEN.** Küçük bir bloğun neden etkili olabildiği gösterildi: tek blokta norm argmax'a girmez, ego
  bloğu açıyı ve K(A·X)'in spektrumunu değiştirir. Açıklanamayan kısım: etki ego/komşu ölçek oranına keskin biçimde
  duyarlı. α-eğrisi 0.49 → 0.47 → 0.70 → **0.86** → 0.44 → 0.19; blokları ayrı ayrı birim norma getirmek ρ'yu 0.50'ye
  indiriyor. Tepenin neden tam ham ölçekte (α = 1) olduğuna dair bir türetim yok.
- **Sonuç: yapaylık değil, ama tam bir mekanizma da değil.** Veri yolu hatası hipotezleri ölçümle düştü. (i)'nin 0.86'sı
  ise blok ölçeğinin dar bir tepesinde. α taraması aynı 19 grafta post-hoc yapıldığı için (i) seçim sonucu değil. Yine
  de dar tepe kırılganlık işareti ve kazananın laneti riskini artırıyor.
- **Makale ve G1 için öneri:**
  - (i) "parametresiz" diye değil, "ham toplamın kendi ölçeğinde (α = 1)" diye tanımlanmalı.
  - α-eğrisi ve blok-birim satırı Aile-K tablosuna girmeli.
  - G1 ön-kaydı: birincil test α = 1 sabit; α ∈ {0.3, 3} ve blok-birim ikincil, ön-kayıtlı.
  - Hakemin "bu denetimden önce G1 yazılmamalı" koşulu karşılandı. Sonuç G1 tasarımını yukarıdaki biçimde değiştiriyor.

## 2. M5: {D⁻¹ var/yok} × {ego var/yok} 2×2 ayrıştırması

### Yöntem
Dört hücre (H01, (ii), (i), H02) kilitli öngörücü CSV'lerinden alındı. Hepsi aynı alt örnekleri ve aynı acc_X'i
kullanıyor. GA'lar karar.py ile aynı bootstrap matrisinden (B = 5000) yüzdelik olarak hesaplandı. p_boot ham (seçim
düzeltmesiz) ve betimsel. Değerler `ablasyon.csv` ile 4/4 eşleşti.

### Sayılar (`m5_2x2.json`)
ρ_val: H01 0.49, (ii) 0.50, (i) 0.86, H02 0.62. ρ_test: 0.54 / 0.53 / 0.79 / 0.57.

| Etki | val [GA], p | test [GA], p |
|---|---|---|
| D⁻¹, egosuz (ii − H01) | +0.01 [−0.33, +0.39], 0.95 | −0.01 [−0.36, +0.33], 0.96 |
| D⁻¹, egolu (H02 − i) | −0.24 [−0.58, +0.06], 0.12 | −0.23 [−0.57, +0.06], 0.12 |
| ego, ham toplam (i − H01) | **+0.38 [+0.02, +0.85], 0.037** | +0.25 [−0.15, +0.74], 0.23 |
| ego, D⁻¹ altında (H02 − ii) | +0.12 [−0.25, +0.57], 0.59 | +0.04 [−0.40, +0.49], 0.86 |
| ana etki D⁻¹ | −0.12 [−0.44, +0.20], 0.45 | −0.12 [−0.42, +0.16], 0.40 |
| ana etki ego | +0.25 [−0.08, +0.70], 0.17 | +0.15 [−0.23, +0.59], 0.48 |
| **etkileşim** (H02 − i) − (ii − H01) | **−0.25 [−0.55, −0.004], 0.047** | −0.21 [−0.53, +0.08], 0.14 |

### Türetim ve gözlemle kıyas
- Arc-cos (1. derece) çekirdek pozitif homojendir: K(af, bg) = ab·K(f, g), a, b > 0. Açı θ ölçekten bağımsızdır;
  G ve N = ‖f‖‖g‖ ab ile ölçeklenir. Tek bloklu bir haritada φ_v = c_v·a_v, C = diag(c) ve K′ = CKC olur. K_TT
  tersinirse val düğümü t için:
  p_t = c_t·k_tT·C·(C K_TT C)⁻¹·Y = c_t·k_tT·K_TT⁻¹·(C⁻¹Y).
  c_t > 0 argmax'ı değiştirmez. D⁻¹ için c = 1/d, dolayısıyla **(ii), A·X çekirdeğinde eğitim etiketlerini d_i ile
  ağırlıklayan KR'dir.** Satır ölçekleme açıyı değiştirmez; yalnız etiket ağırlığını değiştirir.
- **Sayısal özdeşlik doğrulandı.** "A·X + d-ağırlıklı etiket" ile (ii) arasında ρ aynı (0.50), graf düzeyi sıra
  korelasyonu 1.00, tahmin uyuşmazlığı medyan %0.8. En büyük farklar (2.0 puan; citeseer'de uyuşmazlık %10) izole
  düğümlerde ortaya çıkıyor: orada c = 0, C tekil oluyor ve pinv özdeşliği bozuluyor.
- **Ama "(ii) ≈ H01" ρ düzeyinde türetimden çıkmaz.** Etiketleri dereceyle ağırlıklamak küçük bir değişiklik değil.
  (ii) ile H01 arasında graf başına fark en çok 22.0 puan (wikics: −20.8'e karşı +1.1; amazon-computers: −5.4'e karşı +15.5), val tahmin uyuşmazlığı
  medyan %28, iki öngörücü arasında ρ = 0.57. Türetimin öngördüğü şey "çekirdek geometrisi aynı" olmasıdır. ρ'ların
  0.50 ile 0.49 çıkması ise bir gözlemdir. Hakemin "(ii) ≈ H01 analitik olarak beklenir" cümlesi buna göre
  daraltılmalı.
- **Birleştirilmiş haritada D⁻¹ açıyı değiştirir.** [X ‖ D⁻¹A·X] = D⁻¹·[d·X ‖ A·X] yazılabilir. Dolayısıyla H02, ego
  ağırlığı dereceyle orantılı olan bir haritadır ([d·X ‖ A·X], d-ağırlıklı etiketle). Sayısal doğrulama: ρ aynı (0.62),
  graf başına fark en çok 0.45 puan, uyuşmazlık medyan %0.002. Bu ağırlık her düğümde farklı olduğu için açıları
  değiştirir; ana etki ancak birleştirmede ortaya çıkar. Etkileşimin varlığı nitel olarak öngörülür, yönü öngörülmez.

### Hüküm
Hakemin okuması doğru. Merdiven bir etkileşimdir (val −0.25 [−0.55, −0.004]; testte GA 0'ı içeriyor) ve "artış
birleştirmeden geliyor" cümlesi eksik. Ego etkisi yalnız ham toplamda belirgin (+0.38); D⁻¹ altında +0.12 ve GA 0'ı
içeriyor.

Önerilen metin: "D⁻¹ tek bloklu haritada çekirdek geometrisini değiştirmez, yalnız eğitim etiketlerini dereceyle
ağırlıklar (türetim ve sayısal özdeşlik). Birleştirilmiş haritada ise derece-orantılı bir ego ağırlığına denktir ve
açıları değiştirir."

T5'teki (ii) satırının "Neden" hücresi bu cümleyle değiştirilmeli. Bütün p'ler ham ve post-hoc.

## 3. M3: protokol-içi plasebo (gürültü tabanı)

### Yöntem
GPU kullanılmadı. Mevcut random20 koşumlarının split düzeyi tabloları (`hata-analizi/delta_split.csv`,
`olculer_train.csv`) alt kümelere bölündü. Her alt küme için şunlar yeniden hesaplandı:
- hedef Δ*_val; m*(S) val ile yeniden seçildi (H05 ile aynı kural). Planetoid'de m* hiçbir çekilişte değişmedi;
  sabit-m* sonucu özdeş.
- train ölçüleri NaN-dışı ortalamayla; tam ölçüler sabit tutuldu.

Δρ = ρ(B) − ρ(A), 20 ölçü için. Doğrulama: tam S_g ile hesaplanan ρ'lar `h05_sonuc.json`'daki rho_K35 değerleriyle
< 1e-9 farkla eşleşti.

Üç plasebo:
- **P-a (birincil, H05-eşi):** H05'te olduğu gibi yalnız Planetoid'in 3 grafı değişir. Her graf {3 split} ile {kalan 2}
  karşılaştırılır; 10³ = 1000 kombinasyonun tamamı.
- **P-b:** 19 grafın hepsi bağımsız 60/40 bölüntü; 2000 çekiliş.
- **P-c:** Planetoid'de iki bağımsız split-bootstrap örneği; 2000 çekiliş.

### Sayılar (`m3_plasebo.json`)
H05'in gözlenen değerleri: 20 ölçünün 8'inde |Δρ| ≥ 0.10, en büyük |Δρ| 0.22, medyan |Δρ| 0.096; H02–rakip farkındaki
değişim −0.072; (i) için −0.033; rakip ρ değişimi −0.034.

| Plasebo | ≥ 0.10 sayısı: medyan / %95 / P(≥ 8) | en büyük \|Δρ\|: medyan / %95 / P(≥ 0.22) | medyan \|Δρ\|: %95 / P(≥ 0.096) | H02 farkındaki değişim: %95 \|·\| / P(\|·\| ≥ 0.072) | kendi %95'ini aşan ölçü |
|---|---|---|---|---|---|
| **P-a** (muhafazakâr) | 1 / 7 / **0.039** | 0.11 / 0.19 / **0.007** | 0.048 / **0.000** | 0.089 / **0.097** | 13/20 |
| P-c (hafif liberal) | 0 / 4 / 0.005 | 0.07 / 0.14 / 0.000 | 0.033 / 0.000 | 0.051 / 0.018 | 15/20 |
| P-b (19 graf birden; H05'le kıyaslanamaz) | 8 / 15 / 0.53 | 0.21 / 0.35 / 0.44 | 0.18 / 0.38 | 0.38 / 0.73 | 2/20 |

Diğer sayılar:
- P-a'da (i) farkındaki değişim için P(|·| ≥ 0.033) = 0.38.
- P-a'da çekiliş-ölçü hücrelerinin %14'ünde pubmed düşüyor (n = 18). Nedeni: train-altgrafı bazı split'lerde kenarsız
  (B5). Yalnız n = 19 hücrelerle de P(≥ 8) = 0.039.

### Hüküm
- **Ölçü ρ'larının oynaması split örnekleme gürültüsünün üstünde.** Muhafazakâr P-a altında bile "8/20 ≥ 0.10"
  p ≈ 0.04, en büyük oynama (0.22) p ≈ 0.007, medyan oynama (0.096) p < 0.001. Hakemin (a) ve (b) itirazları (maksimum
  seçimi; sıfır dağılımının olmaması) sayıyla karşılandı. Protokolün ölçü sıralamasını oynattığı bulgusu ayakta.
- **H02'nin rakibe farkındaki düşüş (0.13 → 0.06) gürültü tabanından ayırt edilemiyor:** P-a'da p ≈ 0.10, liberal P-c'de
  0.018. (i)'deki düşüş tamamen gürültü içinde (p ≈ 0.38). Hakemin (c) maddesi haklı. Asıl ilgilenilen nicelik ılımlı
  ve belirsiz.
- **P-b'nin dersi:** 19 grafın bütün split'leri yeniden örneklenseydi 8/20 tipik olurdu (medyan 8). n = 19'da Spearman
  sıralamaları split gürültüsüne çok duyarlı. M1'i destekleyen genel bir sınırlılık bu.
- **Önerilen metin:** "Planetoid şema değişikliği ölçü ρ'larını aynı şemadaki split örneklemesinin ürettiğinden fazla
  oynattı (≥ 0.10 olan ölçü sayısı 8/20; plasebo %95'i 7, p ≈ 0.04). Ancak en iyi adayın rakibe farkındaki değişim
  (−0.07) gürültü tabanının içinde (p ≈ 0.10)."
- **Sınırlılık:** P-a 3 ve 2 split'lik alt kümeler kullanıyor. Fark varyansı σ²(1/3 + 1/2) = 0.83σ², H05'in 5'e 5
  karşılaştırmasında 0.40σ²; yani taban yaklaşık 2 kat yüksek ve test muhafazakâr. P-c ise ≈ 0.32σ² ile hafif liberal.
  İki plasebo da bölünmelerin mevcut 5 tohumunu yeniden kullanıyor; hakemin önerdiği yeni tohumlu koşum (≈ 1.5 GPU sa)
  yapılmadı. Plasebo yalnız split gürültüsünü modelliyor. H05'teki sistematik hedef küçülmesi (cora −13.5) ayrı bir
  bulgu olarak kalıyor.

## 4. M1: saptanabilir en küçük etki (MDE) ve "rakipten kötü değil" (TOST benzeri)

### Yöntem
- **Benzetim:** `k5_guc_abl_i.py` kurgusu kullanıldı. Gauss kopulası, r = 2 sin(πρ/6), n = 19, Spearman üzerinde
  Williams T2, "doğru yönde anlamlı" sayılır. ρ_zy = 0.491 (gözlenen rakip). Δρ ızgarası 0–0.50, R = 4000 tekrar/nokta.
  α çift yönlü 0.05 ve Holm m = 4 (aday ilk sırada, 0.0125).
- **Bağ duyarlılığı:** rakip vektörünün en küçük 9/19 değeri eşitlendi (gözlenen 9 sıfır).
- **Bootstrap-SE MDE:** (z₀.₉₇₅ + z₀.₈₀)·SE_boot = 2.80·SE; Holm için 3.34·SE.
- **TOST benzeri:** karar.py ile aynı bootstrap matrisi kullanıldı; %90 GA = [q05, q95]. Üstün-olmama koşulu q05 > −δ,
  eşdeğerlik koşulu ayrıca q95 < δ. GA'lar `karar_H0x.json` ile eşleşti.

### Sayılar (`m1_mde.json`, `m1_guc_izgara.csv`)

| r_xz senaryosu | MDE80, α = 0.05 (bağsız / 9 bağ) | MDE80, Holm m = 4 | gereken ρ_xy (α = 0.05) |
|---|---|---|---|
| 0.155 (H02 gözlenen) | **ulaşılamıyor**: Δ = 0.425'te güç 0.77 (9 bağ: 0.78); Δ ≥ 0.45 geçerli korelasyon matrisi değil | ulaşılamıyor (0.53 / 0.57) | ≥ 0.92 |
| 0.5 | 0.40 / 0.40 | 0.44 | ≈ 0.89 |
| 0.548 ((i) gözlenen) | 0.40 / 0.39 | 0.43 | ≈ 0.89 |
| 0.8 | 0.31 / 0.31 | 0.34 | ≈ 0.80 |
| 0.834 (H01 gözlenen) | 0.29 / 0.29 | 0.32 | ≈ 0.78 |

Bootstrap-SE MDE (α = 0.05 / Holm), val: H01 0.36 / 0.43, H02 0.68 / 0.81, H03 0.73 / 0.88, H04 0.79 / 0.95,
(i) 0.56 / 0.66, (ii) 0.56 / 0.66. Bu yaklaşım SE'yi gözlenen etki noktasında sabit kabul ettiği için ρ_xy → 1'e
yaklaşırken MDE'yi abartıyor; benzetimdeki sayılar daha uygun. Kopulada bağların etkisi küçük (±0.01).

**TOST benzeri (Δρ, %90 GA):**

| Kart | val Δρ [q05, q95] | δ = 0.1 / 0.2 üstün-olmama | üstün-olmama için gereken marj | test [q05, q95] | test δ = 0.2 |
|---|---|---|---|---|---|
| H01 | −0.00 [−0.22, +0.21] | hayır / hayır | 0.22 | +0.09 [−0.14, +0.34] | evet |
| H02 | +0.13 [−0.25, +0.55] | hayır / hayır | 0.25 | +0.12 [−0.24, +0.50] | hayır |
| H03 | −0.07 [−0.51, +0.35] | hayır / hayır | 0.51 | −0.07 [−0.55, +0.42] | hayır |
| H04 | −0.34 [−0.78, +0.15] | hayır / hayır | 0.78 | −0.26 [−0.73, +0.24] | hayır |

δ ≤ 0.2'de hiçbir kart, ne val'de ne testte eşdeğer çıkmıyor. Karşılaştırma için (i): q05 = +0.08 (val), +0.04 (test).

### Hüküm
- n = 19'da %80 güçle saptanabilecek en küçük fark, rakiple korelasyona göre **0.29–0.40**. H02 gibi rakiple ilişkisi
  zayıf bir aday için (r_xz = 0.16) fark en az 0.43 olmalı ve ρ_xy ≥ 0.92 gerekiyor. Pratikte bu, 19 grafta
  ulaşılamayacak bir düzey.
- Holm altında MDE 0.32–0.44. Gözlenen H02 farkı (0.13) MDE'nin üçte biri kadar.
- **"Kartlar rakipten kötü değil" desteklenmiyor.** Val'de δ = 0.2 marjında bile hiçbir kart üstün-olmama göstermiyor.
  Gereken marjlar 0.22 (H01), 0.25 (H02), 0.51 (H03) ve 0.78 (H04). Testte yalnız H01 δ = 0.2'de geçiyor; H01 rakibin
  sürekli sürümü (r_xz = 0.83).
- Önerilen metin (M1-2, M2): "n = 19'da %80 güçle ayırt edilebilecek en küçük fark Δρ ≈ 0.3–0.4'tür (rakiple korelasyona
  bağlı). Kartların gözlenen farkları (−0.34 ile +0.13) bu düzeyin altındadır. Veri, kartların rakipten ne iyi ne kötü
  olduğunu söylemeye yetmez: 0.2'lik marjla üstün-olmama bile gösterilemiyor."
- Gözlenen güç (0.08) metinden çıkarılmalı. 400–600 graf sayısı yalnız planlama amacıyla verilmeli.

## 5. B2: simetrikleştirme ve Luan resmî kodu

### Yöntem
- Ham (standardize edilmemiş) PyG edge_index sayıldı.
- Luan resmî kodunun komşuluk kurulum satırları okundu: `utils/util_funcs.py`, `full_load_data_large` ve `load_data`.
  Hem `main` dalında hem commit `399b09a`'da (2026-10-20) satırlar aynı.
- Bu satırlar networkx 3.6.1 ile, yereldeki ham dosyalar üzerinde aynen öykünüldü. Kaynak dosyalar: WebKB/film için
  `out1_graph_edges.txt`, Planetoid için `ind.<ad>.graph`.

### Sayılar (`b2_simetri.csv`, `b2_luan_karsilastirma.csv`)
- **Bizim boru hattımız:** simetri `veri_yukle.standardize`'dan geliyor (`remove_self_loops` + `to_undirected`).
  `adj_scipy` kendisi simetrikleştirmiyor; zaten simetrik olan edge_index'ten A[dst, src] = 1 kuruyor.
- **Ham kaynakta yönlü olan graflar (karşılıklılık < 1):** simetrikleştirmenin eklediği yönlü girdiler son komşuluğun
  yaklaşık %44–47'si.

  | Graf | karşılıklılık | eklenen yönlü girdi |
  |---|---|---|
  | texas | 0.19 | +249 (%44.6) |
  | cornell | 0.12 | +259 (%46.8) |
  | wisconsin | 0.20 | +401 (%44.6) |
  | actor | 0.22 | +23 392 (%43.9) |

- chameleon-filtered ve squirrel-filtered her çifti tek yönde saklıyor (karşılıklılık 0, +%50). Bu Platonov npz biçimi;
  Platonov kodu da grafı iki yönlü yapıyor, yani bir sapma değil.
- Kalan 13 grafın ham hâli zaten simetrik.
- **Çıkarılan öz-döngüler (ham PyG):** texas 16, cornell 3, wisconsin 16, actor 93, wikics 520.
- **Luan kodu simetrikleştiriyor.** WebKB/film dalında `G = nx.DiGraph().to_undirected()` bir yönsüz `nx.Graph`
  üretiyor ve `G.add_edge` kenarları iki yönlü ekliyor. Planetoid'de `nx.from_dict_of_lists` de yönsüz.
  `sage_data=False` dalında `sp.eye` eklenmiyor ve normalizasyon yok. Öykünmede A_Luan 7/7 grafta simetrik ve düğüm
  sayıları aynı.
- **Luan ile fark yalnız öz-döngülerde.** Köşegen dışı girdiler 7 ortak grafın hepsinde bizimkiyle birebir aynı (fark
  0 girdi). Luan ham dosyadaki öz-döngüleri koruyor, biz çıkarıyoruz:

  | Graf | Luan'daki öz-döngü | düğümlerin payı |
  |---|---|---|
  | citeseer | 124 | %3.7 |
  | actor | 93 | %1.2 |
  | texas | 16 | %8.7 |
  | wisconsin | 16 | %6.4 |
  | cornell | 3 | %1.6 |
  | pubmed | 3 | — |
  | cora | 0 | — |

  Bu düğümlerde Luan'ın A·X satırı x_v'yi de içeriyor.

### Hüküm
- **Hakemin B2-4 notundaki "resmî kod simetrikleştirmiyor" tespiti kodla desteklenmiyor.** Resmî kod (399b09a) grafı
  `nx.Graph` olarak kurduğu için simetrik.
- Bizim sapmamız simetrikleştirme değil. Sapma, ham dosyadaki öz-döngülerin çıkarılması; 7 ortak grafın 6'sını
  etkiliyor (citeseer 124, actor 93, texas 16, wisconsin 16, cornell 3, pubmed 3).
- Önerilen yontem.tex:34 cümlesi: "Komşuluk, Luan vd.'nin resmî kodunda olduğu gibi simetrik ve normalize edilmemiştir;
  ondan farklı olarak ham dosyalardaki öz-döngüler çıkarılmıştır (citeseer 124, actor 93, texas 16, wisconsin 16,
  cornell 3, pubmed 3 düğüm)."
- Öz-döngü farkının h_KR/h_GNB değerlerine etkisi burada ölçülmedi (görev yalnız sayısal tespitti). B2-1'deki Luan
  Tablo 1 kıyası yapılırken bu fark akılda tutulmalı.

---

## 6. Tahlilcinin kırmızı bayrakları ve sınırlılıklar
1. Bütün analizler post-hoc ve aynı 19 grafta yapıldı. Hiçbir p değeri karar için kullanılamaz. Özellikle M6'nın
   α-eğrisi, G1'e aday olacak bir ikinci keşif olarak değil, kırılganlık kanıtı olarak raporlanmalı.
2. M6 (c) koşulu yalnız kısmen sağlandı. (i)'nin "neden α = 1'de en yüksek" sorusu açık. Beklenti-ihlali §4 gereği
   (i) "bulgu" değil, "yapaylığı elenmiş, ölçeğe duyarlı keşif" olarak yazılmalı.
3. M3 plasebosu split gürültüsünü kapsıyor, model tohumu gürültüsünü değil. Yeni tohumlu GPU plasebosu bütçe nedeniyle
   yapılmadı.
4. M1 benzetimi Gauss kopulasına dayanıyor. Kuyruklar modellenmedi; bağlar yalnız rakipte modellendi.
5. B2'de hakemin okumasıyla bu tahlilin okuması çelişiyor. Kaynak satırlar yukarıda alıntılandı. Şef ya da
   atif-dogrulayici'nin aynı satırları bağımsız olarak doğrulaması önerilir.
