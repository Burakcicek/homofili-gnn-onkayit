# ANALİZ PLANI (ÖN-KAYIT) — 7.6 Homofili ölçüsü → GNN − ResNet farkı

*Ön-kayıt tarihi: 2026-10-19 (kesin saat = bu dosyanın mtime'ı). Yazan: hipotez-tasarimcisi (K4a).
Bu dosya H02–H06 kartlarından ÖNCE yazıldı ve H01'in (2026-10-15) referans verdiği bütün tanımları içerir.
Değişiklik yalnız `ANALIZ-PLANI-v2.md` ile yapılır (§12); bu dosya sonradan düzenlenmez.*

**Bağlayıcılık.** F3 ailesindeki her kartın (H01–H04) TUT / ÖLDÜR / YETERSİZ / İNCELE kararı yalnız bu plandaki
tanımlarla, tek bir betikle (`varyantlar/_analiz/karar.py`, §8-4) üretilir. Kart metni ile bu plan çelişirse
**bu plan geçerlidir** (H01 kartı "Bağlayıcı analiz: ANALIZ-PLANI.md" der). Çelişkiler §2.4'te tek tek çözülmüştür.

---

## §0. Görülmüş / görülmemiş beyanı (M1)

| Görüldü (K3 / K3.5) | Görülmedi (bu plan yazılırken) |
|---|---|
| 315 koşumun val ve test skorları; graf başına Δ\*_val ve Δ\*_test (`sonuclar/hata-analizi/delta_graf.csv`) | H01–H04 öngörücülerinin Δ ile **herhangi bir** korelasyonu (hiç hesaplanmadı) |
| 10 rakip ölçü × 2 mod × 12 hedefin bütün korelasyonları, bootstrap GA'ları, kısmi korelasyonlar, LOO-izotonik hatalar | H02 ve H04 değerlerinin kendisi (henüz hesaplanmadı) |
| Düğüm düzeyi yerel-homofili kovaları (tüm etiketlerle, yalnız teşhis) | H03 çarpımının değerleri (bileşenler CSV'de var; çarpım hesaplanmadı) |

**Dürüstlük notu (makaleye girer).** H02–H04 hipotezleri, hedef değişkeni görülmüş aynı 19 graftan (K3.5 hata
analizi) türetildi. Bağımsız graf kümesi yok. Bu nedenle: (i) her kartın formülü **serbest parametresiz** sabitlenir
(ayar yok); (ii) her kart tek formül, tek yön; (iii) aile-dışarıda-bırak ve split-düzeyi duyarlılık (§7) zorunlu;
(iv) Δ\*_test K3'te replikasyon gereği görüldüğünden K5'teki test hesabı "kör kilitli test" değil, "ikinci hedef"tir
ve makalede böyle beyan edilir (D1).

---

## §1. Analiz birimi ve kapsam

- **Birim:** graf (n = 19). Korelasyonlar graflar arası hesaplanır. Split'ler graf içinde ortalanır.
- **Graflar ve aileler** (`scripts/hata_analizi.py: AILE`, sabit): platonov-yeni {roman-empire, amazon-ratings,
  minesweeper, tolokers, questions}; platonov-filtered {chameleon-filtered, squirrel-filtered}; planetoid {cora,
  citeseer, pubmed}; webkb {texas, cornell, wisconsin}; actor {actor}; amazon-copurchase {amazon-computers,
  amazon-photo}; coauthor {coauthor-cs, coauthor-physics}; wikics {wikics}. **8 aile.**
- **Koşumlar:** `runs/` içinde kuyruk `k3-baseline-v4`, aşama 3, rc = 0, katman taraması olmayan **315** koşum
  (19 graf × {ResNet, GCN, SAGE}). Katmanlar sabit: ResNet L=3, SAGE L=5, GCN L=1 (minesweeper L=2).
- **Split kümesi S_g:** roman-empire ve minesweeper için {0,…,9}; diğer 17 graf için {0,…,4}.
- **Yeni GNN koşumu yok.** F3 kartları GNN eğitim koduna dokunmaz; hedef değişken mevcut 315 koşumdur.
  Yeni GNN koşumu yalnız F4 protokol kartlarında (H05, H06) ve yalnız onaydan sonra (§9).

---

## §2. Hedef değişken

### §2.1 Tanımlar (puan cinsinden; accuracy % ya da ROC AUC %)
- Split-eşli fark: Δ_m(g, s) = skor(m, g, s) − skor(ResNet, g, s), m ∈ {GCN, SAGE}, aynı split, aynı küme (val ya da test).
- **GNN seçimi (yalnız val):** m\*(g) = argmax_{m∈{GCN,SAGE}} ort_{s∈S_g} val(m, g, s). K3.5'te sabitlendi
  (`ozet.json: gnn_secim`: **16 SAGE, 3 GCN** = amazon-computers, chameleon-filtered, squirrel-filtered; hata-analizi
  metnindeki "15/19" ifadesi ozet.json ile çelişiyor, **ozet.json esastır**). Bu seçim F3 boyunca **dondurulmuştur**.
- **Δ\*_val(g)** = ort_{s∈S_g} [val(m\*, g, s) − val(ResNet, g, s)] → `delta_graf.csv` sütunu `d_best_val`.
- **Δ\*_test(g)** = aynı, test üzerinde → sütun `d_best_test`.

### §2.2 Birincil ve ikincil hedefler
| Kod | Hedef | Sütun | Kullanım |
|---|---|---|---|
| **P** | **Δ\*_val** | `d_best_val` | **K4'teki bütün kararlar (F3)** |
| P-test | Δ\*_test | `d_best_test` | **Yalnız K5, bir kez** (§11) |
| S1 | Δ_GCN,val | `d_gcn_val` | ikincil, betimsel |
| S2 | Δ_SAGE,val | `d_sage_val` | ikincil, betimsel |
| S3 | Δ\*norm,val = Δ\*/(100 − ResNet) (split başına, sonra ortalama) | `dn_best_val` | ikincil, betimsel (metrik karışımı) |

İkincil hedefler hiçbir kartın kararını değiştirmez; hiçbir kart birincil hedefi sonradan S1–S3'e çeviremez
(HM-7 "hedef avcılığı" yasağı). Bir ölçünün yalnız S1–S3'te iyi olması "ikincil bulgu" olarak raporlanır.

### §2.3 Neden val?
Deney sözleşmesi M4 (validation'da seç) ve şef talimatı (test yalnız K5'te bir kez). K3.5'te graf düzeyinde
Spearman(Δ\*_val, Δ\*_test) = 0.954, Pearson 0.990 → val iyi vekil. Bilinen küçük yanlılık: m\* val ile seçildiği
için Δ\*_val hafif iyimserdir (iki modelin maksimumu); bütün ölçüler aynı hedefi paylaştığı için karşılaştırmayı
etkilemez.

### §2.4 H01 kartıyla çelişkilerin çözümü (H01 metni değiştirilmedi)
1. **H01 "Δ\* … test üzerinde" diyor.** H01 aynı satırda tanımı "ANALIZ-PLANI §2"ye bağlıyor. Karar: H01'in K4
   kararı **Δ\*_val** üzerinde verilir; H01'in test iddiası K5'te §11'deki tek test hesabıyla karşılanır.
2. **H01 uygulama notu "graf düzeyi = 10 split ortalaması" diyor.** K3.5'teki bütün rakip train-modu değerleri
   (en iyi rakip train h_KR ρ_val = 0.491 dahil) **S_g üzerinden** (koşulan split'ler) ortalandı. Karşılaştırmanın
   adil olması için iki taraf aynı kuralı kullanır: **birincil = S_g ortalaması** (§3.2). 10-split ortalaması
   duyarlılık §7-d olarak raporlanır. Bu karar H01 değerleri görülmeden verildi.
3. **H01 "en iyi rakip"i adlandırmıyor.** §4'te sabitlendi (train h_KR).

---

## §3. Öngörücü kuralları

### §3.1 Sızıntı yasağı (bağlayıcı)
Split s için hesaplanan bir öngörücü P_s(g) **yalnız şunları** okuyabilir:
- tüm düğümlerin öznitelikleri X ve graf yapısı A (transdüktif, etiketsiz bilgi; `veri_yukle.load_graph` standardı:
  öz-döngüsüz, yönsüz);
- **yalnız `train_mask[:, s]` düğümlerinin etiketleri**;
- veri seti meta bilgisi: sınıf sayısı C, metrik türü (accuracy / ROC AUC).

**Okuyamaz:** val ya da test etiketleri (val de yasak, çünkü K4 hedefi val'dir); `runs/` altındaki her şey
(`metrics.json`, `preds.npz`, `progress.json`); ResNet/GCN/SAGE skorları (ResNet skoru Δ'nın içinde eksi işaretle
yer aldığı için mekanik korelasyon üretir); `sonuclar/hata-analizi/*` hedef tabloları.
Kod denetimi ve permütasyon testi §8'de.

### §3.2 Graf düzeyine indirgeme
P(g) = ort { P_s(g) : s ∈ S_g, P_s(g) sonlu }. Bütün split'lerde NaN ise graf o ölçü için eksiktir.
Ayıklama yok: dejenere değerler (B5: Planetoid'de train-train kenarı ≈ 0) **birincil analizde kalır**; etkisi
§7'deki aile-dışarıda-bırak ile görünür kılınır. Sonradan graf çıkarmak yasaktır.

### §3.3 Yön ön-kaydı
Her F3 kartı yönünü kartta yazar (H01–H04 hepsi **artan**: büyük değer → büyük GNN kazancı). İşaret ters çıkarsa
ρ negatif kalır (mutlak değer alınmaz) ve kart Δρ ≤ 0 nedeniyle ölür.

### §3.4 Metrik karışımı (HM-7 kararı)
Birincil hedef, 16 accuracy + 3 ROC AUC grafını aynı puan ölçeğinde karıştıran Δ\*'dır (literatur-cipa §4
ön-kaydı). Değiştirilmez. Yalnız-accuracy altkümesi (16 graf) ve S3 (Δnorm) §7'de duyarlılık olarak raporlanır.

---

## §4. Rakip kümesi ve "en iyi rakip"

- **Rakip kümesi R (20 ölçü):** {h_edge, h_node, h_class, h_adj, LI_edge, LI_node, h_unb, h_agg, h_KR, h_GNB} ×
  {tam, train}. Değerler `sonuclar/olculer_tam.csv`, `sonuclar/olculer_train.csv` (K3, sha256 kilitli).
- **En iyi rakip (sabit, ön-kayıtlı):** **train-modu h_KR** (Luan vd. 2023 CPM, p-tabanlı skor), K3.5'te
  ρ(Δ\*_val) = 0.491 [−0.011, 0.825], ρ(Δ\*_test) = 0.450. R içinde val'de de testte de en yüksek ρ.
  Bütün F3 kartları **aynı** rakiple karşılaştırılır; rakip kimliği sonradan değiştirilmez.
- **Gerekçe:** train h_KR öngörücü kurallarına (§3.1) uyan ve R'de en yüksek ρ'lu ölçü; tam-mod ölçüler test
  etiketi içerir.
- **İkincil (yalnız raporlama):** tam-mod en iyisi h_GNB (ρ_val 0.385); ayrıca "her bootstrap örneğinde R'nin
  maksimumu"na karşı Δρ (çok muhafazakâr, keşif).

---

## §5. Birincil istatistik ve karşılaştırma ölçütü

Ortak girdi: x = yeni ölçü P(g), z = en iyi rakip P_R(g), y = Δ\*_val(g); ortak graf kümesi
G\* = {g : x, z, y sonlu}, **n_graf = |G\*|**. Bütün istatistikler G\* üzerinde, eşleştirilmiş hesaplanır.

### §5.1 Spearman ρ (birincil)
- `rho` = Spearman(x, y); `rho_rakip` = Spearman(z, y); `r_xz` = Spearman(x, z). Bağlar ortalama sıra ile.
- Pearson ve Kendall τ ikincil olarak raporlanır.

### §5.2 Graf-bootstrap (B = 5000)
- İndeks matrisi: `rng = numpy.random.default_rng(20261019)`; `idx = rng.integers(0, n_graf, size=(5000, n_graf))`
  (n_graf = 19 iken K3.5 ile **aynı** matris → K3.5 GA'ları birebir yeniden üretilir, §8-4).
- Her b için ρ_b(x,y), ρ_b(z,y) aynı yeniden örneklemde (eşleştirilmiş). Bir yeniden örneklemde x, z ya da y sabitse
  (ptp = 0) o b atlanır; atlanan sayı `boot_atlanan` olarak yazılır (> %1 ise rapor notu).
- %95 GA: yüzdelik (2.5, 97.5). `rho_ga_alt/ust`.

### §5.3 Karşılaştırma: Δρ
- **`delta_rho`** = ρ(x, y) − |ρ(z, y)| (H01'deki tanım). Rakip ρ'su pozitif olduğu için pratikte ρ(x,y) − ρ(z,y).
- **`delta_rho_ga_alt/ust`**: Δρ_b = ρ_b(x,y) − s·ρ_b(z,y), s = sign(ρ(z,y)) (tam örneklemde belirlenir, = +1);
  yüzdelik %95 GA.
- **`p_boot`** (çift yönlü) = min(1, 2 · min(#{Δρ_b ≤ 0}, #{Δρ_b ≥ 0}) / B_geçerli).
  `p_boot < 0.05` ⇔ %95 GA 0'ı dışlıyor.
- **`p_williams`** — bağımlı korelasyonlar için Williams T2 testi (Steiger 1980 önerisi), sıra korelasyonlarına
  uygulanır (yaklaşık; bootstrap sağlamlık eşidir), çift yönlü, sd = n_graf − 3:
  r12 = ρ(x,y), r13 = s·ρ(z,y), r23 = s·ρ(x,z), |R| = 1 − r12² − r13² − r23² + 2·r12·r13·r23, r̄ = (r12 + r13)/2,
  t = (r12 − r13) · sqrt( (n−1)(1+r23) / ( 2·((n−1)/(n−3))·|R| + r̄²·(1−r23)³ ) ).

### §5.4 LOO-izotonik hata (ikincil karşılaştırma ölçütü)
- Her g ∈ G\* için diğer n_graf − 1 grafta `IsotonicRegression(increasing=True, out_of_bounds="clip")` (x → y)
  uydurulur, g tahmin edilir (yön §3.3'ten; azalan yönlü bir kart olsaydı x negatiflenirdi). K3.5 `loo_isotonik` ile aynı.
- `loo_mae` (puan), `loo_mae_rakip` (aynı prosedür, z), `loo_mae_sabit` (diğer grafların ortalaması).
  K3.5 referansı (Δ\*_val): train h_KR 6.14, sabit 7.75.
- **Kullanım:** karar kuralına girmez (H01'in öldürme kuralı bunu içermez; bütün F3 kartları aynı kuralla karar
  alır). TUT alan kart için nitelik: `loo_mae < loo_mae_rakip` ise "kalibrasyon destekli TUT", değilse "yalnız
  sıralama TUT". Durma kuralında (§10) kullanılır.

### §5.5 LOGO karar doğruluğu (H01'in "LOGO karar doğruluğu")
`loo_karar`: kural "Δ\*_val > 0 ⇔ x > t"; t, dışarıda bırakılan graf hariç doğruluğu en yüksek yapan aday eşik
(K3.5 `loo_karar` ile aynı). Çıktı: doğru sayısı / n_graf; çoğunluk tabanı (Δ\*_val > 0 olan graf oranı)
yanında raporlanır. **Tam ayrım (n_graf / n_graf) İNCELE tetikler** (§6.3).

---

## §6. Çoklu karşılaştırma ve karar kuralı

### §6.1 Aileler
| Aile | İçerik | Düzeltme |
|---|---|---|
| F1 | K3 replikasyon kapısı | kendi kapısı (bitti) |
| F2 | K3.5 hata analizi (240 korelasyon) | yok — keşif; hiçbir iddiaya kanıt olmaz |
| **F3** | **Doğrulayıcı öngörücü kartları: yeni ölçü vs en iyi rakip (birincil hedef P).** Ön-kayıtlı liste: **H01, H02, H03, H04 → m = 4** | **Holm, α = 0.05**, iki test ayrı ayrı: Williams ve bootstrap |
| F4 | Protokol kartları (H05, H06): hedef/ölçü sıralamasının protokole duyarlılığı | düzeltme yok; betimsel "BULGU" (§9) |
| F5 | Ablasyonlar, ikincil hedefler (S1–S3), duyarlılıklar (§7), GNB keşif sürümleri | yok — betimsel |

### §6.2 Holm uygulaması
- p_1 ≤ … ≤ p_m sıralı; düzeltilmiş p_(i) = max_{j≤i} min(1, (m − j + 1)·p_(j)). Williams ve bootstrap için ayrı ayrı:
  **`p_williams_holm_F3`**, **`p_boot_holm_F3`**.
- **Ara kararlar:** henüz koşulmamış F3 kartlarının p'si **1** kabul edilir; m sabit = 4. (Yer tutucunun gerçek
  değerle değişmesi düzeltilmiş p'leri yalnız küçültebilir → ara TUT kararı geri alınmaz.)
- K4'te ÖLDÜR alan kart döngüden çıkar (M9; ebeveyn olamaz). K5'te bütün F3 p'leriyle son Holm yeniden hesaplanır
  ve raporlanır; ÖLDÜR'ün sonradan TUT'a dönmesi K4 döngüsünü etkilemez, makalede ayrıca belirtilir.
- **F3'e kart eklemek** (ör. birleşim kartı) yalnız `ANALIZ-PLANI-v2.md` ile, o kart koşulmadan önce; m artar ve
  önceki TUT'lar K5'te yeni m ile yeniden denetlenir.

### §6.3 Karar sırası (her F3 kartı için, `karar.py` uygular)
1. **Bütünlük:** §8-1 permütasyon testi ya da §8-2 kod denetimi başarısız → **İNCELE** (dur).
2. **`n_graf < 17`** → **YETERSİZ** (TUT verilmez; karar ertelenir).
3. **|rho| ≥ 0.80** ya da **`loo_karar` = n_graf** (tam ayrım) → **İNCELE**: sızıntı/aile karıştırıcısı soruşturması
   (`sonuclar/incele-H<NN>.md`; B6 teşhis şablonu: negatif-Δ grafları, aile, eşleştirilmiş t). Soruşturma sızıntı
   bulmazsa kart 4. adıma döner ve sonucu "İNCELE-sonrası" notu taşır.
4. **ÖLDÜR** ⇔ `delta_rho ≤ 0` **veya** `p_williams_holm_F3 ≥ 0.05` **veya** `p_boot_holm_F3 ≥ 0.05`.
5. Aksi hâlde **TUT**.

### §6.4 TUT nitelikleri (iddianın gücünü belirler, kararı değiştirmez)
- `aile_saglam` (§7-a), `split_saglam` (§7-c), `loo_mae_destek` (§5.4). Makalenin ana iddiası ("X, rakiplerden daha
  iyi öngörüyor") yalnız **TUT + aile_saglam + split_saglam** için kurulur; aksi hâlde "aile-bağımlı / kırılgan TUT".

### §6.5 Karar dosyası
`sonuclar/karar_H<NN>.json` alanları: `kart, hedef, n_graf, rho, rho_ga_alt, rho_ga_ust, rho_rakip, r_xz,
delta_rho, delta_rho_ga_alt, delta_rho_ga_ust, williams_t, p_williams, p_boot, boot_atlanan, p_williams_holm_F3,
p_boot_holm_F3, loo_mae, loo_mae_rakip, loo_mae_sabit, loo_karar, lofo (sözlük), lofo_min_delta_rho, aile_saglam,
split_rho_ort, split_saglam, permutasyon_ok, karar, sha256_ongorucu, sha256_hedef`.
Hedefte test sütunu bulunmaz (K4); K5 dosyası `karar_H<NN>_K5test.json`.

---

## §7. Duyarlılık analizleri (F5; ön-kayıtlı, hepsi raporlanır)

- **§7-a Aile-dışarıda-bırak (LOFO).** 8 ailenin her biri sırayla çıkarılır; ρ, ρ_rakip, Δρ (nokta) yeniden hesaplanır.
  Ek olarak adlandırılmış üç altküme (`ozet.json: alt_kumeler`): `webkb_haric` (16), `planetoid_haric` (16),
  `webkb+planetoid_haric` (13).
  **`aile_saglam` ⇔** Δρ > 0 bu üç altkümenin üçünde de **ve** 8 LOFO'nun en az 6'sında.
  Gerekçe: B6 (WebKB = negatif Δ'lı grafların hepsi), B5 (Planetoid'de train-modu ölçüler dejenere).
- **§7-b Aile-blok bootstrap.** 8 aile yeniden örneklenir (B = 5000, aynı seed), Δρ GA'sı. Yalnız raporlama.
- **§7-c Split-düzeyi (katı sızıntısız) analiz.** s = 0…4 için (19 grafın hepsinde var) ρ_s = Spearman_g(P_s(g),
  Δ\*_val(g, s)); `split_rho_ort` = ort_s ρ_s, aynısı rakip için. Gerekçe: graf ortalaması alınınca s′ split'inin
  train etiketleri s split'inin val düğümlerini içerebilir; split-düzeyi analizde öngörücü yalnız aynı split'in train
  etiketini görür. **`split_saglam` ⇔** ort_s Δρ_s > 0 ve 5 split'in en az 4'ünde Δρ_s > 0.
- **§7-d 10-split öngörücü ortalaması** (H01 uygulama notu sürümü; yalnız öngörücüde).
- **§7-e Yalnız-accuracy altkümesi** (16 graf; AUC grafları çıkar) ve **S3 (Δnorm\*)** hedefi.
- **§7-f Pearson ve Kendall τ** ile aynı karşılaştırma.
- **§7-g Protokol duyarlılığı** (yalnız H05/H06 koşulursa): F3 kartları H05/H06 hedef tablosunda yeniden hesaplanır.

---

## §8. Sızıntı ve bütünlük denetimi

- **§8-1 Permütasyon testi (zorunlu, her yeni öngörücü için).** roman-empire ve cora, split 0: train dışındaki
  (val ∪ test) düğümlerin etiketleri sabit seed'li (20261019) rastgele permütasyonla karıştırılır, öngörücü yeniden
  hesaplanır. Değer **bit-bit aynı** olmalı (float eşitliği). Değilse `permutasyon_ok = false` → İNCELE.
  Ek kontrol: train etiketleri permüte edilince değer **değişmeli** (öngörücünün etiket okuduğunun kanıtı; değişmiyorsa
  ölçü etiketsizdir ve kart mekanizması geçersizdir → İNCELE).
- **§8-2 Kod denetimi.** `varyantlar/H<NN>-*/` altındaki betik `runs/`, `metrics.json`, `preds.npz`, `delta_*.csv`,
  `test_mask`, `val_mask` dizgilerini içermemeli (Grep; `val_mask`/`test_mask` yalnız §8-1 permütasyon kodunda
  izinli). Rakip kodu (`scripts/homofili_olculer.py`, `rakip/`) **içe aktarılabilir, değiştirilemez**.
- **§8-3 Kilit (`hipotezler/KILIT.md`).** Sıra zorunlu: (1) öngörücü CSV'si `sonuclar/ongorucu_H<NN>.csv`
  (`graf,split,olcu,deger`; graf düzeyi satırı `split=ort`) hedef tablosuna dokunmadan üretilir; (2) sha256'sı,
  üretim saati ve betiğin sha256'sı KILIT.md'ye eklenir; (3) ancak sonra `karar.py` çalışır. KILIT.md'nin ilk
  satırları (ilk F3 koşumundan önce): bu planın, H01–H06 kartlarının, `delta_graf.csv`'nin, `olculer_tam.csv` ve
  `olculer_train.csv`'nin sha256'ları.
- **§8-4 Analiz betiği duman testi.** `varyantlar/_analiz/karar.py` herhangi bir yeni öngörücüden önce rakip
  ölçülerle koşulur ve K3.5'i yeniden üretmelidir (|fark| ≤ 1e-3): train h_KR ρ(Δ\*_val) = 0.4908,
  GA [−0.011, 0.825]; tam h_GNB ρ_val = 0.3846; train h_KR LOO-MAE(val) = 6.14, sabit 7.75. Üretmezse kart koşulmaz.
- **§8-5 Hesap tekrarlanabilirliği.** Öngörücü betiği iki kez koşulur; graf düzeyi değerler aynı olmalı (seed'li).

---

## §9. Protokol kartları (F4: H05, H06) — değerlendirme kuralı

- Bunlar **KULLANICI ONAYI GEREKİR** kartlarıdır (split şeması / katman kuralı = hedef değişkenin protokolü);
  otomatik koşmaz. Birincil hedef tablosu (`delta_graf.csv`) **değişmez**; protokol kartının çıktısı ayrı tablodur.
- Kademeli koşum (M8): duman → ön-uçuş → tam; `kuyruk/<ad>.beklenti.json` kartta yazılı aralıklardan, kuyruktan
  önce yazılır.
- Çıktı: (i) değişen graflarda Δ\*_val'in değişimi (eşleştirilmiş, split ortalaması, %95 t-GA); (ii) R'deki 20 ölçünün
  ρ(Δ\*_val) değişimi; (iii) en iyi rakibin kimliği.
- **Karar etiketi:** **BULGU** ⇔ (en az bir değişen grafta |ΔΔ\*_val| ≥ 2·split-std ve GA 0'ı dışlıyor) **veya**
  (R'deki herhangi bir ölçünün |Δρ_val| ≥ 0.10) **veya** (en iyi rakip kimliği değişiyor). **BULGU-YOK** aksi hâlde.
  **İPTAL** ⇔ mekanik hata / beklenti ihlali (teşhis → `-v2`).

---

## §10. Durma kuralı ve bütçe sayacı

- **Durma (konu.md):** ardışık iki turda "en iyi geçerli ölçü" iyileşmesi < 0.02 → K5.
  En iyi geçerli ölçü = TUT almış kartlar ∪ {en iyi rakip}. İyileşme = ρ_val artışı < 0.02 **ve** LOO-MAE göreli
  azalışı < %2. Tur 1 referansı: ρ_val 0.491, LOO-MAE 6.14.
- **Bütçe:** konu.md toplam ≤ 24 hesaplama saati, 8 tur. K3'te harcanan ≈ 21.4 sa (k3-baseline v1 1.15 + v2 2.57 + v3
  0.53 + v4 16.15 GPU kuyruk; duman/hız 0.4; CPU ölçü 0.5; K3.5 ≈ 0.1) → **kalan ≈ 2.6 sa**; K5 için 0.2 sa ayrılır →
  **K4 için kullanılabilir ≈ 2.4 sa**. Her tur sonunda `gunluk/`'e saat ve tur sayacı yazılır (M10). Bütçe aşımı
  gerektiren kart (H06) kullanıcı/şef onayı ve günlükte gerekçe olmadan başlamaz.

---

## §11. K5: test (bir kez)

- K4 bittiğinde `karar.py --hedef d_best_test` **bir kez** koşulur: bütün F3 kartları + bütün rakipler, aynı tanımlar.
- **Doğrulama kuralı:** K4'te TUT alan kart için test sonucunda `delta_rho > 0` ve `p_boot` (Holm-F3, test) < 0.05
  ise "val ve testte TUT"; değilse "val'de TUT, testte doğrulanmadı" diye raporlanır. Test sonrası hiçbir seçim,
  eşik, formül değişikliği yapılmaz (D1).
- Beyan: Δ\*_test değerleri K3 replikasyonu ve K3.5'te görüldü; test kör değildir (§0).

---

## §12. Plan değişikliği

Yalnız `hipotezler/ANALIZ-PLANI-v2.md` (v3 …) ile: tarih, gerekçe, değişen madde, hangi kart sonuçlarının o anda
görülmüş olduğu. Değişiklik geriye dönük uygulanmaz; K5 raporu her iki sürümün sonucunu verir. Bu dosya düzenlenmez.

## Kaynaklar (yöntem)
- Williams T2 / bağımlı korelasyon: Steiger, J. H. (1980). Tests for comparing elements of a correlation matrix.
  *Psychological Bulletin*, 87(2), 245–251. (literatur-cipa §5 "Steiger/Williams" önerisi.)
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Hedef ve rakip tanımları: `notlar/literatur-cipa.md` §1, §4, §5; `sonuclar/hata-analizi.md` §1–§2.
