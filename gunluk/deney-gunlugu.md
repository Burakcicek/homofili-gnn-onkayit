# Deney Günlüğü — 7.6 · Homofili ölçüsü → GNN performansı

Bu günlük makalenin iki bölümünü doğrudan besler: **"Deney kaydı / orkestrasyon günlüğü"**
(kaç varyant, hangi komutlarla) ve **"Başarısız denemelerin analizi"** (yz5 raporu §9 — notlandırma
maddesi 5). Her tur bir satırdır; silinmez, üstü çizilmez.

## Tur tablosu

| Tur | Tarih | Hipotez | Ebeveyn → Varyant | Koşum id'leri | Ana metrik (ort±std, n) | Δ vs ebeveyn | Karar | Öğrenilen |
|---|---|---|---|---|---|---|---|---|
| 0 | 2026-10-18/19 | — (replikasyon) | — → baseline (Platonov 2023 ResNet/GCN/SAGE, PyG portu) | kuyruklar k3-baseline-v2 (tarama 42), v3 (aşama 2, 14), v4 (aşama 3, 315/315) | SAGE roman-empire 85.73 ± 0.78 (n=10); ResNet roman 65.81 ± 0.40; GCN minesweeper AUC 89.82 ± 0.56; ResNet mine 50.74 ± 1.41 | lit. 85.74 / 65.88 / 89.75 / 50.89 | YEŞİL 5/5 (sonuclar/replikasyon.md) | v1/v2/v3 durmaları mekanik (Windows dosya kilidi, bilgisayar kapanması, seçim-kuyruğu adı) ve GCN-Cora sınır kaynağı (Kipf ≠ Platonov mimarisi) — teşhisli |
| 1 | 2026-10-19 | H01 (F3) | train h_KR → `H01-cpm-surekli` (p-skoru → doğruluk farkı) | 20261019-152841_H01-cpm-surekli_s0; 20261019-152958_H01-permutasyon_s20261019 | ρ(Δ\*_val) 0.488 [−0.076, 0.862], n = 19 graf (CPU, deterministik; seed yok) | Δρ −0.003 [−0.261, 0.263]; pW 0.980, pB 0.964 → Holm-F3 1.0/1.0 | **ÖLDÜR** (§6.3-4) | Doygunluk değil öznitelik haritası (A·X) sorun: sürekli sürüm p-skoruyla aynı sıralama (r_xz 0.83); LOO-MAE 4.99 < 6.14 (betimsel) |
| 1 | 2026-10-19 | H02 (F3) | H01 tanımı → `H02-ego-ayrik-cpm` (φ = [X ‖ D⁻¹A·X]) | 20261019-152833_H02-ego-ayrik-cpm_s0; 20261019-154058_H02-permutasyon_s20261019; 20261019-154155_H02-tekrar_s0 | ρ 0.621 [0.247, 0.864], n = 19 | Δρ +0.130 [−0.324, 0.650]; pW 0.593, pB 0.605 → Holm-F3 1.0/1.0 | **ÖLDÜR** (§6.3-4; aile_saglam = split_saglam = true, loo_mae 5.69 < 6.14) | Ego-komşu ayrımı en büyük ρ ve tek pozitif Δρ (Platonov 7 grafta ρ 0.96) ama n = 19'da rakipten ayırt edilemiyor |
| 1 | 2026-10-19 | H03 (F3) | train h_adj → `H03-kalan-pay` (× (1 − â_norm)) | 20261019-152842_H03-kalan-pay_s0; 20261019-153206_H03-permutasyon_s20261019 | ρ 0.418 [−0.048, 0.767], n = 19 | Δρ −0.073 [−0.603, 0.454] (ebeveyn h_adj^train ρ 0.184'e göre +0.234); pW 0.789, pB 0.776 → Holm-F3 1.0/1.0 | **ÖLDÜR** (§6.3-4) | Kalan-pay çarpanı homofilik rejimde işareti düzeltiyor (ρ −0.29 → 0.81, n = 8) ama train h_KR'ı geçmiyor; çarpan tek başına ρ 0.495 (F5) |
| 2 | 2026-10-19 | H04 (F3) | train h_node → `H04-cogunluk-homofili` (ortalama → P(h_v > 0.5)) | 20261019-155753_H04-cogunluk-homofili_s0; 20261019-155819_H04-tekrar_s0; 20261019-155828_H04-permutasyon_s20261019 | ρ(Δ\*_val) 0.147 [−0.322, 0.603], n = 19 graf (CPU, deterministik) | Δρ −0.343 [−0.855, 0.255]; pW 0.296, pB 0.238 → Holm-F3 1.0/0.952 | **ÖLDÜR** (§6.3-4) | İndirgeme biçimi sıralamayı değiştirmiyor (r = 0.98 ebeveynle; ρ 0.154 → 0.147); kazanan-kova payı Δ'yı öngörmüyor |
| 2 | 2026-10-19 | H05 (F4) | K3 random20 → `H05-planetoid-602020` (Planetoid split şeması strat602020) | kuyruk h05-planetoid 51/51 (aşama 3: 20261019-160012 … 20261019-172325_H05-602020-pubmed-sage_s4); 20261019-160015_H05-olcu-train_s0 | Δ\*_val cora 13.87, citeseer 3.27, pubmed 1.61 (5 split; GPU) | ΔΔ\* cora −13.49 [−16.27, −10.70], citeseer −9.89 [−14.46, −5.31], pubmed −4.87 [−8.83, −0.92]; 8/20 rakipte \|Δρ\| ≥ 0.10 (maks 0.219); en iyi rakip aynı (train h_KR 0.491 → 0.457) | **BULGU** (§9 i+ii) | Planetoid Δ'sının yarıdan fazlası etiket kıtlığı; protokol ölçü ρ'larını ±0.2 oynatıyor, kimlik ve F3 işaretleri korunuyor (H02 Δρ +0.13 → +0.06) |
| 2 | 2026-10-19 | H02 ablasyon (F5, betimsel) | H02 φ = [X ‖ D⁻¹A·X] → (i) [X ‖ A·X], (ii) D⁻¹A·X | 20261019-160914_H02-ablasyon_s0; 20261019-162351_H02abl-permutasyon_s20261019 (rc=99 damga, çıktı geçerli) | (i) ρ 0.863 [0.605, 0.966]; (ii) ρ 0.498 [−0.031, 0.854], n = 19 | (i) Δρ vs rakip +0.372 [+0.029, +0.800] (ham pW 0.009, pB 0.030; düzeltmesiz, F5); (ii) +0.007 [−0.385, +0.413] | karar yok (F5; plan dışı keşif, aynı 19 graf, H02 görüldükten sonra) | Kazanç ego ‖ komşu birleştirmeden geliyor; D⁻¹ normalizasyonu tek başına rakip düzeyinde ve birleştirmeye eklenince ρ'yu düşürüyor. (i) \|ρ\| ≥ 0.80 → F3 olsaydı İNCELE; §8-1 permütasyon geçti |

| K5 | 2026-10-19 | test kilidi (plan §11) | — | varyantlar/_analiz/k5_test_kilidi.py, k5_abl_i_denetim.py, k5_guc_abl_i.py (≈0.17 sa CPU; açılış 19:41:40) | rakip ρ_test 0.450; H01 0.540, H02 0.570, H03 0.382, H04 0.186; abl (i) 0.795 | Δρ_test H02 +0.120 [−0.309, 0.587]; abl (i) +0.345 [−0.008, +0.767] | val kararları değişmedi; çıkış **B — ANLAŞILDI, GEÇİLEMEDİ** (şef, kullanıcı adına önerilen) | test kör değil (K3/K3.5'te görüldü) — makalede beyan |
**Tur 1 notu (K4b, deney-yurutucu, 2026-10-19 15:19–15:49).** Ön koşullar: `hipotezler/KILIT.md` §A (plan, H01–H06,
hedef ve rakip CSV sha256; 15:19:39) → `varyantlar/_analiz/karar.py` duman §8-4 GEÇTİ (`sonuclar/karar_duman.json`:
train h_KR ρ_val 0.490813, GA [−0.010900, 0.824526], tam h_GNB 0.384588, LOO-MAE 6.137032 / sabit 7.752677; K3.5
dosyalarıyla fark ≤ 2e-15). Her kart: öngörücü CSV → sha256 KILIT §B → §8-1 permütasyon (roman-empire, cora split 0;
val∪test, train-dışı → bit-bit aynı; train → değişti; 3/3 GEÇTİ) + §8-2 kod denetimi (3/3 temiz) → `karar.py` →
`sonuclar/karar_H0x.json`. §8-5: H01/H03 ikinci koşum aynı sha256; H02 ikinci koşum 372/372 satır bit-bit aynı.
Holm-F3 m = 4, H04 koşulmadı (p = 1). Tur 1'de TUT yok → en iyi geçerli ölçü değişmedi (train h_KR ρ 0.491, LOO-MAE
6.14); §10 durma kuralının ardışık iki turundan ilki iyileşmesiz.
Sapmalar: (1) kartların Sonuç bölümü doldurulunca §A tam-dosya sha256'ları değişir → KILIT §A2'ye ön-kayıt bölümü
sha256'sı eklendi (H01/H03 için orijinal yeniden kurulup §A ile eşleştiği doğrulandı) ve `karar.py` v2 kart dosyalarını
buna göre denetler (hesap değişmedi; duman yeniden GEÇTİ; üç karar v2 ile yeniden üretildi). (2) H02 birincil koşumu
10 split ile yapıldı (§7-d için); `split=ort` S_g ortalaması, karar yalnız onu kullanır.

## Kayıt — Tur 1 komutları (workspace kökü, PowerShell, `$env:PYTHONIOENCODING='utf-8'`, `OMP/MKL/OPENBLAS_NUM_THREADS=2`)
- `env\.venv\Scripts\python.exe varyantlar\_analiz\karar.py --duman` (6 s)
- `kosum.py --kok . --varyant H01-cpm-surekli … -- python varyantlar/H01-cpm-surekli/donustur.py` (1 s); `--permutasyon-testi` (128 s)
- `kosum.py --kok . --varyant H03-kalan-pay … -- python varyantlar/H03-kalan-pay/donustur.py` (13 s); `--permutasyon-testi` (125 s)
- `kosum.py --kok . --varyant H02-ego-ayrik-cpm … -- python varyantlar/H02-ego-ayrik-cpm/hesapla.py --is 4 --split-kumesi 10` (712 s); `--permutasyon-testi` (42 s); `H02-tekrar --split-kumesi Sg` (371 s)
- `karar.py --kart H0x --ongorucu sonuclar\ongorucu_H0x.csv --olcu … --butunluk sonuclar\permutasyon_H0x.json` (her biri ≈ 10–15 s)

**Tur 2 notu (K4b, deney-yurutucu, 2026-10-19 15:52–17:35; 19:32'deki kullanım limiti kesintisinden sonra tamamlandı).**
H04: öngörücü CSV → KILIT §B2 (betik 723e89e0…, CSV 143f1dd9…) → §8-1 permütasyon GEÇTİ, §8-2 temiz, §8-5 ikinci koşum aynı sha →
`karar.py` v2 → `sonuclar/karar_H04.json`; ebeveyn h_node yeniden hesabı K3 CSV ile 105/105 hücrede |fark| ≤ 5e-7. **Holm-F3 artık dört
kartın gerçek p'leriyle (yer tutucu p = 1 yok):** ham p_W H01 0.980, H02 0.593, H03 0.789, H04 0.296; ham p_boot 0.964 / 0.605 / 0.776 /
0.238 → düzeltilmiş p_W 1.0 / 1.0 / 1.0 / 1.0, p_boot 1.0 / 1.0 / 1.0 / 0.952. H01–H03 kararları değişmedi (ÖLDÜR; ara TUT yoktu).
H05 (şef onayı): sarmalayıcı `kos.py` (rakip_kos.main aynen, REGISTRY override), test anahtarları metrics.json dışında
(`test_kilitli.json`); 1 foreground duman (scratch, damgasız, cora GCN 50 adım val 83.2) → beklenti (15:56:22) → 51 satır (15:56:46) →
`kos --kademeli` (aşama 1 ve 2 kapıları GEÇTİ; aşama 3 elle GEÇTİ, 0 ihlal). Kuyruk 5630 s (tam aşama ≈ 1.5 sa < 2 sa bütçe kuralı).
GPU en çok 67 °C (≥ 87 °C olmadı, soğuma beklemesi gerekmedi). §7-g F3 duyarlılığı `sonuclar/h05_sonuc.json` `f3_7g` (karar değişmez).
En iyi geçerli ölçü değişmedi (train h_KR, ρ 0.491, LOO-MAE 6.14) → **§10 durma kuralı: ardışık iki tur (1, 2) iyileşmesiz → tetiklendi,
K5'e geçiş önerilir.**
Şef ek işleri: (1) KILIT §A3: H04/H05/H06 yer tutucuları `hipotezler/_kilit_kopru/` altına arşivlendi ve §A ile eşleşti; H01–H03
yer tutucuları BULUNAMADI (açıkça kayıtlı). (2) `karar.py` v3: silinmiş kilitli dosya artık sorun sayılıyor; duman yeniden GEÇTİ, negatif test
geçti, sha KILIT §B2'de. (3) tahlil-tur1 §9 satırı arıza tablosuna eklendi. (4) H02 ablasyonları (i)–(ii) koşuldu (yukarıda). (5) §7-g yapıldı.
Sapmalar: (a) kuyruk adı kartta `k4-h05`, şef talimatıyla `h05-planetoid` (yalnız ad). (b) Aşama 3, aşama 2'deki cora split 0
koşumlarını yeniden içerir (45 = kartın tam kümesi); aynı split'te aşama-2 ve aşama-3 val değerleri bit-bit aynı (73.06 / 85.98 / 86.90).
(c) KILIT §A3 tablosu yazıldıktan sonra aynı dakika içinde satır biçimi düzeltildi (kart adı → arşiv dosya yolu; v3 `kilit_denetle`
"H04" adını silinmiş dosya sanıyordu); içerik ve sha değişmedi. (d) `H02abl-permutasyon` koşumu `--ozet-json` verilmediği için rc=99
(METRİK YOK) damgalandı; hesap tamamlandı, çıktı `sonuclar/permutasyon_H02abl.json` (sha KILIT'te). (e) rakip_kos stdout'a test skorunu
basıyor (rakip kodu, değiştirilmedi); hiçbir K4 hesabı test okumadı. (f) CPU işleri (H04, ölçüler, ablasyon) GPU kuyruğuyla eşzamanlı
koşuldu (BLAS 2 iş parçacığı).

## Kayıt — Tur 2 komutları (workspace kökü, PowerShell, `$env:PYTHONIOENCODING='utf-8'`, CPU işlerinde `OMP/MKL/OPENBLAS_NUM_THREADS=2`)
- `kosum.py --kok . --varyant H04-cogunluk-homofili … -- python varyantlar/H04-cogunluk-homofili/hesapla.py` (9 s); `H04-tekrar --cikti` (9 s); `H04-permutasyon --permutasyon-testi` (7 s)
- `karar.py --kart H04 --ongorucu sonuclar\ongorucu_H04.csv --olcu H04 --butunluk sonuclar\permutasyon_H04.json --ebeveyn train:h_node --ek-olcu H04_n_dugum,H04_hv_var,H04_ebeveyn_h_node` (7 s)
- `varyantlar\H05-planetoid-602020\kos.py … --adim 50` (foreground duman, scratch, 19 s); `kuyruk_yaz.py` (51 satır); `kuyruk.py --kok . kos h05-planetoid --kademeli --paralel 1` (5630 s); `beklenti_kontrol.py --asama 3`
- `kosum.py … H05-olcu-train -- python varyantlar/H05-planetoid-602020/olcu.py --is 3` (255 s); `varyantlar\_analiz\h05_tahlil.py` (≈ 20 s)
- `varyantlar\H02-ablasyon\ablasyon.py --duman` (3 s); `kosum.py … H02-ablasyon -- … ablasyon.py --is 3` (825 s); `H02abl-permutasyon -- … permutasyon_testi.py` (80 s); `varyantlar\_analiz\h02_ablasyon_tahlil.py` (≈ 10 s)
- `karar.py --duman` (v3, 6 s)

## Arıza / beklenti ihlali kayıtları
| Tarih | Belirti | Hipotez | Teşhis yöntemi | Kök neden | Düzeltme | Etkilenen koşumlar (geçersiz sayılan) |
|---|---|---|---|---|---|---|
| 2026-10-14 (K3 rakip-kurucu) | `import dgl` → FileNotFoundError `graphbolt_pytorch_2.7.1.dll` | DGL'nin Windows tekerleği torch 2.7.1 için derlenmemiş | dgl wheel dizini tarandı (torch-2.3/2.4 dizinlerinde win_amd64 yok; genel cu118'de dgl-2.2.1 cp312 win var), scratch hedef dizine kurulup içe aktarıldı | DGL 2.2.1 Windows son sürüm, torch ≤2.3 | Resmî mimarinin PyG/torch.sparse portu (`scripts/rakip_model.py`), birim testiyle DGL semantiğine eşdeğer (fark ≤5e-7) | yok (koşum yapılmadı) |
| 2026-10-14 (K3) | roman-empire GAT L5 duman: CUDA OOM "Tried to allocate 1.91 GiB" | `torch.sparse.mm` seyrek-değer gradyanı yoğun N×N ara tensör üretiyor (22662² ×4B = 1.91 GiB) | ayrılan boyut N² ile birebir | torch.sparse.mm COO backward | GAT toplaması özel autograd `_EdgeSpmm` (CSR ileri/x-grad + parçalı alfa-grad); naif autograd ile ileri/grad farkı ≤5e-7 | yalnız scratch duman (damgasız) |
| 2026-10-14 (K3) | questions GAT L5 duman: OOM (49k düğüm) | 5 katman × ~10 N×512 aktivasyon > 4 GB | tepe bellek ölçümü | VRAM | OOM'da artık-blok aktivasyon checkpointing ile baştan (RNG korunur; minesweeper GAT'te checkpoint'li/checkpoint'siz sonuç bit-bit aynı 79.93/79.39) | yok |
| 2026-10-14 (K3) | Ölçü replikasyonu: h_node citeseer/computers/photo KIRMIZI (−0.010…−0.016) | izole düğüm konvansiyonu | KIRMIZI'lar yalnız izole düğümlü graflarda; izolesiz ortalama 4 ondalık eşleşti | M5 izole düğümleri dışlıyor; DGL/PyG 0 sayıyor | h_node = izolesiz (birincil), h_node_dgl ayrıca | yok |
| 2026-10-14 (K3) | Ölçü replikasyonu: texas/wisconsin/cornell h_edge, actor β KIRMIZI | önişleme (yönlü/öz-döngü) | ham yönlü+öz-döngülü varyant: texas 0.1077→0.11 eşleşti | Z5/P4 Geom-GCN ham grafı; bizim standart yönsüz/öz-döngüsüz (Platonov protokolü, M5 ile aynı) | değişiklik yok; teşhis `sonuclar/olcu-replikasyon.md` | yok |
| 2026-10-14 (K3) | train-modu ölçü: ZeroDivisionError (pubmed) | train-indüklenmiş altgraf kenarsız / tek sınıflı | split taraması: pubmed split 7 h_adj paydası 0; pubmed train-altgraf 0–4 kenar | Planetoid random20 (20/sınıf) etiket oranı çok düşük | tanımsız ölçü → NaN (58 hücre, hepsi pubmed); `train_kenar_sayisi` yazılır | yok |
| 2026-10-19 (K4b Tur 1) | roman-empire split 0 `h_kr_acc_ham` yeniden hesapta 0.44742 (K3 CSV 0.448131) | — (rakip ölçü; H01/H02/H03 girdisi) | aynı `cpm()` 1/2/4 BLAS iş parçacığıyla: 0.44732 / 0.44813 / 0.44742; her ayar kendi içinde deterministik | NNGP-KR `pinv(KX)` kötü koşullu → BLAS indirgeme sırası argmax'ı değiştiriyor (yalnız X dalı; A·X dalı aynı) | Tur 1 hesapları OMP/MKL/OPENBLAS_NUM_THREADS=2 (K3 ile eşleşen) ile; H02'de acc_X 180/190 hücrede K3 ile aynı, actor 10 split'te ≤ 0.00085 fark | yok (kararlar aynı koşum içi farklarla; betimsel not) |
| 2026-10-19 K4c | KILIT §A2 ↔ §A köprüsü bağımsız tekrarlanamadı (yer tutucu metin kaydedilmemiş) | — | şablon ve H04 yer tutucusundan 8 aday denendi, sha eşleşmedi; ön-kayıt bölümleri 6/6 §A2 ile aynı; ONCELIK.md (15:16:45) beklenti aralıklarını doğruluyor | belgeleme eksikliği | yer tutucu baytlarını arşivle; karar.py'de silinmiş kilitli dosya = sorun | yok (kararlar plan tanımlarından, değişmez) |
| 2026-10-19 (K4b Tur 2) | Yukarıdaki satırın düzeltmesi uygulandı | H01–H06 | 1187 dosyada sha taraması + şablon/CRLF varyantları | H01–H03 yer tutucusu kayıp; H04/H05/H06 kurtarıldı | `hipotezler/_kilit_kopru/` (H04/H05/H06, §A ile eşleşiyor), KILIT §A3; `karar.py` v3 (silinmiş kilitli dosya = SİLİNMİŞ sorunu; duman GEÇTİ) | yok |
| 2026-10-19 (K4b Tur 2) | `H02abl-permutasyon` rc=99 METRİK YOK | H02 ablasyon | stdout.log: hesap tamam, permutasyon_ok=True | komutta `--ozet-json {RUN_DIR}/metrics.json` unutuldu | çıktı JSON'u KILIT'e kaydedildi; yeniden koşulmadı (deterministik) | yok (damga mekanik) |
| 2026-10-19 (K5) | H02abl (i) [X‖A·X] ρ_val 0.863 ≥ 0.80 (F5; İNCELE ruhu) | sızıntı / derece-boyut-metrik vekili / aile kaldıracı / seçim yanlılığı | k5_abl_i_denetim.py (a)–(e): 14 karıştırıcıyla kısmi ρ, LOFO/LOGO/L2O, Holm-6/Bonf-12/max-T, H05 yeniden hesap | sızıntı/vekil yok; seçim düzeltmeli p 0.056–0.36 | keşif statüsü; ANALIZ-PLANI-v2 + bağımsız graf kümesiyle doğrulama | yok |

## Bütçe sayacı
- Toplam GPU/CPU saati: K3 + K3.5 ≈ 21.4 sa (ANALIZ-PLANI §10) + K4 Tur 1 ≈ 0.42 sa CPU + **K4 Tur 2 ≈ 1.93 sa** (GPU kuyruk
  h05-planetoid 5630 s = 1.56 sa; CPU damgalı 1184 s — H04 25 s, H05 ölçüler 255 s, H02 ablasyon 825 s + permütasyon 80 s — ve
  duman/karar/tahlil ≈ 130 s → 0.37 sa; CPU işleri GPU kuyruğuyla eşzamanlıydı, duvar saati ≈ 1.6 sa) → **≈ 23.7 sa**
- Tur sayısı / üst sınır: **2 / 8**
- Kalan bütçe: ≈ 0.3 sa (K5 rezervi 0.2 sa → K4 için ≈ 0.1 sa). §10 durma kuralı tetiklendi (Tur 1 ve 2 iyileşmesiz) → K5.
- K5 (test kilidi + şüpheci denetim + D5 derleme) ≈ 0.2 sa CPU → **toplam ≈ 23.9 / 24 sa**; tur 2/8; K4 kapandı (§10).
