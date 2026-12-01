# Öncelik Sırası — K4 (7.6 Homofili)

*2026-10-19, hipotez-tasarimcisi (K4a). Bağlayıcı analiz: `ANALIZ-PLANI.md`. Bu dosya her tur sonunda güncellenir
(öldürülen kartlar aşağıdaki "Kapanan kartlar" bölümüne referansla eklenir; kart id'si yeniden kullanılmaz).*

## 1. Kart listesi ve puan

Puan = P(başarı) × E[kazanç | başarı] / (hesap saati + uygulama yükü). F3 için E[kazanç | TUT] ≈ Δρ 0.15 (TUT, n = 19'da
ancak belirgin Δρ ile mümkün); F4 için "BULGU" değeri Δρ-eşdeğeri 0.05 (protokol bulgusu), H06'da 0.03 (birincil
hedefe etkisi küçük). Uygulama yükü: dönüşüm betiği 0.1, yeni ölçü betiği 0.2–0.3, yeni kuyruk 0.3 (saat eşdeğeri).

| Kart | HM | Aile / Holm | Tek cümle | Beklenen (val) | P | Hesap | Puan | Risk | Onay |
|---|---|---|---|---|---|---|---|---|---|
| **H01** | HM-3 | A12 / F3 | CPM-KR p-skoru yerine aynı alt örneklemlerin sürekli doğruluk farkı | ρ 0.10–0.50; Δρ −0.30…+0.10 | 0.10 | ≈ 0.02 sa CPU | **0.125** | Kartın kendisi ÖLDÜR öngörüyor (A·X egoyu siliyor) | gerekmez |
| **H03** | HM-1 | A12(A13) / F3 | Train h_adj × (1 − â_norm): öznitelik kalan payı ile ağırlıklandırılmış homofili | ρ 0.10–0.55; Δρ −0.40…+0.05 | 0.05 | ≈ 0.05 sa CPU | **0.050** | Train h_adj Planetoid'de dejenere (B5); â gürültülü vekil | gerekmez |
| **H02** | HM-2 | A12 / F3 | CPM'de A·X yerine [X ‖ D⁻¹A·X]: egoya EK komşu-öznitelik bilgisi | ρ 0.30–0.70; Δρ −0.20…+0.25 | 0.15 | ≈ 0.3 sa CPU | **0.038** | Yeni betik; n = 19'da güç düşük; hipotez aynı 19 graftan türetildi | gerekmez |
| H05 | HM-5 | A12 / F4 | Planetoid split şeması random20 → strat602020 | cora Δ\* 27 → 6–16; rakip |Δρ| ≤ 0.15 | 0.7 (BULGU) | ≈ 1.4 sa (1.3 GPU) | 0.021 | Bütçenin %55'i; beklenti kapısı | **KULLANICI ONAYI GEREKİR** |
| H04 | HM-4 | A12 / F3 | Train h_node'da ortalama yerine P(h_v > 0.5) | ρ 0.05–0.35; Δρ −0.45…−0.15 | 0.02 | ≈ 0.1 sa CPU | 0.010 | Yapılı heterofili hatasını hedeflemiyor; B5 | gerekmez |
| H06 | HM-6 | A12/A1 / F4 | GCN katman kuralı: homofilik 8 grafta split-0 val argmax, L ∈ {1,2,3} | Δ_GCN +1…+7 (≥ 4 graf); Δ\* ≤ 2 | 0.5 (BULGU) | ≈ 2.7–3.4 sa GPU | 0.005 | **Bütçe dışı**; ölçeklemesi ölçülmedi | **KULLANICI ONAYI GEREKİR** |

**HM-7** (hedef/metrik ön-kaydı) kart değildir; `ANALIZ-PLANI.md` §2.2 ve §3.4'te sabitlendi (birincil Δ\*_val,
metrik karışımı korunur, yalnız-accuracy ve Δnorm duyarlılık). **B1 (GAT 0/19)** için kart açılmadı: kapsamı
kapatmak ≈ GPU'da GAT ≈ toplamın %35'i (KURULUM §6) → bütçe dışı; K6 sınırlılık maddesi.

## 2. Neden bu sıra

1. **En büyük hata kütlesi** (K3.5 §3.1): yapılı heterofili (minesweeper ortalama LOO artığı +36.7, roman-empire +16.5;
   10/10 ölçüde pozitif) ve CPM p-skoru doygunluğu (squirrel-f/chameleon-f artığı −20 ile −23). H02 birincisini, H01
   ikincisini doğrudan hedefler; H01 → H02 tek-değişkenli bir merdiven kurar (doygunluk mu, öznitelik haritası mı?).
   H02 puanda üçüncü olsa da P(herhangi bir F3 TUT)'un en büyük payı ondadır.
2. **Öznitelik tavanı** (coauthor artığı −10 ile −13; homofilik rejimde işaret dönmesi) ikinci büyük hata kütlesi → H03.
   Sıfıra yakın hesap maliyeti, mekanizma testi değeri yüksek.
3. H04 düşük öncelikli: en büyük hata kütlesini hedeflemiyor, B5'ten etkileniyor; yine de F3'te ön-kayıtlı olduğu için
   (m = 4) bütçe elverirse koşulmalı (koşulmazsa Holm'da p = 1 olarak kalır, diğer kartları cezalandırmaz).
4. H05 protokol bulgusu ve B5'in tek çaresi; GPU bütçesinin yarısını yer → onay ve F3 turundan sonra.
5. H06 bütçeye sığmıyor; yalnız sınırlılık için ve ek bütçe onayıyla.

**Gerçekçi beklenti:** P(en az bir F3 kartı TUT) ≈ 1 − 0.90·0.85·0.95·0.98 ≈ 0.29 (bağımsızlık varsayımıyla, kaba).
En olası K5 çıkışı **B (anlaşıldı, geçilemedi)**: "hiçbir homofili ölçüsü — yeni sürekli/ego-ayrık CPM dahil — n = 19
grafta GNN − ResNet farkını rakipten anlamlı biçimde iyi öngörmüyor; hata kütlesi yapılı heterofili ve öznitelik
tavanında". Bu meşru bir makale sonucudur (D3); kartlar bunu ölçülü biçimde belgeler.

## 3. İlk tur önerisi (Tur 1)

**H01 + H02 + H03** (üçü de CPU, GNN koşumu yok, kullanıcı onayı gerekmez).
Ön koşullar (sırayla):
1. `hipotezler/KILIT.md` ilk satırları: ANALIZ-PLANI.md, H01–H06, `delta_graf.csv`, `olculer_tam.csv`,
   `olculer_train.csv` sha256 (ANALIZ-PLANI §8-3).
2. `varyantlar/_analiz/karar.py` yazılır ve **duman testi** K3.5 sayılarını yeniden üretir (ρ_val train h_KR 0.4908
   [−0.011, 0.825], LOO-MAE 6.14 / sabit 7.75; ANALIZ-PLANI §8-4). Üretmezse tur başlamaz.
3. Her kart: öngörücü CSV → sha256 KILIT.md → §8-1 permütasyon testi → `karar.py` → `sonuclar/karar_H<NN>.json`.
4. CPU işleri `--is 4` (termal bekçi CPU'yu kısabilir; süre tahminleri buna göre).

Tur 1 tahmini hesap: ≈ 0.4 sa CPU (H01 0.02 + H02 0.3 + H03 0.05 + karar/permütasyon ≈ 0.05).

## 4. Sonraki turlar (koşullu)

| Tur | Koşul | İçerik | Tahmini saat |
|---|---|---|---|
| 2 | her durumda | H04 (CPU) | 0.1 |
| 2–3 | şef/kullanıcı onaylarsa | H05 (GPU kuyruğu, kademeli) + F3 kartlarının §7-g yeniden hesabı | 1.4 |
| 3 | bir F3 kartı TUT | o kartın ablasyonları (F5, betimsel) | ≤ 0.3 |
| 3–4 | **iki** F3 kartı ayrı ayrı TUT | birleşim kartı (ör. H02 × kalan pay) — **önce `ANALIZ-PLANI-v2.md` (m = 5)**, sonra kart | ≤ 0.3 |
| — | H02 ÖLDÜR | H02 ablasyonları (i)–(ii) "başarısız denemeler" mekanizması için, bütçe kalırsa | 0.3 |
| — | onay + ek bütçe | H06 | 2.7–3.4 |

**Durma (ANALIZ-PLANI §10):** ardışık iki turda en iyi geçerli ölçünün ρ_val artışı < 0.02 ve LOO-MAE göreli azalışı
< %2 → K5. Tur 1 ve Tur 2'de TUT çıkmazsa bu kural Tur 2 sonunda tetiklenir → K5.

## 5. Bütçe (gerçekçi)

| Kalem | Saat |
|---|---|
| konu.md üst sınırı | 24.0 |
| K3 harcanan: k3-baseline v1 1.15 + v2 2.57 + v3 0.53 + v4 16.15 (GPU kuyrukları) | 20.4 |
| K3 duman/hız 0.4 + CPU ölçüler 0.5 + K3.5 0.1 | 1.0 |
| **Kalan** | **≈ 2.6** |
| K5 rezervi (test hesabı CPU; yeni koşum yok) | 0.2 |
| **K4 için kullanılabilir** | **≈ 2.4** |
| Önerilen plan: Tur 1 (0.4) + H04 (0.1) + H05 (1.4) + ablasyon (0.3) | ≈ 2.2 |
| H06 (önerilmez) | +2.7–3.4 → bütçe aşımı |

Tur sayacı: 8 turun 0'ı kullanıldı; önerilen plan 3–4 tur.

## 6. Kapanan kartlar
*(şef, 2026-10-19, K5 sonrası; sayılar sonuclar/karar_H0x.json ve sonuclar/ablasyon.csv)*
- **H01 öldü çünkü** sürekli doğruluk farkı p-skoruyla aynı sıralamayı veriyor (r_xz 0.83); darboğaz doygunluk değil A·X öznitelik haritası. Ölçülen Δρ_val −0.003 [−0.261, 0.263]; Holm 1.0.
- **H02 öldü çünkü** ego‖komşu ayrımı tek pozitif Δρ'yu verdi ama n = 19'da rakipten ayırt edilemiyor (güç ≈ %8). Ölçülen Δρ_val +0.130 [−0.324, 0.650], aile/split sağlam; Holm 1.0. Ön-kayıtlı (b) öngörüsü (SAGE'e özgü) tutmadı.
- **H03 öldü çünkü** kalan-pay çarpanı homofilik rejimde işareti düzeltse de (n = 8: ρ −0.29 → 0.81) genelde train h_KR'ı geçmiyor. Ölçülen Δρ_val −0.073 [−0.603, 0.454]; Holm 1.0.
- **H04 öldü çünkü** indirgeme biçimi (ortalama → çoğunluk payı) sıralamayı değiştirmiyor (ebeveynle r 0.98). Ölçülen Δρ_val −0.343 [−0.855, 0.255]; Holm 1.0.
- **H05 (F4) BULGU:** strat602020 Planetoid Δ*'ı yarıdan fazla küçültüyor (cora 27.4 → 13.9); en iyi rakip aynı kalıyor.
- **H06 koşulmadı** (bütçe; sınırlılık).
- **Keşif (F5, karar yok):** H02 ablasyonu (i) [X ‖ A·X] ρ_val 0.863, Δρ +0.372 [+0.029, +0.800]; seçim düzeltmeli p 0.056–0.36 → doğrulama ANALIZ-PLANI-v2 + bağımsız graf kümesi (karar.md §7).
