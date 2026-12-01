# Konu Kartı — 7.6 · Hangi Homofili Ölçüsü GNN Performansını Öngörüyor? Ampirik Bir Çalışma

*Kaynak: konu-katalogu.json (yz5), oluşturulma: 2026-10-14*

| Alan | Değer |
|---|---|
| Kategori | 07 — Graf Öğrenme |
| Konu kodu / id | 7.6 / graph-6 |
| İngilizce başlık | Which Homophily Measure Predicts GNN Performance? An Empirical Study |
| Zorluk | 1 · orkestra uyumu: Çok yüksek |
| Süre tahmini | 1 hafta |
| Yayın hedefi | Bildiri |

## Veri seti
- **Ad:** 5 heterofilik graf + Planetoid (Cora/CiteSeer/PubMed)
- **Detay:** PyG otomatik indirir · repo’nun adjusted homophily ve label informativeness değerleri referans
- **URL:** https://github.com/yandex-research/heterophilous-graphs

## Rakip (otoriter yöntem / baseline)
- **Ad:** Repo’nun raporladığı homofili metrikleri
- **Kod / protokol:** kenar homofilisi, adjusted homophily, label informativeness (tabloda mevcut)
- **Literatürdeki sonuç (replikasyon çıpası):** Metrik-performans ilişkisi net değil — ölçülecek açık

## Hedef ve metrik
- **Hedef:** GNN–MLP performans farkını en iyi öngören metriğin bulunması
- **Ana metrik:** Korelasyon (homofili ölçüsü vs performans farkı)

## Katalogdaki iyileştirme stratejisi (manipülasyon adayları — ön-kayıt için ham liste)
1. Ajan tüm graflarda farklı homofili ölçülerini hesaplar
2. GNN–MLP performans farkıyla korelasyon analizi
3. Sentetik graf üreterek homofiliyi sürekli değiştirme
4. Öngörücü metrik üzerinden “GNN kullanmalı mı?” karar kuralı
5. Katkı: metodolojik ve temiz bir değerlendirme çalışması

## Donanım / sistem
- **GPU:** CPU · dakikalar
- **Sistem:** Ubuntu 22.04 · torch-geometric + networkx + scikit-learn

## Kullanıcı notları / kısıtlar (elle doldur)
- Hesaplama hedefi (yerel / ssh / colab): **A — bu makine, GPU** (GTX 1650 Ti 4 GB, sürücü 512.89;
  torch 2.7.1+cu118 ile `cuda.is_available()=True` doğrulandı, 2026-10-14). Konu CPU-uygun; GPU yalnız
  GNN eğitimini hızlandırmak için. Ortam raporu: `env/ortam-yerel.md`.
- Zaman bütçesi (saat) ve tur sayısı üst sınırı: **8 tur** (kolay konu varsayılanı), toplam
  **≤24 hesaplama saati**; durma kuralı: ardışık 2 turda öngörü başarımı (Spearman ρ / LOO hatası)
  Δ < 0.02 → K5. Split/seed: heterofilik veri setlerinin resmî **10 split**'i; Planetoid için
  10 seed'li split (belgelenir).
- Kapsam dışı bırakılanlar: graf-düzeyi görevler; link prediction; > ~1M kenarlı graflar
  (4 GB VRAM sınırı).
- Kullanıcı istekleri (2026-10-14): Türkçe makale, TR Dizin'e uygun, hedef kalite Q1; "rakibe karşı
  pozitif sonuç" öncelikli. **Rakip tanımı (şef):** mevcut homofili ölçüleri (kenar/düğüm/sınıf
  homofilisi, adjusted homophily, label informativeness). "Pozitif sonuç" = GNN–MLP farkını bu
  ölçülerden **istatistiksel olarak daha iyi öngören**, ön-kayıtlı bir ölçü/öngörücü. Uydurma yok:
  sonuç K5'te üç meşru çıkıştan biri olarak karara bağlanır.
- Karar politikası: kullanıcı soru sorulmasını istemedi → her kapıda önerilen seçenek şef tarafından
  seçilir ve `orkestrasyon_durumu.md`'ye "kullanıcı adına önerilen seçildi" notuyla yazılır.
