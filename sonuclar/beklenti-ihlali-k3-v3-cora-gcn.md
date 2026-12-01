# Beklenti İhlali Teşhisi — k3-baseline-v3 aşama 2 · `onucus_test_acc_gcn_cora = 69.1 ∉ [70, 90]`
*2026-10-18 · şef (kullanıcı adına önerilen karar)*

## İhlal
Kural (ön-kayıt): GCN Cora test doğruluğu ∈ [70, 90]. Kaynak: Kipf & Welling 2017 Tablo 2 (GCN 81.5, public split) ± 10, "bilgi amaçlı geniş sağlık aralığı".
Koşum: `20261018-221905_baseline-gcn_s0` — Platonov mimarisi (PyG portu), random20 split 0, L=1 (ön-kayıtlı pişmanlık kuralıyla seçildi), val 72.8, test 69.1.

## Hata hipotezleri ve testler (tanı koşumları `sonuclar/tani-cora-gcn/`, sonuçlara girmez)
| # | Hipotez | Test | Sonuç |
|---|---|---|---|
| H1 | Veri/split hatası (yanlış maske, etiket, öznitelik) | Aynı split'te PyG `GCNConv` 2 katman, Kipf ayarı (lr 0.01, wd 5e-4, dropout 0.5, 64 gizli, 200 epoch), 5 seed | random20 s0: 80.7/79.6/80.9/78.5/79.9 (satır-normlu), 81.9/80.3/80.0/79.6/78.8 (ham); public: 82.1–82.5 → **literatürle uyumlu, H1 RED** |
| H2 | Belirlenimsizlik / tek koşum gürültüsü | Aynı komut yeniden | 69.1 (birebir) → **RED** |
| H3 | Seçilen katman (L=1) etkisi | Platonov ayarı, L=2 | 75.5 → L=1 → L=2 farkı +6.4; **kısmen KABUL** |
| H4 | Mimari/protokol (residual+LayerNorm+512 gizli, lr 3e-5, wd 0) 140 etiketli rejimde zayıf | Platonov mimarisi + Kipf ayarı, L=2 | 71.7 (< referans ~80) → mimari farkı ~8 puan; **KABUL** |
| H5 | Split farkı | Platonov L=1, split 1 | 71.3 → split yayılımı ~±2 |

## Karar
- Boru hattı hatası YOK (H1, H2 red). Sapma, ön-kayıtlı protokolün (Platonov mimarisi, tekdüze ayar, val ile katman seçimi) az etiketli Planetoid rejimindeki gerçek davranışı.
- Kuralın **kaynağı yanlış uygulanmış**: Kipf 81.5 farklı bir mimariye aittir. Kuralın amacı (boru hattı sağlığı) doğru kaynağıyla yeniden test edildi (H1: referans GCN aynı split'te 78.5–82.5 ∈ Kipf 81.5 ± 3) → GEÇTİ.
- Sayısal sınır gevşetilmedi; Platonov-GCN-Cora değeri artık kapı değil, **raporlanacak bulgu**.
- K3.5/K6 için not: Platonov mimarisi Planetoid'de (etiket oranı ~%5) klasik GCN'in ~5–10 puan altında; Δ = GNN − ResNet hesabında etiket oranı karıştırıcısı (K2 kararı) ile birlikte tartışılmalı. ResNet Cora 47.4 da düşük (lit. MLP random20 ~57–59).
- Devam: aşama 2 tamam (v2 tarama 42 + v3 14 = 56/56 rc=0). Kalan 315 aşama-3 satırı `k3-baseline-v4` olarak koşulur; katman seçimi `k3-baseline-v2` taramasından (değişmedi).
