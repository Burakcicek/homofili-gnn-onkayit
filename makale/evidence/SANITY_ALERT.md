# Faz 2.5 — Sonuç Tahlili Kapısı (şef, 2026-10-20)

Bu makalenin deneyleri konudan-makale hattında üretildi; S/D/I tahlili orada her turda koşuldu ve kayıtlı:
`<DW>/sonuclar/hata-analizi.md` (K3.5), `<DW>/sonuclar/tahlil-tur1.md` (K4c, bağımsız yeniden hesap 39/39), `<DW>/sonuclar/karar.md` §2 ve §8 (K5 şüpheci denetim + D5),
beklenti kapıları `<DW>/sonuclar/beklenti-*.md`, teşhis `<DW>/sonuclar/beklenti-ihlali-k3-v3-cora-gcn.md`. Yeni deney partisi yok → yeni denetçi koşumu gerekmez.

## Açık KIRMIZI bulgu: 0

## Kabul edilmiş bulgular (makalede beyan edilecek — sınırlılık / protokol)
| Kural | Ölçülen | Beklenen | Kaynak | Karar |
|---|---|---|---|---|
| I-aşırı etki | (i) [X‖AX] Pearson_val 0.90 (literatürün ~2.5 katı) | gerçek veride ≤ 0.36 (Zheng 2024 Ek D.9) | evidence E-*abl-i*; literature.md §2 | Keşif statüsü (Aile-K), "kat" iddiası yazılmaz; aynı kurulumda rakip Pearson 0.56 bağlamı verilir; bağımsız yeniden uygulama yok → Sınırlılık |
| I-kör olmayan test | Δ*_test K3/K3.5'te görüldü | kör test | ANALIZ-PLANI §0, k5_test_ozet.json | Sonuçların test kısmında beyan |
| S-mimari/Planetoid | GCN-Cora test 69.1 < Kipf 81.5 | referans GCN aynı split 78.5–82.5 | beklenti-ihlali-k3-v3-cora-gcn.md | Teşhisli (mimari + L=1); Sınırlılık |
| D-güç | n=19'da H02 gücü 0.08 | — | tahlil-tur1/guc_analizi.csv | Negatif sonucun yorumu: "ayırt edilemiyor", "daha iyi değil" DEĞİL |
| S-determinizm | BLAS/pinv ±0.03 ρ | deterministik | gunluk arıza tablosu | ρ iki ondalık |

## Şef düzeltmeleri (Faz 2 bulgusu)
- "Planetoid hedefi yarıdan fazla küçülüyor" → "%49–75" (cora %49, citeseer/pubmed %75; ort. %60).
- "%80 güç ≈ 450 graf" → "400–600 graf (ara değer ≈ 470; Holm ≈ 640)".
