# Replikasyon Kapısı (K3) — ÖZET: **YEŞİL** (5/5 + türetilmiş fark)
*2026-10-19 · kuyruklar k3-baseline-v2 (tarama) + v3 (aşama 2) + v4 (aşama 3, 315/315 rc=0) · argümanlar: notlar/literatur-cipa.md §3c (ön-kayıtlı)*

| Kapı | Bizim (ort ± std, n split) | Literatür | Tolerans | Karar |
|---|---|---|---|---|
| SAGE roman-empire acc | 85.73 ± 0.78 (10) | 85.74 ± 0.67 (Platonov 2023 ICLR T4) | ±1.34 | YEŞİL |
| ResNet roman-empire acc | 65.81 ± 0.40 (10) | 65.88 ± 0.38 | ±0.76 | YEŞİL |
| GCN minesweeper AUC | 89.82 ± 0.56 (10) | 89.75 ± 0.52 | ±1.04 | YEŞİL |
| ResNet minesweeper AUC | 50.74 ± 1.41 (10) | 50.89 ± 1.39 | ±2.78 | YEŞİL |
| GCN chameleon-filtered acc (yalnız bilgi) | 40.83 ± 3.57 (5) | 40.89–41.31 | ±8.24 | YEŞİL |
| Türetilmiş fark SAGE−ResNet roman-empire | 19.92 | 19.86 | ±1.54 | YEŞİL (elle; metrik anahtarı yok) |

Ölçü replikasyonu (K1): 95/99 YEŞİL, 4 KIRMIZI teşhisli (sonuclar/olcu-replikasyon.md).
Ayrıntılı tek-kapı raporları: sonuclar/replikasyon/*.md. Not: aşama-2 GCN-Cora sapması (sonuclar/beklenti-ihlali-k3-v3-cora-gcn.md) K3.5'te ele alınır.
