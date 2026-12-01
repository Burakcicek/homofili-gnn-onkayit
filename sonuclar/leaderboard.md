# Leaderboard — Δ*(GNN − ResNet) öngörüsü, graflar arası Spearman (n = 19)

Kaynak: `sonuclar/k5_test_ozet.json` (test kilidi 2026-10-19 19:41:40; test kör değil). Kararlar yalnız val'den (ANALIZ-PLANI §6). Δρ = rakip train h_KR'a göre; p_holm = Holm-F3 (m=4) Williams/bootstrap'ın büyüğü. F5 satırları plan dışıdır.

| # | Ölçü | Aile | ρ_val | ρ_test | Δρ_val | p_holm | Karar |
|---|---|---|---|---|---|---|---|
| 1 | H02-abl (i) [X‖A·X] | F5 (keşif, karar yok) | 0.86 | 0.79 | +0.37 |  | keşif |
| 2 | H02 | F3 (ön-kayıtlı) | 0.62 | 0.57 | +0.13 | 1.00 | ÖLDÜR |
| 3 | H02-abl (ii) D⁻¹A·X | F5 (keşif, karar yok) | 0.50 | 0.53 | +0.01 |  | keşif |
| 4 | train:h_kr | rakip | 0.49 | 0.45 |  |  | — |
| 5 | H01 | F3 (ön-kayıtlı) | 0.49 | 0.54 | -0.00 | 1.00 | ÖLDÜR |
| 6 | H03 | F3 (ön-kayıtlı) | 0.42 | 0.38 | -0.07 | 1.00 | ÖLDÜR |
| 7 | tam:h_gnb | rakip | 0.38 | 0.38 |  |  | — |
| 8 | train:h_gnb | rakip | 0.32 | 0.32 |  |  | — |
| 9 | tam:h_kr | rakip | 0.27 | 0.26 |  |  | — |
| 10 | train:h_adj | rakip | 0.18 | 0.21 |  |  | — |
| 11 | tam:h_adj | rakip | 0.18 | 0.29 |  |  | — |
| 12 | train:h_edge | rakip | 0.17 | 0.21 |  |  | — |
| 13 | train:h_node | rakip | 0.15 | 0.20 |  |  | — |
| 14 | tam:h_edge | rakip | 0.15 | 0.28 |  |  | — |
| 15 | H04 | F3 (ön-kayıtlı) | 0.15 | 0.19 | -0.34 | 1.00 | ÖLDÜR |
| 16 | tam:h_node | rakip | 0.13 | 0.25 |  |  | — |
| 17 | train:h_unb | rakip | 0.11 | 0.13 |  |  | — |
| 18 | tam:h_unb | rakip | 0.09 | 0.18 |  |  | — |
| 19 | tam:h_class | rakip | 0.06 | 0.15 |  |  | — |
| 20 | train:h_class | rakip | 0.01 | 0.03 |  |  | — |
| 21 | tam:h_agg | rakip | -0.00 | 0.01 |  |  | — |
| 22 | train:li_edge | rakip | -0.01 | 0.02 |  |  | — |
| 23 | train:li_node | rakip | -0.05 | -0.02 |  |  | — |
| 24 | tam:li_edge | rakip | -0.12 | -0.12 |  |  | — |
| 25 | tam:li_node | rakip | -0.15 | -0.16 |  |  | — |
| 26 | train:h_agg | rakip | -0.25 | -0.28 |  |  | — |
