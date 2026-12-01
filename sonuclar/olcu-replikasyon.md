# Rakip Ölçü Replikasyonu (K3-A) — tam etiket modu
*2026-10-14 23:50* · üretici: `scripts/olcu_replikasyon.py` · veri: `sonuclar/olculer_tam.csv` (`scripts/homofili_olculer.py --mod tam`)

**Özet:** 99 kontrol → YEŞİL **95** · SARI 0 · KIRMIZI 4. M5 (4 ondalık, ±0.0005) ve T5 (2 ondalık, ±0.005) kontrollerinin tamamı YEŞİL; KIRMIZI'ların hepsi klasik Geom-GCN setlerinde (Z5/P4) ve önişleme farkıdır (teşhis aşağıda).

## Çıpa §3c K1 kapı satırları
| graf | ölçü | bizim | literatür | tolerans | karar |
|---|---|---|---|---|---|
| roman-empire | h_adj | -0.0468 | -0.0468 (M5) | ±0.0005 | YEŞİL |
| questions | h_edge | 0.8396 | 0.8396 (M5) | ±0.0005 | YEŞİL |
| tolokers | h_class | 0.1801 | 0.1801 (M5) | ±0.0005 | YEŞİL |
| roman-empire | li_edge | 0.1101 | 0.11 (T5) | ±0.005 | YEŞİL |
| cora | li_edge | 0.5904 | 0.59 (T5) | ±0.005 | YEŞİL |

## Konvansiyon kararları (teşhisten)
- **h_node**: izole (derecesi 0) düğümler ortalamaya GİRMEZ. DGL/PyG konvansiyonu (izole → 0) M5 ile citeseer (48 izole) 0.7062 vs 0.7166, computers (281) 0.7853 vs 0.8017, photo (115) 0.8365 vs 0.8493 verdi (KIRMIZI); izolesiz tanım üçünü de 4 ondalık eşledi. DGL/PyG değeri `h_node_dgl` olarak ayrıca yazılır (PyG ile fark 0).
- **li_node**: ξ düğümü yalnız derecesi>0 düğümlerden örneklenir (tanım gereği; izole düğümün komşusu yok). DGL birebir (`li_node_dgl`) amazon-computers'ta 0.6253 (T5 0.62 → SARI); izolesiz 0.6236 (YEŞİL).
- **Graf standardı**: öz-döngü kaldırılır, yönsüzleştirilir (= Platonov `dgl.to_bidirected`; M5 kenar sayılarıyla aynı).

## Tüm kontroller
| graf | ölçü | bizim | literatür | fark | tol | durum | kaynak |
|---|---|---|---|---|---|---|---|
| roman-empire | h_edge | 0.0469 | 0.0469 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| roman-empire | h_node | 0.0460 | 0.0460 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| roman-empire | h_class | 0.0208 | 0.0208 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| roman-empire | h_adj | -0.0468 | -0.0468 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| roman-empire | h_unb | -0.4913 | -0.4913 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-ratings | h_edge | 0.3804 | 0.3804 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-ratings | h_node | 0.3757 | 0.3757 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-ratings | h_class | 0.1266 | 0.1266 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-ratings | h_adj | 0.1402 | 0.1402 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-ratings | h_unb | 0.2769 | 0.2769 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| minesweeper | h_edge | 0.6828 | 0.6828 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| minesweeper | h_node | 0.6829 | 0.6829 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| minesweeper | h_class | 0.0094 | 0.0094 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| minesweeper | h_adj | 0.0094 | 0.0094 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| minesweeper | h_unb | 0.0145 | 0.0145 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| tolokers | h_edge | 0.5945 | 0.5945 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| tolokers | h_node | 0.6344 | 0.6344 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| tolokers | h_class | 0.1801 | 0.1801 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| tolokers | h_adj | 0.0926 | 0.0926 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| tolokers | h_unb | 0.1016 | 0.1016 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| questions | h_edge | 0.8396 | 0.8396 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| questions | h_node | 0.8980 | 0.8980 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| questions | h_class | 0.0790 | 0.0790 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| questions | h_adj | 0.0207 | 0.0207 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| questions | h_unb | 0.0583 | 0.0583 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| cora | h_edge | 0.8100 | 0.8100 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| cora | h_node | 0.8252 | 0.8252 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| cora | h_class | 0.7657 | 0.7657 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| cora | h_adj | 0.7711 | 0.7711 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| cora | h_unb | 0.9200 | 0.9200 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| citeseer | h_edge | 0.7355 | 0.7355 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| citeseer | h_node | 0.7166 | 0.7166 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| citeseer | h_class | 0.6267 | 0.6267 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| citeseer | h_adj | 0.6707 | 0.6707 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| citeseer | h_unb | 0.8520 | 0.8520 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| pubmed | h_edge | 0.8024 | 0.8024 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| pubmed | h_node | 0.7924 | 0.7924 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| pubmed | h_class | 0.6641 | 0.6641 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| pubmed | h_adj | 0.6860 | 0.6860 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| pubmed | h_unb | 0.7653 | 0.7653 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| coauthor-cs | h_edge | 0.8081 | 0.8081 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| coauthor-cs | h_node | 0.8320 | 0.8320 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| coauthor-cs | h_class | 0.7547 | 0.7547 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| coauthor-cs | h_adj | 0.7845 | 0.7845 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| coauthor-cs | h_unb | 0.9582 | 0.9582 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| coauthor-physics | h_edge | 0.9314 | 0.9314 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| coauthor-physics | h_node | 0.9153 | 0.9153 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| coauthor-physics | h_class | 0.8474 | 0.8474 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| coauthor-physics | h_adj | 0.8724 | 0.8724 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| coauthor-physics | h_unb | 0.9480 | 0.9480 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-computers | h_edge | 0.7772 | 0.7772 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-computers | h_node | 0.8017 | 0.8017 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-computers | h_class | 0.7002 | 0.7002 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-computers | h_adj | 0.6823 | 0.6823 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-computers | h_unb | 0.9055 | 0.9055 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-photo | h_edge | 0.8272 | 0.8272 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-photo | h_node | 0.8493 | 0.8493 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-photo | h_class | 0.7722 | 0.7722 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-photo | h_adj | 0.7850 | 0.7850 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| amazon-photo | h_unb | 0.9329 | 0.9329 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| actor | h_edge | 0.2167 | 0.2167 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| actor | h_node | 0.2199 | 0.2199 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| actor | h_class | 0.0064 | 0.0064 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| actor | h_adj | 0.0028 | 0.0028 | -0.0000 | ±0.0005 | YEŞİL | M5 |
| actor | h_unb | 0.0053 | 0.0053 | +0.0000 | ±0.0005 | YEŞİL | M5 |
| roman-empire | li_edge | 0.1101 | 0.11 | +0.0001 | ±0.005 | YEŞİL | T5 |
| roman-empire | li_node | 0.1123 | 0.11 | +0.0023 | ±0.005 | YEŞİL | T5 |
| amazon-ratings | li_edge | 0.0398 | 0.04 | -0.0002 | ±0.005 | YEŞİL | T5 |
| amazon-ratings | li_node | 0.0387 | 0.04 | -0.0013 | ±0.005 | YEŞİL | T5 |
| minesweeper | li_edge | 0.0001 | 0.00 | +0.0001 | ±0.005 | YEŞİL | T5 |
| minesweeper | li_node | 0.0001 | 0.00 | +0.0001 | ±0.005 | YEŞİL | T5 |
| tolokers | li_edge | 0.0066 | 0.01 | -0.0034 | ±0.005 | YEŞİL | T5 |
| tolokers | li_node | 0.0180 | 0.02 | -0.0020 | ±0.005 | YEŞİL | T5 |
| questions | li_edge | 0.0007 | 0.00 | +0.0007 | ±0.005 | YEŞİL | T5 |
| questions | li_node | 0.0074 | 0.01 | -0.0026 | ±0.005 | YEŞİL | T5 |
| cora | li_edge | 0.5904 | 0.59 | +0.0004 | ±0.005 | YEŞİL | T5 |
| cora | li_node | 0.6138 | 0.61 | +0.0038 | ±0.005 | YEŞİL | T5 |
| citeseer | li_edge | 0.4508 | 0.45 | +0.0008 | ±0.005 | YEŞİL | T5 |
| citeseer | li_node | 0.4457 | 0.45 | -0.0043 | ±0.005 | YEŞİL | T5 |
| pubmed | li_edge | 0.4093 | 0.41 | -0.0007 | ±0.005 | YEŞİL | T5 |
| pubmed | li_node | 0.3954 | 0.40 | -0.0046 | ±0.005 | YEŞİL | T5 |
| coauthor-cs | li_edge | 0.6467 | 0.65 | -0.0033 | ±0.005 | YEŞİL | T5 |
| coauthor-cs | li_node | 0.6844 | 0.68 | +0.0044 | ±0.005 | YEŞİL | T5 |
| coauthor-physics | li_edge | 0.7222 | 0.72 | +0.0022 | ±0.005 | YEŞİL | T5 |
| coauthor-physics | li_node | 0.7637 | 0.76 | +0.0037 | ±0.005 | YEŞİL | T5 |
| amazon-computers | li_edge | 0.5279 | 0.53 | -0.0021 | ±0.005 | YEŞİL | T5 |
| amazon-computers | li_node | 0.6236 | 0.62 | +0.0036 | ±0.005 | YEŞİL | T5 |
| amazon-photo | li_edge | 0.6662 | 0.67 | -0.0038 | ±0.005 | YEŞİL | T5 |
| amazon-photo | li_node | 0.7208 | 0.72 | +0.0008 | ±0.005 | YEŞİL | T5 |
| actor | li_edge | 0.0002 | 0.00 | +0.0002 | ±0.005 | YEŞİL | T5 |
| actor | li_node | 0.0023 | 0.00 | +0.0023 | ±0.005 | YEŞİL | T5 |
| texas | h_edge | 0.0609 | 0.11 | -0.0491 | ±0.005 | KIRMIZI | Z5 |
| texas | h_node | 0.0567 | 0.06 | -0.0033 | ±0.005 | YEŞİL | P4 |
| wisconsin | h_edge | 0.1778 | 0.21 | -0.0322 | ±0.005 | KIRMIZI | Z5 |
| wisconsin | h_node | 0.1552 | 0.16 | -0.0048 | ±0.005 | YEŞİL | P4 |
| cornell | h_edge | 0.1227 | 0.30 | -0.1773 | ±0.005 | KIRMIZI | Z5 |
| cornell | h_node | 0.1110 | 0.11 | +0.0010 | ±0.005 | YEŞİL | P4 |
| actor | h_edge | 0.2167 | 0.22 | -0.0033 | ±0.005 | YEŞİL | Z5 |
| actor | h_node | 0.2199 | 0.24 | -0.0201 | ±0.005 | KIRMIZI | P4 |

## KIRMIZI/SARI teşhisi (belirti → hipotez → test → kök neden)
- **texas h_edge** (0.0609 vs 0.11, Z5): Z5 ham yönlü + öz-döngülü Geom-GCN grafında hesaplanmış: aynı formülle ham grafta 0.1077 → 0.11 (eşleşir). Bizim standart: öz-döngüsüz, yönsüz (Platonov dgl.to_bidirected protokolü) → 0.0609.
- **wisconsin h_edge** (0.1778 vs 0.21, Z5): Aynı önişleme farkı: ham yönlü + öz-döngülü 0.1961 (≈0.20), standart 0.1778. Kalan 0.01 Geom-GCN veri sürümü farkı.
- **cornell h_edge** (0.1227 vs 0.30, Z5): Ham yönlü + öz-döngülü 0.1309; Z5'in 0.30'u hiçbir önişleme varyantıyla (yönlü/yönsüz × öz-döngü) üretilemedi → H2GCN tablosunun farklı Cornell sürümü (çıpa §7-9 'kenar sayısı farkları'). Formül hatası değil.
- **actor h_node** (0.2199 vs 0.24, P4): P4 (Pei 2020 β) 0.24; ham yönlü öz-döngülü izolesiz 0.2247, yönsüz 0.2199–0.2220. M5 actor h_node 0.2199 ile birebir (YEŞİL) → fark Geom-GCN orijinal önişlemesi; bizim değer güncel literatürle (M5) tutarlı.

## PyG çapraz kontrolü (`torch_geometric.utils.homophily`, PyG 2.8.1)
57 (graf, ölçü) çifti; maks |bizim − PyG| = **0.0e+00** (h_edge, h_node_dgl, h_class=edge_insensitive).

## Kaynaklar
M5 = Mironov & Prokhorenkova 2025, PMLR 269, Tablo 5 · T5 = Platonov vd. 2023 NeurIPS, Ek Tablo 5 · Z5 = Zhu vd. 2020 (H2GCN) Tablo 5 · P4 = Pei vd. 2020 (Geom-GCN) Tablo 4. h_agg, h_KR, h_GNB, filtered chameleon/squirrel ve WikiCS için kaynaklı literatür değeri yok (çıpa §3a) → kıyas yapılmadı, değerler `kaynak: türetilmiş`.

## Train-modu notu (`olculer_train.csv`)
Etiket-yapı ölçüleri train düğümlerinin indüklenmiş altgrafında hesaplanır. Planetoid `random20` split'lerinde (20/sınıf) bu altgraf neredeyse kenarsızdır: cora 10–25, citeseer 3–7, pubmed 0–4 kenar (pubmed'de 58 NaN). Bu graflarda train-modu h_edge…h_unb öngörücü olarak kullanılamaz; h_agg/h_KR/h_GNB (tüm yapı + train etiketi) tanımlıdır. WikiCS 439–561 kenar (sınırda). Şef/K4 kararı: Planetoid için `strat602020` şeması veya bu ölçülerin Planetoid'de dışlanması.
