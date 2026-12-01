# Beklenti Kapısı — kuyruk `h05-planetoid` aşama 3 → **GEÇTİ**
*2026-10-19 17:31* · metrik `val_score` (max) · beklenti: `h05-planetoid.beklenti.json` · 45 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H05-602020-cora-resnet | 5 | 74.21 | 73.06, 75.09, 74.17, 75.65, 73.06 | 45.2 |
| H05-602020-cora-gcn | 5 | 86.9 | 85.98, 88.19, 87.27, 87.82, 85.24 | 31.2 |
| H05-602020-cora-sage | 5 | 88.08 | 86.9, 88.93, 88.93, 88.19, 87.45 | 84.4 |
| H05-602020-citeseer-resnet | 5 | 72.58 | 72.82, 72.82, 71.17, 73.27, 72.82 | 56.3 |
| H05-602020-citeseer-gcn | 5 | 75.68 | 76.73, 76.13, 75.38, 75.68, 74.47 | 38.8 |
| H05-602020-citeseer-sage | 5 | 75.86 | 76.73, 75.83, 75.38, 75.83, 75.53 | 97.1 |
| H05-602020-pubmed-resnet | 5 | 87.92 | 88.26, 88.44, 87.3, 88.77, 86.82 | 178.2 |
| H05-602020-pubmed-gcn | 5 | 88.23 | 88.51, 89.07, 87.53, 88.67, 87.35 | 85.5 |
| H05-602020-pubmed-sage | 5 | 89.52 | 90.04, 90.04, 89.12, 89.5, 88.92 | 441.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | H05-602020-cora-resnet: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05-602020-cora-gcn: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05-602020-cora-sage: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05-602020-citeseer-resnet: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05-602020-citeseer-gcn: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05-602020-citeseer-sage: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05-602020-pubmed-resnet: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05-602020-pubmed-gcn: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05-602020-pubmed-sage: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | H05-602020-cora-resnet: ort 74.21 ∈ [65, 88] (H05 kartı: Zhu 2020 T5 MLP ±8) |
| 🟢 OK | aralik | H05-602020-cora-gcn: ort 86.9 ∈ [75, 92] (H05 kartı: Zhu 2020 T5 GCN ±8) |
| 🟢 OK | aralik | H05-602020-cora-sage: ort 88.08 ∈ [78, 92] (H05 kartı: Zhu 2020 T5 SAGE ±8) |
| 🟢 OK | aralik | H05-602020-citeseer-resnet: ort 72.58 ∈ [62, 80] (H05 kartı: Zhu 2020 T5 MLP ±8) |
| 🟢 OK | aralik | H05-602020-citeseer-gcn: ort 75.68 ∈ [63, 82] (H05 kartı: Zhu 2020 T5 GCN ±8) |
| 🟢 OK | aralik | H05-602020-citeseer-sage: ort 75.86 ∈ [65, 82] (H05 kartı: Zhu 2020 T5 SAGE ±8) |
| 🟢 OK | aralik | H05-602020-pubmed-resnet: ort 87.92 ∈ [82, 92] (H05 kartı: Zhu 2020 T5 MLP ±8) |
| 🟢 OK | aralik | H05-602020-pubmed-gcn: ort 88.23 ∈ [80, 91] (H05 kartı: Zhu 2020 T5 GCN ±8) |
| 🟢 OK | aralik | H05-602020-pubmed-sage: ort 89.52 ∈ [83, 92] (H05 kartı: Zhu 2020 T5 SAGE ±8) |
| 🟢 OK | yon_vs | H05-602020-cora-sage vs H05-602020-cora-resnet: yönlü fark +13.87, beklenen + (en az 0.0) |
| 🟢 OK | tavan | H05-602020-cora-sage vs H05-602020-cora-resnet: kazanç +13.87 ≤ tavan 30.0  |
| 🟢 OK | tavan | H05-602020-cora-gcn vs H05-602020-cora-resnet: kazanç +12.69 ≤ tavan 30.0  |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s1 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s1 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s1 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s2 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s2 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s2 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s3 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s3 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s3 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s4 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s4 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s4 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-resnet/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-gcn/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-sage/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-resnet/s1 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-gcn/s1 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-sage/s1 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-resnet/s2 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-gcn/s2 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-sage/s2 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-resnet/s3 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-gcn/s3 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-sage/s3 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-resnet/s4 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-gcn/s4 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-sage/s4 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-resnet/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-gcn/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-sage/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-resnet/s1 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-gcn/s1 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-sage/s1 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-resnet/s2 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-gcn/s2 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-sage/s2 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-resnet/s3 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-gcn/s3 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-sage/s3 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-resnet/s4 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-gcn/s4 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-sage/s4 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s0 egitim_sure_sn=34.19 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s0 egitim_sure_sn=20.47 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s0 egitim_sure_sn=74.64 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s1 egitim_sure_sn=34.94 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s1 egitim_sure_sn=18.69 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s1 egitim_sure_sn=70.18 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s2 egitim_sure_sn=32.84 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s2 egitim_sure_sn=18 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s2 egitim_sure_sn=70.15 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s3 egitim_sure_sn=32.78 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s3 egitim_sure_sn=20.03 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s3 egitim_sure_sn=73.84 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s4 egitim_sure_sn=34.54 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s4 egitim_sure_sn=19.82 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s4 egitim_sure_sn=73.89 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-resnet/s0 egitim_sure_sn=45.05 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-gcn/s0 egitim_sure_sn=29.68 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-sage/s0 egitim_sure_sn=89.21 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-resnet/s1 egitim_sure_sn=45.21 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-gcn/s1 egitim_sure_sn=29.9 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-sage/s1 egitim_sure_sn=89.39 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-resnet/s2 egitim_sure_sn=45.1 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-gcn/s2 egitim_sure_sn=27.67 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-sage/s2 egitim_sure_sn=86 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-resnet/s3 egitim_sure_sn=43.41 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-gcn/s3 egitim_sure_sn=27.56 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-sage/s3 egitim_sure_sn=84.78 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-resnet/s4 egitim_sure_sn=43.3 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-gcn/s4 egitim_sure_sn=27.63 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-citeseer-sage/s4 egitim_sure_sn=84.71 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-resnet/s0 egitim_sure_sn=168.4 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-gcn/s0 egitim_sure_sn=77.63 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-sage/s0 egitim_sure_sn=433.9 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-resnet/s1 egitim_sure_sn=168.6 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-gcn/s1 egitim_sure_sn=77.65 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-sage/s1 egitim_sure_sn=433.6 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-resnet/s2 egitim_sure_sn=168.4 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-gcn/s2 egitim_sure_sn=77.73 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-sage/s2 egitim_sure_sn=434.3 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-resnet/s3 egitim_sure_sn=168.4 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-gcn/s3 egitim_sure_sn=77.76 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-sage/s3 egitim_sure_sn=433.8 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-resnet/s4 egitim_sure_sn=168.1 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-gcn/s4 egitim_sure_sn=77.65 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | H05-602020-pubmed-sage/s4 egitim_sure_sn=433.8 ∈ [1,1800] |
| 🟢 OK | min_kosum | 45 başarılı koşum (en az 45) |
