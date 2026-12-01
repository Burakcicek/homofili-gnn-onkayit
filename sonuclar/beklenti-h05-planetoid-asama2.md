# Beklenti Kapısı — kuyruk `h05-planetoid` aşama 2 → **GEÇTİ**
*2026-10-19 16:00* · metrik `val_score` (max) · beklenti: `h05-planetoid.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H05-602020-cora-resnet | 1 | 73.06 | 73.06 | 40.0 |
| H05-602020-cora-gcn | 1 | 85.98 | 85.98 | 26.7 |
| H05-602020-cora-sage | 1 | 86.9 | 86.9 | 77.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | H05-602020-cora-resnet: ort 73.06 ∈ [65, 88] (H05 kartı (ön-kayıt): Zhu vd. 2020 T5 MLP cora ±8) |
| 🟢 OK | aralik | H05-602020-cora-gcn: ort 85.98 ∈ [75, 92] (H05 kartı (ön-kayıt): Zhu vd. 2020 T5 GCN cora ±8) |
| 🟢 OK | aralik | H05-602020-cora-sage: ort 86.9 ∈ [78, 92] (H05 kartı (ön-kayıt): Zhu vd. 2020 T5 GraphSAGE cora ±8) |
| 🟢 OK | yon_vs | H05-602020-cora-sage vs H05-602020-cora-resnet: yönlü fark +13.84, beklenen + (en az 0.0) |
| 🟢 OK | tavan | H05-602020-cora-sage vs H05-602020-cora-resnet: kazanç +13.84 ≤ tavan 30.0  |
| 🟢 OK | tavan | H05-602020-cora-gcn vs H05-602020-cora-resnet: kazanç +12.92 ≤ tavan 30.0  |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s0 n_train=1626 ∈ [1626,1626] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s0 n_train=1626 ∈ [1626,1626] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s0 n_train=1626 ∈ [1626,1626] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s0 egitim_sure_sn=32.52 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s0 egitim_sure_sn=17.98 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s0 egitim_sure_sn=69.84 ∈ [1,600] |
| 🟢 OK | sure_orani | H05-602020-cora-gcn/H05-602020-cora-resnet süre oranı 0.67 ≤ 4.0 |
| 🟢 OK | sure_orani | H05-602020-cora-sage/H05-602020-cora-resnet süre oranı 1.94 ≤ 4.0 |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
