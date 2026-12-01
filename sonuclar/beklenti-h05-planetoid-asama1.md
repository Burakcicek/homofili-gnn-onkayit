# Beklenti Kapısı — kuyruk `h05-planetoid` aşama 1 → **GEÇTİ**
*2026-10-19 15:57* · metrik `val_score` (max) · beklenti: `h05-planetoid.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H05-602020-cora-resnet | 1 | 66.61 | 66.61 | 11.3 |
| H05-602020-cora-gcn | 1 | 83.21 | 83.21 | 9.2 |
| H05-602020-cora-sage | 1 | 84.69 | 84.69 | 11.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | H05-602020-cora-resnet: ort 66.61 ∈ [0.0, 100.0] (metrik tanımı: accuracy yüzde [0,100]) |
| 🟢 OK | aralik | H05-602020-cora-gcn: ort 83.21 ∈ [0.0, 100.0] (metrik tanımı: accuracy yüzde [0,100]) |
| 🟢 OK | aralik | H05-602020-cora-sage: ort 84.69 ∈ [0.0, 100.0] (metrik tanımı: accuracy yüzde [0,100]) |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s0 n_train=1626 ∈ [1626,1626] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s0 n_train=1626 ∈ [1626,1626] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s0 n_train=1626 ∈ [1626,1626] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-resnet/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-gcn/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | H05-602020-cora-sage/s0 kesisim=0 ∈ [0,0] |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
