# Rakip Kurulumu (K3) — 7.6 Homofili

*rakip-kurucu · 2026-10-14/15 · makine: DESKTOP-CHHMEEM, Windows 10, GTX 1650 Ti 4 GB (sürücü 512.89), i7-10750H, 15.8 GB RAM*
*Ortam: `env/.venv` (python 3.12.10, torch 2.7.1+cu118, torch_geometric 2.8.1) — `env/KURULUM.md`.*

Rakip iki katmanlıdır: **(A) ölçüler** (h_edge, h_node, h_class, h_adj, LI_edge/LI_node, h_unb, h_agg, h_KR, h_GNB) ve
**(B) modeller** (Platonov vd. ICLR 2023 yapılandırmasında ResNet/GCN/SAGE/GAT; hedef değişken Δ = GNN − ResNet).

---

## 1. Resmî kod ve pin (R1)

| Depo | Commit | Not |
|---|---|---|
| https://github.com/yandex-research/heterophilous-graphs | `a431395582e929d88271309716bea4fe24ce6318` (2023-03-07, "initial commit", tek commit, MIT) | `rakip/heterophilous-graphs/` — **dokunulmadı** (R2); `YAMALAR.md` gerekmedi |
| https://github.com/SitaoLuan/When-Do-GNNs-Help | `399b09a424cee88f561c742047770bbc432d1f4f` | h_agg / KR / GNB referansı (kaynaktan okundu, klonlanmadı) |
| DGL `python/dgl/homophily.py`, `label_informativeness.py` (master) | — | h_edge/h_node/h_class/h_adj/LI referansı (birebir taşındı) |

```powershell
# kopyala-çalıştır (proje kökünden)
$git = "C:\Program Files\Git\cmd\git.exe"
$ws  = "deney_workspace\7-6-homofili"
& $git clone https://github.com/yandex-research/heterophilous-graphs.git "$ws\rakip\heterophilous-graphs"
& $git -C "$ws\rakip\heterophilous-graphs" checkout a431395582e929d88271309716bea4fe24ce6318
& $git -C "$ws\rakip\heterophilous-graphs" log -1 --format="%H %ad %s"   # a431395… initial commit
```

## 2. DGL kararı → PyG portu

Resmî kod DGL ister (`environment.yml`: dgl-cuda11.7). Denenen (2026-10-14):
- `https://data.dgl.ai/wheels/torch-2.4/cu118/repo.html` ve `torch-2.3/cu118`: **win_amd64 tekerleği yok** (yalnız Linux).
- `https://data.dgl.ai/wheels/cu118/repo.html`: `dgl-2.2.1+cu118-cp312-win_amd64` var → ana venv'e DOKUNMADAN scratch hedef
  dizine kuruldu (`pip install --no-deps --target`), torch 2.7.1 ile `import dgl` →
  `FileNotFoundError: Cannot find DGL C++ graphbolt library … graphbolt_pytorch_2.7.1.dll`. DGL'nin son Windows sürümü torch ≤2.3.
- Karar: **kurulamaz** → resmî mimariyi birebir taşıyan port: `scripts/rakip_model.py` (+ eğitim döngüsü `scripts/rakip_kos.py`).
  Ana venv'e paket EKLENMEDİ → `env/requirements.lock` değişmedi (DGL yalnız scratch'te denendi).
- (Yedek yol, gerekmedi: ayrı venv'de torch 2.3.1+cu118 + dgl 2.2.1 ile resmî `train.py`'yi doğrudan koşmak; replikasyon
  kapısı KIRMIZI çıkarsa portu doğrulamak için önerilir.)

### Port ↔ resmî kod eşlemesi
| Resmî (a431395) | Port | Eşdeğerlik |
|---|---|---|
| `model.Model` (input_linear → dropout → GELU → L×residual → out LayerNorm → out linear) | `rakip_model.Model` | birebir |
| `modules.ResidualModuleWrapper` (x + module(LN(x))) | aynı | birebir |
| `FeedForwardModule` (lin → drop → GELU → lin → drop; hidden_dim_multiplier=1) | aynı | birebir |
| `GCNModule`: öz-döngülü grafta 1/sqrt(d_u d_v) (out-degree) `u_mul_e_sum` → FFN | CSR SpMM `D^-1/2 (A+I) D^-1/2` | birim test fark 1.2e-7 |
| `SAGEModule`: cat[x, `copy_u_mean`] → FFN(in×2) | CSR SpMM `D^-1 A` (izole → 0) | birim test fark 1.2e-7 |
| `GATModule`: lin; `u_add_v`(a_u, a_v) → LeakyReLU 0.2 → `edge_softmax` (hedef); `reshape(-1, head_dim, H)` (aralıklı başlık); `u_mul_e_sum` → FFN | PyG `softmax(index=dst)` + başlık başına CSR SpMM; alfa gradyanı parçalı özel autograd `_EdgeSpmm` | ileri 3e-8, grad_x 5e-7, grad_alpha 0 |
| `datasets.Dataset`: `dgl.to_bidirected`; GCN/GAT için `add_self_loop`; ikili → num_targets=1, BCE, ROC AUC | `veri_yukle.standardize` (öz-döngü sil + yönsüzleştir) + port içinde öz-döngü | aynı graf |
| `train.py`: AdamW(lr 3e-5, wd 0), sabit lr, 1000 adım, her adım tam-graf eval, en iyi val (kesin `>`) adımındaki test | `rakip_kos.egit` | birebir (aşağıdaki farklar hariç) |
| `utils.get_parameter_groups` | aynı | birebir |

Yalnız-hız/bellek değişiklikleri (matematik aynı, testle doğrulandı): (i) seyrek girdi (yoğunluk < %5: chameleon-f, squirrel-f,
cora, citeseer, texas, actor, coauthor-cs/physics) `sparse.mm(x, W^T)+b`; (ii) CSR komşuluk (tolokers SpMM 5.5× hızlı);
(iii) OOM olursa artık-blok aktivasyon checkpointing (RNG korunur; minesweeper GAT L2: checkpoint'li/siz val 79.93 = 79.93,
test 79.39 = 79.39). Aynı seed iki kez → bit-bit aynı sonuç (tolokers GAT val 72.85 ×2, roman-empire GAT 57.46 ×2);
farklı split → farklı sonuç (minesweeper GAT split0 79.93 vs split1 83.30) → R5 sağlanıyor.

## 3. Protokol eşlemesi ve farkları (R3)

| Ayar | Platonov (makale Ek A + `train.py`) | Bizim | Fark / gerekçe / beklenen etki |
|---|---|---|---|
| hidden / heads / dropout / norm | 512 / 8 / 0.2 / LayerNorm | aynı | — |
| optimizer / lr / wd / warmup | AdamW / 3e-5 / 0 / 0 | aynı | — |
| adım | 1000, her adım eval, en iyi val adımı | aynı (**kısaltma yok**) | — |
| AMP | kapalı (varsayılan) | kapalı | — |
| seed | `torch.manual_seed(0)` bir kez; 10 run aynı süreçte ardışık | her (graf, model, split) ayrı süreç, `manual_seed(split)` | Başlatma/dropout RNG akışı farklı; beklenen etki split-varyansı mertebesinde, sistematik değil |
| katman sayısı | (graf, model) başına {1..5}, 10-split ORT val ile | §4 kuralı (split-0 val taraması) | Tek-split seçim gürültülü; taranmayan graflarda graf-özel ayar yok → o graflarda GNN/ResNet hafif zayıflayabilir (tüm modellere AYNI kural; M3) |
| split (5 yeni set + filtered) | npz içindeki 10 maske | aynı npz maskeleri (PyG `HeterophilousGraphDataset` / `_read_platonov_npz`) | — |
| split (diğer graflar) | Platonov'da yok | `data_manifest.md` varsayılanları: Planetoid `random20`, WebKB/Actor geom-gcn, Amazon/Coauthor `strat602020`, WikiCS resmî (ilk 10/20) | Etiket oranı aileler arası farklı (Planetoid ~%5) → Δ'yı karıştırır (manifest Belirsizlikler) |
| train metriği | her adım hesaplanır (yalnız log) | hesaplanmaz | seçime etkisi yok |
| mesaj geçirme | DGL | torch.sparse CSR / özel autograd | kayan-nokta toplama sırası (≤5e-7) |
| metrik | ikili: ROC AUC (sklearn, logit), çok sınıflı: accuracy | aynı | — |

## 4. Katman sayısı kararı

Repo/makale seçilmiş katman sayısını **raporlamıyor** (`notebooks/results.ipynb`: `best_num_layers = argmax(mean val)` her
(veri, model) için; `scripts/run_all_experiments.sh` tüm L∈{1..5}'i koşar). Bütçe nedeniyle (§6) ön-kayıtlı kural
(`rakip_kos.secim_katman`, koşumdan önce yazıldı):
- **roman-empire, minesweeper:** aşama 2'de 4 model × L∈{1..5} × split 0 taranır; L* = argmax val (eşitlikte küçük L).
- **Diğer 17 graf:** model başına, iki tarama grafındaki val pişmanlığının (max_L val − val(L)) ortalamasını en küçük yapan L.
- Yalnız val okunur; tarama eksikse koşum HATA verir (sessiz varsayılan yok). Seçim gerekçesi her koşumun `run_info.json` ve
  `stdout.log`'unda.
- Risk: iki tarama grafı da derinlik seven heterofilik graflar → diğer graflarda L büyük (4–5) seçilebilir; süre üst sınıra yakın.

## 5. Ölçüm: süre ve bellek (GTX 1650 Ti, kararlı durum, CSR/seyrek-girdi sonrası)

| Kombinasyon (L=5) | s/adım | 1000 adım | tepe VRAM |
|---|---|---|---|
| roman-empire ResNet | 0.30 | ~5.2 dk | 1.27 GB |
| roman-empire GCN / SAGE / GAT | 0.33 / 0.47 / 0.64 | 5.9 / 8.2 / 10.9 dk | 1.28 / 1.55 / 1.82 GB |
| tolokers (1.04M kenar) SAGE / GAT | 0.37 / 1.10 | 6.6 / 19 dk | 0.84 / 1.73 GB |
| coauthor-physics ResNet / GAT (8415 öznitelik) | 0.68 / ~1.5 | 11.5 / ~26 dk | 1.94 / 2.97 GB |
| questions GAT (49k düğüm) | 2.0 (checkpointing) | ~33 dk | OOM → 1.61 GB checkpoint ile |
| minesweeper (10k) 4 model | 0.1–0.3 | 2–5 dk | ≤1.3 GB |

Düşürülen kombinasyon: **yok** (hepsi 4 GB'a sığıyor; questions GAT otomatik checkpointing ile).
Süreç başına sabit ek yük ~10–15 sn (torch + veri yükleme).

## 6. Kuyruk ve süre tahmini (şef başlatır)

Kuyruk: `kuyruk/k3-baseline.jsonl` (825 satır) · beklenti: `kuyruk/k3-baseline.beklenti.json` (satırlardan önce yazıldı) ·
yazıcı: `scripts/kuyruk_k3_yaz.py` (her satır `SK/kuyruk.py ekle`, `--gpu-zorunlu`, `--zaman-siniri-dk` = 3× tahmin, `--kural`).

| Aşama | Satır | İçerik | Tahmin |
|---|---|---|---|
| 1 duman | 9 | roman-empire + minesweeper × 4 model, split 0, 50 adım, L5; questions GAT L5 50 adım (OOM→checkpoint yolu) | ~7 dk |
| 2 ön-uçuş | 56 | 40 katman taraması + 8 seçili-L split 1 (replikasyon beklentisi) + cora/texas × 4 | ~2.5–3.2 sa |
| 3 tam | 760 | 19 graf × 4 model × 10 split; sıra: roman-empire, minesweeper (tümü) → kalan 17 graf split 0–4 (maliyete göre artan) → split 5–9 | **~44 sa (L≈3) – 72 sa (L=5 üst sınır)** |

**Bütçe uyarısı:** konu kartı ≤24 hesaplama saati der; resmî protokolle (1000 adım, kısaltma YOK) aşama 3 bu GPU'da bütçeyi
aşar. Kuyruk sırası, aşama 3'ün ilk 420 satırından sonra kesilirse 19 grafın hepsinde ≥5 split (replikasyon graflarında 10)
kalacak şekilde dizildi. Graf başı tahmin (10 split, 4 model, L5, saat): physics 11.3 · questions 11.2 · amazon-ratings 5.8 ·
tolokers 5.7 · coauthor-cs 5.5 · roman-empire 5.0 · computers 4.7 · pubmed 4.6 · wikics 3.9 · photo 2.6 · minesweeper 2.4 ·
actor 1.9 · citeseer 0.9 · squirrel-f 0.9 · cora 0.7 · chameleon-f 0.4 · WebKB 3×0.2. GAT toplamın ~%35'i.

Kuyruk başlatma (şef; venv python ZORUNLU — `kosum.py --gpu-zorunlu` torch'u kuyruğu koşan yorumlayıcıda arar):
```powershell
$py = "deney_workspace\7-6-homofili\env\.venv\Scripts\python.exe"
& $py ".claude\skills\konudan-makale\scripts\kuyruk.py" --kok "deney_workspace\7-6-homofili" kos k3-baseline --kademeli --paralel 1
& $py ".claude\skills\konudan-makale\scripts\kuyruk.py" --kok "deney_workspace\7-6-homofili" izle k3-baseline --aralik 5 --asili-sn 600
```

Tek koşum (elle):
```powershell
$env:PYTHONIOENCODING='utf-8'
& $py deney_workspace\7-6-homofili\scripts\rakip_kos.py --graf roman-empire --model sage --split 0 --katman 5 --asama 3 --out <RUN_DIR>\metrics.json
```

## 7. Metrik köprüsü (`scripts/rakip_kos.py`)

`metrics.json` (düz, yüzde): `val_score`, `val_<accuracy|roc_auc>`, `test_score`, `test_<..>`,
`<onucus_>test_<acc|auc>_<model>_<graf>` (aşama 3'te önek yok → `replikasyon_kapisi.py --baseline baseline-<model>
--metrik test_acc_sage_roman_empire …`; aşama 1–2'de `onucus_`; tarama koşumlarında `_l<L>` son eki → kapıyı kirletmez),
`egitim_sure_sn`, `en_iyi_adim`, `katman`, `param_sayisi`, `gpu_tepe_bellek_mb`, `checkpointing`, `cihaz`, `alt_grup`
(val sınıf-başı doğruluk). **Test metriği şef talimatıyla metrics.json'dadır** (K3 replikasyonu için; K4 seçimleri val ile);
ayrıca `test_kilitli.json`. Diğer çıktılar: `run_info.json` (graf/model/split/katman gerekçesi), `progress.json` (her 10 adım
`adim, loss, val_score, val_en_iyi`), `preds.npz` (en iyi val adımı logit'leri + y + mask'ler). Cihaz: `cuda` yoksa rc=97
(sessiz CPU düşüşü yok).

## 8. (A) Ölçüler

```powershell
$env:PYTHONIOENCODING='utf-8'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
& $py deney_workspace\7-6-homofili\scripts\homofili_olculer.py --mod tam --is 4        # ~3 dk  -> sonuclar/olculer_tam.csv
& $py deney_workspace\7-6-homofili\scripts\homofili_olculer.py --mod train --is 8      # ~20 dk CPU (partiler: --graflar … --ek)
& $py deney_workspace\7-6-homofili\scripts\olcu_replikasyon.py                         # -> sonuclar/olcu-replikasyon.md
```
CPU işi (küçük yoğun pinv/GNB, seyrek SpMM; `hesaplama-kaynagi.md` §2). Sonuç: 99 kontrolün 95'i YEŞİL (M5'in 65'i, T5'in 26'sı
tamamı); 4 KIRMIZI klasik Geom-GCN değerlerinde önişleme farkı (teşhisli). PyG çapraz kontrolü fark 0.

## 9. Duman ve ön-kontrol sonuçları (foreground, scratch, DAMGASIZ — kapı yerine geçmez)

| Koşum | Adım | val | test | Literatür (ICLR 2023 Tablo 4, 10 split) |
|---|---|---|---|---|
| minesweeper GCN L5 split 0 | 1000 | 87.49 | **89.80** ROC AUC | 89.75 ± 0.52 |
| minesweeper SAGE L5 split 0 | 1000 | 92.78 | **94.01** | 93.51 ± 0.57 |
| minesweeper ResNet L5 split 0 | 1000 | 51.71 | **52.61** (en iyi adım 9) | 50.89 ± 1.39 |
| roman-empire ResNet / GCN / SAGE L5 split 0 | 50 | 56.3 / 38.6 / 60.8 | — | (duman; 1000 adım aşama 2'de) |
| roman-empire ResNet / GAT L5 | 200 | 64.3 / 68.4 | — | 65.88 / 80.87 (eğri hâlâ yükseliyor) |
| minesweeper ResNet / GCN / SAGE / GAT L5 | 50 | 51.7 / 76.3 / 85.7 / 84.7 | — | duman |

Üç tam koşumun üçü de tek-split değeri olarak literatür ortalamasının ±1.3σ içinde. roman-empire ve GAT için tam koşum
(>5 dk) kuyrukta (aşama 2).

## 10. Toplam süre (bu fazda harcanan)
GPU duman/hız/bellek ölçümleri ~25 dk; CPU ölçü hesapları ~30 dk (tam 3 dk + train ~25 dk). Damgalı koşum yok (scratch).
