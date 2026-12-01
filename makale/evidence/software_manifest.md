# Yazılım Manifesti — homofili-gnn-onkayit (Faz 1, tam mod, standart deney workspace'i)

*Yazılım analisti, 2026-10-19. Kaynak: `deney_workspace/7-6-homofili/` (aşağıda **`<DW>`**). Bu belgede hiçbir sayı
yeniden hesaplanmadı; her sayı bir dosyadan okundu ve kaynağı satırında yazılı. Dosya:satır referansları `<DW>`'ye görelidir.
Bütünlük denetimi (bu fazda yapıldı): `karar.py` (74648289…), `ANALIZ-PLANI.md` (bdf5aba6…), `delta_graf.csv` (e2ec2fb4…),
`delta_split.csv`, `ozet.json`, `olculer_tam.csv`, `olculer_train.csv`, `homofili_olculer.py`, `veri_yukle.py`, `hata_analizi.py`,
`k5_test_ozet.json`, `k5_abl_i_denetim.json` ve `ablasyon.csv` dosyalarının sha256 değerleri `hipotezler/KILIT.md` §A/§B2/§C
kayıtlarıyla eşleşiyor (`Get-FileHash`, 2026-10-19).*

---

## Genel Bakış

- **Soru:** 19 gerçek düğüm-sınıflandırma grafında hangi homofili ölçüsü GNN − ResNet farkını (Δ\*) en iyi öngörüyor?
  Konu kartı "GNN–MLP" diyor (`konu.md`). Uygulamada MLP tabanı, Platonov vd. ICLR 2023'ün **ResNet**'idir: artık bağlantılı,
  LayerNorm'lu, graf kullanmayan FFN (`scripts/rakip_model.py:69`, `:193`).
- **K5 sonucu:** Çıkış **B: ANLAŞILDI, GEÇİLEMEDİ** (`sonuclar/karar.md` §3, satır 241–246). Önceden kaydedilmiş dört F3
  kartının (H01–H04) hiçbiri en iyi rakibi (train-modu CPM-KR, ρ_val 0.491) Holm düzeltmesinden sonra geçemiyor. Plan dışı
  ablasyon (i) [X ‖ A·X] **keşif** statüsünde.
- **Yazılımın katmanları:**
  1. *Veri:* `scripts/veri_yukle.py`, `scripts/veri_indir.py`. 19 graf, 8 aile, split şemaları; çıktı `data/data_manifest.md`.
  2. *Rakip (A) ölçüler:* `scripts/homofili_olculer.py`. 10 ölçü × {tam, train} = **20 rakip ölçü**.
  3. *Rakip (B) modeller:* `scripts/rakip_model.py` + `scripts/rakip_kos.py`. Platonov a431395'in PyG/torch.sparse portu
     (ResNet/GCN/SAGE/GAT), 1000 adımlık resmî eğitim protokolü.
  4. *Hedef ve keşif analizi (K3.5):* `scripts/hata_analizi.py`. Çıktılar `sonuclar/hata-analizi/*.csv` ve `ozet.json`.
  5. *Ön-kayıtlı karar (K4/K5):* `hipotezler/ANALIZ-PLANI.md` (bağlayıcı plan), `varyantlar/_analiz/karar.py` (tek karar
     betiği), `varyantlar/_analiz/permutasyon.py` (sızıntı testi), `hipotezler/KILIT.md` (sha256 zinciri).
  6. *Varyantlar:* `varyantlar/H01…H05/*`, `varyantlar/H02-ablasyon/*` ve K5/K6 betikleri (`varyantlar/_analiz/k5_*.py`, `k6_*.py`).
- **Koşum envanteri:** `runs/` altında **468 koşum dizini** ve ayrıca `runs/kuyruklar/` var. Kuyruk/aşama/rc dağılımı
  (config.json + .done'dan sayıldı):
  - `k3-baseline` (v1, yarım kalan kuyruk): a1 9, a2 15. Seçimde kullanılmadı.
  - `k3-baseline-v2`: a1 9 ve a2 42. Bu 42 koşumun 40'ı katman taraması.
  - `k3-baseline-v3`: a2 14.
  - `k3-baseline-v4`: a3 **315** (ana hedef).
  - `h05-planetoid`: a1 3, a2 3, a3 45.
  - Kuyruksuz CPU varyant koşumları: 12 adet rc=0 ve 1 adet rc=99 (`H02abl-permutasyon`; bayrak unutuldu, çıktı geçerli;
    `gunluk/deney-gunlugu.md` arıza tablosu, satır 82).
- **Bütçe:** ≈ 23.9 / 24 hesaplama saati, 2 / 8 tur (`gunluk/deney-gunlugu.md` "Bütçe sayacı", satır 85–91).
- **Donanım ve ortam:** tek GTX 1650 Ti 4 GB (sürücü 512.89), i7-10750H, 15.8 GB RAM, Windows 10. Yazılım: Python 3.12.10,
  torch 2.7.1+cu118, torch_geometric 2.8.1, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.0.6. AMP kullanılmadı
  (`env/ortam-yerel.md`, `env/KURULUM.md`, `env/requirements.lock`, `rakip/KURULUM.md` §1–3).

---

## Önerilen Yöntem

> **Uyarı (brief.md "Sınırlar"):** Çıkış B olduğu için "önerilen yöntem" yeni bir ölçü değildir. Önerilen şey **ön-kayıtlı,
> sızıntısız değerlendirme protokolü** ile **protokol duyarlılığı ve güç analizidir**. [X ‖ A·X] hiçbir yerde "yöntemimiz"
> diye sunulmaz. H01–H04 yöntem olarak değil, yalnız "Başarısız denemeler" bölümünde verilir.

### P1. Hedef değişken Δ\* (split-eşli, val ile GNN seçimi)
- Δ_m(g,s) = skor(m,g,s) − skor(ResNet,g,s), m ∈ {GCN, SAGE}; aynı split ve aynı küme kullanılır (`scripts/hata_analizi.py:222–229`).
- m\*(g) = argmax_m ort_s val(m,g,s). Seçim yalnız val ile yapılır (`hata_analizi.py:232–235`). Sonuç: 16 SAGE, 3 GCN
  (amazon-computers, chameleon-filtered, squirrel-filtered; `sonuclar/hata-analizi/ozet.json: gnn_secim`). Bu seçim F3
  boyunca donduruldu (ANALIZ-PLANI §2.1).
- Δ\*_val(g) = `d_best_val`, Δ\*_test(g) = `d_best_test`; ikisi de S_g üzerinden ortalanır (`hata_analizi.py:236–249`).
  Ek hedefler: Δnorm = Δ/(100 − ResNet) (`dn_*`), S1 = `d_gcn_val`, S2 = `d_sage_val` (ANALIZ-PLANI §2.2).
- S_g: roman-empire ve minesweeper için split {0..9}, diğer 17 graf için {0..4} (`karar.py:46`; `kapsam_graf_model.csv`).
- Analize giren koşum kümesi: aşama 3, rc = 0, katman taraması değil → 315 koşum (`hata_analizi.py:206`).

### P2. Sızıntı yasağı ve train-modu ölçüler
- Split s'in öngörücüsü yalnız şunları okuyabilir: X, A, `train_mask[:, s]` etiketleri, C ve metrik türü. val/test
  etiketlerini, `runs/` içeriğini ve model skorlarını okuyamaz (ANALIZ-PLANI §3.1).
- Train modunda etiket-yapı ölçüleri, train düğümlerinin indüklenmiş altgrafında hesaplanır. h_agg ve CPM ise yapı ve
  öznitelik olarak bütün grafı, etiket olarak yalnız train düğümlerini kullanır (`homofili_olculer.py:271–277`, `:280–286`).
- Graf düzeyine indirgeme: S_g üzerinde NaN-dışı ortalama. Dejenere değerler ayıklanmaz (ANALIZ-PLANI §3.2; denetim
  `karar.py:155–166`).

### P3. İstatistik (tek betik: `varyantlar/_analiz/karar.py`)
| Bileşen | Tanım | Kod |
|---|---|---|
| Spearman ρ (birincil) | ρ(x,y), ρ(z,y), r_xz; bağlarda ortalama sıra kullanılır; n < 4 ya da sabit dizi → NaN | `karar.py:70–75` |
| Graf-bootstrap | B = 5000, `default_rng(20261019)`, `idx = integers(0,n,(5000,n))`; K3.5 ile aynı matris; eşleştirilmiş; ptp = 0 olan örnek atlanır (`boot_atlanan`) | `karar.py:41–42`, `:308–309`, `:170–194` |
| Δρ | ρ(x,y) − \|ρ(z,y)\|; GA yüzdelikle (2.5/97.5); p_boot = min(1, 2·min(#≤0, #≥0)/B_geçerli) | `karar.py:186–189` |
| Williams T2 (Steiger 1980) | bağımlı korelasyonlar, sıra korelasyonlarına uygulanır, sd = n − 3, çift yönlü | `karar.py:118–128` |
| Holm (F3, m = 4) | p_(i) = max_{j≤i} min(1,(m−j+1)p_(j)); Williams ve bootstrap için ayrı ayrı; koşulmamış kart p = 1 | `karar.py:107–115`, `:282–294` |
| LOO-izotonik MAE (ikincil) | `IsotonicRegression(increasing, clip)`; rakip ve sabit tabanla birlikte | `hata_analizi.py:166–174`; `karar.py:315–318` |
| LOGO karar doğruluğu | "Δ\* > 0 ⇔ x > t"; t, dışarıda bırakılan graf hariç doğruluğu en yüksek yapan eşik; çoğunluk tabanıyla birlikte raporlanır | `hata_analizi.py:177–190`; `karar.py:321–323` |
| Aile sağlamlığı (§7-a) | 8 LOFO + {webkb_haric, planetoid_haric, webkb+planetoid_haric}; `aile_saglam` ⇔ üç altkümede Δρ > 0 ve ≥ 6/8 LOFO'da Δρ > 0 | `karar.py:197–208`, `:325–330` |
| Aile-blok bootstrap (§7-b) | 8 aile yeniden örneklenir, B = 5000 | `karar.py:211–224` |
| Split sağlamlığı (§7-c) | s = 0..4 için split-içi ρ_s; `split_saglam` ⇔ ort Δρ_s > 0 ve ≥ 4/5 split'te Δρ_s > 0 | `karar.py:227–242` |
| §7-d/e/f | 10-split ortalaması; yalnız-accuracy (16 graf); S1–S3; Pearson ve Kendall τ-b, eşleştirilmiş bootstrap | `karar.py:340–360`, `:245–256` |
| İkincil rakipler | tam h_GNB; her bootstrap örneğinde 20 ölçünün maksimumu (R-maks) | `karar.py:362–378` |
| Karar sırası (§6.3) | bütünlük → n < 17 YETERSİZ → \|ρ\| ≥ 0.80 veya LOGO = n İNCELE → ÖLDÜR ⇔ Δρ ≤ 0 veya Holm-W ≥ 0.05 veya Holm-B ≥ 0.05 → TUT | `karar.py:260–279` |
| Test koruması | `--hedef *_test` yalnız `--k5-test-kilidi-acik` ile kabul edilir | `karar.py:454–455` |
| Duman (§8-4) | K3.5'i ≤ 1e-3 farkla yeniden üretir (train h_KR ρ 0.4908, GA [−0.011, 0.825], tam h_GNB 0.3846, LOO-MAE 6.14 / 7.75) | `karar.py:399–437` → `sonuclar/karar_duman.json` |

### P4. Ön-kayıt ve bütünlük zinciri
- **KILIT** (`hipotezler/KILIT.md`, yalnız ekleme yapılır):
  - §A (15:19:39): plan, H01–H06 kartları, hedef ve rakip CSV'leri.
  - §A2: kartların ön-kayıt bölümlerinin sha256'sı.
  - §A3: Sonuç yer tutucu arşivi.
  - §B/§B2: betikler ve öngörücü CSV'leri.
  - §C: K5 test kilidi ve D5.
- **Kilit denetimi:** `karar.py:78–104`. §A dosyası değişmişse ya da silinmişse betik DURUR. Öngörücü sha256'sı KILIT'te
  yoksa da DURUR.
- **Permütasyon testi (§8-1):** `varyantlar/_analiz/permutasyon.py:26–47`, `:67–78`. Graflar roman-empire ve cora, split 0,
  seed 20261019. Kipler:
  - val ∪ test ve train-dışı permütasyon → öngörücü bit-bit aynı kalmalı;
  - train permütasyonu → öngörücü değişmeli.
- **Kod denetimi (§8-2):** yasak dizgi taraması (`runs/`, `metrics.json`, `preds.npz`, `delta_*.csv`, `test_mask`,
  `val_mask`, `hata-analizi`, `d_best_`), `permutasyon.py:50–64`.
- **Tekrarlanabilirlik (§8-5):** her öngörücü iki kez koşuldu, sha256'lar aynı (KILIT §B satır 40, 42; §B2 satır 67, 69).
  Bağımsız yeniden hesap 39/39 eşleşti (`sonuclar/tahlil-tur1/bagimsiz_yeniden_hesap.csv`).

### P5. Protokol duyarlılığı (H05, F4) ve güç analizi
- **H05:** Planetoid split şeması random20 → strat602020; tek fark budur. Mekanizma: `varyantlar/H05-planetoid-602020/kos.py:36–39`
  (REGISTRY default_scheme süreç içinde değiştirilir); `:54–61` sızıntı kesişimi denetimi; `:66–76` test anahtarları
  metrics.json'dan `test_kilitli.json`'a taşınır.
- Ölçüler H05 split'lerinde yeniden hesaplandı: `olcu.py` → `sonuclar/olculer_train_H05.csv`, `ongorucu_F3_H05.csv`.
  Tahlil: `varyantlar/_analiz/h05_tahlil.py` (`delta_tablo` :67). BULGU kuralı ANALIZ-PLANI §9'da.
- **Güç analizi** (Gauss kopulası, Spearman → Pearson dönüşümü 2·sin(πρ/6), Williams):
  - H02 için: `sonuclar/tahlil-tur1/guc_analizi.csv`, n ∈ {19 … 1000}.
  - (i) için: `varyantlar/_analiz/k5_guc_abl_i.py:27–42`; R = 4000 (`:23`), n ∈ {19,25,30,40,50,60,80,100,150} (`:24`);
    senaryolar `:50–57` → `sonuclar/k5_guc_abl_i.csv` (54 satır).

### P6. Keşif bileşeni (F5; karar yok): ablasyon (i) ve şüpheci denetim
- φ haritaları `varyantlar/H02-ablasyon/ablasyon.py:38–49`'da tanımlı; CPM akışı `:52–77`. Ablasyon dizisi:
  - **H02:** φ = [X ‖ D⁻¹A·X] (`varyantlar/H02-ego-ayrik-cpm/hesapla.py:43–47`, `:66–71`).
  - **(i):** φ = [X ‖ A·X] (`ego_A`).
  - **(ii):** φ = D⁻¹A·X (`DA`).
- Öngörücü = 100·(acc_φ − acc_X) (`hesapla.py:106–107`).
- **Şüpheci denetim:** `varyantlar/_analiz/k5_abl_i_denetim.py` (a)–(e).
  - (a) w_A = ‖(A·X)_v‖²/(‖x_v‖² + ‖(A·X)_v‖²) (`:68`); 14 karıştırıcıyla kısmi Spearman (`:92`, `:102`).
  - (b) LOFO, LOGO ve L2O (`:184–197`).
  - (c) çatallanan yollar: Holm-6 (`:221–222`), Bonferroni-12 (`:238`), merkezlenmiş max-|T| bootstrap (`:212`).
  - (d) mekanizma (`:243–256`).
  - (e) H05 protokolünde yeniden hesap (`:280`; `k5_abl_i_h05.py`).

---

## Mevcut Karşılaştırma Yöntemleri

### B1. Rakip ölçüler — 10 ölçü × {tam, train} = 20 ölçü (`scripts/homofili_olculer.py`)
| Ölçü | Kaynak (docstring) | Kod |
|---|---|---|
| h_edge | Zhu vd. 2020 §2; DGL edge_homophily | `:61–63` |
| h_node (β) | Pei vd. 2020. İzole düğümler hariç (birincil); `h_node_dgl` = izole → 0 (ek sütun, R'ye girmez) | `:66–76` |
| h_class | Lim vd. 2021 Denk. 2; DGL linkx_homophily | `:79–91` |
| h_adj | Platonov vd. 2023 NeurIPS §3; DGL adjusted_homophily | `:94–100` |
| LI_edge | Platonov vd. 2023 §4; DGL (eps = 1e-8) | `:103–114` |
| LI_node | Platonov vd. 2023 §4. İzole düğümler hariç (birincil); `li_node_dgl` ek sütun | `:117–136` |
| h_unb | Mironov & Prokhorenkova 2025 | `:139–150` |
| h_agg | Luan vd. 2022; When-Do-GNNs-Help@399b09a `similarity(...)`; kapalı form, bütün düğümler | `:159–179` |
| h_KR (CPM-KR) | Luan vd. 2023: NNGP arc-cos çekirdek regresyonu, ham A·X ile X karşılaştırılır, 100 tekrar, 500 alt örnek, Welch-t'den p-tabanlı skor; seed 1000·(s+1) | `:196–206`, `:209–243`, `:283–286` |
| h_GNB (CPM-GNB) | aynı akış, GaussianNB; seed + 1 | `:236–238` |

- PyG çapraz kontrolü (`pyg_*`, yalnız tam mod): `:268–270`.
- Ölçü replikasyonu: 99 kontrolün 95'i YEŞİL; 4 KIRMIZI önişleme farkı olarak teşhis edildi (`sonuclar/olcu-replikasyon.md`;
  `.csv` şeması: `graf,olcu,bizim,literatur,fark,tolerans,durum,kaynak`).
- **En iyi rakip (ön-kayıtlı, sabit):** train-modu h_KR (`karar.py:45`; ANALIZ-PLANI §4). ρ_val 0.491 [−0.011, 0.825],
  ρ_test 0.450 (`sonuclar/k5_test_ozet.json: rakipler`). İkincil rakip: tam h_GNB, ρ_val 0.385.

### B2. GNN/MLP model rakibi — Platonov vd. ICLR 2023 (resmî kod `a431395582e929d88271309716bea4fe24ce6318`, MIT)
- **Neden port:** DGL, Windows + torch 2.7.1'de kurulamadı (`rakip/KURULUM.md` §2). Bu yüzden yazılan
  `scripts/rakip_model.py` resmî mimariyi birebir taşıyan bir porttur (birim testlerinde fark ≤ 5e-7).
- **Mimari:**
  - `Model`: input_linear → dropout → GELU → L × pre-norm artık blok → çıkış LayerNorm → linear (`rakip_model.py:197–228`).
  - FFN (`:69–86`).
  - GCN: D^-1/2 (A+I) D^-1/2 (`:52–55`, `:89–97`).
  - SAGE: cat[x, D⁻¹A·x] (`:56–59`, `:100–109`).
  - GAT: 8 başlık; özel autograd `_EdgeSpmm` (`:121`, `:149`).
  - Artık sarmalayıcı (isteğe bağlı checkpointing) (`:175–190`).
- **Eğitim protokolü** (`scripts/rakip_kos.py`):
  - AdamW, lr 3e-5, wd 0, sabit lr; 1000 adım; hidden 512; dropout 0.2; 8 başlık (`:114–119`, `:195–196`).
  - Her adımda tam-graf değerlendirme yapılır. Rapor edilen test skoru, val'in en iyi olduğu adımınkidir (kesin `>`) (`:201–214`).
  - Kayıp: ikili sınıfta BCE (ROC AUC raporlanır), çok sınıflıda CE (accuracy) (`:160–183`).
  - Seed: `torch.manual_seed(split)`; her (graf, model, split) ayrı süreçte koşulur (`:164`, `:189`).
  - CUDA yoksa rc = 97; sessizce CPU'ya düşmez (`:132–135`).
  - OOM durumunda checkpointing ile baştan koşulur (`:223–234`).
- **Katman kuralı** (önceden yazıldı, yalnız val ile; `rakip_kos.py:80–99`):
  - roman-empire ve minesweeper: split 0'da L ∈ {1..5} argmax.
  - Diğer 17 graf: bu iki grafın ortalama val pişmanlığını en küçük yapan L.
  - Sonuç: ResNet L = 3, SAGE L = 5, GCN L = 1 (minesweeper'da L = 2) (`ozet.json: katman`; ANALIZ-PLANI §1).
- **Replikasyon kapısı YEŞİL 5/5** (`sonuclar/replikasyon.md`; ayrıntı `sonuclar/replikasyon/*.md|txt`):
  - SAGE roman-empire 85.73 ± 0.78 (literatür 85.74 ± 0.67);
  - ResNet roman-empire 65.81 ± 0.40 (65.88 ± 0.38);
  - GCN minesweeper 89.82 ± 0.56 (89.75 ± 0.52);
  - ResNet minesweeper 50.74 ± 1.41 (50.89 ± 1.39);
  - GCN chameleon-f 40.83 ± 3.57 (40.89–41.31);
  - türetilmiş fark: SAGE − ResNet roman-empire 19.92 (19.86).
- **Protokol farkları** (`rakip/KURULUM.md` §3):
  - Seed akışı ayrı süreçle başlıyor.
  - Katman tek split'ten seçiliyor.
  - Platonov dışındaki graflarda split şemaları `data_manifest` varsayılanlarıdır.
  - Mesaj geçirmede kayan nokta toplama sırası farklı (fark ≤ 5e-7).
- **GAT kapsamı:** 21 GAT koşumu var, hepsi aşama 1 (50 adım duman) ve aşama 2'de (tarama + 4 tekil koşum;
  `ozet.json: gat_diger`). Aşama 3'te GAT 0/19; Δ\*'a girmez.
- **Kodda olmayan rakipler:** Zheng 2024 Tri-Hom ve LINKX/GraphLand set değerlendirmeleri. Bunlar yalnız literatür bağlamıdır
  (`notlar/literatur-cipa.md` §5–6).

---

## Değerlendirme Metrikleri ve Çıktı Dosyaları

### M0. Koşum düzeyi (her `runs/<run_id>/`)
| Dosya | Şema / içerik |
|---|---|
| `config.json` | `run_id, varyant, seed (= split), etiket, ebeveyn, hipotez, kuyruk, asama, kural{nan_kes,min_adim,alt_sinir,sabit_sn,ilerleme_zorunlu_sn}, komut[], cwd, baslangic, makine` |
| `.done` | `rc, sure_sn, bitis, metrics_var, metrics{…}`. K3 GNN koşumlarında metrics şunları içerir: `val_score, val_<metrik>, test_score, test_<metrik>, <val\|test>_<acc\|auc>_<model>_<graf>, egitim_sure_sn, en_iyi_adim, katman, adim_sayisi, son_loss, param_sayisi, gpu_tepe_bellek_mb, checkpointing, split, cihaz, alt_grup{val_sinif_c}` (`rakip_kos.py:253–262`). **K3 koşumlarında test skoru metrics.json/.done içindedir.** H05 koşumlarında test anahtarları yoktur; bunun yerine `sema, kesisim, n_train, n_val, n_test` vardır. CPU varyant koşumlarında `n_gorev, egitim_sure_sn, cihaz=cpu, alt_grup` bulunur |
| `run_info.json` | `graf, model, split, katman, katman_gerekce, katman_taramasi, metrik, asama, num_classes, num_nodes, girdi_yogunlugu, girdi_seyrek, checkpointing, num_edges_yonlu, rakip_commit, port, seed` (+ H05'te `sema`, `varyant_sarmalayici`) (`rakip_kos.py:263–268`) |
| `test_kilitli.json`, `progress.json`, `preds.npz`, `stdout.log` | test kopyası; her 10 adımda `adim, loss, val_score, val_en_iyi`; en iyi val adımının logit'leri + y + mask'ler (`rakip_kos.py:269–274`) |

### M1. Hedef tabloları (K3.5, `scripts/hata_analizi.py` → `sonuclar/hata-analizi/`)
- `delta_split.csv`: `graf, split, {resnet,gcn,sage}_{val,test}, d_{gcn,sage}_{val,test}, dn_*, gnn_secim, d_best_{val,test}, dn_best_{val,test}, metrik, aile` (split düzeyi Δ; F3 için random20 split noktaları buradadır).
- `delta_graf.csv` (KILIT §A): `d_*_{val,test}` ortalamaları, `*_std`, `resnet_*`, `gcn_*`, `sage_*`, `n_split, gnn_secim, aile, metrik, p_dbest_test_t` (split-eşli t-testi), ayrıca **T2 için graf istatistikleri:** `n, log10_n, kenar_yonsuz, ort_derece, C, entropi_norm, cogunluk_orani, maks_min, oznitelik, etiket_orani, …, train_kenar_{min,mean,max}`.
- `ozet.json`: `gnn_secim, katman, metrik, alt_kumeler{10 altküme}, gat_diger, kosum_dagilim, train_olcu_nan, split04_duyarlilik, val_test_delta_spearman (0.954), d_best_test_kesin`.
- Keşif (F2) tabloları:
  - `korelasyon.csv` (240 satır = 10 ölçü × 2 mod × 12 hedef; `spearman, pearson, kendall, p_*, *_ga_alt/ust, boot_gecerli`);
  - `loo_ongoru.csv` (`loo_mae, bos_mae, loo_karar_dogru, cogunluk_dogru`);
  - `artik_graf.csv`, `aile_ozet.csv`, `kismi_korelasyon.csv`, `karistirici_korelasyon.csv`, `logo_etki.csv`, `rejim_*.csv`;
  - düğüm düzeyi `dugum_kova.csv` / `dugum_kova_split.csv` (`graf, aile, gnn, tur, kova, n, …, acc_resnet, acc_gnn, fark, fark_katkisi`);
  - `kalibrasyon.csv` (ECE), `sure_bellek.csv`, `katman_taramasi.csv`, `tani_cora_gcn.csv` (`kosum, val, test, katman`; A_platonov_L1 test 69.1, B_platonov_L2 75.5), `kosum_envanteri.csv` (K3.5 anındaki görüntü: 404 satır), `kapsam_graf_model.csv`.
  - Tek dosyalık kırılım: `sonuclar/hata-kirilim.csv`.
- Rakip ölçü değerleri:
  - `sonuclar/olculer_tam.csv` ve `olculer_train.csv`: uzun biçim `graf, split, olcu, deger` (tam modda split = "tam");
  - `hata-analizi/olculer_graf.csv`: geniş biçim, `tam_*` / `train_*`.

### M2. Öngörücü CSV'leri (her kart; şema `graf, split, olcu, deger`, graf düzeyi satırı `split=ort`)
- `sonuclar/ongorucu_H01.csv` (`H01_dkr`), `ongorucu_H02.csv` (`H02_dkr, H02_acc_phi, H02_acc_x`; 10 split), `ongorucu_H03.csv`
  (`H03, H03_kalan_pay`), `ongorucu_H04.csv` (`H04, H04_n_dugum, H04_hv_var, H04_ebeveyn_h_node`).
- `ongorucu_H02abl.csv` (`H02abl_i_dkr, H02abl_ii_dkr`).
- H05 protokolü: `ongorucu_H02abl_H05.csv`, `ongorucu_F3_H05.csv`, `olculer_train_H05.csv`.
- Permütasyon sonuçları: `sonuclar/permutasyon_H0x.json`, `permutasyon_H02abl.json` (`permutasyon_ok`, `kod_denetimi_ok`, graf başına repr değerleri).

### M3. Karar ve özet dosyaları (makale sayılarının birincil kaynakları)
| Dosya | Tuttuğu sayılar |
|---|---|
| `sonuclar/karar_H0{1..4}.json` (val, K4) | §6.5 alanları: `n_graf, rho, rho_ga_alt/ust, rho_rakip(+GA), r_xz, delta_rho(+GA), williams_t, p_williams, p_boot, boot_atlanan, p_williams_holm_F3, p_boot_holm_F3, loo_mae, loo_mae_rakip, loo_mae_sabit, loo_artik{graf}, loo_karar, loo_karar_rakip, cogunluk_tabani, lofo{aile: n,rho,rho_rakip,delta_rho}, alt_kumeler, aile_saglam, aile_blok_bootstrap, split_duzeyi, split_saglam, on_split_duyarlilik, yalniz_accuracy, ikincil_hedefler, pearson_kendall, vs_tam_h_gnb, vs_R_maks, ebeveyn, ek_olcular, x_graf{graf}, permutasyon_ok, kod_denetimi_ok, sha256_*, karar, karar_gerekce` |
| `sonuclar/karar_H0x_K5test.json` | aynı alanlar, hedef `d_best_test` (K5, bir kez; açılış 2026-10-19 19:41:40) |
| `sonuclar/karar_duman.json` | §8-4 karşılaştırması (yeni ↔ K3.5 ↔ plan metni) |
| `sonuclar/k5_test_ozet.json` | `F3{H0x:{val,test,dogrulama}}`, `holm_F3_test`, `rakipler{20 ölçü: rho_val, rho_test}`, `F5_ablasyon{i_birlestirme, ii_normalizasyon}:{d_best_val, d_best_test}` (her biri GA, Williams, p, LOO, LOGO, aile/split, `vs_R_maks`, `alt_kumeler`, `pearson`, `kendall`), `graf_duzeyi{n_pozitif_test 16, n_p_t_test_lt_005 13, spearman_val_test, ort_val 8.15, ort_test 7.81, graf{g:{val,test,test_std,p_t,m_star,metrik}}}`, `kilit` |
| `sonuclar/k5_test_tablo.csv` (26 satır) | `olcu, aile(F3/F5/R), rho_val, rho_test, drho_val, drho_test, drho_test_ga_alt/ust, p_w_test, p_boot_test, holm_w_test, holm_b_test, karar_K4` |
| `sonuclar/leaderboard.csv` / `.md` (26 satır) | `olcu, aile, rho_val, rho_test, delta_rho_val, p_holm (= max(Holm-W, Holm-B)), karar`; `k6_leaderboard.py` ile yalnız `k5_test_ozet.json`'dan üretilir; 3 ondalıklı |
| `sonuclar/ablasyon.csv` (8 satır) | `satir, aile, phi, rho_val(+GA), delta_rho_val(+GA), p_*_holm, p_*_ham, loo_mae, aile_saglam, split_saglam, rho_test, delta_rho_test, rho_H05, delta_rho_H05`; satırlar: rakip, H01–H04, (i), (ii), H03 çarpanı (ρ 0.4947) |
| `sonuclar/ablasyon_H02.json` | H02 / (i) / (ii) val özeti (karar.py `analiz()` çekirdeği, karar/Holm yok); `alt_kumeler` |
| `sonuclar/h05_sonuc.json` | `karar: BULGU`; `graflar{cora,citeseer,pubmed:{d_star_val_random20, d_star_val_H05, dd_star, dd_star_ga, dd_star_splitler[5], split_std_*, esik_2std, m_star_H05, modeller{resnet,gcn,sage:{val_H05, val_random20, katman, en_iyi_adim_*, ece_val_*}}}}`; `rho_degisimi{20 ölçü: rho_K35, rho_H05, delta_rho, rho_H05_yalniz_hedef, rho_H05_yalniz_olcu}`; `maks_abs_delta_rho 0.219`; `rho_degisimi_010_ustu[8]`; `en_iyi_rakip`; `nan_B5`; `f3_7g{H0x:{rho_K4, delta_rho_K4, rho_H05, delta_rho_H05}}`; `kosumlar[45]`, `ebeveynler[45]` |
| `sonuclar/delta_graf_H05.csv` / `delta_split_H05.csv` (15 satır) | H05 hedef tablosu (`protokol` sütunu "K3 (değişmedi)" / H05); split düzeyi `graf, split, gcn, resnet, sage, d_*_val, gnn_secim, d_best_val, dn_best_val` (yalnız val) |
| `sonuclar/k5_abl_i_denetim.json` | `a_vekil{tekli{15 karıştırıcı: rho_c_hedef, rho_c_i, rho_c_H02, rho_c_rakip, kismi_i, kismi_rakip, kismi_H02, kismi_delta}, coklu, en_guclu_etiketsiz_vekil, graf_istatistik}`; `b_disarida_birakma{i,H02:{lofo, lofo_dag, logo, logo_dag, l2o_dag, *_delta, *_delta_dag, en_etkili_graf_rho}, rakip}`; `c_catallanma{ham_p, holm_m6, bonferroni_i, maxT_merkezli_bootstrap, dstar_val_karsi_puanlanan_aday_nicelik[12]}`; `d_mekanizma{graf[19]:{graf, d_best_val, i, H02, ii, H01, rakip_h_kr, wA, wD, d_ort, aile}, wA/wD_medyan_ozet, kismi_*}`; `e_H05_protokol`, `test_okuma` |
| `sonuclar/k5_graf_istatistik.csv` | `graf, n, m, d_ort, d_medyan, d_cv, d_maks, izole_oran, oz_boyut, oz_yogunluk, oz_ikili, x_norm_medyan, wA_medyan, wA_ort, wD_medyan, wD_ort, oran_AX_X_medyan, oran_DX_X_medyan, C, sure_sn` |
| `sonuclar/k5_guc_abl_i.csv` (54 satır) | `senaryo (6), rho_xy, rho_zy, rho_xz, delta_rho, n_graf, guc_cift_005, guc_tek_005` |
| `sonuclar/tahlil-tur1/guc_analizi.csv` | H02 güç: `senaryo (4), n_graf (19…1000), guc_alpha05, guc_holm_m4_en_iyi, ort_delta_rho, sd_delta_rho` |
| `sonuclar/tahlil-tur1/leaderboard_tur1.csv` | Tur 1 leaderboard: `olcu, tur, n, rho_val, rho_S1..S3, pearson, kendall, r_xz, delta_rho_vs_trainKR, loo_mae, loo_karar, d_ga_*, rho_ga_*, p_*, holm_*, aile_saglam, split_saglam, karar_plan` |

### M4. Makale tablo/figür planına eşleme (`sonuclar/karar.md` §9; taslak.md)
| Öğe | İçerik | Birincil veri dosyası (alan) | Not |
|---|---|---|---|
| T1 | Replikasyon (5 kapı + türetilmiş fark) | `sonuclar/replikasyon.md`; `replikasyon/*.md` | hazır |
| T2 | 19 graf: n, kenar, C, metrik, aile, öznitelik boyutu, ortalama derece, etiket oranı | `data/data_manifest.md` "Graf istatistikleri" + "Split"; `hata-analizi/delta_graf.csv` (`n, kenar_yonsuz, ort_derece, C, oznitelik, etiket_orani, aile, metrik`); `k5_graf_istatistik.csv` | üç kaynak birleştirilmeli |
| T3 | 20 rakip: ρ_val, ρ_test | `k5_test_tablo.csv` (aile = R) ya da `k5_test_ozet.json: rakipler`; GA için `hata-analizi/korelasyon.csv` (`mod, olcu, hedef ∈ {d_best_val, d_best_test}`, `spearman_ga_*`) | hazır |
| T4 | F3 kartları val + test | `k5_test_ozet.json: F3`; `karar_H0x(_K5test).json` | hazır (karar.md §1.1 tablosu) |
| T5 | Başarısız denemeler | `hipotezler/ONCELIK.md` §6; `gunluk/deney-gunlugu.md` tur tablosu "Öğrenilen"; `ablasyon.csv` | hazır (metin) |
| T6 | Ablasyon merdiveni val/test/H05 | `sonuclar/ablasyon.csv` | hazır |
| T7 | H05 protokol etkisi | `h05_sonuc.json: graflar.*.dd_star(_ga)`, `rho_degisimi`, `f3_7g` | hazır |
| T8 | (i) şüpheci denetimi | `k5_abl_i_denetim.json: a_vekil, b_disarida_birakma, c_catallanma` | hazır (karar.md §2) |
| F1 | Δ\*_val'e karşı train h_KR, H02 ve (i) saçılımı (aile renkli) | `k5_abl_i_denetim.json: d_mekanizma.graf[]` (`d_best_val, rakip_h_kr, H02, i, aile`) | veri hazır, çizim yok |
| F2 | Δρ orman grafiği val + test, %95 GA | val: `ablasyon.csv` (`delta_rho_val_ga_*`); test: `k5_test_tablo.csv` (`drho_test_ga_*`) | veri hazır |
| F3 | Planetoid split şeması öncesi/sonrası Δ\* (eşleştirilmiş split noktaları) | random20: `hata-analizi/delta_split.csv` (cora/citeseer/pubmed, s 0–4, `d_best_val`); H05: `delta_split_H05.csv`; fark: `h05_sonuc.json: dd_star_splitler` | iki dosyanın birleşimi gerekir |
| F4 | Güç eğrileri | `tahlil-tur1/guc_analizi.csv` (H02), `k5_guc_abl_i.csv` ((i)) | veri hazır |
| F5 | LOFO/LOGO/L2O ρ dağılımları | `k5_abl_i_denetim.json: b_disarida_birakma.{i,H02,rakip}` | **L2O için yalnız özet var** (`l2o_dag`: n, min, q05, medyan, maks, pozitif); 171 değer saklanmamış (bkz. Boşluklar) |
| F6 | w_A / w_D ve (i) − H02 farkı | `k5_graf_istatistik.csv` (`wA_medyan, wD_medyan`) + `d_mekanizma.graf[]` (`i, H02, wA, wD`) | veri hazır |
| F7 (taslak) | Bütçe/tur eğrisi | **makinece okunur dosya yok**; bkz. Boşluklar | türetilmeli |

---

## Veri Setleri

- **19 graf, 8 aile** (`scripts/hata_analizi.py:35–43`; ANALIZ-PLANI §1):
  - platonov-yeni {roman-empire, amazon-ratings, minesweeper, tolokers, questions};
  - platonov-filtered {chameleon-filtered, squirrel-filtered};
  - planetoid {cora, citeseer, pubmed};
  - webkb {texas, cornell, wisconsin};
  - actor;
  - amazon-copurchase {amazon-computers, amazon-photo};
  - coauthor {coauthor-cs, coauthor-physics};
  - wikics.
  - Ek olarak 2 denetim grafı var (chameleon-orig, squirrel-orig); analize girmez.
- **Yükleme:** `scripts/veri_yukle.py`:
  - `REGISTRY` (`:128–205`) PyG sınıflarını içerir: HeterophilousGraphDataset, Planetoid(public), WebKB, Actor, Amazon,
    Coauthor, WikiCS(is_undirected). chameleon/squirrel-filtered için Platonov npz dosyası `download_url` +
    `_read_platonov_npz` (`:261`) ile okunur.
  - `standardize` öz-döngüleri kaldırır ve grafı yönsüzleştirir (`:301–305`).
  - `load_graph(name, split, scheme)` → (Data, train, val, test, metrik) (`:458–467`).
  - Kurucu komutları ve dosya hash'leri `data/data_manifest.md` "Bütünlük" bölümündedir.
- **Metrik:** ROC AUC (minesweeper, tolokers, questions), accuracy (diğer 16 graf) (`ozet.json: metrik`).
- **Split şemaları** (`data_manifest.md` "Split", satır 175–204):
  - Platonov yeni 5 graf: resmî 10 split (%50/25/25). Filtered iki graf: Geom-GCN 10 split, tekrarlanan düğümler çıkarılmış.
  - Planetoid: varsayılan `random20`, 20/sınıf + 500 val + 1000 test, seed 0..9 (`veri_yukle.py:355–367`). Etiket oranı
    çok düşük (cora 140, citeseer 120, pubmed 60 train düğümü).
  - WebKB/Actor: Geom-GCN 10 split.
  - Amazon/Coauthor: `strat602020` (sınıf-tabakalı %60/20/20, `default_rng(k)`; `veri_yukle.py:341–352`).
  - WikiCS: resmî 20 split; test maskesi tek ve bütün split'lerde ortak (B8).
  - H05'te Planetoid için `strat602020` kullanıldı.
  - Split'ler arası kesişim bütün şemalarda 0 (`data_manifest.md` "Sızıntı denetimi", satır 233–264).
- **Kullanılan split'ler:** roman-empire ve minesweeper'da 10, diğer 17 grafta 5 (s 0–4). Toplam 315 koşum, 19 graf ×
  3 model (`kapsam_graf_model.csv`). Train-modu ölçülerde 10 split kullanıldı (`--max-split 10`; WikiCS'in ilk 10'u;
  `homofili_olculer.py:303`). Karar S_g ortalamasıyla verildi.
- **Graf istatistikleri:** T2 için `data_manifest.md` satır 148–171 (düğüm, kenar, izole, öznitelik, sınıf, maks/min sınıf, metrik).
- **Bilinen veri sorunları:**
  - Planetoid random20'de train-indüklenmiş altgraf çok seyrek (pubmed 0–4 kenar). pubmed'de 7 etiket ölçüsü 5 split'in
    3'ünde NaN (`ozet.json: train_olcu_nan`; B5).
  - WebKB çok küçük ve dengesiz (texas'ta tek düğümlü sınıf; `literatur-cipa.md` §7-3).
  - Etiket oranı aileler arasında %5 ile %60 arasında değişiyor; bu bir karıştırıcı (`data_manifest.md` "Belirsizlikler").

---

## Çalıştırma Talimatı

*Bütün komutlar `<DW>` = `deney_workspace\7-6-homofili` kökünden PowerShell ile verilir. `$py = "env\.venv\Scripts\python.exe"`,
`$env:PYTHONIOENCODING='utf-8'`. CPU işlerinde BLAS iş parçacığı sayısı **2'de sabit tutulmalı**
(`$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'`). Kuyruk aracı
`..\..\.claude\skills\konudan-makale\scripts\kuyruk.py` / `kosum.py`. Kaynak: `rakip/KURULUM.md` §1/§6/§8, varyant
README'leri, `gunluk/deney-gunlugu.md` "Kayıt — Tur 1/2 komutları". Uzun koşumlar (K3 aşama 3 ≈ 16 sa GPU, H05 ≈ 1.56 sa)
yalnız kuyrukla koşulur; aşağıdaki listeyi yeniden üretim kaydı olarak okuyun. Yeni koşum gerekmez.*

```powershell
# 0) Ortam (env/KURULUM.md)
uv venv --python 3.12 env\.venv
uv pip install --python env\.venv\Scripts\python.exe torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
uv pip install --python env\.venv\Scripts\python.exe torch_geometric networkx scikit-learn scipy pandas numpy psutil matplotlib statsmodels pyyaml tqdm
# 1) Rakip kodu pin (rakip/KURULUM.md §1)
git clone https://github.com/yandex-research/heterophilous-graphs.git rakip\heterophilous-graphs
git -C rakip\heterophilous-graphs checkout a431395582e929d88271309716bea4fe24ce6318
# 2) Rakip ölçüler (K3, CPU)
& $py scripts\homofili_olculer.py --mod tam --is 4        # -> sonuclar/olculer_tam.csv
& $py scripts\homofili_olculer.py --mod train --is 8      # -> sonuclar/olculer_train.csv
& $py scripts\olcu_replikasyon.py                         # -> sonuclar/olcu-replikasyon.md
# 3) GNN/ResNet tek koşum (elle; normalde kuyruk satırı)
& $py scripts\rakip_kos.py --graf roman-empire --model sage --split 0 --katman secim --secim-kuyruk k3-baseline-v2 --asama 3 --out <RUN_DIR>\metrics.json
#    kuyruk (şef): kuyruk.py --kok . kos k3-baseline-v4 --kademeli --paralel 1 ; izle k3-baseline-v4 --aralik 5 --asili-sn 600
# 4) Hedef + keşif analizi (K3.5, ~2 dk)
& $py scripts\hata_analizi.py                             # -> sonuclar/hata-analizi/*.csv, ozet.json
# 5) Karar betiği dumanı (§8-4)
& $py varyantlar\_analiz\karar.py --duman                 # -> sonuclar/karar_duman.json
# 6) F3 kartları (her biri: öngörücü -> permütasyon -> KILIT kaydı -> karar)
& $py varyantlar\H01-cpm-surekli\donustur.py ; & $py varyantlar\H01-cpm-surekli\donustur.py --permutasyon-testi
& $py varyantlar\_analiz\karar.py --kart H01 --ongorucu sonuclar\ongorucu_H01.csv --olcu H01_dkr --butunluk sonuclar\permutasyon_H01.json --ebeveyn train:h_kr
& $py varyantlar\H02-ego-ayrik-cpm\hesapla.py --duman
& $py varyantlar\H02-ego-ayrik-cpm\hesapla.py --is 4 --split-kumesi 10      # (kosum.py ile sarıldı, 712 s)
& $py varyantlar\H02-ego-ayrik-cpm\hesapla.py --permutasyon-testi
& $py varyantlar\_analiz\karar.py --kart H02 --ongorucu sonuclar\ongorucu_H02.csv --olcu H02_dkr --butunluk sonuclar\permutasyon_H02.json --ebeveyn train:h_kr --ek-olcu H02_acc_phi,H02_acc_x
& $py varyantlar\H03-kalan-pay\donustur.py ; & $py varyantlar\H03-kalan-pay\donustur.py --permutasyon-testi
& $py varyantlar\_analiz\karar.py --kart H03 --ongorucu sonuclar\ongorucu_H03.csv --olcu H03 --butunluk sonuclar\permutasyon_H03.json --ebeveyn train:h_adj --ek-olcu H03_kalan_pay
& $py varyantlar\H04-cogunluk-homofili\hesapla.py ; & $py varyantlar\H04-cogunluk-homofili\hesapla.py --permutasyon-testi
& $py varyantlar\_analiz\karar.py --kart H04 --ongorucu sonuclar\ongorucu_H04.csv --olcu H04 --butunluk sonuclar\permutasyon_H04.json --ebeveyn train:h_node --ek-olcu H04_n_dugum,H04_hv_var,H04_ebeveyn_h_node
# 7) H05 protokol kartı (GPU kuyruğu 51 satır, 5630 s)
& $py varyantlar\H05-planetoid-602020\kuyruk_yaz.py
& $py ..\..\.claude\skills\konudan-makale\scripts\kuyruk.py --kok . kos h05-planetoid --kademeli --paralel 1
& $py ..\..\.claude\skills\konudan-makale\scripts\beklenti_kontrol.py --kok . --kuyruk h05-planetoid --asama 3
& $py varyantlar\H05-planetoid-602020\olcu.py --is 3 ; & $py varyantlar\_analiz\h05_tahlil.py
# 8) H02 ablasyonları (F5)
& $py varyantlar\H02-ablasyon\ablasyon.py --duman ; & $py varyantlar\H02-ablasyon\ablasyon.py --is 3   # 825 s
& $py varyantlar\H02-ablasyon\permutasyon_testi.py ; & $py varyantlar\_analiz\h02_ablasyon_tahlil.py
# 9) K5 (CPU, ≈0.17 sa) ve K6 tabloları
& $py varyantlar\_analiz\k5_test_kilidi.py      # karar.py --hedef d_best_test --k5-test-kilidi-acik (bir kez)
& $py varyantlar\_analiz\k5_abl_i_h05.py ; & $py varyantlar\_analiz\k5_abl_i_denetim.py ; & $py varyantlar\_analiz\k5_guc_abl_i.py
& $py varyantlar\_analiz\k6_ablasyon_tablo.py ; & $py varyantlar\_analiz\k6_leaderboard.py
```

Kısaltma uyarısı: Günlükte `kosum.py` sarmalayıcı bayrakları "…" ile kısaltılmış. Her koşumun tam komutu
`runs/<run_id>/config.json: komut` alanındadır.

---

## Belirsizlikler/Eksikler

### Ü1. Bilimsel ve süreç belirsizlikleri (makalede beyan edilmeli)
1. **Test kör değil.** Δ\*_test K3 replikasyonunda ve K3.5'te görüldü. K3 GNN koşumlarının `metrics.json` ve `.done`
   dosyaları `test_score` içerir (`rakip_kos.py:253–257`). K5 test kilidi **bir kez** açıldı (2026-10-19 19:41:40;
   `k5_test_ozet.json: acilis`). Kararlar yalnız val'den verilir (ANALIZ-PLANI §0, §11).
2. **BLAS/pinv duyarlılığı.** CPM-KR'da `pinv` kötü koşullu (`homofili_olculer.py:233–234`). roman-empire s0 `h_kr_acc_ham`
   1/2/4 iş parçacığında 0.44732 / 0.44813 / 0.44742 (günlük arıza satırı 79). Bu yüzden bütün CPU hesapları BLAS 2 ile
   yapıldı. ρ iki ondalıkla verilmeli (yaklaşık ±0.03; karar.md §5-9).
3. **KILIT §A2 köprüsü H01–H03 için yeniden kurulamıyor.** Yer tutucu baytlar kaydedilmemiş (KILIT §A3, satır 83). H04, H05
   ve H06 arşivden doğrulandı. Ön-kayıt bölümlerinin sha256'sı 6/6 eşleşiyor.
4. **GAT kapsamı.** Aşama 3'te 0/19 (bütçe kararı, `orkestrasyon_durumu.md` 2026-10-15). Δ\* yalnız GCN/SAGE − ResNet'tir.
   GAT yalnız 21 duman/tarama koşumunda yer alıyor.
5. **H06 koşulmadı.** GCN 17 grafta L = 1; katman kuralı iki heterofilik graftan aktarıldı (B3). GCN-Cora test 69.1;
   aynı split'te referans PyG GCN 78.5–82.5 (`tani_cora_gcn.csv`, `beklenti-ihlali-k3-v3-cora-gcn.md`).
6. **n = 19 ve düşük güç.** "Seed = split", deterministik öngörücüler 100 iç tekrarla hesaplanıyor. Graf birim olduğu
   için seed sayısını artırmak gücü artırmaz.
7. **Metrik karışımı.** 16 accuracy ve 3 ROC AUC aynı puan ölçeğinde (ANALIZ-PLANI §3.4). Yalnız-accuracy duyarlılığı var.
8. **Hipotezler aynı 19 graftan türetildi.** Bağımsız graf kümesi yok (ANALIZ-PLANI §0).
9. **(i) bağımsız bir uygulamayla yeniden hesaplanmadı.** Sadakat ve permütasyon denetimleri geçti, ama "hesap hatası"
   olasılığı tamamen dışlanmış değil (karar.md §2.6).
10. **Platonov portu.** Resmî DGL `train.py` doğrudan koşulmadı. Eşdeğerlik birim testle (≤ 5e-7) ve replikasyon kapısıyla
    gösterildi (`rakip/KURULUM.md` §2). Seed akışı resmî koddan farklı.
11. **Eğitim doymamış graflar** (B4): amazon-ratings, roman-empire GCN/SAGE, questions/tolokers GCN. Bu, resmî protokolün tavanıdır.
12. **Literatür künyeleri.** LINKX ve GraphLand set listeleri doğrulanmadı. Zheng 2024 tablo numarası arXiv HTML'e göre
    (`literatur-cipa.md` §9). `references-cekirdek.bib`'de **Baranwal 2021, Steiger 1980 ve Holm 1979 yok** (grep ile
    doğrulandı). WikiCS veri künyesi (Mernyei & Cangea 2020) de bib'de bulunamadı.

### Ü2. Ad sapmaları ve tutarsızlıklar (yazarın karıştırmaması için)
- **"F1–F5" iki anlama geliyor.** ANALIZ-PLANI'nda istatistik aileleri (F3 = ön-kayıtlı kartlar, F4 = protokol, F5 =
  betimsel) ile makaledeki figürler F1–F7 aynı adları taşıyor. Makalede istatistik ailelerine başka bir ad verilmeli
  (ör. "doğrulayıcı aile").
- **"MLP" ile "ResNet".** Konu kartında GNN–MLP yazıyor; kodda taban ResNet (`model_name="ResNet"`).
- **Aynı ölçünün farklı adları:** h_KR / CPM-KR / `h_kr` / `train:h_kr`. Ablasyon (i) için: `H02-abl (i)`, `H02abl_i_dkr`,
  `i_birlestirme`, `ego_A`, [X‖A·X]. Ablasyon (ii) için: `ii_normalizasyon`, `DA`.
- **Kuyruk adı.** Kartta `k4-h05`, uygulamada `h05-planetoid` (günlük Tur 2 sapma (a)).
- **m\* sayısı.** `hata-analizi.md` metninde 15/19 SAGE yazıyor; `ozet.json` 16/19 diyor. **ozet.json esastır** (ANALIZ-PLANI §2.1).
- **Yanlış etiketlenmiş ρ.** `orkestrasyon_durumu.md` K3.5 satırındaki "train h_KR ρ = 0.45 [−0.06, 0.81]" **test hedefine**
  ait. Val değeri 0.491 [−0.011, 0.825].
- **Koşum sayıları farklı yerlerde farklı.** 468 = runs/ toplamı; 404 = K3.5 envanter görüntüsü; "371 baseline koşumu"
  (orkestrasyon) = v2 + v3 + v4 alt kümesi; 315 = ana hedef.
- **Güç tablosu alt kümesi.** karar.md §7'deki G1 tablosu n ∈ {19,30,40,60,100,150} gösteriyor; CSV'de 9 n değeri var.
- **KILIT §A3 biçimi.** Tablo, satır 84–95'te §B biçimli (zaman | dosya | sha) satırlar içeriyor; biçim sapması.
- **Kodlama.** CSV/MD dosyaları UTF-8 (BOM'suz). PowerShell `Get-Content`/`Import-Csv` varsayılanı Türkçe karakterleri
  bozuyor; okurken `-Encoding UTF8` kullanılmalı.

### Ü3. BOŞLUK listesi (brief/taslak planına göre eksik veri)
1. **F7 bütçe/tur eğrisi: makinece okunur kaynak yok.** Sayılar yalnız metinde (`gunluk/deney-gunlugu.md` tur tablosu ve
   bütçe sayacı; ANALIZ-PLANI §10):
   - kümülatif saat: K3 + K3.5 ≈ 21.4 (v1 1.15, v2 2.57, v3 0.53, v4 16.15 GPU; duman 0.4; CPU ölçü 0.5; K3.5 ≈ 0.1)
     → Tur 1 +0.42 → Tur 2 +1.93 (≈ 23.7) → K5 +0.17 (≈ 23.9);
   - en iyi geçerli ölçünün ρ_val'i her turda **0.491** (TUT yok; LOO-MAE 6.14 sabit);
   - tur başına en iyi aday: Tur 1 H02 0.621 (ÖLDÜR); Tur 2 H04 0.147 (F3) ve (i) 0.863 (F5, keşif).

   "En iyi geçerli" eğrisi düz çıkar. Bu yüzden figürde "en iyi geçerli" ile "tur başına en iyi aday" birlikte gösterilmeli.
   Faz 2 bu değerleri kaynaklı küçük bir CSV'ye aktarmalı. İsteğe bağlı olarak duvar saati eğrisi `runs/*/.done`
   (`sure_sn`, `bitis`) ve `config.json` (`baslangic`) alanlarından türetilebilir; bu yeni bir deney değil, okuma işidir.
2. **Figür dosyası hiç yok.** `<DW>` altında png/pdf/svg yok. F1–F6'nın hepsi Faz 2'de yukarıdaki M4 dosyalarından çizilmeli.
3. **F5'te L2O dağılımı saklanmamış.** Yalnız özet var (`l2o_dag`, `l2o_delta_dag`). LOFO (8) ve LOGO (19) değerleri tam
   olarak mevcut. Tam L2O (171 kombinasyon) dağılımı ya özet kutusu olarak gösterilmeli ya da şu girdilerden CPU'da
   saniyeler içinde yeniden hesaplanmalı: `ongorucu_H02abl.csv` / `ongorucu_H02.csv` / `olculer_train.csv` + `delta_graf.csv`;
   yöntem `k5_abl_i_denetim.py:184–197` ile aynı. Bu türetilmiş bir hesaptır, yeni deney değildir.
4. **F3 eşleştirilmiş split noktaları iki dosyada.** random20 değerleri `hata-analizi/delta_split.csv`'de, strat602020
   değerleri `delta_split_H05.csv`'de. Eşleme (graf, split) üzerinden yapılmalı (5 split × 3 graf). H05 dosyasında yalnız
   val var, test yok (bilerek; K4 kuralı).
5. **Nitel panel bu alanda uygulanamaz.** Görüntü ya da örnek-tahmin görseli üretilmiyor. taslak.md'deki "nitel panel
   gerekmez" kararı tutarlı. İsteğe bağlı vekil: düğüm düzeyi yerel homofili kova kırılımı (`hata-analizi/dugum_kova.csv`:
   GNN − ResNet doğru-tahmin farkı ve kova) ya da karar.md §2.4'teki graf-örnek tablosu (`d_mekanizma.graf`). İkisi de
   keşif/betimseldir.
6. **T2 tek dosyada değil.** `data_manifest.md` + `delta_graf.csv` + `k5_graf_istatistik.csv` birleştirilmeli.
   Kenar sayıları yönsüz (std) sütundan alınmalı.
7. **Kapsam dışı kalan ve doldurulmayacak eksikler** (sınırlılık olarak yazılır, yeni koşum önerilmez):
   - GAT kolu ve H06.
   - Sentetik graf taraması (konu kartı strateji 3). Kodda sentetik üretici yok.
   - Bağımsız graf kümesiyle (i) doğrulaması (G1, gelecek çalışma).
   - Eksik baseline yok: brief'teki rakip kümesinin hepsi (20 ölçü + Platonov ResNet/GCN/SAGE) kodda ve sonuçlarda mevcut.
8. **Bib eksikleri (Faz 3):** Baranwal 2021, Steiger 1980, Holm 1979 ve WikiCS künyesi eklenmeli.
