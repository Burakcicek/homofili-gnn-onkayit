# Literatür Çıpası — 7.6 · Hangi Homofili Ölçüsü GNN–MLP Farkını Öngörüyor?

*Mod: çıpa (K1.5) · Hazırlayan: literatur-arastirmacisi · Tarih: 2026-10-14*
*BibTeX çekirdeği: `notlar/references-cekirdek.bib` (34 giriş: 29 yayın + 5 yazılım/kod; hepsi DOI/arXiv/proceedings BibTeX/GitHub API ile doğrulandı; doğrulanamayan alanlar boş bırakıldı).*

> Okuma kuralı: Her sayının yanında `[anahtar, Tablo/Bölüm]` vardır. "(türetilmiş)" etiketli sayılar
> literatür değeri DEĞİLDİR; literatür sayılarından bu notta aritmetikle hesaplanmıştır (deftere
> `kaynak: literatur` ile değil, `kaynak: türetilmiş` ile girer). Sayıların bir kısmı arXiv HTML
> sürümünden WebFetch ile okunmuştur; tablo numaraları HTML sürümüne aittir (bkz. §9 belirsizlikler).

---

## 1. Rakip ölçüler: tanım, orijinal makale, "rakibin iddiası"

Gösterim: $G=(V,E)$ yönsüz, $n=|V|$, $C$ sınıf, $y_v$ etiket, $N(v)$ komşular, $d(v)$ derece,
$D_k=\sum_{v:y_v=k} d(v)$, $\bar p(k)=D_k/(2|E|)$, $n_k$ = $k$ sınıfının düğüm sayısı.

| # | Ölçü (TR / EN) | Formül | Orijinal kaynak | Sınırlılık (literatürde belirtilen) |
|---|---|---|---|---|
| 1 | Kenar homofilisi (edge homophily) | $h_{edge}=\frac{|\{\{u,v\}\in E: y_u=y_v\}|}{|E|}$ | [zhu_2020_beyond, §2 "edge homophily ratio"]; kök: assortatif karışım [newman_2003_mixing] | Sınıf sayısı ve sınıf dengesine duyarlı [lim_2021_large, §3]; ikili dengesiz setlerde yüksek çıkar (questions 0.84) |
| 2 | Düğüm homofilisi (node homophily, β) | $h_{node}=\frac1n\sum_{v}\frac{|\{u\in N(v):y_u=y_v\}|}{d(v)}$ | [pei_2020_geomgcn, Tablo 4 "β"] | Aynı duyarlılık |
| 3 | Sınıf homofilisi (class / class-insensitive homophily) | $h_{class}=\frac1{C-1}\sum_{k=1}^{C}\Big[\frac{\sum_{v:y_v=k}|\{u\in N(v):y_u=y_v\}|}{\sum_{v:y_v=k}d(v)}-\frac{n_k}{n}\Big]_+$ | [lim_2021_large, Denk. 2] | $[\cdot]_+$ kırpması nedeniyle "sabit taban" vb. özellikleri sağlamaz [platonov_2023_characterizing, Tablo 1] |
| 4 | Düzeltilmiş homofili (adjusted homophily) | $h_{adj}=\frac{h_{edge}-\sum_k \bar p(k)^2}{1-\sum_k \bar p(k)^2}$ | [platonov_2023_characterizing, §3] (Newman'ın assortativity katsayısının sınıf etiketli hâli) | Negatif olabilir (roman-empire −0.05); "minimal agreement" özelliğini sağlamaz [mironov_2025_revisiting] |
| 5 | Etiket bilgilendiriciliği (label informativeness, LI) | $LI=\frac{I(y_\xi,y_\eta)}{H(y_\xi)}$; $LI_{edge}=2-\frac{\sum_{c_1,c_2}p(c_1,c_2)\log p(c_1,c_2)}{\sum_c \bar p(c)\log\bar p(c)}$ ($\xi,\eta$ rastgele kenarın uçları) | [platonov_2023_characterizing, §4]; `LI_node` varyantı: önce düğüm, sonra kenar örneklenir (DGL dokümanı) | Yalnız etiket–yapı; öznitelik bilgisi yok |
| 6 | Toplama (agregasyon) homofilisi (aggregation homophily, $H_{agg}$) | $S(\hat A,Y)=\hat AY(\hat AY)^\top$; $H_{agg}=\frac1{|V|}\big|\{v:\mathrm{Mean}_u(S^{y_u=y_v}_{v,u})\ge \mathrm{Mean}_u(S^{y_u\ne y_v}_{v,u})\}\big|$ | [luan_2022_revisiting, §3] (öznitelik-sonrası benzerlik versiyonu da tanımlı) | Etikete dayalı; eşik 0.5 ile yorumlanır |
| 7 | Sınıflandırıcı tabanlı performans metriği (CPM: KR / GNB) | Toplanmış öznitelik $H$ ile ham $X$ üzerinde Kernel Regression (NNGP; doğrusal/doğrusal-olmayan) ve Gaussian Naive Bayes doğrulukları için hipotez testi; $p\le0.05$ ise "grafik-farkında model üstün" | [luan_2023_when, §5–6] | Öznitelik-tabanlı, doğrusal-olmayan, istatistiksel eşikli (yazarların Tablo 2'deki üç özelliği) |
| 8 | Tri-Hom ($\mathcal J_h^{\mathcal G}$) | Etiket ($h_L$), yapısal ($h_S=\frac1C\sum_c 1-\sigma(\{S(u):y_u=c\})/\sigma_{max}$) ve öznitelik ($h_F$) homofilisini CSBM-3H'den türetilmiş kapalı formda birleştirir | [zheng_2024_missing, §3–4] | Gerçek-veri korelasyonu orta (§5) |
| 9 | Yansız homofili (unbiased homophily) | $h_{unb}=\frac{\sum_{i<j}(\sqrt{c_{ii}c_{jj}}-c_{ij})}{\sum_{i<j}(\sqrt{c_{ii}c_{jj}}+c_{ij})}=\frac{(\sum_i\sqrt{c_{ii}})^2-1}{(\sum_i\sqrt{c_{ii}})^2+1-2\sum_i c_{ii}}$ ($c_{ij}$: normalize sınıf-komşuluk matrisi) | [mironov_2025_revisiting] | 7 arzu edilen özelliğin hepsini sağlar (süreklilik, maks./min. uyum, sabit taban, homo-/hetero-monotonluk, boş sınıf toleransı); GNN-performans öngörüsü İDDİA EDİLMEZ |
| 10 | Yerel homofili, yapısal farklılık (local homophily, structural disparity) | Düğüm-düzeyi $h_v$ | [loveland_2024_performance], [mao_2023_demystifying] | Grafik-düzeyi tek sayıya indirgenemez; test düğümlerinin yerel homofili kayması performansı düşürür |
| 11 | CCNS (cross-class neighborhood similarity) | $s(c,c')=\frac1{|V_c||V_{c'}|}\sum_{i\in V_c,j\in V_{c'}}\cos(d(i),d(j))$, $d(i)$ komşu-etiket histogramı | [ma_2022_homophily, §3] | Matris; tek sayı değil |

**Rakibin iddiası (kim neyi, hangi kanıtla iddia ediyor):**

- **Platonov vd. 2023 (NeurIPS):** "LI, homofili ölçülerinden *GNN performansıyla daha iyi uyuşur*" —
  kanıt yalnız **sentetik/yarı-sentetik**: SBM'de Spearman ρ(LI_edge, doğruluk)=0.76–0.93 vs
  ρ(h_adj)=0.05–0.19 [platonov_2023_characterizing, Tablo 3]; LFR'de LI 0.96–0.99 vs h_adj 0.68–0.79
  [aynı, Tablo 6]; yarı-sentetik Cora/CiteSeer (Ma vd. modifikasyonları) LI 0.51–0.80 vs tüm homofili
  ölçüleri −0.19…−0.54 [aynı, Tablo 4]. **Gerçek veri setlerinde sayısal korelasyon verilmez**
  ("LI better agrees with GNN performance" niteliksel). **MLP karşılaştırması yoktur** — hedef değişken
  mutlak GNN doğruluğudur, GNN–MLP farkı değil.
- **Luan vd. 2023 (NeurIPS):** sınıflandırıcı-tabanlı metrik (KR, GNB) "grafik-farkında modellerin
  üstünlüğünü ortaya koymada mevcut homofili ölçülerinden anlamlı biçimde etkilidir". Kanıt: 9 veri seti
  × 2 model çifti (SGC-1 vs MLP-1, GCN vs MLP-2) = 18 durum, 100 rastgele 60/20/20 split; hata sayısı
  **homofili ölçülerinde ≥5/18, KR/GNB'de 1/18** [luan_2023_when, Tablo 1, §6]. Homofili ölçüleri için
  eşik 0.5 kullanılır; hedef **ikili** (GNN üstün mü), sürekli fark değil.
- **Zheng vd. 2024 (NeurIPS):** Tri-Hom, 31 gerçek veri setinde **mutlak doğrulukla** 17 (tabloda 23)
  ölçüden yüksek korelasyonlu (Pearson 0.6223–0.6731, ortalama sıra 1.50) [zheng_2024_missing, Tablo 1].
  **GNN–MLP farkıyla** korelasyon (Ek D.9, Tablo 5) zayıftır — §5'teki tablo. Bu, açık boşluğun ana kanıtıdır.
- **Luan vd. 2024 (arXiv; ICANN 2026):** 11 ölçüyü 3 sentetik üreteçte (Regular Graph, Preferential
  Attachment, GenCat) Pearson ve Fréchet uzaklığıyla nicel değerlendirir; sonuç "klasik ölçüler
  (h_node, h_edge) hâlâ çok güçlü" ve sıralama benzerlik ölçütüne bağlı [luan_2024_revealing, Tablo 3].
- **Mironov & Prokhorenkova 2025, Lim vd. 2021:** ölçülerin *karşılaştırılabilirliğini* iddia eder,
  öngörü gücünü değil.

---

## 2. Resmî kod depoları (commit pin)

| Depo | Rol | Pin (commit, tarih) | Erişim |
|---|---|---|---|
| https://github.com/yandex-research/heterophilous-graphs | ICLR 2023 veri+kod (resmî); 5 yeni + chameleon/squirrel (orijinal, filtered, directed), actor, texas (+texas_4_classes), cornell, wisconsin `.npz` | `a431395582e929d88271309716bea4fe24ce6318` (2023-03-07, "initial commit"; depoda tek commit, tag yok), MIT | GitHub API, 2026-10-14 |
| Platonov vd. NeurIPS 2023 ölçü kodu | Ayrı GitHub deposu YOK; makalede Colab defteri: https://colab.research.google.com/drive/186KlV8PrWOq_woZVaRWGYC2B10vSm7S2 | — (Colab sürümlenmez → kabul görmüş implementasyon: DGL `dgl.adjusted_homophily`, `dgl.edge_label_informativeness`, `dgl.node_label_informativeness`; PyG `torch_geometric.utils.homophily(method='edge'|'node'|'edge_insensitive')`, `edge_insensitive` = $h_{class}$) | arXiv HTML v5; DGL/PyG dokümanı, 2026-10-14 |
| https://github.com/SitaoLuan/When-Do-GNNs-Help | Luan 2023 KR/GNB, $H_{agg}$, $H_{GE}$ vb. | `399b09a424cee88f561c742047770bbc432d1f4f` (2024-11-18) | GitHub API, 2026-10-14 |
| https://github.com/SitaoLuan/ACM-GNN | Luan 2022 (ACM, $H_{agg}$) | `75b4853f29b2ce0844283e4a64c4b1120feb295c` (2024-11-21) | GitHub API, 2026-10-14 |
| https://github.com/zylMozart/Disentangle_GraphHom | Zheng 2024 Tri-Hom + 23 ölçünün korelasyon kodu | `fea91b7735ec52f3e747f1fdd3d61c79db3c03f6` (2025-01-21, "fix feat hom") | GitHub API, 2026-10-14 |

**Gerekçe:** Ölçü hesapları için birincil referans DGL fonksiyonları (Platonov ekibinin tanımlarıyla birebir
formül) + PyG; çapraz kontrol Zheng deposundaki 23-ölçü implementasyonu. Rakip GNN/MLP eğitimi için
yandex deposu (resmî, tek commit).

**yandex `train.py` varsayılanları (kaynaktan okundu):** `--model` ∈ {ResNet, GCN, SAGE, GAT, GAT-sep, GT, GT-sep};
`num_layers=5, hidden_dim=512, num_heads=8, normalization=LayerNorm, dropout=0.2, weight_decay=0, lr=3e-5,
num_steps=1000, num_runs=10`. Her run bir sonraki split'e geçer (`dataset.next_data_split()`); raporlanan test
metriği **en iyi val adımındaki** test değeridir (`utils.py` Logger); std `ddof=1`. Metrik: tek hedefli (ikili)
setlerde ROC AUC, aksi hâlde accuracy (`datasets.py`). Graf `dgl.to_bidirected` ile yönsüzleştirilir (adında
"directed" yoksa).

---

## 3. REPLİKASYON ÇIPASI (sayısal)

### 3a. Homofili ölçü değerleri (deterministik)

**Kaynak T5 = [platonov_2023_characterizing, Ek Tablo 5]** (2 ondalık; `workers` = tolokers) ·
**M5 = [mironov_2025_revisiting, Tablo 5]** (4 ondalık; LI yok, h_unb var) · **I3 = [platonov_2023_critical, Tablo 3]**.

| Veri seti | n | \|E\| | C | h_edge | h_node | h_class | h_adj | LI_edge | LI_node | h_unb (M5) | Kaynak |
|---|---|---|---|---|---|---|---|---|---|---|---|
| roman-empire | 22,662 | 32,927 | 18 | 0.0469 | 0.0460 | 0.0208 | −0.0468 | 0.11 | 0.11 | −0.4913 | M5, T5, I3 |
| amazon-ratings | 24,492 | 93,050 | 5 | 0.3804 | 0.3757 | 0.1266 | 0.1402 | 0.04 | 0.04 | 0.2769 | M5, T5, I3 |
| minesweeper | 10,000 | 39,402 | 2 | 0.6828 | 0.6829 | 0.0094 | 0.0094 | 0.00 | 0.00 | 0.0145 | M5, T5, I3 |
| tolokers | 11,758 | 519,000 | 2 | 0.5945 | 0.6344 | 0.1801 | 0.0926 | 0.01 | 0.02 | 0.1016 | M5, T5 ("workers"), I3 |
| questions | 48,921 | 153,540 | 2 | 0.8396 | 0.8980 | 0.0790 | 0.0207 | 0.00 | 0.01 | 0.0583 | M5, T5, I3 |
| cora | 2,708 | 5,278 | 7 | 0.8100 | 0.8252 | 0.7657 | 0.7711 | 0.59 | 0.61 | 0.9200 | M5, T5 |
| citeseer | 3,327 | 4,552 | 6 | 0.7355 | 0.7166 | 0.6267 | 0.6707 | 0.45 | 0.45 | 0.8520 | M5, T5 |
| pubmed | 19,717 | 44,324 | 3 | 0.8024 | 0.7924 | 0.6641 | 0.6860 | 0.41 | 0.40 | 0.7653 | M5, T5 |
| coauthor-cs | 18,333 | 81,894 | 15 | 0.8081 | 0.8320 | 0.7547 | 0.7845 | 0.65 | 0.68 | 0.9582 | M5, T5 |
| coauthor-physics | 34,493 | 247,962 | 5 | 0.9314 | 0.9153 | 0.8474 | 0.8724 | 0.72 | 0.76 | 0.9480 | M5, T5 |
| amazon-computers | 13,752 | 245,861 | 10 | 0.7772 | 0.8017 | 0.7002 | 0.6823 | 0.53 | 0.62 | 0.9055 | M5, T5 |
| amazon-photo | 7,650 | 119,081 | 8 | 0.8272 | 0.8493 | 0.7722 | 0.7850 | 0.67 | 0.72 | 0.9329 | M5, T5 |
| actor | 7,600 | 26,659 | 5 | 0.2167 | 0.2199 | 0.0064 | 0.0028 | 0.00 | 0.00 | 0.0053 | M5, T5 |
| flickr | 89,250 | 449,878 | 7 | 0.3195 | 0.3221 | 0.0698 | 0.0941 | 0.01 | 0.01 | 0.2264 | M5, T5 |
| deezer-europe | 28,281 | 92,752 | 2 | 0.5251 | 0.5299 | 0.0304 | 0.0304 | 0.00 | 0.00 | 0.0310 | M5, T5 |

Ek (T5'te, M5'te yok veya tersi): lastfm-asia (T5: 0.87/0.83/0.77/0.86/LI 0.74/0.68), facebook, github,
twitter-hate, ogbn-arxiv (0.65/0.64/0.42/0.59/0.45/0.53), ogbn-products, twitch-de/pt/gamers, genius,
arxiv-year, snap-patents, wiki — tam satırlar T5'te.

**Klasik heterofilik setler (yalnız h_edge/β mevcut; h_adj/LI literatürde bulunamadı → kendimiz hesaplarız):**

| Veri seti | h_edge [zhu_2020_beyond, Tablo 5] | β = h_node [pei_2020_geomgcn, Tablo 4] | n / \|E\| (H2GCN T5) |
|---|---|---|---|
| texas | 0.11 | 0.06 | 183 / 295 |
| wisconsin | 0.21 | 0.16 | 251 / 466 |
| cornell | 0.30 | 0.11 | 183 / 280 |
| actor | 0.22 | 0.24 | 7,600 / 26,752 |
| squirrel (orijinal) | 0.22 | 0.22 | 5,201 / 198,493 |
| chameleon (orijinal) | 0.23 | 0.25 | 2,277 / 31,421 |

- **chameleon/squirrel-filtered:** düğüm sayısı 890 / 2,223 [platonov_2023_critical, Tablo 1]; homofili
  değerleri **literatürde bulunamadı** (I3 yalnız 5 yeni seti verir) → bizim hesabımız, kaynak: türetilmiş.
- **WikiCS:** bu oturumda kaynaklı homofili değeri bulunamadı → türetilmiş (Zheng 2024'ün 31 setinde var;
  tablo değerleri çekilmedi).
- Not: H2GCN Tablo 5 Cora için "6 sınıf", CiteSeer için "7 sınıf" yazar (Cora=7, CiteSeer=6 bilinen değer;
  T5 ile çelişir) → sınıf sayısında T5/M5 esas.

**Tolerans:** M5 4 ondalık → ±0.0005 (yuvarlama); T5/I3 2 ondalık → ±0.005. Yönlü/yönsüz kenar sayımı
ve öz-döngüler sonucu değiştirir (bkz. §7); bu toleransın dışına çıkış = önişleme farkı, ölçü hatası değil.

### 3b. Model performansları (ICLR 2023 Tablo 4 + Tablo 2), 10 split ort ± std

**[platonov_2023_critical, Tablo 4]** — roman-empire, amazon-ratings: accuracy (%); minesweeper, tolokers,
questions: ROC AUC (%).

| Model | roman-empire | amazon-ratings | minesweeper | tolokers | questions |
|---|---|---|---|---|---|
| ResNet (MLP) | 65.88±0.38 | 45.90±0.52 | 50.89±1.39 | 72.95±1.06 | 70.34±0.76 |
| ResNet+SGC | 73.90±0.51 | 50.66±0.48 | 70.88±0.90 | 80.70±0.97 | 75.81±0.96 |
| ResNet+adj | 52.25±0.40 | 51.83±0.57 | 50.42±0.83 | 78.78±1.11 | 75.77±1.24 |
| GCN | 73.69±0.74 | 48.70±0.63 | 89.75±0.52 | 83.64±0.67 | 76.09±1.27 |
| SAGE | 85.74±0.67 | 53.63±0.39 | 93.51±0.57 | 82.43±0.44 | 76.44±0.62 |
| GAT | 80.87±0.30 | 49.09±0.63 | 92.01±0.68 | 83.70±0.47 | 77.43±1.20 |
| GAT-sep | 88.75±0.41 | 52.70±0.62 | 93.91±0.35 | 83.78±0.43 | 76.79±0.71 |
| GT | 86.51±0.73 | 51.17±0.66 | 91.85±0.76 | 83.23±0.64 | 77.95±0.68 |
| GT-sep | 87.32±0.39 | 52.18±0.80 | 92.29±0.47 | 82.52±0.92 | 78.05±0.93 |

**[platonov_2023_critical, Tablo 2]** — accuracy (%), filtered sürümler (orijinal parantezde):

| Model | squirrel-filtered | chameleon-filtered |
|---|---|---|
| ResNet | 36.55±1.82 (orij. 33.88±1.79) | 36.73±4.71 (orij. 49.52±1.73) |
| GCN | 39.47±1.47 (39.06±1.52) | 40.89±4.12 (50.18±3.29) |
| SAGE | 36.09±1.99 (35.83±1.32) | 37.77±4.14 (50.18±1.78) |
| GAT | 35.62±2.06 (32.21±1.63) | 39.21±3.08 (45.02±1.75) |
| GT | 36.30±1.98 (31.61±1.10) | 38.87±3.66 (44.93±1.40) |
| ResNet+adj | 38.37±1.99 (65.46±1.58) | 38.67±3.87 (71.07±2.23) |

**Klasik setler, Geom-GCN 10 split (48/32/20 sınıf-başı)** — [zhu_2020_beyond, Tablo 5], accuracy (%):

| Veri seti | MLP | GCN | GraphSAGE | GAT |
|---|---|---|---|---|
| texas | 81.89±4.78 | 59.46±5.25 | 82.43±6.14 | 58.38±4.45 |
| wisconsin | 85.29±3.61 | 59.80±6.99 | 81.18±5.56 | 55.29±8.71 |
| cornell | 81.08±6.37 | 57.03±4.67 | 75.95±5.01 | 58.92±3.32 |
| actor | 35.76±0.98 | 30.26±0.79 | 34.23±0.99 | 26.28±1.73 |
| squirrel (orij.) | 29.68±1.81 | 36.89±1.34 | 41.61±0.74 | 30.62±2.11 |
| chameleon (orij.) | 46.36±2.52 | 59.82±2.58 | 58.73±1.68 | 54.69±1.95 |
| citeseer | 72.41±2.18 | 76.68±1.64 | 76.04±1.30 | 75.46±1.72 |
| pubmed | 86.65±0.35 | 87.38±0.66 | 88.45±0.50 | 84.68±0.44 |
| cora | 74.75±2.22 | 87.28±1.26 | 86.90±1.04 | 82.68±1.80 |

**Planetoid public split (140/500/1000)** — GCN 81.5 / 70.3 / 79.0 (Cora/CiteSeer/PubMed) [kipf_2017_gcn, Tablo 2];
GAT 83.0±0.7 / 72.5±0.7 / 79.0±0.3 [velickovic_2018_gat, Tablo 2]. (MLP satırı bu iki tabloda doğrulanmadı.)

**Bağımsız yeniden-üretim / aralık:**
- [luo_2024_classic, Tablo 3] GCN/SAGE/GAT için yandex sayılarını yeniden yazar (GCN roman-empire 73.69±0.74,
  SAGE 85.74±0.67 — birebir aynı; **ancak "GAT" satırı yandex'in GAT-sep satırıdır**: 88.75, 52.70, 93.91, 76.79)
  ve kendi ayarlı sürümlerini verir (5 seed, resmî split): GCN* roman-empire 91.27±0.20, amazon-ratings 53.80±0.60,
  minesweeper 97.86±0.24, questions 79.02±0.60; SAGE* 91.06±0.27 / 55.40±0.21 / 97.77±0.62 / 77.21±1.28;
  GAT* 90.63±0.14 / 55.54±0.51 / 97.73±0.73 / 77.95±0.51; squirrel-f GCN* 45.01±1.63, chameleon-f GCN* 46.29±3.40.
  Chameleon-f GCN: Luo 41.31±3.05 vs Platonov 40.89±4.12 → iki kaynak arası fark 0.42 (std içinde).
  **Sonuç:** varsayılan yapılandırmanın bağımsız birebir reprodüksiyonu bu oturumda bulunamadı; Luo vd. üst
  sınırı (ayarlı) verir. GNN–MLP farkı **hiperparametre ayarına çok duyarlıdır** (roman-empire GCN: 73.69 → 91.27).
- ResNet (MLP) için bağımsız sayı bulunamadı.

### 3c. `replikasyon_kapisi.py` argümanları (HAZIR)

Tolerans kuralı: tek-değerli literatür → `tolerans = 2 × bildirilen std` (10 split; ddof=1). Fark (gap)
metrikleri için `2·sqrt(σ_GNN² + σ_MLP²)` (bağımsızlık varsayımı; split-eşli olduğu için muhafazakâr).
Ölçek: metrics.json yüzde ise aşağıdaki gibi; [0,1] ise tüm sayıları 100'e böl.

```text
# K1 — Homofili hesabı doğrulaması (deterministik; M5 4 ondalık)
--metrik h_adj_roman_empire  --yon max --lit -0.0468 --lit-ust -0.0468 --tolerans 0.0005 --kaynak "Mironov & Prokhorenkova 2025, PMLR 269, Tablo 5"
--metrik h_edge_questions    --yon max --lit 0.8396  --lit-ust 0.8396  --tolerans 0.0005 --kaynak "Mironov & Prokhorenkova 2025, PMLR 269, Tablo 5"
--metrik h_class_tolokers    --yon max --lit 0.1801  --lit-ust 0.1801  --tolerans 0.0005 --kaynak "Mironov & Prokhorenkova 2025, PMLR 269, Tablo 5"
--metrik li_edge_roman_empire --yon max --lit 0.11   --lit-ust 0.11    --tolerans 0.005  --kaynak "Platonov vd. 2023, NeurIPS 36, Ek Tablo 5 (LI_edge)"
--metrik li_edge_cora        --yon max --lit 0.59    --lit-ust 0.59    --tolerans 0.005  --kaynak "Platonov vd. 2023, NeurIPS 36, Ek Tablo 5 (LI_edge)"

# K2 — Rakip GNN/MLP eğitimi (yandex varsayılanı, 10 resmî split)  [ANA KAPI]
--metrik test_acc_sage_roman_empire   --yon max --lit 85.74 --lit-ust 85.74 --tolerans 1.34 --kaynak "Platonov vd. 2023, ICLR, Tablo 4 (SAGE 85.74±0.67)"
--metrik test_acc_resnet_roman_empire --yon max --lit 65.88 --lit-ust 65.88 --tolerans 0.76 --kaynak "Platonov vd. 2023, ICLR, Tablo 4 (ResNet 65.88±0.38)"
--metrik test_auc_gcn_minesweeper     --yon max --lit 89.75 --lit-ust 89.75 --tolerans 1.04 --kaynak "Platonov vd. 2023, ICLR, Tablo 4 (GCN 89.75±0.52)"
--metrik test_auc_resnet_minesweeper  --yon max --lit 50.89 --lit-ust 50.89 --tolerans 2.78 --kaynak "Platonov vd. 2023, ICLR, Tablo 4 (ResNet 50.89±1.39)"
--metrik test_acc_gcn_chameleon_filtered --yon max --lit 40.89 --lit-ust 41.31 --tolerans 8.24 --kaynak "Platonov vd. 2023 ICLR Tablo 2 (40.89±4.12); Luo vd. 2024 Tablo 3 (41.31±3.05)"

# K3 — Hedef değişkenin kendisi (türetilmiş fark; literatür bileşenlerinden)
--metrik gap_sage_resnet_roman_empire --yon max --lit 19.86 --lit-ust 19.86 --tolerans 1.54 --kaynak "türetilmiş: Platonov vd. 2023 ICLR Tablo 4, 85.74−65.88; tol=2·sqrt(0.67²+0.38²)"
```

Gerekçe notları: (i) chameleon-filtered toleransı geniş (std 4.12, 890 düğüm) → ana kapı olarak kullanılmaz,
yalnız bilgi. (ii) ResNet toleransı 0.76 dar; GPU determinizmsizliği nedeniyle SARI çıkarsa protokol farkı
belgelenerek `max(2σ, 1.0)` önerilir. (iii) Önerilen ana kapı: K1 (tümü) + K2'nin ilk iki satırı.

---

## 4. Değerlendirme protokolü

- **Split'ler:** 5 yeni set + filtered chameleon/squirrel: `.npz` içindeki **10 resmî 50/25/25** maskesi
  [platonov_2023_critical, §4 / Ek A]; PyG `HeterophilousGraphDataset` aynı maskeleri `train_mask[:, i]`
  olarak verir. Orijinal chameleon/squirrel/actor/WebKB: Geom-GCN'in **10 sabit split'i** (PyG
  `split='geom-gcn'`); Geom-GCN metni "60/20/20" der [pei_2020_geomgcn, §5] fakat dağıtılan split'ler
  **48/32/20** sınıf-başıdır [zhu_2020_beyond, §5] → makalede "Geom-GCN yayımlı split'leri (48/32/20)" yazılmalı.
  Planetoid: konu kartı "10 seed'li split" der; iki seçenek: (a) PyG `split='geom-gcn'` 10 split → H2GCN Tablo 5
  MLP/GCN çıpasıyla doğrudan kıyas (önerilen); (b) 10 rastgele 50/25/25 → yandex/Zheng 2024 (Ek D.2) ile aynı
  oran. Public split (140/500/1000) ile karıştırılmaz (alan-protokolleri: fark 2–5 puan).
- **Metrik:** ikili setlerde (minesweeper, tolokers, questions) ROC AUC, diğerlerinde accuracy [platonov_2023_critical, Tablo 4].
- **Eğitim:** Adam, lr 3e-5, 1000 adım, en iyi val adımı seçimi, hidden 512, dropout 0.2, katman ∈ {1,…,5}
  seçimi, her GNN katmanından sonra 2 katmanlı MLP + artık bağlantı + LayerNorm, GAT/GT 8 başlık
  [platonov_2023_critical, Ek A]. Makale heterofiliye-özel modeller için "patience 100" erken durdurma der;
  temel modellerin kodunda erken durdurma yoktur (yalnız en iyi val seçimi).
  Zheng 2024 alternatif: Adam lr 1e-3, en çok 1000 epoch, patience 40, 50/25/25 × 10 run [zheng_2024_missing, Ek D.2–D.3].
- **GNN–MLP farkı literatürde nasıl tanımlanmış:**
  - *Mutlak fark (puan):* Zheng 2024 Ek D.9 — "performance differences of GNNs with MLP" (GCN−MLP, SAGE−MLP, GAT−MLP), Pearson + p.
  - *İkili/istatistiksel:* Luan 2023 — 100 rastgele split'te hipotez testi, p≤0.05 → "GNN üstün"; homofili ölçüsünde eşik 0.5.
  - *Üç sınıflı taksonomi:* Luan 2024 — "malignant" (grafik-farkında modeller tutarlı biçimde altta, ör. Cornell, Deezer-Europe),
    "benign" (tutarlı biçimde üstte, ör. chameleon, squirrel), "ambiguous" (doğrusal/doğrusal-olmayan tutarsız: Penn94, pokec, snap-patents).
  - *Göreli fark:* bu taramada standart bir göreli tanım bulunamadı. **Öneri (ön-kayıt):** birincil Δ = GNN − ResNet
    (puan, split-eşli, 10 split ortalaması); ikincil Δ_norm = (GNN − MLP)/(100 − MLP) (kalan hata payına göre),
    çünkü accuracy (şans 100/C) ile ROC AUC (şans 50) aynı ölçekte değildir.

---

## 5. Ölçü–performans korelasyonu: literatürde bildirilen sayılar (eşik belirleyici)

| Kaynak | Hedef | Veri | Korelasyon | Değerler |
|---|---|---|---|---|
| [zheng_2024_missing, Ek D.9 Tablo 5] | **GNN−MLP farkı** | 31 gerçek set | Pearson (p) | **GCN−MLP / SAGE−MLP / GAT−MLP:** h_edge 0.2937 (p=0.109) / 0.1189 (0.524) / 0.2073 (0.263); h_node 0.2930 / 0.1155 / 0.2316; h_class 0.0454 / 0.0075 / 0.0459; h_adj 0.1420 (0.446) / 0.0500 (0.790) / 0.1101 (0.556); LI 0.1338 (0.473) / 0.0012 (0.995) / 0.0674 (0.719); h_agg 0.1220 / 0.2497 / 0.1542; h_GNB 0.2740 / 0.1721 / 0.2689; **h_KR 0.3582 (p=0.048)** / 0.2650 (0.150) / 0.3336 (0.067); Tri-Hom 𝒥^𝒢 0.2903 (0.113) / 0.2333 (0.207) / 0.2860 (0.119) |
| [zheng_2024_missing, Tablo 1] | Mutlak doğruluk (MLP, GCN, SAGE, GAT) | 31 gerçek set | Pearson | Tri-Hom 𝒥^𝒢 0.6223–0.6731; h_class 0.5790–0.6169; h_agg 0.5617–0.6040; h_edge 0.4441–0.5663 |
| [platonov_2023_characterizing, Tablo 3] | Mutlak doğruluk | SBM (>20 000 deney/model) | Spearman | LI_edge 0.76–0.93; h_adj 0.05–0.19 |
| [platonov_2023_characterizing, Tablo 6] | Mutlak doğruluk | LFR | Spearman | LI_edge 0.96–0.99; h_adj 0.68–0.79 |
| [platonov_2023_characterizing, Tablo 4] | Mutlak doğruluk | Yarı-sentetik Cora/CiteSeer | Spearman | LI_edge 0.51–0.80; h_edge/h_node/h_class/h_adj −0.19…−0.54 |
| [luan_2023_when, Tablo 1] | GNN üstün mü (ikili) | 9 gerçek set × 2 çift = 18 | Hata sayısı | homofili ölçüleri ≥5/18; KR/GNB 1/18 |

**Eşikler (hipotez kartı / `beklenti.json` için öneri):**
- *Literatürün en iyisi (gerçek veri, sürekli fark):* |r| ≈ 0.36 (h_KR, GCN−MLP, n=31). LI ve h_adj ≈ 0.0–0.14.
- *Anlamlı geçme:* önerilen öngörücü Spearman ρ ile en iyi rakibi **bağımlı korelasyon testi** (Steiger/Williams
  veya veri-seti düzeyinde bootstrap) ile geçmeli; n≈15–20 sette r farkı ≥ ~0.3 olmadan anlamlılık beklenmemeli (türetilmiş yorum).
- *"Görülmemiş kadar iyi" (İNCELE) eşiği:* gerçek veri setlerinde GNN−MLP farkıyla **|ρ| ≥ 0.80** ya da LOO karar
  doğruluğu 18/18 benzeri tam ayrım → sızıntı denetimi zorunlu (bkz. §7-1: test etiketleriyle hesaplanan ölçü).
  `tavan` kuralı: `spearman_gap <= 0.80` aksi hâlde İNCELE.
- *Sentetik veride* ρ 0.9+ normaldir (LFR LI 0.96–0.99) → sentetik sonuç "görülmemiş" sayılmaz.

**Açık literatür boşluğu (konumlandırma):** (1) Hiçbir çalışma ölçüleri, *güçlü ve sabit protokollü* MLP/GNN
(Platonov ICLR 2023 yapılandırması) ile ölçülmüş **sürekli GNN−MLP farkına** karşı, **ön-kayıtlı** ve
**bağımlı-korelasyon testli** biçimde sınamamıştır; Zheng 2024'ün tek gap analizi ekte, Pearson, 31 heterojen-protokollü
sette ve zayıf (≤0.36). (2) Etiket-yalnız ölçüler (h_edge…LI) minesweeper'da başarısız: h_adj 0.0094, LI 0.00,
fakat SAGE−ResNet farkı +42.62 ROC AUC puanı (türetilmiş: 93.51−50.89) → öznitelik-bilgili öngörücü (KR/GNB,
Tri-Hom, ResNet+SGC farkı) gerekçesi. (3) Ölçülerin yalnız **eğitim etiketleriyle** hesaplanıp karar kuralına
dönüştürülmesi literatürde sistematik değerlendirilmemiştir.

---

## 6. Strateji listesinin literatür karşılıkları ve bildirilen etkiler

| Strateji (konu kartı) | Literatür karşılığı | Bildirilen etki |
|---|---|---|
| 1. Tüm graflarda ölçüleri hesapla | [zheng_2024_missing] 23 ölçü × 31 set; [mironov_2025_revisiting] Tablo 5; [platonov_2023_characterizing] Tablo 5 | Değerler §3a |
| 2. GNN–MLP farkıyla korelasyon | [zheng_2024_missing, Ek D.9] | Pearson ≤ 0.36 (§5) |
| 3. Sentetik graf, sürekli homofili taraması | CSBM-H [luan_2023_when] (orta-homofili tuzağı, "mid-homophily pitfall"); CSBM-3H [zheng_2024_missing]; SBM/LFR [platonov_2023_characterizing]; hedefli heterofilik kenar ekleme [ma_2022_homophily]; GraphWorld [palowitch_2022_graphworld]; RG/PA/GenCat [luan_2024_revealing] | Ma 2022: Cora'ya 24 072 heterofilik kenar eklenince h 0.81→0.247, GCN doğruluğu V-şekli; minimumda (h≈0.25) ≈%86, orijinalden yüksek; CiteSeer h 0.650→0.176. Gürültü γ düşük homofilide etkiyi büyütür. Platonov SBM'de LI ρ 0.76–0.93 |
| 4. "GNN kullanmalı mı?" karar kuralı | CPM hipotez testi, p≤0.05 [luan_2023_when]; dikkat tasarımı reçetesi (homofili + ortalama derece) [kim_2021_friendly]; malign/benign/belirsiz taksonomisi [luan_2024_revealing] | Luan 2023: 1/18 hata vs ≥5/18 (homofili, eşik 0.5) |
| 5. Metodolojik temiz değerlendirme | [platonov_2023_critical] (sızıntı), [shchur_2018_pitfalls] (split'e göre sıralama değişir), [luo_2024_classic] (ayar etkisi) | Chameleon-f: sızıntı kaldırılınca ResNet+adj 71.07→38.67; GCN roman-empire ayarla 73.69→91.27 |

Ek bağlam: yapısal farklılık — GNN'ler homofilik graftaki homofilik düğümlerde iyi, karşıt düğüm kümesinde kötü
[mao_2023_demystifying]; yerel homofili kayması [loveland_2024_performance]; heterofili vs nadirlik (2026 ön-baskı)
[ness_2026_disentangling]; GraphLand'de GBDT+grafik öznitelikleri GNN'e rakip [bazhenov_2025_graphland] (MLP yerine
GBDT tabanı tartışılabilir — kapsam dışı öneri).

---

## 7. Bilinen tuzaklar

1. **Test etiketi sızıntısı (ölçü hesabında):** Literatür ölçüleri *tüm* etiketlerle hesaplar (veri seti karakterizasyonu).
   "GNN kullanmalı mı?" karar kuralı için ölçü **yalnız eğitim (ve val) etiketleriyle** hesaplanmalı; aksi hâlde öngörü
   gücü şişer. Her iki sürüm raporlanmalı (önerimiz).
2. **chameleon/squirrel tekrarlı düğümler:** squirrel 5,201 düğümün 2,978'i, chameleon 2,277'nin 1,387'si tekrar;
   SAGE doğruluğu tekrarlarda 51.69±1.68 / 74.89±2.05, tekrar-olmayanlarda 34.67±2.30 / 46.17±3.21
   [platonov_2023_critical, Tablo 1]. Filtre: "gelen kenarı olmayan ve aynı aylık trafik + aynı çıkış kenar kümesine
   sahip başka bir düğüm bulunan" düğümler silinir. **Yalnız `*_filtered.npz` kullanılmalı**; orijinal sürümde sıralamalar
   değişir (FSGNN 1.→10., squirrel) [aynı, Tablo 2]. Veri kökeni: [rozemberczki_2021_multiscale].
3. **WebKB küçüklüğü/dengesizliği:** 183–251 düğüm, 295–499 kenar; Texas'ta tek düğümlü sınıf (33/1/18/101/30),
   Cornell 38/16/30/82/17, Wisconsin 10/70/118/32/21 [platonov_2023_critical, Ek Tablo 6]. Std 4–9 puan
   [zhu_2020_beyond, Tablo 5] → korelasyon analizinde ağırlıklandırma veya duyarlılık analizi (WebKB'siz) önerilir.
4. **Ölçülerin sınıf sayısı/dengesine bağımlılığı:** h_edge ve h_node C ve sınıf dengesine duyarlı; ikili dengesiz
   setlerde yüksek (questions h_edge 0.8396 vs h_adj 0.0207; minesweeper 0.6828 vs 0.0094) [mironov_2025_revisiting, Tablo 5].
   h_class [·]₊ kırpması; h_adj negatif olabilir; h_unb roman-empire'da −0.4913 → ölçeklerin farklılığı nedeniyle
   **Pearson yerine Spearman** (sıra) birincil öneri.
5. **Yönlü/yönsüz önişleme:** PyG `HeterophilousGraphDataset` güncel sürümde `to_undirected` uygular; PyG 2.3.0
   kaynağında bu satır yoktur → sürüm pinlenmeli (|E| değerleri yönsüz tekil kenar sayısıdır: roman-empire 32,927).
   yandex kodu `dgl.to_bidirected`. Öz-döngü eklenmemeli (h_edge'i şişirir).
6. **Metrik karışımı:** accuracy ve ROC AUC aynı fark ölçeğinde değildir (§4) → ya metrik-türüne göre ayrı analiz
   ya da normalize Δ.
7. **Hiperparametre ayarı farkı belirler:** varsayılan vs ayarlı GCN (roman-empire 73.69 vs 91.27) [luo_2024_classic]
   → GNN ve MLP'ye **eşit ayar bütçesi** ön-kayıtta sabitlenmeli; aksi hâlde "fark" ayar artefaktıdır.
8. **Split türü karışımı:** Geom-GCN 48/32/20 vs 60/20/20 metin uyuşmazlığı; public vs rastgele split [shchur_2018_pitfalls].
9. **Kenar sayısı farkları:** PubMed |E| 44,324 (T5) vs 44,327 (H2GCN); actor 26,659 vs 26,752 → farklı önişleme;
   kendi hesabımızda kaynak sürüm yazılmalı.

---

## 8. Türkçe / TR Dizin notu

DergiPark ve genel aramada ("graf sinir ağları homofili heterofili", "çizge sinir ağları heterofili") GNN homofili
ölçüleri üzerine Türkçe hakemli çalışma **bulunamadı** (2026-10-14; arama sığdır, TR Dizin veritabanında doğrudan
sorgu yapılmadı). Bu, Türkçe literatürde boşluk olarak belirtilebilir; ancak "ilk Türkçe çalışma" iddiası için TR Dizin
ve YÖK Tez'de ayrıca tarama gerekir.

**Terim önerileri:** homofili (homophily), heterofili (heterophily), kenar homofilisi (edge homophily), düğüm homofilisi
(node homophily), sınıf homofilisi (class homophily), düzeltilmiş homofili (adjusted homophily), etiket
bilgilendiriciliği (label informativeness), toplama homofilisi (aggregation homophily), yansız homofili (unbiased
homophily), çizge/graf sinir ağı (graph neural network, GNN), çok katmanlı algılayıcı (MLP), düğüm ayırt edilebilirliği
(node distinguishability), veri sızıntısı (data leakage), ön-kayıt (pre-registration), bağlamsal stokastik blok modeli
(contextual stochastic block model, CSBM).

---

## 9. Belirsizlikler ve doğrulanamayanlar

- Luan 2023 hata sayıları ("en az 5 → 1, 18 durumdan") arXiv/ar5iv HTML'den okundu; araç bir kez "55 → 11" diye
  bozuk aktardı, ikinci okumada "5–7 hata / 1 hata" teyit edildi. PDF ile son kontrol önerilir (Tablo 1).
- Zheng 2024 Ek D.9 değerleri iki ayrı okumada aynı çıktı; tablo numarası arXiv HTML'e göredir (proceedings PDF'de farklı olabilir).
- Platonov NeurIPS 2023 tablo numaraları arXiv v5 HTML'e göredir (Tablo 5 = ek veri seti istatistikleri).
- Filtered chameleon/squirrel ve WikiCS için kaynaklı homofili değeri bulunamadı.
- Zheng 2022 survey'in TKDE künyesi (cilt/DOI) ve Luan 2024'ün ICANN künyesi doğrulanamadı → arXiv olarak girildi.
- GraphWorld KDD sayfa aralığı, GraphSAGE NeurIPS sayfa aralığı (resmî BibTeX'te boş), Luo 2024 ve GraphLand proceedings
  sayfaları doğrulanmadı → boş bırakıldı.

---

## 10. Kaynak listesi (URL + erişim tarihi)

Tümü 2026-10-14 tarihinde erişildi.

- https://arxiv.org/abs/2209.06177 ; https://arxiv.org/html/2209.06177v5 (Tablo 2–6) ; https://proceedings.neurips.cc/paper_files/paper/2023/file/01b681025fdbda8e935a66cc5bb6e9de-Bibtex.bib
- https://arxiv.org/abs/2302.11640 ; https://arxiv.org/html/2302.11640v2 (Tablo 1–4, Ek A, Tablo 6) ; https://iclr.cc/virtual/2023/poster/11466
- https://github.com/yandex-research/heterophilous-graphs ; https://api.github.com/repos/yandex-research/heterophilous-graphs/commits ; https://raw.githubusercontent.com/yandex-research/heterophilous-graphs/main/train.py ; .../utils.py ; .../datasets.py ; https://github.com/yandex-research/heterophilous-graphs/tree/main/data
- https://arxiv.org/abs/2304.14274 ; https://arxiv.org/html/2304.14274v4 ; https://ar5iv.labs.arxiv.org/html/2304.14274 ; https://proceedings.neurips.cc/paper_files/paper/2023/file/5ba11de4c74548071899cf41dec078bf-Bibtex.bib
- https://arxiv.org/abs/2210.07606 ; https://proceedings.neurips.cc/paper_files/paper/2022/file/092359ce5cf60a80e882378944bf1be4-Bibtex.bib
- https://arxiv.org/abs/2406.18854 ; https://arxiv.org/html/2406.18854 (Tablo 1, Ek D.2–D.3, D.9 Tablo 5) ; https://proceedings.neurips.cc/paper_files/paper/2024/file/7e810b2c75d69be186cadd2fe3febeab-Bibtex.bib
- https://arxiv.org/abs/2412.09663 ; https://arxiv.org/html/2412.09663v1 (Tablo 5) ; https://proceedings.mlr.press/v269/mironov25a.html
- https://arxiv.org/abs/2409.05755 ; https://arxiv.org/html/2409.05755v3 ; https://arxiv.org/abs/2407.09618
- https://ar5iv.labs.arxiv.org/html/2006.11468 (Tablo 5) ; https://proceedings.neurips.cc/paper_files/paper/2020/file/58ae23d878a47004366189884c2f8440-Bibtex.bib
- https://ar5iv.labs.arxiv.org/html/2002.05287 (Tablo 4) ; https://openreview.net/forum?id=S1e2agrFvS
- https://ar5iv.labs.arxiv.org/html/2110.14446 ; https://arxiv.org/abs/2110.14446 ; https://proceedings.neurips.cc/paper_files/paper/2021/file/ae816a80e4c1c56caa2eb4e1819cbb2f-Bibtex.bib
- https://arxiv.org/abs/2106.06134 ; https://ar5iv.labs.arxiv.org/html/2106.06134 ; https://iclr.cc/virtual/2022/poster/6329
- https://arxiv.org/abs/2306.01323 ; https://proceedings.neurips.cc/paper_files/paper/2023/file/74f1edadbdf495e7258ee8db7b1d3acd-Bibtex.bib
- https://arxiv.org/abs/2203.00112 ; https://doi.org/10.1145/3534678.3539203
- https://arxiv.org/abs/2202.07082 ; https://proceedings.mlr.press/v231/loveland24a.html ; https://arxiv.org/pdf/2204.04879 ; https://iclr.cc/virtual/2021/poster/2604
- https://arxiv.org/abs/2406.08993 ; https://arxiv.org/html/2406.08993 (Tablo 2–3)
- https://arxiv.org/abs/2409.14500 ; https://arxiv.org/abs/2608.14823
- https://ar5iv.labs.arxiv.org/html/1609.02907 ; https://ar5iv.labs.arxiv.org/html/1710.10903 ; https://proceedings.neurips.cc/paper_files/paper/2017/file/5dd9db5e033da9c6fb5ba83c7a7ebea9-Bibtex.bib ; https://www.ijcai.org/proceedings/2021/bibtex/214 ; https://proceedings.mlr.press/v48/yanga16.html ; https://arxiv.org/abs/1811.05868 ; https://arxiv.org/abs/1903.02428 ; https://doi.org/10.1109/CVPR.2016.90
- https://academic.oup.com/comnet/article/doi/10.1093/comnet/cnab014/6271062 ; https://arxiv.org/abs/cond-mat/0209450
- https://api.github.com/repos/SitaoLuan/When-Do-GNNs-Help/commits ; https://api.github.com/repos/SitaoLuan/ACM-GNN/commits ; https://api.github.com/repos/zylMozart/Disentangle_GraphHom/commits
- https://www.dgl.ai/dgl_docs/generated/dgl.adjusted_homophily.html ; https://doc.dgl.ai/generated/dgl.edge_label_informativeness.html ; https://pytorch-geometric.readthedocs.io/en/2.5.2/_modules/torch_geometric/utils/_homophily.html ; https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/datasets/heterophilous_graph_dataset.html ; https://pytorch-geometric.readthedocs.io/en/2.3.0/_modules/torch_geometric/datasets/heterophilous_graph_dataset.html ; https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Planetoid.html
