# Homofili Ölçüleri ve Düğüm Sınıflandırmasında GCN ile GraphSAGE Kazancı

[![Kod lisansı: MIT](https://img.shields.io/badge/kod-MIT-blue.svg)](LICENSE)
[![Kayıt lisansı: CC BY 4.0](https://img.shields.io/badge/kayıtlar-CC%20BY%204.0-lightgrey.svg)](#lisans)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](env/README.md)
[![PyTorch 2.7.1+cu118](https://img.shields.io/badge/pytorch-2.7.1%2Bcu118-ee4c2c.svg)](env/requirements.lock)
[![PyG 2.8.1](https://img.shields.io/badge/PyG-2.8.1-3C2179.svg)](env/README.md)
[![Ön-kayıt: SHA-256 Mühürlü](https://img.shields.io/badge/ön--kayıt-83%2F83%20SHA--256-brightgreen.svg)](hipotezler/KILIT.md)

Aşağıdaki makalenin kodları, ön-kayıt mühürleri, tüm deney kayıtları ve LaTeX kaynağı:

> **Homofili ölçüleri ve düğüm sınıflandırmasında GCN ile GraphSAGE kazancı: On dokuz grafta önceden kilitlenmiş analiz planıyla sızıntısız bir değerlendirme**
> Ufuk Asil — Mühendislik Fakültesi, OSTİM Teknik Üniversitesi, Ankara, Türkiye

![Aile-D ön-kayıtlı kartları ve Aile-K ablasyonlarının rakibe göre Spearman korelasyon farkları](figurler/f2_orman.png)

*Makalenin Şekil 2'si. En iyi sızıntısız rakip olan yalnızca eğitim etiketli `CPM-KR`'ye ($\rho_{\mathrm{val}}=0.49$) göre $\Delta\rho$ farkları ve %95 graf-bootstrap güven aralıkları ($B=5000$, $n=19$ graf). Üstte ön-kayıtlı doğrulayıcı kartlar (Aile-D, H01–H04); altta karar üretmeyen keşif ablasyonları (Aile-K). Dört Aile-D kartının hiçbiri Holm düzeltmesinden ($m=4$) sonra rakibi geçememiştir.*

## Çalışmanın özeti

Homofili ölçüleri, graf sinir ağlarının (GNN) graf kullanmayan güçlü bir tabana (ResNet) göre sağlayacağı kazancı model eğitmeden kestirebilir mi? Sekiz aileden 19 gerçek grafta, sabit ve sızıntısız bir protokol altında 10 mevcut ölçüyü (hem tam etiketlerle hem yalnızca eğitim etiketleriyle; toplam 20 rakip) ve analiz planı koşumdan önce SHA-256 ile kilitlenmiş 4 yeni öngörücüyü (`H01`–`H04`) karşılaştırdık.

- **Sızıntısız ve replikasyonlu taban.** Platonov vd. (ICLR 2023) protokolü PyG portunda 5/5 kapıda YEŞİL olarak tekrarlandı; mevcut homofili ölçüleri ise 95/99 kapıda literatürle doğrulandı. Tüm verilerde bölünme içi ve bölünmeler arası etiket sızıntısı sıfırlandı.
- **Ön-kayıtlı sonuç belirsiz-olumsuz.** Yirmi rakip arasında en yüksek korelasyonu eğitim etiketli `CPM-KR` verdi ($\rho_{\mathrm{val}}=0.49$, %95 GA $[-0.01, 0.82]$). Ön-kayıtlı dört kartın hiçbiri bu rakipten istatistiksel olarak ayırt edilemedi (Holm düzeltmeli $p \geq 0.952$; doğrulama ve testte tümü `ÖLDÜR`). $n=19$'da %80 güçle saptanabilir en küçük fark $\Delta\rho \approx 0.29$–$0.44$ olduğundan sorun ölçü kadar örneklem gücündedir.
- **Protokol seçimi hedefi yarıdan fazla küçültüyor (`H05`).** Planetoid graflarında (Cora, CiteSeer, PubMed) bölünme şeması `random20`'den `%60/20/20`'ye geçtiğinde GNN kazancı ($\Delta^{*}_{\mathrm{val}}$) %49–75 daraldı (Cora'da $-13.5$ puan) ve 20 rakip ölçünün 8'inde korelasyon $|\Delta\rho| \geq 0.10$ oynadı.
- **Plan dışı keşif ve ölçek duyarlılığı.** Ego ve ham komşu özniteliklerini birleştiren $[X \| AX]$ haritası keşif ablasyonunda $\rho_{\mathrm{val}}=0.86$'ya ($\rho_{\mathrm{test}}=0.79$) ulaştı; ancak seçim düzeltmesinden sonra anlamlı değildir ($p=0.056$–$0.355$) ve uyumu ego bloğu ölçeğine ($\alpha=1$ tepesi) duyarlıdır. Bağımsız graflarda ön-kayıtlı tek bir testle doğrulanması gerekir.

## Görsel bulgular

### Rakip ölçünün doygunluğu ve öznitelik haritasının etkisi

![19 grafta GNN kazancı ile train CPM-KR, H02 ve keşif haritası saçılım grafiği](figurler/f1_sacilim.png)

*On dokuz grafta bölünme-eşli GNN kazancı ($\Delta^{*}_{\mathrm{val}}$ [puan]) ile (a) en iyi rakip eğitim etiketli `CPM-KR`, (b) ön-kayıtlı `H02` ve (c) plan dışı keşif $[X \| AX]$ ilişkisi. Rakip `CPM-KR`, 19 grafın 9'unda tam $0$ değerinde tıkanmaktadır.*

### Bölünme şemasının GNN kazancına etkisi (H05)

![Planetoid graflarında random20 ve 60/20/20 bölünme şeması karşılaştırması](figurler/f3_planetoid.png)

*Planetoid graflarında yalnızca bölünme şemasının değiştirilmesi incelenen 15 bölünmenin 15'inde de $\Delta^{*}_{\mathrm{val}}$ kazancını küçülttü: Cora $27.4 \to 13.9$, CiteSeer $13.2 \to 3.3$, PubMed $6.5 \to 1.6$ yüzde puan.*

### Ego bloğu ölçeğine duyarlılık

![Ego bloğu ölçeği alfa taraması grafiği](figurler/f8_alfa.png)

*$[\alpha X \| AX]$ haritasının $\alpha \in \{0, 0.1, 0.3, 1, 3, 10\}$, birim-norm bloklar ve graf medyan derecesi ($\alpha=d_{\mathrm{med}}$) noktalarındaki Spearman $\rho$ profili. Keşif noktası ($\alpha=1$) taranan ızgarada tepe oluştururken derece ölçeklemesi ($\alpha=d_{\mathrm{med}}$) sağ koldaki düşüşe denk gelir.*

## Ana sonuçlar

### 1. Ön-kayıtlı doğrulayıcı kartlar (Tablo 4)

Karşılaştırmalar en iyi sızıntısız rakip olan eğitim etiketli `CPM-KR`'ye ($\rho_{\mathrm{val}}=0.49$, $\rho_{\mathrm{test}}=0.45$) göredir ($n=19$ graf, graf-bootstrap $B=5000$, Holm $m=4$).

| Kart | Hedef | $\rho$ | $\Delta\rho$ [%95 GA] | Holm $p$ (W / B) | LOGO | Karar |
|---|---|---:|---|---:|---:|:---:|
| **H01** (Sürekli CPM farkı) | val | 0.49 | −0.00 [−0.26, +0.26] | 1.000 / 1.000 | 17/19 | ÖLDÜR |
| | test$^{\dagger}$ | 0.54 | +0.09 [−0.19, +0.41] | 1.000 / 1.000 | 16/19 | — |
| **H02** (Ego-ayrık $[X \| D^{-1}AX]$) | val | 0.62 | +0.13 [−0.32, +0.65] | 1.000 / 1.000 | 16/19 | ÖLDÜR |
| | test$^{\dagger}$ | 0.57 | +0.12 [−0.31, +0.59] | 1.000 / 1.000 | 15/19 | — |
| **H03** (Kalan-pay düzeltmeli $h_{\mathrm{adj}}$) | val | 0.42 | −0.07 [−0.60, +0.45] | 1.000 / 1.000 | 15/19 | ÖLDÜR |
| | test$^{\dagger}$ | 0.38 | −0.07 [−0.65, +0.51] | 1.000 / 1.000 | 16/19 | — |
| **H04** (Çoğunluk $P(h_v > 0.5)$) | val | 0.15 | −0.34 [−0.86, +0.25] | 1.000 / 0.952 | 17/19 | ÖLDÜR |
| | test$^{\dagger}$ | 0.19 | −0.26 [−0.83, +0.34] | 1.000 / 1.000 | 13/19 | — |

$^{\dagger}$ *Test hedefi kör değildir ($\Delta^{*}_{\mathrm{test}}$ K3 ve K3.5'te görülmüştür); kararlar yalnızca doğrulamadan (val) verilir. W / B: Williams $T_2$ / graf-bootstrap.*

### 2. Ablasyon merdiveni (Tablo 6)

| Satır ($\phi$) | Aile | $\rho_{\mathrm{val}}$ | $\Delta\rho_{\mathrm{val}}$ [%95 GA] | $\rho_{\mathrm{test}}$ | $\Delta\rho_{\mathrm{test}}$ | H05 $\rho_{\mathrm{val}}$ |
|---|---|---:|---|---:|---:|---:|
| Rakip train `CPM-KR` | Referans | 0.49 | — | 0.45 | — | 0.46 |
| `H01`: $AX$ | Aile-D | 0.49 | −0.00 [−0.26, +0.26] | 0.54 | +0.09 | 0.42 |
| `(ii)`: $D^{-1}AX$ | Aile-K | 0.50 | +0.01 [−0.39, +0.41] | 0.53 | +0.08 | 0.42 |
| `(i)`: $[X \| AX]$ | Aile-K (keşif) | **0.86** | +0.37 [+0.03, +0.80] | **0.79** | +0.34 | **0.80** |
| `H02`: $[X \| D^{-1}AX]$ | Aile-D | 0.62 | +0.13 [−0.32, +0.65] | 0.57 | +0.12 | 0.52 |

*Seçim düzeltmesinden sonra `(i)` için düzeltilmiş $p$-değerleri: Holm ($m=6$) $p=0.056$ (Williams) / $0.178$ (bootstrap); Bonferroni ($m=12$) $p=0.112$ / $0.355$; $\max|T|$ bootstrap $p=0.327$.*

### 3. Protokol duyarlılığı ve replikasyon özeti (Tablo 1 ve Tablo 7a)

| Denetim / Graf | Referans (K3 / Literatür) | Karşılaştırılan (H05 / Bizim) | Fark / $\Delta\Delta^{*}$ [%95 GA] | Durum |
|---|---|---|---|---|
| **SAGE**, `roman-empire` (acc) | 85.74 ± 0.67 | 85.73 ± 0.78 (10) | 0.01 (tol ±1.34) | YEŞİL |
| **ResNet**, `roman-empire` (acc) | 65.88 ± 0.38 | 65.81 ± 0.40 (10) | 0.07 (tol ±0.76) | YEŞİL |
| **GCN**, `minesweeper` (AUC) | 89.75 ± 0.52 | 89.82 ± 0.56 (10) | 0.07 (tol ±1.04) | YEŞİL |
| **ResNet**, `minesweeper` (AUC) | 50.89 ± 1.39 | 50.74 ± 1.41 (10) | 0.15 (tol ±2.78) | YEŞİL |
| **GCN**, `chameleon-filtered` (acc) | 40.89–41.31 | 40.83 ± 3.57 (5) | 0.06 (tol ±8.24) | YEŞİL |
| **H05 — Cora** (`random20` → `60/20/20`) | 27.4 pp | 13.9 pp | **−13.5 [−16.3, −10.7]** | BULGU |
| **H05 — CiteSeer** (`random20` → `60/20/20`) | 13.2 pp | 3.3 pp | **−9.9 [−14.5, −5.3]** | BULGU |
| **H05 — PubMed** (`random20` → `60/20/20`) | 6.5 pp | 1.6 pp | −4.9 [−8.8, −0.9] | Eşik altı |

### Çalışma akışı (K1–K5)

![Çalışma akışı şeması](figurler/calisma_akisi.png)

Mavi: veri hazırlığı, replikasyon ve rakip ölçü tabanı. Yeşil: koşumlardan önce SHA-256 ile mühürlenen iç ön-kayıt zinciri (`KILIT.md`). Sarı: doğrulama hedefinde yürütülen ön-kayıtlı sınamalar (Aile-D ve H05). Kırmızı: K5 test kilidinin tek açılışı. Mor: karar üretmeyen keşif ve şüpheci denetim analizleri (Aile-K).

## Depo düzeni

| Klasör | İçerik |
|---|---|
| [`scripts/`](scripts/) | Deneyin çekirdek Python betikleri: `veri_indir.py`, `veri_yukle.py`, PyG model portu (`rakip_model.py`, `rakip_kos.py`), `homofili_olculer.py`, `olcu_replikasyon.py` ve `hata_analizi.py` |
| [`araclar/`](araclar/) | Mühür doğrulayıcı (`kilidi_dogrula.py`), koşum/kuyruk sarmalayıcıları (`kosum.py`, `kuyruk.py`), aşama kapısı, replikasyon kapısı ve sıralama betikleri |
| [`hipotezler/`](hipotezler/) | Kilitli analiz planı (`ANALIZ-PLANI.md`), hipotez kartları (`H01.md`–`H06.md`), yer tutucu arşivi (`_kilit_kopru/`) ve `KILIT.md` |
| [`varyantlar/`](varyantlar/) | Ön-kayıtlı kart betikleri (`H01`–`H05`), `H02-ablasyon/` ve K4/K5/K6 istatistik-denetim betikleri (`_analiz/`) |
| [`kuyruk/`](kuyruk/) | Yürütülen tüm deney kuyrukları (`*.jsonl`) ve koşum öncesi beklenti dosyaları (`*.beklenti.json`) |
| [`runs/`](runs/) | 469 damgalı koşumun kayıtları (`kosum_kayitlari.zip` arşivinde `config.json`, `metrics.json`, `run_info.json`, `progress.json`, `stdout.log`, `.done`; büyük `.npz` tahminleri hariç) |
| [`sonuclar/`](sonuclar/) | Replikasyon raporları, hata analizi, K4 kararları, K5 test kilidi çıktıları, ablasyon tablosu, `karar.md` ve `k6_hakem/` analizleri |
| [`data/`](data/) | 19 grafın veri manifesti (`data_manifest.md`), özet istatistikler (`graflar.json`) ve bölünme tanımları (`splits/`) |
| [`rakip/`](rakip/) | Sabitlenmiş Platonov vd. (`a431395`) resmî kodu ve PyG port eşlemesi (`KURULUM.md`; `.npz` veri dosyaları hariç) |
| [`env/`](env/) | Sabitlenmiş Python 3.12 ortamı (`requirements.lock`), kurulum rehberi ve yerel donanım raporu |
| [`gunluk/`](gunluk/) | Tur bazlı deney günlüğü, arıza kayıtları ve bütçe sayacı (`deney-gunlugu.md`) |
| [`notlar/`](notlar/) | Literatür çıpası (`literatur-cipa.md`) ve çekirdek kaynakça (`references-cekirdek.bib`) |
| [`makale/`](makale/) | Derlenmiş Türkçe Springer Nature makalesi (`main.pdf`), `main.tex`, `evidence/evidence.json`, LaTeX tabloları ve TikZ/pgfplots kaynakları |
| [`figurler/`](figurler/) | Bu README içinde kullanılan PNG figürleri ve çalışma akışı diyagramı |

Her klasörün içinde kendi kısa Türkçe `README.md` dosyası yer alır.

## Ön-kaydı doğrulama

Analiz planı, hipotez kartları, hedef CSV dosyaları, öngörücü çıktıları ve K5/K6 analiz dosyaları `hipotezler/KILIT.md` içinde SHA-256 özetleriyle mühürlenmiştir. Depodaki tüm mühürleri denetlemek için:

```bash
python araclar/kilidi_dogrula.py
```

Depo kökündeki `.gitattributes` dosyası tüm metin dosyalarını bayt düzeyinde özdeş (`* -text`) tutacak şekilde yapılandırılmıştır; böylece klonlama sonrasında da SHA-256 özetleri geçerliliğini korur.

## Kurulum

Windows 10 üzerinde Python 3.12.10, `uv`, NVIDIA GeForce GTX 1650 Ti (4 GB) ve CUDA 11.8 ile test edilmiştir (`env/KURULUM.md`).

```powershell
uv venv --python 3.12 env/.venv
env\.venv\Scripts\Activate.ps1
pip install -r env/requirements.lock --index-url https://download.pytorch.org/whl/cu118 --extra-index-url https://pypi.org/simple
```

CPU üzerinde yapılacak `CPM-KR` / `karar.py` hesaplamalarında üçüncü ondalık kararlılığı için iş parçacığı sayısını sabitleyin:

```powershell
$env:PYTHONIOENCODING = "utf-8"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
```

## Deneyleri yeniden üretme

```bash
python araclar/kilidi_dogrula.py                    # 83/83 SHA-256 mührünü doğrular
python scripts/test_veri_yukle.py                   # Veri yükleyici birim testleri (GPU gerekmez)
python scripts/veri_indir.py                        # 19 grafı resmî PyG/GitHub kaynaklarından indirir
python scripts/homofili_olculer.py --mod train      # Yalnız eğitim etiketli rakip ölçüleri hesaplar
python scripts/olcu_replikasyon.py                  # Ölçü replikasyon kapısını çalıştırır
python varyantlar/_analiz/karar.py --duman          # K3.5 analiz çekirdeği duman testi
```

Tek bir `(graf, model, bölünme)` eğitimini çalıştırmak ve K5/K6 analizlerini yeniden üretmek için:

```bash
python scripts/rakip_kos.py --graf cora --model sage --split 0 --out runs/ornek/metrics.json
python varyantlar/_analiz/k5_test_kilidi.py
```

Tüm 469 koşumun tam komutu, tohumu ve hipotez etiketi ilgili `runs/<run_id>/config.json` ve `kuyruk/*.jsonl` dosyalarında kayıtlıdır. Makaleyi derlemek için `makale/` klasöründe `tectonic main.tex` çalıştırabilirsiniz.

## Deney kanıt haritası

| Öğe | Konum |
|---|---|
| Ön-kayıtlar, analiz planı ve SHA-256 mühürleri | `hipotezler/ANALIZ-PLANI.md`, `hipotezler/H01.md`–`H06.md`, `hipotezler/KILIT.md` |
| Tüm koşum kayıtları (komut, metrik, log, damga) | `kuyruk/*.jsonl`, `runs/*/config.json`, `runs/*/metrics.json` |
| Model ve ölçü replikasyonu | `sonuclar/replikasyon.md`, `sonuclar/olcu-replikasyon.md`, `rakip/KURULUM.md` |
| K3.5 hata analizi ve hedef tabloları | `sonuclar/hata-analizi.md`, `sonuclar/hata-analizi/delta_graf.csv` |
| K4 doğrulayıcı kararları (`H01`–`H04`) | `sonuclar/karar_H01.json`–`karar_H04.json`, `sonuclar/tahlil-tur1.md` |
| K5 test kilidi ve Çıkış B kararı | `sonuclar/karar.md`, `sonuclar/k5_test_ozet.json`, `sonuclar/karar_H0*_K5test.json` |
| Protokol duyarlılığı (`H05`) ve ablasyonlar | `sonuclar/h05_sonuc.json`, `sonuclar/ablasyon.csv`, `sonuclar/k5_abl_i_denetim.json` |
| Güç/MDE, plasebo, $2\times 2$ ve $\alpha$-taraması | `sonuclar/k6_hakem/` |
| Makale kanıt defteri ve LaTeX tabloları | `makale/evidence/evidence.json`, `makale/evidence/tables/*.tex`, `makale/main.pdf` |

## Terimler ve kısaltmalar sözlüğü

| Terim | Açıklama | Terim | Açıklama |
|---|---|---|---|
| `K1`–`K5` | Deney döngüsü fazları (Veri → Rakip → Doğrulama → Test Kilidi) | `Aile-D` | Ön-kayıtlı doğrulayıcı kartlar (`H01`–`H04`) |
| `Aile-P` | Protokol duyarlılığı kartı (`H05`: Planetoid `%60/20/20`) | `Aile-K` | Karar üretmeyen keşif ve şüpheci denetim ablasyonları |
| $\Delta^{*}$ | Bölünme-eşli GNN kazancı: $m^{*}(\mathrm{val}) - \mathrm{ResNet}$ | $\Delta\rho$ | Öngörücü ile rakip `train CPM-KR` arasındaki Spearman farkı |
| `CPM-KR` / `GNB` | Sınıflandırıcı tabanlı performans metriği (Çekirdek Regresyonu / GNB) | `ÖLDÜR` / `TUT` | Kartın ön-kayıtlı eleme veya kabul kararı |
| `LOGO` / `LOFO` | Tek graf dışarıda / Tek aile dışarıda duyarlılık analizi | `L2O` | İki graf dışarıda bırakma analizi ($\binom{19}{2}=171$ çift) |
| `MDE` | %80 güçle saptanabilir en küçük etki (Minimum Detectable Effect) | `KILIT` | Yalnız ekleme yapılan SHA-256 mühür defteri (`KILIT.md`) |

## Veri

Çalışmada kullanılan 19 grafın tamamı herkese açıktır ve `scripts/veri_indir.py` çalıştırıldığında PyG ile resmî kaynaklardan (`yandex-research/heterophilous-graphs`, Planetoid, WebKB, Actor, Amazon, Coauthor, WikiCS) indirilir. Boyut ve yeniden dağıtım kuralları gereği ham graf dosyaları depoda tutulmamaktadır; veri özetleri ve bölünme tanımları [`data/`](data/) altındadır.

## Lisans

Kod dosyaları (`scripts/`, `araclar/`, `varyantlar/`, `makale/evidence/scripts/`, `makale/figures/scripts/`): MIT Lisansı ([`LICENSE`](LICENSE)). Deney kayıtları, ön-kayıt belgeleri, sonuç tabloları, figürler ve makale metni: Creative Commons Attribution 4.0 International (CC BY 4.0). `rakip/heterophilous-graphs/` altındaki üçüncü taraf kodlar kendi MIT lisansını korur.

## Atıf

Makale değerlendirme aşamasındadır; yayın bilgisi kesinleştiğinde BibTeX künyesi buraya eklenecektir.

