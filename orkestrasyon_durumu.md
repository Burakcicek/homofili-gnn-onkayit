# Orkestrasyon Durumu — 7.6 Homofili Ölçüsü → GNN Performansı

Şef günlüğü. Bir workspace'e dönüldüğünde ÖNCE bu dosya okunur.
Karar politikası: kullanıcı soru sorulmasını istemedi (2026-10-14) → her kapıda **önerilen seçenek şef
tarafından seçilir** ve aşağıya "(kullanıcı adına önerilen)" notuyla yazılır.

## Fazlar
- [x] K0 Konu seçimi — 7.6 (graph-6), workspace `deney_workspace/7-6-homofili`
- [x] K1 Ortam + bütçe — hedef A (bu makine GPU), venv + torch cu118 + PyG 2.8.1, bütçe 8 tur / ≤24 saat
- [x] K1.5 Literatür çıpası — 34 doğrulanmış künye; lit. en iyi |r|≈0.36 (h_KR, Zheng 2024 Ek D.9); replikasyon argümanları hazır
- [x] K2 Veri — 19/19 graf (+2 denetim: chameleon/squirrel-orig), sızıntı kesişimi 0, test 6/6 OK
- [x] K3 Rakip + replikasyon — YEŞİL 5/5 (sonuclar/replikasyon.md); 371 baseline koşumu (v2+v3+v4)
- [x] K3.5 Hata analizi — sonuclar/hata-analizi.md; en iyi rakip train h_KR ρ=0.45 [−0.06,0.81] (n=19), hiçbir GA 0'ı dışlamıyor
- [x] K4 Manipülasyon döngüsü — 2 tur, TUT yok; §10 durma kuralı tetiklendi
- [x] K5 Başarım kararı — çıkış B (ANLAŞILDI, GEÇİLEMEDİ), sonuclar/karar.md
- [x] K6 Devir → /makale-uret — makale teslim edildi (makale_workspace/homofili-gnn-onkayit/paper/main.pdf, 48 s)

## Kararlar
| Tarih | Kapı | Karar | Gerekçe |
|---|---|---|---|
| 2026-10-14 | K0 | Konu 7.6 (kullanıcı başlıkla verdi) | Katalogla birebir eşleşti |
| 2026-10-14 | K1 | Hedef A, bu makine GPU (kullanıcı adına önerilen) | ortam_raporu rc=0; konu CPU-uygun, GPU hızlandırır |
| 2026-10-14 | K1 | Yazım araçları: tectonic 0.17.0 + PyMuPDF kurulu; Antigravity atlandı (opsiyonel) | yazim_araclari.py denetle rc=10 |
| 2026-10-14 | K2 | Kapı GEÇTİ. Ajanlar Bash aracını Windows'ta bulamadı → 10 ajana PowerShell eklendi; veri_indir.py şef koşturdu | ajan dönüşü 'komut aracım yoktu' |
| 2026-10-14 | K2 | Planetoid varsayılan şeması = random20 (10 seed); public ve %60/20/20 de kayıtlı. Etiket oranı farkı (%5–%60) karıştırıcı → K3'te kontrol değişkeni | veri-hazirlayici kararı, şef onayladı |
| 2026-10-14 | K1.5 | Çıpa GEÇTİ. Protokol: Platonov ICLR 2023 (ResNet/GCN/SAGE/GAT, 10 split); birincil Δ = GNN − ResNet (split-eşli), ikincil Δ_norm; Spearman birincil; İNCELE eşiği gerçek veride ρ≥0.80 | literatur-cipa.md §3–§5 |
| 2026-10-14 | K3 | Monitor aracı bu oturumda yok → Kanal 2 = kuyruk.py izle bg PowerShell görevi (olaylar çıktı dosyasında) | kosum-izleme.md K2 sapması, belgelendi |
| 2026-10-15 | K3 | DGL Windows'ta içe aktarılamadı (graphbolt yok) → resmî mimarinin PyG portu (DGL semantiğinden fark ≤5e-7); ölçü replikasyonu 95/99 YEŞİL (4 KIRMIZI = eski Zhu/Pei önişleme farkı, teşhisli) | rakip/KURULUM.md, sonuclar/olcu-replikasyon.md |
| 2026-10-15 | K3 | BÜTÇE (kullanıcı adına önerilen): a3 825→315 satır = ilk 420 satır (19 grafın tümü ≥5 split; replikasyon graflarında 10) ve GAT a3'ten çıkarıldı (a1/a2'de kalır). Tam kuyruk yedekte: kuyruk/k3-baseline.TAM-825satir.jsonl.yedek | 44–72 sa > 24 sa bütçe; korelasyon gücü graf sayısından gelir |
| 2026-10-18 | K3 | k3-baseline DURDU (15.10 01:14): 1 SAGE rc=1 = Windows os.replace WinError 5 (progress.json okuyucuda açık) + 40 koşum 0xC000026B/0x40010004 = bilgisayar kapandı/oturum kapandı. Düzeltme: atomik yazıma PermissionError yeniden denemesi (rakip_kos.py, kosum.py, kuyruk.py); 41 yarım/boş koşum `_arsiv/7-6-homofili_k3-baseline-v1_yarim_kosumlar`; aynı 380 satır `k3-baseline-v2` olarak baştan (aşama-3 `--secim-kuyruk k3-baseline-v2`). v1'in 24 başarılı koşumu kayıtta kalır, seçimde kullanılmaz | Mekanik hata, bilimsel değil; kural: aynı ad tekrar koşulmaz |
| 2026-10-18 | K3 | v2 aşama-2 kapısı DURDU (21:51): 14 `--katman secim` satırı seçim için hâlâ `k3-baseline` taramasını arıyordu (v2 dönüşümünde şefin hatası: --secim-kuyruk yalnız aşama-3'e eklenmişti). Düzeltme: rakip_kos.py --secim-kuyruk varsayılanı = koşumun kendi kuyruğu (config.json). `k3-baseline-v3` = v2'nin koşulmamış/başarısız 329 satırı (a2=14, a3=315), seçim v2'nin 42 geçerli tarama koşumundan (`--secim-kuyruk k3-baseline-v2`, yalnız val). 14 hatalı koşum `_arsiv/7-6-homofili_k3-baseline-v2_secim_hatasi` | Tarama koşumları aynı kodla rc=0; yeniden koşmak ~2.5 sa israf, sonuç değişmez |
| 2026-10-18 | K3 | v3 aşama-2 kapısı İHLAL: GCN-Cora test 69.1 ∉ [70,90]. Teşhis (sonuclar/beklenti-ihlali-k3-v3-cora-gcn.md): veri/split doğru (aynı split'te referans PyG GCN 78.5–82.5), sapma Platonov mimarisi + L=1 seçiminin az-etiketli Cora'daki gerçek davranışı; kural kaynağı (Kipf) farklı mimariye ait. Sınır gevşetilmedi; değer raporlanacak bulgu. Aşama 2 tamam (56/56). Kalan 315 aşama-3 satırı `k3-baseline-v4` (kullanıcı adına önerilen) | Boru hattı hatası yok; K3.5'te etiket-oranı karıştırıcısıyla tartışılacak |
| 2026-10-19 | K3 | Replikasyon kapısı YEŞİL 5/5 (SAGE/ResNet roman-empire, GCN/ResNet minesweeper, GCN chameleon-f) + türetilmiş fark YEŞİL → K3.5 açıldı | literatur-cipa.md §3c ön-kayıtlı argümanlar |
| 2026-10-19 | K3.5 | Hata analizi tamam: rakip ölçülerin hiçbiri Δ*'ı anlamlı öngörmüyor (en iyi train h_KR ρ 0.45); 3 kırılım: ego/komşu ayrımı (SAGE, minesweeper/roman), öznitelik tavanı (homofilik rejimde işaret dönüyor), CPM doygunluğu/LI metrik yanlılığı. B6 (h_adj LOO 19/19) = WebKB aile karıştırıcısı, bulgu değil. GAT aşama-3'te yok. HM-1..7 önerildi | deney-tahlilci raporu |
| 2026-10-19 | K4a | ANALIZ-PLANI.md (ön-kayıt) + H02–H06 yazıldı. ŞEF ONAYI (kullanıcı adına önerilen): Tur 1 = H01+H02+H03 (CPU, ~0.4 sa); Tur 2 = H04 + H05 (H05 GPU ~1.3 sa, bütçe içinde, F4 ailesi); H06 ERTELENDİ (bütçe aşımı, sınırlılık); GAT eksikliği K6'da sınırlılık. Kalan bütçe ≈2.6 sa. Baranwal 2021, Steiger 1980, Holm 1979 bib'e eklenecek (K6) | hipotezler/ONCELIK.md; kullanıcı soru istemiyor |
| 2026-10-19 | K4b Tur 1 | H01/H02/H03 hepsi ÖLDÜR (plan §6). H02 ρ_val 0.621, Δρ +0.130 [−0.32,0.65], aile+split sağlam ama Holm-F3 p=1.0 → ÖLDÜR (betimsel olarak en iyi aday). H01 Δρ −0.003, H03 −0.073. Duman, permütasyon, kod denetimi, tekrar koşum geçti. Sapma: KILIT §A2 (kart ön-kayıt bölümü sha256) — Sonuç bölümü dolunca tam-dosya hash değişiyor; ön-kayıt kısmı birebir doğrulandı (kabul). BLAS iş parçacığı duyarlılığı (pinv) kayıtlı, kararı etkilemiyor. Tur 1/8, ~0.42 sa | sonuclar/karar_H0x.json |
| 2026-10-19 | K4b Tur 2 | Şef (kullanıcı adına önerilen): Tur 2 = H04 + H05 başlatıldı; tur-1 tahlili paralel | ONCELIK.md |
| 2026-10-19 | K4c Tur 1 tahlili | Bağımsız yeniden hesap 39/39 (fark ≤1.1e-16), 17 kilitli dosya hash OK, §A2 kart-bölüm hash 6/6 OK; kararlar plana uygun ve kesin (Holm altında H04 ne çıkarsa çıksın değişmez). H02 en iyi betimsel aday; güç n=19'da %8 (%80 güç için ~450 graf). Süreç bayrakları: §A2 köprü yer tutucusu kayıtsız, kilit_denetle() silinmiş dosya deliği → tur 2 ajanına iletildi. K5 eğilimi: B (anlaşıldı, geçilemedi) | sonuclar/tahlil-tur1.md |
| 2026-10-19 | K4b Tur 2 | H04 ÖLDÜR (ρ 0.147, Δρ −0.343). Holm m=4 gerçek p'lerle: H01–H04 hepsi ÖLDÜR. H05 (F4) BULGU: Planetoid strat602020'de Δ* cora 27.4→13.9, citeseer 13.2→3.3, pubmed 6.5→1.6; en iyi rakip değişmedi (ρ 0.491→0.457). H02 ablasyonu (F5, KEŞİF): [X‖A·X] ρ 0.863 [0.61,0.97], Δρ +0.372 [+0.03,+0.80], aile+split sağlam, permütasyon geçti — post-hoc, aynı 19 graf → TUT SAYILAMAZ; doğrulama ancak ANALIZ-PLANI-v2 + bağımsız graf kümesi. kilit_denetle v3; H01–H03 köprü yer tutucuları bulunamadı (KILIT'te beyan). §10 durma kuralı tetiklendi (2 ardışık iyileşmesiz tur). Bütçe 23.7/24 sa → K5 | gunluk/deney-gunlugu.md, sonuclar/ablasyon_H02.json |
| 2026-10-19 | K5 | Test kilidi bir kez açıldı (19:41:40, kör değil); val kararları değişmedi. Abl (i) şüpheci denetim: sızıntı/vekil yok, seçim düzeltmeli p 0.056–0.36 → keşif. ÇIKIŞ B seçildi (kullanıcı adına önerilen). D5: ablasyon.csv, leaderboard.csv/md, ONCELIK §6, günlük Tur0/K5/İNCELE, KILIT §C, requirements.lock, ortam-yerel.md, SIRALAMA.md | sonuclar/karar.md |
| 2026-10-19 | K6 | Devir: makale_workspace/homofili-gnn-onkayit (brief.md + taslak.md); Springer Nature, Türkçe, Q1 | dongu-pipeline K6 |
| 2026-10-14 | K1 | Rakip = mevcut homofili ölçüleri; ana metrik = ölçü ile GNN–MLP farkı arasındaki öngörü gücü | Konu kartı "baseline" alanı |

## Açık koşumlar
| Kuyruk | Task id (kos) | Monitor id (izle) | Başlangıç | Durum |
|---|---|---|---|---|
| k3-baseline (v1) | bp5ecz0m0 | — | 2026-10-15 00:05 | DURDU 01:14 (bkz. Kararlar 2026-10-18) |
| k3-baseline-v2 | bxt47oqz7 | — | 2026-10-18 19:17 | DURDU 21:51 aşama 2 (51/380; tarama 42/42 geçerli) |
| k3-baseline-v3 | bitew32zw | — | 2026-10-18 21:52 | DURDU 22:24 aşama-2 kapısı (14/14 rc=0; GCN-Cora sınır ihlali, teşhisli) |
| k3-baseline-v4 (315: a3) | bn2nm7kvt | — | 2026-10-18 22:28 | BİTTİ 2026-10-19 14:37 — 315/315 rc=0 (16.1 sa) |

## Termal bekçi (kullanıcı isteği 2026-10-14: "sıcaklığı her zaman kontrol et")
- `.tools\termal_bekci.ps1` arka planda (bg task b1cvly58w (2026-10-18 yeniden başlatıldı)), 20 sn'de bir → `dashboard\sicaklik.csv`.
- GPU ≥83/87/90 °C (veya termal yavaşlama + ≥85) → CPU azami %85/70/55; ≤76 °C ~1 dk → kademeli geri.
- Fan doğrudan ayarlanmaz (EC/Uniwill, Kontrol Merkezi kapalı → donanım otomatik eğrisi).
- Her faz kapısında ve kuyruk bitişinde şef CSV'nin son satırlarını okur; bekçi ölmüşse yeniden başlatır.
  Uzun koşum sırasında GPU sürekli ≥90 ise kuyruk arasına soğuma beklemesi konur ve günlüğe yazılır.

## Sıradaki adım
/makale-uret Faz 1 (yazilim-analisti, standart deney workspace'i) + Faz 3 (literatür) paralel → Faz 2 kanıt.
Makale workspace: `C:\Users\Necati Berkay ÇİÇEK\Desktop\yzmakaleuretimskill (1)\yzmakaleuretimskill\makale_workspace\homofili-gnn-onkayit`

## Teslim kontrol listesi — A (K6 öncesi; şef işaretledi 2026-10-19)
- [x] konu.md + konu.json; kapsam dışı, bütçe, hesaplama hedefi yazılı.
- [x] env/ortam-yerel.md (ölçülmüş, 2026-10-19 yenilendi), env/KURULUM.md, env/requirements.lock (importlib.metadata; venv pip'siz).
- [x] notlar/literatur-cipa.md (Platonov 2023, a431395, değer+tolerans) + references-cekirdek.bib (3 künye K6'da eklenecek).
- [x] data/data_manifest.md (hash, split, sızıntı kesişimi 0, lisans).
- [x] rakip/KURULUM.md (pinli commit, protokol farkları; rakip kod değişmedi — PyG portu belgeli).
- [x] sonuclar/replikasyon.md YEŞİL 5/5; 10 split (seed = split), değerler farklı.
- [x] sonuclar/hata-analizi.md + hata-kirilim.csv + scripts/hata_analizi.py (ad sapması belgeli). Kazanan yok (çıkış B) → yeniden koşum gerekmez.
- [x] Kartlar koşumdan önce (KILIT §A 15:19:39 < ilk koşum 15:28); Sonuç bölümleri dolu; SIRALAMA.md → ONCELIK.md.
- [x] Her kuyruk jsonl + beklenti (önce) + KUYRUK.done; aşama raporları sonuclar/beklenti-*.md; durmalar teşhisli (sonuclar/beklenti-ihlali-k3-v3-cora-gcn.md + Kararlar tablosu).
- [x] kosum.py durum: 468 BİTTİ; tek rc≠0 = H02abl-permutasyon rc=99 (bayrak unutuldu, çıktı geçerli, günlükte). BILDIRIM.log tam.
- [x] sonuclar/leaderboard.csv/md (val + test; eşleştirilmiş Williams/bootstrap p, Holm).
- [x] sonuclar/ablasyon.csv (H01 → H02 → (i)/(ii), val/test/H05). Not: öngörücüler deterministik; "≥3 seed" yerine 5–10 split.
- [x] Test kilidi bir kez (karar_H0x_K5test.json, k5_test_ozet.json); kör olmadığı beyanlı.
- [x] sonuclar/karar.md: üç çıkış, seçilen B, tez, iddialar, söylenemeyecekler, sınırlılıklar.
- [x] gunluk/deney-gunlugu.md: Tur 0/1/2/K5, arıza tablosu, bütçe sayacı, başarısız denemeler.
- [x] Kanıt paketi 5/5.
- [x] orkestrasyon_durumu.md: K0–K5 işaretli, açık koşum yok, K6 devir satırı + makale workspace yolu.
- [x] dashboard güncellendi (dashboard_guncelle.py not, 2026-10-19).

## Teslim kontrol listesi — B (makale) ve C (dağıtım hijyeni); şef işaretledi 2026-10-23
- [x] brief.md kapsamı karar.md çıkış B ile birebir; Springer; yazar bloğu şablondaki sabit yazar.
- [x] taslak.md ↔ main.tex: 4 katkı → Giriş listesi → Bulgular (T4/T8e/F2/F4; T3/F3/T8d; T6/F8) → Sonuç.
- [x] evidence.json 3401 kayıt; her sayı runs/*/.done ya da sonuclar/* (literatür: kaynak literatur + künye).
- [x] Zorunlu bölümler: Veri (Deneysel Kurulum + T2), Taban Model Replikasyonu (T1 + T10), Deneysel Kurulum (donanım/ortam/protokol farkları), Bulgular (val + test ayrı; ablasyon T6), Deney Kaydı, Başarısız Denemelerin Analizi, Tartışma + Sınırlılıklar, Sonuç, Ek.
- [x] Figürler kod-tabanlı (pgfplots; raster 0); plan ile eşleşiyor; Δ-vs-tur eğrisi F7; Overfull \hbox 0. Nitel panel uygulanamaz (beyanlı).
- [x] citation-audit.md: sahte/şüpheli/uyumsuz 0 (delta D5-1 şefçe düzeltildi); DOĞRULANAMADI 0.
- [x] Hakem: tur-2 KÜÇÜK REVİZYON; bloklayıcı N1 kapandı; deney sözleşmesi ihlali 0.
- [x] birikim_denetim rc 1 (gerekçe: %80 yalnız izinli 5 dosyada); paradigma kayıtları 8/8 temizlendi; tanımsız ref 0, yetim float 0. tablo_duzen rc 0.
- [x] yazim_hijyen --main rc 1 (A/B 0; C1/C2 yalnız atıflı özel adlar, karar etiketleri ve parantez sezgisi yanlış pozitifleri — bas-editor gerekçesi). pdf_denetim rc 0.
- [x] uzunluk_raporu rc 1 (özet 200 ≤ 200, 5 soru; katkı 4 madde; kesin ihlal 0; hedef aşımı hakem içeriği).
- [x] paper/main.tex derleniyor (tectonic rc 0; 48 sayfa; hata/undefined/Overfull 0); `<<` 0; dil Türkçe; editor-flags.md kullanıcıya listelenecek.
- [x] Dashboard: teslim notu (aşağıdaki komut).
- [x] Teslim özeti kullanıcıya (sohbette).
- [x] C: data/ ve ağırlıklar .gitignore'da; runs/*/.done, metrics.json, sonuclar/, hipotezler/, kuyruk/, gunluk/, env/ mevcut.
- [x] C: makalede kişisel bilgi yok (kullanıcı adı/yol/makine adı 0). GPU modeli bir kez anılır (tekrarlanabilirlik; kişisel değil — şef kararı).
