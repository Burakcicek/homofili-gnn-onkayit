# Veri Manifesti — 19 düğüm sınıflandırma grafı (7.6 Homofili)

İndirme komutu: `$env:PYTHONIOENCODING='utf-8'; & "deney_workspace\7-6-homofili\env\.venv\Scripts\python.exe" -I "deney_workspace\7-6-homofili\scripts\veri_indir.py"`  
Tarih: 2026-10-14T22:10:51   Hedef makine: DESKTOP-CHHMEEM / Windows-10-10.0.19045-SP0 (yerel)   Ortam: C:\Users\Necati Berkay ÇİÇEK\Desktop\yzmakaleuretimskill (1)\yzmakaleuretimskill\deney_workspace\7-6-homofili\env\.venv\Scripts\python.exe; python 3.12.10; torch 2.7.1+cu118 (cuda=True); torch_geometric 2.8.1; numpy 2.5.4  
Hazır graf: **19 / 19** (+ yalnız-denetim: 2); başarısız: 0. Tüm sayılar `data/data_manifest.json`'dan, bu komutun çıktısıdır.

Standartlaştırma (`veri_yukle.standardize`): self-loop kaldırılır, kenarlar yönsüz yapılır (`to_undirected` → coalesce ile yinelenen girdiler tekilleşir). "Yönsüz kenar" = standart `edge_index.size(1)/2`.

## Bütünlük
Resmî hash: hiçbir kaynak (PyG, GitHub repo'ları) sha256/MD5 yayımlamıyor → ölçülen sha256 referans olarak kaydedildi (resmî ↔ ölçülen eşleştirmesi YAPILAMAZ).

| graf | dosya sayısı | diskteki boyut | ham dosya | indirme (kurucu) |
|---|---|---|---|---|
| roman-empire | 4 | 49.52 MB | 1 | `torch_geometric.datasets.HeterophilousGraphDataset(root='data/pyg/heterophilous', name='Roman-empire')` |
| amazon-ratings | 4 | 61.05 MB | 1 | `torch_geometric.datasets.HeterophilousGraphDataset(root='data/pyg/heterophilous', name='Amazon-ratings')` |
| minesweeper | 4 | 2.06 MB | 1 | `torch_geometric.datasets.HeterophilousGraphDataset(root='data/pyg/heterophilous', name='Minesweeper')` |
| tolokers | 4 | 18.86 MB | 1 | `torch_geometric.datasets.HeterophilousGraphDataset(root='data/pyg/heterophilous', name='Tolokers')` |
| questions | 4 | 113.05 MB | 1 | `torch_geometric.datasets.HeterophilousGraphDataset(root='data/pyg/heterophilous', name='Questions')` |
| chameleon-filtered | 1 | 0.06 MB | 1 | `torch_geometric.data.download_url('https://github.com/yandex-research/heterophilous-graphs/raw/main/data/chameleon_filtered.npz', 'data/pyg/platonov_extra/raw') + veri_yukle._read_platonov_npz` |
| squirrel-filtered | 1 | 0.21 MB | 1 | `torch_geometric.data.download_url('https://github.com/yandex-research/heterophilous-graphs/raw/main/data/squirrel_filtered.npz', 'data/pyg/platonov_extra/raw') + veri_yukle._read_platonov_npz` |
| cora | 11 | 16.30 MB | 8 | `torch_geometric.datasets.Planetoid(root='data/pyg/planetoid', name='Cora', split='public')` |
| citeseer | 11 | 50.50 MB | 8 | `torch_geometric.datasets.Planetoid(root='data/pyg/planetoid', name='CiteSeer', split='public')` |
| pubmed | 11 | 49.80 MB | 8 | `torch_geometric.datasets.Planetoid(root='data/pyg/planetoid', name='PubMed', split='public')` |
| texas | 15 | 1.90 MB | 12 | `torch_geometric.datasets.WebKB(root='data/pyg/webkb', name='Texas')` |
| cornell | 15 | 1.90 MB | 12 | `torch_geometric.datasets.WebKB(root='data/pyg/webkb', name='Cornell')` |
| wisconsin | 15 | 2.60 MB | 12 | `torch_geometric.datasets.WebKB(root='data/pyg/webkb', name='Wisconsin')` |
| actor | 15 | 29.68 MB | 12 | `torch_geometric.datasets.Actor(root='data/pyg/actor')` |
| amazon-computers | 4 | 82.09 MB | 1 | `torch_geometric.datasets.Amazon(root='data/pyg/amazon', name='Computers')` |
| amazon-photo | 4 | 43.79 MB | 1 | `torch_geometric.datasets.Amazon(root='data/pyg/amazon', name='Photo')` |
| coauthor-cs | 4 | 514.63 MB | 1 | `torch_geometric.datasets.Coauthor(root='data/pyg/coauthor', name='CS')` |
| coauthor-physics | 4 | 1185.62 MB | 1 | `torch_geometric.datasets.Coauthor(root='data/pyg/coauthor', name='Physics')` |
| wikics | 4 | 104.30 MB | 1 | `torch_geometric.datasets.WikiCS(root='data/pyg/wikics', is_undirected=True)` |
| chameleon-orig | 1 | 0.18 MB | 1 | `torch_geometric.data.download_url('https://github.com/yandex-research/heterophilous-graphs/raw/main/data/chameleon.npz', 'data/pyg/platonov_extra/raw') + veri_yukle._read_platonov_npz` |
| squirrel-orig | 1 | 0.70 MB | 1 | `torch_geometric.data.download_url('https://github.com/yandex-research/heterophilous-graphs/raw/main/data/squirrel.npz', 'data/pyg/platonov_extra/raw') + veri_yukle._read_platonov_npz` |

<details><summary>Ham dosya sha256 listesi</summary>

- **roman-empire** (https://github.com/yandex-research/heterophilous-graphs/raw/main/data/roman_empire.npz)
  - `data/pyg/heterophilous/roman_empire/raw/roman_empire.npz` 20401489 B sha256=`a58ba741d123bf892fe5c872138d07463d75a2e9012360b8dd78ac2d4766d428`
- **amazon-ratings** (https://github.com/yandex-research/heterophilous-graphs/raw/main/data/amazon_ratings.npz)
  - `data/pyg/heterophilous/amazon_ratings/raw/amazon_ratings.npz` 27744018 B sha256=`4c3a3e3b9d9f6cba0fede4625a00aad8c5721c1a36ed771367f446763241c7dd`
- **minesweeper** (https://github.com/yandex-research/heterophilous-graphs/raw/main/data/minesweeper.npz)
  - `data/pyg/heterophilous/minesweeper/raw/minesweeper.npz` 135045 B sha256=`e664c8dacf1e8ac466c2c09ed4b237bd2c5541f47a6eae9c6092cb87f16412b3`
- **tolokers** (https://github.com/yandex-research/heterophilous-graphs/raw/main/data/tolokers.npz)
  - `data/pyg/heterophilous/tolokers/raw/tolokers.npz` 1329769 B sha256=`dacf3ac94cec53d03cd2adb5255c08b33dee1656c33ca8164a464bd9450a1667`
- **questions** (https://github.com/yandex-research/heterophilous-graphs/raw/main/data/questions.npz)
  - `data/pyg/heterophilous/questions/raw/questions.npz` 47369919 B sha256=`757ebd772bab1475c4dd951ca9e364400c6db161656cff9d21780ee874cf3074`
- **chameleon-filtered** (https://github.com/yandex-research/heterophilous-graphs/raw/main/data/chameleon_filtered.npz)
  - `data/pyg/platonov_extra/raw/chameleon_filtered.npz` 58924 B sha256=`bf46f07e1fb5249280447e5fe3100f3e82fc4b93ad1e13ffcfdec924b6ac0bb5`
- **squirrel-filtered** (https://github.com/yandex-research/heterophilous-graphs/raw/main/data/squirrel_filtered.npz)
  - `data/pyg/platonov_extra/raw/squirrel_filtered.npz` 208215 B sha256=`f06370ffb3116c5de8b7a600005400b2293c025e0ce2f6916d8201a825505ac7`
- **cora** (https://github.com/kimiyoung/planetoid/raw/master/data/ind.cora.{x,tx,allx,y,ty,ally,graph,test.index})
  - `data/pyg/planetoid/Cora/raw/ind.cora.allx` 257305 B sha256=`9419ba2f26f5c35243db64aba110e0f35a04851609e0dc5433450676ca6b8543`
  - `data/pyg/planetoid/Cora/raw/ind.cora.ally` 47959 B sha256=`2b998f5cc7fedc86e7f97ca2498f47a1ffc1462c29e2d578b23bf3f62b6e7d71`
  - `data/pyg/planetoid/Cora/raw/ind.cora.graph` 59847 B sha256=`58f13302f39dde8852dad6fe6d15b89b077b6d7f837626bce671ef80344b383d`
  - `data/pyg/planetoid/Cora/raw/ind.cora.test.index` 5000 B sha256=`297ce89af2b51a6a194181c7dbe1796c6a1cf9cd9349a88383b1b1e227867875`
  - `data/pyg/planetoid/Cora/raw/ind.cora.tx` 148025 B sha256=`b9afbaa4a400df991f6f02ef677e1e44da55ffc04801fd02f9e673987829226a`
  - `data/pyg/planetoid/Cora/raw/ind.cora.ty` 28135 B sha256=`41f5ac76596a1699cc33f53084a2419e92961c42bb75f36fc38e616d348532ad`
  - `data/pyg/planetoid/Cora/raw/ind.cora.x` 22119 B sha256=`23cfa55d91c6f624233f5eb7b6e3f141f1bd2b2ae39608a63cf5d084bb27baab`
  - `data/pyg/planetoid/Cora/raw/ind.cora.y` 4054 B sha256=`94465c14eb53e04ca262198dcbb2521ee8af60fb3f3d546cd6ca24a511b0e7d1`
- **citeseer** (https://github.com/kimiyoung/planetoid/raw/master/data/ind.citeseer.{x,tx,allx,y,ty,ally,graph,test.index})
  - `data/pyg/planetoid/CiteSeer/raw/ind.citeseer.allx` 595021 B sha256=`2ac30345d95c9ec933a817ee0bdd6a5f077f8c184a20e696910192d534414668`
  - `data/pyg/planetoid/CiteSeer/raw/ind.citeseer.ally` 55623 B sha256=`f704b2d986dde6c2669934de1f3ae5696a6cf9455c0f6b2646a2d135ea0a1c95`
  - `data/pyg/planetoid/CiteSeer/raw/ind.citeseer.graph` 61987 B sha256=`d79a4ef9d3e7169aee8946145f6b7306e35bc79bffad26346cfb94e10e9912a7`
  - `data/pyg/planetoid/CiteSeer/raw/ind.citeseer.test.index` 5000 B sha256=`2af990671580b6b2df5d158d1038f8292e30c9cd821b5453f399659b25b723d4`
  - `data/pyg/planetoid/CiteSeer/raw/ind.citeseer.tx` 260321 B sha256=`539a8906a2da97628d212f2fdd668c109a8b3f0d36574b59e5d3fd5b5303da21`
  - `data/pyg/planetoid/CiteSeer/raw/ind.citeseer.ty` 24135 B sha256=`55e5bd1ba1e733a04598753ad1a8d57957f4b8f89e74519f41f4f4938767e4ce`
  - `data/pyg/planetoid/CiteSeer/raw/ind.citeseer.x` 31087 B sha256=`d20de19150741e555de0ed037195630fc194114ebc7fd72ced62810148aa22f6`
  - `data/pyg/planetoid/CiteSeer/raw/ind.citeseer.y` 3014 B sha256=`8ba87e515d8e3ee3cf52f6d2c5b86aa73f11ecad825a808455209ec26cd54924`
- **pubmed** (https://github.com/kimiyoung/planetoid/raw/master/data/ind.pubmed.{x,tx,allx,y,ty,ally,graph,test.index})
  - `data/pyg/planetoid/PubMed/raw/ind.pubmed.allx` 7578385 B sha256=`508e538e2abdccdd54c4d3e9f49d638b4af7107d85845f66ddea5a5152658b7e`
  - `data/pyg/planetoid/PubMed/raw/ind.pubmed.ally` 224739 B sha256=`0c37bbe3b5014ec365e9d393cf4791925e5ed94fb194305d74f064a8d7b50f0e`
  - `data/pyg/planetoid/PubMed/raw/ind.pubmed.graph` 471808 B sha256=`5b89f0036ca22909471f1e6558eb42fa06e0c730a577bde5b058b40638f81dc9`
  - `data/pyg/planetoid/PubMed/raw/ind.pubmed.test.index` 6000 B sha256=`b101d421688bbaecbd82e8a18f1e282378d6830f3a37666f28ebc47f844341b5`
  - `data/pyg/planetoid/PubMed/raw/ind.pubmed.tx` 405505 B sha256=`4eb5f5d0f30f26497eb0ac6ac9719d09c67e284f1ed0385c93f3ef27a671da3d`
  - `data/pyg/planetoid/PubMed/raw/ind.pubmed.ty` 12135 B sha256=`ee2e0d4819d9fbcc403689c3bf2e49face401b605932f093bc58ab6461130fdd`
  - `data/pyg/planetoid/PubMed/raw/ind.pubmed.x` 23172 B sha256=`fbe9cb5c47200d1b7769a26e579be3b7130b556831f9d850e77c4c74f2599b33`
  - `data/pyg/planetoid/PubMed/raw/ind.pubmed.y` 854 B sha256=`e6c807633307a07ed659249006536a147c7999c797f11a2560752990181b41b3`
- **texas** (https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master/new_data/texas/out1_*.txt; https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master/splits/texas_split_0.6_0.2_{0..9}.npz)
  - `data/pyg/webkb/texas/raw/out1_graph_edges.txt` 2172 B sha256=`0fe85183243a78cbee9b85a684f8240963d04d1020d10e9cd2b8cfb25e33b476`
  - `data/pyg/webkb/texas/raw/out1_node_feature_label.txt` 624308 B sha256=`cf5a3ca346cdd1210b8342e22517fcbbdae658065b7a3145f59350e50e6236a3`
  - `data/pyg/webkb/texas/raw/texas_split_0.6_0.2_0.npz` 698 B sha256=`7ba77bf7a8856fcc0ab15623a611b8cdce994e820f577da914123fb4f45272b0`
  - `data/pyg/webkb/texas/raw/texas_split_0.6_0.2_1.npz` 701 B sha256=`21cc244a96e3c51ad7993afb4dd227f90e467d82b964bb42d7d9fc500a6ef87f`
  - `data/pyg/webkb/texas/raw/texas_split_0.6_0.2_2.npz` 756 B sha256=`b9e96a699ccf3a4c31ffbd03e52b25570889833425d20fa44e06c37b327cf61e`
  - `data/pyg/webkb/texas/raw/texas_split_0.6_0.2_3.npz` 759 B sha256=`1a7deeb1285009789d5e6045d7e39f7d019c9223d9a75a2b7ce5e26d33b51f63`
  - `data/pyg/webkb/texas/raw/texas_split_0.6_0.2_4.npz` 702 B sha256=`b5419ff3fe31adcae66fdb085d4f47d0b188e9436ab59f438632af969aafc674`
  - `data/pyg/webkb/texas/raw/texas_split_0.6_0.2_5.npz` 691 B sha256=`68405fd1b9ff6105d99717220ecbd198785e338bf4a73abee722bbc9703d2667`
  - `data/pyg/webkb/texas/raw/texas_split_0.6_0.2_6.npz` 756 B sha256=`8ad78b973164e70e5ac0d282e79adcbc6006e373909fbdfd72a13131e09040b8`
  - `data/pyg/webkb/texas/raw/texas_split_0.6_0.2_7.npz` 693 B sha256=`a84bcbf997365bddf5fdf72ed49dc7e435e475f8c6210f8cdee7c8581a2bd6df`
  - `data/pyg/webkb/texas/raw/texas_split_0.6_0.2_8.npz` 762 B sha256=`65ba65f296f91d40d2d7d3c9369b67415094a7e254c6eee48cd6d6531c586fdf`
  - `data/pyg/webkb/texas/raw/texas_split_0.6_0.2_9.npz` 693 B sha256=`4306981d654ad8835c000c1f73fb6c1e60dfe99e26c13a6073f3b0f4cc3ce6ee`
- **cornell** (https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master/new_data/cornell/out1_*.txt; https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master/splits/cornell_split_0.6_0.2_{0..9}.npz)
  - `data/pyg/webkb/cornell/raw/cornell_split_0.6_0.2_0.npz` 704 B sha256=`14022a1e19ec7fc0a07a2c06a785a2f9dc52809dbcd1c14fc318f7800675d73f`
  - `data/pyg/webkb/cornell/raw/cornell_split_0.6_0.2_1.npz` 700 B sha256=`5568fa27e968a724c92211bf97026a36a08893cf94b218043e49b4c973c35cfb`
  - `data/pyg/webkb/cornell/raw/cornell_split_0.6_0.2_2.npz` 695 B sha256=`763fc1f423395e4172617fa5b6bc0d7adad2241e5fedd1a4f0a098a67f9dc8e9`
  - `data/pyg/webkb/cornell/raw/cornell_split_0.6_0.2_3.npz` 701 B sha256=`4334321cd9ec42de9d51107fb9a6dc310512e0921bc1cff0f390301ee37315fa`
  - `data/pyg/webkb/cornell/raw/cornell_split_0.6_0.2_4.npz` 759 B sha256=`2b6b3ef396f4dc7fcdc276fb16b88bb87409b25879dd672b3a506eca844dd8d7`
  - `data/pyg/webkb/cornell/raw/cornell_split_0.6_0.2_5.npz` 754 B sha256=`1a40ef8b20aa9e1aa850e1abdaba3efac1f66c98ef2c6a59eadefa21136ece6b`
  - `data/pyg/webkb/cornell/raw/cornell_split_0.6_0.2_6.npz` 758 B sha256=`bcddf4ab59eae4c7d47b8a6cec9025a54ec0e6d3f3bdcd7678e201f25ace4642`
  - `data/pyg/webkb/cornell/raw/cornell_split_0.6_0.2_7.npz` 693 B sha256=`2b497e12dfc123d7e7c9bb4fc4a82b5bee18409e109a3e3a04da439cacec964d`
  - `data/pyg/webkb/cornell/raw/cornell_split_0.6_0.2_8.npz` 701 B sha256=`5c4e110d252d7ad156b2e4cd34b6dbd1cecbcc1755f8d72e932cc2a54f2b643c`
  - `data/pyg/webkb/cornell/raw/cornell_split_0.6_0.2_9.npz` 704 B sha256=`80f1531807194d301affbf6f879a4ab4f56a19bdccb62d192e3ecd1b5275f052`
  - `data/pyg/webkb/cornell/raw/out1_graph_edges.txt` 1989 B sha256=`12dc60defc4f8a1f18499e3695bfd62ef0421f9b722297276e7f02dec7ae3dca`
  - `data/pyg/webkb/cornell/raw/out1_node_feature_label.txt` 624308 B sha256=`38561ad44e29199a826ccef7f94f469b94a912076f83fbc453a69b8ac2b4b858`
- **wisconsin** (https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master/new_data/wisconsin/out1_*.txt; https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master/splits/wisconsin_split_0.6_0.2_{0..9}.npz)
  - `data/pyg/webkb/wisconsin/raw/out1_graph_edges.txt` 3606 B sha256=`ebd213511c88fce1eda450c2f920600c4b8cbb38f02384856bcc47c6ec1807ae`
  - `data/pyg/webkb/wisconsin/raw/out1_node_feature_label.txt` 856324 B sha256=`a32b0aa38d42f0d36841e8a8cb646d197f0ff33a182ac75a2b4476aeed3c7e4b`
  - `data/pyg/webkb/wisconsin/raw/wisconsin_split_0.6_0.2_0.npz` 805 B sha256=`f66f641e191d35d491cd3b63d6c2cd93c4b436da398984b44c19a8d4d7e7b1a5`
  - `data/pyg/webkb/wisconsin/raw/wisconsin_split_0.6_0.2_1.npz` 739 B sha256=`534aeb97266bd5a85a8587adf8eebad3f2e001c1240610f24b62c0ad0c2466ee`
  - `data/pyg/webkb/wisconsin/raw/wisconsin_split_0.6_0.2_2.npz` 747 B sha256=`047a5b641778ec3a4c76055fd7f18ecb2424c0952f20dfff7e1b17749d8acbdd`
  - `data/pyg/webkb/wisconsin/raw/wisconsin_split_0.6_0.2_3.npz` 810 B sha256=`706c27b4c51d046c0316f1e915f093e4a1fff48b3436b3e7c421eab596a99e77`
  - `data/pyg/webkb/wisconsin/raw/wisconsin_split_0.6_0.2_4.npz` 812 B sha256=`7ee813605eec086457aaff022cf3837f2f893fcf8bd37e3a8d2ff0c80e4c4f87`
  - `data/pyg/webkb/wisconsin/raw/wisconsin_split_0.6_0.2_5.npz` 749 B sha256=`8094ac2bdaf2cbea8f7a48df66a0800c809b2fd5942740e6b0441b660d3a0dd5`
  - `data/pyg/webkb/wisconsin/raw/wisconsin_split_0.6_0.2_6.npz` 735 B sha256=`c423a8deea9b18f9ecb6cfd703578e2159df167de01fe7e6195b88995010252d`
  - `data/pyg/webkb/wisconsin/raw/wisconsin_split_0.6_0.2_7.npz` 733 B sha256=`57ad808c8d4dd94dc4404124370bbcebb3dcc597c2bea6457bf05f220adf1527`
  - `data/pyg/webkb/wisconsin/raw/wisconsin_split_0.6_0.2_8.npz` 741 B sha256=`27d4d62a2a6aea2cdc399302237512ab0d64fb0c84e648112f97c5896274e42f`
  - `data/pyg/webkb/wisconsin/raw/wisconsin_split_0.6_0.2_9.npz` 744 B sha256=`3c149cd124a19021031609e0d7743a7be59aae4f88c8d38410138e8f06f5daaf`
- **actor** (https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master/new_data/film/out1_*.txt; https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master/splits/film_split_0.6_0.2_{0..9}.npz)
  - `data/pyg/actor/raw/film_split_0.6_0.2_0.npz` 4214 B sha256=`4505a41d4e90abd94d1ec22571ce528b09ad7cf20d87f764aebd4177590767f5`
  - `data/pyg/actor/raw/film_split_0.6_0.2_1.npz` 4231 B sha256=`1871b0d24e3977c41e378fd24acc8025b63f86b77739be77a5b558d1287f207d`
  - `data/pyg/actor/raw/film_split_0.6_0.2_2.npz` 4224 B sha256=`d26680e911ef3ecc9fc2a26d90c9d35028c63aadd7a5aea774649d1496c282cb`
  - `data/pyg/actor/raw/film_split_0.6_0.2_3.npz` 4207 B sha256=`6755ad5f6a0be8594b344af3d2261eed935b83b73c4d70136e1a7beea7f78cb0`
  - `data/pyg/actor/raw/film_split_0.6_0.2_4.npz` 4233 B sha256=`328fdca62b25074f21f2922518e042f24b3b8a1fc378f9dfb2cae36439aed902`
  - `data/pyg/actor/raw/film_split_0.6_0.2_5.npz` 4224 B sha256=`5b3161a8dc8de4b2e651ebd56d68e768d1377044895b325566117fe26ab81cb7`
  - `data/pyg/actor/raw/film_split_0.6_0.2_6.npz` 4221 B sha256=`e251b38abd4d7931b5e9ae5aba99dcdf87f0be283bdf6e65421274a1c9ef1df6`
  - `data/pyg/actor/raw/film_split_0.6_0.2_7.npz` 4205 B sha256=`12164ef9f5620a2f12a387f4f2b8636859d42201101d6d32829ade62d5a98326`
  - `data/pyg/actor/raw/film_split_0.6_0.2_8.npz` 4217 B sha256=`405cd1f7f631f678119f8bf2405809e86614d532985beb59566fcf95abd35b3f`
  - `data/pyg/actor/raw/film_split_0.6_0.2_9.npz` 4208 B sha256=`505691c5d41bb37b20d085415dcdde2e8e68b5bc4e1feb2c0e361308002012bb`
  - `data/pyg/actor/raw/out1_graph_edges.txt` 323820 B sha256=`997cdce67ea9c29257d3ffe796328391931901cf823830affa453178b60e2c3e`
  - `data/pyg/actor/raw/out1_node_feature_label.txt` 207718 B sha256=`1d5cdd094f8b91e770f6decfca85b35cf42f75d1efb51055fd6af16e11820ff8`
- **amazon-computers** (https://github.com/shchur/gnn-benchmark/raw/master/data/npz/amazon_electronics_computers.npz)
  - `data/pyg/amazon/Computers/raw/amazon_electronics_computers.npz` 31921488 B sha256=`736ba1d9fd85eac2da83a5ad25c463f04b0031a6ca01563f90a7099d9e8ffb2c`
- **amazon-photo** (https://github.com/shchur/gnn-benchmark/raw/master/data/npz/amazon_electronics_photo.npz)
  - `data/pyg/amazon/Photo/raw/amazon_electronics_photo.npz` 17113960 B sha256=`bdb1feb8e6ff42ee44024b04479145029c563fd42fc31bff80af20887ba0439a`
- **coauthor-cs** (https://github.com/shchur/gnn-benchmark/raw/master/data/npz/ms_academic_cs.npz)
  - `data/pyg/coauthor/CS/raw/ms_academic_cs.npz` 12835626 B sha256=`933c745734e78908c7eb77172a673fee0503f30e26e5a99b36814d88534c42e3`
- **coauthor-physics** (https://github.com/shchur/gnn-benchmark/raw/master/data/npz/ms_academic_phy.npz)
  - `data/pyg/coauthor/Physics/raw/ms_academic_phy.npz` 16374005 B sha256=`e4d68468eba5fb8f6b280ffd406bd53e6e4295ba1dd2967d6fe99b978e4b3375`
- **wikics** (https://github.com/pmernyei/wiki-cs-dataset/raw/master/dataset/data.json)
  - `data/pyg/wikics/raw/data.json` 82533647 B sha256=`9bf8cb3ef8eeae81b25e6ccbe0ea195600c205d7edf63ce04f2ec8d9c7dcb3d8`
- **chameleon-orig** (https://github.com/yandex-research/heterophilous-graphs/raw/main/data/chameleon.npz)
  - `data/pyg/platonov_extra/raw/chameleon.npz` 177840 B sha256=`4c640bd2877fc4f9f101531e2f977bc16445a54e09a5cb01178df608e552f3fd`
- **squirrel-orig** (https://github.com/yandex-research/heterophilous-graphs/raw/main/data/squirrel.npz)
  - `data/pyg/platonov_extra/raw/squirrel.npz` 704277 B sha256=`d436e3b42c0546b105241c0ab0766097074e68e55f67b133eeb9b0162e55cbd9`

</details>

## Graf istatistikleri
| graf | düğüm | ham kenar girdisi | ham yönsüz mü | self-loop | yinelenen girdi | yönsüz kenar (std) | izole | öznitelik | sıfır-öznitelik satırı | sınıf | maks/min sınıf | metrik |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| roman-empire | 22662 | 65854 | evet | 0 | 0 | 32927 | 0 | 300 | 62 | 18 | 3163/312 = 10.14 | accuracy |
| amazon-ratings | 24492 | 186100 | evet | 0 | 0 | 93050 | 0 | 300 | 0 | 5 | 9010/1061 = 8.49 | accuracy |
| minesweeper | 10000 | 78804 | evet | 0 | 0 | 39402 | 0 | 7 | 0 | 2 | 8000/2000 = 4.00 | roc_auc |
| tolokers | 11758 | 1038000 | evet | 0 | 0 | 519000 | 0 | 10 | 0 | 2 | 9192/2566 = 3.58 | roc_auc |
| questions | 48921 | 307080 | evet | 0 | 0 | 153540 | 0 | 301 | 13 | 2 | 47461/1460 = 32.51 | roc_auc |
| chameleon-filtered | 890 | 8854 | hayır | 0 | 0 | 8854 | 0 | 2325 | 94 | 5 | 242/134 = 1.81 | accuracy |
| squirrel-filtered | 2223 | 46998 | hayır | 0 | 0 | 46998 | 0 | 2089 | 113 | 5 | 756/233 = 3.24 | accuracy |
| cora | 2708 | 10556 | evet | 0 | 0 | 5278 | 0 | 1433 | 0 | 7 | 818/180 = 4.54 | accuracy |
| citeseer | 3327 | 9104 | evet | 0 | 0 | 4552 | 48 | 3703 | 15 | 6 | 701/264 = 2.66 | accuracy |
| pubmed | 19717 | 88648 | evet | 0 | 0 | 44324 | 0 | 500 | 0 | 3 | 7875/4103 = 1.92 | accuracy |
| texas | 183 | 325 | hayır | 16 | 0 | 279 | 0 | 1703 | 0 | 5 | 101/1 = 101.00 | accuracy |
| cornell | 183 | 298 | hayır | 3 | 0 | 277 | 0 | 1703 | 0 | 5 | 82/16 = 5.12 | accuracy |
| wisconsin | 251 | 515 | hayır | 16 | 0 | 450 | 0 | 1703 | 0 | 5 | 118/10 = 11.80 | accuracy |
| actor | 7600 | 30019 | hayır | 93 | 0 | 26659 | 0 | 932 | 0 | 5 | 1965/853 = 2.30 | accuracy |
| amazon-computers | 13752 | 491722 | evet | 0 | 0 | 245861 | 281 | 767 | 0 | 10 | 5158/291 = 17.73 | accuracy |
| amazon-photo | 7650 | 238162 | evet | 0 | 0 | 119081 | 115 | 745 | 0 | 8 | 1941/331 = 5.86 | accuracy |
| coauthor-cs | 18333 | 163788 | evet | 0 | 0 | 81894 | 0 | 6805 | 0 | 15 | 4136/118 = 35.05 | accuracy |
| coauthor-physics | 34493 | 495924 | evet | 0 | 0 | 247962 | 0 | 8415 | 0 | 5 | 17426/2753 = 6.33 | accuracy |
| wikics | 11701 | 431726 | evet | 520 | 0 | 215603 | 337 | 300 | 1 | 10 | 2679/295 = 9.08 | accuracy |
| chameleon-orig (denetim) | 2277 | 31371 | hayır | 0 | 0 | 31371 | 0 | 2325 | 233 | 5 | 521/387 = 1.35 | accuracy |
| squirrel-orig (denetim) | 5201 | 198353 | hayır | 0 | 0 | 198353 | 0 | 2089 | 165 | 5 | 1042/1039 = 1.00 | accuracy |

Metrik kuralı: ikili sınıflı minesweeper/tolokers/questions → ROC-AUC (Platonov vd. 2023); diğerleri → accuracy.

## Split
| graf | şema | tür | split sayısı | train | val | test | kapsanmayan | min train sınıfı | kaynak/kural |
|---|---|---|---|---|---|---|---|---|---|
| roman-empire | official **(varsayılan)** | resmî | 10 | 11331 | 5665 | 5666 | 0 | 18 | Platonov vd. 2023 resmî 10 split (makale: %50/%25/%25) |
| amazon-ratings | official **(varsayılan)** | resmî | 10 | 12246 | 6123 | 6123 | 0 | 5 | Platonov vd. 2023 resmî 10 split (makale: %50/%25/%25) |
| minesweeper | official **(varsayılan)** | resmî | 10 | 5000 | 2500 | 2500 | 0 | 2 | Platonov vd. 2023 resmî 10 split (makale: %50/%25/%25) |
| tolokers | official **(varsayılan)** | resmî | 10 | 5879 | 2939 | 2940 | 0 | 2 | Platonov vd. 2023 resmî 10 split (makale: %50/%25/%25) |
| questions | official **(varsayılan)** | resmî | 10 | 24460 | 12230 | 12231 | 0 | 2 | Platonov vd. 2023 resmî 10 split (makale: %50/%25/%25) |
| chameleon-filtered | official **(varsayılan)** | resmî | 10 | 409–440 (ort 424.0) | 268–310 (ort 289.2) | 159–194 (ort 176.8) | 0 | 5 | Platonov vd. 2023: Geom-GCN'in 10 standart split'i, tekrarlanan düğümler çıkarılarak |
| squirrel-filtered | official **(varsayılan)** | resmî | 10 | 1047–1085 (ort 1063.1) | 691–739 (ort 712.2) | 416–483 (ort 447.7) | 0 | 5 | Platonov vd. 2023: Geom-GCN'in 10 standart split'i, tekrarlanan düğümler çıkarılarak |
| cora | random20 **(varsayılan)** | seed=0..9 | 10 | 140 | 500 | 1000 | 1068 | 7 | Planetoid-tipi rastgele (20/sınıf + 500 val + 1000 test); seed k için rng=np.random.default_rng(k); sınıflar artan sırada her sınıftan rng.permutation ilk 20 düğüm train; kalan düğümler rng.permutation, ilk 500 val, sonraki 1000 test; seed'ler 0..9; dosya `data/splits/cora_random20.json` (yazıldı) |
| cora | public | resmî | 1 | 140 | 500 | 1000 | 1068 | 7 | Planetoid public split (Yang vd. 2016), tek split |
| cora | strat602020 | seed=0..9 | 10 | 1626 | 542 | 540 | 0 | 7 | sınıf-tabakalı %60/%20/%20; seed k için rng=np.random.default_rng(k); sınıflar artan sırada: idx=rng.permutation(sınıf c düğümleri), n_tr=floor(0.6*n_c+0.5), n_va=floor(0.2*n_c+0.5), kalan test; seed'ler 0..9; dosya `data/splits/cora_strat602020.json` (yazıldı) |
| citeseer | random20 **(varsayılan)** | seed=0..9 | 10 | 120 | 500 | 1000 | 1707 | 6 | Planetoid-tipi rastgele (20/sınıf + 500 val + 1000 test); seed k için rng=np.random.default_rng(k); sınıflar artan sırada her sınıftan rng.permutation ilk 20 düğüm train; kalan düğümler rng.permutation, ilk 500 val, sonraki 1000 test; seed'ler 0..9; dosya `data/splits/citeseer_random20.json` (yazıldı) |
| citeseer | public | resmî | 1 | 120 | 500 | 1000 | 1707 | 6 | Planetoid public split (Yang vd. 2016), tek split |
| citeseer | strat602020 | seed=0..9 | 10 | 1997 | 666 | 664 | 0 | 6 | sınıf-tabakalı %60/%20/%20; seed k için rng=np.random.default_rng(k); sınıflar artan sırada: idx=rng.permutation(sınıf c düğümleri), n_tr=floor(0.6*n_c+0.5), n_va=floor(0.2*n_c+0.5), kalan test; seed'ler 0..9; dosya `data/splits/citeseer_strat602020.json` (yazıldı) |
| pubmed | random20 **(varsayılan)** | seed=0..9 | 10 | 60 | 500 | 1000 | 18157 | 3 | Planetoid-tipi rastgele (20/sınıf + 500 val + 1000 test); seed k için rng=np.random.default_rng(k); sınıflar artan sırada her sınıftan rng.permutation ilk 20 düğüm train; kalan düğümler rng.permutation, ilk 500 val, sonraki 1000 test; seed'ler 0..9; dosya `data/splits/pubmed_random20.json` (yazıldı) |
| pubmed | public | resmî | 1 | 60 | 500 | 1000 | 18157 | 3 | Planetoid public split (Yang vd. 2016), tek split |
| pubmed | strat602020 | seed=0..9 | 10 | 11830 | 3944 | 3943 | 0 | 3 | sınıf-tabakalı %60/%20/%20; seed k için rng=np.random.default_rng(k); sınıflar artan sırada: idx=rng.permutation(sınıf c düğümleri), n_tr=floor(0.6*n_c+0.5), n_va=floor(0.2*n_c+0.5), kalan test; seed'ler 0..9; dosya `data/splits/pubmed_strat602020.json` (yazıldı) |
| texas | geom-gcn **(varsayılan)** | resmî | 10 | 87 | 59 | 37 | 0 | 4 | Geom-GCN (Pei vd. 2020) 10 split dosyası <ad>_split_0.6_0.2_<i>.npz |
| cornell | geom-gcn **(varsayılan)** | resmî | 10 | 87 | 59 | 37 | 0 | 5 | Geom-GCN (Pei vd. 2020) 10 split dosyası <ad>_split_0.6_0.2_<i>.npz |
| wisconsin | geom-gcn **(varsayılan)** | resmî | 10 | 120 | 80 | 51 | 0 | 5 | Geom-GCN (Pei vd. 2020) 10 split dosyası <ad>_split_0.6_0.2_<i>.npz |
| actor | geom-gcn **(varsayılan)** | resmî | 10 | 3648 | 2432 | 1520 | 0 | 5 | Geom-GCN (Pei vd. 2020) 10 split dosyası <ad>_split_0.6_0.2_<i>.npz |
| amazon-computers | strat602020 **(varsayılan)** | seed=0..9 | 10 | 8252 | 2750 | 2750 | 0 | 10 | sınıf-tabakalı %60/%20/%20; seed k için rng=np.random.default_rng(k); sınıflar artan sırada: idx=rng.permutation(sınıf c düğümleri), n_tr=floor(0.6*n_c+0.5), n_va=floor(0.2*n_c+0.5), kalan test; seed'ler 0..9; dosya `data/splits/amazon-computers_strat602020.json` (yazıldı) |
| amazon-photo | strat602020 **(varsayılan)** | seed=0..9 | 10 | 4591 | 1530 | 1529 | 0 | 8 | sınıf-tabakalı %60/%20/%20; seed k için rng=np.random.default_rng(k); sınıflar artan sırada: idx=rng.permutation(sınıf c düğümleri), n_tr=floor(0.6*n_c+0.5), n_va=floor(0.2*n_c+0.5), kalan test; seed'ler 0..9; dosya `data/splits/amazon-photo_strat602020.json` (yazıldı) |
| coauthor-cs | strat602020 **(varsayılan)** | seed=0..9 | 10 | 11000 | 3668 | 3665 | 0 | 15 | sınıf-tabakalı %60/%20/%20; seed k için rng=np.random.default_rng(k); sınıflar artan sırada: idx=rng.permutation(sınıf c düğümleri), n_tr=floor(0.6*n_c+0.5), n_va=floor(0.2*n_c+0.5), kalan test; seed'ler 0..9; dosya `data/splits/coauthor-cs_strat602020.json` (yazıldı) |
| coauthor-physics | strat602020 **(varsayılan)** | seed=0..9 | 10 | 20696 | 6899 | 6898 | 0 | 5 | sınıf-tabakalı %60/%20/%20; seed k için rng=np.random.default_rng(k); sınıflar artan sırada: idx=rng.permutation(sınıf c düğümleri), n_tr=floor(0.6*n_c+0.5), n_va=floor(0.2*n_c+0.5), kalan test; seed'ler 0..9; dosya `data/splits/coauthor-physics_strat602020.json` (yazıldı) |
| wikics | official **(varsayılan)** | resmî | 20 | 580 | 1769 | 5847 | 3505 | 10 | WikiCS resmî 20 train/val(/stopping) split'i; test mask'i tek ve tüm split'lerde ortak |
| chameleon-orig | official **(varsayılan)** | resmî | 10 | 1092 | 729 | 456 | 0 | 5 | Platonov vd. 2023: Geom-GCN'in 10 standart split'i, tekrarlanan düğümler çıkarılarak |
| squirrel-orig | official **(varsayılan)** | resmî | 10 | 2496 | 1664 | 1041 | 0 | 5 | Platonov vd. 2023: Geom-GCN'in 10 standart split'i, tekrarlanan düğümler çıkarılarak |

Test kümesi yalnız sayım/istatistik için açıldı; artırma/temizleme yapılmadı.

## Dağılım
| graf | sınıf sayıları (0..C-1) | boş sınıf |
|---|---|---|
| roman-empire | 944, 3163, 3133, 2502, 2487, 1359, 1244, 1080, 852, 789, 717, 445, 428, 365, 329, 319, 312, 2194 | 0 |
| amazon-ratings | 6560, 9010, 5678, 2183, 1061 | 0 |
| minesweeper | 8000, 2000 | 0 |
| tolokers | 9192, 2566 | 0 |
| questions | 47461, 1460 | 0 |
| chameleon-filtered | 242, 134, 209, 164, 141 | 0 |
| squirrel-filtered | 756, 516, 397, 321, 233 | 0 |
| cora | 351, 217, 418, 818, 426, 298, 180 | 0 |
| citeseer | 264, 590, 668, 701, 596, 508 | 0 |
| pubmed | 4103, 7739, 7875 | 0 |
| texas | 33, 1, 18, 101, 30 | 0 |
| cornell | 38, 16, 30, 82, 17 | 0 |
| wisconsin | 10, 70, 118, 32, 21 | 0 |
| actor | 853, 1337, 1630, 1815, 1965 | 0 |
| amazon-computers | 436, 2142, 1414, 542, 5158, 308, 487, 818, 2156, 291 | 0 |
| amazon-photo | 369, 1686, 703, 915, 882, 823, 1941, 331 | 0 |
| coauthor-cs | 708, 462, 2050, 429, 1394, 2193, 371, 924, 775, 118, 1444, 2033, 420, 4136, 876 | 0 |
| coauthor-physics | 5750, 5045, 17426, 2753, 3519 | 0 |
| wikics | 295, 667, 2153, 1933, 2679, 780, 413, 865, 492, 1424 | 0 |
| chameleon-orig | 456, 460, 453, 521, 387 | 0 |
| squirrel-orig | 1042, 1040, 1039, 1040, 1040 | 0 |

## Sızıntı denetimi
Kesişim sütunları tüm split'ler üzerinden **maksimum**dur (0 = hiçbir split'te kesişim yok).

| graf | şema | maks tr∩va | maks tr∩te | maks va∩te | maks tr∩va∩te | benzersiz train/val/test mask | tekrar eden split üçlüsü | test düğümü, train'de öznitelik+komşuluk eşi (min–maks) | test düğümü, train'de komşuluk eşi |
|---|---|---|---|---|---|---|---|---|---|
| roman-empire | official | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0 | 0 |
| amazon-ratings | official | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 352–411 (ort 387.4) | 1061–1126 (ort 1098.0) |
| minesweeper | official | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0 | 0 |
| tolokers | official | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0–3 (ort 1.5) | 14–21 (ort 16.6) |
| questions | official | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 1085–1167 (ort 1114.6) | 5472–5681 (ort 5543.6) |
| chameleon-filtered | official | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 1–4 (ort 2.5) | 4–10 (ort 6.9) |
| squirrel-filtered | official | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0 | 0–4 (ort 1.7) |
| cora | random20 | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0–2 (ort 0.4) | 1–14 (ort 7.4) |
| cora | public | 0 | 0 | 0 | 0 | 1/1/1 (n=1) | 0 | 0 | 6 |
| cora | strat602020 | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 2–8 (ort 4.4) | 22–35 (ort 29.5) |
| citeseer | random20 | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0 | 8–19 (ort 13.8) |
| citeseer | public | 0 | 0 | 0 | 0 | 1/1/1 (n=1) | 0 | 1 | 10 |
| citeseer | strat602020 | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 1–4 (ort 1.7) | 69–87 (ort 80.1) |
| pubmed | random20 | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0 | 3–17 (ort 9.0) |
| pubmed | public | 0 | 0 | 0 | 0 | 1/1/1 (n=1) | 0 | 0 | 9 |
| pubmed | strat602020 | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0 | 1496–1607 (ort 1566.8) |
| texas | geom-gcn | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0 | 8–17 (ort 10.9) |
| cornell | geom-gcn | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0 | 6–16 (ort 9.7) |
| wisconsin | geom-gcn | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0–2 (ort 0.7) | 4–12 (ort 8.2) |
| actor | geom-gcn | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 4–10 (ort 6.7) | 109–133 (ort 121.9) |
| amazon-computers | strat602020 | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0 | 5–12 (ort 8.0) |
| amazon-photo | strat602020 | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0 | 1–6 (ort 2.7) |
| coauthor-cs | strat602020 | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0 | 23–40 (ort 31.7) |
| coauthor-physics | strat602020 | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 0 | 15–27 (ort 19.9) |
| wikics | official | 0 | 0 | 0 | 0 | 20/20/1 (n=20) | 0 | 0 | 71–124 (ort 102.0) |
| chameleon-orig | official | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 24–32 (ort 28.5) | 218–244 (ort 227.9) |
| squirrel-orig | official | 0 | 0 | 0 | 0 | 10/10/10 (n=10) | 0 | 1–3 (ort 2.1) | 371–435 (ort 415.5) |

WikiCS stopping mask: boyut 3505–3505; maks stopping∩train=0, ∩val=0, ∩test=0. `load_graph` val olarak `val_mask` döndürür; stopping kullanılmaz.

### Tekrarlanan düğümler (öznitelik ve/veya komşuluk birebir aynı)
Komşuluk = standart yönsüz graftaki sıralı komşu kümesi; izole düğümler komşuluk karşılaştırmasından çıkarıldı (deg>0). Platonov vd. tanımı (yönlü: gelen kenarı yok + aynı giden kenarlar + aynı hedef) yönsüz grafta "aynı komşuluk"a karşılık gelir.

| graf | öznitelik-eş düğüm (grup) | komşuluk-eş düğüm (grup) | öznitelik+komşuluk-eş düğüm (grup) | çıkarılabilir düğüm (öz+kom) | etiket çelişkili grup (öz+kom) |
|---|---|---|---|---|---|
| roman-empire | 19637 (2219) | 0 (0) | 0 (0) | 0 | 0 |
| amazon-ratings | 6266 (2670) | 6249 (2207) | 2668 (1175) | 1493 | 4 |
| minesweeper | 10000 (7) | 0 (0) | 0 (0) | 0 | 0 |
| tolokers | 5750 (737) | 117 (50) | 9 (4) | 5 | 1 |
| questions | 12551 (1185) | 23930 (3048) | 5011 (902) | 4109 | 15 |
| chameleon-filtered | 105 (5) | 46 (19) | 15 (7) | 8 | 0 |
| squirrel-filtered | 158 (20) | 19 (9) | 0 (0) | 0 | 0 |
| cora | 27 (11) | 210 (83) | 25 (10) | 15 | 0 |
| citeseer | 35 (11) | 587 (251) | 14 (7) | 7 | 1 |
| pubmed | 7 (3) | 8796 (2092) | 0 (0) | 0 | 0 |
| texas | 0 (0) | 68 (16) | 0 (0) | 0 | 0 |
| cornell | 0 (0) | 56 (7) | 0 (0) | 0 | 0 |
| wisconsin | 5 (2) | 60 (15) | 4 (2) | 2 | 0 |
| actor | 1976 (390) | 806 (214) | 44 (13) | 31 | 11 |
| amazon-computers | 10 (1) | 71 (34) | 0 (0) | 0 | 0 |
| amazon-photo | 8 (2) | 29 (14) | 0 (0) | 0 | 0 |
| coauthor-cs | 82 (39) | 251 (115) | 0 (0) | 0 | 0 |
| coauthor-physics | 651 (300) | 165 (81) | 0 (0) | 0 | 0 |
| wikics | 0 (0) | 510 (121) | 0 (0) | 0 | 0 |
| chameleon-orig (denetim) | 375 (48) | 1300 (246) | 185 (53) | 132 | 0 |
| squirrel-orig (denetim) | 265 (44) | 2581 (687) | 17 (8) | 9 | 0 |

- **chameleon**: orijinal 2277 düğüm, komşuluk-eş düğüm 1300; filtered 890 düğüm, komşuluk-eş düğüm 46. Train'de komşuluk eşi olan test düğümü: orijinal 218–244 (ort 227.9) → filtered 4–10 (ort 6.9).
- **squirrel**: orijinal 5201 düğüm, komşuluk-eş düğüm 2581; filtered 2223 düğüm, komşuluk-eş düğüm 19. Train'de komşuluk eşi olan test düğümü: orijinal 371–435 (ort 415.5) → filtered 0–4 (ort 1.7).

Bölme türü: tüm graflarda transdüktif düğüm bölmesi (tek graf, düğüm mask'leri); zaman boyutu yok.

## Lisans ve etik
| graf | lisans | ticari kısıt | atıf |
|---|---|---|---|
| roman-empire | Repo: MIT (github.com/yandex-research/heterophilous-graphs). Repo'da ayrı veri lisansı beyanı yok; alt kaynak koşulları makalede (Platonov vd. 2023, Ek) — doğrulanmalı. | Kod MIT ile serbest; veri için alt kaynak koşulları geçerli (belirsiz). | Platonov, Kuznedelev, Diskin, Babenko, Prokhorenkova. A critical look at the evaluation of GNNs under heterophily. ICLR 2023. |
| amazon-ratings | Repo: MIT (github.com/yandex-research/heterophilous-graphs). Repo'da ayrı veri lisansı beyanı yok; alt kaynak koşulları makalede (Platonov vd. 2023, Ek) — doğrulanmalı. | Kod MIT ile serbest; veri için alt kaynak koşulları geçerli (belirsiz). | Platonov, Kuznedelev, Diskin, Babenko, Prokhorenkova. A critical look at the evaluation of GNNs under heterophily. ICLR 2023. |
| minesweeper | Repo: MIT (github.com/yandex-research/heterophilous-graphs). Repo'da ayrı veri lisansı beyanı yok; alt kaynak koşulları makalede (Platonov vd. 2023, Ek) — doğrulanmalı. | Kod MIT ile serbest; veri için alt kaynak koşulları geçerli (belirsiz). | Platonov, Kuznedelev, Diskin, Babenko, Prokhorenkova. A critical look at the evaluation of GNNs under heterophily. ICLR 2023. |
| tolokers | Repo: MIT (github.com/yandex-research/heterophilous-graphs). Repo'da ayrı veri lisansı beyanı yok; alt kaynak koşulları makalede (Platonov vd. 2023, Ek) — doğrulanmalı. | Kod MIT ile serbest; veri için alt kaynak koşulları geçerli (belirsiz). | Platonov, Kuznedelev, Diskin, Babenko, Prokhorenkova. A critical look at the evaluation of GNNs under heterophily. ICLR 2023. |
| questions | Repo: MIT (github.com/yandex-research/heterophilous-graphs). Repo'da ayrı veri lisansı beyanı yok; alt kaynak koşulları makalede (Platonov vd. 2023, Ek) — doğrulanmalı. | Kod MIT ile serbest; veri için alt kaynak koşulları geçerli (belirsiz). | Platonov, Kuznedelev, Diskin, Babenko, Prokhorenkova. A critical look at the evaluation of GNNs under heterophily. ICLR 2023. |
| chameleon-filtered | Repo: MIT (yandex-research/heterophilous-graphs, filtered sürüm). Orijinal veri: Wikipedia ağları (Rozemberczki vd. 2021, MUSAE) + Geom-GCN split'leri; orijinal veri lisansı burada doğrulanmadı. | Belirsiz — orijinal veri lisansına bağlı. | Platonov vd. ICLR 2023; Rozemberczki, Allen, Sarkar. Multi-scale attributed node embedding. J. Complex Networks 2021; Pei vd. Geom-GCN. ICLR 2020. |
| squirrel-filtered | Repo: MIT (yandex-research/heterophilous-graphs, filtered sürüm). Orijinal veri: Wikipedia ağları (Rozemberczki vd. 2021, MUSAE) + Geom-GCN split'leri; orijinal veri lisansı burada doğrulanmadı. | Belirsiz — orijinal veri lisansına bağlı. | Platonov vd. ICLR 2023; Rozemberczki, Allen, Sarkar. Multi-scale attributed node embedding. J. Complex Networks 2021; Pei vd. Geom-GCN. ICLR 2020. |
| cora | Kaynak repo kimiyoung/planetoid: MIT (GitHub beyanı). Ayrı veri lisansı yok. | MIT; ayrı veri kısıtı beyan edilmemiş. | Sen vd. Collective classification in network data. AI Magazine 2008; Yang, Cohen, Salakhutdinov. Revisiting semi-supervised learning with graph embeddings. ICML 2016. |
| citeseer | Kaynak repo kimiyoung/planetoid: MIT (GitHub beyanı). Ayrı veri lisansı yok. | MIT; ayrı veri kısıtı beyan edilmemiş. | Sen vd. Collective classification in network data. AI Magazine 2008; Yang, Cohen, Salakhutdinov. Revisiting semi-supervised learning with graph embeddings. ICML 2016. |
| pubmed | Kaynak repo kimiyoung/planetoid: MIT (GitHub beyanı). Ayrı veri lisansı yok. | MIT; ayrı veri kısıtı beyan edilmemiş. | Sen vd. Collective classification in network data. AI Magazine 2008; Yang, Cohen, Salakhutdinov. Revisiting semi-supervised learning with graph embeddings. ICML 2016. |
| texas | Kaynak repo graphdml-uiuc-jlu/geom-gcn: lisans BEYAN EDİLMEMİŞ; README 'orijinal veri setlerini ve kaynaklarını atıf edin' diyor. | Belirsiz (lisans yok) — yalnız akademik kullanım varsayılır. | Pei vd. Geom-GCN: Geometric graph convolutional networks. ICLR 2020; WebKB: Craven vd. 1998 (CMU); Actor: Tang vd. KDD 2009. |
| cornell | Kaynak repo graphdml-uiuc-jlu/geom-gcn: lisans BEYAN EDİLMEMİŞ; README 'orijinal veri setlerini ve kaynaklarını atıf edin' diyor. | Belirsiz (lisans yok) — yalnız akademik kullanım varsayılır. | Pei vd. Geom-GCN: Geometric graph convolutional networks. ICLR 2020; WebKB: Craven vd. 1998 (CMU); Actor: Tang vd. KDD 2009. |
| wisconsin | Kaynak repo graphdml-uiuc-jlu/geom-gcn: lisans BEYAN EDİLMEMİŞ; README 'orijinal veri setlerini ve kaynaklarını atıf edin' diyor. | Belirsiz (lisans yok) — yalnız akademik kullanım varsayılır. | Pei vd. Geom-GCN: Geometric graph convolutional networks. ICLR 2020; WebKB: Craven vd. 1998 (CMU); Actor: Tang vd. KDD 2009. |
| actor | Kaynak repo graphdml-uiuc-jlu/geom-gcn: lisans BEYAN EDİLMEMİŞ; README 'orijinal veri setlerini ve kaynaklarını atıf edin' diyor. | Belirsiz (lisans yok) — yalnız akademik kullanım varsayılır. | Pei vd. Geom-GCN: Geometric graph convolutional networks. ICLR 2020; WebKB: Craven vd. 1998 (CMU); Actor: Tang vd. KDD 2009. |
| amazon-computers | Kaynak repo shchur/gnn-benchmark: MIT (GitHub beyanı). Alt kaynak: Amazon (McAuley vd. 2015) / Microsoft Academic Graph (KDD Cup 2016); alt kaynak lisansı doğrulanmadı. | Repo MIT; alt kaynak koşulları belirsiz. | Shchur vd. Pitfalls of graph neural network evaluation. 2018; McAuley vd. SIGIR 2015 (Amazon); Microsoft Academic Graph (Coauthor). |
| amazon-photo | Kaynak repo shchur/gnn-benchmark: MIT (GitHub beyanı). Alt kaynak: Amazon (McAuley vd. 2015) / Microsoft Academic Graph (KDD Cup 2016); alt kaynak lisansı doğrulanmadı. | Repo MIT; alt kaynak koşulları belirsiz. | Shchur vd. Pitfalls of graph neural network evaluation. 2018; McAuley vd. SIGIR 2015 (Amazon); Microsoft Academic Graph (Coauthor). |
| coauthor-cs | Kaynak repo shchur/gnn-benchmark: MIT (GitHub beyanı). Alt kaynak: Amazon (McAuley vd. 2015) / Microsoft Academic Graph (KDD Cup 2016); alt kaynak lisansı doğrulanmadı. | Repo MIT; alt kaynak koşulları belirsiz. | Shchur vd. Pitfalls of graph neural network evaluation. 2018; McAuley vd. SIGIR 2015 (Amazon); Microsoft Academic Graph (Coauthor). |
| coauthor-physics | Kaynak repo shchur/gnn-benchmark: MIT (GitHub beyanı). Alt kaynak: Amazon (McAuley vd. 2015) / Microsoft Academic Graph (KDD Cup 2016); alt kaynak lisansı doğrulanmadı. | Repo MIT; alt kaynak koşulları belirsiz. | Shchur vd. Pitfalls of graph neural network evaluation. 2018; McAuley vd. SIGIR 2015 (Amazon); Microsoft Academic Graph (Coauthor). |
| wikics | Kaynak repo pmernyei/wiki-cs-dataset: MIT (GitHub beyanı); ayrı veri lisansı yok. Veri Wikipedia'dan türetilmiş. | Repo MIT; Wikipedia türevi içerik. | Mernyei, Cangea. Wiki-CS: A Wikipedia-based benchmark for graph neural networks. ICML GRL+ Workshop 2020. |
| chameleon-orig | Repo: MIT (yandex-research/heterophilous-graphs, filtered sürüm). Orijinal veri: Wikipedia ağları (Rozemberczki vd. 2021, MUSAE) + Geom-GCN split'leri; orijinal veri lisansı burada doğrulanmadı. | Belirsiz — orijinal veri lisansına bağlı. | Platonov vd. ICLR 2023; Rozemberczki, Allen, Sarkar. Multi-scale attributed node embedding. J. Complex Networks 2021; Pei vd. Geom-GCN. ICLR 2020. |
| squirrel-orig | Repo: MIT (yandex-research/heterophilous-graphs, filtered sürüm). Orijinal veri: Wikipedia ağları (Rozemberczki vd. 2021, MUSAE) + Geom-GCN split'leri; orijinal veri lisansı burada doğrulanmadı. | Belirsiz — orijinal veri lisansına bağlı. | Platonov vd. ICLR 2023; Rozemberczki, Allen, Sarkar. Multi-scale attributed node embedding. J. Complex Networks 2021; Pei vd. Geom-GCN. ICLR 2020. |

Etik: tolokers (Toloka kitle-çalışanları) ve questions (Yandex Q kullanıcıları) düğümleri anonimleştirilmiş kişilerdir; kimlik çıkarımı veya kişi düzeyi analiz yapılmaz. Tıbbi veri yok (PubMed yalnız makale atıf ağı; klinik iddia yok).

## Literatürle uyum
| graf | alan | ölçülen | literatür | durum | kaynak / not |
|---|---|---|---|---|---|
| roman-empire | düğüm | 22662 | 22662 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| roman-empire | kenar (yönsüz, standart) | 32927 | 32927 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| roman-empire | öznitelik | 300 | 300 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| roman-empire | sınıf | 18 | 18 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| amazon-ratings | düğüm | 24492 | 24492 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| amazon-ratings | kenar (yönsüz, standart) | 93050 | 93050 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| amazon-ratings | öznitelik | 300 | 300 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| amazon-ratings | sınıf | 5 | 5 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| minesweeper | düğüm | 10000 | 10000 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| minesweeper | kenar (yönsüz, standart) | 39402 | 39402 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| minesweeper | öznitelik | 7 | 7 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| minesweeper | sınıf | 2 | 2 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| tolokers | düğüm | 11758 | 11758 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| tolokers | kenar (yönsüz, standart) | 519000 | 519000 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| tolokers | öznitelik | 10 | 10 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| tolokers | sınıf | 2 | 2 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| questions | düğüm | 48921 | 48921 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| questions | kenar (yönsüz, standart) | 153540 | 153540 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| questions | öznitelik | 301 | 301 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| questions | sınıf | 2 | 2 | uyumlu | Platonov vd. 2023 (Tablo 3; PyG docstring ile aynı) |
| chameleon-filtered | düğüm | 890 | 890 | uyumlu | Platonov vd. 2023 Tablo 1 (düğüm); kenar makale metninde bu kaynakta doğrulanmadı |
| chameleon-filtered | kenar (yönsüz, standart) | 8854 | — | — | Platonov vd. 2023 Tablo 1 (düğüm); kenar makale metninde bu kaynakta doğrulanmadı |
| chameleon-filtered | öznitelik | 2325 | — | — | Platonov vd. 2023 Tablo 1 (düğüm); kenar makale metninde bu kaynakta doğrulanmadı |
| chameleon-filtered | sınıf | 5 | 5 | uyumlu | Platonov vd. 2023 Tablo 1 (düğüm); kenar makale metninde bu kaynakta doğrulanmadı |
| squirrel-filtered | düğüm | 2223 | 2223 | uyumlu | Platonov vd. 2023 Tablo 1 (düğüm); kenar makale metninde bu kaynakta doğrulanmadı |
| squirrel-filtered | kenar (yönsüz, standart) | 46998 | — | — | Platonov vd. 2023 Tablo 1 (düğüm); kenar makale metninde bu kaynakta doğrulanmadı |
| squirrel-filtered | öznitelik | 2089 | — | — | Platonov vd. 2023 Tablo 1 (düğüm); kenar makale metninde bu kaynakta doğrulanmadı |
| squirrel-filtered | sınıf | 5 | 5 | uyumlu | Platonov vd. 2023 Tablo 1 (düğüm); kenar makale metninde bu kaynakta doğrulanmadı |
| cora | düğüm | 2708 | 2708 | uyumlu | Yang vd. 2016 / PyG (10556 yönlü / 2) |
| cora | kenar (yönsüz, standart) | 5278 | 5278 | uyumlu | Yang vd. 2016 / PyG (10556 yönlü / 2) |
| cora | öznitelik | 1433 | 1433 | uyumlu | Yang vd. 2016 / PyG (10556 yönlü / 2) |
| cora | sınıf | 7 | 7 | uyumlu | Yang vd. 2016 / PyG (10556 yönlü / 2) |
| cora | public train/val/test | [140, 500, 1000] | [140, 500, 1000] | uyumlu | Yang vd. 2016 / PyG (10556 yönlü / 2) |
| citeseer | düğüm | 3327 | 3327 | uyumlu | PyG (9104 yönlü / 2); bazı makaleler 4732 verir |
| citeseer | kenar (yönsüz, standart) | 4552 | 4552 | uyumlu | PyG (9104 yönlü / 2); bazı makaleler 4732 verir |
| citeseer | öznitelik | 3703 | 3703 | uyumlu | PyG (9104 yönlü / 2); bazı makaleler 4732 verir |
| citeseer | sınıf | 6 | 6 | uyumlu | PyG (9104 yönlü / 2); bazı makaleler 4732 verir |
| citeseer | public train/val/test | [120, 500, 1000] | [120, 500, 1000] | uyumlu | PyG (9104 yönlü / 2); bazı makaleler 4732 verir |
| pubmed | düğüm | 19717 | 19717 | uyumlu | PyG (88648 yönlü / 2) |
| pubmed | kenar (yönsüz, standart) | 44324 | 44324 | uyumlu | PyG (88648 yönlü / 2) |
| pubmed | öznitelik | 500 | 500 | uyumlu | PyG (88648 yönlü / 2) |
| pubmed | sınıf | 3 | 3 | uyumlu | PyG (88648 yönlü / 2) |
| pubmed | public train/val/test | [60, 500, 1000] | [60, 500, 1000] | uyumlu | PyG (88648 yönlü / 2) |
| texas | düğüm | 183 | 183 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| texas | kenar (PyG ham yönlü girdi) | 325 | 325 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| texas | kenar (yönsüz, standart) | 279 | — | — | PyG 2.8.1 docstring (yönlü girdi sayısı); literatürde yönsüz sayı bu kaynakta yok |
| texas | öznitelik | 1703 | 1703 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| texas | sınıf | 5 | 5 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| cornell | düğüm | 183 | 183 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| cornell | kenar (PyG ham yönlü girdi) | 298 | 298 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| cornell | kenar (yönsüz, standart) | 277 | — | — | PyG 2.8.1 docstring (yönlü girdi sayısı); literatürde yönsüz sayı bu kaynakta yok |
| cornell | öznitelik | 1703 | 1703 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| cornell | sınıf | 5 | 5 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| wisconsin | düğüm | 251 | 251 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| wisconsin | kenar (PyG ham yönlü girdi) | 515 | 515 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| wisconsin | kenar (yönsüz, standart) | 450 | — | — | PyG 2.8.1 docstring (yönlü girdi sayısı); literatürde yönsüz sayı bu kaynakta yok |
| wisconsin | öznitelik | 1703 | 1703 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| wisconsin | sınıf | 5 | 5 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| actor | düğüm | 7600 | 7600 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| actor | kenar (PyG ham yönlü girdi) | 30019 | 30019 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| actor | kenar (yönsüz, standart) | 26659 | — | — | PyG 2.8.1 docstring (yönlü girdi sayısı); literatürde yönsüz sayı bu kaynakta yok |
| actor | öznitelik | 932 | 932 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| actor | sınıf | 5 | 5 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| amazon-computers | düğüm | 13752 | 13752 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| amazon-computers | kenar (PyG ham yönlü girdi) | 491722 | 491722 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| amazon-computers | kenar (yönsüz, standart) | 245861 | — | — | PyG 2.8.1 docstring (yönlü girdi sayısı); literatürde yönsüz sayı bu kaynakta yok |
| amazon-computers | öznitelik | 767 | 767 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| amazon-computers | sınıf | 10 | 10 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| amazon-photo | düğüm | 7650 | 7650 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| amazon-photo | kenar (PyG ham yönlü girdi) | 238162 | 238162 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| amazon-photo | kenar (yönsüz, standart) | 119081 | — | — | PyG 2.8.1 docstring (yönlü girdi sayısı); literatürde yönsüz sayı bu kaynakta yok |
| amazon-photo | öznitelik | 745 | 745 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| amazon-photo | sınıf | 8 | 8 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| coauthor-cs | düğüm | 18333 | 18333 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| coauthor-cs | kenar (PyG ham yönlü girdi) | 163788 | 163788 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| coauthor-cs | kenar (yönsüz, standart) | 81894 | — | — | PyG 2.8.1 docstring (yönlü girdi sayısı); literatürde yönsüz sayı bu kaynakta yok |
| coauthor-cs | öznitelik | 6805 | 6805 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| coauthor-cs | sınıf | 15 | 15 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| coauthor-physics | düğüm | 34493 | 34493 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| coauthor-physics | kenar (PyG ham yönlü girdi) | 495924 | 495924 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| coauthor-physics | kenar (yönsüz, standart) | 247962 | — | — | PyG 2.8.1 docstring (yönlü girdi sayısı); literatürde yönsüz sayı bu kaynakta yok |
| coauthor-physics | öznitelik | 8415 | 8415 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| coauthor-physics | sınıf | 5 | 5 | uyumlu | PyG 2.8.1 docstring (yönlü girdi sayısı) |
| wikics | düğüm | 11701 | 11701 | uyumlu | Mernyei & Cangea 2020 / PyG docstring (216123 = kaynak bağlantı sayısı; yön tanımı belirsiz) |
| wikics | kenar (ham girdi) | 431726 | — | — | Mernyei & Cangea 2020 / PyG docstring (216123 = kaynak bağlantı sayısı; yön tanımı belirsiz); lit=216123 (tanım belirsiz) |
| wikics | kenar (yönsüz, standart) | 215603 | — | — | Mernyei & Cangea 2020 / PyG docstring (216123 = kaynak bağlantı sayısı; yön tanımı belirsiz); lit=216123 (tanım belirsiz) |
| wikics | öznitelik | 300 | 300 | uyumlu | Mernyei & Cangea 2020 / PyG docstring (216123 = kaynak bağlantı sayısı; yön tanımı belirsiz) |
| wikics | sınıf | 10 | 10 | uyumlu | Mernyei & Cangea 2020 / PyG docstring (216123 = kaynak bağlantı sayısı; yön tanımı belirsiz) |
| chameleon-orig | düğüm | 2277 | 2277 | uyumlu | Platonov vd. 2023 Tablo 1 (düğüm) |
| chameleon-orig | kenar (yönsüz, standart) | 31371 | — | — | Platonov vd. 2023 Tablo 1 (düğüm) |
| chameleon-orig | öznitelik | 2325 | — | — | Platonov vd. 2023 Tablo 1 (düğüm) |
| chameleon-orig | sınıf | 5 | 5 | uyumlu | Platonov vd. 2023 Tablo 1 (düğüm) |
| squirrel-orig | düğüm | 5201 | 5201 | uyumlu | Platonov vd. 2023 Tablo 1 (düğüm) |
| squirrel-orig | kenar (yönsüz, standart) | 198353 | — | — | Platonov vd. 2023 Tablo 1 (düğüm) |
| squirrel-orig | öznitelik | 2089 | — | — | Platonov vd. 2023 Tablo 1 (düğüm) |
| squirrel-orig | sınıf | 5 | 5 | uyumlu | Platonov vd. 2023 Tablo 1 (düğüm) |

## Belirsizlikler
- Planetoid varsayılan şema `random20` (10 seed, 20/sınıf+500+1000); `public` (tek split) ve `strat602020` de kayıtlı. Alan protokolü public split'i esas alır; public↔random sonuçları karıştırılmaz. Etiket oranı graf aileleri arasında farklı (Platonov %50, Geom-GCN %48/%32/%20 dosyaları, Shchur/Amazon-Coauthor %60/%20/%20, Planetoid ~%5) → GNN–MLP farkı analizi için karıştırıcı; K3/K4'te açıkça ele alınmalı.
- WebKB/Actor ham hali yönlü; standart sürüm yönsüzleştirildi (literatürdeki yönsüz kenar sayıları — ör. Pei vd. 2020 tablosu — bu kaynakta doğrulanmadığı için karşılaştırma PyG docstring'indeki yönlü girdi sayısıyla yapıldı).
- WikiCS kenar sayısı (216123) kaynakta yön tanımı belirtilmeden verilir; ölçülen ham ve yönsüz sayılar ayrı raporlandı.
- chameleon/squirrel filtered: makalede kenar sayısı bu çalışmada doğrulanmadı; split oranı Geom-GCN dosyalarından türetilmiştir (yüzdeler ölçülen sayılardan okunmalı).
- Lisans satırlarında 'doğrulanmalı/belirsiz' yazanlar GitHub beyanından öteye doğrulanmadı.

