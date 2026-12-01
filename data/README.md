# data/

19 grafın veri manifesti, özet özellikleri ve bölünme (split) tanımları.

| Dosya / Klasör | İçerik |
|---|---|
| `data_manifest.md`, `data_manifest.json` | İndirme komutları, ham dosya SHA-256 değerleri, split sayıları ve sayısal sızıntı denetimi. |
| `graflar.json` | 19 grafın düğüm, kenar, sınıf, derece ve öznitelik istatistikleri. |
| `splits/` | Planetoid ve standart grafların tohumlu bölünme JSON dosyaları. |

Ham ve işlenmiş PyG veri dosyaları (`data/pyg/`) yeniden dağıtılmaz; `scripts/veri_indir.py` ile resmî kaynaklardan otomatik indirilir.

