# scripts/

Deneyin çekirdek Python betikleri:

| Dosya | Açıklama |
|---|---|
| `veri_indir.py` | 19 grafı PyG ve resmî ham kaynaklardan indirir, sızıntı denetimini çalıştırır ve `data/data_manifest.{json,md}` üretir. |
| `veri_yukle.py` | Graf standartlaştırma (öz-döngü temizleme, yönsüzleştirme) ve bölünme yükleyici. |
| `test_veri_yukle.py` | `veri_yukle.py` için birim testleri (GPU gerektirmez). |
| `rakip_model.py` | Platonov vd. (ICLR 2023) `ResNet`, `GCN`, `SAGE`, `GAT` mimarilerinin PyG portu. |
| `rakip_kos.py` | Tek `(graf, model, bölünme)` koşumunu yürüten eğitim sarmalayıcısı (`metrics.json` çıktılı). |
| `homofili_olculer.py` | 10 mevcut homofili ölçüsünü hem tam etiketlerle hem yalnızca eğitim etiketleriyle hesaplar. |
| `olcu_replikasyon.py` | Yayımlanmış literatür homofili değerlerine karşı ölçü replikasyon kapısını çalıştırır. |
| `hata_analizi.py` | K3.5 hedef tablosu (`delta_graf.csv`, `delta_split.csv`) ve rakip ölçü korelasyon analizini üretir. |
| `kuyruk_k3_yaz.py` | K3 taban model koşum kuyruğu satırlarını üretir. |

