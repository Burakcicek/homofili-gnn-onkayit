# runs/

Tüm 469 damgalı deney koşumunun hafif kayıtları (`config.json`, `metrics.json`, `run_info.json`, `progress.json`, `stdout.log`, `.done`).

| Öğe | İçerik |
|---|---|
| `kosum_kayitlari.zip` | 469 koşum klasörünün tamamı (GitHub web arayüzünden tek seferde yüklenebilmesi için arşivlenmiştir; büyük `.npz` tahminleri ve ağırlıklar hariçtir). |
| `kuyruklar/` | Kuyruk başlatma ve bitiş damgaları (`.KUYRUK.done`, `.baslat.json`). |
| `BILDIRIM.log` | Tüm koşum olaylarının kronolojik bildirim kaydı. |

Arşivi açmak için depo kökünden:

```powershell
Expand-Archive runs/kosum_kayitlari.zip -DestinationPath runs
```
