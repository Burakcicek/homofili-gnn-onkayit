# araclar/

Deney yürütme, kuyruk yönetimi ve ön-kayıt doğrulama araçları:

| Dosya | Açıklama |
|---|---|
| `kilidi_dogrula.py` | `hipotezler/KILIT.md` içindeki tüm SHA-256 mühürlerini doğrular (`python araclar/kilidi_dogrula.py`). |
| `kosum.py` | Tek koşumu sarmalar; `.done` damgası, kalp atışı ve canlı erken durdurma üretir. |
| `kuyruk.py` | Çok aşamalı deney kuyruklarını (`kuyruk/*.jsonl`) yönetir (`ekle`, `kos --kademeli`, `izle`, `liste`). |
| `beklenti_kontrol.py` | Her aşama sonunda ön-kayıtlı `.beklenti.json` kurallarını otomatik denetler. |
| `replikasyon_kapisi.py` | Taban model sonuçlarını literatür çıpasına karşı YEŞİL/SARI/KIRMIZI olarak değerlendirir. |
| `leaderboard.py` | Damgalı koşumlardan sıralama tablosu (`sonuclar/leaderboard.{csv,md}`) üretir. |
| `ortam_raporu.py` | Donanım, Python, PyTorch ve CUDA ortam raporunu oluşturur. |

