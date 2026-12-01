# hipotezler/

Koşumlardan önce kilitlenmiş analiz planı, hipotez kartları ve SHA-256 mühür zinciri. Tüm dosyalar bayt düzeyinde korunur; bütünlük `python araclar/kilidi_dogrula.py` ile doğrulanır.

| Dosya | İçerik |
|---|---|
| `ANALIZ-PLANI.md` | Bağlayıcı istatistiksel analiz planı (hedef $\Delta^{*}$, Williams $T_2$, graf-bootstrap, Holm $m=4$, durma ve sızıntı kuralları). |
| `KILIT.md` | Yalnız ekleme yapılan SHA-256 mühür defteri (§A, §A2, §A3, §B, §B2, §C, §D). |
| `H01.md`–`H04.md` | Aile-D (doğrulayıcı, ön-kayıtlı) hipotez kartları. |
| `H05.md` | Aile-P protokol duyarlılığı kartı (Planetoid `%60/20/20` bölünme deneyi). |
| `H06.md` | Ertelenen GCN katman seçimi kartı (bütçe dışı). |
| `ONCELIK.md`, `SIRALAMA.md` | Kart öncelik sırası ve kapanan kart özetleri. |
| `_kilit_kopru/` | H04–H06 için §A $\leftrightarrow$ §A2 yer tutucu bayt arşivi. |

