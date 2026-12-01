# H05-planetoid-602020

**Ebeveynden farkı (tek cümle):** Planetoid (cora, citeseer, pubmed) split şeması `random20` (20/sınıf + 500 val + 1000 test)
yerine `strat602020` (sınıf-tabakalı %60/%20/%20, seed 0–4) — model, katman kuralı, 1000 adım, lr, seed ve val-seçimi aynı.

- Kart: `hipotezler/H05.md` (F4 protokol kartı; şef onayı 2026-10-19, kullanıcı adına). Bağlayıcı: `hipotezler/ANALIZ-PLANI.md` §9.
- Ebeveyn koşumları: kuyruk `k3-baseline-v4`, aynı (graf, model, split) — her kuyruk satırında `--ebeveyn`.
- `kos.py`: `veri_yukle.REGISTRY[g]["default_scheme"]` süreç içi override → `scripts/rakip_kos.main()` aynen (rakip kodu
  değişmez). Koşum öncesi kesişim denetimi (0), metrics.json'a `sema`, `n_train/n_val/n_test`; test anahtarları
  metrics.json'dan `test_kilitli.json`'a taşınır (K4'te test yok).
- `kuyruk_yaz.py`: `kuyruk/h05-planetoid.jsonl` (51 satır: aşama 1 duman 3 × 50 adım, aşama 2 ön-uçuş 3, aşama 3 tam 45);
  beklenti `kuyruk/h05-planetoid.beklenti.json` satırlardan önce yazıldı (kart aralıkları birebir + tahlil ön-kaydı).
- `olcu.py`: aynı override ile rakip `homofili_olculer.hesapla(g, "train", s, 100)` → `sonuclar/olculer_train_H05.csv`;
  §7-g için F3 öngörücüleri (H01/H03 dönüşümleri, H02 `gorev`, H04 `tek`) → `sonuclar/ongorucu_F3_H05.csv`.
- Tahlil: `varyantlar/_analiz/h05_tahlil.py` → `sonuclar/delta_graf_H05.csv`, `delta_split_H05.csv`, `h05_sonuc.json`.
  (Bu klasör F4 protokol kartıdır, öngörücü değildir; §8-2 dizgi denetimi F3 öngörücü betikleri içindir.)

Koşum (workspace kökü, PowerShell):

```
$env:PYTHONIOENCODING='utf-8'
$py = "env\.venv\Scripts\python.exe"; $SK = "..\..\.claude\skills\konudan-makale\scripts"
& $py varyantlar\H05-planetoid-602020\kuyruk_yaz.py
& $py $SK\kuyruk.py --kok . kos h05-planetoid --kademeli --paralel 1      # şef / arka plan
& $py $SK\kuyruk.py --kok . bekle h05-planetoid
& $py $SK\beklenti_kontrol.py --kok . --kuyruk h05-planetoid --asama 3   # son aşama kapısı elle
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'
& $py varyantlar\H05-planetoid-602020\olcu.py --is 3
& $py varyantlar\_analiz\h05_tahlil.py
```
