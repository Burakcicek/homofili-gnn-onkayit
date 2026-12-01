# H04-cogunluk-homofili

**Ebeveynden farkı (tek cümle):** train-modu h_node'un yerel homofili değerleri h_v graf düzeyine ortalama yerine
eşik-üstü oranla indirgenir: `H04_s = |{v : h_v > 0.5}| / |{v : d_train(v) ≥ 1}|` (altgraf, h_v ve izole kuralı ebeveynle aynı).

- Kart: `hipotezler/H04.md`; bağlayıcı analiz `hipotezler/ANALIZ-PLANI.md`.
- Girdi: `veri_yukle.load_graph` (rakip `homofili_olculer` üzerinden) + yalnız `train_mask[:, s]` etiketleri; S_g split'leri (105 graf-split).
- Sadakat: ebeveyn h_node aynı betikte yeniden hesaplanır (`H04_ebeveyn_h_node`), K3 `olculer_train.csv` ile 105/105 hücrede |fark| ≤ 5e-7.

Koşum (workspace kökü, PowerShell):

```
$env:PYTHONIOENCODING='utf-8'; $env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'
env\.venv\Scripts\python.exe varyantlar\H04-cogunluk-homofili\hesapla.py                       # sonuclar/ongorucu_H04.csv
env\.venv\Scripts\python.exe varyantlar\H04-cogunluk-homofili\hesapla.py --permutasyon-testi   # sonuclar/permutasyon_H04.json
env\.venv\Scripts\python.exe varyantlar\_analiz\karar.py --kart H04 --ongorucu sonuclar\ongorucu_H04.csv --olcu H04 --butunluk sonuclar\permutasyon_H04.json --ebeveyn train:h_node --ek-olcu H04_n_dugum,H04_hv_var,H04_ebeveyn_h_node
```
