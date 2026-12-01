# H02-ego-ayrik-cpm

**Ebeveynden farkı (tek cümle):** CPM'nin graf-farkında öznitelik haritası `A·X` yerine `[X ‖ D⁻¹A·X]` (SAGE girdisi);
geri kalan akış (NNGP-KR, 500-düğüm sınıf-dengeli alt örnek, 100 tekrar, iç 60/40, seed `1000·(s+1)`, yalnız train
etiketi, çıktı `100·(acc_φ − acc_X)`) H01 ile aynı.

- Kart: `hipotezler/H02.md`; bağlayıcı analiz `hipotezler/ANALIZ-PLANI.md`.
- `hesapla.py`, `scripts/homofili_olculer.py`'yi içe aktarır (`_rds`, `_arccos_kernel`, `adj_scipy`, `load_graph`);
  `cpm()`'nin KR dalını kopyalar, yalnız `Gs` satırını değiştirir. Sadakat denetimi (`--duman`): `phi='AX'` ile kopya,
  rakip `cpm()` ile bit-bit aynı; `acc_X` rakibin `h_kr_acc_ham`'ı ile aynı.
- Birincil koşum `--split-kumesi 10` ile yapıldı: CSV'de 10 split satırı (§7-d), `split=ort` = S_g ortalaması.

Koşum (workspace kökü, PowerShell; BLAS iş parçacığı 2 sabit, bkz. H01 README):

```
$env:PYTHONIOENCODING='utf-8'; $env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'
env\.venv\Scripts\python.exe varyantlar\H02-ego-ayrik-cpm\hesapla.py --duman
python <SK>\kosum.py --kok . --varyant H02-ego-ayrik-cpm --seed 0 --hipotez H02 --asama 3 --zaman-siniri-dk 60 -- env\.venv\Scripts\python.exe varyantlar/H02-ego-ayrik-cpm/hesapla.py --is 4 --split-kumesi 10 --ozet-json {RUN_DIR}/<özet>.json
env\.venv\Scripts\python.exe varyantlar\H02-ego-ayrik-cpm\hesapla.py --permutasyon-testi
env\.venv\Scripts\python.exe varyantlar\_analiz\karar.py --kart H02 --ongorucu sonuclar\ongorucu_H02.csv --olcu H02_dkr --butunluk sonuclar\permutasyon_H02.json --ebeveyn train:h_kr --ek-olcu H02_acc_phi,H02_acc_x
```
