# H01-cpm-surekli

**Ebeveynden farkı (tek cümle):** train-modu CPM-KR'ın Welch-t p-skoru yerine aynı 100 alt-örneklemin ortalama
doğruluk farkı `100·(h_kr_acc_graf − h_kr_acc_ham)` (puan) kullanılır.

- Kart: `hipotezler/H01.md`; bağlayıcı analiz `hipotezler/ANALIZ-PLANI.md`.
- Girdi yalnız `sonuclar/olculer_train.csv` (K3 rakip, train modu; sha256 `hipotezler/KILIT.md` §A).
- Graf düzeyi = S_g ortalaması (roman-empire, minesweeper 10 split; diğerleri 5); 10 split satırları §7-d için.

Koşum (workspace kökü, PowerShell):

```
$env:PYTHONIOENCODING='utf-8'; $env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'
env\.venv\Scripts\python.exe varyantlar\H01-cpm-surekli\donustur.py                       # sonuclar/ongorucu_H01.csv
env\.venv\Scripts\python.exe varyantlar\H01-cpm-surekli\donustur.py --permutasyon-testi   # sonuclar/permutasyon_H01.json
env\.venv\Scripts\python.exe varyantlar\_analiz\karar.py --kart H01 --ongorucu sonuclar\ongorucu_H01.csv --olcu H01_dkr --butunluk sonuclar\permutasyon_H01.json --ebeveyn train:h_kr
```

BLAS iş parçacığı 2'de sabit: CPM-KR'da `pinv(KX)` koşullanması nedeniyle roman-empire `h_kr_acc_ham` iş parçacığı
sayısına duyarlı (1/2/4 iş parçacığı: 0.44732 / 0.44813 / 0.44742); K3 CSV'si 2 iş parçacığıyla eşleşiyor.
