# H03-kalan-pay

**Ebeveynden farkı (tek cümle):** train-modu h_adj, split başına öznitelik kalan payı `(1 − â_norm)` ile çarpılır;
`â = h_kr_acc_ham`, `â_norm = clip((â − 1/C)/(1 − 1/C), 0, 1)`; serbest parametre yok.

- Kart: `hipotezler/H03.md`; bağlayıcı analiz `hipotezler/ANALIZ-PLANI.md`.
- Girdi: `sonuclar/olculer_train.csv` (h_adj, h_kr_acc_ham) + C (`veri_yukle.load_graph`, int(y.max())+1).
- h_adj NaN (pubmed 3/5 split) → H03_s NaN; graf düzeyi S_g üzerinden NaN-dışı ortalama. Çıktı ölçüleri: `H03`, `H03_kalan_pay`.

Koşum (workspace kökü, PowerShell):

```
$env:PYTHONIOENCODING='utf-8'; $env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'
env\.venv\Scripts\python.exe varyantlar\H03-kalan-pay\donustur.py                       # sonuclar/ongorucu_H03.csv
env\.venv\Scripts\python.exe varyantlar\H03-kalan-pay\donustur.py --permutasyon-testi   # sonuclar/permutasyon_H03.json
env\.venv\Scripts\python.exe varyantlar\_analiz\karar.py --kart H03 --ongorucu sonuclar\ongorucu_H03.csv --olcu H03 --butunluk sonuclar\permutasyon_H03.json --ebeveyn train:h_adj --ek-olcu H03_kalan_pay
```
