# H02-ablasyon (F5, betimsel — karara girmez)

**Ebeveynden (H02, φ = [X ‖ D⁻¹A·X]) farkı (tek cümle):** (i) normalizasyon kaldırılır, φ = [X ‖ A·X]; (ii) ego bloğu kaldırılır, φ = D⁻¹A·X
(kart `hipotezler/H02.md` "Ablasyon planı": ÖLDÜR sonrası yalnız (i)–(ii)).

- `ablasyon.py`: H02 `cpm_phi` akışı birebir, yalnız Gs haritası değişir; H02 betiği değiştirilmez (içe aktarılır).
  `--duman`: φ = ego_ort H02 ile, φ = AX rakip `cpm` ile bit-bit aynı (GEÇTİ).
- `permutasyon_testi.py`: §8-1/§8-2 (ablasyon (i) |ρ| ≥ 0.80 çıktığı için) → `sonuclar/permutasyon_H02abl.json` (GEÇTİ).
- Özet: `varyantlar/_analiz/h02_ablasyon_tahlil.py` → `sonuclar/ablasyon_H02.json` (karar.py `analiz()` çekirdeği; karar/Holm yok).

```
$env:PYTHONIOENCODING='utf-8'; $env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'
env\.venv\Scripts\python.exe varyantlar\H02-ablasyon\ablasyon.py --duman
env\.venv\Scripts\python.exe varyantlar\H02-ablasyon\ablasyon.py --is 3            # sonuclar/ongorucu_H02abl.csv
env\.venv\Scripts\python.exe varyantlar\H02-ablasyon\permutasyon_testi.py
env\.venv\Scripts\python.exe varyantlar\_analiz\h02_ablasyon_tahlil.py
```
