# Ortam Kurulumu — 7.6 Homofili

Hedef: **A — bu makine, GPU** (Windows 10 Pro, i7-10750H, 15.8 GB RAM, GTX 1650 Ti 4 GB,
sürücü 512.89 / CUDA 11.6). Ölçüm: `env/ortam-yerel.md` (rc=0).

## Kopyala-çalıştır (PowerShell, proje kökünden)
```powershell
$env:PYTHONIOENCODING = 'utf-8'
$ws = 'deney_workspace\7-6-homofili'
uv venv --python 3.12 "$ws\env\.venv"
$py = "$ws\env\.venv\Scripts\python.exe"
uv pip install --python $py torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
uv pip install --python $py torch_geometric networkx scikit-learn scipy pandas numpy psutil matplotlib statsmodels pyyaml tqdm
uv pip freeze --python $py > "$ws\env\requirements.lock"
```

Not: cu118 seçildi çünkü sürücü 512.89 (CUDA 11.6) daha yeni CUDA tekerlekleri için yetersiz;
CUDA 11.x minor-version uyumluluğuyla cu118 çalışıyor. Turing TU117'de tensor core yok → AMP/fp16 kullanılmaz.

## Doğrulama (2026-10-14)
```
torch 2.7.1+cu118 cuda True pyg 2.8.1 sklearn 1.9.1 nx 3.6.1
```
Tam sürüm listesi: `env/requirements.lock`.

## Windows notları
- Uzun yol desteği açık (`LongPathsEnabled=1`, `git config core.longpaths true`).
- Yollar boşluk ve Türkçe karakter içerir → her zaman tırnakla.
- Veri önbelleği: `data/` (PyG kökü), kişisel önbelleğe karışmaz.
