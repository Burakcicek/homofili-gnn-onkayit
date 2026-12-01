#!/usr/bin/env python
r"""H05 — Planetoid split şeması random20 -> strat602020 (kart hipotezler/H05.md, F4 protokol kartı).

Ebeveynden (K3 baseline, kuyruk k3-baseline-v4) TEK fark: cora/citeseer/pubmed için `veri_yukle.REGISTRY[g]
["default_scheme"]` süreç içinde "strat602020" yapılır (dosyadaki kayıt değişmez), sonra rakip eğitim akışı
`scripts/rakip_kos.main()` AYNEN çağrılır (model, katman kuralı, 1000 adım, lr, seed = manual_seed(split), en iyi val adımı).
Rakip kodu içe aktarılır, DEĞİŞTİRİLMEZ.

Ek (yalnız sarmalayıcı):
  * koşum öncesi sızıntı denetimi: train∩val, train∩test, val∩test = 0 (kart "Sızıntı denetimi"); değilse rc=2.
  * metrics.json'a `sema`, `n_train/n_val/n_test`, `kesisim` yazılır (ebeveynden gerçekten farklı mı: random20'de
    n_train = 20·C).
  * K4 kuralı (test yalnız K5): rakip_kos'un metrics.json'a yazdığı test_* anahtarları metrics.json'dan ÇIKARILIR ve
    `test_kilitli.json`'a taşınır (değer değişmez, yalnız yer). K5'te oradan okunur.

Kullanım (workspace kökünden; kuyruk satırı kuyruk.py ile yazılır):
  env\.venv\Scripts\python.exe varyantlar\H05-planetoid-602020\kos.py --graf cora --model gcn --split 0 \
      --katman secim --secim-kuyruk k3-baseline-v2 --asama 3 --out {RUN_DIR}/metrics.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = HERE.parents[1]
sys.path.insert(0, str(W / "scripts"))

import veri_yukle as V  # noqa: E402

PLANETOID = ("cora", "citeseer", "pubmed")
SEMA = "strat602020"


def override():
    for g in PLANETOID:
        assert SEMA in V.REGISTRY[g]["schemes"], f"{g}: {SEMA} şeması kayıtlı değil"
        V.REGISTRY[g]["default_scheme"] = SEMA


def arg(ad: str, argv: list[str]) -> str:
    i = argv.index(ad)
    return argv[i + 1]


def main():
    argv = sys.argv[1:]
    graf = V.canon(arg("--graf", argv))
    split = int(arg("--split", argv))
    if graf not in PLANETOID:
        sys.exit(f"HATA: H05 yalnız Planetoid içindir; verilen graf {graf}")
    override()
    # sızıntı denetimi (aynı yükleyiciyle, koşumdan önce)
    _, tr, va, te, _ = V.load_graph(graf, split)
    kes = dict(train_val=int((tr & va).sum()), train_test=int((tr & te).sum()), val_test=int((va & te).sum()))
    n = dict(n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()))
    print(f"[H05] graf={graf} split={split} sema={V.REGISTRY[graf]['default_scheme']} {n} kesisim={kes}", flush=True)
    if any(kes.values()):
        print("[H05] HATA: split kümeleri kesişiyor — koşum yapılmadı", flush=True)
        sys.exit(2)
    import rakip_kos as RK  # noqa: E402  (aynı veri_yukle modül nesnesi -> override geçerli)
    assert RK.load_graph is V.load_graph
    sys.argv = [str(W / "scripts" / "rakip_kos.py"), *argv]
    RK.main()
    out = Path(arg("--out", argv)).resolve()
    M = json.loads(out.read_text(encoding="utf-8"))
    test = {k: v for k, v in M.items() if k.startswith("test_") or "_test_" in k}
    for k in test:
        M.pop(k)
    tk = out.parent / "test_kilitli.json"
    T = json.loads(tk.read_text(encoding="utf-8")) if tk.exists() else {}
    T.update(test)
    RK.atomik_json(tk, T)
    M.update(sema=SEMA, kesisim=sum(kes.values()), **n)
    RK.atomik_json(out, M)
    info = out.parent / "run_info.json"
    if info.exists():
        I = json.loads(info.read_text(encoding="utf-8"))
        I.update(sema=SEMA, varyant_sarmalayici="varyantlar/H05-planetoid-602020/kos.py", **n)
        RK.atomik_json(info, I)
    print(f"[H05] metrics.json: test anahtarları test_kilitli.json'a taşındı ({sorted(test)})", flush=True)


if __name__ == "__main__":
    main()
