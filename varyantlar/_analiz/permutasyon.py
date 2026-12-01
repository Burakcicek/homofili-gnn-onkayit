#!/usr/bin/env python
r"""permutasyon.py — ANALIZ-PLANI §8-1 permütasyon testi ve §8-2 kod denetimi yardımcıları (kartlardan bağımsız).

Bu modül, split dışı maskelerin (val/test) OKUNDUĞU TEK yerdir; yalnız etiketleri karıştırmak için.
Kipler (split 0, seed 20261019):
  yok         etiketler değişmez (referans)
  valtest     val ∪ test düğümlerinin etiketleri kendi aralarında permüte  -> öngörücü BİT-BİT AYNI olmalı
  train_disi  train dışındaki BÜTÜN düğümlerin etiketleri permüte (ek, daha katı) -> BİT-BİT AYNI olmalı
  train       yalnız train düğümlerinin etiketleri permüte                  -> öngörücü DEĞİŞMELİ
Rakip kodu (scripts/homofili_olculer.py, veri_yukle.py) değiştirilmez; yükleyici yalnız süreç içinde sarılır
(önbellekteki veri nesnesine dokunulmaz, kopyası döndürülür).
BLAS iş parçacığı sayısı sabit tutulmalı (KR'de pinv koşullu; bkz. README): çağıran OMP/MKL/OPENBLAS_NUM_THREADS=2.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

SEED = 20261019
KIPLER = ("yok", "valtest", "train_disi", "train")


def yukleyici(orijinal, kip: str):
    """load_graph ile aynı imzalı sarmalayıcı: kip'e göre etiketleri karıştırılmış KOPYA döndürür."""
    assert kip in KIPLER

    def lg(name, split_idx, scheme=None):
        data, tr, va, te, met = orijinal(name, split_idx, scheme)
        if kip == "yok":
            return data, tr, va, te, met
        sec = {"valtest": va | te, "train_disi": ~tr, "train": tr}[kip]
        idx = torch.nonzero(sec).view(-1)
        rng = np.random.default_rng(SEED)
        perm = torch.from_numpy(rng.permutation(idx.numel()))
        y2 = data.y.clone()
        y2[idx] = data.y[idx][perm]
        d2 = data.clone()
        d2.y = y2
        lg.son_degisen = int((y2 != data.y).sum())
        lg.son_kume = int(idx.numel())
        return d2, tr, va, te, met

    lg.son_degisen, lg.son_kume = None, None
    return lg


def _yasak():
    # Desenler parçalı yazılır ki bu dosya kendi denetiminde eşleşmesin.
    return [r"runs[/\\]", "metrics" + r"\.json", "preds" + r"\.npz", "delta" + r"_\w*\.csv", "test" + "_mask",
            "val" + "_mask", "hata" + "-analizi", "d_best" + "_"]


def kod_denetimi(dosyalar: list[Path]) -> dict:
    """§8-2: varyant betiklerinde yasak dizgi var mı (val/test maskesi dizgisi dahil; bu modül hariç tutulmaz)."""
    bul = []
    for p in dosyalar:
        for i, satir in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            for d in _yasak():
                if re.search(d, satir):
                    bul.append(f"{p.name}:{i}: /{d}/ {satir.strip()[:120]}")
    return {"dosyalar": [str(p) for p in dosyalar], "desenler": _yasak(), "eslesme": bul, "kod_denetimi_ok": not bul}


def sonuc_degerlendir(kayit: dict) -> dict:
    """kayit[graf][kip] = float. valtest/train_disi bit-bit aynı, train farklı olmalı."""
    ozet, ok = {}, True
    for g, k in kayit.items():
        ref = k["yok"]
        vt = k["valtest"] == ref and repr(k["valtest"]) == repr(ref)
        td = k["train_disi"] == ref and repr(k["train_disi"]) == repr(ref)
        tr = not (k["train"] == ref)
        ozet[g] = dict(ref=repr(ref), valtest=repr(k["valtest"]), train_disi=repr(k["train_disi"]), train=repr(k["train"]),
                       valtest_bitbit_ayni=vt, train_disi_bitbit_ayni=td, train_degisti=tr)
        ok &= vt and td and tr
    return {"graflar": ozet, "permutasyon_ok": bool(ok)}
