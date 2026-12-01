#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
konu_sec.py — Konu kataloğunu (konu-katalogu.json) listeler, filtreler ve seçilen konu
için deney workspace'inin çekirdeğini (konu.md + konu.json) üretir.

Kullanım:
  python konu_sec.py list                       # tüm kategoriler + konu kodları
  python konu_sec.py list --kategori ts         # tek kategori
  python konu_sec.py list --zorluk 1 --gpu-yok  # filtre: kolay + GPU'suz koşabilenler
  python konu_sec.py show 5.1                   # konu kartını yazdır
  python konu_sec.py init 5.1 --kok deney_workspace   # workspace iskeleti + konu.md/konu.json
  python konu_sec.py init 5.1 --kok deney_workspace --slug etth1-patchtst

Katalog yolu varsayılan: bu dosyanın yanındaki ../references/konu-katalogu.json
"""
import argparse
import json
import re
import sys
import unicodedata
from datetime import date
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
KATALOG = HERE.parent / "references" / "konu-katalogu.json"

ALT_KLASORLER = [
    "env", "data", "rakip", "runs", "varyantlar", "hipotezler",
    "sonuclar", "scripts", "gunluk", "notlar",
]

GPU_YOK_IPUCU = re.compile(r"CPU|GPU’?suz|GPU'suz|eğitim yok|API ile", re.I)


def yukle(yol: Path):
    with open(yol, encoding="utf-8") as f:
        d = json.load(f)
    kats = d.get("categories", [])
    bonus = d.get("bonus", [])
    return kats, bonus


def tum_konular(kats, bonus):
    for k in kats:
        for t in k.get("topics", []):
            yield k, t
    if bonus:
        sahte = {"id": "bonus", "no": "B", "name": "Bonus havuzu", "topics": bonus}
        for t in bonus:
            yield sahte, t


def slugify(s: str, maxlen=48) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("ı", "i").replace("İ", "I")
    s = re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-").lower()
    return s[:maxlen].rstrip("-")


def bul(kats, bonus, kod: str):
    kod = kod.strip().lower()
    for k, t in tum_konular(kats, bonus):
        if str(t.get("code", "")).lower() == kod or str(t.get("id", "")).lower() == kod:
            return k, t
    return None, None


def cmd_list(a, kats, bonus):
    for k, t in tum_konular(kats, bonus):
        if a.kategori and k.get("id") != a.kategori:
            continue
        if a.zorluk and int(t.get("difficulty", 0)) != a.zorluk:
            continue
        if a.gpu_yok and not GPU_YOK_IPUCU.search(t.get("gpu", "")):
            continue
        print(f"[{k.get('no','?'):>3}] {t.get('code','?'):>5}  z{t.get('difficulty','?')}  "
              f"{t.get('orchFit','?'):<11} {t.get('title','')[:90]}")
    return 0


def kart_md(k, t) -> str:
    ds, bl = t.get("dataset", {}), t.get("baseline", {})
    strat = "\n".join(f"{i+1}. {s}" for i, s in enumerate(t.get("strategy", [])))
    return f"""# Konu Kartı — {t.get('code')} · {t.get('title')}

*Kaynak: konu-katalogu.json (yz5), oluşturulma: {date.today().isoformat()}*

| Alan | Değer |
|---|---|
| Kategori | {k.get('no')} — {k.get('name')} |
| Konu kodu / id | {t.get('code')} / {t.get('id')} |
| İngilizce başlık | {t.get('titleEn','—')} |
| Zorluk | {t.get('difficulty')} · orkestra uyumu: {t.get('orchFit')} |
| Süre tahmini | {t.get('duration')} |
| Yayın hedefi | {t.get('publishTarget')} |

## Veri seti
- **Ad:** {ds.get('name')}
- **Detay:** {ds.get('detail')}
- **URL:** {ds.get('url')}

## Rakip (otoriter yöntem / baseline)
- **Ad:** {bl.get('name')}
- **Kod / protokol:** {bl.get('code')}
- **Literatürdeki sonuç (replikasyon çıpası):** {bl.get('result')}

## Hedef ve metrik
- **Hedef:** {t.get('target')}
- **Ana metrik:** {t.get('metric')}

## Katalogdaki iyileştirme stratejisi (manipülasyon adayları — ön-kayıt için ham liste)
{strat}

## Donanım / sistem
- **GPU:** {t.get('gpu')}
- **Sistem:** {t.get('system')}

## Kullanıcı notları / kısıtlar (elle doldur)
- Hesaplama hedefi (yerel / ssh / colab):
- Zaman bütçesi (saat) ve tur sayısı üst sınırı:
- Kapsam dışı bırakılanlar:
"""


def cmd_show(a, kats, bonus):
    k, t = bul(kats, bonus, a.kod)
    if not t:
        print(f"HATA: '{a.kod}' katalogda yok.", file=sys.stderr)
        return 2
    print(kart_md(k, t))
    return 0


def cmd_init(a, kats, bonus):
    k, t = bul(kats, bonus, a.kod)
    if not t:
        print(f"HATA: '{a.kod}' katalogda yok.", file=sys.stderr)
        return 2
    slug = a.slug or slugify(t.get("titleEn") or t.get("title"))
    ad = f"{str(t.get('code')).replace('.', '-')}-{slug}"
    kok = Path(a.kok).resolve() / ad
    if kok.exists() and any(kok.iterdir()) and not a.zorla:
        print(f"HATA: {kok} zaten var ve boş değil (--zorla ile üzerine yaz).", file=sys.stderr)
        return 3
    for alt in ALT_KLASORLER:
        (kok / alt).mkdir(parents=True, exist_ok=True)
    (kok / "konu.md").write_text(kart_md(k, t), encoding="utf-8")
    (kok / "konu.json").write_text(
        json.dumps({"kategori": {kk: k[kk] for kk in ("id", "no", "name") if kk in k}, "konu": t},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (kok / ".gitignore").write_text("data/\nruns/*/ckpt/\nrakip/**/__pycache__/\n*.pt\n*.pth\n*.ckpt\n",
                                    encoding="utf-8")
    (kok / "runs" / "README.md").write_text(
        "Her koşum `runs/<run_id>/` altında: config.json, metrics.json, stdout.log, .done damgası.\n"
        "Koşumları `scripts/kosum.py` sarmalayıcısıyla başlat; damgasız koşum bitmiş sayılmaz.\n",
        encoding="utf-8")
    print(f"OK workspace: {kok}")
    print(f"   konu.md, konu.json yazıldı; alt klasörler: {', '.join(ALT_KLASORLER)}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--katalog", default=str(KATALOG))
    sp = p.add_subparsers(dest="cmd", required=True)
    l = sp.add_parser("list"); l.add_argument("--kategori"); l.add_argument("--zorluk", type=int)
    l.add_argument("--gpu-yok", action="store_true")
    s = sp.add_parser("show"); s.add_argument("kod")
    i = sp.add_parser("init"); i.add_argument("kod"); i.add_argument("--kok", default="deney_workspace")
    i.add_argument("--slug"); i.add_argument("--zorla", action="store_true")
    a = p.parse_args()
    kats, bonus = yukle(Path(a.katalog))
    return {"list": cmd_list, "show": cmd_show, "init": cmd_init}[a.cmd](a, kats, bonus)


if __name__ == "__main__":
    sys.exit(main())
