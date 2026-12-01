#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dashboard_guncelle.py — Orkestranın ilerlemesini deney_workspace/ ve makale_workspace/ altındaki
GERÇEK dosyalardan toplar ve proje kökündeki dashboard'un veri dosyasına yazar:
    dashboard/durum.js   (window.ORKESTRA_DURUM = {...}; dashboard.html file:// ile bunu okur)
    dashboard/durum.json (aynı veri, araçlar için)

Şef HER faz kapısında koşturur (dongu-pipeline.md / pipeline.md "Şef Günlüğü" adımı) ve kısa not bırakır:
    python dashboard_guncelle.py                              # tara + yaz
    python dashboard_guncelle.py not --ws 5-1-etth1 --faz K3 --tur YEŞİL "Replikasyon YEŞİL: 0.9346±0.002 (lit 0.927–0.935)"
    python dashboard_guncelle.py not --ws <makale-adi> --faz "Faz 4" "Yöntem+Bulgular yazıldı"
Notlar dashboard/notlar.jsonl'a eklenir (silinmez) ve tarama çıktısına birleştirilir.
kuyruk.py kos bitişinde bu betiği otomatik çağırır (best-effort).

Hiçbir sayı türetilmez/yorumlanmaz: yalnız damgalar, csv'ler ve md işaretleri okunur.
"""
import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
PROJE = HERE.parents[3]  # .gemini/skills/konudan-makale/scripts → proje kökü

K_FAZLAR = ["K0 Konu", "K1 Ortam", "K1.5 Çıpa", "K2 Veri", "K3 Rakip", "K3.5 Hata", "K4 Döngü", "K5 Karar", "K6 Devir"]
M_FAZLAR = ["Faz 1 Analiz", "Faz 2 Kanıt", "Faz 2.5 Tahlil", "Faz 3 Literatür", "Faz 4 Yazım", "Faz 4.2 Birikim",
            "Faz 4.5 Atıf", "Faz 5 Hakem", "Faz 5.5 Uzunluk", "Faz 6 Birleştirme"]


def simdi():
    return datetime.now().isoformat(timespec="seconds")


def oku(p: Path, default=""):
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return default


def oku_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def faz_durumlari(durum_md: str, fazlar):
    """orkestrasyon_durumu.md'deki '- [x] K3 …' / '- [ ] K4 … ← ŞU AN' satırlarından durum çıkar."""
    out = []
    aktif_bulundu = False
    for f in fazlar:
        anahtar = f.split()[0] + (" " + f.split()[1] if f.startswith("Faz") else "")
        pat = re.compile(r"-\s*\[( |x|X)\]\s*" + re.escape(anahtar) + r"(?![.\d])\b(.*)", re.M)
        m = pat.search(durum_md or "")
        if m:
            isaretli = m.group(1).lower() == "x"
            satir = m.group(2)
            aktif = ("ŞU AN" in satir.upper()) or ("←" in satir)
            st = "tamam" if isaretli else ("aktif" if aktif else "bekliyor")
        else:
            st = "bilinmiyor"
        if st == "aktif":
            aktif_bulundu = True
        out.append({"faz": f, "durum": st})
    if not aktif_bulundu:
        for o in out:
            if o["durum"] in ("bekliyor", "bilinmiyor"):
                o["durum"] = "aktif"; break
    return out


def acik_kosumlar(durum_md: str):
    """'## Açık koşumlar' tablosunu ham satırlar olarak al."""
    m = re.search(r"## Açık koşumlar(.*?)(\n## |\Z)", durum_md or "", re.S)
    if not m:
        return []
    satirlar = [s for s in m.group(1).splitlines() if s.strip().startswith("|") and "---" not in s]
    return [s.strip() for s in satirlar[1:]] if len(satirlar) > 1 else []


def deney_ws_tara(ws: Path):
    konu = oku_json(ws / "konu.json") or {}
    k = konu.get("konu", {})
    durum_md = oku(ws / "orkestrasyon_durumu.md")
    d = {"ad": ws.name, "tur": "deney", "yol": str(ws),
         "konu_kodu": k.get("code"), "baslik": k.get("title") or ws.name,
         "kategori": (konu.get("kategori") or {}).get("name"),
         "metrik": k.get("metric"), "hedef": k.get("target"),
         "fazlar": faz_durumlari(durum_md, K_FAZLAR),
         "acik_kosumlar": acik_kosumlar(durum_md),
         "siradaki": None, "kosumlar": {"bitti": 0, "basarili": 0, "basarisiz": 0, "kosuyor": 0, "toplam": 0},
         "varyantlar": [], "kuyruklar": [], "hipotezler": [], "replikasyon": None, "kapilar": [],
         "karar": None, "butce": None, "son_bildirimler": [], "guncelleme": None}
    m = re.search(r"## Sıradaki adım.*?\n\"?(.+?)\"?\n", durum_md, re.S)
    if m:
        d["siradaki"] = m.group(1).strip()[:200]
    # koşumlar
    runs = ws / "runs"
    grup = {}
    if runs.exists():
        for r in runs.iterdir():
            if not r.is_dir() or r.name == "kuyruklar":
                continue
            cfg = oku_json(r / "config.json") or {}
            done = oku_json(r / ".done")
            d["kosumlar"]["toplam"] += 1
            if done:
                d["kosumlar"]["bitti"] += 1
                if done.get("rc") == 0 and done.get("metrics_var"):
                    d["kosumlar"]["basarili"] += 1
                    mets = done.get("metrics") or {}
                    v = cfg.get("varyant", "?")
                    ana = None
                    for key, val in mets.items():
                        if key.startswith("val_") and isinstance(val, (int, float)):
                            ana = (key, float(val)); break
                    if ana is None:
                        for key, val in mets.items():
                            if isinstance(val, (int, float)) and "sure" not in key and key not in ("param_sayisi",):
                                ana = (key, float(val)); break
                    if ana:
                        g = grup.setdefault((v, ana[0]), {"metrik": ana[0], "degerler": [], "ebeveyn": cfg.get("ebeveyn"),
                                                          "hipotez": cfg.get("hipotez"), "son": None})
                        g["degerler"].append(ana[1])
                        g["son"] = max(g["son"] or "", done.get("bitis") or "")
                else:
                    d["kosumlar"]["basarisiz"] += 1
            elif (r / ".pid").exists():
                d["kosumlar"]["kosuyor"] += 1
    for (v, _mk), g in grup.items():
        vals = g["degerler"]
        d["varyantlar"].append({"ad": v, "metrik": g["metrik"], "n": len(vals), "ort": mean(vals),
                                "std": (stdev(vals) if len(vals) > 1 else 0.0), "min": min(vals), "max": max(vals),
                                "hipotez": g["hipotez"], "son": g["son"], "baseline": v == "baseline"})
    # kuyruklar
    kq = ws / "kuyruk"
    if kq.exists():
        for f in sorted(kq.glob("*.jsonl")):
            ad = f.stem
            n = sum(1 for l in f.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#"))
            done = oku_json(runs / "kuyruklar" / f"{ad}.KUYRUK.done")
            bas = oku_json(runs / "kuyruklar" / f"{ad}.baslat.json")
            if done:
                st = "durdu" if done.get("durduruldu_asama") is not None else ("bitti" if done.get("basarisiz", 0) == 0 else "bitti-hatali")
            elif bas:
                st = "kosuyor"
            else:
                st = "bekliyor"
            d["kuyruklar"].append({"ad": ad, "kosum": n, "durum": st,
                                   "basarili": (done or {}).get("basarili"), "sure_sn": (done or {}).get("sure_sn"),
                                   "durduruldu_asama": (done or {}).get("durduruldu_asama"),
                                   "baslangic": (bas or {}).get("baslangic"), "bitis": (done or {}).get("bitis")})
    # hipotezler
    hd = ws / "hipotezler"
    if hd.exists():
        for f in sorted(hd.glob("H*.md")):
            t = oku(f)
            baslik = (re.search(r"^#\s*(.+)$", t, re.M) or [None, f.stem])[1]
            karar = "acik"
            mk = re.search(r"Karar:\*?\*?\s*\**\s*(TUT|ÖLDÜR|İNCELE)", t)
            if mk:
                karar = {"TUT": "tut", "ÖLDÜR": "oldur", "İNCELE": "incele"}[mk.group(1)]
            d["hipotezler"].append({"id": f.stem, "baslik": str(baslik)[:90], "karar": karar,
                                    "mtime": datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="minutes")})
    # replikasyon / kapılar / karar
    rep = oku(ws / "sonuclar" / "replikasyon.md")
    if rep:
        mk = re.search(r"Replikasyon Kapısı — (YEŞİL|SARI[^\n]*|KIRMIZI|VERİ YOK)", rep)
        mv = re.search(r"\*\*([\d.,]+) ± ([\d.,eE-]+)\*\* \(n=(\d+)", rep)
        ml = re.search(r"Literatür değeri/aralığı \| ([\d.,]+) – ([\d.,]+)", rep)
        d["replikasyon"] = {"karar": mk.group(1).split()[0] if mk else "?",
                            "ort": float(mv.group(1)) if mv else None, "std": float(mv.group(2)) if mv else None,
                            "n": int(mv.group(3)) if mv else None,
                            "lit_alt": float(ml.group(1)) if ml else None, "lit_ust": float(ml.group(2)) if ml else None}
    for f in sorted((ws / "sonuclar").glob("beklenti-*.md")) if (ws / "sonuclar").exists() else []:
        t = oku(f)
        mk = re.search(r"→ \*\*([^*]+)\*\*", t)
        d["kapilar"].append({"dosya": f.name, "karar": (mk.group(1) if mk else "?").split(" —")[0],
                             "zaman": datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="minutes")})
    kar = oku(ws / "sonuclar" / "karar.md")
    if kar:
        mk = re.search(r"(GEÇTİ|ANLAŞILDI[- ]GEÇEMEDİ|TEKRARLANAMADI)", kar)
        d["karar"] = mk.group(1) if mk else "taslak"
    # bütçe (günlükten)
    g = oku(ws / "gunluk" / "deney-gunlugu.md")
    mb = re.search(r"Tur sayısı / üst sınır:\s*(\d+)\s*/\s*(\d+)", g)
    ms = re.search(r"Toplam GPU/CPU saati:\s*([\d.,]+)", g)
    if mb or ms:
        d["butce"] = {"tur": int(mb.group(1)) if mb else None, "tur_ust": int(mb.group(2)) if mb else None,
                      "saat": float(ms.group(1).replace(",", ".")) if ms else None}
    # bildirimler
    b = oku(runs / "BILDIRIM.log")
    d["son_bildirimler"] = [s[:220] for s in b.strip().splitlines()[-8:]] if b else []
    # güncelleme zamanı: en yeni dosya
    try:
        d["guncelleme"] = datetime.fromtimestamp(max(p.stat().st_mtime for p in ws.rglob("*") if p.is_file())).isoformat(timespec="minutes")
    except ValueError:
        pass
    return d


def makale_ws_tara(ws: Path):
    n = ws / "notes"
    durum_md = oku(n / "orkestrasyon_durumu.md")
    brief = oku(n / "brief.md")
    d = {"ad": ws.name, "tur": "makale", "yol": str(ws), "baslik": ws.name,
         "fazlar": faz_durumlari(durum_md, M_FAZLAR), "acik_kosumlar": acik_kosumlar(durum_md),
         "siradaki": None, "bolumler": [], "review_bloklayici": None, "uzunluk_rc": None,
         "main_tex": (ws / "paper" / "main.tex").exists(), "deney_ws": None, "sablon": None, "guncelleme": None}
    m = re.search(r"## Sıradaki adım.*?\n\"?(.+?)\"?\n", durum_md, re.S)
    if m:
        d["siradaki"] = m.group(1).strip()[:200]
    md = re.search(r"deney_workspace[\\/]([^\s\\/`\"']+)", brief)
    if md:
        d["deney_ws"] = md.group(1)
    ms = re.search(r"(IEEE|Springer|Elsevier)", brief)
    if ms:
        d["sablon"] = ms.group(1)
    sec = ws / "sections"
    if sec.exists():
        for f in sorted(sec.glob("*.tex")):
            t = re.sub(r"(?<!\\)%.*", "", oku(f))
            t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
            kelime = len(re.findall(r"[\wÇĞİÖŞÜçğıöşü'-]+", t))
            d["bolumler"].append({"dosya": f.name, "kelime": kelime})
    rv = oku(n / "review.md")
    if rv:
        d["review_bloklayici"] = len(re.findall(r"\[BLOKLAYICI\]", rv, flags=re.I))
    ur = oku(n / "uzunluk-raporu.md")
    mu = re.search(r"çıkış kodu \*\*(\d)\*\*", ur)
    if mu:
        d["uzunluk_rc"] = int(mu.group(1))
    try:
        d["guncelleme"] = datetime.fromtimestamp(max(p.stat().st_mtime for p in ws.rglob("*") if p.is_file())).isoformat(timespec="minutes")
    except ValueError:
        pass
    return d


def notlari_oku(proje: Path):
    p = proje / "dashboard" / "notlar.jsonl"
    out = []
    if p.exists():
        for l in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(l))
            except Exception:
                pass
    return out


def tara(proje: Path):
    dws = [deney_ws_tara(p) for p in sorted((proje / "deney_workspace").glob("*/")) if (p / "konu.md").exists() or (p / "runs").exists()]
    mws = [makale_ws_tara(p) for p in sorted((proje / "makale_workspace").glob("*/")) if (p / "notes").exists() or (p / "sections").exists()]
    return {"olusturma": simdi(), "proje": str(proje), "deney": dws, "makale": mws, "notlar": notlari_oku(proje)}


def yaz(proje: Path, veri: dict):
    dd = proje / "dashboard"; dd.mkdir(exist_ok=True)
    js = json.dumps(veri, ensure_ascii=False, indent=1, default=str)
    (dd / "durum.json").write_text(js, encoding="utf-8")
    (dd / "durum.js").write_text("// otomatik üretildi — dashboard_guncelle.py; elle düzenleme\nwindow.ORKESTRA_DURUM = " + js + ";\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--proje-koku", default=str(PROJE))
    sp = p.add_subparsers(dest="cmd")
    n = sp.add_parser("not", help="şef notu ekle (sonra tarama da yapılır)")
    n.add_argument("--ws", required=True, help="workspace adı (deney veya makale)")
    n.add_argument("--faz", required=True, help="örn. K3, K4/tur2, 'Faz 5'")
    n.add_argument("--tur", default="bilgi", help="bilgi | YEŞİL | SARI | KIRMIZI | karar | soru")
    n.add_argument("metin", nargs="+")
    a = p.parse_args()
    proje = Path(a.proje_koku).resolve()
    if a.cmd == "not":
        dd = proje / "dashboard"; dd.mkdir(exist_ok=True)
        kayit = {"zaman": simdi(), "ws": a.ws, "faz": a.faz, "tur": a.tur, "metin": " ".join(a.metin)}
        with open(dd / "notlar.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(kayit, ensure_ascii=False) + "\n")
        print(f"not eklendi: [{a.ws}] {a.faz} ({a.tur}) {kayit['metin'][:80]}")
    veri = tara(proje)
    yaz(proje, veri)
    print(f"dashboard güncellendi: {len(veri['deney'])} deney, {len(veri['makale'])} makale, {len(veri['notlar'])} not → {proje / 'dashboard' / 'durum.js'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
