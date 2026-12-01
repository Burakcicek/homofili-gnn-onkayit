"""hipotezler/KILIT.md içindeki tüm SHA-256 mühürlerini doğrular.

Ön-kayıt dosyaları (ANALIZ-PLANI.md, H01–H06, hedef ve rakip CSV'ler, betikler)
koşumlardan önce SHA-256 ile mühürlenmiştir. Ayrıca kartların '#on-kayit' bölümleri (§A2)
ve yer tutucu köprüleri (§A3) ile K5/K6 çıktıları (§C, §D) de bu betikle denetlenir.

Kullanım (depo kökünden):
    python araclar/kilidi_dogrula.py
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
KILIT_YOL = KOK / "hipotezler" / "KILIT.md"


def sha256_dosya(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def sha256_on_kayit(yol: Path) -> str:
    ham = yol.read_bytes().decode("utf-8")
    i = ham.index("## Sonuç")
    on_kayit = ham[: ham.index("\n", i) + 1].encode("utf-8")
    return hashlib.sha256(on_kayit).hexdigest()


def main() -> int:
    if not KILIT_YOL.is_file():
        print(f"HATA: {KILIT_YOL} bulunamadı.")
        return 1

    metin = KILIT_YOL.read_text(encoding="utf-8")
    tamam = hatali = eksik = 0

    onk_eslesme = dict(
        re.findall(r"^\| (hipotezler/H\d\d\.md)#on-kayit \| ([0-9a-f]{64}) \|", metin, re.M)
    )

    # 1. §A, §B, §B2, §A3, §C, §D tablolarındaki tam dosya kayıtları
    gorulen: set[tuple[str, str]] = set()
    for satir in metin.splitlines():
        if not satir.startswith("|"):
            continue
        parcalar = [p.strip() for p in satir.strip("|").split("|")]
        if len(parcalar) < 2:
            continue

        # §B/§B2 gibi ilk sütunu zaman damgası olan satırlar
        dosya_alani = None
        beklenen = None
        for idx, p in enumerate(parcalar):
            temiz_h = p.strip("`").lower()
            if re.fullmatch(r"[0-9a-f]{64}", temiz_h):
                beklenen = temiz_h
                # Dosya adı genellikle hemen önceki sütunda (veya ilk sütunda)
                aday = parcalar[idx - 1] if idx > 0 else parcalar[0]
                aday = aday.strip("`")
                aday = re.sub(r"\s*\([^)]*\)\s*$", "", aday).strip()
                dosya_alani = aday
                break

        if not dosya_alani or not beklenen:
            continue

        # Eski v1/v2 ara betikleri ya da #on-kayit satırlarını ayır
        if "#on-kayit" in dosya_alani:
            kart_yol = KOK / dosya_alani.split("#")[0]
            anahtar = (dosya_alani, beklenen)
            if anahtar in gorulen:
                continue
            gorulen.add(anahtar)
            if not kart_yol.is_file():
                eksik += 1
                print(f"EKSIK     {dosya_alani}")
            elif sha256_on_kayit(kart_yol) == beklenen:
                tamam += 1
                print(f"TAMAM     {dosya_alani}  {beklenen[:8]}...{beklenen[-4:]}")
            else:
                hatali += 1
                print(f"UYUSMAZ   {dosya_alani}")
            continue

        # İlk kelimesi dosya yolu olan kayıtları al
        ilk = dosya_alani.split()[0]
        if "/" not in ilk:
            continue
        # karar.py'nin §B/§B2'deki eski v1/v2 sürümleri tarihsel kayıttır; son mühürlü sürüm v3'tür (74648289...)
        if ilk == "varyantlar/_analiz/karar.py" and not beklenen.startswith("74648289"):
            continue

        hedef = KOK / ilk
        anahtar = (ilk, beklenen)
        if anahtar in gorulen:
            continue
        gorulen.add(anahtar)

        if not hedef.is_file():
            eksik += 1
            print(f"EKSIK     {ilk}")
        elif sha256_dosya(hedef) == beklenen:
            tamam += 1
            print(f"TAMAM     {ilk}  {beklenen[:8]}...{beklenen[-4:]}")
        elif ilk in onk_eslesme:
            # Kartların Sonuç bölümü sonradan doldurulduğundan §A2 ön-kayıt bölümü geçerlidir
            if sha256_on_kayit(hedef) == onk_eslesme[ilk]:
                tamam += 1
                print(f"TAMAM(A2) {ilk} (on-kayit bolumu muhurlu)")
            else:
                hatali += 1
                print(f"UYUSMAZ   {ilk}")
        else:
            hatali += 1
            print(f"UYUSMAZ   {ilk}")

    print(f"\nOzet: {tamam} dogrulandi, {hatali} uyusmaz, {eksik} eksik")
    return 0 if hatali == 0 and eksik == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
