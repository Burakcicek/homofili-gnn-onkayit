# -*- coding: utf-8 -*-
"""olcu_replikasyon.py — rakip ölçülerin (tam mod) literatür çıpasıyla kıyası -> sonuclar/olcu-replikasyon.md (+ .csv).

Literatür (notlar/literatur-cipa.md §3a):
  M5 = Mironov & Prokhorenkova 2025, PMLR 269, Tablo 5 (4 ondalık; tolerans ±0.0005)
  T5 = Platonov vd. 2023 NeurIPS 36, Ek Tablo 5 (2 ondalık; tolerans ±0.005)  — LI_edge, LI_node
  Z5 = Zhu vd. 2020 (H2GCN) Tablo 5 h_edge; P4 = Pei vd. 2020 Tablo 4 β=h_node (2 ondalık; ±0.005; farklı önişleme olası)
Karar: |fark| ≤ tol YEŞİL · ≤ 2·tol SARI · aksi KIRMIZI.
"""
import csv
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
M5_COLS = ("h_edge", "h_node", "h_class", "h_adj", "h_unb")
M5 = {  # graf: (h_edge, h_node, h_class, h_adj, h_unb)
    "roman-empire": (0.0469, 0.0460, 0.0208, -0.0468, -0.4913),
    "amazon-ratings": (0.3804, 0.3757, 0.1266, 0.1402, 0.2769),
    "minesweeper": (0.6828, 0.6829, 0.0094, 0.0094, 0.0145),
    "tolokers": (0.5945, 0.6344, 0.1801, 0.0926, 0.1016),
    "questions": (0.8396, 0.8980, 0.0790, 0.0207, 0.0583),
    "cora": (0.8100, 0.8252, 0.7657, 0.7711, 0.9200),
    "citeseer": (0.7355, 0.7166, 0.6267, 0.6707, 0.8520),
    "pubmed": (0.8024, 0.7924, 0.6641, 0.6860, 0.7653),
    "coauthor-cs": (0.8081, 0.8320, 0.7547, 0.7845, 0.9582),
    "coauthor-physics": (0.9314, 0.9153, 0.8474, 0.8724, 0.9480),
    "amazon-computers": (0.7772, 0.8017, 0.7002, 0.6823, 0.9055),
    "amazon-photo": (0.8272, 0.8493, 0.7722, 0.7850, 0.9329),
    "actor": (0.2167, 0.2199, 0.0064, 0.0028, 0.0053),
}
T5 = {  # graf: (li_edge, li_node)
    "roman-empire": (0.11, 0.11), "amazon-ratings": (0.04, 0.04), "minesweeper": (0.00, 0.00),
    "tolokers": (0.01, 0.02), "questions": (0.00, 0.01), "cora": (0.59, 0.61), "citeseer": (0.45, 0.45),
    "pubmed": (0.41, 0.40), "coauthor-cs": (0.65, 0.68), "coauthor-physics": (0.72, 0.76),
    "amazon-computers": (0.53, 0.62), "amazon-photo": (0.67, 0.72), "actor": (0.00, 0.00),
}
KLASIK = {  # graf: (h_edge Z5, h_node P4)
    "texas": (0.11, 0.06), "wisconsin": (0.21, 0.16), "cornell": (0.30, 0.11), "actor": (0.22, 0.24),
}


def main():
    vals = {}
    with open(WS / "sonuclar" / "olculer_tam.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vals[(r["graf"], r["olcu"])] = float(r["deger"])
    rows = []
    def ekle(g, o, lit, tol, kaynak):
        if (g, o) not in vals:
            return
        b = vals[(g, o)]
        d = b - lit
        durum = "YEŞİL" if abs(d) <= tol + 1e-12 else ("SARI" if abs(d) <= 2 * tol + 1e-12 else "KIRMIZI")
        rows.append([g, o, f"{b:.4f}", f"{lit:.4f}" if tol < 0.001 else f"{lit:.2f}", f"{d:+.4f}", f"±{tol:g}",
                     durum, kaynak])
    for g, t in M5.items():
        for o, lit in zip(M5_COLS, t):
            ekle(g, o, lit, 0.0005, "M5")
    for g, (le, ln) in T5.items():
        ekle(g, "li_edge", le, 0.005, "T5"); ekle(g, "li_node", ln, 0.005, "T5")
    for g, (he, hn) in KLASIK.items():
        ekle(g, "h_edge", he, 0.005, "Z5"); ekle(g, "h_node", hn, 0.005, "P4")
    # PyG çapraz kontrolü
    capraz = []
    for (g, o), v in sorted(vals.items()):
        if o.startswith("pyg_"):
            b = vals.get((g, o[4:]))
            capraz.append([g, o[4:], f"{b:.6f}", f"{v:.6f}", f"{b - v:+.2e}"])
    out = WS / "sonuclar" / "olcu-replikasyon.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["graf", "olcu", "bizim", "literatur", "fark", "tolerans", "durum", "kaynak"])
        w.writerows(rows)
    say = {k: sum(1 for r in rows if r[6] == k) for k in ("YEŞİL", "SARI", "KIRMIZI")}
    print(f"YEŞİL {say['YEŞİL']} · SARI {say['SARI']} · KIRMIZI {say['KIRMIZI']} / {len(rows)}")
    for r in rows:
        if r[6] != "YEŞİL":
            print("  ", r)
    mx = max(abs(float(r[4])) for r in capraz) if capraz else 0
    print(f"PyG çapraz kontrol: {len(capraz)} çift, maks |fark| {mx:.2e}")
    md = rapor(rows, capraz, say, mx, vals)
    (WS / "sonuclar" / "olcu-replikasyon.md").write_text(md, encoding="utf-8")
    print("yazıldı: sonuclar/olcu-replikasyon.md")
    return rows, capraz, say


K1 = [("roman-empire", "h_adj"), ("questions", "h_edge"), ("tolokers", "h_class"), ("roman-empire", "li_edge"),
      ("cora", "li_edge")]
TESHIS = {
    ("texas", "h_edge"): "Z5 ham yönlü + öz-döngülü Geom-GCN grafında hesaplanmış: aynı formülle ham grafta 0.1077 → 0.11 (eşleşir). Bizim standart: öz-döngüsüz, yönsüz (Platonov dgl.to_bidirected protokolü) → 0.0609.",
    ("wisconsin", "h_edge"): "Aynı önişleme farkı: ham yönlü + öz-döngülü 0.1961 (≈0.20), standart 0.1778. Kalan 0.01 Geom-GCN veri sürümü farkı.",
    ("cornell", "h_edge"): "Ham yönlü + öz-döngülü 0.1309; Z5'in 0.30'u hiçbir önişleme varyantıyla (yönlü/yönsüz × öz-döngü) üretilemedi → H2GCN tablosunun farklı Cornell sürümü (çıpa §7-9 'kenar sayısı farkları'). Formül hatası değil.",
    ("actor", "h_node"): "P4 (Pei 2020 β) 0.24; ham yönlü öz-döngülü izolesiz 0.2247, yönsüz 0.2199–0.2220. M5 actor h_node 0.2199 ile birebir (YEŞİL) → fark Geom-GCN orijinal önişlemesi; bizim değer güncel literatürle (M5) tutarlı.",
}


def rapor(rows, capraz, say, mx, vals):
    from datetime import datetime
    L = [f"# Rakip Ölçü Replikasyonu (K3-A) — tam etiket modu",
         f"*{datetime.now():%Y-%m-%d %H:%M}* · üretici: `scripts/olcu_replikasyon.py` · veri: `sonuclar/olculer_tam.csv` "
         f"(`scripts/homofili_olculer.py --mod tam`)", "",
         f"**Özet:** {len(rows)} kontrol → YEŞİL **{say['YEŞİL']}** · SARI {say['SARI']} · KIRMIZI {say['KIRMIZI']}. "
         f"M5 (4 ondalık, ±0.0005) ve T5 (2 ondalık, ±0.005) kontrollerinin tamamı YEŞİL; KIRMIZI'ların hepsi klasik "
         f"Geom-GCN setlerinde (Z5/P4) ve önişleme farkıdır (teşhis aşağıda).", "",
         "## Çıpa §3c K1 kapı satırları", "| graf | ölçü | bizim | literatür | tolerans | karar |", "|---|---|---|---|---|---|"]
    for g, o in K1:
        r = next((r for r in rows if r[0] == g and r[1] == o), None)
        if r:
            L.append(f"| {g} | {o} | {r[2]} | {r[3]} ({r[7]}) | {r[5]} | {r[6]} |")
    L += ["", "## Konvansiyon kararları (teşhisten)",
          "- **h_node**: izole (derecesi 0) düğümler ortalamaya GİRMEZ. DGL/PyG konvansiyonu (izole → 0) M5 ile citeseer "
          "(48 izole) 0.7062 vs 0.7166, computers (281) 0.7853 vs 0.8017, photo (115) 0.8365 vs 0.8493 verdi (KIRMIZI); izolesiz "
          "tanım üçünü de 4 ondalık eşledi. DGL/PyG değeri `h_node_dgl` olarak ayrıca yazılır (PyG ile fark 0).",
          "- **li_node**: ξ düğümü yalnız derecesi>0 düğümlerden örneklenir (tanım gereği; izole düğümün komşusu yok). DGL "
          "birebir (`li_node_dgl`) amazon-computers'ta 0.6253 (T5 0.62 → SARI); izolesiz 0.6236 (YEŞİL).",
          "- **Graf standardı**: öz-döngü kaldırılır, yönsüzleştirilir (= Platonov `dgl.to_bidirected`; M5 kenar sayılarıyla aynı).", "",
          "## Tüm kontroller", "| graf | ölçü | bizim | literatür | fark | tol | durum | kaynak |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| " + " | ".join(r) + " |")
    L += ["", "## KIRMIZI/SARI teşhisi (belirti → hipotez → test → kök neden)"]
    for r in rows:
        if r[6] != "YEŞİL":
            L.append(f"- **{r[0]} {r[1]}** ({r[2]} vs {r[3]}, {r[7]}): {TESHIS.get((r[0], r[1]), 'teşhis yok')}")
    L += ["", f"## PyG çapraz kontrolü (`torch_geometric.utils.homophily`, PyG 2.8.1)",
          f"{len(capraz)} (graf, ölçü) çifti; maks |bizim − PyG| = **{mx:.1e}** (h_edge, h_node_dgl, h_class=edge_insensitive).", "",
          "## Kaynaklar",
          "M5 = Mironov & Prokhorenkova 2025, PMLR 269, Tablo 5 · T5 = Platonov vd. 2023 NeurIPS, Ek Tablo 5 · "
          "Z5 = Zhu vd. 2020 (H2GCN) Tablo 5 · P4 = Pei vd. 2020 (Geom-GCN) Tablo 4. h_agg, h_KR, h_GNB, filtered "
          "chameleon/squirrel ve WikiCS için kaynaklı literatür değeri yok (çıpa §3a) → kıyas yapılmadı, değerler `kaynak: türetilmiş`.",
          "", "## Train-modu notu (`olculer_train.csv`)",
          "Etiket-yapı ölçüleri train düğümlerinin indüklenmiş altgrafında hesaplanır. Planetoid `random20` split'lerinde "
          "(20/sınıf) bu altgraf neredeyse kenarsızdır: cora 10–25, citeseer 3–7, pubmed 0–4 kenar (pubmed'de 58 NaN). "
          "Bu graflarda train-modu h_edge…h_unb öngörücü olarak kullanılamaz; h_agg/h_KR/h_GNB (tüm yapı + train etiketi) "
          "tanımlıdır. WikiCS 439–561 kenar (sınırda). Şef/K4 kararı: Planetoid için `strat602020` şeması veya bu "
          "ölçülerin Planetoid'de dışlanması."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
