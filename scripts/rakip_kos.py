# -*- coding: utf-8 -*-
"""rakip_kos.py — K3 metrik köprüsü: Platonov vd. (ICLR 2023) baseline'ını (PyG portu, scripts/rakip_model.py)
tek (graf, model, split, katman) için eğitir ve {RUN_DIR}/metrics.json'a STANDART SÖZLÜK yazar.

Eğitim protokolü = resmî train.py @ a431395 (birebir): AdamW lr=3e-5 wd=0, sabit lr, 1000 adım, hidden 512, dropout 0.2,
LayerNorm, GAT 8 başlık, her adım tam-graf değerlendirme, en iyi val (kesin '>') adımındaki test raporlanır.
Tek fark: resmî kod torch.manual_seed(0) bir kez çağırıp 10 split'i aynı süreçte ardışık koşar; burada her
(graf, model, split) ayrı süreçtir ve torch.manual_seed(split) kullanılır (KURULUM.md "Protokol farkları").

Kullanım:
  python rakip_kos.py --graf roman-empire --model sage --split 0 --katman 5 --asama 3 --out {RUN_DIR}/metrics.json
  --katman secim : katman sayısı, AYNI kuyruğun aşama-2 (ön-uçuş) taramasından YALNIZ val ile seçilir (kural: secim_katman()).

Çıktılar ({RUN_DIR} = --out'un klasörü):
  metrics.json    düz sözlük: val_score, val_<accuracy|roc_auc>, test_score, test_<..>, <onucus_>test_<acc|auc>_<model>_<graf>,
                  egitim_sure_sn, en_iyi_adim, katman, param_sayisi, gpu_tepe_bellek_mb, cihaz, alt_grup
                  (test K3'te YALNIZ replikasyon kapısı içindir — şef talimatı; K4 seçimleri val ile)
  test_kilitli.json  test metrikleri ayrıca
  run_info.json   graf/model/split/katman/metrik türü (string meta; seçim kuralı bunu okur)
  progress.json   her 10 adımda {"adim","loss","val_score","val_en_iyi"} (kosum.py --kural canlı erken durdurma)
  preds.npz       en iyi val adımındaki logit'ler + y + mask'ler (hata analizi K3.5)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(HERE))
from veri_yukle import load_graph, canon  # noqa: E402
from rakip_model import Model, GraphOps, get_parameter_groups  # noqa: E402

MODEL_ADI = {"resnet": "ResNet", "gcn": "GCN", "sage": "SAGE", "gat": "GAT"}
SWEEP_GRAFLAR = ("roman-empire", "minesweeper")   # katman {1..5} taraması yapılan graflar (KURULUM.md)
KATMANLAR = (1, 2, 3, 4, 5)


def atomik_json(yol: Path, veri: dict):
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
    # Windows: okuyucu (izleyici/kosum) hedefi açık tutarken os.replace WinError 5 verebilir → kısa yeniden deneme
    for _deneme in range(50):
        try:
            os.replace(tmp, yol)
            return
        except PermissionError:
            time.sleep(0.1)
    os.replace(tmp, yol)


# ------------------------------------------------------------------ katman seçimi (ön-kayıtlı kural)
def _onucus_val(kuyruk: str) -> dict:
    """(graf, model, katman) -> val_score; yalnız bu kuyruğun aşama-2, split-0, rc=0 koşumları."""
    out = {}
    for d in (WS / "runs").glob("*/"):
        cfg, done, info = d / "config.json", d / ".done", d / "run_info.json"
        if not (cfg.exists() and done.exists() and info.exists()):
            continue
        c = json.loads(cfg.read_text(encoding="utf-8"))
        j = json.loads(done.read_text(encoding="utf-8"))
        if c.get("kuyruk") != kuyruk or int(c.get("asama", 3)) != 2 or j.get("rc") != 0:
            continue
        i = json.loads(info.read_text(encoding="utf-8"))
        if int(i["split"]) != 0 or not i.get("katman_taramasi"):
            continue
        out[(i["graf"], i["model"], int(i["katman"]))] = float((j.get("metrics") or {})["val_score"])
    return out


def secim_katman(kuyruk: str, graf: str, model: str) -> tuple[int, str]:
    """KURAL (koşumdan önce yazıldı, KURULUM.md §Katman):
    (a) graf ∈ SWEEP_GRAFLAR: L* = argmax_L val_score(graf, model, L, split 0); eşitlikte küçük L.
    (b) diğer graflar: her sweep grafında pişmanlık r_g(L) = max_L' val(g,L') − val(g,L); L* = argmin_L ortalama r_g(L);
        eşitlikte küçük L. (Yalnız val; test hiç okunmaz.)  Eksik tarama -> HATA (sessiz varsayılan yok)."""
    V = _onucus_val(kuyruk)
    def tam(g):
        return all((g, model, L) in V for L in KATMANLAR)
    if graf in SWEEP_GRAFLAR:
        if not tam(graf):
            raise SystemExit(f"HATA: {graf}/{model} katman taraması eksik (kuyruk {kuyruk} aşama 2) — seçim yapılamaz")
        L = max(KATMANLAR, key=lambda L: (V[(graf, model, L)], -L))
        return L, f"argmax val ({graf}, split0): " + ", ".join(f"L{l}={V[(graf, model, l)]:.2f}" for l in KATMANLAR)
    eksik = [g for g in SWEEP_GRAFLAR if not tam(g)]
    if eksik:
        raise SystemExit(f"HATA: {model} için tarama eksik: {eksik} — seçim yapılamaz")
    reg = {L: float(np.mean([max(V[(g, model, l)] for l in KATMANLAR) - V[(g, model, L)] for g in SWEEP_GRAFLAR]))
           for L in KATMANLAR}
    L = min(KATMANLAR, key=lambda L: (reg[L], L))
    return L, "ortalama pişmanlık (sweep: " + ",".join(SWEEP_GRAFLAR) + "): " + ", ".join(f"L{l}={reg[l]:.2f}" for l in KATMANLAR)


# ------------------------------------------------------------------ ana
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graf", required=True)
    p.add_argument("--model", required=True, choices=sorted(MODEL_ADI))
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--katman", default="secim", help="1..5 veya 'secim'")
    p.add_argument("--katman-taramasi", action="store_true", help="bu koşum aşama-2 katman taramasının parçası")
    p.add_argument("--asama", type=int, default=3, help="anahtar adlandırma: <3 ise replikasyon anahtarı 'onucus_' önekli")
    p.add_argument("--secim-kuyruk", default=None,
                   help="katman taramasının okunacağı kuyruk; verilmezse bu koşumun kendi kuyruğu (RUN_DIR/config.json)")
    p.add_argument("--adim", type=int, default=1000)                 # train.py num_steps
    p.add_argument("--hidden", type=int, default=512)                # hidden_dim
    p.add_argument("--heads", type=int, default=8)                   # num_heads
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--cihaz", default="cuda:0")
    p.add_argument("--progress-her", type=int, default=10)
    p.add_argument("--checkpoint", action="store_true", help="aktivasyon checkpointing'i baştan zorla (yalnız bellek)")
    a = p.parse_args()

    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    graf = canon(a.graf)
    model_name = MODEL_ADI[a.model]

    # --- cihaz: sessiz CPU düşüşü YOK
    if a.cihaz.startswith("cuda"):
        if not torch.cuda.is_available():
            print("HATA: --cihaz cuda istendi ama torch.cuda.is_available()=False — CPU'ya düşülmez.", flush=True)
            sys.exit(97)
        dev = torch.device(a.cihaz)
        cihaz_ad = f"{a.cihaz} / {torch.cuda.get_device_name(dev)}"
    else:
        dev = torch.device("cpu")
        cihaz_ad = "cpu"
    print(f"[rakip_kos] graf={graf} model={model_name} split={a.split} cihaz={cihaz_ad} torch={torch.__version__}", flush=True)

    # --- katman
    if a.katman == "secim":
        sk = a.secim_kuyruk
        if sk is None:
            cj = Path(a.out).parent / "config.json"
            sk = json.loads(cj.read_text(encoding="utf-8")).get("kuyruk") if cj.exists() else None
            if not sk:
                raise SystemExit("HATA: --secim-kuyruk verilmedi ve RUN_DIR/config.json'da kuyruk yok — seçim yapılamaz")
        L, gerekce = secim_katman(sk, graf, a.model)
    else:
        L, gerekce = int(a.katman), "sabit (komut satırı)"
    print(f"[rakip_kos] katman={L} ({gerekce})", flush=True)

    # --- veri
    data, trm, vam, tem, metric = load_graph(graf, a.split)
    n = int(data.num_nodes)
    y = data.y.view(-1)
    num_classes = int(y.unique().numel())                  # datasets.py: len(labels.unique())
    num_targets = 1 if num_classes == 2 else num_classes
    if (num_targets == 1) != (metric == "roc_auc"):
        raise SystemExit(f"HATA: metrik tutarsız: {graf} sınıf={num_classes} manifest metrik={metric}")
    torch.manual_seed(a.split); np.random.seed(a.split)
    yogunluk = float((data.x != 0).float().mean())
    x = data.x.to(dev)
    if yogunluk < 0.05:                                   # yalnız hız: sparse.mm(x, W^T) == x @ W^T
        x = x.to_sparse().coalesce()
    yd = (y.float() if num_targets == 1 else y).to(dev)
    tr_idx, va_idx, te_idx = [torch.where(m)[0].to(dev) for m in (trm, vam, tem)]
    g = GraphOps(data.edge_index, n, model_name, dev)
    loss_fn = F.binary_cross_entropy_with_logits if num_targets == 1 else F.cross_entropy

    y_cpu = y.numpy()
    tr_c, va_c, te_c = (m.numpy() for m in (trm, vam, tem))

    def skor(logits: torch.Tensor):
        if num_targets == 1:
            s = logits.detach().float().cpu().numpy()
            return (100 * roc_auc_score(y_cpu[va_c], s[va_c]), 100 * roc_auc_score(y_cpu[te_c], s[te_c]))
        pr = logits.argmax(1)
        return (100 * (pr[va_idx] == yd[va_idx]).float().mean().item(),
                100 * (pr[te_idx] == yd[te_idx]).float().mean().item())

    pj = rd / "progress.json"

    def egit(ckpt: bool):
        """Tek eğitim (train.py döngüsü). ckpt=True: blok başına aktivasyon checkpointing (yalnız bellek)."""
        torch.manual_seed(a.split); np.random.seed(a.split)   # OOM sonrası yeniden başlatmada aynı başlangıç
        model = Model(model_name=model_name, num_layers=L, input_dim=x.size(1), hidden_dim=a.hidden,
                      output_dim=num_targets, hidden_dim_multiplier=1, num_heads=a.heads,
                      normalization="LayerNorm", dropout=a.dropout).to(dev)
        model.set_checkpoint(ckpt)
        n_param = sum(p_.numel() for p_ in model.parameters())
        opt = torch.optim.AdamW(get_parameter_groups(model), lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1)   # warmup_proportion=0 -> çarpan 1
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        best_val, best_test, best_step, best_logits, last_loss = 0.0, 0.0, None, None, float("nan")
        t0 = time.time()
        for step in range(1, a.adim + 1):
            model.train()
            logits = model(g, x)
            loss = loss_fn(logits[tr_idx], yd[tr_idx])
            loss.backward()
            opt.step(); opt.zero_grad(); sched.step()
            last_loss = float(loss.item())
            model.eval()
            with torch.no_grad():
                logits = model(g, x)
            v, t = skor(logits)
            if v > best_val:                                    # utils.Logger.update_metrics
                best_val, best_test, best_step = v, t, step
                best_logits = logits.detach().float().cpu()
            if step % a.progress_her == 0 or step == a.adim:
                atomik_json(pj, {"adim": step, "loss": last_loss, "val_score": float(v), "val_en_iyi": float(best_val)})
            if step % 50 == 0:
                print(f"[rakip_kos] adım {step} loss {last_loss:.4f} val {v:.2f} en-iyi {best_val:.2f}@{best_step} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        tepe_ = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0.0
        return best_val, best_test, best_step, best_logits, last_loss, time.time() - t0, tepe_, n_param

    ckpt, sonuc, oom = False, None, "zorlandı (--checkpoint)"
    if not a.checkpoint:
        try:
            sonuc = egit(False)
        except torch.OutOfMemoryError as e:   # yakalanan istisnanın çerçeveleri blok dışında serbest kalır
            oom = str(e)[:120]
    if sonuc is None:
        import gc
        gc.collect(); torch.cuda.empty_cache()
        print(f"[rakip_kos] OOM ({oom}...) -> aktivasyon checkpointing ile BAŞTAN (aynı seed; matematik aynı)", flush=True)
        ckpt = True
        sonuc = egit(True)
    best_val, best_test, best_step, best_logits, last_loss, sure, tepe, n_param = sonuc

    # --- alt grup: val sınıf-başı doğruluk (en iyi adım)
    alt = {}
    if best_logits is not None:
        if num_targets == 1:
            pr = (best_logits.numpy() > 0).astype(int)
        else:
            pr = best_logits.argmax(1).numpy()
        for c in range(num_classes):
            m = va_c & (y_cpu == c)
            if m.sum():
                alt[f"val_sinif_{c}"] = float(100 * (pr[m] == c).mean())

    kisa = "auc" if metric == "roc_auc" else "acc"
    gk = graf.replace("-", "_")
    on = "" if a.asama >= 3 else "onucus_"
    son = f"_l{L}" if a.katman_taramasi else ""     # tarama koşumları replikasyon anahtarını kirletmesin
    M = {
        "val_score": float(best_val), f"val_{metric}": float(best_val),
        "test_score": float(best_test), f"test_{metric}": float(best_test),
        f"{on}val_{kisa}_{a.model}_{gk}{son}": float(best_val),
        f"{on}test_{kisa}_{a.model}_{gk}{son}": float(best_test),
        "egitim_sure_sn": round(sure, 2), "en_iyi_adim": int(best_step or 0), "katman": int(L),
        "adim_sayisi": int(a.adim), "son_loss": last_loss, "param_sayisi": int(n_param),
        "gpu_tepe_bellek_mb": round(tepe, 1), "checkpointing": int(ckpt), "split": int(a.split),
        "cihaz": cihaz_ad, "alt_grup": alt,
    }
    info = {"graf": graf, "model": a.model, "model_resmi": model_name, "split": int(a.split), "katman": int(L),
            "katman_gerekce": gerekce, "katman_taramasi": bool(a.katman_taramasi), "metrik": metric,
            "asama": a.asama, "num_classes": num_classes, "num_nodes": n, "girdi_yogunlugu": yogunluk,
            "girdi_seyrek": bool(yogunluk < 0.05), "checkpointing": bool(ckpt),
            "num_edges_yonlu": int(g.src.numel()), "rakip_commit": "a431395582e929d88271309716bea4fe24ce6318",
            "port": "scripts/rakip_model.py (PyG/torch.sparse)", "seed": int(a.split)}
    atomik_json(rd / "test_kilitli.json", {"test_score": float(best_test), f"test_{metric}": float(best_test),
                                           "en_iyi_adim": int(best_step or 0)})
    atomik_json(rd / "run_info.json", info)
    if best_logits is not None:
        np.savez_compressed(rd / "preds.npz", logits=best_logits.numpy().astype(np.float32), y=y_cpu,
                            train_mask=tr_c, val_mask=va_c, test_mask=te_c, en_iyi_adim=int(best_step))
    atomik_json(out, M)
    print(f"[rakip_kos] BİTTİ val {best_val:.2f} test {best_test:.2f} @adım {best_step} süre {sure:.1f}s "
          f"tepe bellek {tepe:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
