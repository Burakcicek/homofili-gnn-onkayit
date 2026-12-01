# -*- coding: utf-8 -*-
"""rakip_model.py — Platonov vd. (ICLR 2023) resmî baseline'larının (ResNet, GCN, SAGE, GAT) PyG/saf-torch PORTU.

Kaynak (birebir taşınan): github.com/yandex-research/heterophilous-graphs @ a431395582e929d88271309716bea4fe24ce6318
  model.py   -> Model                       (input_linear -> dropout -> GELU -> L x ResidualModuleWrapper -> out LayerNorm -> out linear)
  modules.py -> ResidualModuleWrapper       (x + module(graph, LayerNorm(x)))   [pre-norm artık blok]
                FeedForwardModule           (linear(d*in_mult -> d*hm) -> dropout -> GELU -> linear(-> d) -> dropout)
                GCNModule                   (x <- sum_u x_u / sqrt(d_u d_v) ; öz-döngülü grafta, d = out-degree) -> FFN
                SAGEModule                  (cat[x, mean_{u in N(v)} x_u]) -> FFN(in_mult=2)
                GATModule                   (input_linear; e_uv = LeakyReLU_0.2(a_u(x_u) + a_v(x_v)); edge_softmax(v üzerinde);
                                             x.reshape(N, head_dim, H) — başlıklar ARALIKLI (stride=H) — ; u_mul_e_sum) -> FFN
  train.py   -> AdamW(lr=3e-5, wd=0) + sabit lr (warmup_proportion=0), 1000 adım, HER adımda tam-graf değerlendirme,
                en iyi val (kesin '>' , başlangıç 0) adımındaki test raporlanır (utils.Logger.update_metrics).
  datasets.py-> dgl.to_bidirected; GCN/GAT için dgl.add_self_loop; ikili sınıfta num_targets=1 + BCEWithLogits + ROC AUC.

DGL Windows/torch-2.7.1 için kurulamadığından (bkz. rakip/KURULUM.md) mesaj geçirme torch.sparse (CSR) ile yazıldı:
  GCN : A_gcn = D^-1/2 (A+I) D^-1/2   (DGL: degrees=out_degrees öz-döngü dahil; norm_e = 1/sqrt(d_u d_v); u_mul_e_sum)
  SAGE: A_mean = D^-1 A               (DGL ops.copy_u_mean: hedef v'ye gelen kenarların ortalaması; derecesi 0 olan -> 0)
  GAT : kenar başına skor + torch_geometric.utils.softmax(index=dst) (= dgl edge_softmax, hedefe göre) ve başlık başına
        CSR SpMM (= ops.u_mul_e_sum); alfa gradyanı parçalı (_EdgeSpmm). E x hidden mesaj tensörü hiç oluşturulmaz
        (tolokers 1.04M kenar 4 GB VRAM'e bu sayede sığar).
  Seyrek girdi (yoğunluk < %5): input_linear = sparse.mm(x, W^T) + b — aynı matematik, yalnız hız.
  Bu değişikliklerin hepsi kayan-nokta toplama sırası dışında birebirdir (scratch birim testi: fark <= 5e-7).
Graf: veri_yukle.standardize zaten öz-döngü kaldırıp yönsüzleştirir (= dgl.to_bidirected); GCN/GAT için burada öz-döngü eklenir.
"""
from __future__ import annotations

import torch
import torch.utils.checkpoint
from torch import nn
from torch_geometric.utils import softmax as pyg_softmax


# ---------------------------------------------------------------- graf işlemleri
class GraphOps:
    """Modellerin ihtiyaç duyduğu sabit seyrek matrisler (cihazda)."""

    def __init__(self, edge_index: torch.Tensor, num_nodes: int, model: str, device):
        self.n = int(num_nodes)
        self.model = model
        ei = edge_index.to(device)
        src, dst = ei[0], ei[1]
        if model in ("GCN", "GAT"):                       # datasets.py: add_self_loops=(model in ['GCN','GAT','GT'])
            loop = torch.arange(self.n, device=device)
            src = torch.cat([src, loop]); dst = torch.cat([dst, loop])
        # kenarları hedefe (satır) göre sırala -> CSR düzeni (toplama sonucu sıralamadan bağımsızdır)
        order = torch.argsort(dst * self.n + src)
        src, dst = src[order], dst[order]
        self.src, self.dst = src, dst
        n = self.n
        self.crow = torch.ops.aten._convert_indices_from_coo_to_csr(dst, n)
        if model == "GCN":
            deg = torch.zeros(n, device=device).index_add_(0, src, torch.ones_like(src, dtype=torch.float))  # out-degree
            w = (deg[src] * deg[dst]).pow(-0.5)            # modules.GCNModule: 1 / (d_u d_v)^0.5
            self.A = torch.sparse_csr_tensor(self.crow, src, w, (n, n))
        elif model == "SAGE":
            deg = torch.zeros(n, device=device).index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))  # in-degree
            w = 1.0 / deg[dst]
            self.A = torch.sparse_csr_tensor(self.crow, src, w, (n, n))
        else:
            self.A = None
        if model == "GAT":                                # devrik (satır = kaynak) CSR: geri yayılım için
            self.tperm = torch.argsort(src * n + dst)
            self.crow_t = torch.ops.aten._convert_indices_from_coo_to_csr(src[self.tperm], n)
            self.col_t = dst[self.tperm]


# ---------------------------------------------------------------- modüller (modules.py)
class FeedForwardModule(nn.Module):
    def __init__(self, dim, hidden_dim_multiplier, dropout, input_dim_multiplier=1, **kwargs):
        super().__init__()
        input_dim = int(dim * input_dim_multiplier)
        hidden_dim = int(dim * hidden_dim_multiplier)
        self.linear_1 = nn.Linear(in_features=input_dim, out_features=hidden_dim)
        self.dropout_1 = nn.Dropout(p=dropout)
        self.act = nn.GELU()
        self.linear_2 = nn.Linear(in_features=hidden_dim, out_features=dim)
        self.dropout_2 = nn.Dropout(p=dropout)

    def forward(self, g, x):
        x = self.linear_1(x)
        x = self.dropout_1(x)
        x = self.act(x)
        x = self.linear_2(x)
        x = self.dropout_2(x)
        return x


class GCNModule(nn.Module):
    def __init__(self, dim, hidden_dim_multiplier, dropout, **kwargs):
        super().__init__()
        self.feed_forward_module = FeedForwardModule(dim=dim, hidden_dim_multiplier=hidden_dim_multiplier,
                                                     dropout=dropout)

    def forward(self, g: GraphOps, x):
        x = torch.sparse.mm(g.A, x)
        return self.feed_forward_module(g, x)


class SAGEModule(nn.Module):
    def __init__(self, dim, hidden_dim_multiplier, dropout, **kwargs):
        super().__init__()
        self.feed_forward_module = FeedForwardModule(dim=dim, input_dim_multiplier=2,
                                                     hidden_dim_multiplier=hidden_dim_multiplier, dropout=dropout)

    def forward(self, g: GraphOps, x):
        message = torch.sparse.mm(g.A, x)
        x = torch.cat([x, message], dim=1)
        return self.feed_forward_module(g, x)


def _csr_heads(crow, col, vals, x, n):
    """Başlık başına CSR SpMM: out[:, :, h] = A_h @ x[:, :, h], A_h değerleri vals[:, h]."""
    outs = []
    for h in range(x.size(2)):
        A = torch.sparse_csr_tensor(crow, col, vals[:, h].contiguous(), (n, n))
        outs.append(torch.sparse.mm(A, x[:, :, h].contiguous()))
    return torch.stack(outs, dim=2)


class _EdgeSpmm(torch.autograd.Function):
    """out[v] = sum_{e=(u->v)} alpha[e, h] * x[u, :, h]   (= dgl ops.u_mul_e_sum, x: [N, hd, H], alpha: [E, H]).
    İleri ve x-gradyanı: başlık başına CSR SpMM (A ve A^T); alfa-gradyanı <gout[v], x[u]> kenarlar PARÇA PARÇA
    hesaplanır (tepe ara bellek ~ parca x hidden x 4B; E x hidden mesaj tensörü yok). torch.sparse.mm'nin
    değer-gradyanı yoğun N x N ara tensör ürettiği için (roman-empire'da 1.9 GiB OOM) yazıldı."""

    @staticmethod
    def forward(ctx, g, alpha, x, parca):
        out = _csr_heads(g.crow, g.src, alpha.detach(), x.detach(), g.n)
        ctx.save_for_backward(alpha, x)
        ctx.g, ctx.parca = g, parca
        return out

    @staticmethod
    def backward(ctx, gout):
        alpha, x = ctx.saved_tensors
        g, parca = ctx.g, ctx.parca
        gout = gout.contiguous()
        gx = _csr_heads(g.crow_t, g.col_t, alpha[g.tperm], gout, g.n) if ctx.needs_input_grad[2] else None
        ga = None
        if ctx.needs_input_grad[1]:
            ga = torch.empty_like(alpha)
            for i in range(0, g.src.numel(), parca):
                s, d = g.src[i:i + parca], g.dst[i:i + parca]
                ga[i:i + parca] = (gout[d] * x[s]).sum(1)
        return None, ga, gx, None


class GATModule(nn.Module):
    def __init__(self, dim, hidden_dim_multiplier, num_heads, dropout, **kwargs):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("Dimension mismatch: hidden_dim should be a multiple of num_heads.")
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.input_linear = nn.Linear(in_features=dim, out_features=dim)
        self.attn_linear_u = nn.Linear(in_features=dim, out_features=num_heads)
        self.attn_linear_v = nn.Linear(in_features=dim, out_features=num_heads, bias=False)
        self.attn_act = nn.LeakyReLU(negative_slope=0.2)
        self.feed_forward_module = FeedForwardModule(dim=dim, hidden_dim_multiplier=hidden_dim_multiplier,
                                                     dropout=dropout)

    def forward(self, g: GraphOps, x):
        x = self.input_linear(x)
        su = self.attn_linear_u(x)                          # [N, H]
        sv = self.attn_linear_v(x)
        scores = self.attn_act(su[g.src] + sv[g.dst])       # ops.u_add_v
        probs = pyg_softmax(scores, index=g.dst, num_nodes=g.n)  # edge_softmax (hedef düğüme göre)
        xh = x.reshape(-1, self.head_dim, self.num_heads)   # resmî reshape: başlık h = x[:, h::H]
        parca = max(1, (64 * 2**20) // (4 * self.dim))      # ~64 MB / parça
        x = _EdgeSpmm.apply(g, probs, xh, parca)             # ops.u_mul_e_sum
        x = x.reshape(-1, self.dim)
        return self.feed_forward_module(g, x)


class ResidualModuleWrapper(nn.Module):
    def __init__(self, module, normalization, dim, **kwargs):
        super().__init__()
        self.normalization = normalization(dim)
        self.module = module(dim=dim, **kwargs)
        self.checkpoint = False   # yalnız bellek: True ise blok geri yayılımda yeniden hesaplanır (RNG korunur -> aynı dropout)

    def _blok(self, g, x):
        return self.module(g, self.normalization(x))

    def forward(self, g, x):
        if self.checkpoint and self.training and torch.is_grad_enabled():
            x_res = torch.utils.checkpoint.checkpoint(self._blok, g, x, use_reentrant=False, preserve_rng_state=True)
        else:
            x_res = self._blok(g, x)
        return x + x_res


MODULES = {"ResNet": [FeedForwardModule], "GCN": [GCNModule], "SAGE": [SAGEModule], "GAT": [GATModule]}
NORMALIZATION = {"None": nn.Identity, "LayerNorm": nn.LayerNorm, "BatchNorm": nn.BatchNorm1d}


class Model(nn.Module):
    def __init__(self, model_name, num_layers, input_dim, hidden_dim, output_dim, hidden_dim_multiplier, num_heads,
                 normalization, dropout):
        super().__init__()
        normalization = NORMALIZATION[normalization]
        self.input_linear = nn.Linear(in_features=input_dim, out_features=hidden_dim)
        self.dropout = nn.Dropout(p=dropout)
        self.act = nn.GELU()
        self.residual_modules = nn.ModuleList()
        for _ in range(num_layers):
            for module in MODULES[model_name]:
                self.residual_modules.append(ResidualModuleWrapper(
                    module=module, normalization=normalization, dim=hidden_dim,
                    hidden_dim_multiplier=hidden_dim_multiplier, num_heads=num_heads, dropout=dropout))
        self.output_normalization = normalization(hidden_dim)
        self.output_linear = nn.Linear(in_features=hidden_dim, out_features=output_dim)

    def set_checkpoint(self, aktif: bool):
        for m in self.residual_modules:
            m.checkpoint = bool(aktif)

    def forward(self, g, x):
        if x.is_sparse:   # seyrek (bag-of-words) girdi: x @ W^T + b ile matematiksel olarak aynı, yalnız hız
            x = torch.sparse.mm(x, self.input_linear.weight.t()) + self.input_linear.bias
        else:
            x = self.input_linear(x)
        x = self.dropout(x)
        x = self.act(x)
        for residual_module in self.residual_modules:
            x = residual_module(g, x)
        x = self.output_normalization(x)
        return self.output_linear(x).squeeze(1)


def get_parameter_groups(model):
    """utils.get_parameter_groups (wd=0 iken etkisiz; birebirlik için korunur)."""
    no_wd = ["bias", "normalization", "label_embeddings"]
    return [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_wd)]},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_wd)], "weight_decay": 0},
    ]
