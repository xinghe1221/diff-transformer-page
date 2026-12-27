# -*- coding: utf-8 -*-
"""
Controlled 125M-parameter language modeling reproduction and deep ablation suite
for Differential Transformer (ICLR 2025, arXiv:2410.05258v2).

Four parameter-matched 12-layer decoder-only variants (~124M parameters,
Pre-RMSNorm + SwiGLU + RoPE, d_model=768, d_ff=2048, vocab_size=50304, tied weights):
  1. standard      : Standard MHA (h=12, d=64) via fused Flash SDPA
  2. diff_full     : Differential MHA (h=6, d=64, V=128) with Eq. (2) lambda,
                     head-wise GroupNorm, and (1 - lambda_init) gradient alignment
  3. diff_no_gn    : Ablation removing head-wise GroupNorm (Table 6)
  4. diff_no_scale : Ablation removing (1 - lambda_init) scaling (Appendix G)

Supports 2-GPU DDP + BF16 + FlashDiffAttn_2 (splitting V into [V1, V2] so all four
calls execute on native FlashAttention SDPA kernels with exact mathematical equivalence).
"""

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

# ==================== 1. Core Transformer Components ====================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(orig_dtype)


def build_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0, device=None, dtype=torch.float32):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D/2]
    T = x.size(2)
    c = cos[:T].view(1, 1, T, -1).to(x.dtype)
    s = sin[:T].view(1, 1, T, -1).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def dynamic_absmax_quantize(x: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 16:
        return x
    qmax = (1 << (bits - 1)) - 1
    amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / qmax
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


def lambda_init_fn(layer_idx_1based: int) -> float:
    return 0.8 - 0.6 * math.exp(-0.3 * (layer_idx_1based - 1))


# ==================== 2. Attention Modules ====================

class StandardAttention(nn.Module):
    def __init__(self, d_model: int = 768, num_heads: int = 12, head_dim: int = 64):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.wq = nn.Linear(d_model, num_heads * head_dim, bias=False)
        self.wk = nn.Linear(d_model, num_heads * head_dim, bias=False)
        self.wv = nn.Linear(d_model, num_heads * head_dim, bias=False)
        self.wo = nn.Linear(num_heads * head_dim, d_model, bias=False)
        self.wo._is_residual_proj = True

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eval_record: bool = False,
        logit_bits: int = 32,
        record_attn: bool = False,
    ):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        info = None
        if not eval_record and logit_bits >= 16 and not record_attn:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            if eval_record:
                # Store non-masked logits magnitudes for outlier statistics
                valid_abs = scores.masked_fill(mask, 0.0).abs()
                info = {"logits_abs": valid_abs}
            if logit_bits < 16:
                scores_masked = scores.masked_fill(mask, 0.0)
                scores_q = dynamic_absmax_quantize(scores_masked, logit_bits)
                scores = scores_q.masked_fill(mask, float("-inf"))
            else:
                scores = scores.masked_fill(mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            if record_attn:
                if info is None:
                    info = {}
                info["attn"] = attn.detach()
            out = torch.matmul(attn.to(v.dtype), v)

        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out), info


class DifferentialAttention(nn.Module):
    def __init__(
        self,
        d_model: int = 768,
        num_heads: int = 6,
        head_dim: int = 64,
        layer_idx_1based: int = 1,
        use_group_norm: bool = True,
        use_scaling: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.use_group_norm = use_group_norm
        self.use_scaling = use_scaling
        self.lambda_init = lambda_init_fn(layer_idx_1based)

        # Exact parameter match with StandardAttention (h_diff = h_std / 2, V dim = 2 * head_dim)
        self.wq = nn.Linear(d_model, 2 * num_heads * head_dim, bias=False)
        self.wk = nn.Linear(d_model, 2 * num_heads * head_dim, bias=False)
        self.wv = nn.Linear(d_model, 2 * num_heads * head_dim, bias=False)
        self.wo = nn.Linear(2 * num_heads * head_dim, d_model, bias=False)
        self.wo._is_residual_proj = True

        # Eq. (2) learnable lambda vectors shared across heads within a layer
        self.lambda_q1 = nn.Parameter(torch.zeros(head_dim).normal_(mean=0.0, std=0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(head_dim).normal_(mean=0.0, std=0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(head_dim).normal_(mean=0.0, std=0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(head_dim).normal_(mean=0.0, std=0.1))

        if use_group_norm:
            self.subln = RMSNorm(2 * head_dim, eps=1e-5, elementwise_affine=True)
        else:
            self.subln = None

    def compute_lambda(self) -> torch.Tensor:
        l1 = torch.sum(self.lambda_q1.float() * self.lambda_k1.float(), dim=-1)
        l2 = torch.sum(self.lambda_q2.float() * self.lambda_k2.float(), dim=-1)
        return torch.exp(l1) - torch.exp(l2) + self.lambda_init

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eval_record: bool = False,
        logit_bits: int = 32,
        record_attn: bool = False,
    ):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, 2 * self.num_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, 2 * self.num_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        q1, q2 = q.view(B, self.num_heads, 2, T, self.head_dim).unbind(dim=2)
        k1, k2 = k.view(B, self.num_heads, 2, T, self.head_dim).unbind(dim=2)
        v = self.wv(x).view(B, T, self.num_heads, 2 * self.head_dim).transpose(1, 2)

        lam = self.compute_lambda()
        info = None

        if not eval_record and logit_bits >= 16 and not record_attn:
            # FlashDiffAttn_2: split V into [V1, V2] so all 4 calls use fused Flash SDPA exactly
            v1, v2 = v.chunk(2, dim=-1)
            a11 = F.scaled_dot_product_attention(q1, k1, v1, is_causal=True)
            a12 = F.scaled_dot_product_attention(q1, k1, v2, is_causal=True)
            a21 = F.scaled_dot_product_attention(q2, k2, v1, is_causal=True)
            a22 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True)
            lam_cast = lam.to(a11.dtype)
            out = torch.cat([a11 - lam_cast * a21, a12 - lam_cast * a22], dim=-1)
        else:
            s1 = torch.matmul(q1.float(), k1.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            s2 = torch.matmul(q2.float(), k2.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            if eval_record:
                abs1 = s1.masked_fill(mask, 0.0).abs()
                abs2 = s2.masked_fill(mask, 0.0).abs()
                info = {"logits_abs": torch.maximum(abs1, abs2)}
            if logit_bits < 16:
                s1 = dynamic_absmax_quantize(s1.masked_fill(mask, 0.0), logit_bits).masked_fill(mask, float("-inf"))
                s2 = dynamic_absmax_quantize(s2.masked_fill(mask, 0.0), logit_bits).masked_fill(mask, float("-inf"))
            else:
                s1 = s1.masked_fill(mask, float("-inf"))
                s2 = s2.masked_fill(mask, float("-inf"))
            a1 = F.softmax(s1, dim=-1)
            a2 = F.softmax(s2, dim=-1)
            adiff = a1 - lam * a2
            if record_attn:
                if info is None:
                    info = {}
                info["attn"] = adiff.detach()
                info["a1"] = a1.detach()
                info["a2"] = a2.detach()
                info["lambda"] = float(lam.detach().item())
            out = torch.matmul(adiff.to(v.dtype), v)

        if self.subln is not None:
            out = self.subln(out)
        if self.use_scaling:
            out = out * (1.0 - self.lambda_init)

        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out), info


class SwiGLU(nn.Module):
    def __init__(self, d_model: int = 768, d_ff: int = 2048):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.w_down._is_residual_proj = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, layer_idx_1based: int, mode: str):
        super().__init__()
        self.norm1 = RMSNorm(d_model, eps=1e-5)
        if mode == "standard":
            self.attn = StandardAttention(d_model=d_model, num_heads=12, head_dim=64)
        elif mode == "diff_full":
            self.attn = DifferentialAttention(
                d_model=d_model, num_heads=6, head_dim=64,
                layer_idx_1based=layer_idx_1based, use_group_norm=True, use_scaling=True,
            )
        elif mode == "diff_no_gn":
            self.attn = DifferentialAttention(
                d_model=d_model, num_heads=6, head_dim=64,
                layer_idx_1based=layer_idx_1based, use_group_norm=False, use_scaling=True,
            )
        elif mode == "diff_no_scale":
            self.attn = DifferentialAttention(
                d_model=d_model, num_heads=6, head_dim=64,
                layer_idx_1based=layer_idx_1based, use_group_norm=True, use_scaling=False,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")
        self.norm2 = RMSNorm(d_model, eps=1e-5)
        self.mlp = SwiGLU(d_model=d_model, d_ff=d_ff)

    def forward(self, x, cos, sin, eval_record=False, logit_bits=32, record_attn=False):
        a_out, info = self.attn(self.norm1(x), cos, sin, eval_record=eval_record, logit_bits=logit_bits, record_attn=record_attn)
        x = x + a_out
        x = x + self.mlp(self.norm2(x))
        return x, info


class LM125M(nn.Module):
    def __init__(
        self,
        vocab_size: int = 50304,
        d_model: int = 768,
        d_ff: int = 2048,
        n_layers: int = 12,
        max_seq_len: int = 2048,
        mode: str = "standard",
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.mode = mode
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([TransformerBlock(d_model, d_ff, i + 1, mode) for i in range(n_layers)])
        self.final_norm = RMSNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        cos, sin = build_rope_cache(max_seq_len, 64, base=10000.0)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        for m in self.modules():
            if isinstance(m, nn.Linear) and getattr(m, "_is_residual_proj", False):
                nn.init.normal_(m.weight, mean=0.0, std=res_std)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, eval_record: bool = False, logit_bits: int = 32, record_attn: bool = False):
        B, T = idx.shape
        x = self.tok_emb(idx)
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        records = [] if (eval_record or record_attn) else None
        for layer in self.layers:
            x, info = layer(x, cos, sin, eval_record=eval_record, logit_bits=logit_bits, record_attn=record_attn)
            if records is not None:
                records.append({"hidden_abs": x.detach().float().abs(), "info": info})
        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits, records

    def get_layer_lambdas(self):
        if self.mode == "standard":
            return []
        return [round(float(layer.attn.compute_lambda().detach().item()), 4) for layer in self.layers]


# ==================== 3. Data Loading & AR-Hit Mask ====================

class TokenMemmapLoader:
    def __init__(self, path: str, seq_len: int, seed: int = 42, rank: int = 0, world_size: int = 1):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.n_tokens = len(self.data)
        self.seq_len = seq_len
        self.rng = np.random.RandomState(seed + 1009 * rank)
        self.max_start = self.n_tokens - seq_len - 2

    def next_batch(self, batch_size: int, device: torch.device):
        ix = self.rng.randint(0, self.max_start, size=(batch_size,))
        x = np.stack([self.data[i : i + self.seq_len].astype(np.int64) for i in ix])
        y = np.stack([self.data[i + 1 : i + 1 + self.seq_len].astype(np.int64) for i in ix])
        return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


def compute_ar_hit_mask_np(x_batch: np.ndarray, y_batch: np.ndarray) -> np.ndarray:
    """
    Table 6 / Zoology style AR-Hit token mask:
    position t is AR-Hit iff the bigram (x_{t}, y_{t}) already occurred strictly earlier
    in the same context window (s < t), and y_t != x_t (non-trivial recall).
    """
    B, T = x_batch.shape
    mask = np.zeros((B, T), dtype=bool)
    for b in range(B):
        seen_bigrams = set()
        xb = x_batch[b]
        yb = y_batch[b]
        for t in range(T):
            pair = (int(xb[t]), int(yb[t]))
            if pair in seen_bigrams and pair[0] != pair[1]:
                mask[b, t] = True
            if t > 0:
                seen_bigrams.add((int(xb[t - 1]), int(xb[t])))
    return mask


# ==================== 4. Five Paper-Grade Evaluation Suites ====================

@torch.no_grad()
def eval_val_and_ar(model: LM125M, val_data: np.memmap, seq_len: int, n_seqs: int, batch_size: int, device: torch.device, compute_ar: bool = True, logit_bits: int = 32):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    ar_loss_sum = 0.0
    ar_cnt = 0
    oth_loss_sum = 0.0
    oth_cnt = 0

    stride = (len(val_data) - seq_len - 2) // max(1, n_seqs)
    starts = [i * max(1, stride) for i in range(n_seqs)]
    for i in range(0, n_seqs, batch_size):
        chunk = starts[i : i + batch_size]
        x_np = np.stack([val_data[s : s + seq_len].astype(np.int64) for s in chunk])
        y_np = np.stack([val_data[s + 1 : s + 1 + seq_len].astype(np.int64) for s in chunk])
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, eval_record=False, logit_bits=logit_bits)
        losses = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none").view(x.size(0), seq_len)

        total_loss += float(losses.sum().item())
        total_tokens += losses.numel()

        if compute_ar:
            ar_mask = compute_ar_hit_mask_np(x_np, y_np)
            l_np = losses.cpu().numpy()
            ar_vals = l_np[ar_mask]
            oth_vals = l_np[~ar_mask]
            ar_loss_sum += float(ar_vals.sum())
            ar_cnt += int(ar_vals.size)
            oth_loss_sum += float(oth_vals.sum())
            oth_cnt += int(oth_vals.size)

    mean_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(mean_loss, 20.0))
    res = {"val_loss": round(mean_loss, 4), "val_ppl": round(ppl, 3)}
    if compute_ar:
        res["ar_hit_loss"] = round(ar_loss_sum / max(1, ar_cnt), 4)
        res["ar_hit_ppl"] = round(math.exp(min(ar_loss_sum / max(1, ar_cnt), 20.0)), 3)
        res["others_loss"] = round(oth_loss_sum / max(1, oth_cnt), 4)
        res["ar_hit_frac"] = round(ar_cnt / max(1, total_tokens), 4)
    return res


@torch.no_grad()
def eval_position_nll(model: LM125M, val_data: np.memmap, eval_len: int = 2048, n_seqs: int = 128, batch_size: int = 4, bucket_size: int = 128, device: torch.device = None):
    model.eval()
    n_buckets = eval_len // bucket_size
    bucket_sums = np.zeros(n_buckets, dtype=np.float64)
    bucket_cnts = np.zeros(n_buckets, dtype=np.int64)

    stride = (len(val_data) - eval_len - 2) // max(1, n_seqs)
    starts = [i * max(1, stride) for i in range(n_seqs)]
    for i in range(0, n_seqs, batch_size):
        chunk = starts[i : i + batch_size]
        x_np = np.stack([val_data[s : s + eval_len].astype(np.int64) for s in chunk])
        y_np = np.stack([val_data[s + 1 : s + 1 + eval_len].astype(np.int64) for s in chunk])
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
        losses = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none").view(x.size(0), eval_len).cpu().numpy()
        for b in range(n_buckets):
            sl = losses[:, b * bucket_size : (b + 1) * bucket_size]
            bucket_sums[b] += float(sl.sum())
            bucket_cnts[b] += int(sl.size)

    labels = [f"{b*bucket_size}-{(b+1)*bucket_size}" for b in range(n_buckets)]
    nlls = [round(float(bucket_sums[b] / max(1, bucket_cnts[b])), 4) for b in range(n_buckets)]
    return {"eval_len": eval_len, "bucket_size": bucket_size, "bucket_labels": labels, "nll": nlls}


@torch.no_grad()
def eval_outliers(model: LM125M, val_data: np.memmap, seq_len: int = 1024, n_seqs: int = 64, device: torch.device = None):
    model.eval()
    logit_topk = []
    hidden_topk = []
    logit_meds = []
    hidden_meds = []

    stride = (len(val_data) - seq_len - 2) // max(1, n_seqs)
    starts = [i * max(1, stride) for i in range(n_seqs)]
    for s in starts:
        x_np = val_data[s : s + seq_len].astype(np.int64)[None, :]
        x = torch.from_numpy(x_np).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, records = model(x, eval_record=True)
        for rec in records:
            h_abs = rec["hidden_abs"].float().flatten()
            l_abs = rec["info"]["logits_abs"].float().flatten()
            hk = torch.topk(h_abs, k=min(100, h_abs.numel())).values.cpu().numpy()
            lk = torch.topk(l_abs, k=min(100, l_abs.numel())).values.cpu().numpy()
            hidden_topk.append(hk)
            logit_topk.append(lk)
            # Sample subset for fast median
            hidden_meds.append(float(h_abs[::16].median().item()))
            logit_meds.append(float(l_abs[::256].median().item()))

    all_l = np.sort(np.concatenate(logit_topk))[::-1]
    all_h = np.sort(np.concatenate(hidden_topk))[::-1]
    return {
        "attention_logits": {
            "top1": round(float(all_l[0]), 2),
            "top10": round(float(np.mean(all_l[:10])), 2),
            "top100": round(float(np.mean(all_l[:100])), 2),
            "median": round(float(np.median(logit_meds)), 3),
        },
        "hidden_states": {
            "top1": round(float(all_h[0]), 2),
            "top10": round(float(np.mean(all_h[:10])), 2),
            "top100": round(float(np.mean(all_h[:100])), 2),
            "median": round(float(np.median(hidden_meds)), 3),
        },
    }


@torch.no_grad()
def eval_english_needle_and_attn(model: LM125M, val_docs: list[str], depths=(0.10, 0.25, 0.50, 0.75, 0.90), n_per_depth: int = 40, ctx_tokens: int = 700, device: torch.device = None):
    """
    Real English Passkey / Needle-in-a-Haystack retrieval using clean FineWeb-Edu validation docs.
    Uses a clear natural continuation prompt so a 125M base LM can attend to and copy the embedded code.
    """
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    model.eval()
    rng = random.Random(2025)

    # Pre-tokenize doc pool
    doc_toks = [enc.encode_ordinary(d) for d in val_docs[:250]]

    acc_per_depth = {}
    nll_per_depth = {}
    ans_attn_per_depth = {}
    noise_attn_per_depth = {}

    sample_trace = None
    best_sample_score = -1.0

    # Pool word codes (single GPT-2 token English nouns/numbers for sharp 1-token accuracy measurement)
    words = [
        "cobalt", "falcon", "granite", "harbor", "lantern", "marble", "orchard", "pyramid",
        "quartz", "ribbon", "silver", "timber", "velvet", "willow", "zenith", "anchor",
        "beacon", "copper", "desert", "ember", "forest", "garden", "island", "jungle",
    ]

    for depth in depths:
        d_key = f"{int(depth * 100)}%"
        correct = 0
        nll_sum = 0.0
        ans_scores = []
        noise_scores = []

        for idx in range(n_per_depth):
            code = rng.choice(words)
            needle_str = f"\n\nImportant note: the hidden passkey word is {code}. Remember that {code} is the passkey word.\n\n"
            query_str = "\n\nQuestion: What is the hidden passkey word mentioned earlier in the passage? Answer: The hidden passkey word is"
            target_str = f" {code}"

            needle_ids = enc.encode_ordinary(needle_str)
            query_ids = enc.encode_ordinary(query_str)
            target_ids = enc.encode_ordinary(target_str)
            ans_tok = target_ids[0]

            # Build haystack from real FineWeb-Edu docs
            hay = []
            start_doc = (idx * 3 + int(depth * 100)) % len(doc_toks)
            d_i = 0
            while len(hay) < ctx_tokens:
                hay.extend(doc_toks[(start_doc + d_i) % len(doc_toks)])
                d_i += 1
            hay = hay[:ctx_tokens]

            ins_pos = max(16, min(len(hay) - 16, int(len(hay) * depth)))
            full_ids = hay[:ins_pos] + needle_ids + hay[ins_pos:] + query_ids
            # Locate the answer word occurrences inside needle_ids
            needle_start = ins_pos
            needle_end = ins_pos + len(needle_ids)
            ans_positions = [p for p in range(needle_start, needle_end) if full_ids[p] == ans_tok]
            if not ans_positions:
                ans_positions = [needle_start + len(needle_ids) // 2]

            x = torch.tensor([full_ids], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, records = model(x, eval_record=False, record_attn=True)
            last_logits = logits[0, -1, :].float()
            log_probs = F.log_softmax(last_logits, dim=-1)
            nll_sum += float(-log_probs[ans_tok].item())
            pred_tok = int(last_logits.argmax().item())
            if pred_tok == ans_tok:
                correct += 1

            # Measure attention allocation on answer positions vs. background haystack (last query token)
            # Pick best retrieval head across mid-to-deep layers (layers 4..11) for Table 3 style SNR measurement
            T = x.size(1)
            ans_set = set(ans_positions)
            bg_positions = [p for p in range(0, len(hay) + len(needle_ids)) if p not in ans_set]

            best_ans_val = 0.0
            best_noise_val = 1.0
            for l_idx in range(min(3, len(records)), len(records)):
                attn_map = records[l_idx]["info"]["attn"][0]  # [H, T, T]
                q_rows = attn_map[:, -1, :].float()  # [H, T]
                ans_mass = q_rows[:, ans_positions].sum(dim=-1)  # [H]
                noise_mass = q_rows[:, bg_positions].abs().sum(dim=-1)  # [H]
                h_best = int(ans_mass.argmax().item())
                am = float(ans_mass[h_best].item())
                nm = float(noise_mass[h_best].item())
                if am > best_ans_val:
                    best_ans_val = am
                    best_noise_val = nm

            ans_scores.append(best_ans_val)
            noise_scores.append(best_noise_val)

        acc_per_depth[d_key] = round(correct / max(1, n_per_depth), 4)
        nll_per_depth[d_key] = round(nll_sum / max(1, n_per_depth), 4)
        ans_attn_per_depth[d_key] = round(float(np.mean(ans_scores)), 4)
        noise_attn_per_depth[d_key] = round(float(np.mean(noise_scores)), 4)

    # Export one crisp, human-readable 40-token English retrieval trace for the interactive web sandbox
    code = "silver"
    trace_text = (
        "The coastal observatory recorded calm winds across the northern harbor. "
        "Important note: the hidden passkey word is silver. "
        "Migrating birds passed quietly above the cliff before dusk. "
        "Question: What is the hidden passkey word? Answer: The passkey word is"
    )
    trace_ids = enc.encode_ordinary(trace_text)
    trace_toks = [enc.decode([tid]).replace("\n", " ").strip() or "<sp>" for tid in trace_ids]
    target_tok_id = enc.encode_ordinary(" silver")[0]
    target_indices = [i for i, tid in enumerate(trace_ids) if tid == target_tok_id]

    x_tr = torch.tensor([trace_ids], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, tr_records = model(x_tr, eval_record=False, record_attn=True)

    # Select layer & head with strongest target attention mass
    best_l, best_h, best_s = 0, 0, -1.0
    for l_idx, rec in enumerate(tr_records):
        attn_m = rec["info"]["attn"][0][:, -1, :].float()
        for h_idx in range(attn_m.size(0)):
            sc = float(attn_m[h_idx, target_indices].sum().item()) if target_indices else 0.0
            if sc > best_s:
                best_s = sc
                best_l = l_idx
                best_h = h_idx

    chosen = tr_records[best_l]["info"]
    row_main = [round(float(v), 5) for v in chosen["attn"][0, best_h, -1, :].cpu().numpy()]
    sample_trace = {
        "tokens": trace_toks,
        "target_indices": target_indices,
        "target_word": code,
        "layer_idx": best_l + 1,
        "head_idx": best_h,
        "attn_row": row_main,
        "target_attn_sum": round(best_s, 4),
    }
    if "a1" in chosen:
        sample_trace["a1_row"] = [round(float(v), 5) for v in chosen["a1"][0, best_h, -1, :].cpu().numpy()]
        sample_trace["a2_row"] = [round(float(v), 5) for v in chosen["a2"][0, best_h, -1, :].cpu().numpy()]
        sample_trace["learned_lambda"] = round(float(chosen["lambda"]), 4)

    return {
        "depths": [f"{int(d*100)}%" for d in depths],
        "accuracy": acc_per_depth,
        "target_nll": nll_per_depth,
        "answer_attn": ans_attn_per_depth,
        "noise_attn": noise_attn_per_depth,
        "mean_accuracy": round(float(np.mean(list(acc_per_depth.values()))), 4),
        "mean_target_nll": round(float(np.mean(list(nll_per_depth.values()))), 4),
        "mean_answer_attn": round(float(np.mean(list(ans_attn_per_depth.values()))), 4),
        "mean_noise_attn": round(float(np.mean(list(noise_attn_per_depth.values()))), 4),
        "sample_trace": sample_trace,
    }


# ==================== 5. Training & Orchestration ====================

def train_and_eval_mode(mode: str, args, rank: int, world_size: int, device: torch.device):
    out_json = os.path.join(args.results_dir, f"{mode}.json")
    if not args.smoke_test and os.path.exists(out_json) and os.path.getsize(out_json) > 500:
        if rank == 0:
            print(f"[{mode}] Already completed at {out_json}, skipping.", flush=True)
        return

    set_seed(2025)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = LM125M(
        vocab_size=50304, d_model=768, d_ff=2048, n_layers=12, max_seq_len=2048, mode=mode
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    if args.use_compile:
        try:
            train_model = torch.compile(model)
        except Exception as e:
            if rank == 0:
                print(f"[{mode}] torch.compile disabled ({e})", flush=True)
            train_model = model
    else:
        train_model = model

    if world_size > 1:
        ddp_model = DDP(train_model, device_ids=[device.index])
    else:
        ddp_model = train_model

    # Weight decay only on 2D+ matrices (exclude norms and lambda vectors)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True,
    )

    train_loader = TokenMemmapLoader(os.path.join(args.data_dir, "train.bin"), args.seq_len, seed=1337, rank=rank, world_size=world_size)
    val_data = np.memmap(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r")

    total_steps = args.smoke_steps if args.smoke_test else args.total_steps
    warmup_steps = min(200, max(5, total_steps // 20))
    eval_every = max(10, total_steps // 16) if not args.smoke_test else max(1, total_steps // 2)

    if rank == 0:
        print(
            f"\n=== [{mode}] params={n_params:,} | steps={total_steps} | "
            f"mb={args.micro_batch} ga={args.grad_accum} ws={world_size} seq={args.seq_len} "
            f"(tokens/step={args.micro_batch*args.grad_accum*world_size*args.seq_len:,}) ===",
            flush=True,
        )

    history = {"steps": [], "tokens_m": [], "train_loss": [], "val_loss": [], "val_ppl": [], "ar_hit_loss": [], "others_loss": [], "grad_norm": []}
    best_val_loss = float("inf")
    best_ckpt = os.path.join(args.ckpt_dir, f"{mode}_best.pt")
    diverged_step = None
    tokens_per_step = args.micro_batch * args.grad_accum * world_size * args.seq_len

    # Warmup-excluding steady-state throughput timer (starts after step 5)
    t_steady = None
    tok_steady = 0

    t_start = time.time()
    t_log = time.time()
    tok_since_log = 0
    for step in range(1, total_steps + 1):
        # Cosine LR with linear warmup
        if step <= warmup_steps:
            cur_lr = args.lr * step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        model.train()
        opt.zero_grad(set_to_none=True)
        loss_accum = 0.0

        for micro in range(args.grad_accum):
            x, y = train_loader.next_batch(args.micro_batch, device)
            sync_ctx = ddp_model.no_sync() if (world_size > 1 and micro < args.grad_accum - 1) else nullcontext()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = ddp_model(x)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)) / args.grad_accum
                loss.backward()
            loss_accum += float(loss.detach().item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(loss_accum) or not math.isfinite(grad_norm):
            diverged_step = step
            if rank == 0:
                print(f"[{mode}] WARNING: Non-finite loss/grad at step {step} (loss={loss_accum}, gnorm={grad_norm}). Stopping early and keeping best ckpt.", flush=True)
            break
        opt.step()
        tok_since_log += tokens_per_step

        if step == 5:
            t_steady = time.time()
            tok_steady = 0
        elif step > 5:
            tok_steady += tokens_per_step

        if rank == 0 and (step % 20 == 0 or step == 1 or step == total_steps):
            dt = max(1e-6, time.time() - t_log)
            tps = tok_since_log / dt
            st_tps = (tok_steady / max(1e-6, time.time() - t_steady)) if (t_steady and tok_steady > 0) else tps
            mem_gb = torch.cuda.max_memory_allocated(device) / 1e9
            elapsed_m = (time.time() - t_start) / 60.0
            print(
                f"  [{mode}] step {step:4d}/{total_steps} | loss={loss_accum:.4f} | gnorm={grad_norm:.3f} | "
                f"lr={cur_lr:.2e} | {st_tps/1e3:.1f}k tok/s | mem={mem_gb:.1f}G | {elapsed_m:.1f}m",
                flush=True,
            )
            t_log = time.time()
            tok_since_log = 0

        if step == 1 or step % eval_every == 0 or step == total_steps:
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                ev = eval_val_and_ar(model, val_data, args.seq_len, n_seqs=24 if args.smoke_test else 48, batch_size=8, device=device, compute_ar=True)
                history["steps"].append(step)
                history["tokens_m"].append(round(step * tokens_per_step / 1e6, 2))
                history["train_loss"].append(round(loss_accum, 4))
                history["val_loss"].append(ev["val_loss"])
                history["val_ppl"].append(ev["val_ppl"])
                history["ar_hit_loss"].append(ev["ar_hit_loss"])
                history["others_loss"].append(ev["others_loss"])
                history["grad_norm"].append(round(grad_norm, 4))
                print(
                    f"  --> VAL [{mode}] step {step}: loss={ev['val_loss']:.4f} ppl={ev['val_ppl']:.2f} "
                    f"ar_hit={ev['ar_hit_loss']:.4f} others={ev['others_loss']:.4f}",
                    flush=True,
                )
                if not args.smoke_test and ev["val_loss"] < best_val_loss:
                    best_val_loss = ev["val_loss"]
                    os.makedirs(args.ckpt_dir, exist_ok=True)
                    torch.save(model.state_dict(), best_ckpt)
            if world_size > 1:
                dist.barrier()

    train_elapsed = time.time() - t_start

    # Full 5-suite evaluation on rank 0 using final (or best if diverged) weights
    if rank == 0:
        if diverged_step is not None and os.path.exists(best_ckpt):
            print(f"[{mode}] Restoring best checkpoint prior to divergence...", flush=True)
            model.load_state_dict(torch.load(best_ckpt, map_location=device))

        if args.smoke_test:
            print(f"[{mode}] Smoke test complete in {train_elapsed:.1f}s | peak mem={torch.cuda.max_memory_allocated(device)/1e9:.2f} GB", flush=True)
            val_docs = json.load(open(os.path.join(args.data_dir, "val_docs.json"), encoding="utf-8"))
            pos = eval_position_nll(model, val_data, eval_len=2048, n_seqs=4, batch_size=2, device=device)
            outl = eval_outliers(model, val_data, seq_len=1024, n_seqs=2, device=device)
            ndl = eval_english_needle_and_attn(model, val_docs, n_per_depth=2, ctx_tokens=512, device=device)
            q4 = eval_val_and_ar(model, val_data, seq_len=1024, n_seqs=4, batch_size=2, device=device, compute_ar=False, logit_bits=4)
            print(f"[{mode}] Smoke evals OK: pos_buckets={len(pos['nll'])}, top1_logit={outl['attention_logits']['top1']}, needle_acc={ndl['mean_accuracy']}, int4_ppl={q4['val_ppl']}", flush=True)
        else:
            print(f"[{mode}] Running full 5-suite evaluation...", flush=True)
            val_docs = json.load(open(os.path.join(args.data_dir, "val_docs.json"), encoding="utf-8"))

            final_eval = eval_val_and_ar(model, val_data, args.seq_len, n_seqs=200, batch_size=8, device=device, compute_ar=True)
            pos_nll = eval_position_nll(model, val_data, eval_len=2048, n_seqs=128, batch_size=4, device=device)
            outliers = eval_outliers(model, val_data, seq_len=1024, n_seqs=64, device=device)
            needle = eval_english_needle_and_attn(model, val_docs, n_per_depth=40, ctx_tokens=700, device=device)

            quant = {"bits": [32, 8, 6, 4], "val_loss": [], "val_ppl": []}
            for bits in quant["bits"]:
                qv = eval_val_and_ar(model, val_data, seq_len=1024, n_seqs=48, batch_size=4, device=device, compute_ar=False, logit_bits=bits)
                quant["val_loss"].append(qv["val_loss"])
                quant["val_ppl"].append(qv["val_ppl"])

            result = {
                "mode": mode,
                "params": n_params,
                "total_steps": step if diverged_step is None else diverged_step,
                "target_steps": total_steps,
                "tokens_trained": int((step if diverged_step is None else diverged_step) * tokens_per_step),
                "train_minutes": round(train_elapsed / 60.0, 2),
                "avg_tok_per_sec": round((step * tokens_per_step) / max(1.0, train_elapsed), 1),
                "diverged_step": diverged_step,
                "layer_lambdas": model.get_layer_lambdas(),
                "history": history,
                "final_eval": final_eval,
                "position_nll": pos_nll,
                "outliers": outliers,
                "needle_retrieval": needle,
                "quantization": quant,
            }
            os.makedirs(args.results_dir, exist_ok=True)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=True)
            print(f"[{mode}] Saved {out_json} | final_ppl={final_eval['val_ppl']} | ar_hit={final_eval['ar_hit_loss']} | needle_acc={needle['mean_accuracy']}", flush=True)

            # Remove temporary checkpoint immediately to respect disk budget
            if os.path.exists(best_ckpt):
                os.remove(best_ckpt)
                print(f"[{mode}] Deleted temporary checkpoint {best_ckpt}", flush=True)

    if world_size > 1:
        dist.barrier()
    del model, train_model, ddp_model, opt
    torch.cuda.empty_cache()


def aggregate_results(results_dir: str, modes: list[str], args):
    merged = {
        "corpus": "FineWeb-Edu (sample/10BT)",
        "tokenizer": "GPT-2 BPE (vocab=50304 padded)",
        "architecture": {
            "n_layers": 12,
            "d_model": 768,
            "d_ff": 2048,
            "std_heads": 12,
            "diff_heads": 6,
            "head_dim": 64,
            "seq_len": args.seq_len,
            "batch_tokens": args.micro_batch * args.grad_accum * int(os.environ.get("WORLD_SIZE", "1")) * args.seq_len,
            "lr": args.lr,
            "min_lr": args.min_lr,
        },
        "variants": {},
    }
    for m in modes:
        p = os.path.join(results_dir, f"{m}.json")
        if os.path.exists(p):
            merged["variants"][m] = json.load(open(p, encoding="utf-8"))
    out = os.path.join(results_dir, "exp_125m_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=True)
    print(f"Aggregated {len(merged['variants'])} variants -> {out}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--results-dir", default="./results")
    parser.add_argument("--ckpt-dir", default="./ckpts")
    parser.add_argument("--modes", nargs="+", default=["standard", "diff_full", "diff_no_gn", "diff_no_scale"])
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--total-steps", type=int, default=3815)  # ~1.0B tokens at 262,144 tok/step
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--use-compile", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=25)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    for mode in args.modes:
        train_and_eval_mode(mode, args, rank, world_size, device)

    if rank == 0 and not args.smoke_test:
        aggregate_results(args.results_dir, args.modes, args)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
