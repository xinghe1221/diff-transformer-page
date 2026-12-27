# -*- coding: utf-8 -*-
"""
Differential Transformer (ICLR 2025) controlled reproduction and ablation script.

Implements Eq. (1)-(5), Table 6 (associative recall), and Section 3.4 / 3.7 evaluations
across 5 parameter-matched variants (~792K params, d_model=128, L=4, h_std=4 / h_diff=2, d=32):
  1. standard        : Pre-RMSNorm + SwiGLU + RoPE baseline
  2. diff_full       : Differential Attention with Eq. (2) lambda, GroupNorm, and (1 - lambda_init) scaling
  3. diff_no_gn      : Ablation removing head-wise GroupNorm (Table 6)
  4. diff_no_scale   : Extended ablation removing (1 - lambda_init) scaling (Appendix G)
  5. diff_scalar_lam : Extended ablation using direct scalar lambda instead of Eq. (2)
"""

import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================== 1. Core Model Components ====================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        out = x * norm
        return out * self.weight if self.weight is not None else out


def precompute_rope(seq_len: int, head_dim: int, base: float = 10000.0, device=DEVICE):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    N = x.shape[2]
    c = cos[:N].unsqueeze(0).unsqueeze(0)
    s = sin[:N].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        hidden = int(round((8 * d_model / 3) / 16) * 16)
        self.wg = nn.Linear(d_model, hidden, bias=False)
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.wg(x)) * self.w1(x))


def quantize_absmax_dynamic(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-token symmetric dynamic absmax quantization (Paper Section 3.7)."""
    if bits >= 16:
        return x
    qmax = (1 << (bits - 1)) - 1
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


# ==================== 2. Attention Modules ====================
class StandardAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.last_stats = {}

    def forward(self, x, cos, sin, causal_mask, record: bool = False, logit_bits: int = 32):
        B, N, C = x.shape
        q = apply_rope(self.wq(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(self.wk(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.wv(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if logit_bits < 16:
            logits = quantize_absmax_dynamic(logits, logit_bits)
        attn = F.softmax(logits.masked_fill(causal_mask[:N, :N], float("-inf")), dim=-1)

        if record:
            valid = logits.masked_select(~causal_mask[:N, :N]).abs()
            self.last_stats = {"attn": attn.detach().cpu(), "logits_abs": valid.detach().cpu()}

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, C)
        return self.wo(out)


class DifferentialAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        layer_idx: int,
        use_groupnorm: bool = True,
        use_scale_1m_lam: bool = True,
        use_reparam_lambda: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.d = d_model // (2 * num_heads)
        self.v_dim = 2 * self.d
        self.use_scale_1m_lam = use_scale_1m_lam
        self.use_reparam_lambda = use_reparam_lambda

        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * (layer_idx - 1))
        if use_reparam_lambda:
            self.lambda_q1 = nn.Parameter(torch.zeros(self.d).normal_(0.0, 0.1))
            self.lambda_k1 = nn.Parameter(torch.zeros(self.d).normal_(0.0, 0.1))
            self.lambda_q2 = nn.Parameter(torch.zeros(self.d).normal_(0.0, 0.1))
            self.lambda_k2 = nn.Parameter(torch.zeros(self.d).normal_(0.0, 0.1))
        else:
            self.lambda_scalar = nn.Parameter(torch.tensor(self.lambda_init, dtype=torch.float32))

        self.subln = RMSNorm(self.v_dim, eps=1e-5, elementwise_affine=True) if use_groupnorm else nn.Identity()
        self.last_stats = {}

    def get_lambda(self) -> torch.Tensor:
        if self.use_reparam_lambda:
            return torch.exp((self.lambda_q1 * self.lambda_k1).sum()) - torch.exp((self.lambda_q2 * self.lambda_k2).sum()) + self.lambda_init
        return self.lambda_scalar

    def forward(self, x, cos, sin, causal_mask, record: bool = False, logit_bits: int = 32):
        B, N, C = x.shape
        q = apply_rope(self.wq(x).view(B, N, 2 * self.num_heads, self.d).transpose(1, 2), cos, sin)
        k = apply_rope(self.wk(x).view(B, N, 2 * self.num_heads, self.d).transpose(1, 2), cos, sin)
        v = self.wv(x).view(B, N, self.num_heads, self.v_dim).transpose(1, 2)

        q = q.view(B, self.num_heads, 2, N, self.d)
        k = k.view(B, self.num_heads, 2, N, self.d)
        q1, q2, k1, k2 = q[:, :, 0], q[:, :, 1], k[:, :, 0], k[:, :, 1]

        logits1 = torch.matmul(q1, k1.transpose(-2, -1)) / math.sqrt(self.d)
        logits2 = torch.matmul(q2, k2.transpose(-2, -1)) / math.sqrt(self.d)
        if logit_bits < 16:
            logits1 = quantize_absmax_dynamic(logits1, logit_bits)
            logits2 = quantize_absmax_dynamic(logits2, logit_bits)

        mask = causal_mask[:N, :N]
        a1 = F.softmax(logits1.masked_fill(mask, float("-inf")), dim=-1)
        a2 = F.softmax(logits2.masked_fill(mask, float("-inf")), dim=-1)
        lam = self.get_lambda()
        diff_attn = a1 - lam * a2

        if record:
            v1 = logits1.masked_select(~mask).abs()
            v2 = logits2.masked_select(~mask).abs()
            self.last_stats = {
                "a1": a1.detach().cpu(),
                "a2": a2.detach().cpu(),
                "attn": diff_attn.detach().cpu(),
                "lambda": float(lam.detach().cpu().item()),
                "logits_abs": torch.cat([v1, v2]).detach().cpu(),
            }

        out = self.subln(torch.matmul(diff_attn, v))
        if self.use_scale_1m_lam:
            out = out * (1.0 - self.lambda_init)
        return self.wo(out.transpose(1, 2).contiguous().view(B, N, C))


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, mode: str, layer_idx: int, num_heads_std: int = 4):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        if mode == "standard":
            self.attn = StandardAttention(d_model, num_heads=num_heads_std)
        else:
            self.attn = DifferentialAttention(
                d_model,
                num_heads=num_heads_std // 2,
                layer_idx=layer_idx,
                use_groupnorm=(mode != "diff_no_gn"),
                use_scale_1m_lam=(mode != "diff_no_scale"),
                use_reparam_lambda=(mode != "diff_scalar_lam"),
            )
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model)

    def forward(self, x, cos, sin, mask, record=False, logit_bits=32):
        x = x + self.attn(self.norm1(x), cos, sin, mask, record=record, logit_bits=logit_bits)
        x = x + self.ffn(self.norm2(x))
        return x


class MiniLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 4, num_heads_std: int = 4, max_len: int = 256, mode: str = "diff_full"):
        super().__init__()
        self.mode = mode
        self.d_model = d_model
        self.head_dim = d_model // num_heads_std
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([DecoderBlock(d_model, mode=mode, layer_idx=i + 1, num_heads_std=num_heads_std) for i in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)
        self.head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(max_len, self.head_dim, device=DEVICE)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self.register_buffer("causal_mask", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool, device=DEVICE), diagonal=1))

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, record: bool = False, logit_bits: int = 32):
        x = self.tok_emb(idx)
        hidden_abs = []
        for layer in self.layers:
            x = layer(x, self.cos, self.sin, self.causal_mask, record=record, logit_bits=logit_bits)
            if record:
                hidden_abs.append(x.detach().abs().cpu())
        return self.head(self.norm(x)), hidden_abs


# ==================== 3. Vectorized Noisy-MQAR Benchmark ====================
# Vocab (96): 0=<BOS>, 1=<SEP>, 2..25=24 Keys, 26..49=24 Values, 50..95=46 Distractor/Noise tokens
BOS_ID, SEP_ID = 0, 1
KEY_START, NUM_KEYS = 2, 24
VAL_START, NUM_VALS = 26, 24
NOISE_START, VOCAB_SIZE = 50, 96


def generate_mqar_batch(batch_size: int, seq_len: int = 96, num_kv: int = 8, target_depth: float | None = None):
    """
    Fully fast Noisy Multi-Query Associative Recall:
      <BOS> [noisy haystack with `num_kv` (Key, Val) pairs] <SEP> [shuffled query Key_j, Val_j ...]
    Model predicts Val_j right at each query Key_j position (causal LM associative recall).
    """
    num_queries = num_kv
    query_len = 2 * num_queries
    ctx_len = seq_len - 2 - query_len
    assert ctx_len >= 2 * num_kv + 2

    x = np.random.randint(NOISE_START, VOCAB_SIZE, size=(batch_size, seq_len), dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    x[:, 0] = BOS_ID
    x[:, 1 + ctx_len] = SEP_ID

    # Inject mild confuser values into haystack
    conf_mask = np.random.rand(batch_size, ctx_len) < 0.15
    conf_vals = np.random.randint(VAL_START, VAL_START + NUM_VALS, size=(batch_size, ctx_len))
    x[:, 1 : 1 + ctx_len] = np.where(conf_mask, conf_vals, x[:, 1 : 1 + ctx_len])

    # Vectorized sampling of distinct keys, values, and non-overlapping even slots
    keys = np.argsort(np.random.rand(batch_size, NUM_KEYS), axis=1)[:, :num_kv] + KEY_START
    vals = np.argsort(np.random.rand(batch_size, NUM_VALS), axis=1)[:, :num_kv] + VAL_START
    n_slots = ctx_len // 2
    slot_ids = np.sort(np.argsort(np.random.rand(batch_size, n_slots), axis=1)[:, :num_kv], axis=1)
    q_perm = np.argsort(np.random.rand(batch_size, num_kv), axis=1)

    if target_depth is not None:
        des_slot = max(0, min(n_slots - 1, int(round(target_depth * (n_slots - 1)))))
        for b in range(batch_size):
            tk = q_perm[b, 0]
            row_slots = slot_ids[b].tolist()
            if des_slot in row_slots:
                j_ex = row_slots.index(des_slot)
                row_slots[j_ex], row_slots[tk] = row_slots[tk], row_slots[j_ex]
            else:
                row_slots[tk] = des_slot
            slot_ids[b] = row_slots

    pos_k = 1 + 2 * slot_ids  # [B, num_kv]
    pos_v = pos_k + 1
    b_idx = np.arange(batch_size)[:, None]
    x[b_idx, pos_k] = keys
    x[b_idx, pos_v] = vals

    first_q_idx = 1 + ctx_len + 1
    q_positions = first_q_idx + 2 * np.arange(num_queries)[None, :]  # [1, num_kv]
    q_keys = keys[b_idx, q_perm]
    q_vals = vals[b_idx, q_perm]
    x[b_idx, q_positions] = q_keys
    x[b_idx, q_positions + 1] = q_vals
    y[b_idx, q_positions] = q_vals

    first_q_kv_pos = np.stack([pos_k[np.arange(batch_size), q_perm[:, 0]], pos_v[np.arange(batch_size), q_perm[:, 0]]], axis=1)
    return (
        torch.tensor(x, dtype=torch.long, device=DEVICE),
        torch.tensor(y, dtype=torch.long, device=DEVICE),
        first_q_kv_pos,
        first_q_idx,
    )


@torch.no_grad()
def evaluate_mqar(model: MiniLM, seq_len: int, num_kv: int, depth: float | None = None, n_batches: int = 12, batch_size: int = 128, logit_bits: int = 32):
    model.eval()
    correct, total = 0, 0
    for _ in range(n_batches):
        x, y, _, first_q_idx = generate_mqar_batch(batch_size, seq_len=seq_len, num_kv=num_kv, target_depth=depth)
        logits, _ = model(x, record=False, logit_bits=logit_bits)
        if depth is not None:
            pred = logits[:, first_q_idx, :].argmax(dim=-1)
            tgt = y[:, first_q_idx]
            correct += (pred == tgt).sum().item()
            total += tgt.numel()
        else:
            mask = y != -100
            pred = logits.argmax(dim=-1)[mask]
            tgt = y[mask]
            correct += (pred == tgt).sum().item()
            total += tgt.numel()
    return correct / max(1, total)


def train_variant(mode: str, steps: int = 1200, batch_size: int = 128, lr: float = 2.5e-3):
    set_seed(2025)
    model = MiniLM(vocab_size=VOCAB_SIZE, d_model=128, n_layers=4, num_heads_std=4, max_len=256, mode=mode).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)

    history = {"steps": [], "train_loss": [], "val_acc": [], "grad_norm": []}
    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        if step <= 100:
            cur_lr = lr * step / 100.0
        else:
            prog = (step - 100) / max(1, steps - 100)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        cur_len = int(np.random.choice([64, 96, 128]))
        cur_kv = int(np.random.choice([6, 8, 10]))
        x, y, _, _ = generate_mqar_batch(batch_size, seq_len=cur_len, num_kv=cur_kv)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1), ignore_index=-100)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()

        if step in (1, 50, 100) or step % 100 == 0 or step == steps:
            set_seed(999)
            val_acc = evaluate_mqar(model, seq_len=128, num_kv=10, n_batches=6, batch_size=128)
            set_seed(2025 + step)
            history["steps"].append(step)
            history["train_loss"].append(round(float(loss.item()), 4))
            history["val_acc"].append(round(float(val_acc), 4))
            history["grad_norm"].append(round(float(gnorm), 4))

    elapsed = time.time() - t0
    print(f"[{mode:16s}] params={n_params:,} | val_acc(L=128,K=10)={history['val_acc'][-1]*100:.1f}% | loss={history['train_loss'][-1]:.3f} | {elapsed:.1f}s", flush=True)
    return model, n_params, history


@torch.no_grad()
def collect_attention_and_outlier_stats(model: MiniLM, seq_len: int = 128, num_kv: int = 10):
    set_seed(777)
    model.eval()
    all_logits_abs, all_hidden_abs = [], []
    ans_per_depth, noise_per_depth = {}, {}

    depths = [0.10, 0.25, 0.50, 0.75, 0.90]
    for d_ratio in depths:
        x, y, kv_pos, q_idx = generate_mqar_batch(64, seq_len=seq_len, num_kv=num_kv, target_depth=d_ratio)
        _, hidden_abs = model(x, record=True)
        for h in hidden_abs:
            all_hidden_abs.append(h.flatten())
        for lyr in model.layers:
            all_logits_abs.append(lyr.attn.last_stats["logits_abs"].flatten())

        ans_l, noi_l = [], []
        for b in range(x.size(0)):
            kp, vp = int(kv_pos[b, 0]), int(kv_pos[b, 1])
            best_ans, best_noi = -1.0, 1.0
            for lyr in model.layers[1:]:
                att = lyr.attn.last_stats["attn"][b, :, q_idx, : q_idx + 1]
                att_abs = att.abs()
                att_norm = att_abs / (att_abs.sum(dim=-1, keepdim=True) + 1e-8)
                ans_h = att_norm[:, kp] + att_norm[:, vp]
                h_star = int(ans_h.argmax().item())
                a_val = float(ans_h[h_star].item())
                if a_val > best_ans:
                    best_ans = a_val
                    mask = torch.ones(q_idx + 1, dtype=torch.bool)
                    mask[0] = False
                    mask[kp : vp + 1] = False
                    mask[q_idx] = False
                    best_noi = float(att_norm[h_star, mask].sum().item())
            ans_l.append(best_ans)
            noi_l.append(best_noi)
        ans_per_depth[f"{int(d_ratio*100)}%"] = round(float(np.mean(ans_l)), 4)
        noise_per_depth[f"{int(d_ratio*100)}%"] = round(float(np.mean(noi_l)), 4)

    logits_cat = torch.cat(all_logits_abs)
    hidden_cat = torch.cat(all_hidden_abs)
    top_l = torch.topk(logits_cat, k=100).values.numpy()
    top_h = torch.topk(hidden_cat, k=100).values.numpy()
    outliers = {
        "attention_logits": {
            "top1": round(float(top_l[0]), 2),
            "top10": round(float(top_l[9]), 2),
            "top100": round(float(top_l[99]), 2),
            "median": round(float(torch.median(logits_cat).item()), 2),
        },
        "hidden_states": {
            "top1": round(float(top_h[0]), 2),
            "top10": round(float(top_h[9]), 2),
            "top100": round(float(top_h[99]), 2),
            "median": round(float(torch.median(hidden_cat).item()), 2),
        },
    }

    # Extract real 36-token attention trace for interactive web sandbox & 1080p demo video
    set_seed(314)
    sx, sy, skv_pos, sq_idx = generate_mqar_batch(1, seq_len=48, num_kv=6, target_depth=0.45)
    s_logits, _ = model(sx, record=True)
    kp, vp = int(skv_pos[0, 0]), int(skv_pos[0, 1])

    best_info, best_score = None, -1.0
    for li, lyr in enumerate(model.layers):
        st = lyr.attn.last_stats
        att = st["attn"][0, :, sq_idx, : sq_idx + 1]
        att_abs = att.abs()
        att_norm = att_abs / (att_abs.sum(dim=-1, keepdim=True) + 1e-8)
        sc_h = att_norm[:, kp] + att_norm[:, vp]
        hi = int(sc_h.argmax().item())
        if float(sc_h[hi].item()) > best_score:
            best_score = float(sc_h[hi].item())
            best_info = (li + 1, hi, st)

    li, hi, st = best_info
    sample_export = {
        "ctx_len": int(sq_idx + 1),
        "key_pos": kp,
        "val_pos": vp,
        "layer_idx": li,
        "head_idx": hi,
        "pred_correct": bool(int(s_logits[0, sq_idx].argmax().item()) == int(sy[0, sq_idx].item())),
        "attn_row": [round(float(v), 5) for v in st["attn"][0, hi, sq_idx, : sq_idx + 1].numpy()],
    }
    if "a1" in st:
        sample_export["a1_row"] = [round(float(v), 5) for v in st["a1"][0, hi, sq_idx, : sq_idx + 1].numpy()]
        sample_export["a2_row"] = [round(float(v), 5) for v in st["a2"][0, hi, sq_idx, : sq_idx + 1].numpy()]
        sample_export["learned_lambda"] = round(float(st["lambda"]), 4)
        sample_export["layer_lambdas"] = [round(float(lyr.attn.get_lambda().item()), 4) for lyr in model.layers]

    return ans_per_depth, noise_per_depth, outliers, sample_export


def main():
    print("Running DIFF Transformer Zoology-MQAR Reproduction (V3) on:", DEVICE, flush=True)
    variants = ["standard", "diff_full", "diff_no_gn", "diff_no_scale", "diff_scalar_lam"]
    models = {}
    results = {
        "device": str(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"),
        "torch_version": torch.__version__,
        "variants": {},
        "needle_heatmap": {"lengths": [64, 96, 128, 192], "depths": ["10%", "25%", "50%", "75%", "90%"], "standard": {}, "diff_full": {}},
        "multi_needle_count": {"counts": [6, 8, 10, 12, 16], "standard": [], "diff_full": []},
        "quantization": {"bits": [32, 8, 6, 4], "standard": [], "diff_full": []},
        "attention_snr": {},
        "outliers": {},
        "sample_trace": {},
    }

    for mode in variants:
        mdl, n_params, hist = train_variant(mode, steps=1200, batch_size=128, lr=2.5e-3)
        models[mode] = mdl
        results["variants"][mode] = {"params": n_params, "history": hist}

    # 1. Length x Depth Heatmap (including unseen length extrapolation to 192 > 128)
    for m_name in ("standard", "diff_full"):
        for L in results["needle_heatmap"]["lengths"]:
            row = []
            for d_str in results["needle_heatmap"]["depths"]:
                d_val = int(d_str.strip("%")) / 100.0
                set_seed(1234 + L + int(d_val * 100))
                acc = evaluate_mqar(models[m_name], seq_len=L, num_kv=10, depth=d_val, n_batches=8, batch_size=128)
                row.append(round(float(acc), 4))
            results["needle_heatmap"][m_name][str(L)] = row

    # 2. Multi-Needle Scaling (6..16 needles at length 160)
    for m_name in ("standard", "diff_full"):
        for cnt in results["multi_needle_count"]["counts"]:
            set_seed(555 + cnt)
            acc = evaluate_mqar(models[m_name], seq_len=160, num_kv=cnt, n_batches=10, batch_size=128)
            results["multi_needle_count"][m_name].append(round(float(acc), 4))

    # 3. Low-Bit Attention Logits Quantization (FP32 / INT8 / INT6 / INT4)
    for m_name in ("standard", "diff_full"):
        for bits in results["quantization"]["bits"]:
            set_seed(888 + bits)
            acc = evaluate_mqar(models[m_name], seq_len=128, num_kv=10, n_batches=12, batch_size=128, logit_bits=bits)
            results["quantization"][m_name].append(round(float(acc), 4))

    # 4. Attention SNR, Outliers & Real Sample Trace
    for m_name in ("standard", "diff_full"):
        ans_d, noi_d, out_d, sample_d = collect_attention_and_outlier_stats(models[m_name], seq_len=128, num_kv=10)
        results["attention_snr"][m_name] = {"answer": ans_d, "noise": noi_d}
        results["outliers"][m_name] = out_d
        results["sample_trace"][m_name] = sample_d

    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(os.path.join(script_dir, "..", "assets"))
    out_json = os.path.join(out_dir, "exp_repro_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\n=== ALL V3 EXPERIMENTS COMPLETE ===", flush=True)
    print("Needle Heatmap (Std):", results["needle_heatmap"]["standard"], flush=True)
    print("Needle Heatmap (DIFF):", results["needle_heatmap"]["diff_full"], flush=True)
    print("Multi-needle counts (Std vs DIFF):", results["multi_needle_count"], flush=True)
    print("Quantization (Std vs DIFF):", results["quantization"], flush=True)
    print("Outliers (Std vs DIFF):", results["outliers"], flush=True)
    print("Attention SNR (Std vs DIFF):", results["attention_snr"], flush=True)


if __name__ == "__main__":
    main()
