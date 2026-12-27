# -*- coding: utf-8 -*-
"""
Generate four publication-grade 300-DPI English figures from
assets/exp_125m_results.json for the Differential Transformer project page:
  1. exp_125m_ppl_ar.png         : Validation PPL curves & AR-Hit / Others loss breakdown
  2. exp_125m_pos_nll.png        : Position-wise NLL curve (0->1024 and extrapolation to 2048)
  3. exp_125m_needle_attn.png    : English Passkey/Needle retrieval by depth & Answer vs. Noise attention
  4. exp_125m_outliers_quant.png : Activation logit/hidden outliers & INT8/INT6/INT4 quantized PPL
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9

C_DIFF = "#1D4E89"
C_STD = "#B84A39"
C_NO_GN = "#64748B"
C_NO_SC = "#C68626"
C_GREEN = "#2E7D5B"
C_BG = "#FFFFFF"
C_GRID = "#E2E8F0"
C_INK = "#181C24"
C_MUTED = "#334155"

VARIANT_STYLES = [
    ("diff_full", "DIFF (Full)", C_DIFF, "-", "o", 2.5),
    ("diff_no_scale", "DIFF w/o (1−λ_init)", C_NO_SC, "--", "s", 2.1),
    ("diff_no_gn", "DIFF w/o GroupNorm", C_NO_GN, ":", "d", 2.2),
    ("standard", "Standard Transformer", C_STD, "-", "^", 2.2),
]


def _clean_ax(ax):
    ax.set_facecolor(C_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.55, color=C_GRID)
    ax.tick_params(colors=C_MUTED, labelsize=9.2)


def build_ppl_and_ar_chart(data: dict, out_path: str):
    variants = data["variants"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.55), dpi=300)
    fig.patch.set_facecolor(C_BG)

    # Panel A: Validation PPL convergence vs tokens trained (zoomed after warmup spike for crisp comparison)
    for key, label, col, ls, mk, lw in VARIANT_STYLES:
        if key not in variants:
            continue
        h = variants[key]["history"]
        toks = h["tokens_m"]
        ppls = h["val_ppl"]
        toks_p = toks[2:] if len(toks) > 4 else toks[1:]
        ppls_p = ppls[2:] if len(ppls) > 4 else ppls[1:]
        ax1.plot(toks_p, ppls_p, label=label, color=col, linestyle=ls, marker=mk, markersize=4.0, linewidth=lw)

    _clean_ax(ax1)
    min_ppl = min(min(variants[k]["history"]["val_ppl"]) for k, *_ in VARIANT_STYLES if k in variants)
    ax1.set_ylim(max(30.0, min_ppl * 0.92), 192.0)
    ax1.set_title("Validation Perplexity Convergence (FineWeb-Edu, 125M)", fontsize=11.0, fontweight="bold", color=C_INK, pad=10)
    ax1.set_xlabel("Training Tokens (Millions)", fontsize=9.8, color=C_MUTED)
    ax1.set_ylabel("Validation PPL (lower is better)", fontsize=9.8, color=C_MUTED)
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.4, loc="upper right", bbox_to_anchor=(0.985, 0.985))

    # Add subtle inset showing final 150M-token convergence gap (positioned cleanly below legend)
    inset = ax1.inset_axes([0.45, 0.21, 0.51, 0.37])
    for key, label, col, ls, mk, lw in VARIANT_STYLES:
        if key not in variants:
            continue
        h = variants[key]["history"]
        pairs = [(t, p) for t, p in zip(h["tokens_m"], h["val_ppl"]) if t >= 250]
        if pairs:
            inset.plot([x[0] for x in pairs], [x[1] for x in pairs], color=col, linestyle=ls, marker=mk, markersize=3.2, linewidth=lw * 0.9)
    inset.set_facecolor("#FAFBFD")
    inset.grid(True, linestyle=":", alpha=0.6, color="#CBD5E1")
    inset.tick_params(labelsize=7.5, colors=C_MUTED)
    inset.set_title("Final 260M–419M Tokens (Zoom)", fontsize=7.8, fontweight="bold", color=C_INK, pad=3)

    # Panel B: Final Overall / AR-Hit / Others NLL breakdown (Table 6 style)
    order = [k for k, *_ in VARIANT_STYLES if k in variants]
    short_names = {
        "diff_full": "DIFF\n(Full)",
        "diff_no_scale": "DIFF w/o\n(1−λ_init)",
        "diff_no_gn": "DIFF w/o\nGroupNorm",
        "standard": "Standard\nBaseline",
    }
    x = np.arange(len(order))
    w = 0.255
    ar_vals = [variants[k]["final_eval"]["ar_hit_loss"] for k in order]
    ov_vals = [variants[k]["final_eval"]["val_loss"] for k in order]
    ot_vals = [variants[k]["final_eval"]["others_loss"] for k in order]

    b1 = ax2.bar(x - w, ar_vals, width=w, color=C_GREEN, alpha=0.92, label="AR-Hit Loss (Recall)")
    b2 = ax2.bar(x, ov_vals, width=w, color=C_DIFF, alpha=0.90, label="Overall Val Loss")
    b3 = ax2.bar(x + w, ot_vals, width=w, color=C_NO_GN, alpha=0.82, label="Others Loss")
    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, hv + 0.055, f"{hv:.3f}",
                ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_INK, rotation=0
            )

    _clean_ax(ax2)
    ax2.grid(axis="x", visible=False)
    ax2.set_xticks(x)
    ax2.set_xticklabels([short_names[k] for k in order], fontsize=9.0)
    ax2.set_ylim(0.0, max(ar_vals + ov_vals + ot_vals) * 1.24)
    ax2.set_title("Final Validation Loss Breakdown (AR-Hit vs. Others)", fontsize=11.0, fontweight="bold", color=C_INK, pad=10)
    ax2.set_ylabel("Cross-Entropy NLL (lower is better)", fontsize=9.8, color=C_MUTED)
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.3, loc="upper left", ncol=2)

    fig.tight_layout(pad=1.8)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print("Saved:", out_path)


def build_pos_nll_chart(data: dict, out_path: str):
    variants = data["variants"]
    fig, ax = plt.subplots(figsize=(10.6, 4.3), dpi=300)
    fig.patch.set_facecolor(C_BG)

    all_nlls = []
    bucket_centers = None
    for key, label, col, ls, mk, lw in VARIANT_STYLES:
        if key not in variants:
            continue
        pn = variants[key]["position_nll"]
        nlls = pn["nll"]
        bsize = pn["bucket_size"]
        centers = [(i + 0.5) * bsize for i in range(len(nlls))]
        bucket_centers = centers
        all_nlls.extend(nlls)
        ax.plot(centers, nlls, label=label, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw)

    ymin = max(3.0, min(all_nlls) - 0.22)
    ymax = max(all_nlls) + 0.35
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(0, (bucket_centers[-1] + 64) if bucket_centers else 2048)

    # Mark training context boundary at 1024
    ax.axvline(1024, color="#475569", linestyle="--", linewidth=1.35, alpha=0.88)
    ax.axvspan(1024, (bucket_centers[-1] + 64) if bucket_centers else 2048, color="#F1F5F9", alpha=0.72, zorder=0)
    ax.text(1048, ymax - 0.17, "Extrapolation Beyond Training Length (>1024)", fontsize=8.8, color="#475569", fontweight="bold")
    ax.text(512, ymax - 0.17, "In-Range Training Window (0–1024)", fontsize=8.8, color="#475569", fontweight="bold", ha="center")

    _clean_ax(ax)
    ax.set_xticks([0, 256, 512, 768, 1024, 1280, 1536, 1792, 2048])
    ax.set_title("Position-Wise Negative Log-Likelihood (In-Range 0–1024 & Extrapolation to 2048)", fontsize=11.2, fontweight="bold", color=C_INK, pad=10)
    ax.set_xlabel("Token Position in Context Window", fontsize=9.8, color=C_MUTED)
    ax.set_ylabel("Average NLL (lower is better)", fontsize=9.8, color=C_MUTED)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.8, loc="upper left", bbox_to_anchor=(0.015, 0.87))

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print("Saved:", out_path)


def build_needle_and_attn_chart(data: dict, out_path: str):
    variants = data["variants"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.45), dpi=300)
    fig.patch.set_facecolor(C_BG)

    depths = variants["diff_full"]["needle_retrieval"]["depths"]
    xd = np.arange(len(depths))

    all_t = []
    for key, label, col, ls, mk, lw in VARIANT_STYLES:
        if key not in variants:
            continue
        nr = variants[key]["needle_retrieval"]
        vals = [nr["target_nll"][d] for d in depths]
        all_t.extend(vals)
        ax1.plot(xd, vals, label=label, color=col, linestyle=ls, marker=mk, markersize=5.6, linewidth=lw)

    _clean_ax(ax1)
    ax1.set_xticks(xd)
    ax1.set_xticklabels(depths, fontsize=9.6)
    ax1.set_ylim(max(4.0, min(all_t) - 1.0), max(all_t) + 1.4)
    ax1.set_xlabel("Passkey Depth in English Passage", fontsize=9.8, color=C_MUTED)
    ax1.set_ylabel("Target Passkey NLL (lower is better)", fontsize=9.8, color=C_MUTED)
    ax1.set_title("English Passkey Target NLL by Depth (300 Held-Out Docs)", fontsize=10.9, fontweight="bold", color=C_INK, pad=10)
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5, loc="upper right")

    # Panel B: Mean Answer Span vs Noise Context attention allocation
    order = [k for k, *_ in VARIANT_STYLES if k in variants]
    short_names = {
        "diff_full": "DIFF\n(Full)",
        "diff_no_scale": "DIFF w/o\n(1−λ_init)",
        "diff_no_gn": "DIFF w/o\nGroupNorm",
        "standard": "Standard\nBaseline",
    }
    x = np.arange(len(order))
    w = 0.34
    ans_m = [variants[k]["needle_retrieval"]["mean_answer_attn"] for k in order]
    noi_m = [variants[k]["needle_retrieval"]["mean_noise_attn"] for k in order]

    b1 = ax2.bar(x - w / 2, ans_m, width=w, color=C_GREEN, alpha=0.92, label="Answer Span Attention (higher)")
    b2 = ax2.bar(x + w / 2, noi_m, width=w, color=C_STD, alpha=0.86, label="Noise Context L1 Attention (lower)")
    max_bar = max(ans_m + noi_m)
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, hv + max_bar * 0.022, f"{hv:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_INK)

    _clean_ax(ax2)
    ax2.grid(axis="x", visible=False)
    ax2.set_xticks(x)
    ax2.set_xticklabels([short_names[k] for k in order], fontsize=9.0)
    ax2.set_ylim(0, max_bar * 1.32)
    ax2.set_ylabel("Mean Attention Mass (Best Retrieval Head)", fontsize=9.8, color=C_MUTED)
    ax2.set_title("Answer vs. Noise Context Attention Allocation", fontsize=10.9, fontweight="bold", color=C_INK, pad=10)
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.3, loc="upper center", ncol=1)

    fig.tight_layout(pad=1.8)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print("Saved:", out_path)


def build_outliers_and_quant_chart(data: dict, out_path: str):
    variants = data["variants"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.45), dpi=300)
    fig.patch.set_facecolor(C_BG)

    cats = ["Top-1", "Top-10", "Top-100", "Median"]
    s_out = variants["standard"]["outliers"]["attention_logits"]
    d_out = variants["diff_full"]["outliers"]["attention_logits"]
    gn_out = variants["diff_no_gn"]["outliers"]["attention_logits"]
    s_vals = [s_out["top1"], s_out["top10"], s_out["top100"], s_out["median"]]
    d_vals = [d_out["top1"], d_out["top10"], d_out["top100"], d_out["median"]]
    g_vals = [gn_out["top1"], gn_out["top10"], gn_out["top100"], gn_out["median"]]

    x = np.arange(len(cats))
    w = 0.255
    b1 = ax1.bar(x - w, s_vals, width=w, color=C_STD, alpha=0.88, label="Standard Transformer")
    b2 = ax1.bar(x, d_vals, width=w, color=C_DIFF, alpha=0.92, label="DIFF (Full)")
    b3 = ax1.bar(x + w, g_vals, width=w, color=C_NO_GN, alpha=0.82, label="DIFF w/o GroupNorm")
    max_y = max(s_vals + d_vals + g_vals)
    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, hv + max_y * 0.018, f"{hv:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_INK)

    _clean_ax(ax1)
    ax1.grid(axis="x", visible=False)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.6)
    ax1.set_ylim(0, max_y * 1.24)
    ax1.set_ylabel("Absolute Attention Logit Magnitude", fontsize=9.8, color=C_MUTED)
    ax1.set_title("Attention Logit Outliers (125M, FineWeb-Edu)", fontsize=11.0, fontweight="bold", color=C_INK, pad=10)
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.4, loc="upper right")

    bits_labels = ["FP32", "INT8", "INT6", "INT4"]
    xq = np.arange(len(bits_labels))
    all_q = []
    for key, label, col, ls, mk, lw in VARIANT_STYLES:
        if key not in variants:
            continue
        ppls = variants[key]["quantization"]["val_ppl"]
        all_q.extend(ppls)
        ax2.plot(xq, ppls, label=label, color=col, linestyle=ls, marker=mk, markersize=6.0, linewidth=lw)

    # Clean non-overlapping end labels at INT4 (x=3)
    int4_items = sorted(
        [(variants[k]["quantization"]["val_ppl"][-1], k, col) for k, _, col, *_ in VARIANT_STYLES if k in variants],
        key=lambda t: t[0],
    )
    used_y = []
    min_gap = (max(all_q) - min(all_q)) * 0.11 + 0.06
    for val, k, col in int4_items:
        y_pos = val
        while any(abs(y_pos - uy) < min_gap for uy in used_y):
            y_pos += min_gap
        used_y.append(y_pos)
        ax2.annotate(
            f"{val:.2f}", (3, val), xytext=(3.08, y_pos),
            fontsize=8.0, fontweight="bold", color=col, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.6) if abs(y_pos - val) > 0.04 else None
        )

    _clean_ax(ax2)
    ax2.set_xticks(xq)
    ax2.set_xticklabels(bits_labels, fontsize=9.8)
    ax2.set_xlim(-0.2, 3.45)
    pad = max(0.25, (max(all_q) - min(all_q)) * 0.25)
    ax2.set_ylim(min(all_q) - pad * 0.65, max(all_q) + pad * 1.15)
    ax2.set_xlabel("Attention Logits Quantization Precision", fontsize=9.8, color=C_MUTED)
    ax2.set_ylabel("Validation PPL (lower is better)", fontsize=9.8, color=C_MUTED)
    ax2.set_title("Dynamic Absmax Quantization Robustness (PPL)", fontsize=11.0, fontweight="bold", color=C_INK, pad=10)
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.3, loc="upper left")

    fig.tight_layout(pad=1.8)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print("Saved:", out_path)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    assets_dir = os.path.abspath(os.path.join(script_dir, "..", "assets"))
    json_path = os.path.join(assets_dir, "exp_125m_results.json")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    build_ppl_and_ar_chart(data, os.path.join(assets_dir, "exp_125m_ppl_ar.png"))
    build_pos_nll_chart(data, os.path.join(assets_dir, "exp_125m_pos_nll.png"))
    build_needle_and_attn_chart(data, os.path.join(assets_dir, "exp_125m_needle_attn.png"))
    build_outliers_and_quant_chart(data, os.path.join(assets_dir, "exp_125m_outliers_quant.png"))


if __name__ == "__main__":
    main()
