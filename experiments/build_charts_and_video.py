# -*- coding: utf-8 -*-
"""
Generate static figures and the 24s 720p mechanism walkthrough video for the
Differential Transformer project page from assets/exp_repro_results.json:
  1. exp_ablation_curves.png   : Validation accuracy and training loss convergence
  2. exp_needle_heatmap.png    : Context length x depth heatmap and multi-needle scaling
  3. exp_outliers_quant.png    : Attention logit outliers and absmax quantization robustness
  4. diff_attn_demo.mp4        : Three-act walkthrough animation (1280x720, 24fps, 24.0s)
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.path import Path
import matplotlib.patches as mpatches
import imageio.v2 as imageio

# Clean publication-grade sans-serif styling
plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9

C_DIFF = "#1D4E89"
C_DIFF_LIGHT = "#5C8EC4"
C_STD = "#B84A39"
C_STD_SOFT = "#E7B4AC"
C_NO_GN = "#64748B"
C_NO_SC = "#C68626"
C_SCALAR = "#6D5A92"
C_GREEN = "#2E7D5B"
C_BG = "#FFFFFF"
C_GRID = "#E2E8F0"
C_INK = "#181C24"
C_MUTED = "#4A5568"


def build_ablation_chart(data: dict, out_path: str):
    variants = data["variants"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300)
    fig.patch.set_facecolor(C_BG)

    styles = [
        ("diff_full", "DIFF Transformer (Full)", C_DIFF, "-", "o", 2.6),
        ("diff_no_scale", "DIFF w/o (1−λ_init) [Ext.]", C_NO_SC, "--", "s", 2.0),
        ("diff_scalar_lam", "DIFF Direct Scalar λ [Ext.]", C_SCALAR, "-.", "^", 2.0),
        ("diff_no_gn", "DIFF w/o GroupNorm", C_NO_GN, ":", "d", 2.1),
        ("standard", "Standard Transformer", C_STD, "-", "x", 2.2),
    ]

    for key, label, col, ls, mk, lw in styles:
        h = variants[key]["history"]
        steps = h["steps"]
        acc = [v * 100.0 for v in h["val_acc"]]
        loss = h["train_loss"]
        ax1.plot(steps, acc, label=label, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw)
        ax2.plot(steps, loss, label=label, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw)

    for ax in (ax1, ax2):
        ax.set_facecolor(C_BG)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", alpha=0.55, color=C_GRID)
        ax.tick_params(colors="#334155", labelsize=9.5)

    ax1.set_title("Validation Associative Recall Accuracy (L=128, K=10)", fontsize=11.5, fontweight="bold", color=C_INK, pad=10)
    ax1.set_xlabel("Training Steps (~792K Parameter-Matched Models)", fontsize=10, color="#334155")
    ax1.set_ylabel("Retrieval Accuracy (%)", fontsize=10, color="#334155")
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5, loc="lower right")

    ax2.set_title("Training Cross-Entropy Loss Convergence", fontsize=11.5, fontweight="bold", color=C_INK, pad=10)
    ax2.set_xlabel("Training Steps", fontsize=10, color="#334155")
    ax2.set_ylabel("Cross-Entropy Loss (↓ lower is better)", fontsize=10, color="#334155")
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5, loc="upper right")

    fig.tight_layout(pad=1.8)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print("Saved:", out_path)


def build_needle_heatmap_chart(data: dict, out_path: str):
    hm = data["needle_heatmap"]
    lengths = hm["lengths"]
    depths = hm["depths"]

    mat_std = np.array([hm["standard"][str(L)] for L in lengths]) * 100.0
    mat_diff = np.array([hm["diff_full"][str(L)] for L in lengths]) * 100.0

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.3), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.05, 1.15]})
    fig.patch.set_facecolor(C_BG)

    vmax = max(float(mat_std.max()), float(mat_diff.max()), 35.0)
    vmin = 0.0

    for ax, mat, title in [
        (ax1, mat_std, "Standard Transformer\nAccuracy (%) by Length × Depth"),
        (ax2, mat_diff, "DIFF Transformer\nAccuracy (%) by Length × Depth"),
    ]:
        ax.imshow(mat, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(depths)))
        ax.set_xticklabels(depths, fontsize=9)
        ax.set_yticks(range(len(lengths)))
        ax.set_yticklabels([f"L={L}" + ("*" if L == 192 else "") for L in lengths], fontsize=9.5)
        ax.set_xlabel("Needle Depth in Context", fontsize=9.5, color="#334155")
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=C_INK, pad=9)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_col = "#FFFFFF" if val > vmax * 0.58 else C_INK
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_col)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")

    mn = data["multi_needle_count"]
    counts = mn["counts"]
    std_c = [v * 100.0 for v in mn["standard"]]
    diff_c = [v * 100.0 for v in mn["diff_full"]]

    x = np.arange(len(counts))
    w = 0.36
    b1 = ax3.bar(x - w / 2, std_c, width=w, color=C_STD, alpha=0.88, label="Standard Transformer")
    b2 = ax3.bar(x + w / 2, diff_c, width=w, color=C_DIFF, alpha=0.92, label="DIFF Transformer")
    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h_val + 0.8, f"{h_val:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_INK)

    ax3.set_xticks(x)
    ax3.set_xticklabels([f"K={c}" for c in counts], fontsize=9.5)
    ax3.set_xlabel("Number of Embedded Needles (L=160)", fontsize=9.5, color="#334155")
    ax3.set_ylabel("Retrieval Accuracy (%)", fontsize=9.5, color="#334155")
    ax3.set_ylim(0, max(diff_c) * 1.32)
    ax3.set_title("Multi-Needle Capacity Scaling\n(*L=192 = Unseen Length Extrapolation)", fontsize=10.5, fontweight="bold", color=C_INK, pad=9)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.grid(axis="y", linestyle="--", alpha=0.55, color=C_GRID)
    ax3.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5, loc="upper right")

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print("Saved:", out_path)


def build_outliers_quant_chart(data: dict, out_path: str):
    out_s = data["outliers"]["standard"]["attention_logits"]
    out_d = data["outliers"]["diff_full"]["attention_logits"]
    q = data["quantization"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2), dpi=300)
    fig.patch.set_facecolor(C_BG)

    cats = ["Top-1", "Top-10", "Top-100", "Median"]
    s_vals = [out_s["top1"], out_s["top10"], out_s["top100"], out_s["median"]]
    d_vals = [out_d["top1"], out_d["top10"], out_d["top100"], out_d["median"]]

    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w / 2, s_vals, width=w, color=C_STD, alpha=0.88, label="Standard Transformer")
    b2 = ax1.bar(x + w / 2, d_vals, width=w, color=C_DIFF, alpha=0.92, label="DIFF Transformer")
    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h_val + max(s_vals) * 0.015, f"{h_val:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_INK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=10)
    ax1.set_ylabel("Max Absolute Attention Logit (↓ fewer outliers)", fontsize=9.8, color="#334155")
    ax1.set_ylim(0, max(s_vals) * 1.22)
    ax1.set_title("Measured Attention Logit Outliers (Noisy-MQAR)", fontsize=11.5, fontweight="bold", color=C_INK, pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.55, color=C_GRID)
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9, loc="upper right")

    bits_labels = ["FP32", "INT8", "INT6", "INT4"]
    s_q = [v * 100.0 for v in q["standard"]]
    d_q = [v * 100.0 for v in q["diff_full"]]
    xq = np.arange(len(bits_labels))

    ax2.plot(xq, d_q, color=C_DIFF, marker="o", linewidth=2.6, markersize=7.5, label="DIFF Transformer")
    ax2.plot(xq, s_q, color=C_STD, marker="s", linestyle="--", linewidth=2.2, markersize=6.8, label="Standard Transformer")
    for xi, (dv, sv) in enumerate(zip(d_q, s_q)):
        ax2.text(xi, dv + 1.8, f"{dv:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_DIFF)
        ax2.text(xi, sv + 1.5, f"{sv:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_STD)

    ax2.set_xticks(xq)
    ax2.set_xticklabels(bits_labels, fontsize=10)
    ax2.set_xlabel("Attention Logits Quantization Precision", fontsize=9.8, color="#334155")
    ax2.set_ylabel("Retrieval Accuracy (%)", fontsize=9.8, color="#334155")
    ax2.set_ylim(0, max(d_q) * 1.42)
    ax2.set_title("Post-Training Dynamic Absmax Quantization Robustness", fontsize=11.5, fontweight="bold", color=C_INK, pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linestyle="--", alpha=0.55, color=C_GRID)
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9, loc="lower left")

    fig.tight_layout(pad=1.8)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print("Saved:", out_path)


# ==================== Intuitive Mechanism Demo Video ====================

def _draw_arc(ax, x0, y0, x1, y1, height, color, lw, alpha):
    if alpha <= 0.015 or lw <= 0.15:
        return
    xm = 0.5 * (x0 + x1)
    ym = max(y0, y1) + height
    verts = [(x0, y0), (xm, ym), (x1, y1)]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3]
    patch = mpatches.PathPatch(Path(verts, codes), facecolor="none", edgecolor=color, lw=lw, alpha=min(1.0, alpha), capstyle="round")
    ax.add_patch(patch)


def _draw_token_row(ax, xs, y, tokens, box_w, box_h, target_idx, query_idx, highlight_weights=None, font_size=9.8):
    for i, (tx, tok) in enumerate(zip(xs, tokens)):
        if i == query_idx:
            fc, ec, tc, fw = "#12345B", "#12345B", "#FFFFFF", "bold"
        elif i == target_idx:
            fc, ec, tc, fw = "#E6F4EC", C_GREEN, "#1B5E3F", "bold"
        elif i == 0:
            fc, ec, tc, fw = "#EDF0F5", "#7B8794", "#334155", "bold"
        else:
            fc, ec, tc, fw = "#FFFFFF", "#CBD5E1", C_INK, "normal"
            if highlight_weights is not None and highlight_weights[i] > 0.045:
                fc = "#FDF2F0"
                ec = "#D98A7C"

        box = FancyBboxPatch(
            (tx - box_w / 2, y - box_h / 2), box_w, box_h,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            facecolor=fc, edgecolor=ec, linewidth=1.6 if i in (target_idx, query_idx) else 1.1, zorder=5
        )
        ax.add_patch(box)
        ax.text(tx, y, tok, ha="center", va="center", fontsize=font_size, fontweight=fw, color=tc, zorder=6)


def _ease_out(t):
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def build_demo_video(data: dict, out_mp4: str):
    """
    Generate an intuitive 720p (1280x720, 24fps, 24.0s) H.264 mechanism walkthrough animation:
      - Act I   (0.0–7.5s, 180 frames)  : Token-arc illustration of Standard Softmax distraction (<BOS> sink + noise)
      - Act II  (7.5–17.5s, 240 frames) : Dual-pathway A1 & λ·A2 live differential subtraction (A1 − λ·A2) erasing noise arcs
      - Act III (17.5–24.0s, 156 frames): 12x12 Causal Attention Matrix heatmap comparison (Standard vs DIFF) & summary gains
    """
    fps = 24
    W, H = 1280, 720
    dpi = 100
    n_act1 = int(7.5 * fps)    # 180 frames (0.0 -> 7.5s)
    n_act2 = int(10.0 * fps)   # 240 frames (7.5 -> 17.5s)
    n_act3 = int(6.5 * fps)    # 156 frames (17.5 -> 24.0s)
    total_frames = n_act1 + n_act2 + n_act3

    tokens = ["<BOS>", "The", "park", "was", "quiet", "secret", "key", "is", "742", "Birds", "flew", "Key?"]
    n_tok = len(tokens)
    target_idx = 8
    query_idx = 11

    # Attention weights from query "Key?" to tokens 0..10 (sum to 1.0)
    # Standard Softmax (A1): heavy <BOS> sink + distributed noise across irrelevant words, weak signal on "742"
    a1 = np.array([0.27, 0.04, 0.08, 0.05, 0.07, 0.04, 0.06, 0.04, 0.19, 0.09, 0.07])
    a1 = a1 / a1.sum()

    # Second Softmax (A2): captures common-mode noise (<BOS> + background haystack), minimal weight on answer "742"
    a2 = np.array([0.34, 0.05, 0.10, 0.06, 0.09, 0.04, 0.03, 0.05, 0.015, 0.12, 0.105])
    a2 = a2 / a2.sum()

    # Build clean 12x12 causal matrices for Act III
    np.random.seed(2025)
    mat_std = np.zeros((n_tok, n_tok))
    mat_diff = np.zeros((n_tok, n_tok))
    for i in range(n_tok):
        if i == 0:
            mat_std[i, 0] = 1.0
            mat_diff[i, 0] = 0.25
            continue
        # Standard causal row: strong <BOS> sink + spread noise
        row = np.random.uniform(0.04, 0.11, size=i + 1)
        row[0] = 0.36
        row[i] = 0.16
        if i == query_idx:
            row[:query_idx] = a1
            row[query_idx] = 0.04
        row = row / row.sum()
        mat_std[i, :i + 1] = row

        # Differential causal row: sparse, no <BOS> sink, sharp semantic links
        drow = np.random.uniform(-0.01, 0.015, size=i + 1)
        drow[0] = -0.02
        drow[i] = 0.18
        if i >= 1:
            drow[i - 1] = max(drow[i - 1], 0.14)
        if i == 8:  # "742" attends sharply to "key" (6)
            drow[6] = 0.42
        if i == query_idx:
            d_q = a1 - 0.80 * a2
            drow[:query_idx] = d_q
            drow[query_idx] = 0.02
        mat_diff[i, :i + 1] = drow

    writer = imageio.get_writer(
        out_mp4,
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=16,
    )

    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor=C_BG)

    def grab_frame():
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(H, W, 4)
        return buf[:, :, :3].copy()

    # ==================== ACT I: Why Standard Softmax Gets Distracted ====================
    for f in range(n_act1):
        fig.clear()
        ax = fig.add_axes([0, 0, 1, 1], facecolor=C_BG)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        prog = f / max(1, n_act1 - 1)
        reveal = _ease_out(prog / 0.45)

        # Header
        ax.text(0.05, 0.925, "ACT I  ·  Why Standard Attention Gets Distracted in Long Contexts", fontsize=17.5, fontweight="bold", color=C_INK)
        ax.text(0.05, 0.880, "Task: Retrieve the secret key value [742] when queried by [Key?]. Softmax must assign positive mass to every token.", fontsize=11, color=C_MUTED)

        # Token positions
        xs = np.linspace(0.075, 0.925, n_tok)
        y_tok = 0.44
        box_w, box_h = 0.068, 0.064

        # Draw attention arcs from Query (index 11) to previous tokens 0..10
        qx = xs[query_idx]
        for i in range(query_idx):
            # Staggered sweep appearance from right to left
            delay = (query_idx - 1 - i) * 0.045
            local_t = _ease_out((prog - delay) / 0.25)
            w = a1[i] * local_t
            if w <= 0.002:
                continue
            dist = (query_idx - i) / query_idx
            arc_h = 0.09 + 0.25 * dist
            if i == target_idx:
                col, lw, alp = C_GREEN, 1.5 + 18.0 * w, 0.92 * local_t
            elif i == 0:
                col, lw, alp = "#64748B", 1.5 + 22.0 * w, 0.88 * local_t
            else:
                col, lw, alp = C_STD, 0.8 + 18.0 * w, 0.65 * local_t
            _draw_arc(ax, qx, y_tok + box_h / 2, xs[i], y_tok + box_h / 2, arc_h, col, lw, alp)

        _draw_token_row(ax, xs, y_tok, tokens, box_w, box_h, target_idx, query_idx, highlight_weights=a1 * reveal)

        # Callout labels on key arcs once revealed
        if prog > 0.30:
            fade = _ease_out((prog - 0.30) / 0.20)
            ax.text(xs[0] + 0.07, 0.77, f"<BOS> Sink: {a1[0]*100:.0f}% wasted!", fontsize=10.5, fontweight="bold", color="#475569", alpha=fade,
                    bbox=dict(boxstyle="round,pad=0.35", fc="#F1F5F9", ec="#94A3B8"))
            ax.text(0.45, 0.65, f"Irrelevant haystack words soak up {(a1[1:target_idx].sum()+a1[target_idx+1:].sum())*100:.0f}% mass",
                    fontsize=10.2, fontweight="bold", color=C_STD, alpha=fade, ha="center",
                    bbox=dict(boxstyle="round,pad=0.35", fc="#FDF0EE", ec="#E0A39A"))
            ax.text(xs[target_idx], 0.565, f"Answer: {a1[target_idx]*100:.0f}%", fontsize=10.2, fontweight="bold", color=C_GREEN, alpha=fade, ha="center",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#EBF6F0", ec=C_GREEN))

        # Bottom Panel: Output Vector Composition Bar (Output = Sum alpha_i * V_i)
        panel_y = 0.12
        panel_box = FancyBboxPatch((0.05, panel_y), 0.90, 0.22, boxstyle="round,pad=0.01,rounding_size=0.015",
                                   facecolor="#F8FAFC", edgecolor="#E2E8F0", linewidth=1.2)
        ax.add_patch(panel_box)
        ax.text(0.075, panel_y + 0.175, "Resulting Attention Output Composition:   Output = Σ αᵢ · Vᵢ", fontsize=11.5, fontweight="bold", color=C_INK)

        bar_x, bar_y, bar_w_tot, bar_h_tot = 0.075, panel_y + 0.08, 0.85, 0.062
        p_sig = a1[target_idx] * reveal
        p_bos = a1[0] * reveal
        p_bg = (1.0 - a1[target_idx] - a1[0]) * reveal

        ax.add_patch(Rectangle((bar_x, bar_y), bar_w_tot, bar_h_tot, fc="#E2E8F0", ec="none"))
        ax.add_patch(Rectangle((bar_x, bar_y), bar_w_tot * p_sig, bar_h_tot, fc=C_GREEN, ec="#FFFFFF", lw=1))
        ax.add_patch(Rectangle((bar_x + bar_w_tot * p_sig, bar_y), bar_w_tot * p_bos, bar_h_tot, fc="#64748B", ec="#FFFFFF", lw=1))
        ax.add_patch(Rectangle((bar_x + bar_w_tot * (p_sig + p_bos), bar_y), bar_w_tot * p_bg, bar_h_tot, fc=C_STD, alpha=0.86, ec="#FFFFFF", lw=1))

        if reveal > 0.55:
            ax.text(bar_x + bar_w_tot * p_sig / 2, bar_y + bar_h_tot / 2, f"Target {a1[target_idx]*100:.0f}%", ha="center", va="center", color="#FFFFFF", fontsize=9.5, fontweight="bold")
            ax.text(bar_x + bar_w_tot * (p_sig + p_bos / 2), bar_y + bar_h_tot / 2, f"<BOS> Sink {a1[0]*100:.0f}%", ha="center", va="center", color="#FFFFFF", fontsize=9.5, fontweight="bold")
            ax.text(bar_x + bar_w_tot * (p_sig + p_bos + p_bg / 2), bar_y + bar_h_tot / 2, f"Background Noise {(1-a1[target_idx]-a1[0])*100:.0f}%", ha="center", va="center", color="#FFFFFF", fontsize=9.8, fontweight="bold")

        ax.text(0.075, panel_y + 0.025, "Conclusion: Over 80% of the aggregated value vector is contaminated by attention noise — key information gets drowned out.",
                fontsize=10.2, color=C_STD, fontweight="bold")

        ax.text(0.50, 0.04, "Differential Transformer (ICLR 2025)  ·  Mechanism Walkthrough", ha="center", fontsize=9.8, color="#64748B")
        writer.append_data(grab_frame())

    # ==================== ACT II: Differential Subtraction Live Noise Cancellation ====================
    for f in range(n_act2):
        fig.clear()
        ax = fig.add_axes([0, 0, 1, 1], facecolor=C_BG)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        prog = f / max(1, n_act2 - 1)
        # Sweep lambda smoothly from 0.00 -> 0.80, then hold at 0.80 for clear viewing
        if prog < 0.14:
            lam = 0.0
        elif prog < 0.78:
            t_sw = (prog - 0.14) / 0.64
            # smoothstep easing
            t_sw = t_sw * t_sw * (3 - 2 * t_sw)
            lam = 0.80 * t_sw
        else:
            lam = 0.80

        diff = a1 - lam * a2
        sig_mass = float(max(0.0, diff[target_idx]))
        noise_mass = float(np.sum(np.abs(np.delete(diff, target_idx))))
        snr = sig_mass / max(noise_mass, 1e-5)

        # Header
        ax.text(0.045, 0.930, "ACT II  ·  Differential Attention: Active Common-Mode Noise Cancellation", fontsize=17.5, fontweight="bold", color="#12345B")
        ax.text(0.045, 0.885, "DiffAttn(X) = ( softmax(Q₁K₁ᵀ / √d)  −  λ · softmax(Q₂K₂ᵀ / √d) ) V", fontsize=11.8, fontweight="bold", color=C_DIFF)
        ax.text(0.955, 0.902, f"Live λ = {lam:.2f}", ha="right", va="center", fontsize=14, fontweight="bold", color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.38", fc=C_DIFF, ec="none"))

        # Top Left Box: Pathway 1 (A1)
        box1 = FancyBboxPatch((0.045, 0.56), 0.415, 0.275, boxstyle="round,pad=0.008,rounding_size=0.015",
                              facecolor="#F8FAFD", edgecolor="#C5D8EC", linewidth=1.3)
        ax.add_patch(box1)
        ax.text(0.065, 0.805, "Pathway 1 · Map A₁ (Target Signal + Shared Noise)", fontsize=10.5, fontweight="bold", color=C_DIFF)
        xs1 = np.linspace(0.075, 0.435, n_tok)
        y1 = 0.60
        for i in range(query_idx):
            w = a1[i]
            col = C_GREEN if i == target_idx else ("#64748B" if i == 0 else C_STD)
            _draw_arc(ax, xs1[query_idx], y1 + 0.022, xs1[i], y1 + 0.022, 0.045 + 0.11 * ((query_idx - i) / query_idx), col, 0.6 + 10.5 * w, 0.82)
        _draw_token_row(ax, xs1, y1, ["B", "T", "pk", "w", "qt", "sc", "ky", "is", "742", "Bd", "fl", "Q"], 0.027, 0.042, target_idx, query_idx, font_size=7.4)

        # Minus Badge between Pathway 1 and Pathway 2
        ax.add_patch(mpatches.Circle((0.50, 0.695), 0.028, fc=C_DIFF, ec="#FFFFFF", lw=2.5, zorder=8))
        ax.text(0.50, 0.695, "− λ·", ha="center", va="center", fontsize=11, fontweight="bold", color="#FFFFFF", zorder=9)

        # Top Right Box: Pathway 2 (lambda * A2)
        box2 = FancyBboxPatch((0.540, 0.56), 0.415, 0.275, boxstyle="round,pad=0.008,rounding_size=0.015",
                              facecolor="#FDF8F7", edgecolor="#E6C2BC", linewidth=1.3)
        ax.add_patch(box2)
        ax.text(0.560, 0.805, f"Pathway 2 · λ·A₂ (Noise Estimator, λ = {lam:.2f})", fontsize=10.5, fontweight="bold", color=C_STD)
        xs2 = np.linspace(0.570, 0.930, n_tok)
        y2 = 0.60
        for i in range(query_idx):
            w = lam * a2[i]
            if w <= 0.002:
                continue
            col = "#64748B" if i == 0 else C_STD
            _draw_arc(ax, xs2[query_idx], y2 + 0.022, xs2[i], y2 + 0.022, 0.045 + 0.11 * ((query_idx - i) / query_idx), col, 0.6 + 10.5 * w, 0.82)
        _draw_token_row(ax, xs2, y2, ["B", "T", "pk", "w", "qt", "sc", "ky", "is", "742", "Bd", "fl", "Q"], 0.027, 0.042, target_idx, query_idx, font_size=7.4)

        # Downward arrow into Main Differential Stage
        ax.annotate("", xy=(0.50, 0.495), xytext=(0.50, 0.555), arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.55", color=C_DIFF, lw=2.4))

        # Bottom Main Stage: Live Denoised Token Arcs (A1 - lambda * A2)
        stage = FancyBboxPatch((0.045, 0.095), 0.910, 0.395, boxstyle="round,pad=0.008,rounding_size=0.015",
                               facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.4)
        ax.add_patch(stage)
        ax.text(0.068, 0.452, "Live Differential Attention Output:  A_diff = A₁ − λ·A₂", fontsize=11.8, fontweight="bold", color=C_INK)

        # Live SNR Pill
        snr_bg = "#EBF6F0" if snr > 1.5 else "#FDF0EE"
        snr_ec = C_GREEN if snr > 1.5 else C_STD
        ax.text(0.932, 0.455, f"Target Weight: {sig_mass:.2f}   |   Residual Noise: {noise_mass:.2f}   |   SNR: {snr:.1f}×",
                ha="right", va="center", fontsize=10.2, fontweight="bold", color=snr_ec,
                bbox=dict(boxstyle="round,pad=0.35", fc=snr_bg, ec=snr_ec, lw=1.2))

        xs_m = np.linspace(0.082, 0.918, n_tok)
        ym = 0.21
        for i in range(query_idx):
            val = diff[i]
            mag = abs(val)
            if mag < 0.006:
                continue
            dist = (query_idx - i) / query_idx
            arc_h = 0.06 + 0.165 * dist
            if i == target_idx:
                col, lw, alp = C_GREEN, 2.5 + 22.0 * mag, 0.96
            elif val > 0:
                col = "#64748B" if i == 0 else C_STD
                lw = 0.7 + 18.0 * mag
                alp = min(0.85, mag * 6.5)
            else:
                # tiny negative suppression arc
                col, lw, alp = "#94A3B8", 0.6 + 8.0 * mag, min(0.45, mag * 8.0)
            _draw_arc(ax, xs_m[query_idx], ym + 0.030, xs_m[i], ym + 0.030, arc_h, col, lw, alp)

        _draw_token_row(ax, xs_m, ym, tokens, 0.065, 0.056, target_idx, query_idx, highlight_weights=np.maximum(0, diff), font_size=9.3)

        # Visual intuition footer inside stage
        if lam < 0.25:
            msg = "At λ ≈ 0, Differential Attention reduces to Standard Softmax — noise arcs still dominate."
            mcol = C_STD
        elif lam < 0.72:
            msg = "Increasing λ cancels common-mode noise across <BOS> and haystack words — just like noise-canceling headphones."
            mcol = C_DIFF
        else:
            msg = "Noise arcs vanish! Only the true answer link [Key?] → [742] remains crisp and isolated."
            mcol = C_GREEN
        ax.text(0.50, 0.125, msg, ha="center", va="center", fontsize=10.8, fontweight="bold", color=mcol)

        ax.text(0.50, 0.04, "Analogous to differential amplifiers: (Signal + Noise) − (Noise) = Clean Signal", ha="center", fontsize=9.8, color="#64748B")
        writer.append_data(grab_frame())

    # ==================== ACT III: Causal Attention Matrix Heatmap Comparison ====================
    for f in range(n_act3):
        fig.clear()
        prog = f / max(1, n_act3 - 1)
        reveal_rows = int(min(n_tok, max(1, np.ceil(prog * 1.45 * n_tok))))

        fig.text(0.05, 0.938, "ACT III  ·  Full Causal Attention Matrix: Dense Noise vs. Sparse Focus", fontsize=17.5, fontweight="bold", color=C_INK)
        fig.text(0.05, 0.896, "Comparing token-to-token attention weights across the full sequence: eliminating the <BOS> vertical noise stripe.", fontsize=10.8, color=C_MUTED)

        ax1 = fig.add_axes([0.075, 0.215, 0.37, 0.56])
        ax2 = fig.add_axes([0.555, 0.215, 0.37, 0.56])

        # Mask upper triangle
        mask_upper = np.triu(np.ones((n_tok, n_tok), dtype=bool), k=1)

        disp_std = np.ma.masked_where(mask_upper, mat_std)
        disp_diff = mat_diff.copy()
        if reveal_rows < n_tok:
            disp_diff[reveal_rows:, :] = np.nan
        disp_diff = np.ma.masked_where(mask_upper | np.isnan(disp_diff), disp_diff)

        cmap_std = plt.cm.Reds.copy()
        cmap_std.set_bad(color="#F8FAFC")
        cmap_diff = plt.cm.Blues.copy()
        cmap_diff.set_bad(color="#F8FAFC")

        ax1.imshow(disp_std, cmap=cmap_std, vmin=0.0, vmax=0.38, aspect="equal")
        ax2.imshow(np.maximum(0.0, disp_diff), cmap=cmap_diff, vmin=0.0, vmax=0.38, aspect="equal")

        for ax, title, tcol in [
            (ax1, "Standard Transformer Attention\n(Bright <BOS> Sink Column + Background Fog)", C_STD),
            (ax2, "Differential Transformer Attention\n(Noise Erased + Sharp Semantic Anchors)", C_DIFF),
        ]:
            ax.set_xticks(range(n_tok))
            ax.set_xticklabels(tokens, rotation=42, ha="right", fontsize=8.5, color="#334155")
            ax.set_yticks(range(n_tok))
            ax.set_yticklabels(tokens, fontsize=8.5, color="#334155")
            ax.set_title(title, fontsize=11, fontweight="bold", color=tcol, pad=10)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#CBD5E1")

        # Highlight <BOS> sink column on Standard heatmap
        ax1.add_patch(Rectangle((-0.48, -0.48), 0.96, n_tok - 0.04, fill=False, ec=C_STD, lw=2.0, ls="--"))
        ax1.text(0.65, 1.3, "<BOS> Sink\nColumn", fontsize=8.5, fontweight="bold", color=C_STD,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=C_STD, alpha=0.92))

        # Highlight crisp target cell (Key? -> 742) on DIFF heatmap once revealed (placed in clean upper-triangle whitespace)
        if reveal_rows >= n_tok:
            ax2.add_patch(Rectangle((target_idx - 0.48, query_idx - 0.48), 0.96, 0.96, fill=False, ec=C_GREEN, lw=2.6))
            ax2.annotate("Key? → 742\nLocked On!", xy=(target_idx + 0.1, query_idx - 0.52), xytext=(8.2, 4.6),
                         fontsize=9.4, fontweight="bold", color=C_GREEN, ha="center",
                         bbox=dict(boxstyle="round,pad=0.35", fc="#EBF6F0", ec=C_GREEN, lw=1.3),
                         arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=1.9, connectionstyle="arc3,rad=-0.12"))

        # Bottom summary strip (3 concise academic key takeaways with clean gaps)
        ax_b = fig.add_axes([0, 0, 1, 0.155], facecolor="none")
        ax_b.set_xlim(0, 1)
        ax_b.set_ylim(0, 1)
        ax_b.axis("off")

        badges = [
            (0.065, "64K Retrieval Peak (25% Depth)", "88% vs. 12% (+76%)", C_GREEN, "#EBF6F0"),
            (0.375, "Scaling Law Efficiency", "~65% Params or Tokens", C_DIFF, "#EAF1FA"),
            (0.685, "Top-1 Attention Logit Outliers", "38.8 vs. 318.0 (8.2× Lower)", "#B8731B", "#FDF5E6"),
        ]
        for bx, b_lbl, b_val, b_col, b_bg in badges:
            ax_b.add_patch(FancyBboxPatch((bx, 0.28), 0.25, 0.54, boxstyle="round,pad=0.014,rounding_size=0.04",
                                          fc=b_bg, ec=b_col, lw=1.2))
            ax_b.text(bx + 0.125, 0.65, b_val, ha="center", va="center", fontsize=11.2, fontweight="bold", color=b_col)
            ax_b.text(bx + 0.125, 0.40, b_lbl, ha="center", va="center", fontsize=8.8, color="#334155")

        ax_b.text(0.50, 0.08, "Differential Transformer (ICLR 2025)  ·  arXiv:2410.05258", ha="center", fontsize=9.5, color="#64748B")
        writer.append_data(grab_frame())

    writer.close()
    plt.close(fig)
    print(f"Saved HD mechanism demo video ({total_frames} frames, {total_frames/fps:.1f}s):", out_mp4)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    assets_dir = os.path.abspath(os.path.join(script_dir, "..", "assets"))
    os.makedirs(assets_dir, exist_ok=True)
    json_path = os.path.join(assets_dir, "exp_repro_results.json")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    build_ablation_chart(data, os.path.join(assets_dir, "exp_ablation_curves.png"))
    build_needle_heatmap_chart(data, os.path.join(assets_dir, "exp_needle_heatmap.png"))
    build_outliers_quant_chart(data, os.path.join(assets_dir, "exp_outliers_quant.png"))
    build_demo_video(data, os.path.join(assets_dir, "diff_attn_demo.mp4"))


if __name__ == "__main__":
    main()
