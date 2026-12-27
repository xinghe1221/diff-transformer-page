# Differential Transformer (ICLR 2025) — Project Page & Dual-Scale Reproduction

Project page for *Differential Transformer* (ICLR 2025, [arXiv:2410.05258](https://arxiv.org/abs/2410.05258)), providing an interactive denoising walkthrough, a 24-second mechanism animation, gradient-flow analysis, a **125M-parameter natural-language reproduction on FineWeb-Edu**, and a **792K controlled Noisy-MQAR synthetic ablation**.

All primary experimental results and tables displayed on the page come directly from our own trained models rather than copying large-scale tables from the original paper.

## Directory Structure

```text
diff-transformer-page/
├── index.html                           # Static entry page (no external CDN or build step required)
├── styles.css                           # Layout and unified sans-serif typography stylesheet
├── app.js                               # Interactive sandboxes, canvas plots, tabs, and video controls
├── assets/
│   ├── arch_comparison.svg              # Standard MHA vs. Differential MHA architecture comparison
│   ├── diff_attn_demo.mp4               # 24s 720p H.264 mechanism walkthrough animation
│   ├── exp_125m_ppl_ar.png              # 125M FineWeb-Edu PPL convergence & AR-Hit / Others NLL
│   ├── exp_125m_pos_nll.png             # 125M position-wise NLL (0-1024 and extrapolation to 2048)
│   ├── exp_125m_needle_attn.png         # 125M English passkey retrieval & Answer vs. Noise attention
│   ├── exp_125m_outliers_quant.png      # 125M attention logit outliers & INT8/INT6/INT4 PPL
│   ├── exp_125m_results.json            # Full 125M evaluation metrics & English attention trace
│   ├── exp_ablation_curves.png          # 792K Noisy-MQAR convergence across 5 variants
│   ├── exp_needle_heatmap.png           # 792K length x depth heatmap & multi-needle scaling
│   ├── exp_outliers_quant.png           # 792K attention logit outliers & quantized accuracy
│   └── exp_repro_results.json           # 792K synthetic control metrics and sample traces
├── experiments/
│   ├── train_eval_125m.py               # 125M FineWeb-Edu pre-training & 5-suite evaluation script
│   ├── build_125m_charts.py             # Generates the four 300-DPI 125M figures from JSON
│   ├── reproduce_diff_transformer.py    # 792K Noisy-MQAR synthetic control training script
│   └── build_charts_and_video.py        # Generates the 792K figures and mechanism video
└── README.md
```

## Local Preview

Open `index.html` directly in a browser, or serve the directory over HTTP:

```bash
cd diff-transformer-page
python -m http.server 8000
```

## Reproduction Scripts

```bash
# 1) 125M FineWeb-Edu reproduction (expects tokenized train.bin, val.bin, val_docs.json in ./data)
torchrun --nproc_per_node=2 experiments/train_eval_125m.py \
  --data-dir ./data --results-dir ./assets --modes standard diff_full diff_no_gn diff_no_scale \
  --micro-batch 16 --grad-accum 8 --total-steps 1600 --use-compile

# Regenerate the four 300-DPI 125M figures from assets/exp_125m_results.json
python experiments/build_125m_charts.py

# 2) 792K controlled Noisy-MQAR synthetic ablation
python experiments/reproduce_diff_transformer.py

# Regenerate the three synthetic control figures and assets/diff_attn_demo.mp4
python experiments/build_charts_and_video.py
```

## References

- Paper (arXiv): https://arxiv.org/abs/2410.05258
- Official Code: https://aka.ms/Diff-Transformer
- OpenReview: https://openreview.net/forum?id=OvoCm1gGhN
