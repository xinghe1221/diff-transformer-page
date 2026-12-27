# Differential Transformer (ICLR 2025) — Project Page

Project page for *Differential Transformer* (ICLR 2025, [arXiv:2410.05258](https://arxiv.org/abs/2410.05258)), providing an interactive explanation of differential attention, a 24-second mechanism walkthrough animation, and controlled Noisy-MQAR reproduction and ablation experiments.

## Directory Structure

```text
diff-transformer-page/
├── index.html                           # Static entry page (no external CDN or build step required)
├── styles.css                           # Layout and typography stylesheet
├── app.js                               # Interactive sandboxes, canvas plots, tabs, and video controls
├── assets/
│   ├── arch_comparison.svg              # Standard MHA vs. Differential MHA architecture comparison
│   ├── diff_attn_demo.mp4               # 24s 720p H.264 mechanism walkthrough animation
│   ├── exp_ablation_curves.png          # Convergence curves across 5 parameter-matched variants
│   ├── exp_needle_heatmap.png           # Context length x depth heatmap & multi-needle scaling
│   ├── exp_outliers_quant.png           # Attention logit outliers & dynamic absmax quantization
│   └── exp_repro_results.json           # Recorded metrics and sample attention traces
├── experiments/
│   ├── reproduce_diff_transformer.py    # Noisy-MQAR training & ablation script
│   └── build_charts_and_video.py        # Script to generate figures and mechanism video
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
# Train 5 parameter-matched (~792K) variants and write assets/exp_repro_results.json
python experiments/reproduce_diff_transformer.py

# Regenerate the three figures and assets/diff_attn_demo.mp4 from exp_repro_results.json
python experiments/build_charts_and_video.py
```

## References

- Paper (arXiv): https://arxiv.org/abs/2410.05258
- Official Code: https://aka.ms/Diff-Transformer
- OpenReview: https://openreview.net/forum?id=OvoCm1gGhN
