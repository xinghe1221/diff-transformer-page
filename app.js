/* ==========================================================================
   Differential Transformer (ICLR 2025) — Interactive Project Page Logic
   Handles:
     1. Walkthrough video chapter seeking & active highlight
     2. Interactive Lab 01: Differential Attention Denoising Sandbox (Synthetic + Measured Trace)
     3. Interactive Lab 02: Layer Depth l & Appendix G Gradient-Flow Alignment Plot
     4. Interactive Lab 03: Parameter Match & FlashDiffAttn Kernel Switcher
     5. Tab groups (Reproduction & Official Benchmarks) + BibTeX Copy
   ========================================================================== */

(() => {
  "use strict";

  // Embedded measured attention trace from assets/exp_repro_results.json so file:// opening works without CORS failure
  const EMBEDDED_REAL_TRACE = {
    ctx_len: 37,
    key_pos: 15,
    val_pos: 16,
    layer_idx: 1,
    head_idx: 0,
    learned_lambda: 0.7145,
    layer_lambdas: [0.7145, 0.677, 0.427, 0.3731],
    a1_row: [
      0.00008, 0.00032, 0.00001, 0.00333, 0.00038, 0.0, 0.00133, 0.00001,
      0.00007, 0.00003, 0.00508, 0.00027, 0.00002, 0.00024, 0.00001, 0.00215,
      0.00001, 0.00015, 0.00001, 0.0, 0.00005, 0.00186, 0.01945, 0.00826,
      0.00002, 0.00016, 0.00062, 0.00226, 0.01205, 0.00347, 0.00033, 0.00024,
      0.00002, 0.92243, 0.0, 0.013, 0.00229
    ],
    a2_row: [
      0.00413, 0.00012, 0.00178, 0.0, 0.0, 0.0, 0.00044, 0.02034,
      0.00007, 0.00014, 0.0, 0.0, 0.03711, 0.00007, 0.00243, 0.0,
      0.04569, 0.0, 0.0, 0.0004, 0.00412, 0.00024, 0.0, 0.0,
      0.29857, 0.0, 0.00003, 0.00001, 0.0, 0.0, 0.0, 0.0,
      0.00655, 0.0, 0.57774, 0.0, 0.0
    ]
  };

  let realTrace = EMBEDDED_REAL_TRACE;

  // Try fetching fresh JSON when served over HTTP(S)
  fetch("assets/exp_repro_results.json")
    .then((res) => (res.ok ? res.json() : null))
    .then((data) => {
      if (data && data.sample_trace && data.sample_trace.diff_full) {
        realTrace = data.sample_trace.diff_full;
        if (scenarioSelect && scenarioSelect.value === "real") {
          renderSandbox();
        }
      }
    })
    .catch(() => {
      // Fall back to EMBEDDED_REAL_TRACE when opened via file://
    });

  /* ==================== 1. Video Chapter Controls ==================== */
  const demoVideo = document.getElementById("demoVideo");
  const chapterBtns = document.querySelectorAll(".chip-btn[data-seek]");

  chapterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const t = parseFloat(btn.getAttribute("data-seek") || "0");
      chapterBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      if (demoVideo) {
        demoVideo.currentTime = t;
        demoVideo.play().catch(() => {});
      }
    });
  });

  if (demoVideo) {
    demoVideo.addEventListener("timeupdate", () => {
      const ct = demoVideo.currentTime;
      let activeIdx = 0;
      if (ct >= 17.5) activeIdx = 2;
      else if (ct >= 7.5) activeIdx = 1;
      chapterBtns.forEach((b, i) => b.classList.toggle("active", i === activeIdx));
    });
  }

  /* ==================== 2. Interactive Lab 01: Denoising Sandbox ==================== */
  const scenarioSelect = document.getElementById("scenarioSelect");
  const scenarioBadge = document.getElementById("scenarioBadge");
  const lambdaSlider = document.getElementById("lambdaSlider");
  const lambdaVal = document.getElementById("lambdaVal");
  const noiseSlider = document.getElementById("noiseSlider");
  const noiseVal = document.getElementById("noiseVal");
  const mSignal = document.getElementById("mSignal");
  const mNoise = document.getElementById("mNoise");
  const mSnr = document.getElementById("mSnr");
  const mBaseSnr = document.getElementById("mBaseSnr");
  const sandboxInsight = document.getElementById("sandboxInsight");
  const sandboxCanvas = document.getElementById("sandboxCanvas");

  function softmax(logits) {
    const maxL = Math.max(...logits);
    const exps = logits.map((v) => Math.exp(v - maxL));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((v) => v / sum);
  }

  function buildScenarioData(mode, noiseLevel) {
    if (mode === "real") {
      const a1 = realTrace.a1_row;
      const a2 = realTrace.a2_row;
      let peakIdx = 0;
      for (let i = 1; i < a1.length; i++) {
        if (a1[i] > a1[peakIdx]) peakIdx = i;
      }
      const labels = a1.map((_, i) => (i === 0 ? "BOS" : i === peakIdx ? `T${i}*` : `T${i}`));
      return {
        a1,
        a2,
        targets: [peakIdx],
        labels,
        titleTag: "Trained Model Trace (Layer 1, Head 0, learned λ = 0.7145)"
      };
    }

    const N = 28;
    const targets = mode === "multi" ? [9, 20] : [14];
    const baseNoiseProfile = [
      1.95, 0.42, 0.25, 0.54, 0.30, 0.48, 0.28, 0.36,
      0.50, 0.31, 0.44, 0.33, 0.52, 0.29, 0.30, 0.47,
      0.38, 0.26, 0.53, 0.34, 0.31, 0.45, 0.27, 0.49,
      0.36, 0.30, 0.41, 0.35
    ];

    const logits1 = [];
    const logits2 = [];
    for (let i = 0; i < N; i++) {
      const isBos = i === 0;
      const isTarget = targets.includes(i);
      const commonNoise = baseNoiseProfile[i] * (0.75 + 1.15 * noiseLevel);
      const signalBoost = isTarget ? (mode === "multi" ? 1.85 : 2.15) : 0.0;
      logits1.push(commonNoise + signalBoost);
      logits2.push(commonNoise + (isBos ? 0.22 : 0.0) - (isTarget ? 1.65 : 0.0));
    }

    const labels = Array.from({ length: N }, (_, i) => {
      if (i === 0) return "<BOS>";
      if (targets.includes(i)) return mode === "multi" ? "Needle" : "Target";
      return `${i}`;
    });

    return {
      a1: softmax(logits1),
      a2: softmax(logits2),
      targets,
      labels,
      titleTag: mode === "multi" ? "Synthetic Multi-Needle Retrieval (K=2)" : "Synthetic Single-Needle Retrieval"
    };
  }

  function renderSandbox() {
    if (!sandboxCanvas) return;
    const ctx = sandboxCanvas.getContext("2d");
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = sandboxCanvas.clientWidth || 960;
    const cssH = 440;
    if (sandboxCanvas.width !== Math.round(cssW * dpr) || sandboxCanvas.height !== Math.round(cssH * dpr)) {
      sandboxCanvas.width = Math.round(cssW * dpr);
      sandboxCanvas.height = Math.round(cssH * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const mode = scenarioSelect.value;
    const lam = parseFloat(lambdaSlider.value);
    const noise = parseFloat(noiseSlider.value);

    lambdaVal.textContent = lam.toFixed(2);
    noiseVal.textContent = mode === "real" ? "Fixed (Measured)" : noise.toFixed(2);
    noiseSlider.disabled = mode === "real";
    scenarioBadge.textContent = mode === "real" ? "Trained Trace" : "Synthetic Test";

    const data = buildScenarioData(mode, noise);
    const { a1, a2, targets, labels } = data;
    const N = a1.length;
    const diff = a1.map((v, i) => v - lam * a2[i]);

    let sigDiff = 0;
    let noiseDiff = 0;
    let sigBase = 0;
    let noiseBase = 0;
    for (let i = 0; i < N; i++) {
      if (targets.includes(i)) {
        sigDiff += Math.max(0, diff[i]);
        sigBase += a1[i];
      } else {
        noiseDiff += Math.abs(diff[i]);
        noiseBase += Math.abs(a1[i]);
      }
    }
    const snrDiff = sigDiff / (noiseDiff + 1e-6);
    const snrBase = sigBase / (noiseBase + 1e-6);
    const snrDb = 10 * Math.log10(Math.max(snrDiff, 1e-4));
    const baseDb = 10 * Math.log10(Math.max(snrBase, 1e-4));

    mSignal.textContent = (sigDiff * 100).toFixed(1) + "%";
    mNoise.textContent = (noiseDiff * 100).toFixed(1) + "%";
    mSnr.textContent = `${snrDiff.toFixed(2)}× (${snrDb >= 0 ? "+" : ""}${snrDb.toFixed(1)} dB)`;
    mBaseSnr.textContent = `${snrBase.toFixed(2)}× (${baseDb >= 0 ? "+" : ""}${baseDb.toFixed(1)} dB)`;

    if (mode === "real") {
      sandboxInsight.innerHTML =
        `<strong>Trained Model Trace (Layer 1, Head 0):</strong> The converged cancellation scalar for this layer is <strong>&lambda; = ${realTrace.learned_lambda.toFixed(4)}</strong> (slider at &lambda; = ${lam.toFixed(2)}). Map <i>A</i><sub>1</sub> places a sharp peak on the retrieved position while <i>A</i><sub>2</sub> targets neighboring distractors (e.g., T24, T34) and drives them negative in <i>A</i><sub>1</sub> &minus; &lambda;<i>A</i><sub>2</sub> (note: the SNR metric sums background L1 magnitude, so negative cancellation lobes are counted inside background energy).`;
    } else if (lam < 0.12) {
      sandboxInsight.innerHTML =
        `<strong>Standard Softmax Regime (&lambda; = ${lam.toFixed(2)}):</strong> Differential Attention approximately reduces to standard softmax, leaving <strong>${(noiseDiff * 100).toFixed(1)}%</strong> of probability mass on the <code>&lt;BOS&gt;</code> sink and background tokens. Increase &lambda; to observe common-mode cancellation.`;
    } else if (lam <= 1.02) {
      sandboxInsight.innerHTML =
        `<strong>Active Noise Cancellation (&lambda; = ${lam.toFixed(2)}):</strong> Compared with standard softmax, background L1 energy drops from <strong>${(noiseBase * 100).toFixed(1)}%</strong> to <strong>${(noiseDiff * 100).toFixed(1)}%</strong>, improving SNR by <strong>${(snrDiff / Math.max(snrBase, 1e-5)).toFixed(1)}×</strong> while preserving target peaks and suppressing the <code>&lt;BOS&gt;</code> sink.`;
    } else {
      sandboxInsight.innerHTML =
        `<strong>Over-Subtraction Regime (&lambda; = ${lam.toFixed(2)} &gt; 1.0):</strong> An overly large &lambda; introduces deep negative lobes across background tokens, causing L1 noise energy to rise again. The reparameterization in Eq. (2) allows each layer to learn an appropriate &lambda; automatically.`;
    }

    // Clear canvas
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, cssW, cssH);

    const padL = 56;
    const padR = 24;
    const plotW = cssW - padL - padR;

    // --- Top Panel: A1 vs lambda * A2 ---
    const topY = 34;
    const topH = 152;
    const maxTop = Math.max(0.25, ...a1, ...a2.map((v) => v * lam)) * 1.15;

    ctx.fillStyle = "#181c24";
    ctx.font = "600 12.5px 'Segoe UI', Arial, sans-serif";
    ctx.fillText("Top: Paired Softmax Distributions — A₁ (Standard, terracotta) vs. λ·A₂ (Noise Estimate, slate)", padL, 20);

    ctx.strokeStyle = "#e8ecf2";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 3; g++) {
      const gy = topY + (topH * g) / 3;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + plotW, gy);
      ctx.stroke();
      const val = maxTop * (1 - g / 3);
      ctx.fillStyle = "#6e7781";
      ctx.font = "11px Consolas, monospace";
      ctx.fillText(val.toFixed(2), 10, gy + 4);
    }

    const slotW = plotW / N;
    const barW = Math.max(3, slotW * 0.36);

    for (let i = 0; i < N; i++) {
      const cx = padL + i * slotW + slotW * 0.5;
      const h1 = (a1[i] / maxTop) * topH;
      const h2 = ((lam * a2[i]) / maxTop) * topH;

      ctx.fillStyle = targets.includes(i) ? "#2e7d5b" : "#b84a39";
      ctx.fillRect(cx - barW - 1, topY + topH - h1, barW, h1);

      ctx.fillStyle = "#8aa2be";
      ctx.fillRect(cx + 1, topY + topH - h2, barW, h2);
    }

    // --- Bottom Panel: DiffAttn = A1 - lambda * A2 ---
    const botY = 236;
    const botH = 164;
    const maxPos = Math.max(0.2, ...diff.map((v) => Math.max(0, v))) * 1.18;
    const maxNeg = Math.max(0.08, ...diff.map((v) => Math.max(0, -v))) * 1.25;
    const totalSpan = maxPos + maxNeg;
    const zeroY = botY + (maxPos / totalSpan) * botH;

    ctx.fillStyle = "#181c24";
    ctx.font = "600 12.5px 'Segoe UI', Arial, sans-serif";
    ctx.fillText("Bottom: Differential Attention Output A_diff = A₁ − λ·A₂ (signal in green/blue, negative cancellation in light red)", padL, 222);

    ctx.strokeStyle = "#eef1f6";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, botY);
    ctx.lineTo(padL + plotW, botY);
    ctx.moveTo(padL, botY + botH);
    ctx.lineTo(padL + plotW, botY + botH);
    ctx.stroke();

    ctx.strokeStyle = "#4a5568";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(padL, zeroY);
    ctx.lineTo(padL + plotW, zeroY);
    ctx.stroke();

    ctx.fillStyle = "#6e7781";
    ctx.font = "11px Consolas, monospace";
    ctx.fillText(`+${maxPos.toFixed(2)}`, 8, botY + 8);
    ctx.fillText(" 0.00", 10, zeroY + 4);
    ctx.fillText(`-${maxNeg.toFixed(2)}`, 8, botY + botH + 2);

    const diffBarW = Math.max(4, slotW * 0.62);
    for (let i = 0; i < N; i++) {
      const cx = padL + i * slotW + slotW * 0.5;
      const v = diff[i];
      const bh = (Math.abs(v) / totalSpan) * botH;
      if (v >= 0) {
        ctx.fillStyle = targets.includes(i) ? "#2e7d5b" : "#1d4e89";
        ctx.fillRect(cx - diffBarW / 2, zeroY - bh, diffBarW, bh);
      } else {
        ctx.fillStyle = "rgba(184, 74, 57, 0.72)";
        ctx.fillRect(cx - diffBarW / 2, zeroY, diffBarW, bh);
      }

      const nearTarget = targets.some((t) => Math.abs(i - t) === 1);
      const showLabel = i === 0 || targets.includes(i) || (!nearTarget && (i % (N > 30 ? 4 : 3) === 0 || i === N - 1));
      if (showLabel) {
        ctx.fillStyle = targets.includes(i) ? "#2e7d5b" : "#6e7781";
        ctx.font = targets.includes(i) ? "700 10.5px 'Segoe UI', Arial, sans-serif" : "10px Consolas, monospace";
        ctx.textAlign = "center";
        ctx.fillText(labels[i], cx, botY + botH + 18);
      }
    }
    ctx.textAlign = "left";
  }

  if (scenarioSelect) {
    scenarioSelect.addEventListener("change", () => {
      if (scenarioSelect.value === "real") {
        lambdaSlider.value = realTrace.learned_lambda.toFixed(2);
      } else {
        lambdaSlider.value = "0.75";
      }
      renderSandbox();
    });
  }
  if (lambdaSlider) lambdaSlider.addEventListener("input", renderSandbox);
  if (noiseSlider) noiseSlider.addEventListener("input", renderSandbox);

  /* ==================== 3. Interactive Lab 02: Layer Depth & Gradient Flow ==================== */
  const layerSlider = document.getElementById("layerSlider");
  const layerVal = document.getElementById("layerVal");
  const gLambdaInit = document.getElementById("gLambdaInit");
  const gScaleFactor = document.getElementById("gScaleFactor");
  const gGradAmp = document.getElementById("gGradAmp");
  const layerCanvas = document.getElementById("layerCanvas");

  function lambdaInitFn(l) {
    return 0.8 - 0.6 * Math.exp(-0.3 * (l - 1));
  }

  function renderLayerPlot() {
    if (!layerCanvas || !layerSlider) return;
    const curL = parseInt(layerSlider.value, 10);
    const lamI = lambdaInitFn(curL);
    const scale = 1 - lamI;
    const amp = 1 / scale;

    layerVal.textContent = `Layer l = ${curL}`;
    gLambdaInit.textContent = lamI.toFixed(3);
    gScaleFactor.textContent = scale.toFixed(3);
    gGradAmp.textContent = `${amp.toFixed(2)}×`;

    const ctx = layerCanvas.getContext("2d");
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = layerCanvas.clientWidth || 480;
    const cssH = 330;
    if (layerCanvas.width !== Math.round(cssW * dpr) || layerCanvas.height !== Math.round(cssH * dpr)) {
      layerCanvas.width = Math.round(cssW * dpr);
      layerCanvas.height = Math.round(cssH * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, cssW, cssH);

    const padL = 48;
    const padR = 22;
    const padT = 40;
    const padB = 42;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;

    ctx.fillStyle = "#181c24";
    ctx.font = "600 12.5px 'Segoe UI', Arial, sans-serif";
    ctx.fillText("Layer Depth Schedule: λ_init(l) and Gradient Scale (1 − λ_init)", padL, 22);

    ctx.strokeStyle = "#e8ecf2";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 5; g++) {
      const y = padT + (plotH * g) / 5;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      const yVal = 1.0 - g * 0.2;
      ctx.fillStyle = "#6e7781";
      ctx.font = "11px Consolas, monospace";
      ctx.fillText(yVal.toFixed(1), 12, y + 4);
    }

    const xOf = (l) => padL + ((l - 1) / 27) * plotW;
    const yOf = (v) => padT + (1 - v) * plotH;

    // Curve 1: lambda_init(l)
    ctx.strokeStyle = "#1d4e89";
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    for (let l = 1; l <= 28; l++) {
      const px = xOf(l);
      const py = yOf(lambdaInitFn(l));
      if (l === 1) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Curve 2: 1 - lambda_init(l)
    ctx.strokeStyle = "#b8731b";
    ctx.lineWidth = 2.4;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    for (let l = 1; l <= 28; l++) {
      const px = xOf(l);
      const py = yOf(1 - lambdaInitFn(l));
      if (l === 1) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    const curX = xOf(curL);
    ctx.strokeStyle = "rgba(184, 74, 57, 0.45)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(curX, padT);
    ctx.lineTo(curX, padT + plotH);
    ctx.stroke();

    const drawDot = (x, y, color) => {
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(x, y, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, 4.2, 0, Math.PI * 2);
      ctx.fill();
    };
    drawDot(curX, yOf(lamI), "#1d4e89");
    drawDot(curX, yOf(scale), "#b8731b");

    ctx.fillStyle = "#6e7781";
    ctx.font = "11px Consolas, monospace";
    ctx.textAlign = "center";
    [1, 5, 10, 15, 20, 28].forEach((l) => {
      ctx.fillText(`L${l}`, xOf(l), padT + plotH + 18);
    });
    ctx.textAlign = "left";

    ctx.fillStyle = "#1d4e89";
    ctx.fillRect(padL + 8, padT + plotH - 36, 14, 3);
    ctx.fillStyle = "#181c24";
    ctx.font = "11px 'Segoe UI', Arial, sans-serif";
    ctx.fillText("λ_init(l) → 0.80", padL + 28, padT + plotH - 31);

    ctx.fillStyle = "#b8731b";
    ctx.fillRect(padL + 8, padT + plotH - 18, 14, 3);
    ctx.fillStyle = "#181c24";
    ctx.fillText("1 − λ_init(l) → 0.20", padL + 28, padT + plotH - 13);
  }

  if (layerSlider) layerSlider.addEventListener("input", renderLayerPlot);

  /* ==================== 4. Interactive Lab 03: Kernel Switcher ==================== */
  const kernelCards = document.querySelectorAll("#kernelGrid .tensor-card");
  const kernelDetail = document.getElementById("kernelDetail");

  const KERNEL_INFO = {
    std: "<strong>Selected — Standard MHA (FlashAttention-2):</strong> Each layer holds 4<i>d</i><sub>model</sub><sup>2</sup> projection parameters and invokes a single fused attention kernel. It serves as the 1.00× throughput baseline without differential noise cancellation.",
    diff1: "<strong>Selected — FlashDiffAttn_1 (Paper Appendix A Benchmark):</strong> Designed for libraries supporting different Q/K and V head dimensions (e.g., <code>xformers</code> or the authors' <code>customized-flash-attention</code> at <code>aka.ms/flash-diff</code>). Requires only 2 <code>flash_attn</code> calls without splitting <i>V</i>, with 13B-2K throughput down only <strong>6%</strong> in training and <strong>5%</strong> in prefill.",
    diff2: "<strong>Selected — FlashDiffAttn_2 (Standard FlashAttention-2, No Custom Kernel):</strong> Designed for official <code>flash-attention</code> packages that require matching Q/K/V head dimensions. Splits <i>V</i> into [<i>V</i><sub>1</sub>, <i>V</i><sub>2</sub>], performs 4 standard <code>flash_attn</code> calls, and concatenates before subtracting—deployable without compiling custom kernels."
  };

  kernelCards.forEach((card) => {
    const activate = () => {
      const k = card.getAttribute("data-kernel");
      kernelCards.forEach((c) => c.classList.remove("selected"));
      card.classList.add("selected");
      if (kernelDetail && KERNEL_INFO[k]) {
        kernelDetail.innerHTML = KERNEL_INFO[k];
      }
    };
    card.addEventListener("click", activate);
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        activate();
      }
    });
  });

  /* ==================== 5. Tab Switching (Reproduction & Benchmarks) ==================== */
  const tabBtns = document.querySelectorAll(".tab-btn[data-tab-group]");
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const group = btn.getAttribute("data-tab-group");
      const targetId = btn.getAttribute("data-tab");

      document.querySelectorAll(`.tab-btn[data-tab-group="${group}"]`).forEach((b) => {
        const isAct = b === btn;
        b.classList.toggle("active", isAct);
        b.setAttribute("aria-selected", isAct ? "true" : "false");
      });
      document.querySelectorAll(`.tab-panel[data-panel-group="${group}"]`).forEach((panel) => {
        panel.classList.toggle("active", panel.id === targetId);
      });
    });
  });

  /* ==================== 6. BibTeX Copy Button ==================== */
  const copyBibBtn = document.getElementById("copyBibBtn");
  const bibtexCode = document.getElementById("bibtexCode");

  if (copyBibBtn && bibtexCode) {
    copyBibBtn.addEventListener("click", () => {
      const text = bibtexCode.textContent || "";
      const markCopied = () => {
        copyBibBtn.textContent = "Copied";
        setTimeout(() => {
          copyBibBtn.textContent = "Copy BibTeX";
        }, 1800);
      };

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(markCopied).catch(() => {
          fallbackCopy(text);
          markCopied();
        });
      } else {
        fallbackCopy(text);
        markCopied();
      }
    });
  }

  function fallbackCopy(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); } catch (_) {}
    document.body.removeChild(ta);
  }

  /* ==================== 7. Initial Render & Responsive Resize ==================== */
  renderSandbox();
  renderLayerPlot();
  window.addEventListener("resize", () => {
    renderSandbox();
    renderLayerPlot();
  });
})();
