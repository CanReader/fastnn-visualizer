/* eslint-disable no-undef */
(() => {
  const INPUT_SIZE = 28;
  const OUTPUT_SIZE = 10;
  const CANVAS_SIZE = 280;

  // SVG viewBox is 900x560. These numbers control the three columns.
  const NET_H = 560;
  const INPUT_X = 60;
  const HIDDEN_X = 450;
  const OUTPUT_X = 820;

  const OUTPUT_SPACING_Y = 44;

  // Populated from /api/architecture and recomputed whenever a retrain finishes.
  // hidden_size = the LAST hidden layer's neuron count (that's what we draw).
  const arch = {
    hiddenSize: 128,
    hiddenPositions: [],
    hiddenNodeRadius: 6,
    lastLayerIndex: 2, // index into /api/weights/:i for the output weight matrix
    outputWeights: null, // shape [10, hiddenSize], loaded on demand
  };

  // Pad setup.
  const pad = document.getElementById("pad");
  const padCtx = pad.getContext("2d", { willReadFrequently: true });
  padCtx.fillStyle = "#000";
  padCtx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
  padCtx.lineCap = "round";
  padCtx.lineJoin = "round";
  padCtx.strokeStyle = "#fff";
  padCtx.lineWidth = 22;

  let drawing = false;
  let lastX = 0, lastY = 0;

  function posFromEvent(e) {
    const r = pad.getBoundingClientRect();
    const x = (e.touches ? e.touches[0].clientX : e.clientX) - r.left;
    const y = (e.touches ? e.touches[0].clientY : e.clientY) - r.top;
    // Account for any CSS scaling of the canvas.
    return [x * (CANVAS_SIZE / r.width), y * (CANVAS_SIZE / r.height)];
  }

  function strokeStart(e) {
    drawing = true;
    [lastX, lastY] = posFromEvent(e);
    e.preventDefault();
  }
  function strokeMove(e) {
    if (!drawing) return;
    const [x, y] = posFromEvent(e);
    padCtx.beginPath();
    padCtx.moveTo(lastX, lastY);
    padCtx.lineTo(x, y);
    padCtx.stroke();
    [lastX, lastY] = [x, y];
    e.preventDefault();
  }
  function strokeEnd() {
    if (drawing) {
      drawing = false;
      predict();
    }
  }

  pad.addEventListener("mousedown", strokeStart);
  pad.addEventListener("mousemove", strokeMove);
  window.addEventListener("mouseup", strokeEnd);
  pad.addEventListener("touchstart", strokeStart, { passive: false });
  pad.addEventListener("touchmove", strokeMove, { passive: false });
  pad.addEventListener("touchend", strokeEnd);

  document.getElementById("clear-btn").addEventListener("click", () => {
    padCtx.fillStyle = "#000";
    padCtx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    clearVisuals();
  });
  document.getElementById("predict-btn").addEventListener("click", predict);

  const down = document.getElementById("downsampled");
  const downCtx = down.getContext("2d");
  downCtx.imageSmoothingEnabled = false;

  // Pipe from big pad -> 784-float input the model can actually use.
  // Crop to the ink bounding box, scale longest side to 20px, center by COM
  // in a 28x28 frame. Without this the model keeps predicting 8 for anything
  // that fills the whole canvas.
  function extractPixels() {
    const imgData = padCtx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE).data;
    let minX = CANVAS_SIZE, minY = CANVAS_SIZE, maxX = -1, maxY = -1;
    const THRESH = 0.02; // ignore faint anti-alias bleed
    for (let y = 0; y < CANVAS_SIZE; y++) {
      for (let x = 0; x < CANVAS_SIZE; x++) {
        const v = imgData[(y * CANVAS_SIZE + x) * 4] / 255;
        if (v > THRESH) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    const out = new Float32Array(INPUT_SIZE * INPUT_SIZE);
    if (maxX < minX) {
      paintPreview(out);
      return out;
    }

    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    const TARGET = 20;
    const scale = TARGET / Math.max(bw, bh);
    const tw = Math.max(1, Math.round(bw * scale));
    const th = Math.max(1, Math.round(bh * scale));

    // drawImage gives us a bilinear scale for free.
    const tmp = document.createElement("canvas");
    tmp.width = tw; tmp.height = th;
    const tctx = tmp.getContext("2d");
    tctx.imageSmoothingEnabled = true;
    tctx.imageSmoothingQuality = "high";
    tctx.drawImage(pad, minX, minY, bw, bh, 0, 0, tw, th);
    const scaledData = tctx.getImageData(0, 0, tw, th).data;

    const scaled = new Float32Array(tw * th);
    let sx = 0, sy = 0, total = 0;
    for (let y = 0; y < th; y++) {
      for (let x = 0; x < tw; x++) {
        const v = scaledData[(y * tw + x) * 4] / 255;
        scaled[y * tw + x] = v;
        sx += v * x;
        sy += v * y;
        total += v;
      }
    }
    const comX = total > 0 ? sx / total : tw / 2;
    const comY = total > 0 ? sy / total : th / 2;

    const offX = Math.round(14 - comX);
    const offY = Math.round(14 - comY);
    for (let y = 0; y < th; y++) {
      for (let x = 0; x < tw; x++) {
        const dx = x + offX;
        const dy = y + offY;
        if (dx >= 0 && dx < INPUT_SIZE && dy >= 0 && dy < INPUT_SIZE) {
          out[dy * INPUT_SIZE + dx] = scaled[y * tw + x];
        }
      }
    }

    paintPreview(out);
    return out;
  }

  function paintPreview(pixels) {
    const preview = downCtx.createImageData(INPUT_SIZE, INPUT_SIZE);
    for (let i = 0; i < INPUT_SIZE * INPUT_SIZE; i++) {
      const v = Math.round(pixels[i] * 255);
      preview.data[i * 4 + 0] = v;
      preview.data[i * 4 + 1] = v;
      preview.data[i * 4 + 2] = v;
      preview.data[i * 4 + 3] = 255;
    }
    const tmp = document.createElement("canvas");
    tmp.width = INPUT_SIZE; tmp.height = INPUT_SIZE;
    tmp.getContext("2d").putImageData(preview, 0, 0);
    downCtx.clearRect(0, 0, down.width, down.height);
    downCtx.drawImage(tmp, 0, 0, down.width, down.height);
  }

  async function predict() {
    const pixels = extractPixels();
    // Blank canvas: don't bother the server.
    const total = pixels.reduce((a, b) => a + b, 0);
    if (total < 1.0) {
      clearVisuals();
      return;
    }
    let resp;
    try {
      const r = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pixels: Array.from(pixels) }),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      resp = await r.json();
    } catch (err) {
      console.error("predict failed", err);
      return;
    }
    renderProbabilities(resp.probabilities, resp.prediction, resp.confidence);
    renderNetwork(pixels, resp.hidden, resp.probabilities, resp.prediction);
  }

  function clearVisuals() {
    renderProbabilities(new Array(OUTPUT_SIZE).fill(0), -1, 0);
    renderNetwork(new Float32Array(INPUT_SIZE * INPUT_SIZE),
                  new Array(arch.hiddenSize).fill(0),
                  new Array(OUTPUT_SIZE).fill(0),
                  -1);
  }

  const probsEl = document.getElementById("probs");
  for (let d = 0; d < OUTPUT_SIZE; d++) {
    const row = document.createElement("div");
    row.className = "prob-row";
    row.dataset.digit = d;
    row.innerHTML = `
      <span class="prob-digit">${d}</span>
      <div class="prob-bar-outer"><div class="prob-bar-inner" style="width:0%"></div></div>
      <span class="prob-value">0.0%</span>
    `;
    probsEl.appendChild(row);
  }

  function renderProbabilities(probs, winner, confidence) {
    const rows = probsEl.querySelectorAll(".prob-row");
    rows.forEach((row, i) => {
      const bar = row.querySelector(".prob-bar-inner");
      const val = row.querySelector(".prob-value");
      const p = probs[i] ?? 0;
      bar.style.width = `${(p * 100).toFixed(1)}%`;
      val.textContent = `${(p * 100).toFixed(1)}%`;
      row.classList.toggle("winner", i === winner);
    });
    const v = document.getElementById("verdict-digit");
    const c = document.getElementById("verdict-confidence");
    if (winner < 0) {
      v.textContent = "—";
      c.textContent = "—";
    } else {
      v.textContent = winner;
      c.textContent = `${(confidence * 100).toFixed(1)}% confident`;
    }
  }

  const svg = document.getElementById("network");
  const SVG_NS = "http://www.w3.org/2000/svg";

  const inputPixelSize = 7;
  const inputGridX = INPUT_X;
  const inputGridY = (NET_H - INPUT_SIZE * inputPixelSize) / 2;

  // Rebuilt whenever the hidden layer size changes.
  function computeHiddenLayout(n) {
    // Pick columns that keep the grid readable across a wide range of sizes.
    const cols = n <= 32 ? 4 : n <= 128 ? 8 : 16;
    const rows = Math.ceil(n / cols);
    // Vertical spacing fits within the SVG height minus top/bottom margin.
    const available = NET_H - 80;
    const spacingY = rows > 1 ? Math.min(30, available / (rows - 1)) : 0;
    const spacingX = cols <= 4 ? 26 : cols <= 8 ? 16 : 10;
    const radius = Math.max(2.5, Math.min(6, spacingY * 0.3));
    const totalH = (rows - 1) * spacingY;
    const startY = (NET_H - totalH) / 2;
    const totalW = (cols - 1) * spacingX;
    const startX = HIDDEN_X - totalW / 2;
    const positions = [];
    for (let i = 0; i < n; i++) {
      const r = Math.floor(i / cols);
      const c = i % cols;
      positions.push({ x: startX + c * spacingX, y: startY + r * spacingY });
    }
    arch.hiddenPositions = positions;
    arch.hiddenNodeRadius = radius;
  }

  const outputPositions = [];
  {
    const totalH = (OUTPUT_SIZE - 1) * OUTPUT_SPACING_Y;
    const startY = (NET_H - totalH) / 2;
    for (let d = 0; d < OUTPUT_SIZE; d++) {
      outputPositions.push({ x: OUTPUT_X, y: startY + d * OUTPUT_SPACING_Y });
    }
  }

  // Must match style.css.
  const COLOR_PAPER = "#f5f1e8";
  const COLOR_INK = "#1a1713";
  const COLOR_INK_DIM = "#6f6a5e";
  const COLOR_RULE = "#d5cebd";
  const COLOR_RULE_STRONG = "#2a2620";
  const COLOR_ACCENT = "#b53d2e";

  function colorForActivation(a, max) {
    const t = max > 0 ? Math.min(1, a / max) : 0;
    const lo = [236, 231, 217];
    const hi = [181, 61, 46];
    const r = Math.round(lo[0] + (hi[0] - lo[0]) * t);
    const g = Math.round(lo[1] + (hi[1] - lo[1]) * t);
    const b = Math.round(lo[2] + (hi[2] - lo[2]) * t);
    return `rgb(${r},${g},${b})`;
  }

  function makeEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    return el;
  }

  async function loadWeights() {
    // Only the final layer's weight matrix is drawn as edges in the viz.
    const r = await fetch(`/api/weights/${arch.lastLayerIndex}`).then(r => r.json());
    arch.outputWeights = reshape(r.data, r.shape);
  }

  function reshape(flat, shape) {
    const [rows, cols] = shape;
    const out = [];
    for (let r = 0; r < rows; r++) out.push(flat.slice(r * cols, (r + 1) * cols));
    return out;
  }

  function renderNetwork(pixels, hidden, probs, winner) {
    while (svg.firstChild) svg.removeChild(svg.firstChild);

    const hiddenMax = hidden.reduce((m, v) => Math.max(m, v), 0);
    const H = arch.hiddenSize;

    svg.appendChild(textEl(INPUT_X + INPUT_SIZE * inputPixelSize / 2, 24,
                           "input · 28×28", "label"));
    svg.appendChild(textEl(HIDDEN_X, 24, `hidden · ${H} · ${arch.activation || "relu"}`, "label"));
    svg.appendChild(textEl(OUTPUT_X, 24, "output · 10", "label"));

    // Edges first so nodes sit on top. Top-K by |weight * activation| keeps
    // the graph readable no matter how big the hidden layer is.
    if (arch.outputWeights) {
      const W = arch.outputWeights;
      const contribs = [];
      for (let o = 0; o < OUTPUT_SIZE; o++) {
        for (let h = 0; h < H; h++) {
          const w = W[o][h];
          const contrib = w * (hidden[h] || 0);
          if (Math.abs(contrib) > 0.001) contribs.push({ o, h, contrib });
        }
      }
      contribs.sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib));
      const topK = Math.min(200, contribs.length);
      const maxAbs = contribs.length ? Math.abs(contribs[0].contrib) : 1;
      const posRGB = "61,90,61";
      const negRGB = "138,63,66";
      for (let k = 0; k < topK; k++) {
        const { o, h, contrib } = contribs[k];
        const hp = arch.hiddenPositions[h];
        const op = outputPositions[o];
        if (!hp) continue;
        const t = Math.abs(contrib) / (maxAbs || 1);
        const stroke = contrib >= 0 ? `rgba(${posRGB},` : `rgba(${negRGB},`;
        svg.appendChild(makeEl("line", {
          x1: hp.x, y1: hp.y, x2: op.x, y2: op.y,
          stroke: stroke + (0.18 + 0.5 * t).toFixed(3) + ")",
          "stroke-width": (0.4 + 1.7 * t).toFixed(2),
        }));
      }
    }

    // 28x28 input grid, rendered so it blends into the paper background.
    for (let y = 0; y < INPUT_SIZE; y++) {
      for (let x = 0; x < INPUT_SIZE; x++) {
        const p = pixels[y * INPUT_SIZE + x];
        const lo = [236, 231, 217];
        const hi = [26, 23, 19];
        const rr = Math.round(lo[0] + (hi[0] - lo[0]) * p);
        const gg = Math.round(lo[1] + (hi[1] - lo[1]) * p);
        const bb = Math.round(lo[2] + (hi[2] - lo[2]) * p);
        svg.appendChild(makeEl("rect", {
          x: inputGridX + x * inputPixelSize,
          y: inputGridY + y * inputPixelSize,
          width: inputPixelSize,
          height: inputPixelSize,
          fill: `rgb(${rr},${gg},${bb})`,
          stroke: COLOR_PAPER,
          "stroke-width": 0.15,
        }));
      }
    }
    svg.appendChild(makeEl("rect", {
      x: inputGridX - 1, y: inputGridY - 1,
      width: INPUT_SIZE * inputPixelSize + 2,
      height: INPUT_SIZE * inputPixelSize + 2,
      fill: "none", stroke: COLOR_RULE_STRONG, "stroke-width": 1,
    }));

    arch.hiddenPositions.forEach((pos, i) => {
      const a = hidden[i] ?? 0;
      svg.appendChild(makeEl("circle", {
        cx: pos.x, cy: pos.y, r: arch.hiddenNodeRadius,
        fill: colorForActivation(a, hiddenMax || 1),
        stroke: COLOR_RULE,
        "stroke-width": 0.7,
      }));
    });

    outputPositions.forEach((pos, i) => {
      const p = probs[i] ?? 0;
      const isWin = i === winner;
      svg.appendChild(makeEl("circle", {
        cx: pos.x, cy: pos.y, r: 16,
        fill: colorForActivation(p, 1),
        stroke: isWin ? COLOR_ACCENT : COLOR_RULE_STRONG,
        "stroke-width": isWin ? 2.5 : 1.1,
      }));
      svg.appendChild(textEl(pos.x, pos.y + 5, String(i), "digit",
                             isWin ? COLOR_PAPER : COLOR_INK));
      svg.appendChild(textEl(pos.x + 30, pos.y + 4,
                             `${(p * 100).toFixed(1)}%`, "digit-side",
                             isWin ? COLOR_ACCENT : COLOR_INK_DIM));
    });
  }

  function textEl(x, y, text, cls, color) {
    const el = makeEl("text", {
      x, y,
      "text-anchor": "middle",
      fill: color || (cls === "label" ? COLOR_INK_DIM : COLOR_INK),
      "font-family": "ui-monospace, 'SF Mono', Menlo, monospace",
      "font-size": cls === "label" ? 11 : cls === "digit" ? 13 : 11,
      "font-weight": cls === "digit" ? 600 : 400,
    });
    if (cls === "digit-side") el.setAttribute("text-anchor", "start");
    el.textContent = text;
    return el;
  }

  async function refreshArchitecture() {
    const meta = await fetch("/api/architecture").then(r => r.json());
    const sizes = [meta.layers[0].in_features, ...meta.layers.map(l => l.out_features)];
    document.getElementById("meta-arch").textContent = sizes.join(" → ");
    document.getElementById("meta-params").textContent =
      `${meta.total_parameters.toLocaleString()} params`;
    document.getElementById("meta-acc").textContent =
      `test acc ${(meta.test_accuracy * 100).toFixed(2)}%`;

    // Last hidden layer size = last entry in hidden_sizes. Update layout.
    arch.hiddenSize = meta.hidden_sizes[meta.hidden_sizes.length - 1];
    arch.activation = meta.activation;
    arch.lastLayerIndex = meta.hidden_sizes.length;
    computeHiddenLayout(arch.hiddenSize);

    // Reflect the live config into the form so it's always in sync.
    document.getElementById("hidden-sizes").value = meta.hidden_sizes.join(", ");
    document.getElementById("activation").value = meta.activation;
  }

  async function refreshWeights() {
    try {
      await loadWeights();
    } catch (err) {
      console.warn("weights not available", err);
      arch.outputWeights = null;
    }
  }

  // --- retrain -----------------------------------------------------------
  const trainBtn = document.getElementById("train-btn");
  const statusEl = document.getElementById("train-status");
  let pollTimer = null;

  function parseHiddenSizes(raw) {
    return raw.split(/[, ]+/).map(s => s.trim()).filter(Boolean).map(Number);
  }

  trainBtn.addEventListener("click", async () => {
    const rawSizes = document.getElementById("hidden-sizes").value;
    const sizes = parseHiddenSizes(rawSizes);
    if (!sizes.length || sizes.length > 4 || sizes.some(n => !Number.isFinite(n) || n < 4 || n > 1024)) {
      statusEl.className = "train-status error";
      statusEl.textContent = "hidden sizes must be 1-4 ints in 4..1024 (got: " + rawSizes + ")";
      return;
    }
    const activation = document.getElementById("activation").value;
    const epochs = Math.max(1, Math.min(30, parseInt(document.getElementById("epochs").value, 10) || 8));
    const augment = document.getElementById("augment").checked;

    trainBtn.disabled = true;
    statusEl.className = "train-status busy";
    statusEl.textContent = "submitting...";

    let resp;
    try {
      resp = await fetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ hidden_sizes: sizes, activation, epochs, augment }),
      });
    } catch (err) {
      trainBtn.disabled = false;
      statusEl.className = "train-status error";
      statusEl.textContent = "network error: " + err.message;
      return;
    }
    if (!resp.ok) {
      const msg = await resp.text();
      trainBtn.disabled = false;
      statusEl.className = "train-status error";
      statusEl.textContent = "rejected: " + msg;
      return;
    }

    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(pollTraining, 600);
  });

  async function pollTraining() {
    let p;
    try {
      p = await fetch("/api/train/status").then(r => r.json());
    } catch (err) { return; }

    if (p.error) {
      clearInterval(pollTimer); pollTimer = null;
      trainBtn.disabled = false;
      statusEl.className = "train-status error";
      statusEl.textContent = "failed: " + p.error;
      return;
    }

    if (p.active && !p.done) {
      const pct = p.total_batches > 0 ? (p.batch / p.total_batches * 100).toFixed(0) : 0;
      statusEl.className = "train-status busy";
      statusEl.textContent =
        `epoch ${p.epoch}/${p.total_epochs}  batch ${p.batch}/${p.total_batches} (${pct}%)
loss ${p.train_loss.toFixed(4)}  train_acc ${(p.train_acc * 100).toFixed(1)}%
${p.test_acc > 0 ? `test_acc ${(p.test_acc * 100).toFixed(2)}%  ` : ""}elapsed ${p.elapsed_sec.toFixed(1)}s`;
      return;
    }

    if (p.done) {
      clearInterval(pollTimer); pollTimer = null;
      trainBtn.disabled = false;
      statusEl.className = "train-status";
      statusEl.textContent = `done. test_acc ${(p.test_acc * 100).toFixed(2)}% in ${p.elapsed_sec.toFixed(1)}s`;
      await refreshArchitecture();
      await refreshWeights();
      clearVisuals();
    }
  }

  async function init() {
    try {
      await refreshArchitecture();
    } catch (err) {
      document.getElementById("meta-acc").textContent = "backend offline";
    }
    await refreshWeights();
    clearVisuals();

    // If a training job was already running when we loaded, pick up polling.
    try {
      const p = await fetch("/api/train/status").then(r => r.json());
      if (p.active && !p.done) {
        trainBtn.disabled = true;
        statusEl.className = "train-status busy";
        pollTimer = setInterval(pollTraining, 600);
      }
    } catch (err) {}
  }

  init();
})();
