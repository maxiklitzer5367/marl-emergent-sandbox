/**
 * Zero-dependency High-DPI Canvas multi-series real-time learning curve charts.
 */
const SERIES_PALETTE = [
  "#22d3ee",
  "#22c55e",
  "#f59e0b",
  "#a78bfa",
  "#f43f5e",
  "#38bdf8",
  "#fb923c",
  "#e879f9",
];

function _fmtNum(v) {
  const abs = Math.abs(v);
  if (abs >= 10000) return `${(v / 1000).toFixed(1)}k`;
  if (abs >= 100) return v.toFixed(0);
  if (abs >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

class LiveLineChart {
  constructor(canvasEl, options = {}) {
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext("2d");
    this.options = options;
    this.seriesList = [];
    this._ro = new ResizeObserver(() => this.draw());
    this._ro.observe(canvasEl);
  }

  setSeries(seriesList) {
    // seriesList: Array<{ label: string, color?: string, points: Array<{step, value}> }>
    this.seriesList = seriesList.filter((s) => s.points && s.points.length > 0);
    this.draw();
  }

  draw() {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(120, Math.floor(rect.width));
    const h = Math.max(80, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    if (this.canvas.width !== w * dpr || this.canvas.height !== h * dpr) {
      this.canvas.width = w * dpr;
      this.canvas.height = h * dpr;
    }

    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const padL = 44;
    const padR = 10;
    const padT = this.seriesList.length > 1 ? 18 : 8;
    const padB = 16;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);

    if (!this.seriesList.length) {
      ctx.fillStyle = "rgba(148, 163, 184, 0.45)";
      ctx.font = `500 11px "Cascadia Code", monospace`;
      ctx.textAlign = "center";
      ctx.fillText("Warte auf Trainingsdaten…", w * 0.5, h * 0.54);
      return;
    }

    let minY = Infinity;
    let maxY = -Infinity;
    let minX = Infinity;
    let maxX = -Infinity;

    for (const s of this.seriesList) {
      for (const p of s.points) {
        if (!Number.isFinite(p.value) || !Number.isFinite(p.step)) continue;
        if (p.value < minY) minY = p.value;
        if (p.value > maxY) maxY = p.value;
        if (p.step < minX) minX = p.step;
        if (p.step > maxX) maxX = p.step;
      }
    }

    if (!Number.isFinite(minY)) return;
    if (Math.abs(maxY - minY) < 1e-5) {
      minY -= 0.5;
      maxY += 0.5;
    } else {
      const margin = (maxY - minY) * 0.1;
      minY -= margin;
      maxY += margin;
    }
    if (Math.abs(maxX - minX) < 1) maxX = minX + 1;

    const toX = (sx) => padL + ((sx - minX) / (maxX - minX)) * plotW;
    const toY = (vy) => padT + plotH - ((vy - minY) / (maxY - minY)) * plotH;

    // Horizontal grid lines + Y ticks
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.fillStyle = "rgba(148, 163, 184, 0.65)";
    ctx.lineWidth = 1;
    ctx.font = `500 9.5px "Cascadia Code", monospace`;
    ctx.textAlign = "right";
    const ticks = 3;
    for (let i = 0; i <= ticks; i++) {
      const frac = i / ticks;
      const y = padT + plotH * frac;
      const val = maxY - frac * (maxY - minY);
      ctx.beginPath();
      ctx.setLineDash([3, 3]);
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillText(_fmtNum(val), padL - 5, y + 3);
    }

    // X step range hint
    ctx.textAlign = "left";
    ctx.fillText(`${Math.round(minX)}`, padL, h - 4);
    ctx.textAlign = "right";
    ctx.fillText(`${Math.round(maxX)} steps`, padL + plotW, h - 4);

    // Draw series lines
    this.seriesList.forEach((s, idx) => {
      const color = s.color || SERIES_PALETTE[idx % SERIES_PALETTE.length];
      const pts = s.points;
      if (pts.length < 1) return;

      ctx.beginPath();
      pts.forEach((p, i) => {
        const px = toX(p.step);
        const py = toY(p.value);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.lineJoin = "round";
      ctx.stroke();

      // Subtle gradient fill on primary series only
      if (idx === 0 && pts.length > 1) {
        const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
        grad.addColorStop(0, `${color}38`);
        grad.addColorStop(1, `${color}00`);
        ctx.lineTo(toX(pts[pts.length - 1].step), padT + plotH);
        ctx.lineTo(toX(pts[0].step), padT + plotH);
        ctx.closePath();
        ctx.fillStyle = grad;
        ctx.fill();
      }
    });

    // Inline legend when multiple curves exist
    if (this.seriesList.length > 1) {
      let lx = padL;
      ctx.font = `600 9.5px "Inter", sans-serif`;
      ctx.textAlign = "left";
      for (let i = 0; i < Math.min(this.seriesList.length, 4); i++) {
        const s = this.seriesList[i];
        const color = s.color || SERIES_PALETTE[i % SERIES_PALETTE.length];
        ctx.fillStyle = color;
        ctx.fillRect(lx, 5, 8, 4);
        ctx.fillStyle = "#cbd5e1";
        const lbl = s.label.slice(0, 14);
        ctx.fillText(lbl, lx + 11, 10);
        lx += ctx.measureText(lbl).width + 22;
      }
    }
  }
}

export class AnalyticsCharts {
  constructor() {
    this.rewardChart = new LiveLineChart(document.getElementById("chart-reward"));
    this.lengthChart = new LiveLineChart(document.getElementById("chart-length"));
    this.lossChart = new LiveLineChart(document.getElementById("chart-loss"));
    this.eloChart = new LiveLineChart(document.getElementById("chart-elo"));

    this.lblReward = document.getElementById("lbl-reward-last");
    this.lblLen = document.getElementById("lbl-len-last");
    this.lblLoss = document.getElementById("lbl-loss-last");
    this.lblElo = document.getElementById("lbl-elo-last");
    this.metaBox = document.getElementById("analytics-latest");
  }

  _pickSeries(seriesDict, prefix) {
    const out = [];
    let ci = 0;
    for (const [key, pts] of Object.entries(seriesDict || {})) {
      if (key.startsWith(`${prefix}:`) && Array.isArray(pts) && pts.length > 0) {
        const group = key.slice(prefix.length + 1);
        out.push({ label: group, color: SERIES_PALETTE[ci % SERIES_PALETTE.length], points: pts });
        ci++;
      }
    }
    return out;
  }

  update(telemetry) {
    if (!telemetry) return;
    const series = telemetry.series || {};
    const latest = telemetry.latest || {};

    // Reward curves (team or group rewards)
    let rewSeries = this._pickSeries(series, "group_reward");
    if (!rewSeries.length) rewSeries = this._pickSeries(series, "episode_reward");
    this.rewardChart.setSeries(rewSeries);
    if (rewSeries.length) {
      const last = rewSeries[0].points[rewSeries[0].points.length - 1]?.value ?? 0;
      this.lblReward.textContent = _fmtNum(last);
    }

    // Episode length
    const lenSeries = this._pickSeries(series, "episode_length");
    this.lengthChart.setSeries(lenSeries);
    if (lenSeries.length) {
      const last = lenSeries[0].points[lenSeries[0].points.length - 1]?.value ?? 0;
      this.lblLen.textContent = `${last.toFixed(0)} steps`;
    }

    // Loss & Entropy (combined from first available group)
    const lossSeries = [];
    const pgS = this._pickSeries(series, "policy_loss");
    const vlS = this._pickSeries(series, "value_loss");
    const entS = this._pickSeries(series, "entropy");
    if (pgS.length) lossSeries.push({ label: "P-Loss", color: "#22d3ee", points: pgS[0].points });
    if (vlS.length) lossSeries.push({ label: "V-Loss", color: "#f59e0b", points: vlS[0].points });
    if (entS.length) lossSeries.push({ label: "Entropie", color: "#a78bfa", points: entS[0].points });
    this.lossChart.setSeries(lossSeries);
    if (entS.length) {
      const lastE = entS[0].points[entS[0].points.length - 1]?.value ?? 0;
      this.lblLoss.textContent = `H=${_fmtNum(lastE)}`;
    }

    // Elo trajectory
    const eloSeries = this._pickSeries(series, "elo_rating");
    this.eloChart.setSeries(eloSeries);
    if (eloSeries.length) {
      const top = Math.max(...eloSeries.map((s) => s.points[s.points.length - 1]?.value ?? 1200));
      this.lblElo.textContent = `Top ${top.toFixed(0)}`;
    }

    // Summary scalar grid
    if (this.metaBox) {
      const interesting = [
        ["KL", "approx_kl:"],
        ["ClipFrac", "clip_fraction:"],
        ["ExplVar", "explained_var:"],
        ["LR", "lr:"],
        ["EntCoef", "entropy_coef:"],
        ["EvoGen", "evolution_generation:"],
      ];
      const items = [];
      for (const [label, pref] of interesting) {
        const entry = Object.entries(latest).find(([k]) => k.startsWith(pref));
        if (entry) {
          items.push(
            `<div class="meta-item"><span class="kpi-label">${label}</span><span class="mono-sm">${_fmtNum(entry[1])}</span></div>`
          );
        }
      }
      this.metaBox.innerHTML = items.join("");
    }
  }
}