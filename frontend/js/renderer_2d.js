/**
 * Luxury Tournament Chess (custom vector Staunton pieces + move arrows)
 * & Naval Tactical Radar Battleship Canvas renderer.
 */
function _drawStauntonPiece(ctx, type, isWhite, cx, cy, s) {
  ctx.save();
  ctx.translate(cx, cy);
  const scale = s / 100;
  ctx.scale(scale, scale);

  const grad = ctx.createLinearGradient(-22, -40, 24, 38);
  if (isWhite) {
    grad.addColorStop(0, "#ffffff");
    grad.addColorStop(0.55, "#e2e8f0");
    grad.addColorStop(1, "#94a3b8");
  } else {
    grad.addColorStop(0, "#475569");
    grad.addColorStop(0.5, "#1e293b");
    grad.addColorStop(1, "#090e1a");
  }

  ctx.fillStyle = grad;
  ctx.strokeStyle = isWhite ? "#1e293b" : "#94a3b8";
  ctx.lineWidth = 3.2;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.shadowColor = "rgba(0, 0, 0, 0.55)";
  ctx.shadowBlur = 7;
  ctx.shadowOffsetY = 3;

  // Base pedestal shared cleanly across pieces
  const drawBase = (w) => {
    ctx.beginPath();
    ctx.roundRect(-w, 26, w * 2, 12, 5);
    ctx.fill(); ctx.stroke();
  };

  if (type === "p") {
    ctx.beginPath();
    ctx.arc(0, -18, 13, 0, Math.PI * 2);
    ctx.fill(); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(-13, -6); ctx.quadraticCurveTo(-8, 14, -20, 26);
    ctx.lineTo(20, 26); ctx.quadraticCurveTo(8, 14, 13, -6);
    ctx.closePath(); ctx.fill(); ctx.stroke();
    drawBase(24);
  } else if (type === "r") {
    ctx.beginPath();
    ctx.moveTo(-24, -32); ctx.lineTo(-12, -32); ctx.lineTo(-12, -22);
    ctx.lineTo(-6, -22); ctx.lineTo(-6, -32); ctx.lineTo(6, -32);
    ctx.lineTo(6, -22); ctx.lineTo(12, -22); ctx.lineTo(12, -32);
    ctx.lineTo(24, -32); ctx.lineTo(24, -14); ctx.lineTo(16, -6);
    ctx.lineTo(20, 26); ctx.lineTo(-20, 26); ctx.lineTo(-16, -6); ctx.lineTo(-24, -14);
    ctx.closePath(); ctx.fill(); ctx.stroke();
    drawBase(27);
  } else if (type === "n") {
    ctx.beginPath();
    ctx.moveTo(-20, 26);
    ctx.quadraticCurveTo(-18, 4, -8, -4);
    ctx.lineTo(-22, -4); ctx.quadraticCurveTo(-28, -14, -12, -26);
    ctx.lineTo(-6, -36); ctx.lineTo(4, -30);
    ctx.quadraticCurveTo(24, -26, 24, 0);
    ctx.lineTo(18, 26);
    ctx.closePath(); ctx.fill(); ctx.stroke();
    // Eye dot
    ctx.shadowBlur = 0;
    ctx.fillStyle = isWhite ? "#1e293b" : "#38bdf8";
    ctx.beginPath(); ctx.arc(-9, -18, 3.2, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = grad;
    drawBase(26);
  } else if (type === "b") {
    ctx.beginPath();
    ctx.arc(0, -34, 6, 0, Math.PI * 2);
    ctx.fill(); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, -28);
    ctx.bezierCurveTo(22, -16, 18, 6, 12, 10);
    ctx.lineTo(20, 26); ctx.lineTo(-20, 26); ctx.lineTo(-12, 10);
    ctx.bezierCurveTo(-18, 6, -22, -16, 0, -28);
    ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.beginPath(); ctx.moveTo(-6, -10); ctx.lineTo(7, -19); ctx.stroke();
    drawBase(26);
  } else if (type === "q") {
    ctx.beginPath();
    ctx.moveTo(-26, -18); ctx.lineTo(-16, 2); ctx.lineTo(-12, -28);
    ctx.lineTo(-4, -2); ctx.lineTo(0, -34); ctx.lineTo(4, -2);
    ctx.lineTo(12, -28); ctx.lineTo(16, 2); ctx.lineTo(26, -18);
    ctx.lineTo(20, 26); ctx.lineTo(-20, 26);
    ctx.closePath(); ctx.fill(); ctx.stroke();
    [[-27, -21], [-12, -31], [0, -37], [12, -31], [27, -21]].forEach(([x, y]) => {
      ctx.beginPath(); ctx.arc(x, y, 4.2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    });
    drawBase(28);
  } else if (type === "k") {
    // Cross
    ctx.beginPath();
    ctx.roundRect(-3.5, -43, 7, 18, 2);
    ctx.roundRect(-10, -37, 20, 6.5, 2);
    ctx.fill(); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, -24);
    ctx.bezierCurveTo(26, -26, 28, -2, 16, 10);
    ctx.lineTo(21, 26); ctx.lineTo(-21, 26); ctx.lineTo(-16, 10);
    ctx.bezierCurveTo(-28, -2, -26, -26, 0, -24);
    ctx.closePath(); ctx.fill(); ctx.stroke();
    drawBase(29);
  }

  ctx.restore();
}

export class Renderer2D {
  constructor(canvasEl) {
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext("2d");
    this.lastFrame = null;
    this._ro = new ResizeObserver(() => this.redraw());
    this._ro.observe(canvasEl);
  }

  updateFrame(frame) {
    this.lastFrame = frame;
    this.redraw();
  }

  redraw() {
    if (!this.lastFrame?.board_state) return;
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(240, Math.floor(rect.width));
    const h = Math.max(240, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (this.canvas.width !== w * dpr || this.canvas.height !== h * dpr) {
      this.canvas.width = w * dpr;
      this.canvas.height = h * dpr;
    }
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const bg = ctx.createRadialGradient(w * 0.4, h * 0.28, 30, w * 0.5, h * 0.5, Math.max(w, h) * 0.85);
    bg.addColorStop(0, "#152038");
    bg.addColorStop(1, "#070b13");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const bs = this.lastFrame.board_state;
    if (bs.game_type === "chess") this._drawChess(ctx, w, h, bs);
    else if (bs.game_type === "battleship") this._drawBattleship(ctx, w, h, bs);
  }

  _drawChess(ctx, w, h, bs) {
    const showSide = w > 620;
    const sideW = showSide ? 230 : 0;
    const boardSize = Math.max(200, Math.floor(Math.min(w - sideW - 84, h - 135) / 8) * 8);
    const cell = boardSize / 8;
    const ox = Math.floor((w - sideW - boardSize) * 0.5);
    const oy = Math.floor((h - boardSize) * 0.5) - 6;

    // Beveled walnut/obsidian outer board frame
    ctx.save();
    ctx.fillStyle = "#161d2e";
    ctx.strokeStyle = "rgba(56, 189, 248, 0.28)";
    ctx.lineWidth = 2;
    ctx.shadowColor = "rgba(0,0,0,0.55)";
    ctx.shadowBlur = 24;
    ctx.beginPath();
    ctx.roundRect(ox - 16, oy - 16, boardSize + 32, boardSize + 32, 16);
    ctx.fill(); ctx.stroke();
    ctx.restore();

    const lf = bs.last_move?.from_rc;
    const lt = bs.last_move?.to_rc;
    const ck = bs.check_rc;

    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const x = ox + c * cell;
        const y = oy + r * cell;
        const light = (r + c) % 2 === 0;
        ctx.fillStyle = light ? "#384b68" : "#1d293e";
        ctx.fillRect(x, y, cell, cell);

        if (lf && lf[0] === r && lf[1] === c) {
          ctx.fillStyle = "rgba(245, 158, 11, 0.30)";
          ctx.fillRect(x, y, cell, cell);
        }
        if (lt && lt[0] === r && lt[1] === c) {
          ctx.fillStyle = "rgba(34, 211, 238, 0.32)";
          ctx.fillRect(x, y, cell, cell);
        }
        if (ck && ck[0] === r && ck[1] === c) {
          const g = ctx.createRadialGradient(x + cell * 0.5, y + cell * 0.5, 4, x + cell * 0.5, y + cell * 0.5, cell * 0.65);
          g.addColorStop(0, "rgba(244, 63, 94, 0.78)");
          g.addColorStop(1, "rgba(244, 63, 94, 0.12)");
          ctx.fillStyle = g;
          ctx.fillRect(x, y, cell, cell);
        }
      }
    }

    // Crisp translucent arrow showing last move
    if (lf && lt) {
      const x1 = ox + (lf[1] + 0.5) * cell;
      const y1 = oy + (lf[0] + 0.5) * cell;
      const x2 = ox + (lt[1] + 0.5) * cell;
      const y2 = oy + (lt[0] + 0.5) * cell;
      const ang = Math.atan2(y2 - y1, x2 - x1);
      ctx.save();
      ctx.strokeStyle = "rgba(34, 211, 238, 0.72)";
      ctx.fillStyle = "rgba(34, 211, 238, 0.85)";
      ctx.lineWidth = Math.max(3, cell * 0.08);
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2 - Math.cos(ang) * cell * 0.22, y2 - Math.sin(ang) * cell * 0.22);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(x2, y2);
      ctx.lineTo(x2 - Math.cos(ang - 0.55) * cell * 0.28, y2 - Math.sin(ang - 0.55) * cell * 0.28);
      ctx.lineTo(x2 - Math.cos(ang + 0.55) * cell * 0.28, y2 - Math.sin(ang + 0.55) * cell * 0.28);
      ctx.closePath(); ctx.fill();
      ctx.restore();
    }

    // Pieces
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const sym = bs.grid?.[r]?.[c];
        if (!sym) continue;
        const isWhite = sym === sym.toUpperCase();
        _drawStauntonPiece(ctx, sym.toLowerCase(), isWhite, ox + (c + 0.5) * cell, oy + (r + 0.52) * cell, cell * 0.82);
      }
    }

    // Board coordinates
    ctx.fillStyle = "rgba(148, 163, 184, 0.75)";
    ctx.font = `600 10.5px "Cascadia Code", monospace`;
    ctx.textAlign = "center";
    const files = "abcdefgh";
    for (let c = 0; c < 8; c++) ctx.fillText(files[c], ox + (c + 0.5) * cell, oy + boardSize + 13);
    ctx.textAlign = "right";
    for (let r = 0; r < 8; r++) ctx.fillText(String(8 - r), ox - 8, oy + (r + 0.56) * cell);

    if (showSide) {
      const sx = ox + boardSize + 36;
      let sy = oy;
      ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
      ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(sx - 14, sy - 10, 198, Math.min(boardSize + 20, 420), 14);
      ctx.fill(); ctx.stroke();

      ctx.textAlign = "left";
      ctx.fillStyle = "#6ee7b7";
      ctx.font = `700 10px "Cascadia Code", monospace`;
      ctx.fillText("✓ ZERO-CHEATING · FIDE", sx, sy + 8);

      sy += 30;
      ctx.fillStyle = "#f1f5f9";
      ctx.font = `800 15px "Inter", sans-serif`;
      ctx.fillText(bs.turn === "white" ? "Weiß am Zug" : "Schwarz am Zug", sx, sy);

      sy += 24;
      ctx.fillStyle = "#94a3b8";
      ctx.font = `500 11.5px "Cascadia Code", monospace`;
      ctx.fillText(`Legale Züge: ${bs.legal_moves_count ?? 0}`, sx, sy);
      sy += 19;
      ctx.fillText(`Zugnummer:   ${bs.fullmove_number ?? 1}`, sx, sy);
      if (bs.last_move?.san) {
        sy += 21;
        ctx.fillStyle = "#22d3ee";
        ctx.fillText(`Letzter:     ${bs.last_move.san}`, sx, sy);
      }
      if (bs.result && bs.result !== "*") {
        sy += 26;
        ctx.fillStyle = "#10b981";
        ctx.font = `700 12.5px "Inter", sans-serif`;
        ctx.fillText(bs.result, sx, sy);
      }

      sy += 30;
      ctx.fillStyle = "#64748b";
      ctx.font = `700 10px "Inter", sans-serif`;
      ctx.fillText("ZUGVERLAUF", sx, sy);
      sy += 17;
      ctx.fillStyle = "#cbd5e1";
      ctx.font = `500 11px "Cascadia Code", monospace`;
      const hist = bs.move_history || [];
      for (let i = Math.max(0, hist.length - 10); i < hist.length; i += 2) {
        const pair = hist[i + 1] ? `${hist[i]}   ${hist[i + 1]}` : hist[i];
        ctx.fillText(pair, sx, sy);
        sy += 16;
      }
    }
  }

  _drawBattleship(ctx, w, h, bs) {
    const n = bs.board_size || 10;
    const gap = 52;
    const gridPx = Math.max(150, Math.floor(Math.min((w - 110 - gap) * 0.5, h - 185) / n) * n);
    const cell = gridPx / n;
    const startX = Math.floor((w - (gridPx * 2 + gap)) * 0.5);
    const startY = Math.floor((h - gridPx) * 0.5) - 6;

    const drawRadar = (ox, oy, label, ships, shots, active, accent, left) => {
      ctx.save();
      ctx.fillStyle = active ? accent : "#94a3b8";
      ctx.font = `700 13px "Inter", sans-serif`;
      ctx.textAlign = "left";
      ctx.fillText(`${label} · ${left} Schiffe aktiv`, ox, oy - 16);

      ctx.fillStyle = "#0a1628";
      ctx.strokeStyle = active ? accent : "rgba(148, 163, 184, 0.22)";
      ctx.lineWidth = active ? 2.4 : 1.2;
      ctx.beginPath();
      ctx.roundRect(ox - 8, oy - 8, gridPx + 16, gridPx + 16, 12);
      ctx.fill(); ctx.stroke();

      for (let r = 0; r < n; r++) {
        for (let c = 0; c < n; c++) {
          const x = ox + c * cell;
          const y = oy + r * cell;
          ctx.fillStyle = (r + c) % 2 === 0 ? "#0d1f36" : "#102742";
          ctx.fillRect(x, y, cell, cell);

          if (ships?.[r]?.[c] === 1) {
            ctx.fillStyle = "rgba(56, 189, 248, 0.36)";
            ctx.beginPath();
            ctx.roundRect(x + 3, y + 3, cell - 6, cell - 6, 4);
            ctx.fill();
            ctx.strokeStyle = "rgba(125, 211, 252, 0.65)";
            ctx.lineWidth = 1;
            ctx.stroke();
          }

          const s = shots?.[r]?.[c] ?? 0;
          const cx = x + cell * 0.5, cy = y + cell * 0.5;
          if (s === 1) {
            ctx.strokeStyle = "rgba(148, 163, 184, 0.55)";
            ctx.lineWidth = 1.5;
            ctx.beginPath(); ctx.arc(cx, cy, cell * 0.20, 0, Math.PI * 2); ctx.stroke();
          } else if (s === 2) {
            ctx.fillStyle = "rgba(249, 115, 22, 0.72)";
            ctx.fillRect(x + 2, y + 2, cell - 4, cell - 4);
            ctx.strokeStyle = "#fef08a"; ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(x + 6, y + 6); ctx.lineTo(x + cell - 6, y + cell - 6);
            ctx.moveTo(x + cell - 6, y + 6); ctx.lineTo(x + 6, y + cell - 6);
            ctx.stroke();
          } else if (s === 3) {
            ctx.fillStyle = "rgba(244, 63, 94, 0.80)";
            ctx.fillRect(x + 1.5, y + 1.5, cell - 3, cell - 3);
            ctx.strokeStyle = "#fecdd3"; ctx.lineWidth = 1.8;
            ctx.strokeRect(x + 4, y + 4, cell - 8, cell - 8);
          }

          ctx.strokeStyle = "rgba(34, 211, 238, 0.10)";
          ctx.lineWidth = 0.8;
          ctx.strokeRect(x, y, cell, cell);
        }
      }
      ctx.restore();
    };

    drawRadar(startX, startY, "Fleet Alpha", bs.p0_ships, bs.p1_shots, bs.turn === "p0", "#22d3ee", bs.p0_remaining_ships ?? 0);
    drawRadar(startX + gridPx + gap, startY, "Fleet Beta", bs.p1_ships, bs.p0_shots, bs.turn === "p1", "#fb923c", bs.p1_remaining_ships ?? 0);

    if (bs.last_shot) {
      const { player, r, c, outcome } = bs.last_shot;
      const targetOx = player === "p0" ? startX + gridPx + gap : startX;
      ctx.save();
      ctx.strokeStyle = outcome === "miss" ? "#cbd5e1" : "#facc15";
      ctx.lineWidth = 3;
      ctx.strokeRect(targetOx + c * cell + 1, startY + r * cell + 1, cell - 2, cell - 2);
      ctx.restore();
    }
  }
}