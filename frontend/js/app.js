/**
 * MARL Studio controller: Main Menu Hub, Eco/Turbo/Live/Eval-Test modes & collapsible Studio.
 */
import { SandboxAPI } from "/static/js/api.js";
import { AnalyticsCharts } from "/static/js/charts.js";
import { Renderer2D } from "/static/js/renderer_2d.js";
import { Renderer3D } from "/static/js/renderer_3d.js";
import { UIPanels } from "/static/js/ui_panels.js";

const MODULE_META = {
  hide_and_seek: { icon: "🕵️", accent: "#22d3ee", cat: "3D Physik" },
  squid_game: { icon: "🦾", accent: "#10b981", cat: "Morphologie" },
  board_chess: { icon: "♟️", accent: "#8b5cf6", cat: "Denkspiel" },
  board_battleship: { icon: "🚢", accent: "#f59e0b", cat: "Partial-Obs" },
};

function esc(v) {
  return String(v ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function showToast(message, kind = "ok") {
  const container = document.getElementById("toast-container");
  if (!container) return;
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = message;
  container.appendChild(el);
  window.setTimeout(() => el.remove(), 3200);
}

class StudioApp {
  constructor() {
    this.api = new SandboxAPI();
    this.homeView = document.getElementById("home-view");
    this.studioView = document.getElementById("studio-view");
    this.studioBody = document.getElementById("studio-body");

    this.viewport3d = document.getElementById("viewport-3d");
    this.viewport2d = document.getElementById("viewport-2d");
    this.renderer3d = new Renderer3D(this.viewport3d, document.getElementById("viewport-fallback"));
    this.renderer2d = new Renderer2D(this.viewport2d);
    this.charts = new AnalyticsCharts();
    this.panels = new UIPanels(this.api, showToast);

    this.currentView = "home";
    this.currentMode = "paused";
    this.evalMode = false;
    this.currentEnv = "hide_and_seek";
    this.includeRays = true;
    this.activeTab = "analytics";
    this.dockOpen = true;

    this._bindHome();
    this._bindStudio();
    this._bindWS();
    this._bootstrap();
  }

  _showView(view) {
    this.currentView = view;
    this.homeView?.classList.toggle("hidden", view !== "home");
    this.studioView?.classList.toggle("hidden", view !== "studio");
    if (view === "studio") {
      window.setTimeout(() => {
        this.renderer3d.resize();
        this.renderer2d.redraw();
      }, 60);
      this._refreshActiveTab();
    } else {
      this.refreshOverview();
    }
  }

  _bindHome() {
    document.getElementById("btn-resume-studio")?.addEventListener("click", () => this._showView("studio"));
    document.getElementById("btn-refresh-overview")?.addEventListener("click", () => this.refreshOverview());

    document.querySelectorAll("#home-mode-pills .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => this._setMode(btn.dataset.mode));
    });
  }

  _bindStudio() {
    document.getElementById("btn-back-home")?.addEventListener("click", () => this._showView("home"));

    document.getElementById("studio-env-select")?.addEventListener("change", async (e) => {
      await this._launchModule(e.target.value, this.currentMode === "paused" ? "live_sync" : this.currentMode, false);
    });

    document.getElementById("btn-mode-live")?.addEventListener("click", () => this._setMode("live_sync"));
    document.getElementById("btn-mode-eco")?.addEventListener("click", () => this._setMode("eco_turbo"));
    document.getElementById("btn-mode-turbo")?.addEventListener("click", () => this._setMode("headless_turbo"));
    document.getElementById("btn-mode-pause")?.addEventListener("click", () => this._setMode("paused"));

    document.getElementById("btn-eval-mode")?.addEventListener("click", async () => {
      try {
        const next = !this.evalMode;
        const res = await this.api.setEvalMode(next);
        this._applyStatus(res.status);
        showToast(next ? "Test-Modus aktiv (Greedy, ohne Zufallsrauschen)" : "Trainings-Modus wieder aktiv", "ok");
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    document.getElementById("btn-step-once")?.addEventListener("click", () => {
      this.api.stepOnce(1).catch((err) => showToast(err.message, "err"));
    });

    const slider = document.getElementById("speed-slider");
    const speedLbl = document.getElementById("speed-label");
    slider?.addEventListener("input", () => {
      if (speedLbl) speedLbl.textContent = `${Number(slider.value).toFixed(1)}×`;
    });
    slider?.addEventListener("change", () => {
      this.api.setSpeed(Number(slider.value)).catch((err) => showToast(err.message, "err"));
    });

    document.getElementById("btn-toggle-rays")?.addEventListener("click", async () => {
      this.includeRays = !this.includeRays;
      document.getElementById("btn-toggle-rays")?.classList.toggle("active", this.includeRays);
      try { await this.api.setRays(this.includeRays); } catch (err) { showToast(err.message, "err"); }
    });

    document.getElementById("btn-reset-ep")?.addEventListener("click", async () => {
      try {
        const res = await this.api.resetEpisode();
        if (res.frame) this._applyFrame(res.frame);
        showToast("Neue Episode gestartet", "ok");
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    document.getElementById("btn-cam-reset")?.addEventListener("click", () => this.renderer3d.resetCamera());

    document.getElementById("btn-quick-save")?.addEventListener("click", async () => {
      try {
        const res = await this.api.saveCheckpoint("quick_save", "Manueller Save", false);
        showToast(`Gespeichert: ${res.checkpoint.checkpoint_id}`, "ok");
        if (this.activeTab === "checkpoints") this.panels.refreshCheckpoints();
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    document.getElementById("btn-toggle-dock")?.addEventListener("click", () => {
      this.dockOpen = !this.dockOpen;
      this.studioBody?.classList.toggle("dock-closed", !this.dockOpen);
      document.getElementById("btn-toggle-dock")?.classList.toggle("active", this.dockOpen);
      window.setTimeout(() => { this.renderer3d.resize(); this.renderer2d.redraw(); }, 60);
    });

    document.querySelectorAll("#tabs-bar .dock-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.tab;
        if (!tab) return;
        this.activeTab = tab;
        document.querySelectorAll("#tabs-bar .dock-tab").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
        this._refreshActiveTab();
      });
    });

    window.addEventListener("keydown", (e) => {
      const tag = document.activeElement?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;
      if (this.currentView !== "studio") return;
      if (e.code === "Space") {
        e.preventDefault();
        this._setMode(this.currentMode === "paused" ? "live_sync" : "paused");
      } else if (e.code === "ArrowRight") {
        this.api.stepOnce(1).catch(() => {});
      } else if (e.key === "r" || e.key === "R") {
        this.renderer3d.resetCamera();
      } else if (e.key === "Escape") {
        this._showView("home");
      }
    });
  }

  async _launchModule(envName, mode = "live_sync", evalMode = false) {
    try {
      if (envName !== this.currentEnv) {
        showToast(`Lade ${envName}…`, "ok");
        const res = await this.api.switchEnv(envName);
        this._applyStatus(res.status);
        this.panels.setActiveEnv(envName);
      }
      if (evalMode) {
        const r = await this.api.setEvalMode(true);
        this._applyStatus(r.status);
      } else {
        await this.api.setEvalMode(false);
        await this._setMode(mode);
      }
      this._showView("studio");
    } catch (err) {
      showToast(`Fehler beim Start: ${err.message}`, "err");
    }
  }

  async _setMode(mode) {
    try {
      const res = await this.api.setMode(mode);
      this._applyStatus(res.status);
    } catch (err) {
      showToast(err.message, "err");
    }
  }

  _bindWS() {
    this.api.on("connection", ({ online }) => {
      ["ws-dot", "ws-dot-home"].forEach((id) => {
        const d = document.getElementById(id);
        d?.classList.toggle("online", online);
        d?.classList.toggle("offline", !online);
      });
      ["ws-label", "ws-label-home"].forEach((id) => {
        const l = document.getElementById(id);
        if (l) l.textContent = online ? "Verbunden" : "Getrennt";
      });
    });

    // Only render heavy 3D/2D frames when Studio view is actually open (saves CPU/GPU!)
    this.api.on("frame", (frame) => {
      if (this.currentView === "studio") this._applyFrame(frame);
    });
    this.api.on("status", (status) => this._applyStatus(status));
    this.api.on("telemetry", (telemetry) => this._applyTelemetry(telemetry));
    this.api.connectWS();
  }

  async _bootstrap() {
    try {
      const [status, metrics] = await Promise.all([
        this.api.getStatus(),
        this.api.getLiveMetrics(),
      ]);
      this._applyStatus(status);
      this._applyTelemetry(metrics);
      this.panels.setActiveEnv(status.active_env);
      await this.refreshOverview();
    } catch (err) {
      showToast(`Backend nicht erreichbar: ${err.message}`, "err");
    }
    window.setInterval(() => {
      if (this.currentView === "home") this.refreshOverview();
      else if (this.activeTab === "leaderboard") this.panels.refreshLeaderboard();
    }, 4500);
  }

  async refreshOverview() {
    try {
      const ov = await this.api.getOverview();
      const grid = document.getElementById("home-modules-grid");
      if (grid) {
        grid.innerHTML = (ov.modules || []).map((m) => {
          const meta = MODULE_META[m.env_name] || { icon: "🤖", accent: "#22d3ee", cat: m.category };
          const maturity = Math.min(100, Math.round((Math.log10(Math.max(1, m.total_steps + 1)) / 5.0) * 100));
          const agentChips = (m.agents || []).map((a) =>
            `<span class="agent-chip">${esc(a.policy_group)} · Elo ${Math.round(a.elo_rating)} · G${a.generation}</span>`
          ).join("") || `<span class="agent-chip">Bereit zum ersten Training</span>`;

          return `
            <article class="module-card ${m.is_active ? "is-active" : ""}">
              <div class="mod-head">
                <div class="mod-title-wrap">
                  <div class="mod-icon" style="box-shadow: inset 0 0 18px ${meta.accent}22;">${meta.icon}</div>
                  <div>
                    <div class="mod-title">${esc(m.display_name)}</div>
                    <div class="mod-desc">${esc(m.description)}</div>
                  </div>
                </div>
              </div>
              <div class="tag-row">
                <span class="tag">${esc(meta.cat)}</span>
                <span class="tag">${m.checkpoints_count} Saves</span>
                ${m.is_active ? `<span class="tag active">● Geladen</span>` : ""}
              </div>
              <div class="mod-stats">
                <div class="stat-tile"><div class="stat-lbl">Schritte</div><div class="stat-num">${Number(m.total_steps).toLocaleString("de-DE")}</div></div>
                <div class="stat-tile"><div class="stat-lbl">Episoden</div><div class="stat-num">${Number(m.total_episodes).toLocaleString("de-DE")}</div></div>
                <div class="stat-tile"><div class="stat-lbl">Top Elo</div><div class="stat-num c-cyan">${Math.round(m.top_elo)}</div></div>
                <div class="stat-tile"><div class="stat-lbl">Ø Reward</div><div class="stat-num c-green">${Number(m.last_reward).toFixed(2)}</div></div>
              </div>
              <div class="mod-progress" title="Lern-Reifegrad: ${maturity}%">
                <div class="mod-progress-fill" style="width:${Math.max(3, maturity)}%;"></div>
              </div>
              <div class="mod-agents">${agentChips}</div>
              <div class="mod-actions">
                <button class="btn btn-primary btn-sm" data-launch="${esc(m.env_name)}" data-mode="live_sync">Live zusehen</button>
                <button class="btn btn-eco btn-sm" data-launch="${esc(m.env_name)}" data-mode="eco_turbo">Eco</button>
                <button class="btn btn-turbo btn-sm" data-launch="${esc(m.env_name)}" data-mode="headless_turbo">Turbo</button>
                <button class="btn btn-soft btn-sm" data-launch="${esc(m.env_name)}" data-eval="1">Testen</button>
              </div>
            </article>`;
        }).join("");

        grid.querySelectorAll("[data-launch]").forEach((btn) => {
          btn.addEventListener("click", () => {
            const isEval = btn.dataset.eval === "1";
            this._launchModule(btn.dataset.launch, btn.dataset.mode || "live_sync", isEval);
          });
        });
      }

      const lbBody = document.getElementById("home-leaderboard-body");
      if (lbBody) {
        const rows = ov.top_agents || [];
        lbBody.innerHTML = rows.length
          ? rows.map((a, i) => `
              <tr>
                <td class="mono">${i + 1}</td>
                <td><b>${esc(a.display_name)}</b></td>
                <td><span class="tag">${esc(a.env_name)}</span></td>
                <td class="mono c-cyan">${Math.round(a.elo_rating)}</td>
                <td class="mono">${(Number(a.win_rate) * 100).toFixed(1)}%</td>
                <td class="mono">${a.games_played}</td>
                <td class="mono c-green">${Number(a.avg_reward).toFixed(2)}</td>
                <td class="mono">G${a.generation}</td>
              </tr>`).join("")
          : `<tr><td colspan="8" class="empty-cell">Starte ein Training, um erste Elo-Wertungen zu sammeln.</td></tr>`;
      }
    } catch (err) {
      console.warn("[Overview]", err);
    }
  }

  async _refreshActiveTab() {
    if (this.activeTab === "leaderboard") await this.panels.refreshLeaderboard();
    else if (this.activeTab === "morphology") await this.panels.refreshMorphologies();
    else if (this.activeTab === "scenario") await this.panels.refreshScenario();
    else if (this.activeTab === "checkpoints") await this.panels.refreshCheckpoints();
  }

  _applyStatus(status) {
    if (!status) return;
    this.currentMode = status.mode;
    this.currentEnv = status.active_env;
    this.evalMode = Boolean(status.eval_mode);
    this.includeRays = Boolean(status.include_rays);

    const sel = document.getElementById("studio-env-select");
    if (sel && sel.value !== status.active_env) sel.value = status.active_env;

    document.querySelectorAll("#home-mode-pills .pill-btn").forEach((el) => {
      el.classList.toggle("active", el.dataset.mode === status.mode);
    });
    document.getElementById("btn-mode-live")?.classList.toggle("active", status.mode === "live_sync");
    document.getElementById("btn-mode-eco")?.classList.toggle("active", status.mode === "eco_turbo");
    document.getElementById("btn-mode-turbo")?.classList.toggle("active", status.mode === "headless_turbo");
    document.getElementById("btn-mode-pause")?.classList.toggle("active", status.mode === "paused");
    document.getElementById("btn-eval-mode")?.classList.toggle("active", this.evalMode);
    document.getElementById("btn-toggle-rays")?.classList.toggle("active", this.includeRays);

    const slider = document.getElementById("speed-slider");
    const speedLbl = document.getElementById("speed-label");
    if (slider && document.activeElement !== slider) slider.value = String(status.speed_multiplier ?? 1.0);
    if (speedLbl) speedLbl.textContent = `${Number(status.speed_multiplier ?? 1.0).toFixed(1)}×`;

    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    set("kpi-steps", Number(status.total_steps || 0).toLocaleString("de-DE"));
    set("kpi-episodes", Number(status.total_episodes || 0).toLocaleString("de-DE"));
    set("kpi-sps", Number(status.sps || 0).toFixed(0));
    set("kpi-eps", Number(status.eps || 0).toFixed(2));
    set("kpi-reward", Number(status.mean_reward || 0).toFixed(2));
    set("kpi-eplen", Number(status.mean_episode_length || 0).toFixed(0));
    set("kpi-hof", String(status.hof_count || 0));

    const modeBadge = document.getElementById("mode-indicator");
    if (modeBadge) {
      modeBadge.textContent = this.evalMode
        ? "TEST · GREEDY"
        : status.mode === "headless_turbo"
          ? "TURBO"
          : status.mode === "eco_turbo"
            ? "ECO SPAREN"
            : status.mode === "live_sync"
              ? "LIVE"
              : "RUHE";
    }
  }

  _applyTelemetry(telemetry) {
    if (!telemetry) return;
    if (this.currentView === "studio" && this.activeTab === "analytics") this.charts.update(telemetry);
    const sys = telemetry.system || {};
    const txt = `CPU ${Math.round(sys.cpu_percent ?? 0)}% · RAM ${Math.round(sys.ram_percent ?? 0)}%`;
    const homeSys = document.getElementById("home-sys-pill");
    if (homeSys) homeSys.textContent = txt;
    const stSys = document.getElementById("kpi-sys");
    if (stSys) stSys.textContent = `CPU ${Math.round(sys.cpu_percent ?? 0)}%`;
  }

  _applyFrame(frame) {
    if (!frame) return;
    // Coalesce burst WebSocket frames to at most one renderer + DOM update per paint
    this._pendingFrame = frame;
    if (this._frameRafId) return;
    this._frameRafId = window.requestAnimationFrame(() => {
      this._frameRafId = 0;
      const latest = this._pendingFrame;
      this._pendingFrame = null;
      if (latest) this._commitFrame(latest);
    });
  }

  _commitFrame(frame) {
    const isBoard = frame.category === "board_game";
    this.viewport3d.classList.toggle("hidden", isBoard);
    this.viewport2d.classList.toggle("hidden", !isBoard);
    if (isBoard) this.renderer2d.updateFrame(frame);
    else this.renderer3d.updateFrame(frame);

    const ph = document.getElementById("phase-badge");
    if (ph) ph.textContent = frame.phase || "RUN";
    const ep = document.getElementById("ep-step-badge");
    if (ep) ep.textContent = `Ep ${frame.episode} · ${frame.step}/${frame.max_steps}`;

    const strip = document.getElementById("agent-hud-strip");
    if (strip && Array.isArray(frame.agents_hud)) {
      const nextHud = frame.agents_hud.map((a) => {
        const cls = a.seen ? "seen" : a.status === "ELIMINATED" ? "elim" : a.status === "FINISHED" ? "finish" : "";
        const title = a.morphology || a.role || a.agent_id;
        const info = a.progress_pct !== undefined
          ? `${a.progress_pct}%`
          : a.ships_left !== undefined
            ? `${a.ships_left} Schiffe`
            : a.grabbing
              ? `Hält ${a.grabbing}`
              : a.seen
                ? "ENTDECKT"
                : a.active
                  ? "Am Zug"
                  : "Aktiv";
        return `<div class="hud-card ${cls}"><div class="hud-title">${esc(title)}</div><div class="hud-sub">R ${Number(a.reward ?? 0).toFixed(2)} · ${esc(info)}</div></div>`;
      }).join("");
      if (nextHud !== this._lastHudKey) { strip.innerHTML = nextHud; this._lastHudKey = nextHud; }
    }

    const logEl = document.getElementById("event-log");
    if (logEl && Array.isArray(frame.events)) {
      logEl.innerHTML = frame.events.slice(-4).map((ev) => `<div>› ${esc(ev)}</div>`).join("");
      logEl.scrollTop = logEl.scrollHeight;
    }
  }
}

window.addEventListener("DOMContentLoaded", () => {
  window.__marlStudio = new StudioApp();
});