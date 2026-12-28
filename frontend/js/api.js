/**
 * REST + WebSocket client with auto-reconnect and clean event dispatch.
 */
export class SandboxAPI {
  constructor() {
    this.ws = null;
    this.reconnectDelay = 500;
    this.maxDelay = 5000;
    this.pingTimer = null;
    this.manualClose = false;
    this.handlers = {
      frame: new Set(),
      status: new Set(),
      telemetry: new Set(),
      connection: new Set(),
    };
  }

  on(event, fn) {
    if (this.handlers[event]) this.handlers[event].add(fn);
    return () => this.handlers[event]?.delete(fn);
  }

  _emit(event, payload) {
    const set = this.handlers[event];
    if (!set) return;
    for (const fn of set) {
      try {
        fn(payload);
      } catch (err) {
        console.error(`[API] Handler error for ${event}:`, err);
      }
    }
  }

  async request(path, options = {}) {
    const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
    const resp = await fetch(path, { ...options, headers });
    let body = null;
    const text = await resp.text();
    try {
      body = text ? JSON.parse(text) : null;
    } catch {
      body = { detail: text };
    }
    if (!resp.ok) {
      const msg = body?.detail || body?.message || `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    return body;
  }

  getPlugins() { return this.request("/api/plugins"); }
  getOverview() { return this.request("/api/overview"); }
  setEvalMode(enabled) { return this.request("/api/control/eval_mode", { method: "POST", body: JSON.stringify({ enabled: Boolean(enabled) }) }); }
  getStatus() { return this.request("/api/status"); }
  getLiveMetrics() { return this.request("/api/metrics/live"); }
  getGlobalConfig() { return this.request("/api/config/global"); }
  getScenarioConfig(envName) { return this.request(`/api/config/scenario/${encodeURIComponent(envName)}`); }
  getLeaderboard(envName = "", sortBy = "elo_rating") {
    const q = new URLSearchParams({ sort_by: sortBy, limit: "100" });
    if (envName) q.set("env_name", envName);
    return this.request(`/api/leaderboard?${q.toString()}`);
  }
  getMatches(envName = "", limit = 20) {
    const q = new URLSearchParams({ limit: String(limit) });
    if (envName) q.set("env_name", envName);
    return this.request(`/api/matches?${q.toString()}`);
  }
  getHallOfFame() { return this.request("/api/hof"); }
  getCheckpoints(envName = "") {
    const q = new URLSearchParams({ limit: "80" });
    if (envName) q.set("env_name", envName);
    return this.request(`/api/checkpoints?${q.toString()}`);
  }
  getStorageStats() { return this.request("/api/storage/stats"); }
  getMorphologies() { return this.request("/api/morphologies"); }

  switchEnv(envName, numWorkers = null, autoResume = true) {
    const payload = { env_name: envName, auto_resume: autoResume };
    if (numWorkers !== null) payload.num_workers = numWorkers;
    return this.request("/api/env/switch", { method: "POST", body: JSON.stringify(payload) });
  }
  setMode(mode) { return this.request("/api/control/mode", { method: "POST", body: JSON.stringify({ mode }) }); }
  setSpeed(speedMultiplier) {
    return this.request("/api/control/speed", {
      method: "POST",
      body: JSON.stringify({ speed_multiplier: Number(speedMultiplier) }),
    });
  }
  stepOnce(count = 1) {
    return this.request("/api/control/step", { method: "POST", body: JSON.stringify({ count }) });
  }
  setRays(enabled) {
    return this.request("/api/control/rays", { method: "POST", body: JSON.stringify({ enabled: Boolean(enabled) }) });
  }
  resetEpisode() { return this.request("/api/control/reset_episode", { method: "POST" }); }
  patchScenario(patch, persist = false) {
    return this.request("/api/config/scenario", {
      method: "PATCH",
      body: JSON.stringify({ patch, persist }),
    });
  }
  saveCheckpoint(tag = "manual", notes = "", isPinned = false) {
    return this.request("/api/checkpoints/save", {
      method: "POST",
      body: JSON.stringify({ tag, notes, is_pinned: isPinned }),
    });
  }
  loadCheckpoint(checkpointId) {
    return this.request("/api/checkpoints/load", {
      method: "POST",
      body: JSON.stringify({ checkpoint_id: checkpointId }),
    });
  }
  pinCheckpoint(checkpointId, pinned) {
    return this.request("/api/checkpoints/pin", {
      method: "POST",
      body: JSON.stringify({ checkpoint_id: checkpointId, pinned }),
    });
  }
  deleteCheckpoint(checkpointId) {
    return this.request(`/api/checkpoints/${encodeURIComponent(checkpointId)}`, { method: "DELETE" });
  }
  applyMorphology(agentId, dna) {
    return this.request("/api/morphologies/apply", {
      method: "POST",
      body: JSON.stringify({ agent_id: agentId, dna }),
    });
  }
  randomMorphology(agentId) {
    return this.request("/api/morphologies/random", {
      method: "POST",
      body: JSON.stringify({ agent_id: agentId }),
    });
  }
  mutateMorphology(agentId, mutationRate = 0.3) {
    return this.request("/api/morphologies/mutate", {
      method: "POST",
      body: JSON.stringify({ agent_id: agentId, mutation_rate: mutationRate }),
    });
  }

  connectWS() {
    this.manualClose = false;
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${window.location.host}/ws/live`;

    try {
      this.ws = new WebSocket(url);
    } catch {
      this._scheduleReconnect();
      return;
    }

    this.ws.onopen = () => {
      this.reconnectDelay = 500;
      this._emit("connection", { online: true });
      this._startPing();
    };

    this.ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "frame") this._emit("frame", msg.data);
        else if (msg.type === "status") this._emit("status", msg.data);
        else if (msg.type === "telemetry") this._emit("telemetry", msg.data);
      } catch (err) {
        console.warn("[WS] Parse error:", err);
      }
    };

    this.ws.onclose = () => {
      this._stopPing();
      this._emit("connection", { online: false });
      if (!this.manualClose) this._scheduleReconnect();
    };

    this.ws.onerror = () => {
      try { this.ws?.close(); } catch { /* noop */ }
    };
  }

  sendWS(obj) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(obj));
    }
  }

  _startPing() {
    this._stopPing();
    this.pingTimer = window.setInterval(() => this.sendWS({ type: "ping" }), 15000);
  }

  _stopPing() {
    if (this.pingTimer) {
      window.clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
  }

  _scheduleReconnect() {
    window.setTimeout(() => {
      if (!this.manualClose) this.connectWS();
    }, this.reconnectDelay);
    this.reconnectDelay = Math.min(this.maxDelay, this.reconnectDelay * 1.6);
  }
}