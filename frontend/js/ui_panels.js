/**
 * Right-dock interactive panels: Leaderboard, Morphology Editor, Scenario Configurator & Checkpoints.
 */
function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function fmtDate(tsSec) {
  if (!tsSec) return "—";
  return new Date(tsSec * 1000).toLocaleString("de-DE", {
    day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit",
  });
}

function rgbaCss(c) {
  if (!Array.isArray(c) || c.length < 3) return "#22d3ee";
  return `rgb(${Math.round(c[0] * 255)}, ${Math.round(c[1] * 255)}, ${Math.round(c[2] * 255)})`;
}

const SCENARIO_FIELD_DEFS = {
  hide_and_seek: [
    { key: "arena_mode", label: "Arena-Modus", type: "select", options: ["procedural", "prefab"] },
    { key: "room_preset", label: "Prefab-Layout", type: "select", options: ["quad_rooms", "open_court", "maze_cross", "fortress"] },
    { key: "arena_size", label: "Arena-Größe (m)", type: "number", min: 8, max: 30, step: 1 },
    { key: "num_seekers", label: "Sucher (Seekers)", type: "number", min: 1, max: 6, step: 1 },
    { key: "num_hiders", label: "Verstecker (Hiders)", type: "number", min: 1, max: 6, step: 1 },
    { key: "num_boxes", label: "Bewegliche Kisten", type: "number", min: 0, max: 12, step: 1 },
    { key: "num_elongated_boxes", label: "Barrikaden-Balken", type: "number", min: 0, max: 6, step: 1 },
    { key: "num_ramps", label: "Rampen", type: "number", min: 0, max: 6, step: 1 },
    { key: "prep_phase_steps", label: "Vorbereitungs-Steps", type: "number", min: 0, max: 150, step: 5 },
    { key: "max_steps", label: "Max Steps / Episode", type: "number", min: 40, max: 1200, step: 10 },
    { key: "num_rays", label: "Raycast-Strahlen", type: "number", min: 8, max: 64, step: 2 },
    { key: "vision_fov_deg", label: "Sichtfeld (Grad)", type: "number", min: 45, max: 360, step: 15 },
    { key: "allow_grab", label: "Greifen erlauben", type: "bool" },
    { key: "allow_lock", label: "Verriegeln (Hider)", type: "bool" },
    { key: "randomize_on_reset", label: "Zufallslayout je Ep.", type: "bool" },
  ],
  squid_game: [
    { key: "challenge_mode", label: "Challenge", type: "select", options: ["red_light_green_light", "stepping_bridge", "shrinking_arena", "obstacle_sprint"] },
    { key: "num_agents", label: "Agenten-Anzahl", type: "number", min: 1, max: 8, step: 1 },
    { key: "arena_length", label: "Streckenlänge (m)", type: "number", min: 10, max: 60, step: 1 },
    { key: "arena_width", label: "Breite (m)", type: "number", min: 6, max: 24, step: 1 },
    { key: "bridge_segments", label: "Brücken-Reihen", type: "number", min: 4, max: 16, step: 1 },
    { key: "max_steps", label: "Max Steps / Episode", type: "number", min: 60, max: 1800, step: 20 },
    { key: "action_scale", label: "Drehmoment-Skala", type: "number", min: 0.2, max: 2.0, step: 0.1 },
    { key: "shrink_rate", label: "Shrink-Rate", type: "number", min: 0.001, max: 0.08, step: 0.002 },
    { key: "num_rays", label: "Raycast-Strahlen", type: "number", min: 6, max: 48, step: 2 },
    { key: "enable_morphology_evolution", label: "Morphologie-Evolution", type: "bool" },
  ],
  board_chess: [
    { key: "max_moves", label: "Max Halbzüge", type: "number", min: 20, max: 600, step: 10 },
    { key: "self_play_league_prob", label: "HoF-Gegner-Chance", type: "number", min: 0, max: 1, step: 0.05 },
    { key: "draw_penalty", label: "Remis-Penalty", type: "number", min: -1, max: 0.5, step: 0.05 },
  ],
  board_battleship: [
    { key: "board_size", label: "Feldgröße (N×N)", type: "number", min: 6, max: 12, step: 1 },
    { key: "max_moves", label: "Max Schüsse gesamt", type: "number", min: 20, max: 400, step: 10 },
    { key: "self_play_league_prob", label: "HoF-Gegner-Chance", type: "number", min: 0, max: 1, step: 0.05 },
  ],
};

export class UIPanels {
  constructor(api, toastFn) {
    this.api = api;
    this.toast = toastFn;
    this.activeEnv = "hide_and_seek";
    this.currentScenarioCfg = {};
    this.activeMorphs = {};
    this.selectedMorphAgent = null;

    this._bindEvents();
  }

  _bindEvents() {
    // Leaderboard controls
    document.getElementById("lb-filter-env")?.addEventListener("change", () => this.refreshLeaderboard());
    document.getElementById("lb-sort")?.addEventListener("change", () => this.refreshLeaderboard());
    document.getElementById("lb-refresh")?.addEventListener("click", () => this.refreshLeaderboard());

    // Morphology controls
    document.getElementById("morph-agent-select")?.addEventListener("change", (e) => {
      this.selectedMorphAgent = e.target.value;
      this._renderMorphEditor();
    });
    document.getElementById("morph-btn-random")?.addEventListener("click", async () => {
      if (!this.selectedMorphAgent) return;
      try {
        await this.api.randomMorphology(this.selectedMorphAgent);
        this.toast(`Zufalls-Körper für ${this.selectedMorphAgent} erzeugt`, "ok");
        await this.refreshMorphologies();
      } catch (err) {
        this.toast(err.message, "err");
      }
    });
    document.getElementById("morph-btn-mutate")?.addEventListener("click", async () => {
      if (!this.selectedMorphAgent) return;
      try {
        await this.api.mutateMorphology(this.selectedMorphAgent, 0.35);
        this.toast(`Morphologie ${this.selectedMorphAgent} mutiert`, "ok");
        await this.refreshMorphologies();
      } catch (err) {
        this.toast(err.message, "err");
      }
    });
    document.getElementById("morph-btn-apply")?.addEventListener("click", async () => {
      if (!this.selectedMorphAgent) return;
      const raw = document.getElementById("morph-dna-editor").value;
      try {
        const dna = JSON.parse(raw);
        await this.api.applyMorphology(this.selectedMorphAgent, dna);
        this.toast(`DNA für ${this.selectedMorphAgent} übernommen`, "ok");
        await this.refreshMorphologies();
      } catch (err) {
        this.toast(`DNA-Fehler: ${err.message}`, "err");
      }
    });

    // Scenario controls
    document.getElementById("scenario-btn-apply")?.addEventListener("click", () => this._submitScenario(false));
    document.getElementById("scenario-btn-save")?.addEventListener("click", () => this._submitScenario(true));

    // Checkpoints
    document.getElementById("ckpt-btn-save")?.addEventListener("click", async () => {
      const tag = document.getElementById("ckpt-tag").value.trim() || "manual";
      const notes = document.getElementById("ckpt-notes").value.trim();
      const pinned = document.getElementById("ckpt-pin-new").checked;
      try {
        const res = await this.api.saveCheckpoint(tag, notes, pinned);
        this.toast(`Checkpoint gespeichert: ${res.checkpoint.checkpoint_id}`, "ok");
        document.getElementById("ckpt-tag").value = "";
        document.getElementById("ckpt-notes").value = "";
        await this.refreshCheckpoints();
      } catch (err) {
        this.toast(err.message, "err");
      }
    });
  }

  setActiveEnv(envName) {
    this.activeEnv = envName;
  }

  async refreshLeaderboard() {
    const filterEnv = document.getElementById("lb-filter-env")?.value || "";
    const sortBy = document.getElementById("lb-sort")?.value || "elo_rating";
    try {
      const [lb, hof, matches] = await Promise.all([
        this.api.getLeaderboard(filterEnv, sortBy),
        this.api.getHallOfFame(),
        this.api.getMatches(filterEnv, 14),
      ]);

      const tbody = document.getElementById("lb-body");
      if (tbody) {
        if (!lb.agents.length) {
          tbody.innerHTML = `<tr><td colspan="6" style="color:#64748b;text-align:center;">Noch keine Agenten bewertet</td></tr>`;
        } else {
          tbody.innerHTML = lb.agents
            .map((a, idx) => `
              <tr>
                <td>${idx + 1}</td>
                <td title="${esc(a.agent_key)}">${esc(a.display_name)}<br><span style="color:#64748b;font-size:10px">${esc(a.env_name)}</span></td>
                <td class="accent-cyan">${Number(a.elo_rating).toFixed(0)}</td>
                <td>${(Number(a.win_rate) * 100).toFixed(1)}%</td>
                <td>${a.games_played}</td>
                <td>G${a.generation}</td>
              </tr>`)
            .join("");
        }
      }

      const hofBox = document.getElementById("hof-body");
      if (hofBox) {
        const snaps = hof.snapshots || [];
        hofBox.innerHTML = snaps.length
          ? snaps.slice(0, 8).map((s) => `
              <div class="list-card">
                <div class="list-card-row">
                  <span class="card-title">${esc(s.policy_group)} · G${s.generation}</span>
                  <span class="accent-purple mono-sm">Elo ${s.elo_rating}</span>
                </div>
                <div class="card-meta">Ep ${s.episode} · Steps ${s.step}</div>
              </div>`).join("")
          : `<div class="card-meta">Noch keine Hall-of-Fame-Snapshots erstellt.</div>`;
      }

      const matchBox = document.getElementById("matches-body");
      if (matchBox) {
        const list = matches.matches || [];
        matchBox.innerHTML = list.length
          ? list.slice(0, 10).map((m) => `
              <div class="list-card">
                <div class="list-card-row">
                  <span class="card-title">Ep ${m.episode} · ${esc(m.env_name)}</span>
                  <span class="accent-green mono-sm">Winner: ${esc(m.winner || "draw")}</span>
                </div>
                <div class="card-meta">${m.duration_steps} steps</div>
              </div>`).join("")
          : `<div class="card-meta">Noch keine abgeschlossenen Matches.</div>`;
      }
    } catch (err) {
      this.toast(`Leaderboard-Fehler: ${err.message}`, "err");
    }
  }

  async refreshMorphologies() {
    try {
      const data = await this.api.getMorphologies();
      this.activeMorphs = data.active || {};
      const sel = document.getElementById("morph-agent-select");
      const cards = document.getElementById("morph-cards");
      const presetsBox = document.getElementById("morph-presets");
      const ids = Object.keys(this.activeMorphs);

      if (!ids.length) {
        if (sel) sel.innerHTML = `<option value="">(Nur Squid-Game-Modus)</option>`;
        if (cards) cards.innerHTML = `<div class="card-meta" style="grid-column:1/-1;">Wechsle oben auf <b>Squid Morphologie</b>, um individuelle Körperstrukturen zu bauen oder zu mutieren.</div>`;
        this.selectedMorphAgent = null;
        return;
      }

      if (!this.selectedMorphAgent || !this.activeMorphs[this.selectedMorphAgent]) {
        this.selectedMorphAgent = ids[0];
      }
      if (sel) {
        sel.innerHTML = ids
          .map((id) => `<option value="${esc(id)}" ${id === this.selectedMorphAgent ? "selected" : ""}>${esc(id)} · ${esc(this.activeMorphs[id].name)}</option>`)
          .join("");
      }
      if (cards) {
        cards.innerHTML = ids
          .map((id) => {
            const dna = this.activeMorphs[id];
            const limbsCount = (dna.limbs || []).length;
            return `
              <div class="morph-chip ${id === this.selectedMorphAgent ? "selected" : ""}" data-aid="${esc(id)}">
                <div class="card-title"><span class="color-dot" style="background:${rgbaCss(dna.color)}"></span>${esc(dna.name)}</div>
                <div class="card-meta">${esc(id)} · ${limbsCount} Seg. · ${dna.symmetry ? "Sym" : "Asym"}</div>
              </div>`;
          })
          .join("");
        cards.querySelectorAll(".morph-chip").forEach((el) => {
          el.addEventListener("click", () => {
            this.selectedMorphAgent = el.dataset.aid;
            if (sel) sel.value = this.selectedMorphAgent;
            this._renderMorphEditor();
            this.refreshMorphologies();
          });
        });
      }
      this._renderMorphEditor();

      if (presetsBox) {
        const presets = data.presets || [];
        presetsBox.innerHTML = presets.length
          ? presets.map((p) => `
              <div class="list-card">
                <div class="list-card-row">
                  <span class="card-title">${esc(p.name)}</span>
                  <button class="mini-btn" data-preset="${esc(p.preset_id)}">Laden</button>
                </div>
                <div class="card-meta">${esc(p.preset_id)}</div>
              </div>`).join("")
          : `<div class="card-meta">Noch keine benutzerdefinierten Presets gespeichert.</div>`;

        presetsBox.querySelectorAll("[data-preset]").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const match = (data.presets || []).find((x) => x.preset_id === btn.dataset.preset);
            if (!match || !this.selectedMorphAgent) return;
            try {
              await this.api.applyMorphology(this.selectedMorphAgent, match.dna);
              this.toast(`Preset '${match.name}' angewendet`, "ok");
              await this.refreshMorphologies();
            } catch (err) {
              this.toast(err.message, "err");
            }
          });
        });
      }
    } catch (err) {
      this.toast(`Morphologie-Fehler: ${err.message}`, "err");
    }
  }

  _renderMorphEditor() {
    const editor = document.getElementById("morph-dna-editor");
    if (!editor) return;
    if (this.selectedMorphAgent && this.activeMorphs[this.selectedMorphAgent]) {
      editor.value = JSON.stringify(this.activeMorphs[this.selectedMorphAgent], null, 2);
    }
  }

  async refreshScenario() {
    try {
      const resp = await this.api.getScenarioConfig(this.activeEnv);
      this.currentScenarioCfg = resp.config || {};
      this._renderScenarioForm();
    } catch (err) {
      this.toast(`Szenario-Fehler: ${err.message}`, "err");
    }
  }

  _renderScenarioForm() {
    const form = document.getElementById("scenario-form");
    if (!form) return;
    const defs = SCENARIO_FIELD_DEFS[this.activeEnv] || [];
    const cfg = this.currentScenarioCfg;

    const html = [];
    for (const f of defs) {
      const val = cfg[f.key];
      if (f.type === "select") {
        html.push(`
          <div class="form-group">
            <label>${esc(f.label)}</label>
            <select class="input-ctrl" data-sc-key="${esc(f.key)}" data-sc-type="str">
              ${f.options.map((o) => `<option value="${esc(o)}" ${o === val ? "selected" : ""}>${esc(o)}</option>`).join("")}
            </select>
          </div>`);
      } else if (f.type === "bool") {
        html.push(`
          <div class="form-group">
            <label>${esc(f.label)}</label>
            <input type="checkbox" data-sc-key="${esc(f.key)}" data-sc-type="bool" ${val ? "checked" : ""} />
          </div>`);
      } else {
        html.push(`
          <div class="form-group">
            <label>${esc(f.label)}</label>
            <input class="input-ctrl" type="number" min="${f.min}" max="${f.max}" step="${f.step}"
              value="${esc(val ?? "")}" data-sc-key="${esc(f.key)}" data-sc-type="num" />
          </div>`);
      }
    }

    // Dynamic Reward Weights section
    const rewards = cfg.rewards || {};
    const rewKeys = Object.keys(rewards);
    if (rewKeys.length) {
      html.push(`<h4 class="sub-heading">Reward-Gewichtungen (Rein Zielbasiert)</h4>`);
      for (const rk of rewKeys) {
        html.push(`
          <div class="form-group">
            <label>${esc(rk)}</label>
            <input class="input-ctrl" type="number" step="0.01"
              value="${esc(rewards[rk])}" data-rew-key="${esc(rk)}" />
          </div>`);
      }
    }

    form.innerHTML = html.join("");
  }

  async _submitScenario(persist) {
    const form = document.getElementById("scenario-form");
    if (!form) return;
    const patch = {};
    form.querySelectorAll("[data-sc-key]").forEach((el) => {
      const k = el.dataset.scKey;
      const t = el.dataset.scType;
      if (t === "bool") patch[k] = Boolean(el.checked);
      else if (t === "num") patch[k] = Number(el.value);
      else patch[k] = el.value;
    });

    const rewardsPatch = {};
    form.querySelectorAll("[data-rew-key]").forEach((el) => {
      rewardsPatch[el.dataset.rewKey] = Number(el.value);
    });
    if (Object.keys(rewardsPatch).length) {
      patch.rewards = rewardsPatch;
    }

    try {
      await this.api.patchScenario(patch, persist);
      this.toast(persist ? "Szenario übernommen & gespeichert" : "Szenario live übernommen", "ok");
      await this.refreshScenario();
    } catch (err) {
      this.toast(`Szenario-Fehler: ${err.message}`, "err");
    }
  }

  async refreshCheckpoints() {
    try {
      const [ckpts, storage] = await Promise.all([
        this.api.getCheckpoints(""),
        this.api.getStorageStats(),
      ]);

      const banner = document.getElementById("storage-stats");
      if (banner) {
        banner.textContent = `DB: ${storage.db_size_mb} MB · Checkpoints: ${storage.row_counts?.checkpoints ?? 0} · Metriken: ${storage.row_counts?.metrics ?? 0} · Matches: ${storage.row_counts?.matches ?? 0}`;
      }

      const list = document.getElementById("ckpt-body");
      if (!list) return;
      const items = ckpts.checkpoints || [];
      if (!items.length) {
        list.innerHTML = `<div class="card-meta">Noch keine Checkpoints vorhanden.</div>`;
        return;
      }

      list.innerHTML = items
        .map((c) => `
          <div class="list-card">
            <div class="list-card-row">
              <span class="card-title">${c.is_pinned ? "📌 " : ""}${esc(c.tag)} <span class="mono-sm">(${esc(c.env_name)})</span></span>
              <span class="mono-sm">${c.size_mb} MB</span>
            </div>
            <div class="card-meta">Steps ${c.total_steps} · Ep ${c.total_episodes} · ØR ${Number(c.mean_reward).toFixed(2)} · ${fmtDate(c.created_at)}</div>
            ${c.notes ? `<div class="card-meta">${esc(c.notes)}</div>` : ""}
            <div class="panel-toolbar end">
              <button class="mini-btn accent" data-ckpt-load="${esc(c.checkpoint_id)}">Laden</button>
              <button class="mini-btn" data-ckpt-pin="${esc(c.checkpoint_id)}" data-pinned="${c.is_pinned ? "1" : "0"}">${c.is_pinned ? "Lösen" : "Pin"}</button>
              <button class="mini-btn danger" data-ckpt-del="${esc(c.checkpoint_id)}">Löschen</button>
            </div>
          </div>`)
        .join("");

      list.querySelectorAll("[data-ckpt-load]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            const res = await this.api.loadCheckpoint(btn.dataset.ckptLoad);
            this.toast(`Checkpoint geladen (Step ${res.result.total_steps})`, "ok");
            await this.refreshCheckpoints();
          } catch (err) {
            this.toast(err.message, "err");
          }
        });
      });

      list.querySelectorAll("[data-ckpt-pin]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const nextPin = btn.dataset.pinned !== "1";
          try {
            await this.api.pinCheckpoint(btn.dataset.ckptPin, nextPin);
            await this.refreshCheckpoints();
          } catch (err) {
            this.toast(err.message, "err");
          }
        });
      });

      list.querySelectorAll("[data-ckpt-del]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            await this.api.deleteCheckpoint(btn.dataset.ckptDel);
            this.toast("Checkpoint gelöscht", "ok");
            await this.refreshCheckpoints();
          } catch (err) {
            this.toast(err.message, "err");
          }
        });
      });
    } catch (err) {
      this.toast(`Checkpoint-Fehler: ${err.message}`, "err");
    }
  }
}