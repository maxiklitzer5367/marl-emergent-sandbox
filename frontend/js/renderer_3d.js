/**
 * Lag-free Three.js PBR renderer:
 *  - Zero per-frame geometry/material allocations (cached wedge ramps, pooled beams, fixed ray VBO)
 *  - Smooth 60 FPS lerp/slerp interpolation across 15–24 Hz backend snapshots
 *  - Stylized robot agents, Seeker FoV cones, procedural textures & lock cages
 */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const MAX_RAYS = 512;
const MAX_BEAMS = 24;

function _rgbaToColor(rgba, out = new THREE.Color()) {
  out.setRGB(rgba[0] ?? 0.7, rgba[1] ?? 0.7, rgba[2] ?? 0.7);
  return out;
}

function _makeFloorTexture() {
  const c = document.createElement("canvas");
  c.width = 512; c.height = 512;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#121a28";
  ctx.fillRect(0, 0, 512, 512);
  ctx.fillStyle = "#182235";
  ctx.fillRect(0, 0, 256, 256);
  ctx.fillRect(256, 256, 256, 256);
  ctx.strokeStyle = "rgba(56, 189, 248, 0.08)";
  ctx.lineWidth = 3;
  ctx.strokeRect(1.5, 1.5, 253, 253);
  ctx.strokeRect(257.5, 257.5, 253, 253);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(12, 12);
  tex.anisotropy = 4;
  return tex;
}

function _makeCrateTexture() {
  const c = document.createElement("canvas");
  c.width = 256; c.height = 256;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#e6a83a";
  ctx.fillRect(0, 0, 256, 256);
  ctx.fillStyle = "rgba(0,0,0,0.08)";
  for (let y = 32; y < 224; y += 32) ctx.fillRect(24, y, 208, 4);
  ctx.strokeStyle = "#8a5a14";
  ctx.lineWidth = 18;
  ctx.beginPath(); ctx.moveTo(26, 26); ctx.lineTo(230, 230); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(230, 26); ctx.lineTo(26, 230); ctx.stroke();
  ctx.lineWidth = 28;
  ctx.strokeRect(14, 14, 228, 228);
  ctx.strokeStyle = "#f8d47b";
  ctx.lineWidth = 3;
  ctx.strokeRect(28, 28, 200, 200);
  const tex = new THREE.CanvasTexture(c);
  tex.anisotropy = 4;
  return tex;
}

function _makeBarricadeTexture() {
  const c = document.createElement("canvas");
  c.width = 512; c.height = 192;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#7b4ad4";
  ctx.fillRect(0, 0, 512, 192);
  ctx.fillStyle = "rgba(255,255,255,0.08)";
  for (let x = -120; x < 640; x += 64) {
    ctx.beginPath();
    ctx.moveTo(x, 0); ctx.lineTo(x + 28, 0);
    ctx.lineTo(x + 90, 192); ctx.lineTo(x + 62, 192);
    ctx.closePath(); ctx.fill();
  }
  ctx.fillStyle = "#3b216b";
  ctx.fillRect(0, 0, 512, 22);
  ctx.fillRect(0, 170, 512, 22);
  ctx.fillStyle = "#c4b5fd";
  ctx.fillRect(14, 92, 484, 6);
  const tex = new THREE.CanvasTexture(c);
  tex.anisotropy = 4;
  return tex;
}

function _makeRampTexture() {
  const c = document.createElement("canvas");
  c.width = 256; c.height = 256;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#0e8a7d";
  ctx.fillRect(0, 0, 256, 256);
  ctx.strokeStyle = "rgba(153, 246, 228, 0.45)";
  ctx.lineWidth = 10;
  for (let x = 24; x < 260; x += 48) {
    ctx.beginPath();
    ctx.moveTo(x - 16, 28); ctx.lineTo(x + 18, 128); ctx.lineTo(x - 16, 228);
    ctx.stroke();
  }
  ctx.strokeStyle = "#064e49";
  ctx.lineWidth = 16;
  ctx.strokeRect(8, 8, 240, 240);
  const tex = new THREE.CanvasTexture(c);
  tex.anisotropy = 4;
  return tex;
}

function _buildGeometry(type, size) {
  const sx = Math.max(0.01, size[0] ?? 0.5);
  const sy = Math.max(0.01, size[1] ?? 0.5);
  const sz = Math.max(0.01, size[2] ?? 0.5);
  switch (type) {
    case "plane": return new THREE.PlaneGeometry(sx * 2, sy * 2);
    case "box": return new THREE.BoxGeometry(sx * 2, sy * 2, sz * 2);
    case "sphere": return new THREE.SphereGeometry(sx, 20, 14);
    case "capsule": {
      const g = new THREE.CapsuleGeometry(sx, Math.max(0.002, sy * 2), 6, 14);
      g.rotateX(Math.PI / 2);
      return g;
    }
    case "cylinder": {
      const g = new THREE.CylinderGeometry(sx, sx, Math.max(0.002, sy * 2), 18);
      g.rotateX(Math.PI / 2);
      return g;
    }
    default: return new THREE.BoxGeometry(sx * 2, sy * 2, sz * 2);
  }
}

function _buildStylizedAgent(teamId) {
  const isSeeker = teamId === "seekers";
  const group = new THREE.Group();
  const baseHex = isSeeker ? "#ef4444" : "#0ea5e9";
  const trimHex = isSeeker ? "#7f1d1d" : "#0c4a6e";
  const glowHex = isSeeker ? "#fda4af" : "#7dd3fc";

  const bodyMat = new THREE.MeshStandardMaterial({ color: baseHex, roughness: 0.30, metalness: 0.25 });
  const darkMat = new THREE.MeshStandardMaterial({ color: "#0f172a", roughness: 0.18, metalness: 0.72 });
  const trimMat = new THREE.MeshStandardMaterial({ color: trimHex, roughness: 0.45, metalness: 0.45 });
  const eyeMat = new THREE.MeshBasicMaterial({ color: glowHex });

  const ringMat = new THREE.MeshBasicMaterial({
    color: baseHex, side: THREE.DoubleSide, transparent: true, opacity: 0.52,
  });
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.46, 0.55, 24), ringMat);
  ring.position.z = -0.49;
  group.add(ring);

  const feet = new THREE.Mesh(new THREE.CylinderGeometry(0.36, 0.40, 0.16, 16), trimMat);
  feet.rotation.x = Math.PI / 2; feet.position.z = -0.38; feet.castShadow = true;
  group.add(feet);

  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.35, 0.34, 8, 16), bodyMat);
  torso.rotation.x = Math.PI / 2; torso.position.z = -0.02; torso.castShadow = true;
  group.add(torso);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.30, 18, 14), bodyMat);
  head.position.z = 0.34; head.castShadow = true;
  group.add(head);

  const visor = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.44, 0.18), darkMat);
  visor.position.set(0.24, 0, 0.34);
  group.add(visor);

  const eyeStrip = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.32, 0.055), eyeMat);
  eyeStrip.position.set(0.33, 0, 0.35);
  group.add(eyeStrip);

  for (const s of [-1, 1]) {
    const pod = new THREE.Mesh(new THREE.CapsuleGeometry(0.11, 0.18, 4, 10), trimMat);
    pod.rotation.x = Math.PI / 2; pod.position.set(0.02, s * 0.39, 0.02); pod.castShadow = true;
    group.add(pod);
  }

  const pack = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.34, 0.38), trimMat);
  pack.position.set(-0.34, 0, 0.05); pack.castShadow = true;
  group.add(pack);
  const core = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.16, 0.22), eyeMat);
  core.position.set(-0.46, 0, 0.05);
  group.add(core);

  const stalk = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 0.24, 6), trimMat);
  stalk.rotation.x = Math.PI / 2; stalk.position.set(-0.08, 0, 0.72);
  group.add(stalk);
  const tip = new THREE.Mesh(new THREE.SphereGeometry(0.06, 10, 8), eyeMat);
  tip.position.set(-0.08, 0, 0.86);
  group.add(tip);

  let fovCone = null;
  if (isSeeker) {
    const coneGeo = new THREE.CircleGeometry(6.5, 22, -Math.PI * 0.375, Math.PI * 0.75);
    fovCone = new THREE.Mesh(
      coneGeo,
      new THREE.MeshBasicMaterial({
        color: "#f43f5e", transparent: true, opacity: 0.10, side: THREE.DoubleSide, depthWrite: false,
      })
    );
    fovCone.position.z = -0.47;
    group.add(fovCone);
  }

  return {
    group, bodyMat, eyeMat, ringMat, fovCone,
    targetPos: new THREE.Vector3(),
    targetQuat: new THREE.Quaternion(),
    initialized: false,
  };
}

function _buildCachedWedgeRamp(hl, hw, run, rise, deckTex) {
  const slopeLen = Math.hypot(run, rise);
  const slopeAngle = Math.atan2(rise, run);
  const grp = new THREE.Group();

  const wedgeMat = new THREE.MeshStandardMaterial({
    color: "#0f766e", roughness: 0.42, metalness: 0.24,
  });
  const shape = new THREE.Shape();
  shape.moveTo(0, 0);
  shape.lineTo(run, 0);
  shape.lineTo(run, rise);
  shape.closePath();

  const wedgeGeo = new THREE.ExtrudeGeometry(shape, { depth: hw * 2.0, bevelEnabled: false });
  wedgeGeo.translate(0, 0, -hw);
  wedgeGeo.rotateX(Math.PI / 2);

  const wedgeMesh = new THREE.Mesh(wedgeGeo, wedgeMat);
  wedgeMesh.castShadow = true;
  wedgeMesh.receiveShadow = true;
  grp.add(wedgeMesh);

  const topMat = new THREE.MeshStandardMaterial({ map: deckTex, roughness: 0.52, metalness: 0.15 });
  const topMesh = new THREE.Mesh(new THREE.BoxGeometry(slopeLen, hw * 2.02, 0.05), topMat);
  topMesh.position.set(run * 0.5, 0, rise * 0.5 + 0.015);
  topMesh.rotation.y = -slopeAngle;
  topMesh.receiveShadow = true;
  grp.add(topMesh);

  const railGeo = new THREE.BoxGeometry(slopeLen, 0.04, 0.055);
  const railMat = new THREE.MeshBasicMaterial({ color: "#5eead4" });
  for (const s of [-1, 1]) {
    const rail = new THREE.Mesh(railGeo, railMat);
    rail.position.set(run * 0.5, s * (hw + 0.015), rise * 0.5 + 0.02);
    rail.rotation.y = -slopeAngle;
    grp.add(rail);
  }

  return {
    grp, wedgeMat, topMat, railMat,
    targetPos: new THREE.Vector3(),
    targetYaw: 0,
    initialized: false,
  };
}

function _disposeObjectTree(root) {
  const seenGeo = new Set();
  const seenMat = new Set();
  root.traverse((obj) => {
    if (obj.geometry && !seenGeo.has(obj.geometry)) {
      seenGeo.add(obj.geometry);
      obj.geometry.dispose();
    }
    if (obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of mats) {
        if (m && !seenMat.has(m)) {
          seenMat.add(m);
          m.dispose();
        }
      }
    }
  });
}

export class Renderer3D {
  constructor(containerEl, fallbackEl) {
    this.container = containerEl;
    this.fallback = fallbackEl;
    this.ready = false;
    this.meshMap = new Map();
    this.agentMap = new Map();
    this.rampMap = new Map();
    this.lockCageMap = new Map();
    this.beamPool = [];
    this.activeEnvName = null;
    this.lastCameraHint = null;
    this._lastAnimMs = performance.now();

    // Scratch math objects (zero allocations in frame loop)
    this._tmpVecA = new THREE.Vector3();
    this._tmpVecB = new THREE.Vector3();
    this._tmpDir = new THREE.Vector3();
    this._tmpQuat = new THREE.Quaternion();
    this._upY = new THREE.Vector3(0, 1, 0);

    this._init();
  }

  _init() {
    try {
      const w = Math.max(120, this.container.clientWidth || 900);
      const h = Math.max(120, this.container.clientHeight || 560);

      this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
      this.renderer.setSize(w, h);
      this.renderer.shadowMap.enabled = true;
      this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 1.12;
      this.container.appendChild(this.renderer.domElement);

      this.scene = new THREE.Scene();
      this.scene.background = new THREE.Color("#080d19");
      this.scene.fog = new THREE.FogExp2("#080d19", 0.012);

      this.camera = new THREE.PerspectiveCamera(46, w / h, 0.1, 180);
      this.camera.position.set(0, 12, 16);

      this.controls = new OrbitControls(this.camera, this.renderer.domElement);
      this.controls.enableDamping = true;
      this.controls.dampingFactor = 0.07;
      this.controls.maxPolarAngle = Math.PI * 0.48;
      this.controls.minDistance = 3;
      this.controls.maxDistance = 68;

      this.scene.add(new THREE.HemisphereLight("#dbeafe", "#0f172a", 0.85));
      const key = new THREE.DirectionalLight("#fff7ed", 1.38);
      key.position.set(14, 24, 15);
      key.castShadow = true;
      key.shadow.mapSize.set(1024, 1024);
      key.shadow.camera.near = 2; key.shadow.camera.far = 70;
      const d = 22;
      key.shadow.camera.left = -d; key.shadow.camera.right = d;
      key.shadow.camera.top = d; key.shadow.camera.bottom = -d;
      key.shadow.bias = -0.0005;
      this.scene.add(key);

      const rim = new THREE.DirectionalLight("#38bdf8", 0.58);
      rim.position.set(-16, 12, -16);
      this.scene.add(rim);

      this.worldRoot = new THREE.Group();
      this.worldRoot.rotation.x = -Math.PI / 2;
      this.scene.add(this.worldRoot);

      this.floorTex = _makeFloorTexture();
      this.crateTex = _makeCrateTexture();
      this.barricadeTex = _makeBarricadeTexture();
      this.rampTex = _makeRampTexture();

      // Pre-allocated reusable ray BufferGeometry (zero GC churn!)
      this._rayPosArr = new Float32Array(MAX_RAYS * 6);
      this._rayColArr = new Float32Array(MAX_RAYS * 6);
      const rayGeo = new THREE.BufferGeometry();
      this._rayPosAttr = new THREE.BufferAttribute(this._rayPosArr, 3);
      this._rayColAttr = new THREE.BufferAttribute(this._rayColArr, 3);
      rayGeo.setAttribute("position", this._rayPosAttr);
      rayGeo.setAttribute("color", this._rayColAttr);
      rayGeo.setDrawRange(0, 0);
      this.rayLines = new THREE.LineSegments(
        rayGeo,
        new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.45, depthWrite: false })
      );
      this.rayLines.frustumCulled = false;
      this.worldRoot.add(this.rayLines);

      // Pre-allocated reusable cylinder beam pool for grab tethers & LoS lasers
      const unitCyl = new THREE.CylinderGeometry(0.038, 0.038, 1.0, 8);
      for (let i = 0; i < MAX_BEAMS; i++) {
        const mesh = new THREE.Mesh(
          unitCyl,
          new THREE.MeshBasicMaterial({ color: "#22d3ee", transparent: true, opacity: 0.85 })
        );
        mesh.visible = false;
        this.worldRoot.add(mesh);
        this.beamPool.push(mesh);
      }

      this._resizeObserver = new ResizeObserver(() => this.resize());
      this._resizeObserver.observe(this.container);
      this.ready = true;
      this._animate();
    } catch (err) {
      console.error("[Renderer3D] WebGL error:", err);
      this.ready = false;
      if (this.fallback) {
        this.fallback.classList.remove("hidden");
        this.fallback.textContent = "WebGL konnte nicht gestartet werden.";
      }
    }
  }

  _animate() {
    this._rafId = window.requestAnimationFrame(() => this._animate());
    if (!this.ready) return;
    // Skip GPU/CPU render work when tab is backgrounded or 3D viewport is hidden (e.g. Home / 2D board games)
    if (document.hidden || this.container.classList.contains("hidden") || this.container.clientWidth === 0) {
      this._lastAnimMs = performance.now();
      return;
    }

    const now = performance.now();
    const dt = Math.min(0.05, Math.max(0.001, (now - this._lastAnimMs) / 1000));
    this._lastAnimMs = now;
    const alpha = Math.min(1.0, dt * 16.0);

    // Smoothly interpolate all dynamic entities (makes 15–20 Hz server frames look 60 FPS!)
    for (const e of this.meshMap.values()) {
      if (!e.isDynamic) continue;
      if (e.mesh.position.distanceToSquared(e.targetPos) > 6.25) {
        e.mesh.position.copy(e.targetPos);
        e.mesh.quaternion.copy(e.targetQuat);
      } else {
        e.mesh.position.lerp(e.targetPos, alpha);
        e.mesh.quaternion.slerp(e.targetQuat, alpha);
      }
    }
    for (const a of this.agentMap.values()) {
      if (a.group.position.distanceToSquared(a.targetPos) > 6.25) {
        a.group.position.copy(a.targetPos);
        a.group.quaternion.copy(a.targetQuat);
      } else {
        a.group.position.lerp(a.targetPos, alpha);
        a.group.quaternion.slerp(a.targetQuat, alpha);
      }
    }
    for (const r of this.rampMap.values()) {
      if (r.grp.position.distanceToSquared(r.targetPos) > 6.25) {
        r.grp.position.copy(r.targetPos);
        r.grp.rotation.z = r.targetYaw;
      } else {
        r.grp.position.lerp(r.targetPos, alpha);
        let diff = r.targetYaw - r.grp.rotation.z;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        r.grp.rotation.z += diff * alpha;
      }
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  resize() {
    if (!this.ready) return;
    const w = Math.max(120, this.container.clientWidth);
    const h = Math.max(120, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  resetCamera(hint = null) {
    const h = hint || this.lastCameraHint;
    if (h && Array.isArray(h.position) && Array.isArray(h.target)) {
      const [px, py, pz] = h.position;
      const [tx, ty, tz] = h.target;
      this.camera.position.set(px, pz, -py);
      this.controls.target.set(tx, tz, -ty);
    } else {
      this.camera.position.set(0, 14, 18);
      this.controls.target.set(0, 0.8, 0);
    }
    this.controls.update();
  }

  clearScene() {
    for (const e of this.meshMap.values()) {
      this.worldRoot.remove(e.mesh); e.mesh.geometry.dispose(); e.mesh.material.dispose();
    }
    this.meshMap.clear();
    for (const a of this.agentMap.values()) {
      this.worldRoot.remove(a.group); _disposeObjectTree(a.group);
    }
    this.agentMap.clear();
    for (const r of this.rampMap.values()) {
      this.worldRoot.remove(r.grp); _disposeObjectTree(r.grp);
    }
    this.rampMap.clear();
    for (const cage of this.lockCageMap.values()) {
      this.worldRoot.remove(cage); cage.geometry.dispose(); cage.material.dispose();
    }
    this.lockCageMap.clear();
    this.rayLines.geometry.setDrawRange(0, 0);
    for (const b of this.beamPool) b.visible = false;
  }

  updateFrame(frame) {
    if (!this.ready || !frame) return;

    if (this.activeEnvName !== frame.env_name) {
      this.clearScene();
      this.activeEnvName = frame.env_name;
      this.lastCameraHint = frame.camera_hint || null;
      this.resetCamera(this.lastCameraHint);
    } else if (frame.camera_hint) {
      this.lastCameraHint = frame.camera_hint;
    }

    const isHideSeek = frame.env_name === "hide_and_seek";
    const isPrep = (frame.phase || "").includes("PREP");
    const seenMeshes = new Set();
    const seenAgents = new Set();
    const seenRamps = new Set();
    const seenLocks = new Set();

    for (const g of (frame.geoms || [])) {
      // Stylized multi-part robot characters
      if (isHideSeek && g.cat === "agent") {
        if (g.id.endsWith("_visor")) continue;
        seenAgents.add(g.id);
        let a = this.agentMap.get(g.id);
        if (!a) {
          a = _buildStylizedAgent(g.team);
          this.worldRoot.add(a.group);
          this.agentMap.set(g.id, a);
        }
        a.targetPos.set(g.p[0], g.p[1], g.p[2]);
        a.targetQuat.set(g.q[1], g.q[2], g.q[3], g.q[0]);
        if (!a.initialized) {
          a.group.position.copy(a.targetPos);
          a.group.quaternion.copy(a.targetQuat);
          a.initialized = true;
        }
        const spotted = (g.c?.[0] > 0.92 && g.c?.[1] > 0.78 && g.team === "hiders");
        if (spotted) {
          a.bodyMat.color.set("#facc15"); a.eyeMat.color.set("#fef08a"); a.ringMat.color.set("#facc15");
        } else {
          a.bodyMat.color.set(g.team === "seekers" ? "#ef4444" : "#0ea5e9");
          a.eyeMat.color.set(g.team === "seekers" ? "#fda4af" : "#7dd3fc");
          a.ringMat.color.set(g.team === "seekers" ? "#ef4444" : "#0ea5e9");
        }
        if (a.fovCone) a.fovCone.visible = !isPrep;
        continue;
      }

      // CACHED smooth wedge ramps (ZERO per-frame ExtrudeGeometry allocations!)
      if (isHideSeek && g.cat === "ramp") {
        if (g.id.startsWith("ramp_sup_")) continue;
        seenRamps.add(g.id);
        const hl = g.s[0] ?? 1.55;
        const hw = g.s[1] ?? 0.68;
        const ht = g.s[2] ?? 0.08;
        this._tmpQuat.set(g.q[1], g.q[2], g.q[3], g.q[0]);
        this._tmpVecA.set(-hl, 0, ht).applyQuaternion(this._tmpQuat);
        this._tmpVecB.set(hl, 0, ht).applyQuaternion(this._tmpQuat);
        const lowX = g.p[0] + this._tmpVecA.x;
        const lowY = g.p[1] + this._tmpVecA.y;
        const lowZ = g.p[2] + this._tmpVecA.z;
        const dx = this._tmpVecB.x - this._tmpVecA.x;
        const dy = this._tmpVecB.y - this._tmpVecA.y;
        const yaw = Math.atan2(dy, dx);

        let r = this.rampMap.get(g.id);
        if (!r) {
          const run = Math.max(0.5, Math.hypot(dx, dy));
          const rise = Math.max(0.25, (g.p[2] + this._tmpVecB.z) - Math.max(0, lowZ));
          r = _buildCachedWedgeRamp(hl, hw, run, rise, this.rampTex);
          this.worldRoot.add(r.grp);
          this.rampMap.set(g.id, r);
        }
        r.targetPos.set(lowX, lowY, Math.max(0.0, lowZ - 0.02));
        r.targetYaw = yaw;
        if (!r.initialized) {
          r.grp.position.copy(r.targetPos);
          r.grp.rotation.z = yaw;
          r.initialized = true;
        }
        if (g.lk) {
          r.wedgeMat.color.set("#06b6d4");
          r.wedgeMat.emissive.set("#0891b2");
          r.wedgeMat.emissiveIntensity = 0.45;
          r.railMat.color.set("#67e8f9");
        } else {
          r.wedgeMat.color.set("#0f766e");
          r.wedgeMat.emissive.set("#000000");
          r.wedgeMat.emissiveIntensity = 0;
          r.railMat.color.set("#5eead4");
        }
        continue;
      }

      // Standard / Textured Geoms
      seenMeshes.add(g.id);
      const sizeKey = `${g.t}:${(g.s || []).join(",")}`;
      let entry = this.meshMap.get(g.id);
      if (!entry || entry.sizeKey !== sizeKey) {
        if (entry) {
          this.worldRoot.remove(entry.mesh); entry.mesh.geometry.dispose(); entry.mesh.material.dispose();
        }
        const geo = _buildGeometry(g.t, g.s || [0.5, 0.5, 0.5]);
        const isFloor = g.cat === "floor" || g.t === "plane";
        const isCrate = isHideSeek && g.id.startsWith("box_geom_");
        const isPlank = isHideSeek && g.id.startsWith("plank_geom_");
        const alpha = g.c?.[3] ?? 1.0;

        const mat = new THREE.MeshStandardMaterial({
          color: (isCrate || isPlank) ? new THREE.Color("#ffffff") : _rgbaToColor(g.c || [0.7, 0.7, 0.7, 1]),
          map: isFloor && g.t === "plane" ? this.floorTex : isCrate ? this.crateTex : isPlank ? this.barricadeTex : null,
          roughness: isFloor ? 0.86 : g.cat === "agent" || g.cat === "limb" ? 0.30 : 0.52,
          metalness: g.cat === "wall" ? 0.16 : g.cat === "agent" || g.cat === "limb" ? 0.28 : 0.10,
          transparent: alpha < 0.99,
          opacity: alpha,
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.castShadow = Boolean(g.sh && !isFloor);
        mesh.receiveShadow = true;
        mesh.position.set(g.p[0], g.p[1], g.p[2]);
        mesh.quaternion.set(g.q[1], g.q[2], g.q[3], g.q[0]);
        this.worldRoot.add(mesh);
        entry = {
          mesh, sizeKey,
          isDynamic: Boolean(g.dyn),
          isTextured: isCrate || isPlank,
          targetPos: new THREE.Vector3(g.p[0], g.p[1], g.p[2]),
          targetQuat: new THREE.Quaternion(g.q[1], g.q[2], g.q[3], g.q[0]),
        };
        this.meshMap.set(g.id, entry);
      } else {
        entry.targetPos.set(g.p[0], g.p[1], g.p[2]);
        entry.targetQuat.set(g.q[1], g.q[2], g.q[3], g.q[0]);
        if (!entry.isDynamic) {
          entry.mesh.position.copy(entry.targetPos);
          entry.mesh.quaternion.copy(entry.targetQuat);
        }
      }

      const { mesh, isTextured } = entry;
      if (!isTextured) {
        const rgba = g.c || [0.7, 0.7, 0.7, 1];
        mesh.material.color.setRGB(rgba[0], rgba[1], rgba[2]);
        const alpha = rgba[3] ?? 1.0;
        mesh.material.transparent = alpha < 0.99;
        mesh.material.opacity = alpha;
      }

      if (g.lk) {
        mesh.material.emissive.set("#06b6d4");
        mesh.material.emissiveIntensity = 0.28;
        seenLocks.add(g.id);
        let cage = this.lockCageMap.get(g.id);
        if (!cage) {
          cage = new THREE.LineSegments(
            new THREE.EdgesGeometry(new THREE.BoxGeometry((g.s[0] || 0.5) * 2.08, (g.s[1] || 0.5) * 2.08, (g.s[2] || 0.5) * 2.08)),
            new THREE.LineBasicMaterial({ color: "#22d3ee" })
          );
          this.worldRoot.add(cage);
          this.lockCageMap.set(g.id, cage);
        }
        cage.position.copy(mesh.position);
        cage.quaternion.copy(mesh.quaternion);
      } else if (g.cat === "target") {
        mesh.material.emissive.setRGB(g.c[0] * 0.7, g.c[1] * 0.7, g.c[2] * 0.7);
        mesh.material.emissiveIntensity = 0.9;
      } else {
        mesh.material.emissive.set("#000000");
        mesh.material.emissiveIntensity = 0;
      }
    }

    for (const [id, e] of this.meshMap.entries()) {
      if (!seenMeshes.has(id)) {
        this.worldRoot.remove(e.mesh); e.mesh.geometry.dispose(); e.mesh.material.dispose(); this.meshMap.delete(id);
      }
    }
    for (const [id, a] of this.agentMap.entries()) {
      if (!seenAgents.has(id)) { this.worldRoot.remove(a.group); _disposeObjectTree(a.group); this.agentMap.delete(id); }
    }
    for (const [id, r] of this.rampMap.entries()) {
      if (!seenRamps.has(id)) { this.worldRoot.remove(r.grp); _disposeObjectTree(r.grp); this.rampMap.delete(id); }
    }
    for (const [id, cage] of this.lockCageMap.entries()) {
      if (!seenLocks.has(id)) {
        this.worldRoot.remove(cage); cage.geometry.dispose(); cage.material.dispose(); this.lockCageMap.delete(id);
      }
    }

    this._updateRays(frame.rays || []);
    this._updateBeams(frame.constraints || []);
  }

  _updateRays(rays) {
    const count = Math.min(MAX_RAYS, rays.length);
    if (count === 0) {
      this.rayLines.geometry.setDrawRange(0, 0);
      return;
    }
    const pos = this._rayPosArr;
    const col = this._rayColArr;
    for (let i = 0; i < count; i++) {
      const r = rays[i];
      const b = i * 6;
      pos[b] = r.o[0]; pos[b + 1] = r.o[1]; pos[b + 2] = r.o[2];
      pos[b + 3] = r.h[0]; pos[b + 4] = r.h[1]; pos[b + 5] = r.h[2];
      let cr = 0.22, cg = 0.80, cb = 0.98;
      if (r.ht === "agent" || r.ht === "limb") { cr = 1.0; cg = 0.24; cb = 0.36; }
      else if (r.ht === "movable" || r.ht === "box") { cr = 0.98; cg = 0.72; cb = 0.18; }
      else if (r.ht === "ramp") { cr = 0.16; cg = 0.96; cb = 0.68; }
      col[b] = cr * 0.3; col[b + 1] = cg * 0.3; col[b + 2] = cb * 0.3;
      col[b + 3] = cr; col[b + 4] = cg; col[b + 5] = cb;
    }
    const floatCount = count * 6;
    if (typeof this._rayPosAttr.clearUpdateRanges === "function") {
      this._rayPosAttr.clearUpdateRanges();
      this._rayPosAttr.addUpdateRange(0, floatCount);
      this._rayColAttr.clearUpdateRanges();
      this._rayColAttr.addUpdateRange(0, floatCount);
    }
    this._rayPosAttr.needsUpdate = true;
    this._rayColAttr.needsUpdate = true;
    this.rayLines.geometry.setDrawRange(0, count * 2);
  }

  _updateBeams(constraints) {
    let used = 0;
    for (const c of constraints) {
      if (!c.on || used >= MAX_BEAMS) continue;
      this._tmpVecA.set(c.a[0], c.a[1], c.a[2]);
      this._tmpVecB.set(c.b[0], c.b[1], c.b[2]);
      this._tmpDir.subVectors(this._tmpVecB, this._tmpVecA);
      const len = this._tmpDir.length();
      if (len < 0.05) continue;

      const beam = this.beamPool[used++];
      beam.visible = true;
      beam.position.copy(this._tmpVecA).add(this._tmpVecB).multiplyScalar(0.5);
      beam.scale.set(1, len, 1);
      beam.quaternion.setFromUnitVectors(this._upY, this._tmpDir.divideScalar(len));
      beam.material.color.setRGB(c.c?.[0] ?? 0.2, c.c?.[1] ?? 0.95, c.c?.[2] ?? 0.9);
      beam.material.opacity = c.c?.[3] ?? 0.85;
    }
    for (let i = used; i < MAX_BEAMS; i++) {
      this.beamPool[i].visible = false;
    }
  }
}