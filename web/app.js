/*
 * web/app.js
 * ==========
 * Interfaz web interactiva para Dessin Belyi Studio (deploy estático en GitHub Pages):
 *   - Editor 2D de grafos bipartitos sobre Canvas HTML5 (vértices ○/●, aristas Bézier, mover/borrar)
 *   - Visor 3D WebGL en Three.js (teselación H+/H-, tubos cilíndricos 3D, esferas/octaedros, PNG)
 *   - Visor 2D hiperbólico exacto en el disco de Poincaré 𝔻 (geodésicas exactas para g >= 2)
 *   - Comunicación asíncrona con `web/worker.js` (Pyodide ejecutando `belyi_engine/` puro).
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// ===========================================================================
// Estado global
// ===========================================================================

const state = {
  presets: [],
  graph: { vertices: [], edges: [], explicit_cyclic_white: null, explicit_cyclic_black: null, name: "" },
  editorMode: "edge",
  selectedVid: null,
  draggingVid: null,
  hoverVid: null,
  lastResult: null,
  viewMode: "3d", // "3d" | "poincare"
  requestId: 0,
  isComputing: false,
};

// Elementos del DOM
const el = {
  presetSelect: document.getElementById("preset-select"),
  resSelect: document.getElementById("res-select"),
  btnPermDialog: document.getElementById("btn-perm-dialog"),
  btnCompute: document.getElementById("btn-compute"),
  btnClear: document.getElementById("btn-clear"),
  btnViewMode: document.getElementById("btn-view-mode"),
  btnResetCam: document.getElementById("btn-reset-cam"),
  btnSavePng: document.getElementById("btn-save-png"),
  graphCanvas: document.getElementById("graph-canvas"),
  threeContainer: document.getElementById("three-container"),
  poincareCanvas: document.getElementById("poincare-canvas"),
  viewportTitle: document.getElementById("viewport-title"),
  bootOverlay: document.getElementById("boot-overlay"),
  bootTitle: document.getElementById("boot-title"),
  bootStatus: document.getElementById("boot-status"),
  bootProgress: document.getElementById("boot-progress"),
  computePill: document.getElementById("compute-pill"),
  computePillText: document.getElementById("compute-pill-text"),
  inspectorBadge: document.getElementById("inspector-badge"),
  inspectorOutput: document.getElementById("inspector-output"),
  statusText: document.getElementById("status-text"),
  chkTess: document.getElementById("chk-tess"),
  chkDessin: document.getElementById("chk-dessin"),
  chkRays: document.getElementById("chk-rays"),
  chkVerts: document.getElementById("chk-verts"),
  chkFaces: document.getElementById("chk-faces"),
  chkWire: document.getElementById("chk-wire"),
  chkAutorot: document.getElementById("chk-autorot"),
  permModal: document.getElementById("perm-modal"),
  inputS0: document.getElementById("input-s0"),
  inputS1: document.getElementById("input-s1"),
  permError: document.getElementById("perm-error"),
  btnPermClose: document.getElementById("btn-perm-close"),
  btnPermCancel: document.getElementById("btn-perm-cancel"),
  btnPermApply: document.getElementById("btn-perm-apply"),
};

// ===========================================================================
// 1. Editor 2D de Grafo Bipartito (HTML5 Canvas)
// ===========================================================================

class GraphEditor2D {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.worldHalf = 3.2;
    this.mouseWorld = null;
    this._bindEvents();
    this.resize();
  }

  resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.max(10, Math.floor(rect.width * dpr));
    this.canvas.height = Math.max(10, Math.floor(rect.height * dpr));
    this.dpr = dpr;
    this.draw();
  }

  worldToScreen(wx, wy) {
    const w = this.canvas.width;
    const h = this.canvas.height;
    const scale = Math.min(w, h) / (2 * this.worldHalf);
    return [w * 0.5 + wx * scale, h * 0.5 - wy * scale];
  }

  screenToWorld(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const sx = (clientX - rect.left) * this.dpr;
    const sy = (clientY - rect.top) * this.dpr;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const scale = Math.min(w, h) / (2 * this.worldHalf);
    return [(sx - w * 0.5) / scale, (h * 0.5 - sy) / scale];
  }

  fitGraph() {
    const vs = state.graph.vertices;
    if (!vs.length) {
      this.worldHalf = 3.2;
    } else {
      let maxCoord = 2.0;
      for (const v of vs) {
        maxCoord = Math.max(maxCoord, Math.abs(v.x) + 0.8, Math.abs(v.y) + 0.8);
      }
      this.worldHalf = Math.min(5.2, Math.max(2.8, maxCoord));
    }
    this.draw();
  }

  _findVertexAt(wx, wy, rad = 0.24) {
    let best = null;
    let bestD = rad;
    for (const v of state.graph.vertices) {
      const d = Math.hypot(v.x - wx, v.y - wy);
      if (d < bestD) {
        bestD = d;
        best = v;
      }
    }
    return best;
  }

  _edgeControlPoint(e) {
    const vw = state.graph.vertices.find((v) => v.vid === e.white_id);
    const vb = state.graph.vertices.find((v) => v.vid === e.black_id);
    if (!vw || !vb) return null;
    const mx = 0.5 * (vw.x + vb.x);
    const my = 0.5 * (vw.y + vb.y);
    const dx = vb.x - vw.x;
    const dy = vb.y - vw.y;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    return {
      vw,
      vb,
      cx: mx + nx * (e.curve_offset || 0),
      cy: my + ny * (e.curve_offset || 0),
    };
  }

  _findEdgeAt(wx, wy, tol = 0.16) {
    let bestIdx = -1;
    let bestD = tol;
    state.graph.edges.forEach((e, idx) => {
      const g = this._edgeControlPoint(e);
      if (!g) return;
      for (let s = 0; s <= 20; s++) {
        const t = s / 20;
        const omt = 1 - t;
        const px = omt * omt * g.vw.x + 2 * omt * t * g.cx + t * t * g.vb.x;
        const py = omt * omt * g.vw.y + 2 * omt * t * g.cy + t * t * g.vb.y;
        const d = Math.hypot(px - wx, py - wy);
        if (d < bestD) {
          bestD = d;
          bestIdx = idx;
        }
      }
    });
    return bestIdx;
  }

  _rebalanceParallelOffsets(wid, bid) {
    const matching = state.graph.edges.filter((e) => e.white_id === wid && e.black_id === bid);
    const m = matching.length;
    matching.forEach((e, i) => {
      e.curve_offset = m === 1 ? 0 : (i - 0.5 * (m - 1)) * 0.65;
    });
  }

  _invalidateExplicitOrder() {
    state.graph.explicit_cyclic_white = null;
    state.graph.explicit_cyclic_black = null;
    state.graph.name = "Grafo dibujado a mano";
  }

  _bindEvents() {
    this.canvas.addEventListener("pointerdown", (ev) => {
      const [wx, wy] = this.screenToWorld(ev.clientX, ev.clientY);
      const hitV = this._findVertexAt(wx, wy);
      const mode = state.editorMode;

      if (mode === "white" || mode === "black") {
        if (!hitV) {
          const nextVid = state.graph.vertices.reduce((acc, v) => Math.max(acc, v.vid), -1) + 1;
          state.graph.vertices.push({ vid: nextVid, x: wx, y: wy, color: mode });
          this._invalidateExplicitOrder();
          this.draw();
        }
        return;
      }

      if (mode === "move") {
        if (hitV) {
          state.draggingVid = hitV.vid;
          this.canvas.setPointerCapture(ev.pointerId);
        }
        return;
      }

      if (mode === "delete") {
        if (hitV) {
          state.graph.vertices = state.graph.vertices.filter((v) => v.vid !== hitV.vid);
          state.graph.edges = state.graph.edges.filter(
            (e) => e.white_id !== hitV.vid && e.black_id !== hitV.vid
          );
          state.graph.edges.forEach((e, i) => (e.eid = i + 1));
          this._invalidateExplicitOrder();
          this.draw();
        } else {
          const ei = this._findEdgeAt(wx, wy);
          if (ei >= 0) {
            const removed = state.graph.edges.splice(ei, 1)[0];
            this._rebalanceParallelOffsets(removed.white_id, removed.black_id);
            state.graph.edges.forEach((e, i) => (e.eid = i + 1));
            this._invalidateExplicitOrder();
            this.draw();
          }
        }
        return;
      }

      if (mode === "edge") {
        if (!hitV) {
          state.selectedVid = null;
          this.draw();
          return;
        }
        if (state.selectedVid === null) {
          state.selectedVid = hitV.vid;
          this.draw();
        } else {
          const v1 = state.graph.vertices.find((v) => v.vid === state.selectedVid);
          if (v1 && v1.color !== hitV.color) {
            const wid = v1.color === "white" ? v1.vid : hitV.vid;
            const bid = v1.color === "black" ? v1.vid : hitV.vid;
            const nextEid = state.graph.edges.length + 1;
            state.graph.edges.push({ eid: nextEid, white_id: wid, black_id: bid, curve_offset: 0 });
            this._rebalanceParallelOffsets(wid, bid);
            this._invalidateExplicitOrder();
          }
          state.selectedVid = null;
          this.draw();
        }
      }
    });

    this.canvas.addEventListener("pointermove", (ev) => {
      const [wx, wy] = this.screenToWorld(ev.clientX, ev.clientY);
      this.mouseWorld = [wx, wy];
      if (state.draggingVid !== null) {
        const v = state.graph.vertices.find((u) => u.vid === state.draggingVid);
        if (v) {
          v.x = wx;
          v.y = wy;
          this._invalidateExplicitOrder();
          this.draw();
        }
        return;
      }
      const hitV = this._findVertexAt(wx, wy);
      state.hoverVid = hitV ? hitV.vid : null;
      if (state.selectedVid !== null || hitV) {
        this.draw();
      }
    });

    this.canvas.addEventListener("pointerup", () => {
      state.draggingVid = null;
    });
  }

  draw() {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const dpr = this.dpr || 1;
    ctx.clearRect(0, 0, w, h);

    // Cuadrícula sutil
    ctx.strokeStyle = "rgba(70, 102, 148, 0.16)";
    ctx.lineWidth = 1;
    for (let gx = -5; gx <= 5; gx += 0.5) {
      const [sx] = this.worldToScreen(gx, 0);
      ctx.beginPath();
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx, h);
      ctx.stroke();
    }
    for (let gy = -5; gy <= 5; gy += 0.5) {
      const [, sy] = this.worldToScreen(0, gy);
      ctx.beginPath();
      ctx.moveTo(0, sy);
      ctx.lineTo(w, sy);
      ctx.stroke();
    }

    // Aristas Bézier
    ctx.font = `${Math.round(10.5 * dpr)}px var(--mono)`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const e of state.graph.edges) {
      const g = this._edgeControlPoint(e);
      if (!g) continue;
      const [x0, y0] = this.worldToScreen(g.vw.x, g.vw.y);
      const [xc, yc] = this.worldToScreen(g.cx, g.cy);
      const [x1, y1] = this.worldToScreen(g.vb.x, g.vb.y);

      ctx.strokeStyle = "#5ba4f5";
      ctx.lineWidth = 2.0 * dpr;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.quadraticCurveTo(xc, yc, x1, y1);
      ctx.stroke();

      // Etiqueta numérica en t = 0.5
      const lx = 0.25 * x0 + 0.5 * xc + 0.25 * x1;
      const ly = 0.25 * y0 + 0.5 * yc + 0.25 * y1;
      ctx.fillStyle = "rgba(13, 20, 32, 0.85)";
      ctx.beginPath();
      ctx.arc(lx, ly, 8 * dpr, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#b8d6ff";
      ctx.fillText(String(e.eid), lx, ly + 0.5 * dpr);
    }

    // Línea guía al crear arista
    if (state.editorMode === "edge" && state.selectedVid !== null && this.mouseWorld) {
      const vs = state.graph.vertices.find((v) => v.vid === state.selectedVid);
      if (vs) {
        const [x0, y0] = this.worldToScreen(vs.x, vs.y);
        const [x1, y1] = this.worldToScreen(this.mouseWorld[0], this.mouseWorld[1]);
        ctx.save();
        ctx.setLineDash([5 * dpr, 4 * dpr]);
        ctx.strokeStyle = "#f5c542";
        ctx.lineWidth = 1.6 * dpr;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
        ctx.restore();
      }
    }

    // Vértices blancos ○ y negros ●
    for (const v of state.graph.vertices) {
      const [sx, sy] = this.worldToScreen(v.x, v.y);
      const r = (v.vid === state.selectedVid || v.vid === state.hoverVid ? 9.5 : 8.0) * dpr;
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      if (v.color === "white") {
        ctx.fillStyle = "#f8fbff";
        ctx.strokeStyle = v.vid === state.selectedVid ? "#f5c542" : "#3a7bd5";
        ctx.lineWidth = 2.4 * dpr;
      } else {
        ctx.fillStyle = "#0b111b";
        ctx.strokeStyle = v.vid === state.selectedVid ? "#f5c542" : "#98c1ff";
        ctx.lineWidth = 2.4 * dpr;
      }
      ctx.fill();
      ctx.stroke();
    }
  }
}

// ===========================================================================
// 2. Visor 3D WebGL (Three.js — 100% triángulos con tubos cilíndricos)
// ===========================================================================

class Viewport3D {
  constructor(container) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0c121e);

    this.camera = new THREE.PerspectiveCamera(42, 1, 0.05, 120);
    this.camera.position.set(3.4, 2.4, 4.1);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.autoRotate = false;
    this.controls.autoRotateSpeed = 1.6;

    // Iluminación de estudio
    this.scene.add(new THREE.AmbientLight(0xdce8ff, 0.65));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
    keyLight.position.set(6, 7, 8);
    this.scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0x88b4ff, 0.45);
    fillLight.position.set(-7, -4, -5);
    this.scene.add(fillLight);

    this.rootGroup = new THREE.Group();
    this.scene.add(this.rootGroup);
    this.layers = {
      surface: null,
      wireframe: null,
      dessin: null,
      rays: null,
      verts: null,
      faces: null,
    };
    this.lastGenus = 0;

    this.resize();
    this._animate();
  }

  resize() {
    const rect = this.container.getBoundingClientRect();
    const w = Math.max(10, rect.width);
    const h = Math.max(10, rect.height);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  _clearGroup() {
    while (this.rootGroup.children.length > 0) {
      const obj = this.rootGroup.children[0];
      this.rootGroup.remove(obj);
      obj.traverse((child) => {
        if (child.geometry) child.geometry.dispose();
        if (child.material) {
          if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
          else child.material.dispose();
        }
      });
    }
    this.layers = { surface: null, wireframe: null, dessin: null, rays: null, verts: null, faces: null };
  }

  _buildTubeGroup(polylines, radius, colorHex, nSides = 6) {
    // Construye una sola BufferGeometry de tubos cilíndricos para máxima fluidez WebGL
    const positions = [];
    const normals = [];
    const indices = [];
    let vBase = 0;

    const p0 = new THREE.Vector3();
    const p1 = new THREE.Vector3();
    const dir = new THREE.Vector3();
    const up = new THREE.Vector3();
    const u = new THREE.Vector3();
    const v = new THREE.Vector3();

    for (const flat of polylines) {
      const nPts = flat.length / 3;
      if (nPts < 2) continue;
      for (let i = 0; i < nPts - 1; i++) {
        p0.set(flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]);
        p1.set(flat[3 * (i + 1)], flat[3 * (i + 1) + 1], flat[3 * (i + 1) + 2]);
        dir.subVectors(p1, p0);
        const len = dir.length();
        if (len < 1e-6) continue;
        dir.divideScalar(len);

        // Solapar ligeramente extremos para evitar grietas en esquinas
        const ext = radius * 0.42;
        p0.addScaledVector(dir, -ext);
        p1.addScaledVector(dir, ext);

        up.set(Math.abs(dir.z) < 0.9 ? 0 : 1, 0, Math.abs(dir.z) < 0.9 ? 1 : 0);
        u.crossVectors(dir, up).normalize();
        v.crossVectors(dir, u).normalize();

        for (let k = 0; k < nSides; k++) {
          const ang = (2 * Math.PI * k) / nSides;
          const ca = Math.cos(ang);
          const sa = Math.sin(ang);
          const nx = ca * u.x + sa * v.x;
          const ny = ca * u.y + sa * v.y;
          const nz = ca * u.z + sa * v.z;

          positions.push(p0.x + radius * nx, p0.y + radius * ny, p0.z + radius * nz);
          normals.push(nx, ny, nz);
          positions.push(p1.x + radius * nx, p1.y + radius * ny, p1.z + radius * nz);
          normals.push(nx, ny, nz);
        }

        for (let k = 0; k < nSides; k++) {
          const k2 = (k + 1) % nSides;
          const a0 = vBase + 2 * k;
          const a1 = vBase + 2 * k + 1;
          const b0 = vBase + 2 * k2;
          const b1 = vBase + 2 * k2 + 1;
          indices.push(a0, a1, b1, a0, b1, b0);
        }
        vBase += 2 * nSides;
      }
    }

    if (positions.length === 0) return new THREE.Group();
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geom.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
    geom.setIndex(indices);
    const mat = new THREE.MeshStandardMaterial({
      color: colorHex,
      roughness: 0.35,
      metalness: 0.15,
    });
    return new THREE.Mesh(geom, mat);
  }

  _buildInstancedMarkers(flatPts, geom, mat) {
    const count = flatPts.length / 3;
    if (count === 0) return new THREE.Group();
    const mesh = new THREE.InstancedMesh(geom, mat, count);
    const dummy = new THREE.Object3D();
    for (let i = 0; i < count; i++) {
      dummy.position.set(flatPts[3 * i], flatPts[3 * i + 1], flatPts[3 * i + 2]);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
    return mesh;
  }

  setSurface(surf, genus, resetCam = true) {
    this._clearGroup();
    this.lastGenus = genus;

    const V = surf.vertices;
    const N = surf.normals;
    const F = surf.faces;
    const Sh = surf.face_is_shaded;
    const nFaces = F.length / 3;

    // Geometría no indexada para colores nítidos por triángulo (H+ blanco porcelana, H- azul cobalto)
    const pos = new Float32Array(nFaces * 9);
    const norm = new Float32Array(nFaces * 9);
    const col = new Float32Array(nFaces * 9);

    const cWhite = [0.95, 0.965, 0.985];
    const cBlue = [0.16, 0.47, 0.88];

    for (let t = 0; t < nFaces; t++) {
      const rgb = Sh[t] ? cBlue : cWhite;
      for (let k = 0; k < 3; k++) {
        const vi = F[3 * t + k];
        const o = 9 * t + 3 * k;
        pos[o] = V[3 * vi];
        pos[o + 1] = V[3 * vi + 1];
        pos[o + 2] = V[3 * vi + 2];
        norm[o] = N[3 * vi];
        norm[o + 1] = N[3 * vi + 1];
        norm[o + 2] = N[3 * vi + 2];
        col[o] = rgb[0];
        col[o + 1] = rgb[1];
        col[o + 2] = rgb[2];
      }
    }

    const surfGeom = new THREE.BufferGeometry();
    surfGeom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    surfGeom.setAttribute("normal", new THREE.BufferAttribute(norm, 3));
    surfGeom.setAttribute("color", new THREE.BufferAttribute(col, 3));
    surfGeom.computeBoundingSphere();

    const surfMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.42,
      metalness: 0.05,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: 1.5,
      polygonOffsetUnits: 1.5,
    });
    this.layers.surface = new THREE.Mesh(surfGeom, surfMat);
    this.rootGroup.add(this.layers.surface);

    // Malla wireframe opcional
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x0b1220,
      wireframe: true,
      transparent: true,
      opacity: 0.28,
    });
    this.layers.wireframe = new THREE.Mesh(surfGeom, wireMat);
    this.rootGroup.add(this.layers.wireframe);

    // Tubos 3D del grafo D (dorado) y rayos reales (turquesa / coral)
    const rDessin = genus >= 3 ? 0.022 : 0.026;
    const rRay = genus >= 3 ? 0.011 : 0.013;
    this.layers.dessin = this._buildTubeGroup(surf.dessin_polylines, rDessin, 0xf5c542, 6);
    this.rootGroup.add(this.layers.dessin);

    const raysGroup = new THREE.Group();
    raysGroup.add(this._buildTubeGroup(surf.ray_zero_polylines, rRay, 0x36c2a8, 5));
    raysGroup.add(this._buildTubeGroup(surf.ray_one_polylines, rRay, 0xef647b, 5));
    this.layers.rays = raysGroup;
    this.rootGroup.add(raysGroup);

    // Marcadores de vértices blancos ○, negros ● y centros ×
    const vertsGroup = new THREE.Group();
    const rVert = genus >= 3 ? 0.062 : 0.072;
    vertsGroup.add(
      this._buildInstancedMarkers(
        surf.white_pts,
        new THREE.SphereGeometry(rVert, 16, 12),
        new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.2, metalness: 0.05 })
      )
    );
    vertsGroup.add(
      this._buildInstancedMarkers(
        surf.black_pts,
        new THREE.SphereGeometry(rVert, 16, 12),
        new THREE.MeshStandardMaterial({ color: 0x101622, roughness: 0.25, metalness: 0.2 })
      )
    );
    this.layers.verts = vertsGroup;
    this.rootGroup.add(vertsGroup);

    this.layers.faces = this._buildInstancedMarkers(
      surf.face_pts,
      new THREE.OctahedronGeometry(0.055, 0),
      new THREE.MeshStandardMaterial({ color: 0x56d8c4, roughness: 0.3, metalness: 0.15 })
    );
    this.rootGroup.add(this.layers.faces);

    // Rotar el sistema Z-up de Python a Y-up de Three.js para que las donas descansen horizontales
    this.rootGroup.rotation.set(-Math.PI / 2, 0, 0);

    this.syncVisibility();
    if (resetCam) this.resetCamera();
  }

  syncVisibility() {
    if (this.layers.surface) this.layers.surface.visible = el.chkTess.checked;
    if (this.layers.dessin) this.layers.dessin.visible = el.chkDessin.checked;
    if (this.layers.rays) this.layers.rays.visible = el.chkRays.checked;
    if (this.layers.verts) this.layers.verts.visible = el.chkVerts.checked;
    if (this.layers.faces) this.layers.faces.visible = el.chkFaces.checked;
    if (this.layers.wireframe) this.layers.wireframe.visible = el.chkWire.checked;
    this.controls.autoRotate = el.chkAutorot.checked;
  }

  resetCamera() {
    const dist = this.lastGenus === 0 ? 4.4 : this.lastGenus === 1 ? 5.2 : this.lastGenus === 2 ? 6.2 : 7.0;
    this.camera.position.set(0.0, dist * 0.62, dist * 0.82);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  toDataURL() {
    this.renderer.render(this.scene, this.camera);
    return this.renderer.domElement.toDataURL("image/png");
  }
}

// ===========================================================================
// 3. Visor 2D Hiperbólico Exacto en el Disco de Poincaré 𝔻 (para g >= 2)
// ===========================================================================

class PoincareDiskView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.triangles = null;
  }

  resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.max(10, Math.floor(rect.width * dpr));
    this.canvas.height = Math.max(10, Math.floor(rect.height * dpr));
    this.dpr = dpr;
    this.draw();
  }

  setTriangles(tris) {
    this.triangles = tris;
    this.draw();
  }

  // Geodésica exacta en 𝔻 entre z1 = [x1, y1] y z2 = [x2, y2]: arco ortogonal a |z| = 1
  _traceGeodesic(ctx, z1, z2, cx, cy, R, moveToFirst) {
    const [x1, y1] = z1;
    const [x2, y2] = z2;
    const sx1 = cx + x1 * R;
    const sy1 = cy - y1 * R;
    const sx2 = cx + x2 * R;
    const sy2 = cy - y2 * R;

    if (moveToFirst) ctx.moveTo(sx1, sy1);

    // Determinante 2x2: si casi colineal con el origen, es un diámetro recto
    const det = x1 * y2 - y1 * x2;
    if (Math.abs(det) < 1e-5) {
      ctx.lineTo(sx2, sy2);
      return;
    }

    // Centro (ox, oy) del círculo ortogonal a |z|=1 que pasa por z1 y z2:
    // 2*x1*ox + 2*y1*oy = 1 + |z1|^2,  2*x2*ox + 2*y2*oy = 1 + |z2|^2
    const r1 = 0.5 * (1 + x1 * x1 + y1 * y1);
    const r2 = 0.5 * (1 + x2 * x2 + y2 * y2);
    const ox = (r1 * y2 - r2 * y1) / det;
    const oy = (x1 * r2 - x2 * r1) / det;
    const rad = Math.sqrt(Math.max(ox * ox + oy * oy - 1, 1e-9));

    const a1 = Math.atan2(-(y1 - oy), x1 - ox);
    const a2 = Math.atan2(-(y2 - oy), x2 - ox);
    let diff = a2 - a1;
    while (diff > Math.PI) diff -= 2 * Math.PI;
    while (diff < -Math.PI) diff += 2 * Math.PI;
    ctx.arc(cx + ox * R, cy - oy * R, rad * R, a1, a2, diff < 0);
  }

  draw() {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const dpr = this.dpr || 1;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = "#0c121e";
    ctx.fillRect(0, 0, w, h);

    const cx = w * 0.5;
    const cy = h * 0.5;
    const R = Math.min(w, h) * 0.43;

    // Disco unidad 𝔻
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.fillStyle = "#111a2b";
    ctx.fill();
    ctx.strokeStyle = "#4d78b8";
    ctx.lineWidth = 2 * dpr;
    ctx.stroke();

    if (!this.triangles || this.triangles.length === 0) {
      ctx.fillStyle = "#93abc9";
      ctx.font = `${Math.round(13 * dpr)}px var(--sans)`;
      ctx.textAlign = "center";
      ctx.fillText("La vista hiperbólica 𝔻 está disponible para superficies de género g ≥ 2.", cx, cy);
      return;
    }

    const showTess = el.chkTess.checked;
    const showDessin = el.chkDessin.checked;
    const showRays = el.chkRays.checked;
    const showVerts = el.chkVerts.checked;
    const showFaces = el.chkFaces.checked;
    const showWire = el.chkWire.checked;

    // 1. Triángulos hiperbólicos exactos (pares = H+ blanco, impares = H- azul)
    if (showTess) {
      for (let i = 0; i < this.triangles.length; i++) {
        const [a, b, c] = this.triangles[i];
        ctx.beginPath();
        this._traceGeodesic(ctx, a, b, cx, cy, R, true);
        this._traceGeodesic(ctx, b, c, cx, cy, R, false);
        this._traceGeodesic(ctx, c, a, cx, cy, R, false);
        ctx.closePath();
        ctx.fillStyle = i % 2 === 1 ? "#2876de" : "#f2f5fa";
        ctx.fill();
        if (showWire) {
          ctx.strokeStyle = "rgba(10, 18, 30, 0.35)";
          ctx.lineWidth = 0.8 * dpr;
          ctx.stroke();
        }
      }
    }

    // 2. Rayos reales y aristas doradas del dessin D
    for (let i = 0; i < this.triangles.length; i += 2) {
      const [w0, w1, winfP] = this.triangles[i];
      const [, , winfM] = this.triangles[i + 1];

      if (showRays) {
        // (-inf, 0): w0 -> winf (turquesa)
        ctx.strokeStyle = "#36c2a8";
        ctx.lineWidth = 1.4 * dpr;
        ctx.beginPath();
        this._traceGeodesic(ctx, w0, winfP, cx, cy, R, true);
        ctx.stroke();
        ctx.beginPath();
        this._traceGeodesic(ctx, w0, winfM, cx, cy, R, true);
        ctx.stroke();

        // (1, +inf): w1 -> winf (coral)
        ctx.strokeStyle = "#ef647b";
        ctx.beginPath();
        this._traceGeodesic(ctx, w1, winfP, cx, cy, R, true);
        ctx.stroke();
        ctx.beginPath();
        this._traceGeodesic(ctx, w1, winfM, cx, cy, R, true);
        ctx.stroke();
      }

      if (showDessin) {
        ctx.strokeStyle = "#f5c542";
        ctx.lineWidth = 2.6 * dpr;
        ctx.beginPath();
        this._traceGeodesic(ctx, w0, w1, cx, cy, R, true);
        ctx.stroke();
      }
    }

    // 3. Vértices blancos ○, negros ● y centros de cara ×
    for (let i = 0; i < this.triangles.length; i += 2) {
      const [w0, w1, winfP] = this.triangles[i];
      const [, , winfM] = this.triangles[i + 1];
      if (showVerts) {
        ctx.beginPath();
        ctx.arc(cx + w0[0] * R, cy - w0[1] * R, 4.4 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = "#ffffff";
        ctx.fill();
        ctx.strokeStyle = "#162944";
        ctx.lineWidth = 1.5 * dpr;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(cx + w1[0] * R, cy - w1[1] * R, 4.4 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = "#0e1522";
        ctx.fill();
        ctx.strokeStyle = "#e2eeff";
        ctx.lineWidth = 1.4 * dpr;
        ctx.stroke();
      }
      if (showFaces) {
        for (const pt of [winfP, winfM]) {
          const px = cx + pt[0] * R;
          const py = cy - pt[1] * R;
          const s = 3.2 * dpr;
          ctx.strokeStyle = "#56d8c4";
          ctx.lineWidth = 1.4 * dpr;
          ctx.beginPath();
          ctx.moveTo(px - s, py - s);
          ctx.lineTo(px + s, py + s);
          ctx.moveTo(px + s, py - s);
          ctx.lineTo(px - s, py + s);
          ctx.stroke();
        }
      }
    }

    // Leyenda discreta
    ctx.fillStyle = "rgba(226, 238, 255, 0.78)";
    ctx.font = `${Math.round(11.5 * dpr)}px var(--sans)`;
    ctx.textAlign = "left";
    ctx.fillText("Dominio fundamental F_K ⊂ 𝔻 (geodésicas exactas en PSU(1,1), 0% distorsión)", 14 * dpr, h - 14 * dpr);
  }
}

// ===========================================================================
// 4. Coordinación principal y Worker de Pyodide
// ===========================================================================

const editor = new GraphEditor2D(el.graphCanvas);
const viewport3d = new Viewport3D(el.threeContainer);
const poincareView = new PoincareDiskView(el.poincareCanvas);

const worker = new Worker("./worker.js");

function setViewMode(mode) {
  state.viewMode = mode;
  const isPoincare = mode === "poincare";
  el.threeContainer.classList.toggle("hidden", isPoincare);
  el.poincareCanvas.classList.toggle("hidden", !isPoincare);
  el.btnViewMode.classList.toggle("active", isPoincare);
  el.btnViewMode.textContent = isPoincare ? "Vista 3D (Dona)" : "Vista 𝔻 (Poincaré)";
  el.viewportTitle.textContent = isPoincare
    ? "Teselación Hiperbólica Exacta en el Disco de Poincaré 𝔻"
    : "Superficie 3D de Género g y Teselación Bipartita T(D)";
  if (isPoincare) {
    poincareView.resize();
  } else {
    viewport3d.resize();
  }
}

function setComputingUI(flag, label = "Calculando par de Belyi…") {
  state.isComputing = flag;
  el.computePill.classList.toggle("hidden", !flag);
  el.computePillText.textContent = label;
  el.btnCompute.disabled = flag;
  if (flag) {
    el.inspectorBadge.className = "inspector-badge computing";
    el.inspectorBadge.textContent = `⏳ ${label}`;
    el.statusText.textContent = label;
  }
}

function triggerAnalyze(payload, label) {
  state.requestId += 1;
  setComputingUI(true, label);
  worker.postMessage({
    type: "analyze",
    requestId: state.requestId,
    payload: { ...payload, subdivision_level: Number(el.resSelect.value) },
  });
}

worker.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === "progress") {
    el.bootProgress.style.width = `${msg.pct}%`;
    el.bootStatus.textContent = msg.message;
    el.statusText.textContent = msg.message;
    return;
  }

  if (msg.type === "fatal") {
    el.bootTitle.textContent = "Error al inicializar Pyodide";
    el.bootStatus.textContent = msg.error;
    el.inspectorBadge.className = "inspector-badge error";
    el.inspectorBadge.textContent = `⚠ ${msg.error}`;
    return;
  }

  if (msg.type === "ready") {
    state.presets = msg.presets;
    el.presetSelect.innerHTML = "";
    state.presets.forEach((p, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = p.name;
      el.presetSelect.appendChild(opt);
    });
    // Seleccionar inicialmente el Toro hexagonal (índice 7) o la Doble dona (11)
    const defaultIdx = Math.min(11, state.presets.length - 1);
    el.presetSelect.value = String(defaultIdx);

    el.presetSelect.disabled = false;
    el.resSelect.disabled = false;
    el.btnPermDialog.disabled = false;
    el.btnCompute.disabled = false;
    el.bootOverlay.classList.add("hidden");

    // Cargar y calcular el preset inicial
    state.graph = structuredClone(state.presets[defaultIdx]);
    editor.fitGraph();
    triggerAnalyze({ mode: "preset", preset_index: defaultIdx }, "Calculando ejemplo inicial…");
    return;
  }

  if (msg.requestId !== state.requestId) return;
  setComputingUI(false);

  if (msg.type === "error") {
    el.inspectorBadge.className = "inspector-badge error";
    el.inspectorBadge.textContent = `⚠ ${msg.error}`;
    el.statusText.textContent = "Error en el cálculo.";
    return;
  }

  if (msg.type === "result") {
    const data = msg.data;
    state.lastResult = data;
    state.graph = structuredClone(data.graph);
    editor.fitGraph();

    el.inspectorBadge.className = "inspector-badge";
    el.inspectorBadge.textContent = data.badge;
    el.inspectorOutput.textContent = data.inspector_text;
    el.inputS0.value = data.sigma_0_str;
    el.inputS1.value = data.sigma_1_str;

    viewport3d.setSurface(data.surface, data.genus, true);
    poincareView.setTriangles(data.poincare_triangles);

    const hasPoincare = Array.isArray(data.poincare_triangles) && data.poincare_triangles.length > 0;
    el.btnViewMode.disabled = !hasPoincare;
    if (!hasPoincare && state.viewMode === "poincare") {
      setViewMode("3d");
    }

    el.statusText.textContent = `Listo · g = ${data.genus}, N = ${data.degree}, residuo = ${data.residual.toExponential(2)}`;
  }
};

// ===========================================================================
// 5. Enlace de controles de la interfaz
// ===========================================================================

document.querySelectorAll(".tool-btn[data-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.editorMode = btn.dataset.mode;
    state.selectedVid = null;
    document.querySelectorAll(".tool-btn[data-mode]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    editor.draw();
  });
});

el.btnClear.addEventListener("click", () => {
  state.graph = { vertices: [], edges: [], explicit_cyclic_white: null, explicit_cyclic_black: null, name: "Vacío" };
  state.selectedVid = null;
  editor.fitGraph();
});

el.presetSelect.addEventListener("change", () => {
  const idx = Number(el.presetSelect.value);
  if (!state.presets[idx]) return;
  state.graph = structuredClone(state.presets[idx]);
  editor.fitGraph();
  triggerAnalyze({ mode: "preset", preset_index: idx }, `Calculando ${state.presets[idx].name}…`);
});

el.btnCompute.addEventListener("click", () => {
  if (!state.graph.edges.length) {
    el.inspectorBadge.className = "inspector-badge error";
    el.inspectorBadge.textContent = "⚠ Añade al menos una arista conectando un vértice ○ con uno ●.";
    return;
  }
  triggerAnalyze({ mode: "graph", graph: state.graph }, "Calculando par de Belyi y superficie 3D…");
});

el.resSelect.addEventListener("change", () => {
  if (state.graph.edges.length) {
    triggerAnalyze({ mode: "graph", graph: state.graph }, "Recalculando con nueva resolución…");
  }
});

el.btnViewMode.addEventListener("click", () => {
  setViewMode(state.viewMode === "3d" ? "poincare" : "3d");
});

el.btnResetCam.addEventListener("click", () => {
  viewport3d.resetCamera();
});

el.btnSavePng.addEventListener("click", () => {
  const url =
    state.viewMode === "poincare"
      ? el.poincareCanvas.toDataURL("image/png")
      : viewport3d.toDataURL();
  const a = document.createElement("a");
  a.href = url;
  a.download = `dessin_belyi_g${state.lastResult?.genus ?? 0}.png`;
  a.click();
});

[el.chkTess, el.chkDessin, el.chkRays, el.chkVerts, el.chkFaces, el.chkWire, el.chkAutorot].forEach((chk) => {
  chk.addEventListener("change", () => {
    viewport3d.syncVisibility();
    poincareView.draw();
  });
});

// Modal de permutaciones (sigma_0, sigma_1)
function closePermModal() {
  el.permModal.classList.add("hidden");
  el.permError.classList.add("hidden");
}

el.btnPermDialog.addEventListener("click", () => {
  el.permError.classList.add("hidden");
  el.permModal.classList.remove("hidden");
});
el.btnPermClose.addEventListener("click", closePermModal);
el.btnPermCancel.addEventListener("click", closePermModal);
el.permModal.addEventListener("click", (ev) => {
  if (ev.target === el.permModal) closePermModal();
});

el.btnPermApply.addEventListener("click", () => {
  const s0 = el.inputS0.value.trim();
  const s1 = el.inputS1.value.trim();
  if (!s0 || !s1) {
    el.permError.textContent = "Introduce ambas permutaciones σ₀ y σ₁ en notación de ciclos.";
    el.permError.classList.remove("hidden");
    return;
  }
  closePermModal();
  triggerAnalyze(
    { mode: "permutations", sigma_0_str: s0, sigma_1_str: s1 },
    "Calculando par de Belyi desde (σ₀, σ₁)…"
  );
});

// Redimensionamiento responsivo
window.addEventListener("resize", () => {
  editor.resize();
  viewport3d.resize();
  poincareView.resize();
});

// Ajustar enlace al paper PDF tanto en GitHub Pages (./docs/) como en servidor local (/web/ -> ../docs/)
const paperLink = document.getElementById("paper-link");
if (paperLink && window.location.pathname.includes("/web/")) {
  paperLink.href = "../docs/dessin_belyi_studio_paper.pdf";
}

// Arrancar Pyodide al cargar la página
worker.postMessage({ type: "init" });
