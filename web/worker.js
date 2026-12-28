/*
 * web/worker.js
 * =============
 * Web Worker que ejecuta el motor matemático PURO `belyi_engine/` (sin Qt ni VisPy)
 * directamente en el navegador mediante Pyodide (Python + NumPy + SciPy en WebAssembly).
 */

const PYODIDE_INDEX = "https://cdn.jsdelivr.net/pyodide/v0.27.5/full/";
const ENGINE_FILES = [
  "__init__.py",
  "models.py",
  "combinatorics.py",
  "conformal.py",
  "uniformization.py",
  "belyi_solver.py",
  "surface_builder.py",
  "presets.py",
];

let pyodide = null;

function postProgress(pct, message) {
  self.postMessage({ type: "progress", pct, message });
}

async function fetchEngineFile(fname) {
  // 1) En GitHub Pages (deploy-pages.yml), `belyi_engine/` vive junto a `index.html`.
  // 2) En servidor local desde la raíz del repo (`http://localhost:8000/web/`), vive en `../belyi_engine/`.
  const candidates = [`./belyi_engine/${fname}`, `../belyi_engine/${fname}`];
  for (const url of candidates) {
    const resp = await fetch(url);
    if (resp.ok) {
      return await resp.text();
    }
  }
  throw new Error(`No se pudo descargar belyi_engine/${fname} desde ./ ni ../`);
}

async function initPyodide() {
  postProgress(15, "Cargando runtime WebAssembly de Pyodide…");
  importScripts(`${PYODIDE_INDEX}pyodide.js`);
  pyodide = await loadPyodide({ indexURL: PYODIDE_INDEX });

  postProgress(45, "Instalando NumPy y SciPy en WebAssembly (solo la primera vez)…");
  await pyodide.loadPackage(["numpy", "scipy"]);

  postProgress(75, "Montando el motor matemático puro belyi_engine/…");
  pyodide.FS.mkdirTree("/home/pyodide/belyi_engine");
  for (const fname of ENGINE_FILES) {
    const code = await fetchEngineFile(fname);
    pyodide.FS.writeFile(`/home/pyodide/belyi_engine/${fname}`, code, { encoding: "utf8" });
  }

  postProgress(90, "Inicializando puente Python ↔ WebGL y galería de 16 presets…");
  await pyodide.runPythonAsync(`
import sys, json, re
import numpy as np
if "/home/pyodide" not in sys.path:
    sys.path.insert(0, "/home/pyodide")

from belyi_engine import (
    RibbonGraph, Vertex2D, Edge2D, analyze_dessin, get_presets
)

def _format_cycles(cycs):
    if not cycs:
        return "()"
    return "".join("(" + ",".join(str(x) for x in c) + ")" for c in cycs)

def _parse_cycles(text):
    raw = text.strip()
    if not raw:
        raise ValueError("La permutación no puede estar vacía.")
    groups = re.findall(r"\\(([^()]+)\\)", raw)
    if not groups:
        raise ValueError("Usa notación de ciclos con paréntesis, p. ej. (1,2,3)(4,5).")
    cycs = []
    seen = set()
    for grp in groups:
        parts = [p for p in re.split(r"[,\\s]+", grp.strip()) if p]
        if not parts:
            continue
        cyc = [int(p) for p in parts]
        for x in cyc:
            if x < 1:
                raise ValueError(f"Los índices deben ser >= 1 (encontrado {x}).")
            if x in seen:
                raise ValueError(f"Índice repetido en ciclos disjuntos: {x}.")
            seen.add(x)
        cycs.append(cyc)
    return cycs

def _serialize_graph(g):
    return {
        "name": g.name,
        "vertices": [
            {"vid": int(v.vid), "x": float(v.x), "y": float(v.y), "color": str(v.color)}
            for v in g.vertices
        ],
        "edges": [
            {
                "eid": int(e.eid),
                "white_id": int(e.white_id),
                "black_id": int(e.black_id),
                "curve_offset": float(e.curve_offset),
            }
            for e in g.edges
        ],
        "explicit_cyclic_white": (
            {str(k): [int(x) for x in v] for k, v in g.explicit_cyclic_white.items()}
            if g.explicit_cyclic_white is not None else None
        ),
        "explicit_cyclic_black": (
            {str(k): [int(x) for x in v] for k, v in g.explicit_cyclic_black.items()}
            if g.explicit_cyclic_black is not None else None
        ),
    }

_PRESETS = get_presets()

def web_get_presets_json():
    return json.dumps([_serialize_graph(g) for g in _PRESETS])

def _build_inspector_payload(res):
    inv = res.invariants
    est = res.belyi
    s3d = res.surface_3d
    surf_name = {
        0: "Esfera de Riemann 𝕊²",
        1: "Toro suave (dona) 𝕋²",
        2: "Doble dona (género 2)",
        3: "Triple dona (género 3)",
    }.get(inv.genus, f"Dona de {inv.genus} asas (género {inv.genus})")
    conn_note = "" if inv.connected else f"  [⚠ {inv.n_components} comp.; mostrando la mayor]"
    badge = f"Género g = {inv.genus}  ·  Grado N = {inv.degree}  ·  {surf_name}{conn_note}"
    mon_str = str(inv.monodromy_order) if inv.monodromy_order is not None else "> 30 000"
    tn, tm, tl = inv.triangle_type

    lines = [
        "══ 1. INVARIANTES DE GALOIS (FinSet_{F̂₂}) ══",
        f"  Grado (aristas) N     : {inv.degree}",
        f"  Género topológico g   : {inv.genus}   (χ = 2 − 2g = {inv.euler_char})",
        f"  Pasaporte (○; ●; ×)   : ({inv.passport_white}; {inv.passport_black}; {inv.passport_face})",
        f"  |Mon(D)|              : {mon_str}",
        f"  |Aut(D)| = |Z(Mon)|   : {inv.automorphism_order}",
        f"  Regular (de Galois)   : {'Sí (objeto de Galois)' if inv.is_regular else 'No'}",
        f"  Uniforme / Limpio     : {'Sí' if inv.is_uniform else 'No'} / {'Sí' if inv.is_clean else 'No'}",
        f"  Grupo triangular      : Γ_{{{tn},{tm},{tl}}}  ({inv.geometry_type})",
        "",
        "══ 2. PAR DE PERMUTACIONES (monodromía) ══",
        f"  σ₀ (blancos ○)        : {_format_cycles(inv.sigma_0)}",
        f"  σ₁ (negros ●)         : {_format_cycles(inv.sigma_1)}",
        f"  σ∞ = σ₁∘σ₀ (caras ×)  : {_format_cycles(inv.sigma_inf)}",
        "",
        "══ 3. ESTIMACIÓN NUMÉRICA DEL PAR DE BELYI ══",
        f"  Método: {est.method}",
        "",
    ]
    lines.extend(f"  {ln}" for ln in est.summary_lines)
    lines.extend([
        "",
        "══ 4. MALLA 3D RENDERIZADA ══",
        f"  Superficie : {surf_name}",
        f"  Triángulos : {len(s3d.faces)}   (Vértices: {len(s3d.vertices)})",
        f"  Aristas D  : {len(s3d.dessin_polylines)} curvas 3D sobre la superficie",
    ])
    return badge, "\\n".join(lines), _format_cycles(inv.sigma_0), _format_cycles(inv.sigma_1)

def _layout_from_permutations(s0_cycs, s1_cycs):
    import math
    verts = []
    ew, eb = {}, {}
    w_of, b_of = {}, {}
    n_w = len(s0_cycs)
    n_b = len(s1_cycs)
    for i, c in enumerate(s0_cycs):
        y = 0.0 if n_w == 1 else -2.0 + 4.0 * i / (n_w - 1)
        verts.append(Vertex2D(i, -1.8, y, "white"))
        ew[i] = list(c)
        for e in c:
            w_of[e] = i
    for j, c in enumerate(s1_cycs):
        bid = n_w + j
        y = 0.0 if n_b == 1 else -2.0 + 4.0 * j / (n_b - 1)
        verts.append(Vertex2D(bid, 1.8, y, "black"))
        eb[bid] = list(c)
        for e in c:
            b_of[e] = bid
    pair_counts = {}
    edges = []
    for e in sorted(w_of.keys()):
        key = (w_of[e], b_of[e])
        pair_counts[key] = pair_counts.get(key, 0) + 1
    pair_idx = {}
    for e in sorted(w_of.keys()):
        key = (w_of[e], b_of[e])
        tot = pair_counts[key]
        k = pair_idx.get(key, 0)
        pair_idx[key] = k + 1
        off = 0.0 if tot == 1 else (k - 0.5 * (tot - 1)) * 0.65
        edges.append(Edge2D(e, w_of[e], b_of[e], curve_offset=off))
    return RibbonGraph(
        vertices=verts,
        edges=edges,
        explicit_cyclic_white=ew,
        explicit_cyclic_black=eb,
        name="Personalizado (σ₀, σ₁)",
    )

def web_analyze_json(payload_json):
    req = json.loads(payload_json)
    subdiv = int(req.get("subdivision_level", 3))
    mode = req.get("mode", "graph")

    if mode == "preset":
        idx = int(req["preset_index"])
        graph = _PRESETS[idx]
    elif mode == "permutations":
        s0_cycs = _parse_cycles(req["sigma_0_str"])
        s1_cycs = _parse_cycles(req["sigma_1_str"])
        e0 = {x for c in s0_cycs for x in c}
        e1 = {x for c in s1_cycs for x in c}
        if e0 != e1 or e0 != set(range(1, len(e0) + 1)):
            raise ValueError("σ₀ y σ₁ deben permutar exactamente el mismo conjunto {1, ..., N}.")
        graph = _layout_from_permutations(s0_cycs, s1_cycs)
    else:
        g_data = req["graph"]
        verts = [Vertex2D(int(v["vid"]), float(v["x"]), float(v["y"]), str(v["color"])) for v in g_data["vertices"]]
        edges = [
            Edge2D(int(e["eid"]), int(e["white_id"]), int(e["black_id"]), float(e.get("curve_offset", 0.0)))
            for e in g_data["edges"]
        ]
        ew = g_data.get("explicit_cyclic_white")
        eb = g_data.get("explicit_cyclic_black")
        graph = RibbonGraph(
            vertices=verts,
            edges=edges,
            explicit_cyclic_white=({int(k): [int(x) for x in v] for k, v in ew.items()} if ew else None),
            explicit_cyclic_black=({int(k): [int(x) for x in v] for k, v in eb.items()} if eb else None),
            name=g_data.get("name", "Personalizado"),
        )

    res = analyze_dessin(graph, subdivision_level=subdiv)
    badge, text, s0_str, s1_str = _build_inspector_payload(res)
    s3d = res.surface_3d

    # Convertir geometría a listas compactas / planas para transferencia rápida a Three.js
    poincare_tris = None
    if res.belyi.poincare_mesh is not None:
        pm = np.asarray(res.belyi.poincare_mesh, dtype=np.complex128)
        # (2N, 3, 2) [re, im]
        poincare_tris = np.stack([pm.real, pm.imag], axis=-1).round(6).tolist()

    out = {
        "genus": int(res.invariants.genus),
        "degree": int(res.invariants.degree),
        "residual": float(res.belyi.residual),
        "badge": badge,
        "inspector_text": text,
        "sigma_0_str": s0_str,
        "sigma_1_str": s1_str,
        "graph": _serialize_graph(graph),
        "surface": {
            "vertices": np.asarray(s3d.vertices, dtype=np.float32).ravel().tolist(),
            "faces": np.asarray(s3d.faces, dtype=np.int32).ravel().tolist(),
            "normals": np.asarray(s3d.normals, dtype=np.float32).ravel().tolist(),
            "face_is_shaded": [1 if bool(x) else 0 for x in s3d.face_is_shaded],
            "dessin_polylines": [np.asarray(p, dtype=np.float32).ravel().tolist() for p in s3d.dessin_polylines],
            "ray_zero_polylines": [np.asarray(p, dtype=np.float32).ravel().tolist() for p in s3d.ray_zero_polylines],
            "ray_one_polylines": [np.asarray(p, dtype=np.float32).ravel().tolist() for p in s3d.ray_one_polylines],
            "white_pts": np.asarray(s3d.white_pts, dtype=np.float32).ravel().tolist(),
            "black_pts": np.asarray(s3d.black_pts, dtype=np.float32).ravel().tolist(),
            "face_pts": np.asarray(s3d.face_pts, dtype=np.float32).ravel().tolist(),
        },
        "poincare_triangles": poincare_tris,
    }
    return json.dumps(out)
  `);

  const presetsJson = pyodide.runPython("web_get_presets_json()");
  postProgress(100, "¡Motor listo!");
  self.postMessage({ type: "ready", presets: JSON.parse(presetsJson) });
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  if (msg.type === "init") {
    try {
      await initPyodide();
    } catch (err) {
      self.postMessage({ type: "fatal", error: String(err) });
    }
    return;
  }
  if (msg.type === "analyze") {
    try {
      pyodide.globals.set("_req_payload", JSON.stringify(msg.payload));
      const resJson = pyodide.runPython("web_analyze_json(_req_payload)");
      self.postMessage({ type: "result", requestId: msg.requestId, data: JSON.parse(resJson) });
    } catch (err) {
      self.postMessage({ type: "error", requestId: msg.requestId, error: String(err) });
    }
  }
};
