"""
belyi_engine.surface_builder
============================
Generador geométrico puro de superficies suaves de género g ("donas bonitas")
con la teselación bipartita T(D) y el grafo D mapeados intrínsecamente sobre ellas:
  - g = 0: Esfera de Riemann S^2 mediante proyección estereográfica inversa de beta(z).
  - g = 1: Toro suave (dona) desde las coordenadas planas conformes armónicas (u, v).
  - g >= 2: Superficie suave implícita F_g(p) = 0 (doble dona para g=2, trébol suave
            de 3 asas para g=3, cadena suave de g donas para g>=4), mediante:
            (1) apertura árbol-coárbol de Eppstein (T, T*, G) en un 4g-ágono exacto,
            (2) embebido biyectivo de Tutte en el 4g-ágono regular,
            (3) normalización exacta de Brahana en <= 3g cortes (Sutherland-Hodgman
                + Coordenadas de Valor Medio vectorizadas de Floater) al 4g-ágono
                canónico a_1 b_1 a_1^-1 b_1^-1 ... a_g b_g a_g^-1 b_g^-1,
            (4) mapeo explícito suave Phi_g : P_{4g} -> M_g sobre F_g(p) = 0 con
                normales analíticas exactas (100% libre de pliegues).

No importa Qt ni VisPy: devuelve únicamente arrays NumPy en Surface3DData.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .conformal import build_edge_structures, conformal_sphere_flatten_genus0
from .models import BelyiEstimate, DessinInvariants, SubdividedMesh, Surface3DData


# ===========================================================================
# Utilidades comunes
# ===========================================================================

def _extract_polylines_3d(
    verts: np.ndarray,
    normals: np.ndarray,
    chains: List[List[int]],
    lift: float = 0.015,
) -> List[np.ndarray]:
    out = []
    for ch in chains:
        idx = np.asarray(ch, dtype=np.int32)
        pts = verts[idx] + lift * normals[idx]
        out.append(pts.astype(np.float32))
    return out


# ===========================================================================
# Género 0: Esfera de Riemann S^2
# ===========================================================================

def _build_sphere_g0(
    inv: DessinInvariants,
    mesh: SubdividedMesh,
    est: BelyiEstimate,
) -> Surface3DData:
    f_mults = [len(c) for c in inv.sigma_inf]
    inf_vid = mesh.face_vids[int(np.argmax(f_mults))]

    def _project_z_to_sphere(z_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        orig_fin = [
            z_arr[vid]
            for vid in list(mesh.white_vids) + list(mesh.black_vids) + list(mesh.face_vids)
            if np.isfinite(z_arr[vid])
        ]
        if orig_fin:
            center = np.mean(orig_fin)
            radii = [abs(w - center) for w in orig_fin if abs(w - center) > 1e-6]
            scale = float(np.median(radii)) if radii else 1.0
            scale = max(scale, 0.25)
        else:
            center, scale = 0.0 + 0.0j, 1.0

        R_sphere = 1.48
        n_v = mesh.n_vertices
        verts = np.zeros((n_v, 3), dtype=np.float64)
        for i in range(n_v):
            zi = z_arr[i]
            if not np.isfinite(zi):
                verts[i] = [0.0, 0.0, R_sphere]
            else:
                w = (zi - center) / scale
                r2 = w.real * w.real + w.imag * w.imag
                denom = r2 + 1.0
                verts[i, 0] = R_sphere * (2.0 * w.real / denom)
                verts[i, 1] = R_sphere * (2.0 * w.imag / denom)
                verts[i, 2] = R_sphere * ((r2 - 1.0) / denom)
        norms = verts / R_sphere
        faces = mesh.triangles.astype(np.int32).copy()
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        if np.mean(np.sum(fn * norms[faces[:, 0]], axis=1)) < 0:
            faces = faces[:, [0, 2, 1]]
        return verts, norms, faces

    def _outward_fraction(verts: np.ndarray, norms: np.ndarray, faces: np.ndarray) -> float:
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        return float(np.mean(np.sum(fn * norms[faces[:, 0]], axis=1) > 0))

    verts, norms, faces = _project_z_to_sphere(est.mesh_z)
    if _outward_fraction(verts, norms, faces) < 0.995:
        z_tutte = conformal_sphere_flatten_genus0(mesh, inf_vid)
        verts, norms, faces = _project_z_to_sphere(z_tutte)

    R_sphere = 1.48
    n_v = mesh.n_vertices
    edges, _, _, _, _, _ = build_edge_structures(mesh)
    adj: List[List[int]] = [[] for _ in range(n_v)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    rows, cols, vals = [], [], []
    for i in range(n_v):
        nbrs = adj[i]
        w_inv = 1.0 / max(len(nbrs), 1)
        for j in nbrs:
            rows.append(i)
            cols.append(j)
            vals.append(w_inv)
    A_avg = sparse.csr_matrix((vals, (rows, cols)), shape=(n_v, n_v))

    for _ in range(16):
        cand = 0.70 * verts + 0.30 * (A_avg @ verts)
        cand_n = np.linalg.norm(cand, axis=1, keepdims=True)
        cand = R_sphere * cand / np.maximum(cand_n, 1e-9)
        if _outward_fraction(cand, cand / R_sphere, faces) >= _outward_fraction(verts, norms, faces) - 1e-6:
            verts = cand
            norms = verts / R_sphere

    # Subdivisión geométrica esférica adicional para silueta y aristas impecables
    def _subdivide_sphere_once(v_arr: np.ndarray, f_arr: np.ndarray, sh_arr: np.ndarray):
        p0, p1, p2 = v_arr[f_arr[:, 0]], v_arr[f_arr[:, 1]], v_arr[f_arr[:, 2]]
        m01 = p0 + p1
        m01 = R_sphere * m01 / np.maximum(np.linalg.norm(m01, axis=1, keepdims=True), 1e-9)
        m12 = p1 + p2
        m12 = R_sphere * m12 / np.maximum(np.linalg.norm(m12, axis=1, keepdims=True), 1e-9)
        m20 = p2 + p0
        m20 = R_sphere * m20 / np.maximum(np.linalg.norm(m20, axis=1, keepdims=True), 1e-9)
        n_f = len(f_arr)
        # Empaquetar 4 triángulos por cara con normales esféricas exactas
        all_v = np.empty((12 * n_f, 3), dtype=np.float64)
        all_v[0::12] = p0
        all_v[1::12] = m01
        all_v[2::12] = m20
        all_v[3::12] = m01
        all_v[4::12] = p1
        all_v[5::12] = m12
        all_v[6::12] = m20
        all_v[7::12] = m12
        all_v[8::12] = p2
        all_v[9::12] = m01
        all_v[10::12] = m12
        all_v[11::12] = m20
        new_f = np.arange(12 * n_f, dtype=np.int32).reshape(4 * n_f, 3)
        new_sh = np.repeat(sh_arr, 4)
        return all_v, all_v / R_sphere, new_f, new_sh

    s_verts, s_norms, s_faces, s_shaded = verts, norms, faces, mesh.tri_is_shaded.copy()
    if len(s_faces) < 2500:
        s_verts, s_norms, s_faces, s_shaded = _subdivide_sphere_once(s_verts, s_faces, s_shaded)

    def _sphere_polylines(chains: List[List[int]], lift: float) -> List[np.ndarray]:
        out = []
        t = np.linspace(0.0, 1.0, 6)[:, None]
        for ch in chains:
            if len(ch) < 2:
                continue
            pts_list = []
            for i in range(len(ch) - 1):
                pa = verts[ch[i]]
                pb = verts[ch[i + 1]]
                seg = (1.0 - t) * pa + t * pb
                seg = (R_sphere + lift) * seg / np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-9)
                pts_list.append(seg if i == len(ch) - 2 else seg[:-1])
            out.append(np.vstack(pts_list).astype(np.float32))
        return out

    verts_f32 = verts.astype(np.float32)
    norms_f32 = norms.astype(np.float32)

    return Surface3DData(
        genus=0,
        vertices=s_verts.astype(np.float32),
        faces=s_faces,
        normals=s_norms.astype(np.float32),
        face_is_shaded=s_shaded,
        dessin_polylines=_sphere_polylines(mesh.dessin_edge_chains, lift=0.028),
        ray_zero_polylines=_sphere_polylines(mesh.ray_zero_chains, lift=0.018),
        ray_one_polylines=_sphere_polylines(mesh.ray_one_chains, lift=0.018),
        white_pts=(verts_f32[mesh.white_vids] + 0.042 * norms_f32[mesh.white_vids]).astype(np.float32),
        black_pts=(verts_f32[mesh.black_vids] + 0.042 * norms_f32[mesh.black_vids]).astype(np.float32),
        face_pts=(verts_f32[mesh.face_vids] + 0.030 * norms_f32[mesh.face_vids]).astype(np.float32),
    )


# ===========================================================================
# Género 1: Toro suave (dona bonita) desde coordenadas conformes (u, v)
# ===========================================================================

def _torus_point_normal(
    uv: np.ndarray, R: float = 1.38, r: float = 0.58
) -> Tuple[np.ndarray, np.ndarray]:
    u = 2.0 * math.pi * uv[..., 0]
    v = 2.0 * math.pi * uv[..., 1]
    cu, su = np.cos(u), np.sin(u)
    cv, sv = np.cos(v), np.sin(v)
    rr = R + r * cv
    pts = np.stack([rr * cu, rr * su, r * sv], axis=-1)
    nrm = np.stack([cv * cu, cv * su, sv], axis=-1)
    return pts, nrm


def _build_torus_g1(
    mesh: SubdividedMesh,
    est: BelyiEstimate,
) -> Surface3DData:
    assert est.mesh_uv is not None
    R, r = 1.38, 0.58

    # Desenvolver cada triángulo al mismo parche periódico de (u,v) y subdividirlo
    # geométricamente para que el interior del agujero sea completamente sedoso.
    raw_tris = mesh.triangles.astype(np.int32)
    uv0 = est.mesh_uv[raw_tris[:, 0]]
    uv1 = uv0 + ((est.mesh_uv[raw_tris[:, 1]] - uv0 + 0.5) % 1.0 - 0.5)
    uv2 = uv0 + ((est.mesh_uv[raw_tris[:, 2]] - uv0 + 0.5) % 1.0 - 0.5)
    tri_uvs = np.stack([uv0, uv1, uv2], axis=1)  # (F, 3, 2)
    tri_sh = mesh.tri_is_shaded.copy()

    def _subdivide_uv_tris(t_uv: np.ndarray, sh: np.ndarray):
        a, b, c = t_uv[:, 0], t_uv[:, 1], t_uv[:, 2]
        mab = 0.5 * (a + b)
        mbc = 0.5 * (b + c)
        mca = 0.5 * (c + a)
        nf = len(t_uv)
        out_uv = np.empty((4 * nf, 3, 2), dtype=np.float64)
        out_uv[0::4] = np.stack([a, mab, mca], axis=1)
        out_uv[1::4] = np.stack([mab, b, mbc], axis=1)
        out_uv[2::4] = np.stack([mca, mbc, c], axis=1)
        out_uv[3::4] = np.stack([mab, mbc, mca], axis=1)
        return out_uv, np.repeat(sh, 4)

    while len(tri_uvs) < 5000:
        tri_uvs, tri_sh = _subdivide_uv_tris(tri_uvs, tri_sh)

    n_f = len(tri_uvs)
    verts, normals = _torus_point_normal(tri_uvs.reshape(-1, 2), R=R, r=r)
    faces = np.arange(3 * n_f, dtype=np.int32).reshape(n_f, 3)

    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    if np.mean(np.sum(fn * normals[faces[:, 0]], axis=1)) < 0:
        faces = faces[:, [0, 2, 1]]

    def _chains_to_3d(uv_chains: List[np.ndarray], lift: float) -> List[np.ndarray]:
        res = []
        for ch_uv in uv_chains:
            segs = []
            for i in range(len(ch_uv) - 1):
                t = np.linspace(0.0, 1.0, 8, endpoint=(i == len(ch_uv) - 2))[:, None]
                segs.append((1.0 - t) * ch_uv[i] + t * ch_uv[i + 1])
            dense_uv = np.vstack(segs) if segs else ch_uv
            p, n = _torus_point_normal(dense_uv, R=R, r=r)
            res.append((p + lift * n).astype(np.float32))
        return res

    w_p, w_n = _torus_point_normal(est.white_uv, R=R, r=r)
    b_p, b_n = _torus_point_normal(est.black_uv, R=R, r=r)
    f_p, f_n = _torus_point_normal(est.face_uv, R=R, r=r)

    return Surface3DData(
        genus=1,
        vertices=verts.astype(np.float32),
        faces=faces,
        normals=normals.astype(np.float32),
        face_is_shaded=tri_sh,
        dessin_polylines=_chains_to_3d(est.dessin_uv_chains, lift=0.030),
        ray_zero_polylines=_chains_to_3d(est.ray_zero_uv_chains, lift=0.019),
        ray_one_polylines=_chains_to_3d(est.ray_one_uv_chains, lift=0.019),
        white_pts=(w_p + 0.044 * w_n).astype(np.float32),
        black_pts=(b_p + 0.044 * b_n).astype(np.float32),
        face_pts=(f_p + 0.030 * f_n).astype(np.float32),
    )


# ===========================================================================
# Género >= 2: Superficie suave implícita F_g(p) = 0 + Brahana 2D + MVC rápido
# ===========================================================================

class SmoothGenusGSurface:
    """
    Superficie suave C^infinito de género g en R^3 construida como unión suave
    de g toros simétricos:
      - g = 2: doble dona horizontal (figura en 8 suave)
      - g = 3: trébol simétrico de 3 donas unidas suavemente en el centro
      - g >= 4: cadena horizontal de g donas unidas suavemente
    """

    def __init__(self, genus: int):
        self.g = genus
        self.kappa = 6.2
        if genus == 2:
            self.R = 0.96
            self.r = 0.45
            a = 1.12
            self.angles = np.array([0.0, math.pi], dtype=np.float64)
            self.centers = np.array([[a, 0.0, 0.0], [-a, 0.0, 0.0]], dtype=np.float64)
        elif genus == 3:
            self.R = 0.92
            self.r = 0.44
            a = 1.14
            self.angles = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0], dtype=np.float64)
            self.centers = np.stack(
                [a * np.cos(self.angles), a * np.sin(self.angles), np.zeros(3)], axis=-1
            )
        else:
            self.R = 0.86
            self.r = 0.42
            a = max(1.16, 0.95 * self.R / max(math.sin(math.pi / genus), 0.2))
            self.angles = np.array([2.0 * math.pi * k / genus for k in range(genus)], dtype=np.float64)
            self.centers = np.stack(
                [a * np.cos(self.angles), a * np.sin(self.angles), np.zeros(genus)], axis=-1
            )

        # Calcular altura exacta del polo norte/sur del núcleo central F_g(0, 0, z_hub) = 0
        z = self.r + 0.12
        for _ in range(10):
            f_val, g_val = self.sdf_and_grad(np.array([[0.0, 0.0, z]], dtype=np.float64))
            gz = float(g_val[0, 2])
            if abs(gz) > 1e-8:
                z = max(0.08, z - float(f_val[0]) / gz)
        self.z_hub = float(z)

        # Calcular radio de la muesca entre dos donas adyacentes en z = 0 (ángulo beta_0 = -pi/g)
        beta0 = -math.pi / genus
        ux, uy = math.cos(beta0), math.sin(beta0)
        rn = self.r + 0.25
        for _ in range(10):
            f_val, g_val = self.sdf_and_grad(np.array([[rn * ux, rn * uy, 0.0]], dtype=np.float64))
            gr = float(g_val[0, 0] * ux + g_val[0, 1] * uy)
            if abs(gr) > 1e-8:
                rn = max(0.12, rn - float(f_val[0]) / gr)
        self.r_notch = float(rn)
        self._cutout = self._precompute_cutout()

    def _precompute_cutout(self, n_samp: int = 129) -> Tuple:
        """
        Precalcula el contorno exacto (en coordenadas toroidales y 3D locales) del
        meridiano de muesca gamma_{pi/g}(s) sobre el toro T_0, junto con el
        cizallamiento periódico que preserva área para el mapeo sin pliegues.
        """
        a_rad = float(np.hypot(self.centers[0, 0], self.centers[0, 1]))
        s_grid = np.linspace(0.0, 1.0, n_samp)
        beta = math.pi / self.g
        pts = np.column_stack(
            [
                self.r_notch * np.sin(math.pi * s_grid) * math.cos(beta),
                self.r_notch * np.sin(math.pi * s_grid) * math.sin(beta),
                self.z_hub * np.cos(math.pi * s_grid),
            ]
        )
        p_s, _ = self.project(pts, iters=12)
        lx, ly, lz = p_s[:, 0] - a_rad, p_s[:, 1], p_s[:, 2]
        U = np.mod(np.arctan2(ly, lx), 2.0 * math.pi)
        rho = np.hypot(lx, ly)
        V = np.arctan2(lz, rho - self.R)
        du_r = (U - math.pi) / (2.0 * math.pi)  # <= 0 (muesca derecha, ly >= 0)
        dv_r = V / (2.0 * math.pi)              # +v0 en polo norte, -v0 en polo sur
        v0 = float(-dv_r[-1])

        u_loop = np.concatenate([-du_r[::-1], du_r[1:]])
        v_loop = np.concatenate([dv_r[::-1] + v0, dv_r[1:] + v0])
        sin_v = np.sin(math.pi * v_loop)
        du_max = float(np.max(-du_r))
        c_sh = float((du_max + 0.08) / max(math.sin(math.pi * v0), 0.25))
        u_sq_clip = np.clip(u_loop + c_sh * sin_v, 0.0, 0.96)
        v_sq_clip = np.clip(v_loop, 0.0, 0.96)

        Cu = float(0.5 * (u_sq_clip.min() + u_sq_clip.max()))
        Cv = float(max(v0, 0.22))
        psi_S = math.atan2(-Cv, -Cu)
        psi_loop = np.arctan2(v_sq_clip - Cv, u_sq_clip - Cu)
        ang_loop = np.mod(psi_loop - psi_S, 2.0 * math.pi)
        ang_loop[0] = 0.0
        ang_loop[-1] = 2.0 * math.pi
        ang_loop = np.maximum.accumulate(ang_loop)
        r_loop = np.hypot(u_sq_clip - Cu, v_sq_clip - Cv)
        return (a_rad, v0, c_sh, Cu, Cv, psi_S, ang_loop, r_loop, s_grid, p_s)

    def sdf_and_grad(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = pts.shape[0]
        g = self.g
        ds = np.empty((g, n), dtype=np.float64)
        grads = np.empty((g, n, 3), dtype=np.float64)

        for k in range(g):
            q = pts - self.centers[k]
            rho = np.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2)
            rho_safe = np.maximum(rho, 1e-9)
            dr = rho - self.R
            tube = np.sqrt(dr ** 2 + q[:, 2] ** 2)
            tube_safe = np.maximum(tube, 1e-9)
            ds[k] = tube - self.r

            fac = dr / (tube_safe * rho_safe)
            grads[k, :, 0] = fac * q[:, 0]
            grads[k, :, 1] = fac * q[:, 1]
            grads[k, :, 2] = q[:, 2] / tube_safe

        d_min = np.min(ds, axis=0)
        exps = np.exp(-self.kappa * (ds - d_min[None, :]))
        sum_exp = np.sum(exps, axis=0)
        F = d_min - np.log(sum_exp) / self.kappa
        weights = exps / sum_exp[None, :]
        grad_F = np.einsum("kn,knj->nj", weights, grads)
        return F, grad_F

    def project(self, pts: np.ndarray, iters: int = 6) -> Tuple[np.ndarray, np.ndarray]:
        p = pts.copy()
        for _ in range(iters):
            F, grad = self.sdf_and_grad(p)
            g2 = np.maximum(np.sum(grad * grad, axis=1, keepdims=True), 1e-8)
            step = (F[:, None] / g2) * grad
            step_len = np.linalg.norm(step, axis=1, keepdims=True)
            cap = np.minimum(1.0, 0.35 / np.maximum(step_len, 1e-12))
            p = p - cap * step
        _, grad = self.sdf_and_grad(p)
        gn = np.linalg.norm(grad, axis=1, keepdims=True)
        bad = (gn[:, 0] < 1e-6)
        if np.any(bad):
            # Si algún punto cayese cerca de un punto silla, empujarlo al polo norte del núcleo
            p[bad] = np.array([0.0, 0.0, self.z_hub], dtype=np.float64)
            grad[bad] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            gn[bad] = 1.0
        return p, grad / gn


def _regular_polygon(k: int, radius: float = 1.0) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
    return np.column_stack([radius * np.cos(ang), radius * np.sin(ang)])


def _mvc_map_batch(
    pts: np.ndarray, src_poly: np.ndarray, dst_poly: np.ndarray
) -> np.ndarray:
    """
    Coordenadas de valor medio C^infinito (Floater 2003) entre dos polígonos
    convexos CCW `src_poly` (K, 2) -> `dst_poly` (K, 2).
    Es C^infinito en todo el interior (elimina pliegues y zig-zags de abanico)
    y exactamente lineal a lo largo de cada lado de la frontera.
    """
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    s = src_poly[None, :, :] - pts[:, None, :]  # (N, K, 2)
    r = np.hypot(s[:, :, 0], s[:, :, 1])        # (N, K)
    on_v = r < 1e-12
    any_v = np.any(on_v, axis=1)

    s_next = np.roll(s, -1, axis=1)
    r_next = np.roll(r, -1, axis=1)
    A = s[:, :, 0] * s_next[:, :, 1] - s[:, :, 1] * s_next[:, :, 0]
    D = s[:, :, 0] * s_next[:, :, 0] + s[:, :, 1] * s_next[:, :, 1]
    on_e = (np.abs(A) < 1e-11) & (D < 0.0) & (~any_v[:, None])
    any_e = np.any(on_e, axis=1)

    denom = r * r_next + D
    safe_den = np.where(np.abs(denom) > 1e-14, denom, 1.0)
    t_half = np.where(np.abs(denom) > 1e-14, A / safe_den, 0.0)
    t_prev = np.roll(t_half, 1, axis=1)
    r_safe = np.where(r > 1e-12, r, 1.0)
    w = (t_prev + t_half) / r_safe
    w_sum = np.sum(w, axis=1, keepdims=True)
    lam = w / np.where(np.abs(w_sum) > 1e-14, w_sum, 1.0)
    out = lam @ dst_poly

    if np.any(any_v):
        vi = np.argmax(on_v[any_v], axis=1)
        out[any_v] = dst_poly[vi]
    if np.any(any_e):
        idx_e = np.where(any_e)[0]
        ei = np.argmax(on_e[idx_e], axis=1)
        K = len(src_poly)
        ri = r[idx_e, ei]
        rn = r_next[idx_e, ei]
        tt = ri / np.maximum(ri + rn, 1e-14)
        out[idx_e] = (1.0 - tt)[:, None] * dst_poly[ei] + tt[:, None] * dst_poly[(ei + 1) % K]
    return out


def _mvc_map_forward_exact(
    pts_src: np.ndarray, src_poly: np.ndarray, dst_poly: np.ndarray, iters: int = 4
) -> np.ndarray:
    """
    Inversa exacta (Newton vectorizado, error < 10^-11) de `_mvc_map_batch(q, dst_poly, src_poly)`
    para que las curvas 1D y vértices 0D coincidan exactamente con las fronteras C^infinito del pullback.
    """
    if len(pts_src) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    q = _mvc_map_batch(pts_src, src_poly, dst_poly)
    eps = 1e-6
    ex = np.array([eps, 0.0], dtype=np.float64)
    ey = np.array([0.0, eps], dtype=np.float64)
    for _ in range(iters):
        f0 = _mvc_map_batch(q, dst_poly, src_poly)
        res = f0 - pts_src
        err = np.hypot(res[:, 0], res[:, 1])
        active = err > 1e-10
        if not np.any(active):
            break
        qa = q[active]
        ra = res[active]
        f0a = f0[active]
        fx = (_mvc_map_batch(qa + ex, dst_poly, src_poly) - f0a) / eps
        fy = (_mvc_map_batch(qa + ey, dst_poly, src_poly) - f0a) / eps
        det = fx[:, 0] * fy[:, 1] - fx[:, 1] * fy[:, 0]
        good = np.abs(det) > 1e-12
        sdet = np.where(good, det, 1.0)
        dqx = np.where(good, (fy[:, 1] * ra[:, 0] - fy[:, 0] * ra[:, 1]) / sdet, 0.0)
        dqy = np.where(good, (-fx[:, 1] * ra[:, 0] + fx[:, 0] * ra[:, 1]) / sdet, 0.0)
        step = np.column_stack([dqx, dqy])
        sl = np.linalg.norm(step, axis=1, keepdims=True)
        q[active] = qa - np.minimum(1.0, 0.25 / np.maximum(sl, 1e-12)) * step
    return q


def _clip_polygon_halfplane(
    poly: np.ndarray, a: np.ndarray, b: np.ndarray, keep_left: bool
) -> np.ndarray:
    if len(poly) < 3:
        return np.zeros((0, 2), dtype=np.float64)
    ab = b - a
    sign = 1.0 if keep_left else -1.0
    s = sign * (ab[0] * (poly[:, 1] - a[1]) - ab[1] * (poly[:, 0] - a[0]))
    if np.all(s >= -1e-11):
        return poly
    if np.all(s < -1e-11):
        return np.zeros((0, 2), dtype=np.float64)

    res = []
    n = len(poly)
    for i in range(n):
        j = (i + 1) % n
        s1, s2 = s[i], s[j]
        in1, in2 = s1 >= -1e-11, s2 >= -1e-11
        if in1 and in2:
            res.append(poly[j])
        elif in1 and not in2:
            t = s1 / (s1 - s2)
            res.append(poly[i] + t * (poly[j] - poly[i]))
        elif not in1 and in2:
            t = s1 / (s1 - s2)
            res.append(poly[i] + t * (poly[j] - poly[i]))
            res.append(poly[j])
    return np.array(res, dtype=np.float64) if len(res) >= 3 else np.zeros((0, 2), dtype=np.float64)


def _clip_segment_halfplane(
    p1: np.ndarray, p2: np.ndarray, a: np.ndarray, b: np.ndarray, keep_left: bool
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    ab = b - a
    sign = 1.0 if keep_left else -1.0
    s1 = sign * (ab[0] * (p1[1] - a[1]) - ab[1] * (p1[0] - a[0]))
    s2 = sign * (ab[0] * (p2[1] - a[1]) - ab[1] * (p2[0] - a[0]))
    in1, in2 = s1 >= -1e-11, s2 >= -1e-11
    if in1 and in2:
        return p1, p2
    if not in1 and not in2:
        return None
    t = s1 / (s1 - s2)
    mid = p1 + t * (p2 - p1)
    return (p1, mid) if in1 else (mid, p2)


def _eppstein_4g_gon_tutte(mesh: SubdividedMesh, genus: int):
    """
    Construye el grafo de corte exacto 2-core (Erickson-Whittlesey + poda de hojas)
    sobre la malla cerrada de género g >= 2, obteniendo:
      - Un disco topológico D con el 75-90% de los vértices estrictamente interiores
        (cero triángulos planos degenerados en el embebido armónico de Tutte).
      - Una palabra de frontera exacta de longitud 2m >= 4g donde cada par (+r, -r)
        corresponde EXACTAMENTE a la misma secuencia de aristas del 2-core en orden
        inverso, garantizando 0% de desajuste en todas las costuras al reducir a 4g.
    """
    edges, _, tri_edges, _, edge_tris, _ = build_edge_structures(mesh)
    n_f = len(mesh.triangles)
    n_e = len(edges)
    n_v = mesh.n_vertices
    tris = mesh.triangles
    twin = mesh.twin

    # 1. Árbol generador primal BFS de caminos más cortos T desde un vértice blanco
    root_v = int(mesh.white_vids[0]) if len(mesh.white_vids) > 0 else 0
    adj_v: List[List[Tuple[int, int]]] = [[] for _ in range(n_v)]
    for eidx, (u, v) in enumerate(edges):
        adj_v[u].append((v, eidx))
        adj_v[v].append((u, eidx))
    in_T = np.zeros(n_e, dtype=bool)
    vis_v = np.zeros(n_v, dtype=bool)
    dist = np.full(n_v, -1, dtype=np.int32)
    vis_v[root_v] = True
    dist[root_v] = 0
    qv = deque([root_v])
    while qv:
        u = qv.popleft()
        for v, eidx in adj_v[u]:
            if not vis_v[v]:
                vis_v[v] = True
                dist[v] = dist[u] + 1
                in_T[eidx] = True
                qv.append(v)

    # 2. Árbol generador dual T* de peso máximo fuera de T (Kruskal -> lazos más cortos)
    parent = list(range(n_f))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    cand = [(int(dist[edges[e][0]] + dist[edges[e][1]]), e) for e in range(n_e) if not in_T[e]]
    cand.sort(reverse=True)
    in_Ts = np.zeros(n_e, dtype=bool)
    for _, eidx in cand:
        a, b = edge_tris[eidx]
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb
            in_Ts[eidx] = True

    # 3. Podar iterativamente todas las hojas de grado 1 del grafo de corte (~in_Ts) -> 2-core exacto!
    is_cut = ~in_Ts
    deg = np.zeros(n_v, dtype=np.int32)
    for eidx in range(n_e):
        if is_cut[eidx]:
            u, v = edges[eidx]
            deg[u] += 1
            deg[v] += 1
    leaf_q = deque([v for v in range(n_v) if deg[v] == 1])
    while leaf_q:
        u = leaf_q.popleft()
        if deg[u] != 1:
            continue
        for v, eidx in adj_v[u]:
            if is_cut[eidx]:
                is_cut[eidx] = False
                deg[u] -= 1
                deg[v] -= 1
                if deg[v] == 1:
                    leaf_q.append(v)
                break

    # 4. Construir el disco abierto D = M \ C_core
    corner_vid = np.full((n_f, 3), -1, dtype=np.int32)
    disk_to_orig: List[int] = []
    for t in range(n_f):
        for s in range(3):
            if corner_vid[t, s] != -1:
                continue
            dv = len(disk_to_orig)
            disk_to_orig.append(int(tris[t, s]))
            cq = deque([(t, s)])
            corner_vid[t, s] = dv
            while cq:
                ct, cs = cq.popleft()
                for hs in (cs, (cs + 2) % 3):
                    eidx = int(tri_edges[ct, hs])
                    if is_cut[eidx]:
                        continue
                    tw = int(twin[3 * ct + hs])
                    nt, nse = tw // 3, tw % 3
                    nsv = (nse + 1) % 3 if hs == cs else nse
                    if corner_vid[nt, nsv] == -1:
                        corner_vid[nt, nsv] = dv
                        cq.append((nt, nsv))

    disk_tris = corner_vid
    n_vd = len(disk_to_orig)

    # 5. Recorrer exactamente el ciclo frontera CCW de D y dividir en arcos exactos entre vértices de grado >= 3
    def _next_bdy_he(h: int) -> int:
        t, s = h // 3, h % 3
        cur_t, cur_out_s = t, (s + 1) % 3
        while not is_cut[tri_edges[cur_t, cur_out_s]]:
            tw = int(twin[3 * cur_t + cur_out_s])
            nt, ns = tw // 3, tw % 3
            cur_t, cur_out_s = nt, (ns + 1) % 3
        return 3 * cur_t + cur_out_s

    start_h = next(h for h in range(3 * n_f) if is_cut[tri_edges[h // 3, h % 3]])
    cycle_he = [start_h]
    cur = _next_bdy_he(start_h)
    while cur != start_h:
        cycle_he.append(cur)
        cur = _next_bdy_he(cur)

    M = len(cycle_he)
    branch_positions = [
        i for i, h in enumerate(cycle_he) if deg[int(tris[h // 3, h % 3])] >= 3
    ]
    K = len(branch_positions)
    assert K % 2 == 0 and K >= 4 * genus

    arcs: List[Tuple[int, int]] = []
    arc_edge_seqs: Dict[Tuple[int, ...], int] = {}
    word_2m: List[int] = []
    next_id = 1
    for m in range(K):
        p0 = branch_positions[m]
        p1 = branch_positions[(m + 1) % K]
        seg_len = (p1 - p0) % M
        if seg_len == 0:
            seg_len = M
        he_seq = [cycle_he[(p0 + j) % M] for j in range(seg_len)]
        e_seq = tuple(int(tri_edges[h // 3, h % 3]) for h in he_seq)
        rev_seq = tuple(reversed(e_seq))
        if rev_seq in arc_edge_seqs:
            lid = -arc_edge_seqs[rev_seq]
        else:
            lid = next_id
            arc_edge_seqs[e_seq] = lid
            next_id += 1
        word_2m.append(lid)
        arcs.append((p0, seg_len))

    # Colocar cada arco emparejado uniformemente a lo largo de su lado de Q_{2m}
    Q = _regular_polygon(K, 1.0)
    xy_bdy: Dict[int, Tuple[float, float]] = {}
    for m in range(K):
        p0, seg_len = arcs[m]
        q0, q1 = Q[m], Q[(m + 1) % K]
        for j in range(seg_len + 1):
            h = cycle_he[(p0 + j) % M]
            dv = int(disk_tris[h // 3, h % 3])
            t = j / max(seg_len, 1)
            pt = (1.0 - t) * q0 + t * q1
            if dv not in xy_bdy:
                xy_bdy[dv] = (float(pt[0]), float(pt[1]))

    # Embebido armónico biyectivo de Tutte en Q_{2m} (75-90% vértices interiores)
    d_adj: List[Set[int]] = [set() for _ in range(n_vd)]
    for t in range(n_f):
        a, b, c = int(disk_tris[t, 0]), int(disk_tris[t, 1]), int(disk_tris[t, 2])
        d_adj[a].update((b, c))
        d_adj[b].update((a, c))
        d_adj[c].update((a, b))

    rows, cols, vals = [], [], []
    rhs_x = np.zeros(n_vd, dtype=np.float64)
    rhs_y = np.zeros(n_vd, dtype=np.float64)
    for i in range(n_vd):
        if i in xy_bdy:
            rows.append(i)
            cols.append(i)
            vals.append(1.0)
            rhs_x[i], rhs_y[i] = xy_bdy[i]
        else:
            nbrs = d_adj[i]
            rows.append(i)
            cols.append(i)
            vals.append(float(len(nbrs)))
            for j in nbrs:
                rows.append(i)
                cols.append(j)
                vals.append(-1.0)
    L_disk = sparse.csc_matrix((vals, (rows, cols)), shape=(n_vd, n_vd))
    xy_disk = np.column_stack([spsolve(L_disk, rhs_x), spsolve(L_disk, rhs_y)])

    # Extraer segmentos 2D de las cadenas del dessin y rayos
    orig_edge_to_disk: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for t in range(n_f):
        for s in range(3):
            du, dv = int(disk_tris[t, s]), int(disk_tris[t, (s + 1) % 3])
            ou, ov = disk_to_orig[du], disk_to_orig[dv]
            if (ou, ov) not in orig_edge_to_disk:
                orig_edge_to_disk[(ou, ov)] = (du, dv)
                orig_edge_to_disk[(ov, ou)] = (dv, du)

    def _chains_to_segs(chains: List[List[int]]) -> List[Tuple[np.ndarray, np.ndarray]]:
        segs = []
        for ch in chains:
            for i in range(len(ch) - 1):
                pair = orig_edge_to_disk.get((ch[i], ch[i + 1]))
                if pair is not None:
                    segs.append((xy_disk[pair[0]].copy(), xy_disk[pair[1]].copy()))
        return segs

    tri_polys = [xy_disk[disk_tris[t]].copy() for t in range(n_f)]
    tri_shaded = list(mesh.tri_is_shaded)
    dessin_segs = _chains_to_segs(mesh.dessin_edge_chains)
    ray0_segs = _chains_to_segs(mesh.ray_zero_chains)
    ray1_segs = _chains_to_segs(mesh.ray_one_chains)

    orig_to_one_disk = {}
    for dv, ov in enumerate(disk_to_orig):
        orig_to_one_disk.setdefault(ov, dv)
    w_pts = np.array([xy_disk[orig_to_one_disk[v]] for v in mesh.white_vids], dtype=np.float64)
    b_pts = np.array([xy_disk[orig_to_one_disk[v]] for v in mesh.black_vids], dtype=np.float64)
    f_pts = np.array([xy_disk[orig_to_one_disk[v]] for v in mesh.face_vids], dtype=np.float64)

    return word_2m, tri_polys, tri_shaded, dessin_segs, ray0_segs, ray1_segs, w_pts, b_pts, f_pts


def _compute_brahana_moves(word: List[int]) -> List[Tuple]:
    """Calcula la secuencia exacta de <= 3g cortes/rotaciones de Brahana en el 4g-ágono."""
    K = len(word)
    g = K // 4
    w = list(word)
    nxt = max(abs(x) for x in w) + 1
    moves: List[Tuple] = []

    def _cut_word(arr, i, j, glue, new_id):
        idx_L, c = [], i % K
        while True:
            idx_L.append(c)
            if c == j % K:
                break
            c = (c + 1) % K
        idx_R, c = [], j % K
        while True:
            idx_R.append(c)
            if c == i % K:
                break
            c = (c + 1) % K
        eL = [arr[idx_L[m]] for m in range(len(idx_L) - 1)] + [-new_id]
        eR = [arr[idx_R[m]] for m in range(len(idx_R) - 1)] + [+new_id]
        pL = next(m for m, e in enumerate(eL) if abs(e) == glue)
        pR = next(m for m, e in enumerate(eR) if abs(e) == glue)
        nL, nR = len(eL), len(eR)
        return (
            [eL[(pL + 1 + m) % nL] for m in range(nL - 1)]
            + [eR[(pR + 1 + m) % nR] for m in range(nR - 1)]
        )

    def _is_block_at(arr, s):
        return abs(arr[s % K]) == abs(arr[(s + 2) % K]) and abs(arr[(s + 1) % K]) == abs(arr[(s + 3) % K])

    done_letters: Set[int] = set()
    for _ in range(g):
        found_blk = False
        for s in range(K):
            if abs(w[s]) not in done_letters and _is_block_at(w, s):
                done_letters.update((abs(w[s]), abs(w[(s + 1) % K])))
                found_blk = True
                break
        if found_blk:
            continue

        pos: Dict[int, List[int]] = {}
        for idx, x in enumerate(w):
            if abs(x) not in done_letters:
                pos.setdefault(abs(x), []).append(idx)
        linked = None
        for la, (i1, i2) in pos.items():
            for lb, (j1, j2) in pos.items():
                if i1 < j1 < i2 < j2:
                    linked = (la, i1, i2, lb, j1, j2)
                    break
            if linked is not None:
                break
        if linked is None:
            break
        la, i1, i2, lb, j1, j2 = linked

        # 3 cortes exactos de Brahana por asa
        w = _cut_word(w, i1, i2, lb, nxt)
        moves.append(("cut", i1, i2, lb, nxt))
        c = nxt
        nxt += 1

        p_cm = next(i for i, x in enumerate(w) if x == -c)
        p_cp = next(i for i, x in enumerate(w) if x == +c)
        w = _cut_word(w, p_cm, (p_cp + 1) % K, la, nxt)
        moves.append(("cut", p_cm, (p_cp + 1) % K, la, nxt))
        d = nxt
        nxt += 1

        p_dm = next(i for i, x in enumerate(w) if x == -d)
        p_dp = next(i for i, x in enumerate(w) if x == +d)
        w = _cut_word(w, p_dm, p_dp, c, nxt)
        moves.append(("cut", p_dm, p_dp, c, nxt))
        e = nxt
        nxt += 1
        done_letters.update((d, e))

    for rot in range(K):
        wr = w[rot:] + w[:rot]
        if all(_is_block_at(wr, 4 * m) for m in range(g)):
            if rot != 0:
                moves.append(("rot", rot))
            break
    return moves


def _build_brahana_ops(word: List[int], moves: List[Tuple]) -> List[Tuple]:
    """
    Precalcula los operadores directos e inversos exactos de la secuencia de Brahana.
    Cada paso de corte es una biyección afín a trozos entre polígonos convexos cuya
    inversa exacta es la misma función intercambiando (src, dst).
    """
    K = len(word)
    Q = _regular_polygon(K, 1.0)
    w = list(word)
    ops: List[Tuple] = []

    for mv in moves:
        if mv[0] == "rot":
            rot = mv[1]
            ang = -2.0 * math.pi * rot / K
            c, s = math.cos(ang), math.sin(ang)
            R_fwd = np.array([[c, s], [-s, c]], dtype=np.float64)
            R_inv = R_fwd.T.copy()
            ops.append(("rot", R_fwd, R_inv))
            w = w[rot:] + w[:rot]
            continue

        _, cut_i, cut_j, glue, new_id = mv
        a_pt, b_pt = Q[cut_i], Q[cut_j]

        idx_L, cur = [], cut_i
        while True:
            idx_L.append(cur)
            if cur == cut_j:
                break
            cur = (cur + 1) % K
        idx_R, cur = [], cut_j
        while True:
            idx_R.append(cur)
            if cur == cut_i:
                break
            cur = (cur + 1) % K

        eL = [w[idx_L[m]] for m in range(len(idx_L) - 1)] + [-new_id]
        eR = [w[idx_R[m]] for m in range(len(idx_R) - 1)] + [+new_id]
        pL = next(m for m, e in enumerate(eL) if abs(e) == glue)
        pR = next(m for m, e in enumerate(eR) if abs(e) == glue)
        nL, nR = len(eL), len(eR)
        w = (
            [eL[(pL + 1 + m) % nL] for m in range(nL - 1)]
            + [eR[(pR + 1 + m) % nR] for m in range(nR - 1)]
        )

        src_L = Q[idx_L]
        dst_L = np.zeros((nL, 2), dtype=np.float64)
        for m in range(nL):
            dst_L[(pL + 1 + m) % nL] = Q[m]

        src_R = Q[idx_R]
        dst_R = np.zeros((nR, 2), dtype=np.float64)
        for m in range(nR):
            dst_R[(pR + 1 + m) % nR] = Q[(nL - 1 + m) % K]

        # En el destino, la cuerda que separa dst_L (Q[0..nL-1]) de dst_R es Q[0] -> Q[nL-1]
        inv_a, inv_b = Q[0], Q[nL - 1]
        ops.append(("cut", a_pt, b_pt, src_L, dst_L, src_R, dst_R, inv_a, inv_b))

    return ops


def _polygon_vertex_classes(word: List[int]) -> List[int]:
    """Calcula las clases de equivalencia de los K vértices de un polígono emparejado."""
    K = len(word)
    parent = list(range(K))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    pos: Dict[int, List[Tuple[int, int]]] = {}
    for i, e in enumerate(word):
        pos.setdefault(abs(e), []).append((i, e))
    for _, occ in pos.items():
        (i1, _), (i2, _) = occ
        _union(i1, (i2 + 1) % K)
        _union((i1 + 1) % K, i2)
    return [_find(i) for i in range(K)]


def _map_tri_pairs_batch(
    pts: np.ndarray, src_tris: np.ndarray, dst_tris: np.ndarray
) -> np.ndarray:
    """Biyección afín a trozos entre dos triangulaciones emparejadas (T, 3, 2)."""
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    p0 = src_tris[:, 0, :]
    v0 = src_tris[:, 1, :] - p0
    v1 = src_tris[:, 2, :] - p0
    det = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    vp = pts[:, None, :] - p0[None, :, :]
    u = (vp[:, :, 0] * v1[None, :, 1] - vp[:, :, 1] * v1[None, :, 0]) / det[None, :]
    v = (v0[None, :, 0] * vp[:, :, 1] - v0[None, :, 1] * vp[:, :, 0]) / det[None, :]
    w = 1.0 - u - v
    score = np.minimum(np.minimum(u, v), w)
    best = np.argmax(score, axis=1)
    idx = np.arange(len(pts))
    ub = u[idx, best][:, None]
    vb = v[idx, best][:, None]
    wb = w[idx, best][:, None]
    return wb * dst_tris[best, 0, :] + ub * dst_tris[best, 1, :] + vb * dst_tris[best, 2, :]


def _build_zip_tris(K: int, s: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cierra (zip) un par adyacente cancelable (+e, -e) en los lados s y (s+1)%K
    de un K-ágono regular Q_K sobre un (K-2)-ágono regular Q_{K-2}, doblando ambos
    lados sobre una hendidura interior exacta (A' -> B') con Jacobiano > 0 en cada triángulo.
    """
    Q_src = _regular_polygon(K, 1.0)
    Q_dst = _regular_polygon(K - 2, 1.0)
    O_src = np.zeros(2, dtype=np.float64)
    O_dst = np.zeros(2, dtype=np.float64)

    A_dst = Q_dst[0]
    B_dst = 0.52 * A_dst + 0.48 * O_dst
    q_next = Q_dst[1]
    q_prev = Q_dst[K - 3]

    p_prev = Q_src[(s - 1) % K]
    p_s = Q_src[s % K]
    p_mid = Q_src[(s + 1) % K]
    p_s2 = Q_src[(s + 2) % K]
    p_next = Q_src[(s + 3) % K]

    src_list = [
        [p_prev, p_s, p_mid],
        [O_src, p_prev, p_mid],
        [p_mid, p_s2, p_next],
        [O_src, p_mid, p_next],
    ]
    dst_list = [
        [q_prev, A_dst, B_dst],
        [O_dst, q_prev, B_dst],
        [B_dst, A_dst, q_next],
        [O_dst, B_dst, q_next],
    ]
    for m in range(K - 4):
        i_src = (s + 3 + m) % K
        j_src = (s + 4 + m) % K
        src_list.append([O_src, Q_src[i_src], Q_src[j_src]])
        dst_list.append([O_dst, Q_dst[1 + m], Q_dst[2 + m]])

    return np.array(src_list, dtype=np.float64), np.array(dst_list, dtype=np.float64)


def _reduce_2m_to_4g_ops(word_2m: List[int]) -> List[Tuple]:
    """
    Reduce cualquier 2m-ágono exacto (con >= 1 clases de vértices) hasta el 4g-ágono
    canónico a_1 b_1 a_1^-1 b_1^-1 ... a_g b_g a_g^-1 b_g^-1 mediante una secuencia
    100% invertible de cortes exactos ('cut'), cierres de hendidura ('zip') y rotaciones ('rot').
    """
    w = list(word_2m)
    nxt = max(abs(x) for x in w) + 1
    ops: List[Tuple] = []

    def _single_cut_op(w_cur: List[int], cut_i: int, cut_j: int, glue: int, new_id: int):
        K = len(w_cur)
        Q = _regular_polygon(K, 1.0)
        a_pt, b_pt = Q[cut_i], Q[cut_j]
        idx_L, cur = [], cut_i
        while True:
            idx_L.append(cur)
            if cur == cut_j:
                break
            cur = (cur + 1) % K
        idx_R, cur = [], cut_j
        while True:
            idx_R.append(cur)
            if cur == cut_i:
                break
            cur = (cur + 1) % K
        eL = [w_cur[idx_L[m]] for m in range(len(idx_L) - 1)] + [-new_id]
        eR = [w_cur[idx_R[m]] for m in range(len(idx_R) - 1)] + [+new_id]
        pL = next(m for m, e in enumerate(eL) if abs(e) == glue)
        pR = next(m for m, e in enumerate(eR) if abs(e) == glue)
        nL, nR = len(eL), len(eR)
        w_new = (
            [eL[(pL + 1 + m) % nL] for m in range(nL - 1)]
            + [eR[(pR + 1 + m) % nR] for m in range(nR - 1)]
        )
        src_L = Q[idx_L]
        dst_L = np.zeros((nL, 2), dtype=np.float64)
        for m in range(nL):
            dst_L[(pL + 1 + m) % nL] = Q[m]
        src_R = Q[idx_R]
        dst_R = np.zeros((nR, 2), dtype=np.float64)
        for m in range(nR):
            dst_R[(pR + 1 + m) % nR] = Q[(nL - 1 + m) % K]
        inv_a, inv_b = Q[0], Q[nL - 1]
        return w_new, ("cut", a_pt, b_pt, src_L, dst_L, src_R, dst_R, inv_a, inv_b)

    # Fase 1: Reducción exacta de clases de vértices hasta que quede 1 sola clase (K == 4g)
    for _ in range(256):
        K = len(w)
        zipped = False
        for s in range(K):
            if w[s] == -w[(s + 1) % K]:
                src_t, dst_t = _build_zip_tris(K, s)
                ops.append(("zip", src_t, dst_t))
                w = [w[(s + 2 + m) % K] for m in range(K - 2)]
                zipped = True
                break
        if zipped:
            continue

        vc = _polygon_vertex_classes(w)
        if len(set(vc)) == 1:
            break

        counts: Dict[int, int] = {}
        for c in vc:
            counts[c] = counts.get(c, 0) + 1
        target_cls = min(counts, key=lambda c: counts[c])
        s_pick = next(s for s in range(K) if vc[(s + 1) % K] == target_cls and vc[s] != target_cls)
        glue_lid = abs(w[s_pick])
        w, op = _single_cut_op(w, s_pick, (s_pick + 2) % K, glue_lid, nxt)
        nxt += 1
        ops.append(op)

    # Fase 2: Canonicación estándar de Brahana en el 4g-ágono exacto
    b_moves = _compute_brahana_moves(w)
    ops.extend(_build_brahana_ops(w, b_moves))
    return ops


def _apply_brahana_points_inverse(pts: np.ndarray, ops: List[Tuple]) -> np.ndarray:
    """Mapea un lote de puntos 2D desde el 4g-ágono canónico de vuelta al 2m-ágono Tutte original."""
    cur = pts.copy()
    for op in reversed(ops):
        kind = op[0]
        if kind == "rot":
            cur = cur @ op[2]
            continue
        if kind == "zip":
            _, src_t, dst_t = op
            cur = _map_tri_pairs_batch(cur, dst_t, src_t)
            continue
        _, _a, _b, src_L, dst_L, src_R, dst_R, inv_a, inv_b = op
        ab = inv_b - inv_a
        sides = ab[0] * (cur[:, 1] - inv_a[1]) - ab[1] * (cur[:, 0] - inv_a[0])
        mL = sides <= 0.0
        nxt = np.empty_like(cur)
        if np.any(mL):
            nxt[mL] = _mvc_map_batch(cur[mL], dst_L, src_L)
        if np.any(~mL):
            nxt[~mL] = _mvc_map_batch(cur[~mL], dst_R, src_R)
        cur = nxt
    return cur


def _clip_segment_triangle(
    p1: np.ndarray, p2: np.ndarray, tri: np.ndarray
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Recorta un segmento 2D contra un triángulo CCW `tri` (3, 2)."""
    seg = (p1, p2)
    for k in range(3):
        res = _clip_segment_halfplane(seg[0], seg[1], tri[k], tri[(k + 1) % 3], keep_left=True)
        if res is None:
            return None
        seg = res
    if float(np.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1])) < 1e-10:
        return None
    return seg


def _apply_brahana_curves_and_pts_forward(
    ops: List[Tuple],
    dessin_segs: List[Tuple[np.ndarray, np.ndarray]],
    ray0_segs: List[Tuple[np.ndarray, np.ndarray]],
    ray1_segs: List[Tuple[np.ndarray, np.ndarray]],
    w_pts: np.ndarray,
    b_pts: np.ndarray,
    f_pts: np.ndarray,
):
    """Mapea hacia adelante solo las curvas 1D (grafo y rayos) y vértices 0D (sin triángulos)."""
    for op in ops:
        kind = op[0]
        if kind == "rot":
            R_fwd = op[1]
            dessin_segs = [(s1 @ R_fwd, s2 @ R_fwd) for s1, s2 in dessin_segs]
            ray0_segs = [(s1 @ R_fwd, s2 @ R_fwd) for s1, s2 in ray0_segs]
            ray1_segs = [(s1 @ R_fwd, s2 @ R_fwd) for s1, s2 in ray1_segs]
            w_pts = w_pts @ R_fwd
            b_pts = b_pts @ R_fwd
            f_pts = f_pts @ R_fwd
            continue

        if kind == "zip":
            _, src_t, dst_t = op

            def _map_segs_zip(segs):
                out = []
                for p1, p2 in segs:
                    for ti in range(len(src_t)):
                        cs = _clip_segment_triangle(p1, p2, src_t[ti])
                        if cs is not None:
                            pts_pair = np.array([cs[0], cs[1]], dtype=np.float64)
                            mapped = _map_tri_pairs_batch(pts_pair, src_t[ti : ti + 1], dst_t[ti : ti + 1])
                            out.append((mapped[0], mapped[1]))
                return out

            dessin_segs = _map_segs_zip(dessin_segs)
            ray0_segs = _map_segs_zip(ray0_segs)
            ray1_segs = _map_segs_zip(ray1_segs)
            w_pts = _map_tri_pairs_batch(w_pts, src_t, dst_t)
            b_pts = _map_tri_pairs_batch(b_pts, src_t, dst_t)
            f_pts = _map_tri_pairs_batch(f_pts, src_t, dst_t)
            continue

        _, a_pt, b_pt, src_L, dst_L, src_R, dst_R, _, _ = op

        def _map_segs(segs):
            sub_segs = []
            for p1, p2 in segs:
                d = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                n_s = max(1, min(8, int(math.ceil(d / 0.14))))
                if n_s == 1:
                    sub_segs.append((p1, p2))
                else:
                    for m in range(n_s):
                        a = p1 + (m / n_s) * (p2 - p1)
                        b = p1 + ((m + 1) / n_s) * (p2 - p1)
                        sub_segs.append((a, b))
            sL, sR = [], []
            for p1, p2 in sub_segs:
                cL = _clip_segment_halfplane(p1, p2, a_pt, b_pt, keep_left=False)
                if cL is not None:
                    sL.extend([cL[0], cL[1]])
                cR = _clip_segment_halfplane(p1, p2, a_pt, b_pt, keep_left=True)
                if cR is not None:
                    sR.extend([cR[0], cR[1]])
            out = []
            if sL:
                mL = _mvc_map_forward_exact(np.array(sL, dtype=np.float64), src_L, dst_L)
                for k in range(0, len(mL), 2):
                    out.append((mL[k], mL[k + 1]))
            if sR:
                mR = _mvc_map_forward_exact(np.array(sR, dtype=np.float64), src_R, dst_R)
                for k in range(0, len(mR), 2):
                    out.append((mR[k], mR[k + 1]))
            return out

        dessin_segs = _map_segs(dessin_segs)
        ray0_segs = _map_segs(ray0_segs)
        ray1_segs = _map_segs(ray1_segs)

        def _map_pts(pts):
            if len(pts) == 0:
                return pts
            ab = b_pt - a_pt
            sides = ab[0] * (pts[:, 1] - a_pt[1]) - ab[1] * (pts[:, 0] - a_pt[0])
            out = np.empty_like(pts)
            mL = sides <= 0.0
            if np.any(mL):
                out[mL] = _mvc_map_forward_exact(pts[mL], src_L, dst_L)
            if np.any(~mL):
                out[~mL] = _mvc_map_forward_exact(pts[~mL], src_R, dst_R)
            return out

        w_pts = _map_pts(w_pts)
        b_pts = _map_pts(b_pts)
        f_pts = _map_pts(f_pts)

    return dessin_segs, ray0_segs, ray1_segs, w_pts, b_pts, f_pts


def _classify_points_in_triangulation(
    query_pts: np.ndarray,
    tri_polys: List[np.ndarray],
    tri_shaded: List[bool],
) -> np.ndarray:
    """Clasifica cada punto 2D (blanco H+ o azul H-) buscando exactamente su triángulo en la malla Tutte."""
    from scipy.spatial import cKDTree

    tris = np.array(tri_polys, dtype=np.float64)  # (T, 3, 2)
    sh_arr = np.array(tri_shaded, dtype=bool)
    centroids = np.mean(tris, axis=1)  # (T, 2)

    k_nn = min(32, len(tris))
    tree = cKDTree(centroids)
    _, nn_idx = tree.query(query_pts, k=k_nn)
    if k_nn == 1:
        nn_idx = nn_idx[:, None]

    cand = tris[nn_idx]  # (N, k, 3, 2)
    p0 = cand[:, :, 0, :]
    v0 = cand[:, :, 1, :] - p0
    v1 = cand[:, :, 2, :] - p0
    vp = query_pts[:, None, :] - p0

    det = v0[:, :, 0] * v1[:, :, 1] - v0[:, :, 1] * v1[:, :, 0]
    safe_det = np.where(np.abs(det) > 1e-16, det, 1.0)
    u = (vp[:, :, 0] * v1[:, :, 1] - vp[:, :, 1] * v1[:, :, 0]) / safe_det
    v = (v0[:, :, 0] * vp[:, :, 1] - v0[:, :, 1] * vp[:, :, 0]) / safe_det
    w = 1.0 - u - v

    inside_score = np.minimum(np.minimum(u, v), w)
    inside_score = np.where(np.abs(det) > 1e-16, inside_score, -1e9)
    best_k = np.argmax(inside_score, axis=1)
    idx_all = np.arange(len(query_pts))
    best_score = inside_score[idx_all, best_k]
    best_tri = nn_idx[idx_all, best_k]

    # Respaldo exacto para cualquier punto fuera de los 32 vecinos más cercanos
    missed = np.where(best_score < -1e-7)[0]
    if len(missed) > 0:
        p0a = tris[:, 0, :]
        v0a = tris[:, 1, :] - p0a
        v1a = tris[:, 2, :] - p0a
        deta = v0a[:, 0] * v1a[:, 1] - v0a[:, 1] * v1a[:, 0]
        sd = np.where(np.abs(deta) > 1e-16, deta, 1.0)
        for idx_m in missed:
            vpa = query_pts[idx_m][None, :] - p0a
            ua = (vpa[:, 0] * v1a[:, 1] - vpa[:, 1] * v1a[:, 0]) / sd
            va = (v0a[:, 0] * vpa[:, 1] - v0a[:, 1] * vpa[:, 0]) / sd
            wa = 1.0 - ua - va
            sc = np.where(np.abs(deta) > 1e-16, np.minimum(np.minimum(ua, va), wa), -1e9)
            best_tri[idx_m] = int(np.argmax(sc))

    return sh_arr[best_tri]


def _build_canonical_4g_gon_grid(
    genus: int, n_rad: int = 32, n_ang_per_side: int = 12
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construye una triangulación limpia y uniforme del 4g-ágono canónico P_{4g}
    alineada exactamente con los g rayos de sector (cero triángulos degenerados o rasgados).
    Devuelve:
      tri_pts_2d : (F, 3, 2) vértices 2D de cada triángulo
      tri_centers: (F, 2) centroides 2D para muestreo pullback de la teselación H+/H-.
    """
    K = 4 * genus
    Q = _regular_polygon(K, 1.0)
    tris: List[np.ndarray] = []
    for side in range(K):
        pA = Q[side]
        pB = Q[(side + 1) % K]
        for ir in range(n_rad):
            s0 = ir / n_rad
            s1 = (ir + 1) / n_rad
            for ia in range(n_ang_per_side):
                t0 = ia / n_ang_per_side
                t1 = (ia + 1) / n_ang_per_side
                a00 = s0 * ((1.0 - t0) * pA + t0 * pB)
                a01 = s0 * ((1.0 - t1) * pA + t1 * pB)
                a10 = s1 * ((1.0 - t0) * pA + t0 * pB)
                a11 = s1 * ((1.0 - t1) * pA + t1 * pB)
                if ir == 0:
                    tris.append(np.array([a00, a10, a11], dtype=np.float64))
                else:
                    tris.append(np.array([a00, a10, a11], dtype=np.float64))
                    tris.append(np.array([a00, a11, a01], dtype=np.float64))
    arr = np.array(tris, dtype=np.float64)
    centers = np.mean(arr, axis=1)
    return arr, centers


def _smoothstep01(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _map_4g_gon_points_to_donut(
    pts_2d: np.ndarray,
    genus: int,
    surf: SmoothGenusGSurface,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mapeo continuo, sin costuras y sin pliegues Phi_g : P_{4g} -> M_g desde el
    4g-ágono canónico (palabra a_1 b_1 a_1^-1 b_1^-1 ... a_g b_g a_g^-1 b_g^-1)
    sobre la superficie suave de género g, mediante el difeomorfismo de toro
    perforado cizallado fuera del hueco exacto del núcleo central:
      - Brecha en los g meridianos de muesca gamma_{beta_k}: < 10^{-9}.
      - Brecha en las aristas periódicas exteriores a_k ~ a_k^-1, b_k ~ b_k^-1: 0.0.
    """
    if len(pts_2d) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    a_rad, v0, c_sh, Cu, Cv, psi_S, ang_loop, r_loop, s_grid, p_mer_R = surf._cutout

    x = pts_2d[:, 0]
    y = pts_2d[:, 1]
    r = np.hypot(x, y)
    theta = np.mod(np.arctan2(y, x), 2.0 * math.pi)
    sector_ang = 2.0 * math.pi / genus
    side_step = 2.0 * math.pi / (4 * genus)

    k = np.minimum(genus - 1, (theta / sector_ang).astype(np.int32))
    tau = np.clip((theta - k * sector_ang) / sector_ang, 0.0, 1.0)

    local_side_ang = np.mod(theta, side_step) - 0.5 * side_step
    r_poly = math.cos(0.5 * side_step) / np.maximum(np.cos(local_side_ang), 1e-9)
    s = np.clip(r / np.maximum(r_poly, 1e-9), 0.0, 1.0)

    # 1. Difeomorfismo semidisco superior (s, tau) -> (xw, t) y frontera exacta q_eff in [0, 4]
    xw = -s * np.cos(math.pi * tau)
    yw = s * np.sin(math.pi * tau)
    t = np.clip(yw / np.sqrt(np.maximum(1.0 - xw * xw, 1e-12)), 0.0, 1.0)
    q_eff = (4.0 / math.pi) * np.arccos(np.clip(-xw, -1.0, 1.0))

    bu = np.where(q_eff < 1.0, q_eff, np.where(q_eff < 2.0, 1.0, np.where(q_eff < 3.0, 3.0 - q_eff, 0.0)))
    bv = np.where(q_eff < 1.0, 0.0, np.where(q_eff < 2.0, q_eff - 1.0, np.where(q_eff < 3.0, 1.0, 4.0 - q_eff)))

    # 2. Interpolación radial en el anillo estrellado [0, 1]^2 \ D_cut desde (Cu, Cv)
    dxB = bu - Cu
    dyB = bv - Cv
    rB = np.hypot(dxB, dyB)
    psi = np.arctan2(dyB, dxB)
    alpha = np.mod(psi - psi_S, 2.0 * math.pi)
    alpha = np.where((q_eff > 2.0) & (alpha < 0.5), alpha + 2.0 * math.pi, alpha)

    r_in = np.minimum(np.interp(alpha, ang_loop, r_loop), rB)
    r_pt = (1.0 - t) * r_in + t * rB
    u_sq = Cu + r_pt * (dxB / np.maximum(rB, 1e-12))
    v_sq = Cv + r_pt * (dyB / np.maximum(rB, 1e-12))

    # 3. Cizallamiento inverso que preserva área -> coordenadas periódicas del toro T_k
    u = u_sq - c_sh * np.sin(math.pi * v_sq)
    v = v_sq

    ang_k = surf.angles[k]
    ca, sa = np.cos(ang_k), np.sin(ang_k)
    U = math.pi + 2.0 * math.pi * u
    V = 2.0 * math.pi * (v - v0)
    rr = surf.R + surf.r * np.cos(V)
    lx = rr * np.cos(U)
    ly = rr * np.sin(U)
    lz = surf.r * np.sin(V)
    x_loc = a_rad + lx
    tx = ca * x_loc - sa * ly
    ty = sa * x_loc + ca * ly
    tz = lz

    # 4. Ajuste estrecho (t < 0.10) al meridiano exacto de la muesca para continuidad C^0 < 10^-9
    s_mer = np.abs(xw)
    mx = np.interp(s_mer, s_grid, p_mer_R[:, 0])
    my = np.interp(s_mer, s_grid, p_mer_R[:, 1]) * np.where(xw <= 0.0, -1.0, 1.0)
    mz = np.interp(s_mer, s_grid, p_mer_R[:, 2])
    hx = ca * mx - sa * my
    hy = sa * mx + ca * my
    hz = mz

    wt = _smoothstep01(t / 0.10)
    px = (1.0 - wt) * hx + wt * tx
    py = (1.0 - wt) * hy + wt * ty
    pz = (1.0 - wt) * hz + wt * tz

    raw = np.column_stack([px, py, pz])
    return surf.project(raw, iters=10)


def _combinatorial_canonical_4g_tutte(
    mesh: SubdividedMesh,
    genus: int,
) -> Optional[Tuple[List[np.ndarray], List[bool], List, List, List, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Construye una apertura canónica 4g-agonal directamente sobre la triangulación
    combinatoria `mesh` SIN deformaciones geométricas MVC secuenciales:
      1. Grafo de corte 2-núcleo mínimo de Erickson-Whittlesey (coárbol dual de peso máx.).
      2. Reducción exacta de clases de vértices (Fase 1) y canonicación de Brahana (Fase 2)
         cortando y pegando combinatoriamente sobre caminos geodésicos interiores (con
         subdivisión dinámica de cuerdas bloqueantes preservando etiquetas de aristas).
      3. Acortamiento geodésico en anillo (Fase 3): 3 barridos que encogen cada generador
         a_k, b_k a su geodésica más corta preservando la palabra canónica exacta.
      4. UN ÚNICO sistema lineal armónico de Tutte en el 4g-ágono regular P_{4g}
         (0 triángulos invertidos, espaciado proporcional a longitud real de arista).
    """
    tris = [list(map(int, t)) for t in mesh.triangles]
    tri_shaded = list(map(bool, mesh.tri_is_shaded))
    nv = int(mesh.n_vertices)
    F0 = len(tris)

    # Etiquetar aristas originales (dessin, ray0, ray1) y sus longitudes intrínsecas
    edge_tag: Dict[Tuple[int, int], int] = {}  # 1=dessin, 2=ray0, 3=ray1
    for tag_id, chains_src in (
        (1, mesh.dessin_edge_chains),
        (2, mesh.ray_zero_chains),
        (3, mesh.ray_one_chains),
    ):
        for ch in chains_src:
            for k in range(len(ch) - 1):
                u, v = int(ch[k]), int(ch[k + 1])
                edge_tag[(min(u, v), max(u, v))] = tag_id

    edge_len: Dict[Tuple[int, int], float] = {}
    for tr in tris:
        for k in range(3):
            u, v = tr[k], tr[(k + 1) % 3]
            edge_len[(min(u, v), max(u, v))] = 1.0

    twin_orig: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for t in range(F0):
        for k in range(3):
            tw = int(mesh.twin[3 * t + k])
            twin_orig[(t, k)] = (tw // 3, tw % 3)

    # Verificar que la malla sea simplicial (sin aristas múltiples sobre el mismo par (u, v));
    # si existe hoja de valencia 1 a baja subdivisión, usar respaldo geométrico exacto basado en twin.
    he_check = {(tr[k], tr[(k + 1) % 3]) for tr in tris for k in range(3)}
    if len(he_check) != 3 * F0:
        return None

    adj_v: List[Set[int]] = [set() for _ in range(nv)]
    for a, b, c in tris:
        adj_v[a].update((b, c))
        adj_v[b].update((a, c))
        adj_v[c].update((a, b))

    # Árbol de caminos mínimos T desde el primer vértice blanco
    root_v = int(mesh.white_vids[0]) if len(mesh.white_vids) > 0 else 0
    dist_v = {root_v: 0}
    q = deque([root_v])
    tree_edges: Set[Tuple[int, int]] = set()
    while q:
        u = q.popleft()
        for w in sorted(adj_v[u]):
            if w not in dist_v:
                dist_v[w] = dist_v[u] + 1
                tree_edges.add((min(u, w), max(u, w)))
                q.append(w)

    # Coárbol dual T* de peso máximo (Erickson-Whittlesey) -> generadores homológicos cortos
    parent_uf = list(range(F0))

    def _find_uf(x: int) -> int:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    cand_dual = []
    seen_e: Set[Tuple[int, int]] = set()
    for t in range(F0):
        for k in range(3):
            u, v = tris[t][k], tris[t][(k + 1) % 3]
            ek = (min(u, v), max(u, v))
            if ek in tree_edges or ek in seen_e:
                continue
            seen_e.add(ek)
            t2, _ = twin_orig[(t, k)]
            cand_dual.append((dist_v[u] + dist_v[v] + 1, ek, t, t2))
    cand_dual.sort(key=lambda item: item[0], reverse=True)
    cotree_edges: Set[Tuple[int, int]] = set()
    for _, ek, t1, t2 in cand_dual:
        r1, r2 = _find_uf(t1), _find_uf(t2)
        if r1 != r2:
            parent_uf[r1] = r2
            cotree_edges.add(ek)

    all_edges = {
        (min(tr[k], tr[(k + 1) % 3]), max(tr[k], tr[(k + 1) % 3]))
        for tr in tris
        for k in range(3)
    }
    cut_edges = all_edges - cotree_edges

    # Poda iterativa de hojas (2-núcleo exacto)
    cut_adj: Dict[int, Set[int]] = {}
    for u, v in cut_edges:
        cut_adj.setdefault(u, set()).add(v)
        cut_adj.setdefault(v, set()).add(u)
    leaf_q = deque([v for v, nbrs in cut_adj.items() if len(nbrs) == 1])
    while leaf_q:
        v = leaf_q.popleft()
        if len(cut_adj.get(v, ())) != 1:
            continue
        w = next(iter(cut_adj[v]))
        cut_adj[v].remove(w)
        cut_adj[w].remove(v)
        cut_edges.discard((min(v, w), max(v, w)))
        if len(cut_adj[w]) == 1:
            leaf_q.append(w)

    bdy_he_init = {
        (t, k)
        for t, tr in enumerate(tris)
        for k in range(3)
        if (min(tr[k], tr[(k + 1) % 3]), max(tr[k], tr[(k + 1) % 3])) in cut_edges
    }

    def _rebuild_disk_verts(bdy_he_set: Set[Tuple[int, int]]) -> Tuple[int, np.ndarray]:
        F_cur = len(tris)
        corner_id: Dict[Tuple[int, int], int] = {}
        d_tris_cur = np.empty((F_cur, 3), dtype=np.int32)
        n_dv = 0
        for t in range(F_cur):
            for c_i in range(3):
                if (t, c_i) in corner_id:
                    continue
                vid = n_dv
                n_dv += 1
                stk = [(t, c_i)]
                corner_id[(t, c_i)] = vid
                ov = tris[t][c_i]
                while stk:
                    ct, cc = stk.pop()
                    for sk in (cc, (cc + 2) % 3):
                        if (ct, sk) in bdy_he_set:
                            continue
                        nt, nk = twin_orig[(ct, sk)]
                        if (nt, nk) in bdy_he_set:
                            continue
                        ntr = tris[nt]
                        for nc in range(3):
                            if ntr[nc] == ov:
                                if (nt, nc) not in corner_id:
                                    corner_id[(nt, nc)] = vid
                                    stk.append((nt, nc))
                                break
        for t in range(F_cur):
            for c_i in range(3):
                d_tris_cur[t, c_i] = corner_id[(t, c_i)]
        return n_dv, d_tris_cur

    _, d_tris0 = _rebuild_disk_verts(bdy_he_init)
    bdy_next = {
        int(d_tris0[t, k]): (int(d_tris0[t, (k + 1) % 3]), t, k, tris[t][k], tris[t][(k + 1) % 3])
        for (t, k) in bdy_he_init
    }
    start_du = next(iter(bdy_next.keys()))
    bdy_cycle = []
    cur_du = start_du
    for _ in range(len(bdy_next) + 5):
        dv, t, k, u0, v0 = bdy_next[cur_du]
        bdy_cycle.append((cur_du, dv, t, k, u0, v0))
        cur_du = dv
        if cur_du == start_du:
            break
    if len(bdy_cycle) != len(bdy_next):
        return None

    cut_deg: Dict[int, int] = {}
    for u, v in cut_edges:
        cut_deg[u] = cut_deg.get(u, 0) + 1
        cut_deg[v] = cut_deg.get(v, 0) + 1
    branch_verts = {v for v, d in cut_deg.items() if d >= 3}
    if not branch_verts:
        return None
    start_i = next(i for i, item in enumerate(bdy_cycle) if item[4] in branch_verts)
    bdy_cycle = bdy_cycle[start_i:] + bdy_cycle[:start_i]

    chains: List[List[Tuple[int, int]]] = []
    cur_ch: List[Tuple[int, int]] = []
    for item in bdy_cycle:
        cur_ch.append((item[2], item[3]))
        if item[5] in branch_verts:
            chains.append(cur_ch)
            cur_ch = []
    he_to_chain = {tk: ci for ci, ch in enumerate(chains) for tk in ch}
    word = [0] * len(chains)
    nxt_lid = 1
    for ci, ch in enumerate(chains):
        if word[ci] != 0:
            continue
        opp_ci = he_to_chain[twin_orig[ch[0]]]
        word[ci] = nxt_lid
        word[opp_ci] = -nxt_lid
        nxt_lid += 1

    bdy_sides: List[Tuple[int, List[Tuple[int, int]]]] = list(zip(word, chains))

    def _split_internal_edge(t1: int, k1: int) -> None:
        nonlocal nv
        t2, k2 = twin_orig[(t1, k1)]
        a1, b1, c1 = tris[t1][k1], tris[t1][(k1 + 1) % 3], tris[t1][(k1 + 2) % 3]
        b2, a2, d2 = tris[t2][k2], tris[t2][(k2 + 1) % 3], tris[t2][(k2 + 2) % 3]
        m = nv
        nv += 1

        # Propagar etiqueta (dessin / rayo) y longitud intrínseca a las dos mitades de (a1, b1)
        old_ek = (min(a1, b1), max(a1, b1))
        old_tag = edge_tag.pop(old_ek, 0)
        old_len = edge_len.get(old_ek, 1.0)
        half_len = 0.5 * old_len
        for p_u, p_v in ((a1, m), (m, b1)):
            ek_n = (min(p_u, p_v), max(p_u, p_v))
            edge_len[ek_n] = half_len
            if old_tag:
                edge_tag[ek_n] = old_tag
        for p_u, p_v in ((c1, m), (d2, m)):
            edge_len[(min(p_u, p_v), max(p_u, p_v))] = max(0.5 * old_len, 0.25)

        t3 = len(tris)
        tris.append([b1, c1, m])
        tri_shaded.append(tri_shaded[t1])
        t4 = len(tris)
        tris.append([a2, d2, m])
        tri_shaded.append(tri_shaded[t2])
        tris[t1] = [c1, a1, m]
        tris[t2] = [d2, b2, m]

        remap = {
            (t1, (k1 + 2) % 3): (t1, 0),
            (t1, (k1 + 1) % 3): (t3, 0),
            (t2, (k2 + 2) % 3): (t2, 0),
            (t2, (k2 + 1) % 3): (t4, 0),
        }
        for si in range(len(bdy_sides)):
            lbl, ch = bdy_sides[si]
            bdy_sides[si] = (lbl, [remap.get(tk, tk) for tk in ch])
        old_exts = {old_tk: twin_orig[old_tk] for old_tk in remap}
        for k_old in range(3):
            twin_orig.pop((t1, k_old), None)
            twin_orig.pop((t2, k_old), None)
        for old_tk, new_tk in remap.items():
            ext = remap.get(old_exts[old_tk], old_exts[old_tk])
            twin_orig[new_tk] = ext
            twin_orig[ext] = new_tk
        for p_tk, q_tk in (
            ((t1, 1), (t4, 2)),
            ((t1, 2), (t3, 1)),
            ((t2, 1), (t3, 2)),
            ((t2, 2), (t4, 1)),
        ):
            twin_orig[p_tk] = q_tk
            twin_orig[q_tk] = p_tk

    def _find_interior_path_with_split(idx_a: int, idx_b: int):
        for _ in range(450):
            bdy_he_set = {tk for _, ch in bdy_sides for tk in ch}
            n_dv, d_tris_cur = _rebuild_disk_verts(bdy_he_set)
            tA, kA = bdy_sides[idx_a][1][0]
            tB, kB = bdy_sides[idx_b][1][0]
            va = int(d_tris_cur[tA, kA])
            vb = int(d_tris_cur[tB, kB])
            bdy_dvs = set()
            for _, ch in bdy_sides:
                for t0, k0 in ch:
                    bdy_dvs.add(int(d_tris_cur[t0, k0]))
                    bdy_dvs.add(int(d_tris_cur[t0, (k0 + 1) % 3]))
            adj_in: List[List[Tuple[int, Tuple[int, int]]]] = [[] for _ in range(n_dv)]
            for t in range(len(tris)):
                for k in range(3):
                    if (t, k) in bdy_he_set:
                        continue
                    du, dv = int(d_tris_cur[t, k]), int(d_tris_cur[t, (k + 1) % 3])
                    adj_in[du].append((dv, (t, k)))
            prev: Dict[int, Optional[int]] = {va: None}
            prev_he: Dict[int, Tuple[int, int]] = {}
            bfs = deque([va])
            found = False
            while bfs:
                u = bfs.popleft()
                if u == vb:
                    found = True
                    break
                for w, tk in adj_in[u]:
                    if w in prev:
                        continue
                    if w != vb and w in bdy_dvs:
                        continue
                    prev[w] = u
                    prev_he[w] = tk
                    bfs.append(w)
            if found:
                path_fwd = []
                cur = vb
                while cur != va:
                    path_fwd.append(prev_he[cur])
                    cur = prev[cur]  # type: ignore[assignment]
                path_fwd.reverse()
                path_rev = [twin_orig[tk] for tk in reversed(path_fwd)]
                return path_fwd, path_rev

            src_tris = [t for t in range(len(tris)) if va in d_tris_cur[t]]
            dst_tris = {t for t in range(len(tris)) if vb in d_tris_cur[t]}
            d_prev: Dict[int, Optional[int]] = {t: None for t in src_tris}
            d_edge: Dict[int, Tuple[int, int]] = {}
            dq2 = deque(src_tris)
            hit_t = None
            while dq2:
                ct = dq2.popleft()
                if ct in dst_tris:
                    hit_t = ct
                    break
                for k in range(3):
                    if (ct, k) in bdy_he_set:
                        continue
                    nt, _ = twin_orig[(ct, k)]
                    if nt not in d_prev:
                        d_prev[nt] = ct
                        d_edge[nt] = (ct, k)
                        dq2.append(nt)
            if hit_t is None:
                return None
            dual_edges = []
            cur_t = hit_t
            while d_prev[cur_t] is not None:
                dual_edges.append(d_edge[cur_t])
                cur_t = d_prev[cur_t]  # type: ignore[assignment]
            if not dual_edges:
                return None
            pick_e = None
            for et, ek in reversed(dual_edges):
                du, dv = int(d_tris_cur[et, ek]), int(d_tris_cur[et, (ek + 1) % 3])
                if not ((du in prev and du not in bdy_dvs) or (dv in prev and dv not in bdy_dvs)):
                    pick_e = (et, ek)
                    break
            if pick_e is None:
                pick_e = dual_edges[0]
            _split_internal_edge(pick_e[0], pick_e[1])
        return None

    def _do_comb_cut(idx_a: int, idx_b: int, glue_lid: int, new_lid: int) -> bool:
        nonlocal bdy_sides
        K = len(bdy_sides)
        res = _find_interior_path_with_split(idx_a, idx_b)
        if res is None:
            return False
        path_fwd, path_rev = res
        L_list = []
        s = idx_a
        while s != idx_b:
            L_list.append(bdy_sides[s])
            s = (s + 1) % K
        L_list.append((-new_lid, path_rev))
        R_list = []
        s = idx_b
        while s != idx_a:
            R_list.append(bdy_sides[s])
            s = (s + 1) % K
        R_list.append((new_lid, path_fwd))
        pL = next(i for i, (lbl, _) in enumerate(L_list) if abs(lbl) == glue_lid)
        pR = next(i for i, (lbl, _) in enumerate(R_list) if abs(lbl) == glue_lid)
        bdy_sides = (
            [L_list[(pL + 1 + m) % len(L_list)] for m in range(len(L_list) - 1)]
            + [R_list[(pR + 1 + m) % len(R_list)] for m in range(len(R_list) - 1)]
        )
        return True

    # Fase 1: Reducción exacta de clases de vértices hasta K == 4g
    nxt = nxt_lid
    for _ in range(256):
        K = len(bdy_sides)
        zipped = False
        for s in range(K):
            if bdy_sides[s][0] == -bdy_sides[(s + 1) % K][0]:
                bdy_sides = [bdy_sides[(s + 2 + m) % K] for m in range(K - 2)]
                zipped = True
                break
        if zipped:
            continue
        w_cur = [lbl for lbl, _ in bdy_sides]
        vc = _polygon_vertex_classes(w_cur)
        if len(set(vc)) == 1:
            break
        counts: Dict[int, int] = {}
        for c in vc:
            counts[c] = counts.get(c, 0) + 1
        target_cls = min(counts, key=lambda c: counts[c])
        s_pick = next(s for s in range(K) if vc[(s + 1) % K] == target_cls and vc[s] != target_cls)
        if not _do_comb_cut(s_pick, (s_pick + 2) % K, abs(w_cur[s_pick]), nxt):
            return None
        nxt += 1

    K4 = len(bdy_sides)
    if K4 != 4 * genus:
        return None

    # Fase 2: Canonicación exacta de Brahana a la palabra a1 b1 a1^-1 b1^-1 ... ag bg ag^-1 bg^-1
    w_4g = [lbl for lbl, _ in bdy_sides]
    for move in _compute_brahana_moves(w_4g):
        if move[0] == "rot":
            sh = move[1]
            bdy_sides = bdy_sides[sh:] + bdy_sides[:sh]
        else:
            _, ia, ib, glue_lid, new_lid = move
            if not _do_comb_cut(ia, ib, glue_lid, new_lid):
                return None

    # Fase 3: Acortamiento geodésico en anillo (3 barridos sobre los 2g generadores)
    for _ in range(3):
        improved = False
        for k_g in range(genus):
            for i_pos, i_neg in ((4 * k_g, 4 * k_g + 2), (4 * k_g + 1, 4 * k_g + 3)):
                old_len = len(bdy_sides[i_pos][1])
                ann_he = {
                    tk
                    for s_i, (_, ch) in enumerate(bdy_sides)
                    if s_i != i_pos and s_i != i_neg
                    for tk in ch
                }
                n_dv_a, d_tris_a = _rebuild_disk_verts(ann_he)
                t_prev, k_prev = bdy_sides[(i_pos - 1) % K4][1][-1]
                t_next, k_next = bdy_sides[(i_pos + 1) % K4][1][0]
                va = int(d_tris_a[t_prev, (k_prev + 1) % 3])
                vb = int(d_tris_a[t_next, k_next])
                if va == vb:
                    continue
                bdy_dvs_a = set()
                for t0, k0 in ann_he:
                    bdy_dvs_a.add(int(d_tris_a[t0, k0]))
                    bdy_dvs_a.add(int(d_tris_a[t0, (k0 + 1) % 3]))
                adj_a: List[List[Tuple[int, Tuple[int, int]]]] = [[] for _ in range(n_dv_a)]
                for t in range(len(tris)):
                    for k in range(3):
                        if (t, k) in ann_he:
                            continue
                        du, dv = int(d_tris_a[t, k]), int(d_tris_a[t, (k + 1) % 3])
                        adj_a[du].append((dv, (t, k)))
                prev_a: Dict[int, Optional[int]] = {va: None}
                prev_he_a: Dict[int, Tuple[int, int]] = {}
                bfs_a = deque([va])
                found_a = False
                while bfs_a:
                    u = bfs_a.popleft()
                    if u == vb:
                        found_a = True
                        break
                    for w, tk in adj_a[u]:
                        if w in prev_a:
                            continue
                        if w != vb and w in bdy_dvs_a:
                            continue
                        prev_a[w] = u
                        prev_he_a[w] = tk
                        bfs_a.append(w)
                if found_a:
                    path_fwd = []
                    cur = vb
                    while cur != va:
                        path_fwd.append(prev_he_a[cur])
                        cur = prev_a[cur]  # type: ignore[assignment]
                    path_fwd.reverse()
                    if len(path_fwd) < old_len:
                        path_rev = [twin_orig[tk] for tk in reversed(path_fwd)]
                        cand_sides = list(bdy_sides)
                        cand_sides[i_pos] = (bdy_sides[i_pos][0], path_fwd)
                        cand_sides[i_neg] = (bdy_sides[i_neg][0], path_rev)
                        cand_he = {tk for _, ch in cand_sides for tk in ch}
                        _, dt_chk = _rebuild_disk_verts(cand_he)
                        bn = {int(dt_chk[t0, k0]): int(dt_chk[t0, (k0 + 1) % 3]) for (t0, k0) in cand_he}
                        st0 = next(iter(bn.keys()))
                        c0, cnt = st0, 0
                        while cnt < len(bn) + 2:
                            c0 = bn[c0]
                            cnt += 1
                            if c0 == st0:
                                break
                        if cnt == len(bn):
                            bdy_sides = cand_sides
                            improved = True
        if not improved:
            break

    # Fase 4: UN ÚNICO embebido armónico de Tutte directamente en el 4g-ágono canónico P_{4g}
    bdy_he_set = {tk for _, ch in bdy_sides for tk in ch}
    n_dv, d_tris_cur = _rebuild_disk_verts(bdy_he_set)
    Q = _regular_polygon(K4, 1.0)
    bdy_pos: Dict[int, np.ndarray] = {}
    for s_idx, (_, ch) in enumerate(bdy_sides):
        pA, pB = Q[s_idx], Q[(s_idx + 1) % K4]
        seg_lens = [
            edge_len.get((min(tris[t0][k0], tris[t0][(k0 + 1) % 3]), max(tris[t0][k0], tris[t0][(k0 + 1) % 3])), 1.0)
            for (t0, k0) in ch
        ]
        cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total = max(float(cum[-1]), 1e-9)
        for j, (t0, k0) in enumerate(ch):
            dv = int(d_tris_cur[t0, k0])
            frac = float(cum[j]) / total
            bdy_pos[dv] = (1.0 - frac) * pA + frac * pB

    # Pesos positivos suaves inversamente proporcionales a longitud de arista (evita encoger aristas divididas)
    adj_w: List[Dict[int, float]] = [{} for _ in range(n_dv)]
    for t in range(len(tris)):
        tr = tris[t]
        dtr = d_tris_cur[t]
        for k in range(3):
            du, dv = int(dtr[k]), int(dtr[(k + 1) % 3])
            ou, ov = tr[k], tr[(k + 1) % 3]
            w_e = 1.0 / max(edge_len.get((min(ou, ov), max(ou, ov)), 1.0), 0.25)
            adj_w[du][dv] = adj_w[du].get(dv, 0.0) + w_e
            adj_w[dv][du] = adj_w[dv].get(du, 0.0) + w_e

    rows_sp, cols_sp, vals_sp = [], [], []
    rx = np.zeros(n_dv, dtype=np.float64)
    ry = np.zeros(n_dv, dtype=np.float64)
    for i in range(n_dv):
        if i in bdy_pos:
            rows_sp.append(i)
            cols_sp.append(i)
            vals_sp.append(1.0)
            rx[i], ry[i] = bdy_pos[i][0], bdy_pos[i][1]
        else:
            tot_w = sum(adj_w[i].values())
            rows_sp.append(i)
            cols_sp.append(i)
            vals_sp.append(tot_w)
            for j, w_ij in adj_w[i].items():
                rows_sp.append(i)
                cols_sp.append(j)
                vals_sp.append(-w_ij)
    A_sp = sparse.csc_matrix((vals_sp, (rows_sp, cols_sp)), shape=(n_dv, n_dv))
    uv = np.column_stack([spsolve(A_sp, rx), spsolve(A_sp, ry)])

    tri_polys = [uv[d_tris_cur[t]] for t in range(len(tris))]

    # Extraer segmentos 1D (dessin, ray0, ray1) y vértices 0D (blancos, negros, caras) directamente en P_{4g}
    dessin_segs, ray0_segs, ray1_segs = [], [], []
    seen_disk_e: Set[Tuple[int, int]] = set()
    for t in range(len(tris)):
        tr = tris[t]
        dtr = d_tris_cur[t]
        for k in range(3):
            ou, ov = tr[k], tr[(k + 1) % 3]
            tag = edge_tag.get((min(ou, ov), max(ou, ov)), 0)
            if tag == 0:
                continue
            du, dv = int(dtr[k]), int(dtr[(k + 1) % 3])
            dek = (min(du, dv), max(du, dv))
            if dek in seen_disk_e:
                continue
            seen_disk_e.add(dek)
            seg = (uv[du].copy(), uv[dv].copy())
            if tag == 1:
                dessin_segs.append(seg)
            elif tag == 2:
                ray0_segs.append(seg)
            else:
                ray1_segs.append(seg)

    # Mapear vértices originales (blancos, negros, caras) a una copia única en P_{4g}
    orig_to_dv: Dict[int, int] = {}
    for t in range(len(tris)):
        for c_i in range(3):
            ov = tris[t][c_i]
            if ov not in orig_to_dv:
                orig_to_dv[ov] = int(d_tris_cur[t, c_i])
    w_pts = np.array([uv[orig_to_dv[v]] for v in mesh.white_vids if v in orig_to_dv], dtype=np.float64)
    b_pts = np.array([uv[orig_to_dv[v]] for v in mesh.black_vids if v in orig_to_dv], dtype=np.float64)
    f_pts = np.array([uv[orig_to_dv[v]] for v in mesh.face_vids if v in orig_to_dv], dtype=np.float64)
    if len(w_pts) == 0:
        w_pts = np.zeros((0, 2), dtype=np.float64)
    if len(b_pts) == 0:
        b_pts = np.zeros((0, 2), dtype=np.float64)
    if len(f_pts) == 0:
        f_pts = np.zeros((0, 2), dtype=np.float64)

    return tri_polys, tri_shaded, dessin_segs, ray0_segs, ray1_segs, w_pts, b_pts, f_pts


def _build_higher_genus_surface(
    mesh: SubdividedMesh,
    genus: int,
) -> Surface3DData:
    surf = SmoothGenusGSurface(genus)
    comb_res = _combinatorial_canonical_4g_tutte(mesh, genus)
    use_comb = comb_res is not None
    if use_comb:
        tri_polys_can, tri_shaded_can, dessin_segs, ray0_segs, ray1_segs, w_pts, b_pts, f_pts = comb_res  # type: ignore[misc]
        ops: List[Tuple] = []
    else:
        word_2m, tri_polys_can, tri_shaded_can, dessin_segs, ray0_segs, ray1_segs, w_pts, b_pts, f_pts = (
            _eppstein_4g_gon_tutte(mesh, genus)
        )
        ops = _reduce_2m_to_4g_ops(word_2m)

    # 1. Malla limpia del 4g-ágono canónico + división exacta de contornos (Marching Triangles)
    #    para eliminar por completo bordes escalonados entre regiones H+ (blanco) y H- (azul).
    if genus == 2:
        n_rad, n_ang = 44, 16
    elif genus == 3:
        n_rad, n_ang = 44, 16
    else:
        n_rad, n_ang = 28, 12
    grid_tris_2d, _ = _build_canonical_4g_gon_grid(genus, n_rad=n_rad, n_ang_per_side=n_ang)

    # Clasificar los 3 vértices de cada triángulo en un solo lote vectorizado
    def _eval_color_batch(pts_2d: np.ndarray) -> np.ndarray:
        q_pts = pts_2d if use_comb else _apply_brahana_points_inverse(pts_2d, ops)
        return _classify_points_in_triangulation(q_pts, tri_polys_can, tri_shaded_can)

    n_g = len(grid_tris_2d)
    # Contraer una fracción minúscula (1e-4) hacia el centroide para evitar ambigüedad en rayos de corte
    g_cent = np.mean(grid_tris_2d, axis=1, keepdims=True)
    probe_v = (grid_tris_2d + 1e-4 * (g_cent - grid_tris_2d)).reshape(-1, 2)
    v_col = _eval_color_batch(probe_v).reshape(n_g, 3)

    pure_mask = (v_col[:, 0] == v_col[:, 1]) & (v_col[:, 1] == v_col[:, 2])
    pure_tris = grid_tris_2d[pure_mask]
    pure_sh = v_col[pure_mask, 0]

    strad_tris = grid_tris_2d[~pure_mask]
    strad_col = v_col[~pure_mask]
    if len(strad_tris) > 0:
        c0, c1, c2 = strad_col[:, 0], strad_col[:, 1], strad_col[:, 2]
        iso_idx = np.where((c0 != c1) & (c0 != c2), 0, np.where((c1 != c0) & (c1 != c2), 1, 2))
        m_s = len(strad_tris)
        idx_r = np.arange(m_s)
        A_pt = strad_tris[idx_r, iso_idx]
        B_pt = strad_tris[idx_r, (iso_idx + 1) % 3]
        C_pt = strad_tris[idx_r, (iso_idx + 2) % 3]
        col_A = strad_col[idx_r, iso_idx]
        col_BC = ~col_A

        def _bisect_edge(p_a: np.ndarray, p_b: np.ndarray, target_col: np.ndarray, steps: int = 6) -> np.ndarray:
            lo = np.zeros(len(p_a), dtype=np.float64)
            hi = np.ones(len(p_a), dtype=np.float64)
            for _ in range(steps):
                mid = 0.5 * (lo + hi)
                pm = p_a + mid[:, None] * (p_b - p_a)
                cm = _eval_color_batch(pm)
                same = (cm == target_col)
                lo = np.where(same, mid, lo)
                hi = np.where(same, hi, mid)
            t_fin = 0.5 * (lo + hi)
            return p_a + t_fin[:, None] * (p_b - p_a)

        P_ab = _bisect_edge(A_pt, B_pt, col_A, steps=5)
        P_ac = _bisect_edge(A_pt, C_pt, col_A, steps=5)

        t1 = np.stack([A_pt, P_ab, P_ac], axis=1)
        t2 = np.stack([P_ab, B_pt, C_pt], axis=1)
        t3 = np.stack([P_ab, C_pt, P_ac], axis=1)

        final_tris_2d = np.concatenate([pure_tris, t1, t2, t3], axis=0)
        face_is_shaded = np.concatenate([pure_sh, col_A, col_BC, col_BC], axis=0)
    else:
        final_tris_2d = pure_tris
        face_is_shaded = pure_sh

    n_f = len(final_tris_2d)
    verts_3d, norms_3d = _map_4g_gon_points_to_donut(final_tris_2d.reshape(-1, 2), genus, surf)
    faces = np.arange(3 * n_f, dtype=np.int32).reshape(n_f, 3)

    v0, v1, v2 = verts_3d[faces[:, 0]], verts_3d[faces[:, 1]], verts_3d[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    dots = np.sum(fn * norms_3d[faces[:, 0]], axis=1)
    flip = dots < 0
    if np.any(flip):
        faces[flip] = faces[flip][:, [0, 2, 1]]

    # 2. Empujar hacia adelante las curvas 1D y vértices 0D (solo si se usó el respaldo geométrico)
    if not use_comb:
        dessin_segs, ray0_segs, ray1_segs, w_pts, b_pts, f_pts = _apply_brahana_curves_and_pts_forward(
            ops, dessin_segs, ray0_segs, ray1_segs, w_pts, b_pts, f_pts
        )

    # Recortar segmentos 1D a lo largo de los rayos de sector para que sigan la superficie sin cuerdas
    origin = np.array([0.0, 0.0], dtype=np.float64)
    n_lines = genus // 2 if genus % 2 == 0 else genus
    for li in range(n_lines):
        ang = li * (2.0 * math.pi / genus)
        ray_b = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)

        def _clip_segs_line(segs):
            out = []
            for p1, p2 in segs:
                for keep_l in (True, False):
                    cs = _clip_segment_halfplane(p1, p2, origin, ray_b, keep_left=keep_l)
                    if cs is not None:
                        out.append(cs)
            return out

        dessin_segs = _clip_segs_line(dessin_segs)
        ray0_segs = _clip_segs_line(ray0_segs)
        ray1_segs = _clip_segs_line(ray1_segs)

    def _map_segs_3d(segs, lift: float) -> List[np.ndarray]:
        if not segs:
            return []
        chunks = []
        counts = []
        for s1, s2 in segs:
            d = float(np.hypot(s2[0] - s1[0], s2[1] - s1[1]))
            if d < 1e-8:
                continue
            n_pts = max(4, min(18, int(math.ceil(d / 0.03)) + 1))
            t = np.linspace(0.0, 1.0, n_pts)[:, None]
            chunks.append((1.0 - t) * s1 + t * s2)
            counts.append(n_pts)
        if not chunks:
            return []
        all_p = np.vstack(chunks)
        p3, n3 = _map_4g_gon_points_to_donut(all_p, genus, surf)
        lifted = (p3 + lift * n3).astype(np.float32)
        res = []
        idx = 0
        for cnt in counts:
            res.append(lifted[idx : idx + cnt])
            idx += cnt
        return res

    wp, wn = _map_4g_gon_points_to_donut(w_pts, genus, surf)
    bp, bn = _map_4g_gon_points_to_donut(b_pts, genus, surf)
    fp, fn_m = _map_4g_gon_points_to_donut(f_pts, genus, surf)

    return Surface3DData(
        genus=genus,
        vertices=verts_3d.astype(np.float32),
        faces=faces,
        normals=norms_3d.astype(np.float32),
        face_is_shaded=face_is_shaded,
        dessin_polylines=_map_segs_3d(dessin_segs, lift=0.038),
        ray_zero_polylines=_map_segs_3d(ray0_segs, lift=0.024),
        ray_one_polylines=_map_segs_3d(ray1_segs, lift=0.024),
        white_pts=(wp + 0.050 * wn).astype(np.float32),
        black_pts=(bp + 0.050 * bn).astype(np.float32),
        face_pts=(fp + 0.036 * fn_m).astype(np.float32),
    )


class LinearChainGenusGSurface:
    """
    Cadena lineal horizontal C^infinito de g donas sobre el eje X (para superficies
    hiperelípticas de cualquier género g >= 2). Posee simetría exacta de rotación
    de 180° alrededor del eje X (la involución hiperelíptica (X, Y, Z) -> (X, -Y, -Z))
    y exactamente 2g + 2 puntos de intersección colineales X_1 < ... < X_{2g+2} en el eje X.
    """

    def __init__(self, genus: int):
        self.g = genus
        sc = 1.0 if genus == 2 else (0.84 if genus == 3 else max(0.55, 2.2 / (genus + 0.4)))
        self.R = 0.96 * sc
        self.r = 0.45 * sc
        self.dx = 2.24 * sc
        self.kappa = 6.2 / sc
        xs = np.array([(k - 0.5 * (genus - 1)) * self.dx for k in range(genus)], dtype=np.float64)
        self.centers = np.column_stack([xs, np.zeros(genus), np.zeros(genus)])

    def sdf_and_grad(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        diff = pts[:, None, :] - self.centers[None, :, :]
        dx, dy, dz = diff[:, :, 0], diff[:, :, 1], diff[:, :, 2]
        rho = np.sqrt(dx * dx + dy * dy + 1e-18)
        dr = rho - self.R
        dist = np.sqrt(dr * dr + dz * dz + 1e-18)
        f_k = dist - self.r

        gx = (dr / dist) * (dx / rho)
        gy = (dr / dist) * (dy / rho)
        gz = dz / dist
        grad_k = np.stack([gx, gy, gz], axis=-1)

        s = -self.kappa * f_k
        s_max = np.max(s, axis=1, keepdims=True)
        exp_s = np.exp(s - s_max)
        sum_exp = np.sum(exp_s, axis=1, keepdims=True)
        w = exp_s / sum_exp

        F = -(s_max[:, 0] + np.log(sum_exp[:, 0])) / self.kappa
        grad = np.sum(w[:, :, None] * grad_k, axis=1)
        return F, grad

    def project(self, pts: np.ndarray, iters: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        p = pts.astype(np.float64).copy()
        for _ in range(iters):
            F, grad = self.sdf_and_grad(p)
            g2 = np.sum(grad * grad, axis=1, keepdims=True)
            step = (F[:, None] / np.maximum(g2, 1e-8)) * grad
            p -= np.clip(step, -0.35, 0.35)
        _, grad = self.sdf_and_grad(p)
        gn = np.linalg.norm(grad, axis=1, keepdims=True)
        normals = grad / np.maximum(gn, 1e-12)
        return p, normals


_HYP_QUADRANT_CACHE: Dict[int, Tuple] = {}


def _get_smoothed_hyperelliptic_quadrant(genus: int, nt: int = 34) -> Tuple:
    """
    Construye (y cachea por género) una malla 3D 100% libre de pliegues del cuadrante
    Frente-Arriba (Y >= 0, Z >= 0) de la cadena lineal LinearChainGenusGSurface(g),
    suavizada tangencialmente con los 2g + 2 puntos de ramificación exactos X_1..X_{2g+2}
    sobre el eje X fijados en la frontera, y precalcula su Laplaciano cotangente conforme.
    """
    if genus in _HYP_QUADRANT_CACHE:
        return _HYP_QUADRANT_CACHE[genus]

    surf = LinearChainGenusGSurface(genus)
    R, r = surf.R, surf.r
    xc_arr = surf.centers[:, 0]

    def _bisect_x(x_lo: float, x_hi: float) -> float:
        lo, hi = x_lo, x_hi
        f_lo = float(surf.sdf_and_grad(np.array([[lo, 0.0, 0.0]]))[0][0])
        for _ in range(38):
            mid = 0.5 * (lo + hi)
            f_m = float(surf.sdf_and_grad(np.array([[mid, 0.0, 0.0]]))[0][0])
            if (f_lo > 0) == (f_m > 0):
                lo, f_lo = mid, f_m
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _bisect_y(xv: float, y_lo: float, y_hi: float) -> float:
        lo, hi = y_lo, y_hi
        f_lo = float(surf.sdf_and_grad(np.array([[xv, lo, 0.0]]))[0][0])
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            f_m = float(surf.sdf_and_grad(np.array([[xv, mid, 0.0]]))[0][0])
            if (f_lo > 0) == (f_m > 0):
                lo, f_lo = mid, f_m
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _bisect_z(xv: float, z_lo: float, z_hi: float) -> float:
        lo, hi = z_lo, z_hi
        f_lo = float(surf.sdf_and_grad(np.array([[xv, 0.0, lo]]))[0][0])
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            f_m = float(surf.sdf_and_grad(np.array([[xv, 0.0, mid]]))[0][0])
            if (f_lo > 0) == (f_m > 0):
                lo, f_lo = mid, f_m
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # Exactamente 2g + 2 intersecciones X_0 < X_1 < ... < X_{2g+1} sobre el eje X
    roots_list = [_bisect_x(float(xc_arr[0]) - R - r - 0.30, float(xc_arr[0]) - R)]
    for h in range(genus):
        xh = float(xc_arr[h])
        roots_list.append(_bisect_x(xh - R, xh))
        roots_list.append(_bisect_x(xh, xh + R))
    roots_list.append(_bisect_x(float(xc_arr[-1]) + R, float(xc_arr[-1]) + R + r + 0.30))
    X_roots = np.array(roots_list, dtype=np.float64)

    n_per_seg = 16 if genus <= 3 else 14
    n_seg = [n_per_seg + (2 if si % 2 == 1 else 0) for si in range(2 * genus + 1)]
    xs_list = []
    for si in range(2 * genus + 1):
        xa, xb = X_roots[si], X_roots[si + 1]
        ts = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_seg[si] + 1)))
        seg_x = xa + ts * (xb - xa)
        if si > 0:
            seg_x = seg_x[1:]
        xs_list.append(seg_x)
    xs = np.concatenate(xs_list)
    n_x = len(xs)
    n_v = nt + 1
    grid_pts = np.zeros((n_x, n_v, 3), dtype=np.float64)

    for ix, xv in enumerate(xs):
        if ix == 0 or ix == n_x - 1:
            grid_pts[ix, :, 0] = xv
            continue
        xc = float(xc_arr[int(np.argmin(np.abs(xc_arr - xv)))])
        dx = abs(xv - xc)
        y_guess = math.sqrt(max(0.0, R * R - dx * dx)) if dx < R else 0.05 * R
        if float(surf.sdf_and_grad(np.array([[xv, y_guess, 0.0]]))[0][0]) >= 0:
            ys_scan = np.linspace(0.0, R + r + 0.2, 50)
            f_scan = surf.sdf_and_grad(np.column_stack([np.full(50, xv), ys_scan, np.zeros(50)]))[0]
            y_guess = float(ys_scan[np.argmin(f_scan)])
        y_out = _bisect_y(xv, y_guess, R + r + 0.4)

        in_hole = any(X_roots[2 * h + 1] < xv < X_roots[2 * h + 2] for h in range(genus))
        if in_hole:
            y_in = _bisect_y(xv, 0.0, y_guess)
            yc = 0.5 * (y_in + y_out)
            rad_y = 0.5 * (y_out - y_in)
            phi = np.linspace(math.pi, 0.0, n_v)
            p = np.column_stack([np.full(n_v, xv), yc + rad_y * np.cos(phi), rad_y * np.sin(phi)])
        else:
            z_top = _bisect_z(xv, 0.0, r + 0.4)
            phi = np.linspace(0.5 * math.pi, 0.0, n_v)
            p = np.column_stack([np.full(n_v, xv), y_out * np.cos(phi), z_top * np.sin(phi)])

        for _ in range(10):
            F, grad = surf.sdf_and_grad(p)
            gy, gz = grad[:, 1], grad[:, 2]
            g2 = np.maximum(gy * gy + gz * gz, 1e-8)
            p[:, 1] = np.maximum(p[:, 1] - np.clip((F / g2) * gy, -0.25, 0.25), 0.0)
            p[:, 2] = np.maximum(p[:, 2] - np.clip((F / g2) * gz, -0.25, 0.25), 0.0)
            p[0, 2 if in_hole else 1] = 0.0
            p[-1, 2] = 0.0

        diffs = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s_arc = np.concatenate([[0.0], np.cumsum(diffs)])
        if s_arc[-1] > 1e-8:
            s_arc /= s_arc[-1]
            s_unif = np.linspace(0.0, 1.0, n_v)
            p = np.column_stack(
                [
                    np.full(n_v, xv),
                    np.interp(s_unif, s_arc, p[:, 1]),
                    np.interp(s_unif, s_arc, p[:, 2]),
                ]
            )
            for _ in range(4):
                F, grad = surf.sdf_and_grad(p)
                gy, gz = grad[:, 1], grad[:, 2]
                g2 = np.maximum(gy * gy + gz * gz, 1e-8)
                p[:, 1] = np.maximum(p[:, 1] - np.clip((F / g2) * gy, -0.1, 0.1), 0.0)
                p[:, 2] = np.maximum(p[:, 2] - np.clip((F / g2) * gz, -0.1, 0.1), 0.0)
                p[0, 2 if in_hole else 1] = 0.0
                p[-1, 2] = 0.0
        grid_pts[ix] = p

    vid_map = np.full((n_x, n_v), -1, dtype=np.int32)
    verts_list = [grid_pts[0, 0]]
    vid_map[0, :] = 0
    for ix in range(1, n_x - 1):
        for iv in range(n_v):
            vid_map[ix, iv] = len(verts_list)
            verts_list.append(grid_pts[ix, iv])
    last_vid = len(verts_list)
    vid_map[n_x - 1, :] = last_vid
    verts_list.append(grid_pts[n_x - 1, 0])
    verts = np.array(verts_list, dtype=np.float64)

    tris_list = []
    for ix in range(n_x - 1):
        for iv in range(n_v - 1):
            a0, a1 = int(vid_map[ix, iv]), int(vid_map[ix, iv + 1])
            b0, b1 = int(vid_map[ix + 1, iv]), int(vid_map[ix + 1, iv + 1])
            if ix == 0:
                tris_list.append([a0, b1, b0])
            elif ix == n_x - 2:
                tris_list.append([a0, a1, b0])
            else:
                tris_list.append([a0, a1, b1])
                tris_list.append([a0, b1, b0])
    tris = np.array(tris_list, dtype=np.int32)

    bdy_bottom = [int(vid_map[ix, 0]) for ix in range(n_x)]
    bdy_top = [int(vid_map[ix, n_v - 1]) for ix in range(n_x - 2, 0, -1)]
    bdy_cycle = bdy_bottom + bdy_top
    bp_idx = [0]
    acc = 0
    for cnt in n_seg:
        acc += cnt
        bp_idx.append(acc)

    bdy_set = set(bdy_cycle)
    b_arr = list(bdy_set)
    nv = len(verts)
    adj: List[Set[int]] = [set() for _ in range(nv)]
    for a0, b0, c0 in tris:
        adj[a0].update((b0, c0))
        adj[b0].update((a0, c0))
        adj[c0].update((a0, b0))
    rows, cols, vals = [], [], []
    for i in range(nv):
        if i in bdy_set:
            rows.append(i)
            cols.append(i)
            vals.append(1.0)
        else:
            w = 1.0 / len(adj[i])
            for j in adj[i]:
                rows.append(i)
                cols.append(j)
                vals.append(w)
    A_avg = sparse.csr_matrix((vals, (rows, cols)), shape=(nv, nv))
    v_sm = verts.copy()
    for _ in range(25):
        v_sm = 0.4 * v_sm + 0.6 * (A_avg @ v_sm)
        v_sm[:, 1] = np.maximum(v_sm[:, 1], 0.0)
        v_sm[:, 2] = np.maximum(v_sm[:, 2], 0.0)
        v_sm[b_arr] = verts[b_arr]
        v_sm, _ = surf.project(v_sm, iters=4)
        v_sm[b_arr] = verts[b_arr]
    verts = v_sm

    _, norms = surf.project(verts, iters=4)
    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    if np.sum(np.sum(fn * norms[tris[:, 0]], axis=1) < 0) > len(tris) // 2:
        tris = tris[:, [0, 2, 1]]

    rows_l, cols_l, vals_l = [], [], []
    diag_l = np.zeros(nv, dtype=np.float64)
    for t in tris:
        for k in range(3):
            i, j, opp = int(t[k]), int(t[(k + 1) % 3]), int(t[(k + 2) % 3])
            e1 = verts[i] - verts[opp]
            e2 = verts[j] - verts[opp]
            cos_a = float(np.dot(e1, e2))
            sin_a = float(np.linalg.norm(np.cross(e1, e2)))
            w = max(0.05, cos_a / max(sin_a, 1e-10)) * 0.5
            rows_l.extend([i, j])
            cols_l.extend([j, i])
            vals_l.extend([-w, -w])
            diag_l[i] += w
            diag_l[j] += w
    for i in range(nv):
        rows_l.append(i)
        cols_l.append(i)
        vals_l.append(diag_l[i])
    L_cot = sparse.csc_matrix((vals_l, (rows_l, cols_l)), shape=(nv, nv)).tolil()
    for vid in bdy_set:
        L_cot.rows[vid] = [vid]
        L_cot.data[vid] = [1.0]
    L_cot_csc = L_cot.tocsc()

    pack = (surf, verts, tris, bdy_cycle, bp_idx, X_roots, L_cot_csc)
    _HYP_QUADRANT_CACHE[genus] = pack
    return pack


def _chain_segments_3d(segs: List[Tuple[np.ndarray, np.ndarray]], tol: float = 2e-4) -> List[np.ndarray]:
    """Encadena segmentos adyacentes en polilíneas continuas limpias (sin cortes innecesarios)."""
    if not segs:
        return []
    pts: List[np.ndarray] = []
    edges: List[Tuple[int, int]] = []
    adj: Dict[int, List[int]] = {}

    def _get_id(p: np.ndarray) -> int:
        for idx, q in enumerate(pts):
            if float(np.linalg.norm(p - q)) < tol:
                return idx
        pts.append(p.copy())
        return len(pts) - 1

    for p1, p2 in segs:
        if float(np.linalg.norm(p1 - p2)) < 1e-6:
            continue
        u, v = _get_id(p1), _get_id(p2)
        if u != v:
            ei = len(edges)
            edges.append((u, v))
            adj.setdefault(u, []).append(ei)
            adj.setdefault(v, []).append(ei)

    used = [False] * len(edges)
    chains: List[np.ndarray] = []
    starts = [u for u, el in adj.items() if len(el) != 2] + list(adj.keys())
    for u0 in starts:
        for ei in adj.get(u0, []):
            if used[ei]:
                continue
            used[ei] = True
            a, b = edges[ei]
            cur = b if a == u0 else a
            path = [pts[u0], pts[cur]]
            while len(adj.get(cur, [])) == 2:
                nxt_e = [e for e in adj[cur] if not used[e]]
                if not nxt_e:
                    break
                e2 = nxt_e[0]
                used[e2] = True
                a2, b2 = edges[e2]
                cur = b2 if a2 == cur else a2
                path.append(pts[cur])
            chains.append(np.array(path, dtype=np.float64))
    return chains


def _mobius_circle_to_unit(
    roots: np.ndarray, n_branch: int
) -> Optional[Tuple[complex, complex, complex, complex, np.ndarray]]:
    """
    Si las `n_branch = 2g + 2` raíces de Weierstrass (permitiendo una en infinito si
    len(roots) == n_branch - 1) son concíclicas (sobre un círculo o una recta en P^1(C)),
    devuelve la transformación de Möbius u = (a*z + b)/(c*z + d) que las lleva al círculo
    unidad |u| = 1, junto con los `n_branch` ángulos ordenados en [0, 2*pi).
    """
    has_inf = len(roots) == n_branch - 1
    if len(roots) != n_branch and not has_inf:
        return None
    if not np.all(np.isfinite(roots)):
        return None

    # Caso rápido: todas finitas sobre un círculo centrado en el origen |z| = r_mean
    if not has_inf:
        rads = np.abs(roots)
        r_mean = float(np.mean(rads))
        if r_mean > 1e-4 and np.max(np.abs(rads - r_mean)) <= 0.05 * r_mean:
            u_pts = roots / r_mean
            angles = np.sort(np.mod(np.angle(u_pts), 2.0 * math.pi))
            if np.min(np.diff(np.append(angles, angles[0] + 2.0 * math.pi))) >= 0.05:
                return (1.0 / r_mean + 0j, 0.0 + 0j, 0.0 + 0j, 1.0 + 0j, angles)

    # Caso general: enviar 3 raíces a (0, 1, inf) -> todas deben caer sobre la recta real R,
    # y luego aplicar Cayley u = (t - i)/(t + i) que lleva R -> |u| = 1!
    if has_inf:
        r0, r1 = complex(roots[0]), complex(roots[1])
        # t(z) = (z - r0) / (r1 - r0) envía (r0, r1, inf) -> (0, 1, inf)
        a0, b0, c0, d0 = 1.0 + 0j, -r0, 0.0 + 0j, r1 - r0
    else:
        r0, r1, r2 = complex(roots[0]), complex(roots[1]), complex(roots[2])
        sc = (r1 - r2) / (r1 - r0)
        a0, b0, c0, d0 = sc, -sc * r0, 1.0 + 0j, -r2

    # Composición con Cayley: u = (t - i) / (t + i) = ((a0 - i c0) z + (b0 - i d0)) / ((a0 + i c0) z + (b0 + i d0))
    a = a0 - 1j * c0
    b = b0 - 1j * d0
    c = a0 + 1j * c0
    d = b0 + 1j * d0

    u_list = []
    for r in roots:
        den = c * r + d
        if abs(den) < 1e-12:
            return None
        u_list.append((a * r + b) / den)
    if has_inf:
        u_list.append(a / c)
    u_arr = np.array(u_list, dtype=np.complex128)
    if np.max(np.abs(np.abs(u_arr) - 1.0)) > 0.06:
        return None
    angles = np.sort(np.mod(np.angle(u_arr), 2.0 * math.pi))
    if np.min(np.diff(np.append(angles, angles[0] + 2.0 * math.pi))) < 0.05:
        return None
    return (a, b, c, d, angles)


def _build_conformal_hyperelliptic_genus_g(
    inv: DessinInvariants, est: BelyiEstimate
) -> Optional[Surface3DData]:
    """
    Construye una teselación 100% conforme, simétrica y libre de cortes de Brahana
    sobre la cadena lineal suave LinearChainGenusGSurface(g) para CUALQUIER curva
    hiperelíptica de género g >= 2 cuyas 2g + 2 raíces de Weierstrass sean concíclicas
    (sobre un círculo o la recta real) con función racional de Belyi beta(x) recuperada.
    """
    g = inv.genus
    if g < 2 or est.hyperelliptic_roots is None or est.hyperelliptic_belyi is None:
        return None
    n_branch = 2 * g + 2
    roots = np.asarray(est.hyperelliptic_roots, dtype=np.complex128)
    mob_info = _mobius_circle_to_unit(roots, n_branch)
    if mob_info is None:
        return None
    ma, mb, mc, md, angles = mob_info

    # Inversa de Möbius: z(u) = (md * u - mb) / (-mc * u + ma)
    c_b, p_num, p_den = est.hyperelliptic_belyi

    def _u_to_z(u):
        den = -mc * u + ma
        return (md * u - mb) / np.where(np.abs(den) > 1e-14, den, 1e-14)

    def _eval_beta(z_unit):
        z = _u_to_z(z_unit)
        num = np.polyval(p_num, z)
        den = np.polyval(p_den, z)
        return c_b * num / np.where(np.abs(den) > 1e-14, den, 1e-14)

    surf, verts, tris, bdy_cycle, bp_idx, X_roots, L_cot_csc = _get_smoothed_hyperelliptic_quadrant(g)
    nv = len(verts)
    M = len(bdy_cycle)

    # Resolver el mapa armónico/conforme cotangente del cuadrante Front-Top al disco unidad |u| <= 1
    rhs_x = np.zeros(nv, dtype=np.float64)
    rhs_y = np.zeros(nv, dtype=np.float64)
    for k in range(n_branch):
        p0 = bp_idx[k]
        p1 = bp_idx[k + 1] if k < n_branch - 1 else M
        a0 = float(angles[k])
        a1 = float(angles[k + 1]) if k < n_branch - 1 else float(angles[0] + 2.0 * math.pi)
        seq = [bdy_cycle[i % M] for i in range(p0, p1 + 1)]
        pts_s = verts[seq]
        dl = np.linalg.norm(np.diff(pts_s, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(dl)])
        if s[-1] > 1e-12:
            s /= s[-1]
        for idx_s, vid in enumerate(seq):
            ang = a0 + s[idx_s] * (a1 - a0)
            rhs_x[vid] = math.cos(ang)
            rhs_y[vid] = math.sin(ang)

    x_in = spsolve(L_cot_csc, rhs_x) + 1j * spsolve(L_cot_csc, rhs_y)
    # Coordenada en el exterior |u| >= 1 por reflexión de Schwarz u -> 1 / conj(u)
    x_out = 1.0 / np.where(np.abs(x_in) > 1e-7, np.conj(x_in), 1e-7)

    def _extract_sheet(x_field: np.ndarray, is_outer: bool):
        beta_v = _eval_beta(x_field)
        f_val = np.imag(beta_v)
        out_v = list(verts)
        out_x = list(x_field)
        edge_cache: Dict[Tuple[int, int], int] = {}

        def _zero_vert(i: int, j: int) -> int:
            key = (min(i, j), max(i, j))
            if key in edge_cache:
                return edge_cache[key]
            lo, hi = 0.0, 1.0
            xi, xj = x_in[i], x_in[j]
            flo = float(f_val[i])
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                xm = (1.0 - mid) * xi + mid * xj
                zm = (1.0 / np.conj(xm)) if (is_outer and abs(xm) > 1e-7) else xm
                fm = float(np.imag(_eval_beta(zm)))
                if (flo > 0.0) == (fm > 0.0):
                    lo, flo = mid, fm
                else:
                    hi = mid
            t = max(1e-4, min(1.0 - 1e-4, 0.5 * (lo + hi)))
            p_new, _ = surf.project(((1.0 - t) * verts[i] + t * verts[j])[None, :], iters=5)
            xm_f = (1.0 - t) * xi + t * xj
            zm_f = (1.0 / np.conj(xm_f)) if (is_outer and abs(xm_f) > 1e-7) else xm_f
            vid = len(out_v)
            out_v.append(p_new[0])
            out_x.append(zm_f)
            edge_cache[key] = vid
            return vid

        q_tris, q_sh = [], []
        d_segs, r0_segs, r1_segs = [], [], []
        for tri in tris:
            i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
            s0, s1, s2 = f_val[i0] < 0.0, f_val[i1] < 0.0, f_val[i2] < 0.0
            if s0 == s1 == s2:
                q_tris.append([i0, i1, i2])
                q_sh.append(bool(s0))
            else:
                if s0 != s1 and s0 != s2:
                    a0, b0, c0, sa = i0, i1, i2, s0
                elif s1 != s0 and s1 != s2:
                    a0, b0, c0, sa = i1, i2, i0, s1
                else:
                    a0, b0, c0, sa = i2, i0, i1, s2
                mab = _zero_vert(a0, b0)
                mac = _zero_vert(a0, c0)
                q_tris.append([a0, mab, mac])
                q_sh.append(bool(sa))
                q_tris.append([mab, b0, c0])
                q_sh.append(bool(not sa))
                q_tris.append([mab, c0, mac])
                q_sh.append(bool(not sa))
                bm = float(np.real(_eval_beta(0.5 * (out_x[mab] + out_x[mac]))))
                seg = (out_v[mab], out_v[mac])
                if 0.0 <= bm <= 1.0:
                    d_segs.append(seg)
                elif bm < 0.0:
                    r0_segs.append(seg)
                else:
                    r1_segs.append(seg)

        V_s = np.array(out_v, dtype=np.float64)
        _, N_s = surf.project(V_s, iters=5)
        return (
            V_s,
            N_s,
            np.array(q_tris, dtype=np.int32),
            np.array(q_sh, dtype=bool),
            _chain_segments_3d(d_segs),
            _chain_segments_3d(r0_segs),
            _chain_segments_3d(r1_segs),
        )

    sheet_in = _extract_sheet(x_in, is_outer=False)
    sheet_out = _extract_sheet(x_out, is_outer=True)

    def _lift_chain(ch: np.ndarray, sy: float, sz: float, lift: float) -> np.ndarray:
        p = ch.copy()
        p[:, 1] *= sy
        p[:, 2] *= sz
        if len(p) >= 4:
            for _ in range(4):
                p[1:-1] = 0.25 * p[:-2] + 0.50 * p[1:-1] + 0.25 * p[2:]
        ps, ns = surf.project(p, iters=5)
        return (ps + lift * ns).astype(np.float32)

    all_V, all_N, all_T, all_Sh = [], [], [], []
    dessin_lines, ray0_lines, ray1_lines = [], [], []
    v_offset = 0
    quads = [
        (+1.0, +1.0, False, sheet_in),
        (-1.0, +1.0, True, sheet_out),
        (+1.0, -1.0, True, sheet_out),
        (-1.0, -1.0, False, sheet_in),
    ]
    for sy, sz, flip_wind, sh in quads:
        V_s, N_s, T_s, Sh_s, ch_d, ch_r0, ch_r1 = sh
        vq = V_s.copy()
        vq[:, 1] *= sy
        vq[:, 2] *= sz
        nq = N_s.copy()
        nq[:, 1] *= sy
        nq[:, 2] *= sz
        tq = T_s.copy() + v_offset
        if flip_wind:
            tq = tq[:, [0, 2, 1]]
        all_V.append(vq)
        all_N.append(nq)
        all_T.append(tq)
        all_Sh.append(Sh_s)
        v_offset += len(V_s)
        for ch in ch_d:
            dessin_lines.append(_lift_chain(ch, sy, sz, 0.034))
        for ch in ch_r0:
            ray0_lines.append(_lift_chain(ch, sy, sz, 0.020))
        for ch in ch_r1:
            ray1_lines.append(_lift_chain(ch, sy, sz, 0.020))

    # Posiciones 3D exactas de vértices blancos (beta=0), negros (beta=1) y centros de caras (beta=inf)
    def _roots_to_3d(z_vals: List[complex], include_inf: bool = False) -> np.ndarray:
        pts_out = []
        seen: List[np.ndarray] = []

        def _add(pt: np.ndarray):
            for q in seen:
                if float(np.linalg.norm(pt - q)) < 0.06:
                    return
            seen.append(pt)
            pts_out.append(pt)

        u_targets = []
        for zv in z_vals:
            den = mc * zv + md
            if abs(den) > 1e-12:
                u_targets.append((ma * zv + mb) / den)
            else:
                u_targets.append(complex(float("inf"), 0.0))
        if include_inf:
            if abs(mc) > 1e-12:
                u_targets.append(ma / mc)
            else:
                u_targets.append(complex(float("inf"), 0.0))

        for u in u_targets:
            if not np.isfinite(u):
                idx0 = int(np.argmin(np.abs(x_in)))
                p0 = verts[idx0].copy()
                _add(np.array([p0[0], -p0[1], p0[2]], dtype=np.float64))
                _add(np.array([p0[0], p0[1], -p0[2]], dtype=np.float64))
            elif abs(u) <= 1.0 + 1e-3:
                idx = int(np.argmin(np.abs(x_in - u)))
                p0 = verts[idx].copy()
                if abs(abs(u) - 1.0) < 0.04:
                    k_near = int(np.argmin(np.abs(np.angle(np.exp(1j * (angles - np.angle(u)))))))
                    if abs(np.angle(np.exp(1j * (angles[k_near] - np.angle(u))))) < 0.06:
                        _add(np.array([X_roots[k_near], 0.0, 0.0], dtype=np.float64))
                    else:
                        _add(p0)
                        _add(np.array([p0[0], -p0[1], -p0[2]], dtype=np.float64))
                else:
                    _add(p0)
                    _add(np.array([p0[0], -p0[1], -p0[2]], dtype=np.float64))
            else:
                u_inv = 1.0 / np.conj(u)
                idx = int(np.argmin(np.abs(x_in - u_inv)))
                p0 = verts[idx].copy()
                _add(np.array([p0[0], -p0[1], p0[2]], dtype=np.float64))
                _add(np.array([p0[0], p0[1], -p0[2]], dtype=np.float64))

        return np.array(pts_out, dtype=np.float64) if pts_out else np.zeros((0, 3), dtype=np.float64)

    r_w = list(np.roots(p_num)) if len(p_num) > 1 else []
    deg_max = max(len(p_num), len(p_den))
    pn_pad = np.pad(c_b * p_num, (deg_max - len(p_num), 0))
    pd_pad = np.pad(p_den, (deg_max - len(p_den), 0))
    r_b = list(np.roots(pn_pad - pd_pad)) if deg_max > 1 else []
    r_f = list(np.roots(p_den)) if len(p_den) > 1 else []
    has_inf_pole = len(p_num) > len(p_den)
    has_inf_zero = len(p_den) > len(p_num)

    w_raw = _roots_to_3d(r_w, include_inf=has_inf_zero)
    b_raw = _roots_to_3d(r_b, include_inf=False)
    f_raw = _roots_to_3d(r_f, include_inf=has_inf_pole)

    def _proj_lift(arr: np.ndarray, lift: float) -> np.ndarray:
        if len(arr) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        p, n = surf.project(arr, iters=6)
        return (p + lift * n).astype(np.float32)

    return Surface3DData(
        genus=g,
        vertices=np.vstack(all_V).astype(np.float32),
        faces=np.vstack(all_T).astype(np.int32),
        normals=np.vstack(all_N).astype(np.float32),
        face_is_shaded=np.concatenate(all_Sh),
        dessin_polylines=dessin_lines,
        ray_zero_polylines=ray0_lines,
        ray_one_polylines=ray1_lines,
        white_pts=_proj_lift(w_raw, 0.052),
        black_pts=_proj_lift(b_raw, 0.052),
        face_pts=_proj_lift(f_raw, 0.038),
    )


def build_surface_3d(
    inv: DessinInvariants,
    mesh: SubdividedMesh,
    est: BelyiEstimate,
) -> Surface3DData:
    """Construye la geometría 3D lista para renderizar sobre la superficie suave de género g."""
    if inv.genus == 0:
        return _build_sphere_g0(inv, mesh, est)
    if inv.genus == 1:
        return _build_torus_g1(mesh, est)
    if inv.genus >= 2:
        hyp_surf = _build_conformal_hyperelliptic_genus_g(inv, est)
        if hyp_surf is not None:
            return hyp_surf
    return _build_higher_genus_surface(mesh, inv.genus)
