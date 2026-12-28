"""
belyi_engine.conformal
======================
Motor de superficies de Riemann discretas sobre la triangulación equilátera canónica T(D):
  - Laplaciano cotangente exacto (constante 1/sqrt(3) en triángulos equiláteros)
  - Descomposición árbol-coárbol (Eppstein) para generar 2g cociclos cerrados
  - Reducción simpléctica entera (base canónica de homología a_1..a_g, b_1..b_g)
  - 1-formas armónicas discretas y matriz de periodos de Riemann Omega (g x g)
  - Coordenadas planas conformes (u, v) en el toro para g = 1
  - Mapeo conforme discreto a la esfera P^1(C) para g = 0 (para inicialización exacta de Belyi)
"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Tuple
import numpy as np
from scipy import sparse
from scipy.linalg import sqrtm
from scipy.sparse.linalg import spsolve

from .models import SubdividedMesh


def build_edge_structures(mesh: SubdividedMesh):
    """
    Construye listas de aristas topológicas no dirigidas directamente desde el
    pegado exacto de semi-aristas `mesh.twin` (sin colisiones incluso si existen
    vértices de valencia 1 o aristas múltiples), junto con la matriz borde d0 (E x V).
    """
    tris = mesh.triangles
    twin = mesh.twin
    n_v = mesh.n_vertices
    n_f = len(tris)
    n_he = 3 * n_f

    he_to_edge = np.full(n_he, -1, dtype=np.int32)
    edges: List[Tuple[int, int]] = []
    edge_map: Dict[Tuple[int, int], int] = {}
    tri_edges = np.zeros((n_f, 3), dtype=np.int32)
    tri_signs = np.zeros((n_f, 3), dtype=np.int8)
    edge_tris: List[List[int]] = []

    for h in range(n_he):
        if he_to_edge[h] != -1:
            continue
        tw = int(twin[h])
        t0, s0 = h // 3, h % 3
        t1, s1 = tw // 3, tw % 3
        a = int(tris[t0, s0])
        b = int(tris[t0, (s0 + 1) % 3])

        eidx = len(edges)
        if a <= b:
            edges.append((a, b))
            edge_map[(a, b)] = eidx
            sgn0, sgn1 = 1, -1
        else:
            edges.append((b, a))
            edge_map[(b, a)] = eidx
            sgn0, sgn1 = -1, 1

        he_to_edge[h] = eidx
        he_to_edge[tw] = eidx
        tri_edges[t0, s0] = eidx
        tri_signs[t0, s0] = sgn0
        tri_edges[t1, s1] = eidx
        tri_signs[t1, s1] = sgn1
        edge_tris.append([t0, t1])

    n_e = len(edges)
    # Matriz d0 (n_e x n_v): (d0 f)[e] = f[v] - f[u] para arista e=(u, v)
    rows = np.empty(2 * n_e, dtype=np.int32)
    cols = np.empty(2 * n_e, dtype=np.int32)
    vals = np.empty(2 * n_e, dtype=np.float64)
    for eidx, (u, v) in enumerate(edges):
        rows[2 * eidx] = eidx
        cols[2 * eidx] = u
        vals[2 * eidx] = -1.0
        rows[2 * eidx + 1] = eidx
        cols[2 * eidx + 1] = v
        vals[2 * eidx + 1] = 1.0
    d0 = sparse.csc_matrix((vals, (rows, cols)), shape=(n_e, n_v))
    return edges, edge_map, tri_edges, tri_signs, edge_tris, d0


def tree_cotree_cocycles(
    mesh: SubdividedMesh,
    edges: List[Tuple[int, int]],
    tri_edges: np.ndarray,
    tri_signs: np.ndarray,
    edge_tris: List[List[int]],
) -> Tuple[np.ndarray, List[int], List[int]]:
    r"""
    Descomposición árbol-coárbol de Eppstein sobre la malla simplicial cerrada de género g:
      - T: árbol generador de vértices (V - 1 aristas)
      - T*: árbol generador del grafo dual usando solo aristas fuera de T (F - 1 aristas)
      - G = E \ (T U T*): exactamente 2g aristas generadoras.
    Para cada arista g_k in G, construye un 1-cociclo entero cerrado eta_k in Z^E
    (exactamente cero en todos los bordes de T, y sumando 0 en cada triángulo!).
    """
    n_v = mesh.n_vertices
    n_f = len(mesh.triangles)
    n_e = len(edges)

    # 1. Árbol generador primal T (BFS desde vértice 0)
    adj_v: List[List[Tuple[int, int]]] = [[] for _ in range(n_v)]
    for eidx, (u, v) in enumerate(edges):
        adj_v[u].append((v, eidx))
        adj_v[v].append((u, eidx))

    in_T = np.zeros(n_e, dtype=bool)
    visited_v = np.zeros(n_v, dtype=bool)
    visited_v[0] = True
    q = deque([0])
    while q:
        u = q.popleft()
        for v, eidx in adj_v[u]:
            if not visited_v[v]:
                visited_v[v] = True
                in_T[eidx] = True
                q.append(v)

    # 2. Árbol generador dual T* (BFS sobre caras usando solo aristas NO en T)
    adj_f: List[List[Tuple[int, int]]] = [[] for _ in range(n_f)]
    for eidx, ts in enumerate(edge_tris):
        if in_T[eidx] or len(ts) != 2:
            continue
        t0, t1 = ts
        adj_f[t0].append((t1, eidx))
        adj_f[t1].append((t0, eidx))

    in_Tstar = np.zeros(n_e, dtype=bool)
    visited_f = np.zeros(n_f, dtype=bool)
    visited_f[0] = True
    parent_f = np.full(n_f, -1, dtype=np.int32)
    parent_edge = np.full(n_f, -1, dtype=np.int32)
    qf = deque([0])
    while qf:
        t = qf.popleft()
        for nt, eidx in adj_f[t]:
            if not visited_f[nt]:
                visited_f[nt] = True
                in_Tstar[eidx] = True
                parent_f[nt] = t
                parent_edge[nt] = eidx
                qf.append(nt)

    # 3. Aristas restantes G = E \ (T U T*): exactamente 2g aristas!
    gen_edges = [e for e in range(n_e) if (not in_T[e]) and (not in_Tstar[e])]
    n_gen = len(gen_edges)

    # 4. Para cada arista g_k in G, el ciclo dual fundamental formado por g_k + camino único en T*
    # define un 1-cociclo entero cerrado eta_k (un "corte" dual: valor +-1 al cruzar el ciclo dual)!
    cocycles = np.zeros((n_gen, n_e), dtype=np.float64)

    def _path_to_root(t: int) -> List[Tuple[int, int]]:
        """Devuelve [(t, parent_edge), ...] hasta la raíz 0."""
        path = []
        cur = t
        while cur != 0:
            path.append((cur, int(parent_edge[cur])))
            cur = int(parent_f[cur])
        return path

    def _edge_orientation_from_t0_to_t1(eidx: int, t_from: int, t_to: int) -> float:
        """
        Signo de cruce dual desde t_from a t_to a través de eidx:
        si eidx aparece con signo +1 en t_from (es decir, t_from queda a la izquierda de u->v),
        cruzar de t_from a t_to aporta +1; si aparece con -1, aporta -1.
        """
        for slot in range(3):
            if tri_edges[t_from, slot] == eidx:
                return float(tri_signs[t_from, slot])
        raise RuntimeError("Arista no incidente al triángulo")

    for k, ge in enumerate(gen_edges):
        t0, t1 = edge_tris[ge]
        # Construir ciclo dual dirigido: t0 -> t1 por ge, luego t1 -> ... -> LCA -> ... -> t0 en T*
        p0 = _path_to_root(t0)
        p1 = _path_to_root(t1)
        anc0 = {node: idx for idx, (node, _) in enumerate(p0)}
        anc0[0] = len(p0)

        # Encontrar LCA en p1
        dual_steps: List[Tuple[int, int, int]] = [(t0, t1, ge)]
        cur = t1
        lca = 0
        for node, pe in p1:
            if node in anc0:
                lca = node
                break
            dual_steps.append((node, int(parent_f[node]), pe))
        else:
            lca = 0
        # Subir desde t0 hasta lca y revertir
        up0 = []
        for node, pe in p0:
            if node == lca:
                break
            up0.append((int(parent_f[node]), node, pe))
        dual_steps.extend(reversed(up0))

        for tf, tt, eidx in dual_steps:
            cocycles[k, eidx] += _edge_orientation_from_t0_to_t1(eidx, tf, tt)

        # Verificar que d(eta_k) = 0 en TODOS los triángulos
        curl = (
            cocycles[k, tri_edges[:, 0]] * tri_signs[:, 0]
            + cocycles[k, tri_edges[:, 1]] * tri_signs[:, 1]
            + cocycles[k, tri_edges[:, 2]] * tri_signs[:, 2]
        )
        assert np.max(np.abs(curl)) < 1e-12, f"Cociclo {k} no cerrado: max curl={np.max(np.abs(curl))}"

    return cocycles, gen_edges, [e for e in range(n_e) if in_Tstar[e]]


def wedge_product_matrix(
    forms: np.ndarray, tri_edges: np.ndarray, tri_signs: np.ndarray
) -> np.ndarray:
    """Calcula la matriz de producto cuña W_{jk} = int_M omega_j ^ omega_k."""
    m = forms.shape[0]
    # Valores orientados de cada forma en los 3 lados de cada triángulo: (m, F, 3)
    w0 = forms[:, tri_edges[:, 0]] * tri_signs[:, 0]
    w1 = forms[:, tri_edges[:, 1]] * tri_signs[:, 1]
    w2 = forms[:, tri_edges[:, 2]] * tri_signs[:, 2]
    # W_{jk} = (1/6) sum_T (w0_j w1_k - w1_j w0_k + w1_j w2_k - w2_j w1_k + w2_j w0_k - w0_j w2_k)
    W = (
        w0 @ w1.T - w1 @ w0.T
        + w1 @ w2.T - w2 @ w1.T
        + w2 @ w0.T - w0 @ w2.T
    ) / 6.0
    return W


def symplectic_reduction_int(W_float: np.ndarray) -> np.ndarray:
    """
    Dada una matriz antisimétrica unimodular entera W de tamaño 2g x 2g,
    encuentra una matriz entera unimodular P in GL(2g, Z) tal que
        P @ W @ P.T = J_0 = [[0, I_g], [-I_g, 0]].
    Usa eliminación simpléctica exacta sobre Z (algoritmo de Frobenius-Darboux).
    """
    n = W_float.shape[0]
    g = n // 2
    W = np.rint(W_float).astype(np.int64)
    assert np.max(np.abs(W - W_float)) < 1e-3, f"Matriz de intersección no entera:\n{W_float}"
    assert np.all(W + W.T == 0), "Matriz de intersección no antisimétrica"

    P = np.eye(n, dtype=np.int64)

    def swap(i: int, j: int):
        if i == j:
            return
        W[[i, j], :] = W[[j, i], :]
        W[:, [i, j]] = W[:, [j, i]]
        P[[i, j], :] = P[[j, i], :]

    def add_row(dst: int, src: int, mult: int):
        if mult == 0:
            return
        W[dst, :] += mult * W[src, :]
        W[:, dst] += mult * W[:, src]
        P[dst, :] += mult * P[src, :]

    def negate(i: int):
        W[i, :] = -W[i, :]
        W[:, i] = -W[:, i]
        P[i, :] = -P[i, :]

    # Construir pares simplécticos (2k, 2k+1) con W[2k, 2k+1] = +1
    for k in range(g):
        i0 = 2 * k
        # Reducir fila i0 por algoritmo de Euclides hasta obtener un único +1 en columna i0+1
        while True:
            # Buscar entrada no nula de valor absoluto mínimo en W[i0, i0+1:]
            sub = np.abs(W[i0, i0 + 1:])
            nz = np.where(sub > 0)[0]
            assert len(nz) > 0, "Matriz simpléctica degenerada"
            best_rel = nz[int(np.argmin(sub[nz]))]
            piv = i0 + 1 + best_rel
            swap(i0 + 1, piv)
            if W[i0, i0 + 1] < 0:
                negate(i0 + 1)
            val = int(W[i0, i0 + 1])
            # Reducir todas las demás columnas j > i0+1 módulo val
            reduced_any = False
            for j in range(i0 + 2, n):
                if W[i0, j] != 0:
                    q = int(W[i0, j]) // val
                    add_row(j, i0 + 1, -q)
                    if W[i0, j] != 0:
                        reduced_any = True
            if not reduced_any:
                break

        assert W[i0, i0 + 1] == 1, f"Se esperaba +1 en pivote simpléctico, obtenido {W[i0, i0 + 1]}"
        # Eliminar el resto de la fila i0+1 usando i0 (para que el par (i0, i0+1) desacople)
        for j in range(i0 + 2, n):
            if W[i0 + 1, j] != 0:
                q = int(W[i0 + 1, j])
                add_row(j, i0, q)  # W[i0+1, i0] = -1 => W[i0+1, j] + q*(-1) = 0!

    # Reordenar de (a1, b1, a2, b2, ...) a (a1..ag, b1..bg) para que W = [[0, I], [-I, 0]]
    order = [2 * k for k in range(g)] + [2 * k + 1 for k in range(g)]
    P_out = P[order, :]
    J0 = np.block([[np.zeros((g, g), dtype=np.int64), np.eye(g, dtype=np.int64)],
                   [-np.eye(g, dtype=np.int64), np.zeros((g, g), dtype=np.int64)]])
    W_check = P_out @ np.rint(W_float).astype(np.int64) @ P_out.T
    assert np.array_equal(W_check, J0), f"Reducción simpléctica falló:\n{W_check}"
    return P_out.astype(np.float64)


def compute_harmonic_basis_and_periods(mesh: SubdividedMesh, genus: int):
    """
    Calcula para cualquier superficie cerrada orientada de género g >= 1:
      - La base canónica de 2g 1-formas armónicas discretas (alpha_1..alpha_g, beta_1..beta_g)
      - La matriz de periodos de Riemann Omega (g x g, simétrica con Im(Omega) > 0)
      - El error de simetría/discretización (residual)
      - Las estructuras auxiliares (edges, tri_edges, tri_signs, edge_tris, in_Tstar)
    """
    edges, edge_map, tri_edges, tri_signs, edge_tris, d0 = build_edge_structures(mesh)
    cocycles, gen_edges, tstar_edges = tree_cotree_cocycles(
        mesh, edges, tri_edges, tri_signs, edge_tris
    )
    assert cocycles.shape[0] == 2 * genus, (
        f"Se esperaban {2 * genus} cociclos generadores, hallados {cocycles.shape[0]}"
    )

    # Resolver L f_k = -d0^T eta_k fijando f_k[0] = 0 para cada cociclo eta_k
    n_v = mesh.n_vertices
    L = (d0.T @ d0).tolil()
    L[0, :] = 0.0
    L[:, 0] = 0.0
    L[0, 0] = 1.0
    L_csc = L.tocsc()

    harm = np.zeros_like(cocycles)
    for k in range(2 * genus):
        rhs = -(d0.T @ cocycles[k])
        rhs[0] = 0.0
        fk = spsolve(L_csc, rhs)
        harm[k] = cocycles[k] + d0 @ fk

    # Matriz de intersección topológica exacta W = int omega_j ^ omega_k
    W = wedge_product_matrix(harm, tri_edges, tri_signs)
    P = symplectic_reduction_int(W)

    # Base canónica (alpha_1..alpha_g, beta_1..beta_g) con int alpha_i ^ beta_j = delta_{ij}
    canon_harm = P @ harm

    # Matriz de Gram L^2: G_{jk} = (1 / sqrt(3)) * sum_e omega_j(e) omega_k(e)
    G = (canon_harm @ canon_harm.T) / math.sqrt(3.0)
    g = genus
    A = G[:g, :g]
    B = G[:g, g:]
    C = G[g:, g:]

    # Proyección simpléctica invariante por escala (media geométrica de C^{-1} y S = A - B C^{-1} B^T):
    # Cancela exactamente el factor escalar discreto (1 + eps) de la energía de Dirichlet!
    C_inv = np.linalg.inv(C)
    S = A - B @ C_inv @ B.T
    C_half = np.real(sqrtm(C))
    C_inv_half = np.linalg.inv(C_half)
    M = C_half @ S @ C_half
    M_half = np.real(sqrtm(0.5 * (M + M.T)))
    Y = C_inv_half @ M_half @ C_inv_half
    X = -B @ C_inv

    X_sym = 0.5 * (X + X.T)
    Y_sym = 0.5 * (Y + Y.T)
    Omega = X_sym + 1j * Y_sym

    # Residual de compatibilidad simpléctica (invariante por escala): ||C^{-1} Y - S Y^{-1}||
    # Equivalentemente: desviación de la matriz normalizada G_norm respecto a relación de Riemann
    scale_fac = float(np.trace(M_half) / g)
    G_norm = G / max(scale_fac, 1e-12)
    A_n = G_norm[:g, :g]
    A_pred = Y_sym + X_sym @ np.linalg.inv(Y_sym) @ X_sym
    residual = float(np.linalg.norm(A_n - A_pred) / max(1.0, np.linalg.norm(A_n)))

    return {
        "canon_harm": canon_harm,
        "Omega": Omega,
        "residual": residual,
        "edges": edges,
        "edge_map": edge_map,
        "tri_edges": tri_edges,
        "tri_signs": tri_signs,
        "edge_tris": edge_tris,
        "tstar_edges": tstar_edges,
        "gen_edges": gen_edges,
        "d0": d0,
    }


def integrate_torus_coordinates(
    mesh: SubdividedMesh,
    harm_data: dict,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    Para género g = 1, integra las dos 1-formas armónicas canónicas (omega_a, omega_b)
    sobre cada triángulo (usando un árbol dual para continuidad global) y devuelve:
      - v_uv: (V, 2) coordenadas (u, v) mod 1 para cada vértice (en [0, 1)^2)
      - tri_uv: (F, 3, 2) coordenadas continuas (sin saltos periódicos dentro de cada triángulo!)
      - dessin_uv, ray_zero_uv, ray_one_uv: cadenas continuas en R^2 listas para mapear al toro 3D!
    """
    canon_harm = harm_data["canon_harm"]  # (2, E): fila 0 = alpha (du), fila 1 = beta (dv)
    edges = harm_data["edges"]
    edge_map = harm_data["edge_map"]
    tri_edges = harm_data["tri_edges"]
    tri_signs = harm_data["tri_signs"]

    omega_u = canon_harm[0]
    omega_v = canon_harm[1]

    n_v = mesh.n_vertices
    n_f = len(mesh.triangles)

    # Integrar a lo largo de un árbol generador de vértices para asignar una posición base (u, v) in R^2
    # a cada vértice (con saltos enteros en las aristas de corte, luego reducimos mod 1 en vértices
    # y desenvolvemos de forma continua dentro de cada triángulo y cada cadena!).
    adj: List[List[Tuple[int, int, float]]] = [[] for _ in range(n_v)]
    for eidx, (a, b) in enumerate(edges):
        adj[a].append((b, eidx, 1.0))
        adj[b].append((a, eidx, -1.0))

    v_uv = np.zeros((n_v, 2), dtype=np.float64)
    visited = np.zeros(n_v, dtype=bool)
    visited[0] = True
    q = deque([0])
    while q:
        a = q.popleft()
        for b, eidx, sgn in adj[a]:
            if not visited[b]:
                visited[b] = True
                v_uv[b, 0] = v_uv[a, 0] + sgn * omega_u[eidx]
                v_uv[b, 1] = v_uv[a, 1] + sgn * omega_v[eidx]
                q.append(b)

    # Coordenadas continuas por triángulo: partir de v0 y sumar las integrales exactas en los lados!
    tri_uv = np.zeros((n_f, 3, 2), dtype=np.float64)
    for t in range(n_f):
        v0 = int(mesh.triangles[t, 0])
        p0 = v_uv[v0]
        e0, s0 = int(tri_edges[t, 0]), float(tri_signs[t, 0])
        e1, s1 = int(tri_edges[t, 1]), float(tri_signs[t, 1])
        p1 = p0 + np.array([s0 * omega_u[e0], s0 * omega_v[e0]])
        p2 = p1 + np.array([s1 * omega_u[e1], s1 * omega_v[e1]])
        tri_uv[t, 0] = p0
        tri_uv[t, 1] = p1
        tri_uv[t, 2] = p2

    def _integrate_chains(chains: List[List[int]]) -> List[np.ndarray]:
        out = []
        for ch in chains:
            pts = np.zeros((len(ch), 2), dtype=np.float64)
            pts[0] = v_uv[ch[0]]
            for i in range(len(ch) - 1):
                a, b = ch[i], ch[i + 1]
                if a < b:
                    eidx, sgn = edge_map[(a, b)], 1.0
                else:
                    eidx, sgn = edge_map[(b, a)], -1.0
                pts[i + 1, 0] = pts[i, 0] + sgn * omega_u[eidx]
                pts[i + 1, 1] = pts[i, 1] + sgn * omega_v[eidx]
            out.append(pts)
        return out

    dessin_uv = _integrate_chains(mesh.dessin_edge_chains)
    ray_zero_uv = _integrate_chains(mesh.ray_zero_chains)
    ray_one_uv = _integrate_chains(mesh.ray_one_chains)
    return v_uv % 1.0, tri_uv, dessin_uv, ray_zero_uv, ray_one_uv


def conformal_sphere_flatten_genus0(
    mesh: SubdividedMesh,
    inf_vid: int,
) -> np.ndarray:
    r"""
    Para una superficie de género 0, calcula un mapeo discreto armónico/conforme
    z: S_D \ {inf_vid} -> C enviando `inf_vid` a infinito, mediante la resolución
    de un único sistema lineal disperso (problema de Dirichlet en la 1-vecindad de inf_vid).
    """
    edges, _, _, _, _, d0 = build_edge_structures(mesh)
    tris = mesh.triangles
    n_v = mesh.n_vertices

    # Construir un disco topológico mínimo alrededor de inf_vid cuya frontera tenga >= 3 vértices.
    # Usamos los gemelos exactos `mesh.twin` para distinguir aristas múltiples (caras de grado 1).
    twin = mesh.twin
    inner_verts = {inf_vid}
    disk_tris = {
        t for t in range(len(tris))
        if inf_vid in (int(tris[t, 0]), int(tris[t, 1]), int(tris[t, 2]))
    }

    def _ordered_boundary_ring(t_set: set[int]) -> List[int]:
        nxt: Dict[int, int] = {}
        for t in t_set:
            v = (int(tris[t, 0]), int(tris[t, 1]), int(tris[t, 2]))
            for loc in range(3):
                h = 3 * t + loc
                tw_t = int(twin[h]) // 3
                if tw_t not in t_set:
                    nxt[v[loc]] = v[(loc + 1) % 3]
        if not nxt:
            return []
        start = next(iter(nxt))
        loop = [start]
        cur = nxt.get(start)
        while cur is not None and cur != start and len(loop) <= len(nxt):
            loop.append(cur)
            cur = nxt.get(cur)
        return loop

    ring = _ordered_boundary_ring(disk_tris)
    while len(ring) < 3 and len(disk_tris) < len(tris) - 2:
        prev_size = len(disk_tris)
        inner_verts.update(ring)
        for t in list(disk_tris):
            inner_verts.add(int(tris[t, 0]))
            inner_verts.add(int(tris[t, 1]))
            inner_verts.add(int(tris[t, 2]))
        disk_tris = {
            t for t in range(len(tris))
            if (int(tris[t, 0]) in inner_verts)
            or (int(tris[t, 1]) in inner_verts)
            or (int(tris[t, 2]) in inner_verts)
        }
        ring = _ordered_boundary_ring(disk_tris)
        if len(disk_tris) == prev_size:
            break

    assert len(ring) >= 3, "Vecindad inválida alrededor del vértice al infinito"
    k = len(ring)

    # Colocar los vértices del anillo en un círculo de radio R en sentido HORARIO
    # (sentido horario alrededor de inf = sentido antihorario en C!).
    R = 1.0
    bdy_pos: Dict[int, complex] = {}
    for idx, v in enumerate(ring):
        theta = -2.0 * math.pi * idx / k
        bdy_pos[v] = R * complex(math.cos(theta), math.sin(theta))

    # Resolver L z = 0 para todos los vértices exteriores al disco
    L_base = (d0.T @ d0).tolil()
    L = L_base.copy()
    rhs_x = np.zeros(n_v, dtype=np.float64)
    rhs_y = np.zeros(n_v, dtype=np.float64)

    fixed = set(ring) | inner_verts
    for v in fixed:
        L[v, :] = 0.0
        L[v, v] = 1.0
        if v in bdy_pos:
            rhs_x[v] = bdy_pos[v].real
            rhs_y[v] = bdy_pos[v].imag

    L_csc = L.tocsc()
    zx = spsolve(L_csc, rhs_x)
    zy = spsolve(L_csc, rhs_y)
    z = zx + 1j * zy

    # Si hubo vértices interiores adicionales (caras de grado 1), resolver L (1/z) = 0 en el disco
    extra_inner = inner_verts - {inf_vid}
    if extra_inner:
        Lw = L_base.copy()
        wx_rhs = np.zeros(n_v, dtype=np.float64)
        wy_rhs = np.zeros(n_v, dtype=np.float64)
        for v in range(n_v):
            if v not in extra_inner:
                Lw[v, :] = 0.0
                Lw[v, v] = 1.0
                if v in bdy_pos:
                    inv_p = 1.0 / bdy_pos[v]
                    wx_rhs[v] = inv_p.real
                    wy_rhs[v] = inv_p.imag
        Lw_csc = Lw.tocsc()
        wx = spsolve(Lw_csc, wx_rhs)
        wy = spsolve(Lw_csc, wy_rhs)
        for v in extra_inner:
            w = complex(wx[v], wy[v])
            z[v] = 1.0 / w if abs(w) > 1e-12 else 1e6

    z[inf_vid] = complex(float("inf"), 0.0)
    return z
