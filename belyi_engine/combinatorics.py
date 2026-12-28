"""
belyi_engine.combinatorics
==========================
Motor combinatorio y de categorías de Galois para dessins d'enfants:
  - Extracción exacta de (sigma_0, sigma_1, sigma_inf = sigma_1 o sigma_0)
  - Cálculo de género, pasaporte, |Mon(D)|, |Aut(D)|, grupo triangular Gamma_{n,m,l}
  - Construcción exacta del Delta-complejo T(D) (2N triángulos T_j^+, T_j^-)
    y subdivisión 1-a-4 en una malla simplicial orientada libre de aristas múltiples.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np

from .models import DessinInvariants, RibbonGraph, SubdividedMesh


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b) if a and b else max(a, b)


def _lcm_list(vals: Tuple[int, ...]) -> int:
    res = 1
    for v in vals:
        res = _lcm(res, v)
    return res


def perm_from_cycles(n: int, cycles: List[Tuple[int, ...]]) -> Dict[int, int]:
    p = {i: i for i in range(1, n + 1)}
    for cyc in cycles:
        k = len(cyc)
        for i in range(k):
            p[cyc[i]] = cyc[(i + 1) % k]
    return p


def perm_compose(p: Dict[int, int], q: Dict[int, int]) -> Dict[int, int]:
    """Composición p o q (aplica q primero, luego p)."""
    return {k: p[q[k]] for k in p}


def perm_invert(p: Dict[int, int]) -> Dict[int, int]:
    return {v: k for k, v in p.items()}


def perm_to_cycles(p: Dict[int, int]) -> List[Tuple[int, ...]]:
    seen = set()
    res: List[Tuple[int, ...]] = []
    for k in sorted(p):
        if k in seen:
            continue
        cyc = []
        cur = k
        while cur not in seen:
            seen.add(cur)
            cyc.append(cur)
            cur = p[cur]
        res.append(tuple(cyc))
    return res


def extract_permutations(graph: RibbonGraph) -> Tuple[int, Dict[int, int], Dict[int, int]]:
    """
    Extrae el par de permutaciones (sigma_0, sigma_1) sobre {1..N} a partir de un RibbonGraph.
    Usa el orden cíclico antihorario alrededor de cada vértice blanco y negro.
    """
    if graph.sigma_0_override is not None and graph.sigma_1_override is not None:
        all_elems = set()
        for c in graph.sigma_0_override:
            all_elems.update(c)
        for c in graph.sigma_1_override:
            all_elems.update(c)
        if not all_elems:
            raise ValueError("El par de permutaciones está vacío.")
        n = max(all_elems)
        s0 = perm_from_cycles(n, graph.sigma_0_override)
        s1 = perm_from_cycles(n, graph.sigma_1_override)
        return n, s0, s1

    if not graph.edges:
        raise ValueError("El grafo debe tener al menos una arista para definir un dessin.")

    vmap = {v.vid: v for v in graph.vertices}
    # Reindexar eids secuencialmente a 1..N
    eid_to_idx = {e.eid: i + 1 for i, e in enumerate(graph.edges)}
    n = len(graph.edges)

    # Agrupar aristas incidentes en cada vértice blanco y negro
    inc_w: Dict[int, List[Tuple[float, int]]] = {}
    inc_b: Dict[int, List[Tuple[float, int]]] = {}

    for e in graph.edges:
        vw = vmap[e.white_id]
        vb = vmap[e.black_id]
        idx = eid_to_idx[e.eid]

        # Vector de w a b y perpendicular para curva cuadrática (control point)
        dx = vb.x - vw.x
        dy = vb.y - vw.y
        dist = math.hypot(dx, dy)
        if dist < 1e-9:
            dx, dy, dist = 1.0, 0.0, 1.0
        # Punto de control cuadrático desplazado perpendicularmente por curve_offset
        nx, ny = -dy / dist, dx / dist
        mx = 0.5 * (vw.x + vb.x) + e.curve_offset * nx
        my = 0.5 * (vw.y + vb.y) + e.curve_offset * ny

        # En pantalla Qt (y hacia abajo), el ángulo matemático antihorario usa -dy!
        # Nota: en coordenadas estándar matemáticas (y hacia arriba), atan2(my - vw.y, mx - vw.x).
        # El editor 2D guarda coordenadas matemáticas (y hacia arriba) para coherencia exacta.
        ang_w = math.atan2(my - vw.y, mx - vw.x)
        ang_b = math.atan2(my - vb.y, mx - vb.x)

        inc_w.setdefault(vw.vid, []).append((ang_w, idx))
        inc_b.setdefault(vb.vid, []).append((ang_b, idx))

    s0_cycles: List[Tuple[int, ...]] = []
    for wid, items in inc_w.items():
        if graph.explicit_cyclic_white and wid in graph.explicit_cyclic_white:
            cyc = tuple(eid_to_idx[eid] for eid in graph.explicit_cyclic_white[wid] if eid in eid_to_idx)
        else:
            items.sort(key=lambda t: t[0])
            cyc = tuple(idx for _, idx in items)
        if cyc:
            s0_cycles.append(cyc)

    s1_cycles: List[Tuple[int, ...]] = []
    for bid, items in inc_b.items():
        if graph.explicit_cyclic_black and bid in graph.explicit_cyclic_black:
            cyc = tuple(eid_to_idx[eid] for eid in graph.explicit_cyclic_black[bid] if eid in eid_to_idx)
        else:
            items.sort(key=lambda t: t[0])
            cyc = tuple(idx for _, idx in items)
        if cyc:
            s1_cycles.append(cyc)

    return n, perm_from_cycles(n, s0_cycles), perm_from_cycles(n, s1_cycles)


def connected_components(n: int, s0: Dict[int, int], s1: Dict[int, int]) -> List[List[int]]:
    seen = set()
    comps: List[List[int]] = []
    for start in range(1, n + 1):
        if start in seen:
            continue
        comp = []
        q = deque([start])
        seen.add(start)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in (s0[u], s1[u]):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        comps.append(sorted(comp))
    return comps


def compute_automorphism_order(n: int, s0: Dict[int, int], s1: Dict[int, int]) -> int:
    """
    Calcula exactamente |Aut(D)| = |Z_{S_n}(<s0, s1>)| en O(N^2) para un dessin conexo!
    Cualquier automorfismo alpha queda unívocamente determinado por alpha(1) mediante
    propagación por BFS a lo largo de s0 y s1.
    """
    s0_inv = perm_invert(s0)
    s1_inv = perm_invert(s1)
    count = 0
    for target in range(1, n + 1):
        alpha = {1: target}
        q = deque([1])
        ok = True
        while q and ok:
            u = q.popleft()
            au = alpha[u]
            for perm in (s0, s1, s0_inv, s1_inv):
                v = perm[u]
                av = perm[au]
                if v in alpha:
                    if alpha[v] != av:
                        ok = False
                        break
                else:
                    alpha[v] = av
                    q.append(v)
        if ok and len(alpha) == n and len(set(alpha.values())) == n:
            count += 1
    return count


def compute_monodromy_order(
    n: int, s0: Dict[int, int], s1: Dict[int, int], limit: int = 30000
) -> Optional[int]:
    """Calcula |Mon(D)| = |<s0, s1>| mediante BFS hasta `limit` elementos."""
    id_t = tuple(range(1, n + 1))
    g0 = tuple(s0[i] for i in range(1, n + 1))
    g1 = tuple(s1[i] for i in range(1, n + 1))
    seen = {id_t}
    q = deque([id_t])
    while q:
        cur = q.popleft()
        for g in (g0, g1):
            nxt = tuple(g[cur[i] - 1] for i in range(n))
            if nxt not in seen:
                seen.add(nxt)
                if len(seen) > limit:
                    return None
                q.append(nxt)
    return len(seen)


def analyze_combinatorics(
    graph: RibbonGraph,
) -> Tuple[DessinInvariants, int, Dict[int, int], Dict[int, int]]:
    """
    Analiza el dessin y devuelve sus invariantes de categoría de Galois junto con
    (N, s0, s1) restringidos a la componente conexa principal si hubiera varias.
    """
    n_raw, s0_raw, s1_raw = extract_permutations(graph)
    comps = connected_components(n_raw, s0_raw, s1_raw)
    connected = len(comps) == 1

    # Si hay varias componentes, analizamos la mayor (y marcamos connected=False)
    main_comp = max(comps, key=len)
    if len(main_comp) < n_raw:
        remap = {old: i + 1 for i, old in enumerate(main_comp)}
        n = len(main_comp)
        s0 = {remap[u]: remap[s0_raw[u]] for u in main_comp}
        s1 = {remap[u]: remap[s1_raw[u]] for u in main_comp}
    else:
        n, s0, s1 = n_raw, s0_raw, s1_raw

    s_inf = perm_compose(s1, s0)
    c0_list = perm_to_cycles(s0)
    c1_list = perm_to_cycles(s1)
    cinf_list = perm_to_cycles(s_inf)

    chi = len(c0_list) + len(c1_list) + len(cinf_list) - n
    genus = (2 - chi) // 2

    pw = tuple(sorted((len(c) for c in c0_list), reverse=True))
    pb = tuple(sorted((len(c) for c in c1_list), reverse=True))
    pf = tuple(sorted((len(c) for c in cinf_list), reverse=True))

    aut_ord = compute_automorphism_order(n, s0, s1)
    mon_ord = compute_monodromy_order(n, s0, s1)

    t_n, t_m, t_l = _lcm_list(pw), _lcm_list(pb), _lcm_list(pf)
    angle_sum = 1.0 / t_n + 1.0 / t_m + 1.0 / t_l
    if angle_sum > 1.0 + 1e-9:
        geom = "esférica"
    elif abs(angle_sum - 1.0) <= 1e-9:
        geom = "euclídea"
    else:
        geom = "hiperbólica"

    inv = DessinInvariants(
        degree=n,
        genus=genus,
        euler_char=chi,
        connected=connected,
        n_components=len(comps),
        sigma_0=c0_list,
        sigma_1=c1_list,
        sigma_inf=cinf_list,
        passport_white=pw,
        passport_black=pb,
        passport_face=pf,
        monodromy_order=mon_ord,
        automorphism_order=aut_ord,
        is_regular=(aut_ord == n),
        is_uniform=(len(set(pw)) == 1 and len(set(pb)) == 1 and len(set(pf)) == 1),
        is_clean=all(v <= 2 for v in pb),
        is_tree=(genus == 0 and len(pf) == 1),
        triangle_type=(t_n, t_m, t_l),
        geometry_type=geom,
    )
    return inv, n, s0, s1


def build_subdivided_triangulation(
    n: int,
    s0: Dict[int, int],
    s1: Dict[int, int],
    subdivision_level: int = 3,
) -> SubdividedMesh:
    """
    Construye exactamente el Delta-complejo T(D) de 2N triángulos (T_j^+ blancos y
    T_j^- sombreados) usando pegado explícito de semi-aristas, y aplica `subdivision_level`
    rondas de subdivisión 1-a-4 (Loop) para obtener una malla simplicial orientada
    válida (incluso para dessins con aristas múltiples o 1 solo vértice, como Klein).
    """
    if subdivision_level < 2:
        subdivision_level = 2  # mínimo 2 para garantizar complejo simplicial estricto siempre

    s_inf = perm_compose(s1, s0)
    s0_inv = perm_invert(s0)
    s1_inv = perm_invert(s1)

    c0_list = perm_to_cycles(s0)
    c1_list = perm_to_cycles(s1)
    cinf_list = perm_to_cycles(s_inf)

    # Asignar IDs de vértices originales: blancos, luego negros, luego caras
    w_of: Dict[int, int] = {}
    b_of: Dict[int, int] = {}
    f_of: Dict[int, int] = {}

    white_vids = list(range(len(c0_list)))
    offset_b = len(c0_list)
    black_vids = list(range(offset_b, offset_b + len(c1_list)))
    offset_f = offset_b + len(c1_list)
    face_vids = list(range(offset_f, offset_f + len(cinf_list)))

    for idx, cyc in enumerate(c0_list):
        for e in cyc:
            w_of[e] = white_vids[idx]
    for idx, cyc in enumerate(c1_list):
        for e in cyc:
            b_of[e] = black_vids[idx]
    for idx, cyc in enumerate(cinf_list):
        for e in cyc:
            f_of[e] = face_vids[idx]

    n_verts = offset_f + len(cinf_list)

    # 2N triángulos:
    #   t = 2*(j-1)     -> T_j^+ (blanco):   vértices (w(j), b(j), f(j))   [CCW]
    #   t = 2*(j-1) + 1 -> T_j^- (sombreado): vértices (b(j), w(j), f(s1(j))) [CCW]
    # Semi-aristas de triángulo t:
    #   slot 0: v0 -> v1
    #   slot 1: v1 -> v2
    #   slot 2: v2 -> v0
    # Para T_j^+:
    #   slot 0: w(j) -> b(j)      [dessin e_j]  <-> T_j^- slot 0: b(j) -> w(j)
    #   slot 1: b(j) -> f(j)      [ray_one]     <-> T_{s1^{-1}(j)}^- slot 2: f(j) -> b(j)
    #   slot 2: f(j) -> w(j)      [ray_zero]    <-> T_{s0(j)}^- slot 1: w(j) -> f(j)
    n_tris = 2 * n
    tris = np.zeros((n_tris, 3), dtype=np.int32)
    tri_shaded = np.zeros(n_tris, dtype=bool)
    tri_edge = np.zeros(n_tris, dtype=np.int32)
    twin = np.full(3 * n_tris, -1, dtype=np.int32)

    for j in range(1, n + 1):
        tp = 2 * (j - 1)
        tm = tp + 1
        tris[tp] = [w_of[j], b_of[j], f_of[j]]
        tri_shaded[tp] = False
        tri_edge[tp] = j

        tris[tm] = [b_of[j], w_of[j], f_of[s1[j]]]
        tri_shaded[tm] = True
        tri_edge[tm] = j

        # Pegado slot 0: T_j^+ (0) <-> T_j^- (0)
        twin[3 * tp + 0] = 3 * tm + 0
        twin[3 * tm + 0] = 3 * tp + 0

        # Pegado slot 1 de T_j^+: b(j) -> f(j) <-> slot 2 de T_{s1^{-1}(j)}^-: f(j) -> b(j)
        k = s1_inv[j]
        tm_k = 2 * (k - 1) + 1
        twin[3 * tp + 1] = 3 * tm_k + 2
        twin[3 * tm_k + 2] = 3 * tp + 1

        # Pegado slot 2 de T_j^+: f(j) -> w(j) <-> slot 1 de T_{s0(j)}^-: w(j) -> f(j)
        m = s0[j]
        tm_m = 2 * (m - 1) + 1
        twin[3 * tp + 2] = 3 * tm_m + 1
        twin[3 * tm_m + 1] = 3 * tp + 2

    assert np.all(twin >= 0), "Error de pegado en el Delta-complejo T(D)"

    # Rastrear cadenas de vértices de las N aristas originales de cada tipo
    # Cada cadena se representa como lista de semi-aristas (h_0, h_1, ...) que la recorren
    # en dirección positiva (w->b para dessin, f->w para ray_zero, b->f para ray_one).
    dessin_he_chains = [[3 * (2 * (j - 1)) + 0] for j in range(1, n + 1)]
    ray_one_he_chains = [[3 * (2 * (j - 1)) + 1] for j in range(1, n + 1)]
    ray_zero_he_chains = [[3 * (2 * (j - 1)) + 2] for j in range(1, n + 1)]

    # Aplicar `subdivision_level` rondas de subdivisión 1-a-4 sobre el complejo de semi-aristas
    for _ in range(subdivision_level):
        n_he = 3 * n_tris
        mid_vid = np.full(n_he, -1, dtype=np.int32)
        for h in range(n_he):
            if mid_vid[h] == -1:
                tw = twin[h]
                mid_vid[h] = n_verts
                mid_vid[tw] = n_verts
                n_verts += 1

        new_n_tris = 4 * n_tris
        new_tris = np.zeros((new_n_tris, 3), dtype=np.int32)
        new_shaded = np.zeros(new_n_tris, dtype=bool)
        new_edge = np.zeros(new_n_tris, dtype=np.int32)
        new_twin = np.full(3 * new_n_tris, -1, dtype=np.int32)

        # Para cada triángulo t = (v0, v1, v2) con puntos medios m0 (en v0-v1), m1 (en v1-v2), m2 (en v2-v0):
        #   sub 0: (v0, m0, m2)
        #   sub 1: (m0, v1, m1)
        #   sub 2: (m2, m1, v2)
        #   sub 3: (m0, m1, m2)  [triángulo central]
        # Mapeo de cada semi-arista padre h = 3*t + slot a sus 2 semi-aristas hijas ordenadas:
        #   slot 0 (v0->v1): (sub0 slot 0: v0->m0, sub1 slot 0: m0->v1)
        #   slot 1 (v1->v2): (sub1 slot 1: v1->m1, sub2 slot 1: m1->v2)
        #   slot 2 (v2->v0): (sub2 slot 2: v2->m2, sub0 slot 2: m2->v0)
        child_he = np.zeros((n_he, 2), dtype=np.int32)

        for t in range(n_tris):
            v0, v1, v2 = tris[t]
            m0 = mid_vid[3 * t + 0]
            m1 = mid_vid[3 * t + 1]
            m2 = mid_vid[3 * t + 2]

            s0_t = 4 * t + 0
            s1_t = 4 * t + 1
            s2_t = 4 * t + 2
            s3_t = 4 * t + 3

            new_tris[s0_t] = [v0, m0, m2]
            new_tris[s1_t] = [m0, v1, m1]
            new_tris[s2_t] = [m2, m1, v2]
            new_tris[s3_t] = [m0, m1, m2]

            sh = tri_shaded[t]
            oe = tri_edge[t]
            new_shaded[s0_t:s3_t + 1] = sh
            new_edge[s0_t:s3_t + 1] = oe

            # Pegados internos con el triángulo central s3_t = (m0, m1, m2)
            # s0_t slot 1 (m0->m2) <-> s3_t slot 2 (m2->m0)
            new_twin[3 * s0_t + 1] = 3 * s3_t + 2
            new_twin[3 * s3_t + 2] = 3 * s0_t + 1
            # s1_t slot 2 (m1->m0) <-> s3_t slot 0 (m0->m1)
            new_twin[3 * s1_t + 2] = 3 * s3_t + 0
            new_twin[3 * s3_t + 0] = 3 * s1_t + 2
            # s2_t slot 0 (m2->m1) <-> s3_t slot 1 (m1->m2)
            new_twin[3 * s2_t + 0] = 3 * s3_t + 1
            new_twin[3 * s3_t + 1] = 3 * s2_t + 0

            # Registrar semi-aristas hijas de frontera
            child_he[3 * t + 0] = [3 * s0_t + 0, 3 * s1_t + 0]
            child_he[3 * t + 1] = [3 * s1_t + 1, 3 * s2_t + 1]
            child_he[3 * t + 2] = [3 * s2_t + 2, 3 * s0_t + 2]

        # Pegados externos: si h <-> tw, entonces child(h)[0] <-> child(tw)[1] y child(h)[1] <-> child(tw)[0]
        for h in range(n_he):
            tw = twin[h]
            c0, c1 = child_he[h]
            t0, t1 = child_he[tw]
            new_twin[c0] = t1
            new_twin[c1] = t0

        # Refinar cadenas de semi-aristas
        def _refine(chains: List[List[int]]) -> List[List[int]]:
            out = []
            for ch in chains:
                nch = []
                for h in ch:
                    nch.append(int(child_he[h, 0]))
                    nch.append(int(child_he[h, 1]))
                out.append(nch)
            return out

        dessin_he_chains = _refine(dessin_he_chains)
        ray_one_he_chains = _refine(ray_one_he_chains)
        ray_zero_he_chains = _refine(ray_zero_he_chains)

        tris = new_tris
        tri_shaded = new_shaded
        tri_edge = new_edge
        twin = new_twin
        n_tris = new_n_tris

    # Convertir cadenas de semi-aristas en cadenas de vértices
    def _he_to_vchain(he_chains: List[List[int]]) -> List[List[int]]:
        vchains = []
        for ch in he_chains:
            vc = []
            for h in ch:
                t = h // 3
                slot = h % 3
                vc.append(int(tris[t, slot]))
            last_h = ch[-1]
            vc.append(int(tris[last_h // 3, (last_h % 3 + 1) % 3]))
            vchains.append(vc)
        return vchains

    return SubdividedMesh(
        n_vertices=n_verts,
        triangles=tris,
        twin=twin,
        tri_is_shaded=tri_shaded,
        tri_orig_edge=tri_edge,
        white_vids=white_vids,
        black_vids=black_vids,
        face_vids=face_vids,
        dessin_edge_chains=_he_to_vchain(dessin_he_chains),
        ray_zero_chains=_he_to_vchain(ray_zero_he_chains),
        ray_one_chains=_he_to_vchain(ray_one_he_chains),
        subdivision_level=subdivision_level,
    )
