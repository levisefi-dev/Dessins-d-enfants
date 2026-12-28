"""
belyi_engine.presets
====================
Biblioteca de ejemplos icónicos (géneros 0, 1, 2 y 3) directamente correspondientes
a las notas de estudio de la Parte II.
"""
from __future__ import annotations

import math
from typing import Dict, List
from .models import Edge2D, RibbonGraph, Vertex2D


def _make_star_z4() -> RibbonGraph:
    verts = [Vertex2D(0, 0.0, 0.0, "white")]
    edges = []
    for k in range(4):
        ang = k * math.pi / 2.0
        verts.append(Vertex2D(k + 1, 1.8 * math.cos(ang), 1.8 * math.sin(ang), "black"))
        edges.append(Edge2D(k + 1, 0, k + 1))
    return RibbonGraph(vertices=verts, edges=edges, name="Estrella z⁴ (g=0, regular)")


def _make_y_tree() -> RibbonGraph:
    verts = [
        Vertex2D(0, -0.5, 0.0, "white"),     # val 3
        Vertex2D(1, 1.4, 0.0, "black"),      # val 2
        Vertex2D(2, 2.8, 0.0, "white"),      # val 1
        Vertex2D(3, -1.7, 1.2, "black"),     # val 1
        Vertex2D(4, -1.7, -1.2, "black"),    # val 1
    ]
    edges = [
        Edge2D(1, 0, 3),
        Edge2D(2, 0, 4),
        Edge2D(3, 0, 1),
        Edge2D(4, 2, 1),
    ]
    return RibbonGraph(vertices=verts, edges=edges, name="Árbol en Y: −256/27 z³(z−1) (g=0)")


def _make_chain4() -> RibbonGraph:
    verts = [
        Vertex2D(0, -2.6, 0.0, "black"),
        Vertex2D(1, -1.3, 0.0, "white"),
        Vertex2D(2, 0.0, 0.0, "black"),
        Vertex2D(3, 1.3, 0.0, "white"),
        Vertex2D(4, 2.6, 0.0, "black"),
    ]
    edges = [
        Edge2D(1, 1, 0),
        Edge2D(2, 1, 2),
        Edge2D(3, 3, 2),
        Edge2D(4, 3, 4),
    ]
    return RibbonGraph(vertices=verts, edges=edges, name="Cadena: 16 z²(z−1)² (g=0)")


def _make_lollipop() -> RibbonGraph:
    verts = [
        Vertex2D(0, 1.4, 0.0, "white"),   # val 3
        Vertex2D(1, -1.4, 0.0, "black"),  # val 2
        Vertex2D(2, 0.0, 0.0, "black"),   # val 1 (rabillo interior)
    ]
    edges = [
        Edge2D(1, 0, 1, curve_offset=1.6),
        Edge2D(2, 0, 1, curve_offset=-1.6),
        Edge2D(3, 0, 2, curve_offset=0.0),
    ]
    return RibbonGraph(vertices=verts, edges=edges, name="Cuchara: 4/27 (1−z)³/z² (g=0)")


def _make_jnorm() -> RibbonGraph:
    verts = [
        Vertex2D(0, 0.0, 1.5, "white"),
        Vertex2D(1, 0.0, -1.5, "white"),
        Vertex2D(2, -1.8, 0.0, "black"),
        Vertex2D(3, 0.0, 0.0, "black"),
        Vertex2D(4, 1.8, 0.0, "black"),
    ]
    edges = [
        Edge2D(1, 0, 2, curve_offset=-0.4),
        Edge2D(2, 0, 3, curve_offset=0.0),
        Edge2D(3, 0, 4, curve_offset=0.4),
        Edge2D(4, 1, 2, curve_offset=0.4),
        Edge2D(5, 1, 3, curve_offset=0.0),
        Edge2D(6, 1, 4, curve_offset=-0.4),
    ]
    return RibbonGraph(vertices=verts, edges=edges, name="Normalización j_norm (g=0, Σ₃)")


def _make_chiral_tree(sign: int = 1) -> RibbonGraph:
    verts = [
        Vertex2D(0, 0.0, 0.0, "black"),           # val 3
        Vertex2D(1, -1.5, 0.0, "white"),          # val 3
        Vertex2D(2, -2.5, 1.0, "black"),
        Vertex2D(3, -2.5, -1.0, "black"),
        Vertex2D(4, 1.5, 0.0, "white"),           # val 2
        Vertex2D(5, 2.7, 0.0, "black"),
        Vertex2D(6, 0.0, 1.5 * sign, "white"),    # val 1 (arriba o abajo)
    ]
    edges = [
        Edge2D(1, 1, 0),
        Edge2D(2, 4, 0),
        Edge2D(3, 6, 0),
        Edge2D(4, 1, 2),
        Edge2D(5, 1, 3),
        Edge2D(6, 4, 5),
    ]
    lbl = "Árbol quiral f₊ (g=0, ℚ(i))" if sign > 0 else "Árbol quiral f₋ = conj(f₊) (g=0)"
    return RibbonGraph(vertices=verts, edges=edges, name=lbl)


def _make_torus_hex() -> RibbonGraph:
    # Mismo grafo abstracto K_{2,3} que j_norm, pero con orden cíclico (4,5,6) en el 2o blanco!
    verts = [
        Vertex2D(0, 0.0, 1.5, "white"),
        Vertex2D(1, 0.0, -1.5, "white"),
        Vertex2D(2, -1.8, 0.0, "black"),
        Vertex2D(3, 0.0, 0.0, "black"),
        Vertex2D(4, 1.8, 0.0, "black"),
    ]
    edges = [
        Edge2D(1, 0, 2, curve_offset=-0.3),
        Edge2D(2, 0, 3, curve_offset=0.0),
        Edge2D(3, 0, 4, curve_offset=0.3),
        Edge2D(4, 1, 2, curve_offset=0.3),
        Edge2D(5, 1, 3, curve_offset=0.0),
        Edge2D(6, 1, 4, curve_offset=-0.3),
    ]
    return RibbonGraph(
        vertices=verts,
        edges=edges,
        explicit_cyclic_white={0: [1, 2, 3], 1: [4, 5, 6]},
        explicit_cyclic_black={2: [1, 4], 3: [2, 5], 4: [3, 6]},
        name="Toro hexagonal Γ₃,₂,₆: y²=x³−1 (g=1, j=0)",
    )


def _make_torus_sq() -> RibbonGraph:
    # 1 blanco (val 4), 2 negros (val 2): sigma_0 = (1,2,3,4), sigma_1 = (1,3)(2,4)
    verts = [
        Vertex2D(0, 0.0, 0.0, "white"),
        Vertex2D(1, 1.8, 0.0, "black"),
        Vertex2D(2, -1.8, 0.0, "black"),
    ]
    edges = [
        Edge2D(1, 0, 1, curve_offset=0.9),
        Edge2D(2, 0, 2, curve_offset=0.9),
        Edge2D(3, 0, 1, curve_offset=-0.9),
        Edge2D(4, 0, 2, curve_offset=-0.9),
    ]
    return RibbonGraph(
        vertices=verts,
        edges=edges,
        explicit_cyclic_white={0: [1, 2, 3, 4]},
        explicit_cyclic_black={1: [1, 3], 2: [2, 4]},
        name="Toro cuadrado Γ₄,₂,₄: y²=x³−x (g=1, j=1728)",
    )


def _make_torus_galois(plus: bool = True) -> RibbonGraph:
    # C_+ vs C_-: y^2 = x(x-1)(x -/+ sqrt(2)), beta = -4(x^2-1)/(x^2-2)^2
    # 1 negro (val 8), 4 blancos (w2, w4, leaf3, leaf7)
    verts = [
        Vertex2D(0, 0.0, 0.0, "black"),
        Vertex2D(1, 2.0, 0.0, "white"),   # w2: (1, 5)
        Vertex2D(2, -2.0, 0.0, "white"),  # w4: (2,8,6,4) o (2,4,6,8)
        Vertex2D(3, 0.0, 1.8, "white"),   # leaf 3
        Vertex2D(4, 0.0, -1.8, "white"),  # leaf 7
    ]
    edges = [
        Edge2D(1, 1, 0, curve_offset=0.6),
        Edge2D(2, 2, 0, curve_offset=1.4),
        Edge2D(3, 3, 0, curve_offset=0.0),
        Edge2D(4, 2, 0, curve_offset=0.5),
        Edge2D(5, 1, 0, curve_offset=-0.6),
        Edge2D(6, 2, 0, curve_offset=-0.5),
        Edge2D(7, 4, 0, curve_offset=0.0),
        Edge2D(8, 2, 0, curve_offset=-1.4),
    ]
    cyc_w4 = [2, 8, 6, 4] if plus else [2, 4, 6, 8]
    name = "Toro Galois C₊: j = 2432+384√2 (g=1)" if plus else "Toro Galois C₋: j = 2432−384√2 (g=1)"
    return RibbonGraph(
        vertices=verts,
        edges=edges,
        explicit_cyclic_white={1: [1, 5], 2: cyc_w4, 3: [3], 4: [7]},
        explicit_cyclic_black={0: [1, 2, 3, 4, 5, 6, 7, 8]},
        name=name,
    )


def _make_genus2_hyperelliptic() -> RibbonGraph:
    # S_2: y^2 = x^6 - 1, beta = x^6 (g=2, regular, Gamma_{6,2,6})
    verts = [
        Vertex2D(0, -2.2, 0.0, "white"),
        Vertex2D(1, 2.2, 0.0, "white"),
    ]
    edges = []
    ys = [-1.8, -1.08, -0.36, 0.36, 1.08, 1.8]
    for k in range(6):
        bid = 2 + k
        verts.append(Vertex2D(bid, 0.0, ys[k], "black"))
        edges.append(Edge2D(k + 1, 0, bid))
        edges.append(Edge2D(k + 7, 1, bid))
    return RibbonGraph(
        vertices=verts,
        edges=edges,
        explicit_cyclic_white={0: [1, 2, 3, 4, 5, 6], 1: [7, 8, 9, 10, 11, 12]},
        explicit_cyclic_black={2 + k: [k + 1, k + 7] for k in range(6)},
        name="Doble dona Γ₆,₂,₆: y²=x⁶−1 (g=2, regular)",
    )


def _make_klein_quartic() -> RibbonGraph:
    # Cuártica de Klein: y^7 = x(x-1)^2, beta = x (g=3, regular, Gamma_{7,7,7})
    verts = [
        Vertex2D(0, -1.9, 0.0, "white"),
        Vertex2D(1, 1.9, 0.0, "black"),
    ]
    offsets = [-2.1, -1.4, -0.7, 0.0, 0.7, 1.4, 2.1]
    edges = [Edge2D(k + 1, 0, 1, curve_offset=offsets[k]) for k in range(7)]
    return RibbonGraph(
        vertices=verts,
        edges=edges,
        explicit_cyclic_white={0: [1, 2, 3, 4, 5, 6, 7]},
        explicit_cyclic_black={1: [1, 3, 5, 7, 2, 4, 6]},
        name="Cuártica de Klein Γ₇,₇,₇: X³Y+Y³Z+Z³X=0 (g=3)",
    )


def _make_fermat_k44() -> RibbonGraph:
    # Cuártica de Fermat K_{4,4}: X^4 + Y^4 + Z^4 = 0, beta = -Z^4/Y^4 (g=3, regular, Gamma_{4,4,4})
    ys = [-1.8, -0.6, 0.6, 1.8]
    verts = [Vertex2D(i, -1.6, ys[i], "white") for i in range(4)] + [
        Vertex2D(4 + j, 1.6, ys[j], "black") for j in range(4)
    ]
    s0_cycs = [[1, 4, 3, 2], [5, 6, 7, 8], [9, 10, 11, 12], [13, 16, 15, 14]]
    s1_cycs = [[1, 13, 12, 8], [2, 14, 11, 7], [3, 15, 10, 6], [4, 16, 9, 5]]
    w_of = {e: i for i, c in enumerate(s0_cycs) for e in c}
    b_of = {e: 4 + j for j, c in enumerate(s1_cycs) for e in c}
    edges = [Edge2D(e, w_of[e], b_of[e]) for e in range(1, 17)]
    return RibbonGraph(
        vertices=verts,
        edges=edges,
        explicit_cyclic_white={i: list(s0_cycs[i]) for i in range(4)},
        explicit_cyclic_black={4 + j: list(s1_cycs[j]) for j in range(4)},
        name="Cuártica de Fermat K₄,₄: X⁴+Y⁴+Z⁴=0 (g=3, regular)",
    )


def _make_genus3_hyperelliptic() -> RibbonGraph:
    # S_3: y^2 = x^8 - 1, beta = x^8 (g=3, hiperelíptica regular, Gamma_{8,2,8})
    verts = [
        Vertex2D(0, -2.3, 0.0, "white"),
        Vertex2D(1, 2.3, 0.0, "white"),
    ]
    edges = []
    ys = [-2.1, -1.5, -0.9, -0.3, 0.3, 0.9, 1.5, 2.1]
    for k in range(8):
        bid = 2 + k
        verts.append(Vertex2D(bid, 0.0, ys[k], "black"))
        edges.append(Edge2D(k + 1, 0, bid))
        edges.append(Edge2D(k + 9, 1, bid))
    return RibbonGraph(
        vertices=verts,
        edges=edges,
        explicit_cyclic_white={0: list(range(1, 9)), 1: list(range(9, 17))},
        explicit_cyclic_black={2 + k: [k + 1, k + 9] for k in range(8)},
        name="Triple dona Γ₈,₂,₈: y²=x⁸−1 (g=3, hiperelíptica)",
    )


def _make_genus4_hyperelliptic() -> RibbonGraph:
    # S_4: y^2 = x^{10} - 1, beta = x^{10} (g=4, hiperelíptica regular, Gamma_{10,2,10})
    verts = [
        Vertex2D(0, -2.4, 0.0, "white"),
        Vertex2D(1, 2.4, 0.0, "white"),
    ]
    edges = []
    ys = [-2.25 + 0.5 * k for k in range(10)]
    for k in range(10):
        bid = 2 + k
        verts.append(Vertex2D(bid, 0.0, ys[k], "black"))
        edges.append(Edge2D(k + 1, 0, bid))
        edges.append(Edge2D(k + 11, 1, bid))
    return RibbonGraph(
        vertices=verts,
        edges=edges,
        explicit_cyclic_white={0: list(range(1, 11)), 1: list(range(11, 21))},
        explicit_cyclic_black={2 + k: [k + 1, k + 11] for k in range(10)},
        name="Cuádruple dona Γ₁₀,₂,₁₀: y²=x¹⁰−1 (g=4, hiperelíptica)",
    )


def get_presets() -> List[RibbonGraph]:
    return [
        _make_star_z4(),
        _make_y_tree(),
        _make_chain4(),
        _make_lollipop(),
        _make_jnorm(),
        _make_chiral_tree(+1),
        _make_chiral_tree(-1),
        _make_torus_hex(),
        _make_torus_sq(),
        _make_torus_galois(True),
        _make_torus_galois(False),
        _make_genus2_hyperelliptic(),
        _make_klein_quartic(),
        _make_fermat_k44(),
        _make_genus3_hyperelliptic(),
        _make_genus4_hyperelliptic(),
    ]
