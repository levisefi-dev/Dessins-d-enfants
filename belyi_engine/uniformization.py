"""
belyi_engine.uniformization
===========================
Estimación de alta precisión de pares de Belyi (S, beta) para superficies
hiperbólicas de género g >= 2 mediante el Teorema de Uniformización:

  S ~= D / K,   K <= Gamma_{n,m,l} <= PSU(1, 1)

Implementa el método numérico de Klug-Musty-Schiavone-Voight (KMSV, 2014):
  1. Construcción exacta del triángulo hiperbólico Delta(n, m, l) en el disco de
     Poincaré D y generadores elípticos delta_0, delta_1, delta_inf in PSU(1,1).
  2. Dominio fundamental hiperbólico F_K = union_{e=1}^N gamma_e(Q_1) recentrado
     en su circuncentro hiperbólico para minimizar max |w| en F_K, y extracción
     de los emparejamientos de frontera (generadores fuchsianos h_s in K).
  3. Colocación automorfa ponderada por la norma de Petersson (1 - |w|^2) sobre
     series de potencias f(w) = sum_k c_k (w/R)^k -> base de g diferenciales
     holomorfas exactas omega_1, ..., omega_g in H^0(S, Omega^1_S).
  4. Integración analítica término a término + reducción simpléctica entera de la
     matriz de intersección de la frontera -> matriz de períodos de Riemann Omega
     en H_g con 9-14 dígitos de precisión.
  5. Reconstrucción de la ecuación algebraica explícita de S (y mapa de Belyi beta):
     - g = 2: curva hiperelíptica canónica y^2 = P_6(x) normalizada por Möbius +
       verificación/recuperación de beta(x, y).
     - g = 3: detección hiperelíptica vs cuártica plana canónica Q(X, Y, Z) = 0
       en P^2(C) con normalización diagonal (recupera X^3 Y + Y^3 Z + Z^3 X = 0
       para la cuártica de Klein).
     - g >= 4: detección hiperelíptica o cuádricas canónicas en P^{g-1}(C).
"""
from __future__ import annotations

import cmath
import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from .models import DessinInvariants


# ---------------------------------------------------------------------------
# Aritmética hiperbólica en PSU(1, 1) sobre el disco de Poincaré D
# ---------------------------------------------------------------------------

def _mobius_apply(M: np.ndarray, z):
    return (M[0, 0] * z + M[0, 1]) / (M[1, 0] * z + M[1, 1])


def _mobius_deriv(M: np.ndarray, z):
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    denom = M[1, 0] * z + M[1, 1]
    return det / (denom * denom)


def _psu11_norm(M: np.ndarray) -> np.ndarray:
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    return M / cmath.sqrt(det)


def _mobius_translate(a: complex) -> np.ndarray:
    """Transformación en PSU(1,1) que envía 0 -> a (su inversa envía a -> 0)."""
    s = 1.0 / math.sqrt(max(1.0 - abs(a) ** 2, 1e-15))
    return s * np.array([[1.0, a], [a.conjugate(), 1.0]], dtype=np.complex128)


def _hyperbolic_triangle(n: int, m: int, l: int):
    """Construye el triángulo hiperbólico exacto Delta(n, m, l) en D y sus rotaciones."""
    alpha = math.pi / n
    beta = math.pi / m
    gamma = math.pi / l
    if 1.0 / n + 1.0 / m + 1.0 / l >= 1.0 - 1e-12:
        raise ValueError(f"El grupo triangular ({n},{m},{l}) no es hiperbólico.")

    cosh_c = (math.cos(gamma) + math.cos(alpha) * math.cos(beta)) / (math.sin(alpha) * math.sin(beta))
    cosh_b = (math.cos(beta) + math.cos(alpha) * math.cos(gamma)) / (math.sin(alpha) * math.sin(gamma))
    c = math.acosh(max(cosh_c, 1.0 + 1e-15))
    b = math.acosh(max(cosh_b, 1.0 + 1e-15))

    r1 = math.tanh(0.5 * c)
    r_inf = math.tanh(0.5 * b)
    v0 = 0.0 + 0.0j
    v1 = complex(r1, 0.0)
    v_inf = r_inf * cmath.exp(1j * alpha)

    d0 = np.array([[cmath.exp(1j * alpha), 0.0], [0.0, cmath.exp(-1j * alpha)]], dtype=np.complex128)
    T1 = _mobius_translate(v1)
    T1_inv = _mobius_translate(-v1)
    R1 = np.array([[cmath.exp(1j * beta), 0.0], [0.0, cmath.exp(-1j * beta)]], dtype=np.complex128)
    d1 = _psu11_norm(T1 @ R1 @ T1_inv)
    d_inf = _psu11_norm(np.linalg.inv(d1 @ d0))
    return v0, v1, v_inf, d0, d1, d_inf


def _geodesic_sample(a: complex, b: complex, n_pts: int) -> np.ndarray:
    """Muestrea n_pts nodos de Chebyshev sobre la geodésica hiperbólica entre a y b en D."""
    Ta = _mobius_translate(a)
    Ta_inv = _mobius_translate(-a)
    b_t = _mobius_apply(Ta_inv, b)
    dist = 2.0 * math.atanh(min(abs(b_t), 1.0 - 1e-12))
    ang = cmath.phase(b_t)
    k = np.arange(1, n_pts + 1, dtype=np.float64)
    ts = 0.5 * (1.0 - np.cos((2.0 * k - 1.0) * math.pi / (2.0 * n_pts)))
    rs = np.tanh(0.5 * dist * ts)
    return _mobius_apply(Ta, rs * np.exp(1j * ang))


def _recenter_domain(gammas: List[np.ndarray], local_verts: Tuple[complex, ...]) -> np.ndarray:
    """Calcula la traslación hiperbólica que acerca F_K a su circuncentro minimax en D."""
    pts = np.array([_mobius_apply(gm, v) for gm in gammas for v in local_verts], dtype=np.complex128)
    center = 0.0 + 0.0j
    for _ in range(25):
        shifted = _mobius_apply(_mobius_translate(-center), pts)
        r = np.abs(shifted)
        rmax = max(float(r.max()), 1e-9)
        w = (r / rmax) ** 6
        step = complex(np.sum(w * shifted) / np.sum(w))
        if abs(step) < 1e-6:
            break
        center = complex(_mobius_apply(_mobius_translate(center), 0.65 * step))
    return _mobius_translate(-center)


# ---------------------------------------------------------------------------
# Reducción simpléctica general sobre Z para matrices antisimétricas de rango 2g
# ---------------------------------------------------------------------------

def _general_symplectic_basis_int(W_in: np.ndarray, genus: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Dada una matriz antisimétrica entera W (r x r) de rango 2g, halla dos matrices
    enteras M_A, M_B (g x r) cuyas filas forman una base simpléctica canónica:
      [M_A; M_B] @ W @ [M_A; M_B]^T = J_{2g} = [[0, I_g], [-I_g, 0]].
    Devuelve (M_A, M_B) o None si la reducción no encuentra rango 2g unimodular.
    """
    r = W_in.shape[0]
    W = np.rint(W_in).astype(np.int64).copy()
    M = np.eye(r, dtype=np.int64)

    def _swap(i: int, j: int):
        if i == j:
            return
        W[[i, j], :] = W[[j, i], :]
        W[:, [i, j]] = W[:, [j, i]]
        M[[i, j], :] = M[[j, i], :]

    def _add_row(dst: int, src: int, k: int):
        if k == 0:
            return
        W[dst, :] += k * W[src, :]
        W[:, dst] += k * W[:, src]
        M[dst, :] += k * M[src, :]

    def _neg_row(i: int):
        W[i, :] = -W[i, :]
        W[:, i] = -W[:, i]
        M[i, :] = -M[i, :]

    a_rows: List[int] = []
    b_rows: List[int] = []

    for pair_idx in range(genus):
        i0 = 2 * pair_idx
        j0 = i0 + 1
        if j0 >= r:
            return None

        # Reducir pivote mínimo positivo en el bloque restante [i0:, i0:]
        for _ in range(80):
            best = None
            best_abs = None
            for p in range(i0, r):
                for q in range(p + 1, r):
                    val = abs(int(W[p, q]))
                    if val > 0 and (best_abs is None or val < best_abs):
                        best_abs = val
                        best = (p, q)
            if best is None:
                return None
            p, q = best
            _swap(i0, p)
            if q == i0:
                q = p
            _swap(j0, q)
            if W[i0, j0] < 0:
                _neg_row(j0)
            piv = int(W[i0, j0])

            # Eliminar restos en fila i0 y fila j0
            changed = False
            for k in range(j0 + 1, r):
                if W[i0, k] != 0:
                    quot = int(W[i0, k]) // piv
                    if quot != 0:
                        _add_row(k, j0, -quot)
                        changed = True
                if W[j0, k] != 0:
                    quot = int(W[j0, k]) // piv
                    if quot != 0:
                        _add_row(k, i0, +quot)
                        changed = True
            if not changed and np.all(W[i0, j0 + 1 :] == 0) and np.all(W[j0, j0 + 1 :] == 0):
                break

        if int(W[i0, j0]) != 1:
            return None
        a_rows.append(i0)
        b_rows.append(j0)

    M_A = M[a_rows, :].astype(np.float64)
    M_B = M[b_rows, :].astype(np.float64)
    return M_A, M_B


# ---------------------------------------------------------------------------
# Formateo limpio de números complejos y polinomios algebraicos
# ---------------------------------------------------------------------------

def _fmt_c(z: complex, digits: int = 4) -> str:
    re, im = float(z.real), float(z.imag)
    if abs(re) < 1e-5:
        re = 0.0
    if abs(im) < 1e-5:
        im = 0.0
    if im == 0.0:
        return f"{re:.{digits}g}"
    if re == 0.0:
        return f"{im:.{digits}g}i"
    s = "+" if im >= 0 else "-"
    return f"({re:.{digits}g}{s}{abs(im):.{digits}g}i)"


def _format_poly_1d(coeffs_desc: np.ndarray, var: str = "x") -> str:
    """Formatea un polinomio con coeficientes en potencias DECRECIENTES."""
    deg = len(coeffs_desc) - 1
    parts = []
    for idx, c in enumerate(coeffs_desc):
        p = deg - idx
        re, im = float(c.real), float(c.imag)
        if abs(re) < 1e-5:
            re = 0.0
        if abs(im) < 1e-5:
            im = 0.0
        if re == 0.0 and im == 0.0:
            continue
        z = complex(re, im)
        v_str = "" if p == 0 else (var if p == 1 else f"{var}^{p}")
        if not parts:
            if p > 0 and abs(z - 1.0) < 1e-5:
                parts.append(v_str)
            elif p > 0 and abs(z + 1.0) < 1e-5:
                parts.append(f"-{v_str}")
            elif im == 0.0:
                parts.append(f"{re:.4g}{v_str}")
            else:
                parts.append(f"{_fmt_c(z)}{v_str}")
        else:
            if im == 0.0:
                sign = " + " if re >= 0 else " - "
                mag = abs(re)
                if p > 0 and abs(mag - 1.0) < 1e-5:
                    parts.append(f"{sign}{v_str}")
                else:
                    parts.append(f"{sign}{mag:.4g}{v_str}")
            else:
                parts.append(f" + {_fmt_c(z)}{v_str}")
    return "".join(parts) if parts else "0"


def _apply_mobius_1d(a: complex, b: complex, c: complex, d: complex, z: np.ndarray) -> np.ndarray:
    return (a * z + b) / (c * z + d)


def _compute_automorphisms_and_quotients(
    N: int,
    s0: List[int],
    s1: List[int],
) -> Tuple[List[List[int]], List[List[int]], List[str]]:
    """
    Calcula el grupo de automorfismos Aut(D) = Z_{S_N}(Mon(D)), selecciona un
    subgrupo abeliano maximal para diagonalizar H^0(S, Omega^1_S) y analiza
    los cocientes intermedios S -> S/<phi> -> P^1 (Guillot, Prop. 3.15).
    """
    if N > 96:
        return [], [], []

    auts: List[List[int]] = []
    for img0 in range(N):
        phi = [-1] * N
        phi[0] = img0
        stack = [0]
        ok = True
        while stack and ok:
            u = stack.pop()
            pu = phi[u]
            for s in (s0, s1):
                v = s[u]
                pv = s[pu]
                if phi[v] != -1:
                    if phi[v] != pv:
                        ok = False
                        break
                else:
                    phi[v] = pv
                    stack.append(v)
        if ok and -1 not in phi:
            auts.append(phi)

    if len(auts) <= 1:
        return auts, [], []

    def _aut_order(p: List[int]) -> int:
        cur = list(p)
        o = 1
        while any(cur[i] != i for i in range(N)):
            cur = [p[cur[i]] for i in range(N)]
            o += 1
        return o

    # Subgrupo abeliano maximal (empezando por elementos de orden máximo)
    auts_sorted = sorted(auts, key=_aut_order, reverse=True)
    ab_group: List[List[int]] = []
    for p in auts_sorted:
        if _aut_order(p) == 1:
            continue
        if all(all(p[q[i]] == q[p[i]] for i in range(N)) for q in ab_group):
            ab_group.append(p)

    # Analizar cocientes cíclicos D/<phi> (Guillot, Prop. 3.15)
    seen_subgroups = set()
    g0_quots: List[Tuple[int, int, Tuple[int, int, int]]] = []
    g1_quots: List[Tuple[int, int, Tuple[int, int, int]]] = []

    for p in auts_sorted:
        ord_p = _aut_order(p)
        if ord_p <= 1:
            continue
        # Partición en órbitas de <p> (identifica de forma única el subgrupo cíclico)
        orb_of = [-1] * N
        orbs: List[List[int]] = []
        for x in range(N):
            if orb_of[x] != -1:
                continue
            oid = len(orbs)
            cur, orb = x, []
            while orb_of[cur] == -1:
                orb_of[cur] = oid
                orb.append(cur)
                cur = p[cur]
            orbs.append(orb)
        sig = tuple(sorted(tuple(sorted(o)) for o in orbs))
        if sig in seen_subgroups:
            continue
        seen_subgroups.add(sig)

        qN = len(orbs)
        qs0 = [orb_of[s0[orbs[oid][0]]] for oid in range(qN)]
        qs1 = [orb_of[s1[orbs[oid][0]]] for oid in range(qN)]
        qsinf = [qs1[qs0[oid]] for oid in range(qN)]

        def _n_cycles(perm: List[int]) -> int:
            vis = [False] * qN
            cnt = 0
            for i in range(qN):
                if not vis[i]:
                    cnt += 1
                    c = i
                    while not vis[c]:
                        vis[c] = True
                        c = perm[c]
            return cnt

        c0, c1, cinf = _n_cycles(qs0), _n_cycles(qs1), _n_cycles(qsinf)
        qg = (2 - (c0 + c1 + cinf - qN)) // 2
        if qg == 0:
            g0_quots.append((ord_p, qN, (c0, c1, cinf)))
        elif qg == 1:
            g1_quots.append((ord_p, qN, (c0, c1, cinf)))

    q_lines: List[str] = []
    if g0_quots:
        g0_quots.sort(key=lambda item: (item[0], item[1]))
        ord_min = g0_quots[0][0]
        n_min = sum(1 for o, _, _ in g0_quots if o == ord_min)
        if ord_min == 2:
            q_lines.append(
                f"Cociente de Galois (Guillot Prop. 3.15): involución hiperelíptica en Aut(D) "
                f"→ S/C₂ ≅ ℙ¹ (grado {g0_quots[0][1]})"
            )
        else:
            q_lines.append(
                f"Cocientes de Galois (Guillot Prop. 3.15): {n_min} subgrupo(s) C_{ord_min} ≤ Aut(D) "
                f"con S/C_{ord_min} ≅ ℙ¹ (grado {g0_quots[0][1]})"
            )
    if g1_quots:
        g1_quots.sort(key=lambda item: (item[0], item[1]))
        ord_e = g1_quots[0][0]
        n_e = sum(1 for o, _, _ in g1_quots if o == ord_e)
        q_lines.append(
            f"Cocientes elípticos en Aut(D): {n_e} subgrupo(s) C_{ord_e} con g(S/C_{ord_e}) = 1 "
            f"(grado {g1_quots[0][1]})"
        )

    return auts, ab_group, q_lines


def _extract_hyperelliptic_xy(
    F: np.ndarray,
    dF: np.ndarray,
    Fw: np.ndarray,
    Fb: np.ndarray,
    Ff: np.ndarray,
    g: int,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Extrae las coordenadas hiperelípticas exactas (x(w), y(w)) y los valores de x en
    vértices blancos, negros y centros de caras para CUALQUIER curva hiperelíptica de género g >= 2:
      - Para g = 2: x = f_0 / f_1, omega_0 = f_1.
      - Para g >= 3: proyección canónica desde g - 2 puntos de la curva racional normal
        C subset P^{g-1}(C) -> P^1(C) (obtiene x = L_1(F)/L_0(F) de grado 2 exacto sobre S),
        y extracción de omega_0 = dx/y via proyección ortogonal QR-Vandermonde
        x^k · omega_0 in H^0(S, Omega^1_S) para k = 1, ..., g - 1.
    """
    if g == 2:
        x_raw = F[:, 0] / F[:, 1]
        xp_raw = (dF[:, 0] * F[:, 1] - F[:, 0] * dF[:, 1]) / (F[:, 1] ** 2)
        y_raw = xp_raw / F[:, 1]
        xw = Fw[:, 0] / Fw[:, 1]
        xb = Fb[:, 0] / Fb[:, 1]
        xf = Ff[:, 0] / Ff[:, 1]
        return x_raw, y_raw, xw, xb, xf

    scale = np.maximum(np.max(np.abs(F), axis=1), 1e-15)
    Fn = F / scale[:, None]

    # Seleccionar g - 2 puntos bien separados sobre la curva racional normal en P^{g-1}
    chosen = [0]
    for _ in range(g - 3):
        best_i, best_d = -1, -1.0
        for idx in range(len(Fn)):
            v = Fn[idx] / max(float(np.linalg.norm(Fn[idx])), 1e-15)
            d = min(
                1.0 - abs(complex(np.vdot(v, Fn[c] / max(float(np.linalg.norm(Fn[c])), 1e-15))))
                for c in chosen
            )
            if d > best_d:
                best_d, best_i = d, idx
        if best_i < 0:
            return None
        chosen.append(best_i)

    P_mat = Fn[chosen, :]  # (g - 2, g)
    _, _, vhp = np.linalg.svd(P_mat, full_matrices=True)
    L = vhp[-2:, :].conj()  # (2, g): L @ p = 0 en los g - 2 puntos elegidos

    u0 = F @ L[0]
    u1 = F @ L[1]
    du0 = dF @ L[0]
    du1 = dF @ L[1]

    # Excluir puntos de proyección (u0 = u1 = 0) y polos cercanos a u0 = 0
    ok_om = (np.abs(u0) > 0.04 * scale) & (np.abs(u1) < 6.0 * np.abs(u0))
    for ci in chosen:
        ok_om[ci] = False
    if int(np.sum(ok_om)) < 2 * g + 6:
        return None

    x_ok = u1[ok_om] / u0[ok_om]
    F_ok = F[ok_om]
    Q_f, _ = np.linalg.qr(F_ok, mode="reduced")
    blocks = []
    for k in range(1, g):
        xkF = (x_ok ** k)[:, None] * F_ok
        blocks.append(xkF - Q_f @ (Q_f.conj().T @ xkF))
    _, s_om, vh_om = np.linalg.svd(np.vstack(blocks), full_matrices=False)
    if len(s_om) == 0 or s_om[-1] > 1e-2 * max(s_om[0], 1e-15):
        return None
    c0 = vh_om[-1, :].conj()

    x_raw = np.where(np.abs(u0) > 1e-12 * scale, u1 / np.where(np.abs(u0) > 1e-12 * scale, u0, 1.0), np.inf)
    xp_raw = np.where(
        np.abs(u0) > 1e-12 * scale,
        (du1 * u0 - u1 * du0) / np.where(np.abs(u0) > 1e-12 * scale, u0 ** 2, 1.0),
        np.inf,
    )
    om0 = F @ c0
    y_raw = np.where(np.abs(om0) > 1e-12 * scale, xp_raw / np.where(np.abs(om0) > 1e-12 * scale, om0, 1.0), np.inf)
    for ci in chosen:
        x_raw[ci] = np.inf
        y_raw[ci] = np.inf

    def _proj_x(F_pts: np.ndarray) -> np.ndarray:
        v0 = F_pts @ L[0]
        v1 = F_pts @ L[1]
        sc = np.maximum(np.max(np.abs(F_pts), axis=1), 1e-15)
        out = np.empty(len(F_pts), dtype=np.complex128)
        for i in range(len(F_pts)):
            if abs(v0[i]) > 1e-6 * sc[i]:
                out[i] = v1[i] / v0[i]
            else:
                out[i] = complex(float("inf"), 0.0)
        return out

    return x_raw, y_raw, _proj_x(Fw), _proj_x(Fb), _proj_x(Ff)


def _fit_and_normalize_hyperelliptic_general(
    F: np.ndarray,
    dF: np.ndarray,
    Fw: np.ndarray,
    Fb: np.ndarray,
    Ff: np.ndarray,
    inv: DessinInvariants,
) -> Tuple[str, str, float, List[str], Optional[np.ndarray], Optional[Tuple[complex, np.ndarray, np.ndarray]]]:
    """
    Recupera la curva hiperelíptica y^2 = P_{2g+2}(x) para CUALQUIER género g >= 2,
    normaliza por Möbius para obtener forma canónica limpia (e.g. y^2 = x^6 - 1 en g=2,
    y^2 = x^8 - 1 en g=3, y^2 = x^{10} - 1 en g=4) y recupera la función de Belyi beta(x, y).
    """
    g = inv.genus
    extracted = _extract_hyperelliptic_xy(F, dF, Fw, Fb, Ff, g)
    if extracted is None:
        return (
            f"Curva hiperelíptica de género g = {g}",
            "",
            1.0,
            [f"Curva hiperelíptica de género g = {g} (extracción de coordenadas inestable)"],
            None,
            None,
        )
    x_raw, y_raw, xw, xb, xf = extracted

    deg_p = 2 * g + 2
    ok = np.isfinite(x_raw) & np.isfinite(y_raw) & (np.abs(x_raw) < 8.0)
    if int(np.sum(ok)) < deg_p + 6:
        ok = np.isfinite(x_raw) & np.isfinite(y_raw) & (np.abs(x_raw) < 25.0)
    # Filtrar valores atípicos de y_raw cerca de polos/ceros de omega_0 para no contaminar lstsq
    if int(np.sum(ok)) > deg_p + 6:
        y_med = float(np.median(np.abs(y_raw[ok])))
        if y_med > 1e-12:
            ok_trim = ok & (np.abs(y_raw) < 30.0 * y_med)
            if int(np.sum(ok_trim)) >= deg_p + 6:
                ok = ok_trim
    x_fit, y_fit = x_raw[ok], y_raw[ok]
    # Centrar y escalar x_fit a radio ~1 antes del ajuste de Vandermonde (reduce cond(V) de 10^10 a ~10!)
    x_c = complex(np.mean(x_fit))
    x_sc = max(float(np.median(np.abs(x_fit - x_c))), 1e-3)
    t_fit = (x_fit - x_c) / x_sc
    y_sc = max(float(np.median(np.abs(y_fit))), 1e-12)
    ys_fit = y_fit / y_sc
    V = np.column_stack([t_fit ** k for k in range(deg_p + 1)])
    coeffs_t, _, _, _ = np.linalg.lstsq(V, ys_fit ** 2, rcond=None)
    fit_err = float(np.linalg.norm(V @ coeffs_t - ys_fit ** 2) / max(np.linalg.norm(ys_fit ** 2), 1e-15))
    t_roots = np.roots(coeffs_t[::-1])
    roots = x_c + x_sc * t_roots
    # También guardar coeffs en x para fallback
    coeffs = np.poly(roots)[::-1] if len(roots) > 0 else coeffs_t

    # Elegir transformación de Möbius u = (a x + b)/(c x + d) que ponga la curva en forma canónica limpia:
    # Usar distancia cordal en P^1(C) para detectar correctamente cúmulos en infinito!
    def _is_unique_cluster(arr: np.ndarray) -> Optional[complex]:
        if len(arr) == 0:
            return None
        inf_mask = (~np.isfinite(arr)) | (np.abs(arr) > 1e3)
        if np.all(inf_mask):
            return complex(float("inf"), 0.0)
        if np.any(inf_mask):
            return None
        ref = arr[0]
        chord = np.abs(arr - ref) / np.sqrt((1.0 + np.abs(arr) ** 2) * (1.0 + abs(ref) ** 2))
        if np.all(chord < 1e-2):
            return complex(np.mean(arr))
        return None

    uw = _is_unique_cluster(xw)
    uf = _is_unique_cluster(xf)

    finite_roots = [r for r in roots if abs(r) < 1e4]
    u_roots = None
    mob = None  # (a, b, c, d)

    if uw is not None and uf is not None and cmath.isfinite(uw) and cmath.isfinite(uf) and abs(uw - uf) > 1e-3:
        cand_r = [r for r in finite_roots if abs(r - uw) > 1e-3 and abs(r - uf) > 1e-3]
        if cand_r:
            r_ref = min(cand_r, key=lambda r: abs(r))
            scale_m = (r_ref - uf) / (r_ref - uw)
            mob = (scale_m, -scale_m * uw, 1.0 + 0j, -uf)
    elif uw is not None and cmath.isfinite(uw) and uf is not None and not cmath.isfinite(uf):
        cand_r = [r for r in finite_roots if abs(r - uw) > 1e-3]
        if cand_r:
            r_ref = min(cand_r, key=lambda r: abs(r))
            mob = (1.0 / (r_ref - uw), -uw / (r_ref - uw), 0.0 + 0j, 1.0 + 0j)
    if mob is None and len(finite_roots) >= 3:
        r_sorted = sorted(finite_roots, key=lambda z: abs(z))
        r_inf = r_sorted[-1]
        r_0 = r_sorted[0]
        r_1 = r_sorted[1]
        scale_m = (r_1 - r_inf) / (r_1 - r_0)
        mob = (scale_m, -scale_m * r_0, 1.0 + 0j, -r_inf)

    if mob is not None:
        a, b, c, d = mob
        # Re-ajustar y_u^2 = P(u) directamente en la coordenada normalizada u = (a*x+b)/(c*x+d)
        # (donde |u| ~ 1 y el condicionamiento de Vandermonde es ~1 -> sube precisión a 1e-7 en g=3,4!)
        det_m = a * d - b * c
        den_u = c * x_fit + d
        ok_u = np.abs(den_u) > 1e-3 * (np.abs(a * x_fit + b) + 1e-6)
        u_vals = (a * x_fit[ok_u] + b) / den_u[ok_u]
        ok_u2 = np.isfinite(u_vals) & (np.abs(u_vals) < 4.0)
        refit_ok = False
        if int(np.sum(ok_u2)) >= deg_p + 6:
            u_f = u_vals[ok_u2]
            yu_f = y_fit[ok_u][ok_u2] * det_m / (den_u[ok_u][ok_u2] ** (g + 1))
            y_med_u = float(np.median(np.abs(yu_f)))
            if y_med_u > 1e-12:
                yu_f = yu_f / y_med_u
                V_u = np.column_stack([u_f ** k for k in range(deg_p + 1)])
                c_u, _, _, _ = np.linalg.lstsq(V_u, yu_f ** 2, rcond=None)
                err_u = float(np.linalg.norm(V_u @ c_u - yu_f ** 2) / max(np.linalg.norm(yu_f ** 2), 1e-15))
                if err_u < max(fit_err * 2.0, 1e-3):
                    # Eliminar término líder nulo si el grado real es 2g+1 (una raíz en infinito)
                    c_desc = c_u[::-1].copy()
                    c_desc = c_desc / max(abs(c_desc[0]), abs(c_desc[1]), 1e-15)
                    if abs(c_desc[0]) < 1e-3:
                        c_desc = c_desc[1:]
                    c_desc = c_desc / c_desc[0]
                    u_roots = np.roots(c_desc)
                    fit_err = min(fit_err, err_u)
                    refit_ok = True

        if not refit_ok:
            u_roots_list = []
            for r in roots:
                denom = c * r + d
                if abs(r) > 1e4:
                    if abs(c) > 1e-6:
                        u_roots_list.append(a / c)
                elif abs(denom) > 1e-3 * (abs(a * r + b) + 1e-6):
                    u_roots_list.append((a * r + b) / denom)
            u_roots = np.array(u_roots_list, dtype=np.complex128)

        # Si la curva normalizada tiene forma binomial y^2 = x^d + c_0 (todos los términos
        # intermedios nulos y c_0 != 0), reescalar x -> x / (-c_0)^{1/d} para obtener exactamente y^2 = x^d - 1!
        poly_raw = np.poly(u_roots)
        if len(poly_raw) >= 4 and abs(poly_raw[-1]) > 1e-6:
            mid_max = float(np.max(np.abs(poly_raw[1:-1]))) if len(poly_raw) > 2 else 0.0
            if mid_max < 2e-2 * max(1.0, abs(poly_raw[-1])):
                deg_bin = len(poly_raw) - 1
                s_bin = (-complex(poly_raw[-1])) ** (1.0 / deg_bin)
                if abs(s_bin) > 1e-8:
                    a, b = a / s_bin, b / s_bin
                    u_roots = u_roots / s_bin

        poly_desc = np.poly(u_roots)
        snap_tol = 8e-3 if fit_err < 2e-3 else 1e-3
        poly_desc = np.where(np.abs(poly_desc) < snap_tol, 0.0, poly_desc)
        # Ajustar coeficientes casi enteros reales cuando el ajuste algebraico es preciso
        if fit_err < 2e-3:
            for pi in range(len(poly_desc)):
                c_pi = poly_desc[pi]
                if abs(c_pi.imag) < snap_tol and abs(c_pi.real - round(c_pi.real)) < snap_tol:
                    poly_desc[pi] = complex(float(round(c_pi.real)), 0.0)
        poly_str = _format_poly_1d(poly_desc, var="x")
        curve_str = f"y^2 = {poly_str}"

        def _map_pts(arr):
            out = []
            for z in arr:
                if not cmath.isfinite(z):
                    out.append(a / c if abs(c) > 1e-6 else complex(float("inf"), 0.0))
                    continue
                den = c * z + d
                if abs(den) > 1e-3 * (abs(a * z + b) + 1e-6):
                    out.append((a * z + b) / den)
                else:
                    out.append(complex(float("inf"), 0.0))
            return out

        uw_list = _map_pts(xw)
        ub_list = _map_pts(xb)
        uf_list = _map_pts(xf)

        w_degs = [len(cyc) for cyc in inv.sigma_0]
        f_degs = [len(cyc) for cyc in inv.sigma_inf]

        beta_str = ""
        num_terms: Optional[List[Tuple[complex, int]]] = []
        used_w = [False] * len(uw_list)
        for i, zi in enumerate(uw_list):
            if used_w[i] or not cmath.isfinite(zi):
                continue
            mates = [
                j for j in range(len(uw_list))
                if not used_w[j] and cmath.isfinite(uw_list[j]) and abs(uw_list[j] - zi) < 1e-2 * (1.0 + abs(zi))
            ]
            for j in mates:
                used_w[j] = True
            if len(mates) == 2 and w_degs[mates[0]] == w_degs[mates[1]]:
                num_terms.append((zi, w_degs[mates[0]]))
            elif len(mates) == 1 and any(abs(zi - ur) < 2e-2 for ur in u_roots) and w_degs[mates[0]] % 2 == 0:
                num_terms.append((zi, w_degs[mates[0]] // 2))
            else:
                num_terms = None
                break

        den_terms: Optional[List[Tuple[complex, int]]] = []
        if num_terms is not None:
            used_f = [False] * len(uf_list)
            for i, zi in enumerate(uf_list):
                if used_f[i] or not cmath.isfinite(zi):
                    continue
                mates = [
                    j for j in range(len(uf_list))
                    if not used_f[j] and cmath.isfinite(uf_list[j]) and abs(uf_list[j] - zi) < 1e-2 * (1.0 + abs(zi))
                ]
                for j in mates:
                    used_f[j] = True
                if len(mates) == 2 and f_degs[mates[0]] == f_degs[mates[1]]:
                    den_terms.append((zi, f_degs[mates[0]]))
                elif len(mates) == 1 and any(abs(zi - ur) < 2e-2 for ur in u_roots) and f_degs[mates[0]] % 2 == 0:
                    den_terms.append((zi, f_degs[mates[0]] // 2))
                else:
                    den_terms = None
                    break

        beta_data = None
        if num_terms is not None and den_terms is not None:
            def _eval_rat(z):
                val = 1.0 + 0.0j
                for r, m in num_terms:
                    val *= (z - r) ** m
                for r, m in den_terms:
                    val /= (z - r) ** m
                return val

            fin_b = [z for z in ub_list if cmath.isfinite(z)]
            if fin_b:
                vals_b = np.array([_eval_rat(z) for z in fin_b], dtype=np.complex128)
                mean_b = complex(np.mean(vals_b))
                if abs(mean_b) > 1e-10 and np.max(np.abs(vals_b / mean_b - 1.0)) < 1e-2:
                    c_b = 1.0 / mean_b
                    p_num = np.array([1.0 + 0.0j])
                    for r, m in num_terms:
                        for _ in range(m):
                            p_num = np.convolve(p_num, np.array([1.0, -r]))
                    p_den = np.array([1.0 + 0.0j])
                    for r, m in den_terms:
                        for _ in range(m):
                            p_den = np.convolve(p_den, np.array([1.0, -r]))
                    p_num = np.where(np.abs(p_num) < 4e-3, 0.0, p_num)
                    p_den = np.where(np.abs(p_den) < 4e-3, 0.0, p_den)
                    if abs(c_b.imag) < 5e-3 and abs(c_b.real - round(c_b.real)) < 5e-3 and round(c_b.real) != 0:
                        c_b = complex(float(round(c_b.real)), 0.0)
                    beta_data = (complex(c_b), p_num.copy(), p_den.copy())
                    num_s = _format_poly_1d(p_num, var="x")
                    den_s = _format_poly_1d(p_den, var="x")
                    c_pref = "" if abs(c_b - 1.0) < 5e-3 else f"{_fmt_c(c_b)} · "
                    if len(p_den) == 1:
                        beta_str = f"β(x, y) = {c_pref}{num_s}"
                    else:
                        beta_str = f"β(x, y) = {c_pref}({num_s}) / ({den_s})"

        extra_lines = [
            f"Curva hiperelíptica (g = {g}): {curve_str}",
            f"Error de ajuste algebraico y² = P(x): {fit_err:.2e}",
        ]
        if beta_str:
            extra_lines.append(f"Función de Belyi recuperada: {beta_str}")
        else:
            extra_lines.append(
                f"Puntos de Weierstrass ({len(u_roots)} finitos): "
                + ", ".join(_fmt_c(z, 3) for z in u_roots[:8])
            )
        return curve_str, beta_str, fit_err, extra_lines, np.array(u_roots, dtype=np.complex128), beta_data

    curve_str = f"y^2 = {_format_poly_1d(coeffs[::-1], var='x')}"
    return curve_str, "", fit_err, [f"Curva hiperelíptica (g = {g}): {curve_str}", f"Error ajuste: {fit_err:.2e}"], None, None


def _fit_canonical_g3(
    F: np.ndarray,
    Fw: Optional[np.ndarray] = None,
    Fb: Optional[np.ndarray] = None,
    Ff: Optional[np.ndarray] = None,
) -> Tuple[bool, str, str, float, List[str]]:
    """
    Para género g = 3, detecta si la curva canónica en P^2(C) es hiperelíptica (cónica)
    o una cuártica plana lisa Q(X, Y, Z) = 0, normalizando escalas diagonales y orden
    de variables para recuperar formas canónicas limpias (como X^4 + Y^4 + Z^4 = 0 para
    Fermat K_{4,4} y X^3 Y + Y^3 Z + Z^3 X = 0 para la cuártica de Klein) y la función
    racional homogénea de Belyi beta([X:Y:Z]).
    Devuelve (is_hyperelliptic, curve_eq, beta_str, err, lines).
    """
    X, Y, Z = F[:, 0], F[:, 1], F[:, 2]
    scale = np.maximum(np.maximum(np.abs(X), np.abs(Y)), np.abs(Z))
    X, Y, Z = X / scale, Y / scale, Z / scale

    mon2 = np.column_stack([X * X, X * Y, X * Z, Y * Y, Y * Z, Z * Z])
    _, s2, _ = np.linalg.svd(mon2, full_matrices=False)
    if s2[-1] < 1e-4 * s2[0]:
        return True, "Curva hiperelíptica (g = 3, imagen canónica cónica en P²)", "", float(s2[-1]), [
            "Tipo canónico (g = 3): curva hiperelíptica (imagen canónica = cónica en P²)",
            f"Residuo de relación cuadrática: {s2[-1]:.2e}",
        ]

    exps = []
    cols = []
    for i in range(5):
        for j in range(5 - i):
            k = 4 - i - j
            exps.append((i, j, k))
            cols.append((X ** i) * (Y ** j) * (Z ** k))
    mon4 = np.column_stack(cols)
    _, s4, vh4 = np.linalg.svd(mon4, full_matrices=False)
    q_err = float(s4[-1] / max(s4[0], 1e-15))
    q = vh4[-1, :].conj()
    q /= q[np.argmax(np.abs(q))]

    nz = [(exps[idx], q[idx]) for idx in range(15) if abs(q[idx]) > 1e-3]

    # Si hay exactamente 3 monomios con matriz de exponentes invertible (ej. Fermat o Klein!),
    # aplicar escalado diagonal (X, Y, Z) -> (l1 X, l2 Y, l3 Z) para hacer todos los coeficientes = 1!
    lams = np.ones(3, dtype=np.complex128)
    if len(nz) == 3:
        E_mat = np.array([e for e, _ in nz], dtype=np.float64)
        if abs(np.linalg.det(E_mat)) > 0.5:
            rhs = np.array([-cmath.log(c) for _, c in nz], dtype=np.complex128)
            log_l = np.linalg.solve(E_mat, rhs)
            lams = np.exp(log_l)
            nz = [
                ((i, j, k), c * (lams[0] ** i) * (lams[1] ** j) * (lams[2] ** k))
                for (i, j, k), c in nz
            ]

    # Si es la cuártica de Klein con orientación transpuesta (X^3 Z + X Y^3 + Y Z^3),
    # intercambiar Y <-> Z para escribir la forma estándar X^3 Y + Y^3 Z + Z^3 X = 0
    perm_xyz = [0, 1, 2]
    exp_set = {e for e, _ in nz}
    if exp_set == {(3, 0, 1), (1, 3, 0), (0, 1, 3)}:
        perm_xyz = [0, 2, 1]
        nz = [((e[0], e[2], e[1]), c) for e, c in nz]

    nz.sort(key=lambda item: item[0], reverse=True)

    def _fmt_mon(e: Tuple[int, int, int]) -> str:
        out = []
        for sym, p in zip(("X", "Y", "Z"), e):
            if p == 1:
                out.append(sym)
            elif p > 1:
                out.append(f"{sym}^{p}")
        return "".join(out) or "1"

    parts = []
    for e, c in nz:
        ms = _fmt_mon(e)
        if not parts:
            parts.append(ms if abs(c - 1.0) < 1e-3 else f"{_fmt_c(c, 4)}·{ms}")
        else:
            if abs(c - 1.0) < 1e-3:
                parts.append(f" + {ms}")
            elif abs(c + 1.0) < 1e-3:
                parts.append(f" - {ms}")
            elif abs(c.imag) < 1e-3:
                sign = " + " if c.real >= 0 else " - "
                parts.append(f"{sign}{abs(c.real):.4g}·{ms}")
            else:
                parts.append(f" + {_fmt_c(c, 4)}·{ms}")

    eq_str = "".join(parts) + " = 0"
    eq_short = "".join(parts[:5]) + f" + ({len(parts) - 5} términos) = 0" if len(parts) > 6 else eq_str

    # Recuperación exacta de beta([X:Y:Z]) para cuárticas trinomiales M_1 + M_2 + M_3 = 0:
    # probar las 6 razones -M_a / M_b sobre Fw (beta=0), Fb (beta=1) y Ff (beta=inf)!
    beta_str = ""
    if len(nz) == 3 and Fw is not None and Fb is not None and Ff is not None:
        # Coordenadas normalizadas: X_new = X_old / lams[0], luego permutadas por perm_xyz
        def _norm_coords(F_in: np.ndarray) -> np.ndarray:
            sc = np.maximum(np.max(np.abs(F_in), axis=1, keepdims=True), 1e-15)
            C = (F_in / sc) / lams[None, :]
            return C[:, perm_xyz]

        Cw, Cb, Cf = _norm_coords(Fw), _norm_coords(Fb), _norm_coords(Ff)
        Cs = _norm_coords(F[: min(24, len(F))])

        def _eval_mon(C: np.ndarray, e: Tuple[int, int, int]) -> np.ndarray:
            return (C[:, 0] ** e[0]) * (C[:, 1] ** e[1]) * (C[:, 2] ** e[2])

        exps3 = [e for e, _ in nz]
        for idx_num in range(3):
            for idx_den in range(3):
                if idx_num == idx_den:
                    continue
                e_num = exps3[idx_num]
                e_den = exps3[idx_den]
                # Simplificar factores comunes (X, Y, Z) -> g = min(e_num, e_den)
                e_n = tuple(e_num[k] - min(e_num[k], e_den[k]) for k in range(3))
                e_d = tuple(e_den[k] - min(e_num[k], e_den[k]) for k in range(3))

                # Verificar sobre Fw (debe dar 0), Fb (debe dar 1), Ff (debe dar inf)
                nw, dw = _eval_mon(Cw, e_n), _eval_mon(Cw, e_d)
                nb, db = _eval_mon(Cb, e_n), _eval_mon(Cb, e_d)
                nf, df = _eval_mon(Cf, e_n), _eval_mon(Cf, e_d)

                # Criterio robusto: en Cw -> |nw| << |dw| (o bien M_num / M_den -> 0 usando la ecuación)
                # Usar evaluación sobre la curva: beta = -M_num / M_den = -eval(e_n)/eval(e_d)
                # En puntos donde tanto e_n como e_d se anulan (como Klein [0:0:1]!), evaluar
                # orden de nulidad mediante el tercer monomio: -M_num/M_den = 1 + M_other/M_den!
                ok_w = np.all(np.abs(nw) < 5e-2 * np.maximum(np.abs(dw), 1e-9)) or np.all(
                    np.abs(_eval_mon(Cw, e_num)) < 5e-2 * np.maximum(np.abs(_eval_mon(Cw, e_den)), 1e-9)
                )
                ok_f = np.all(np.abs(df) < 5e-2 * np.maximum(np.abs(nf), 1e-9)) or np.all(
                    np.abs(_eval_mon(Cf, e_den)) < 5e-2 * np.maximum(np.abs(_eval_mon(Cf, e_num)), 1e-9)
                )
                # Para Fb: beta = 1 <=> M_num + M_den = 0 <=> M_other = 0!
                idx_oth = 3 - idx_num - idx_den
                e_oth = exps3[idx_oth]
                mo_b = _eval_mon(Cb, e_oth)
                mn_b = _eval_mon(Cb, e_num)
                md_b = _eval_mon(Cb, e_den)
                # En Fb, ya sea -nb/db ~= 1 directamente, o M_other se anula a mayor orden que M_num, M_den
                ok_b_dir = np.all(np.abs(db) > 1e-6) and np.all(np.abs((-nb / db) - 1.0) < 5e-2)
                ok_b_alg = np.all(np.abs(mo_b) < 5e-2 * np.maximum(np.abs(mn_b) + np.abs(md_b), 1e-12))
                # Además chequear en un punto genérico que -M_num/M_den es no constante
                val_s = -_eval_mon(Cs, e_n) / np.where(np.abs(_eval_mon(Cs, e_d)) > 1e-12, _eval_mon(Cs, e_d), 1.0)
                non_const = float(np.std(val_s[np.isfinite(val_s)])) > 1e-3
                if ok_w and ok_f and (ok_b_dir or ok_b_alg) and non_const:
                    beta_str = f"β([X:Y:Z]) = -{_fmt_mon(e_n)} / {_fmt_mon(e_d)}"
                    break
            if beta_str:
                break

    lines_out = [
        f"Cuártica plana canónica en ℙ²(ℂ): {eq_short}",
        f"Residuo SVD de ecuación canónica (15 monomios): {q_err:.2e}",
    ]
    if beta_str:
        lines_out.append(f"Función de Belyi recuperada: {beta_str}")
    return False, eq_short, beta_str, q_err, lines_out


# ---------------------------------------------------------------------------
# Resultado completo de uniformización hiperbólica KMSV
# ---------------------------------------------------------------------------

@dataclass
class UniformizationResult:
    genus: int
    triangle_type: Tuple[int, int, int]
    max_radius: float
    truncation_M: int
    automorphy_residual: float
    spectral_gap: float
    period_matrix: Optional[np.ndarray]
    riemann_error: float
    curve_equation: str
    belyi_formula: str
    algebraic_residual: float
    summary_lines: List[str] = field(default_factory=list)
    poincare_triangles: Optional[np.ndarray] = None  # (2*N, 3) complex vertices en D
    hyperelliptic_roots: Optional[np.ndarray] = None  # raíces finitas de y^2 = P(x) en g=2
    hyperelliptic_belyi: Optional[Tuple[complex, np.ndarray, np.ndarray]] = None  # (c_b, p_num, p_den)


def uniformize_hyperbolic_belyi(inv: DessinInvariants) -> UniformizationResult:
    """
    Aplica el Teorema de Uniformización (S ~= D/K) y el método KMSV para estimar
    con alta precisión las diferenciales holomorfas, la matriz de períodos Omega
    y la ecuación algebraica del par de Belyi (S, beta) en género g >= 2.
    """
    g = inv.genus
    N = inv.degree
    n, m, l = inv.triangle_type

    # Reconstruir mapas 0-indexados s0, s1
    s0 = [0] * N
    s1 = [0] * N
    for cyc in inv.sigma_0:
        for idx, e in enumerate(cyc):
            s0[e - 1] = cyc[(idx + 1) % len(cyc)] - 1
    for cyc in inv.sigma_1:
        for idx, e in enumerate(cyc):
            s1[e - 1] = cyc[(idx + 1) % len(cyc)] - 1
    s0_inv = [0] * N
    s1_inv = [0] * N
    for i in range(N):
        s0_inv[s0[i]] = i
        s1_inv[s1[i]] = i

    v0, v1, v_inf, d0, d1, _ = _hyperbolic_triangle(n, m, l)
    d0_inv = np.linalg.inv(d0)
    d1_inv = np.linalg.inv(d1)

    # 1. Construir dominio fundamental F_K minimizando el radio máximo en D
    best_max_r = 2.0
    best_state = None
    for seed_z in (0.0j, v1, 0.5 * v1):
        gammas: List[Optional[np.ndarray]] = [None] * N
        gammas[0] = _mobius_translate(-seed_z)
        visited = {0}
        tree_edges = set()
        pq = []

        def _push(e: int):
            ge = gammas[e]
            assert ge is not None
            for label, nxt, delta in (
                ("s0+", s0[e], d0),
                ("s0-", s0_inv[e], d0_inv),
                ("s1+", s1[e], d1),
                ("s1-", s1_inv[e], d1_inv),
            ):
                if nxt not in visited:
                    cand = _psu11_norm(ge @ delta)
                    rad = abs(_mobius_apply(cand, 0.5 * v1))
                    heapq.heappush(pq, (rad, e, nxt, label, cand))

        _push(0)
        while pq and len(visited) < N:
            _, e, nxt, label, cand = heapq.heappop(pq)
            if nxt in visited:
                continue
            visited.add(nxt)
            gammas[nxt] = cand
            tree_edges.add((e, label))
            opp = {"s0+": "s0-", "s0-": "s0+", "s1+": "s1-", "s1-": "s1+"}[label]
            tree_edges.add((nxt, opp))
            _push(nxt)

        g_list = [gm for gm in gammas if gm is not None]
        T_c = _recenter_domain(g_list, (v0, v1, v_inf, v_inf.conjugate()))
        gammas_c = [_psu11_norm(T_c @ gm) for gm in g_list]
        mr = max(abs(_mobius_apply(gm, v)) for gm in gammas_c for v in (v0, v1, v_inf, v_inf.conjugate()))
        if mr < best_max_r:
            best_max_r = mr
            best_state = (gammas_c, tree_edges)

    assert best_state is not None
    gammas_c, tree_edges = best_state
    max_r = float(best_max_r)

    # Guardar los 2N triángulos hiperbólicos exactos en D (para inspección / futuro visor hiperbólico)
    poincare_tris = np.empty((2 * N, 3), dtype=np.complex128)
    for e in range(N):
        gm = gammas_c[e]
        w0 = _mobius_apply(gm, v0)
        w1 = _mobius_apply(gm, v1)
        winf_p = _mobius_apply(gm, v_inf)
        winf_m = _mobius_apply(gm, v_inf.conjugate())
        poincare_tris[2 * e] = [w0, w1, winf_p]
        poincare_tris[2 * e + 1] = [w1, w0, winf_m]

    # 2. Extraer emparejamientos de frontera (generadores fuchsianos h_s in K)
    #    y sus ángulos de ordenación a lo largo de dF_K para intersección topológica exacta.
    pairings = []
    # Cada emparejamiento conecta dos arcos de dF_K: src_arc (a -> b) y dst_arc (h(a) -> h(b))
    for e in range(N):
        if (e, "s0+") not in tree_edges:
            e2 = s0[e]
            h = _psu11_norm(gammas_c[e] @ d0 @ np.linalg.inv(gammas_c[e2]))
            a = _mobius_apply(gammas_c[e2], v0)
            b = _mobius_apply(gammas_c[e2], v_inf.conjugate())
            pairings.append((h, a, b))
        if (e, "s1+") not in tree_edges:
            e2 = s1[e]
            h = _psu11_norm(gammas_c[e] @ d1 @ np.linalg.inv(gammas_c[e2]))
            a = _mobius_apply(gammas_c[e2], v1)
            b = _mobius_apply(gammas_c[e2], v_inf)
            pairings.append((h, a, b))

    # 3. Colocación automorfa ponderada por Petersson (1 - |w|^2) con radio de Hardy adaptativo
    #    Si la brecha espectral resulta estrecha (p. ej. modos de cola en dominios con arcos interiores),
    #    se prueba un truncamiento más compacto para maximizar la brecha espectral (calidad del núcleo).
    M_base = int(min(180, max(64, math.ceil(-20.0 / math.log(min(max_r, 0.968))))))

    def _solve_kmsv_basis(M_try: int, cond_pow: float = 5e6):
        n_p_try = max(14, int(math.ceil(2.8 * M_try / max(len(pairings), 1))))
        s_arcs = []
        r_list = []
        for h, a, b in pairings:
            pts_arc = _geodesic_sample(a, b, n_p_try)
            h_pts = _mobius_apply(h, pts_arc)
            h_der = _mobius_deriv(h, pts_arc)
            s_arcs.append((pts_arc, h_pts, h_der))
            r_list.append(np.abs(pts_arc))
            r_list.append(np.abs(h_pts))
        r_all_t = np.concatenate(r_list) if r_list else np.array([max_r])
        r_max_t = max(float(np.max(r_all_t)), 0.5)
        r_p80_t = float(np.percentile(r_all_t, 80))
        r_min_c = r_max_t * (cond_pow ** (-1.0 / M_try))
        R_t = max(r_min_c, min(r_p80_t * 1.02, r_max_t * 0.90))
        ks_t = np.arange(M_try, dtype=np.float64)[None, :]
        rows_t = []
        for pts_arc, h_pts, h_der in s_arcs:
            wt = (1.0 - np.abs(pts_arc) ** 2)[:, None]
            lhs = wt * (((h_pts[:, None] / R_t) ** ks_t) * h_der[:, None] - (pts_arc[:, None] / R_t) ** ks_t)
            rows_t.append(lhs)
        A_t = np.vstack(rows_t)
        _, S_t, Vh_t = np.linalg.svd(A_t, full_matrices=False)
        b_t = Vh_t[-g:, :].conj()
        ar_t = float(np.max(np.linalg.norm(A_t @ b_t.T, axis=0)))
        gp_t = float(S_t[-(g + 1)] / max(S_t[-g], 1e-16)) if len(S_t) > g else 1.0
        return M_try, R_t, b_t, ar_t, gp_t

    M, R_scale, basis, aut_res, gap = _solve_kmsv_basis(M_base, cond_pow=5e6)
    if gap < 50.0:
        best_pack = (M, R_scale, basis, aut_res, gap)
        for M_alt, cp_alt in ((min(115, int(0.68 * M_base)), 5e7), (min(96, int(0.55 * M_base)), 5e7)):
            if M_alt < max(36, 4 * g):
                continue
            cand_pack = _solve_kmsv_basis(M_alt, cond_pow=cp_alt)
            if cand_pack[4] > best_pack[4]:
                best_pack = cand_pack
        M, R_scale, basis, aut_res, gap = best_pack
    ks_row = np.arange(M, dtype=np.float64)[None, :]

    # 3b. Análisis de automorfismos y cocientes de Galois (Guillot, Prop. 3.15)
    #     + diagonalización simultánea de H^0(S, Omega^1_S) en un subgrupo abeliano maximal de Aut(D)
    _, ab_group, quotient_lines = _compute_automorphisms_and_quotients(N, s0, s1)
    if ab_group and g >= 3:
        z_loc = np.array(
            [
                0.20 * v1 + 0.20 * v_inf,
                0.35 * v1 + 0.40 * v_inf,
                0.50 * v1 + 0.15 * v_inf,
                0.25 * v1 - 0.30 * v_inf,
                0.45 * v1 - 0.20 * v_inf,
            ],
            dtype=np.complex128,
        )
        rng_aut = np.random.default_rng(42)
        M_comb = np.zeros((g, g), dtype=np.complex128)
        gammas_inv = [np.linalg.inv(gm) for gm in gammas_c]
        w_tiles = [_mobius_apply(gammas_c[e], z_loc) for e in range(N)]
        F_tiles = [((w_tiles[e][:, None] / R_scale) ** ks_row) @ basis.T for e in range(N)]
        F_src_all = np.vstack(F_tiles)
        for p_aut in ab_group:
            F_dst_list = []
            for e in range(N):
                T_e = _psu11_norm(gammas_c[p_aut[e]] @ gammas_inv[e])
                w_dst = _mobius_apply(T_e, w_tiles[e])
                dT = _mobius_deriv(T_e, w_tiles[e])
                F_dst_list.append((((w_dst[:, None] / R_scale) ** ks_row) @ basis.T) * dT[:, None])
            M_p, _, _, _ = np.linalg.lstsq(F_src_all, np.vstack(F_dst_list), rcond=None)
            w_r = float(rng_aut.uniform(0.5, 1.5)) + 1j * float(rng_aut.uniform(0.5, 1.5))
            M_comb += w_r * M_p
        _, eigvecs = np.linalg.eig(M_comb)
        if np.all(np.isfinite(eigvecs)) and float(np.linalg.cond(eigvecs)) < 1e4:
            basis_new = eigvecs.T @ basis
            row_norms = np.linalg.norm(basis_new, axis=1, keepdims=True)
            basis = basis_new / np.maximum(row_norms, 1e-15)

    def _eval_f(w_arr: np.ndarray) -> np.ndarray:
        ks = np.arange(M, dtype=np.float64)[None, :]
        return ((w_arr[:, None] / R_scale) ** ks) @ basis.T

    def _eval_df(w_arr: np.ndarray) -> np.ndarray:
        ks = np.arange(1, M, dtype=np.float64)[None, :]
        return (((w_arr[:, None] / R_scale) ** (ks - 1.0)) * (ks / R_scale)) @ basis[:, 1:].T

    def _eval_antideriv(w_arr: np.ndarray) -> np.ndarray:
        """Antiderivada analítica F_r(w) = int_0^w f_r(z) dz = sum_k c_{r,k} R / (k+1) * (w/R)^{k+1}."""
        ks = np.arange(M, dtype=np.float64)[None, :]
        P = ((w_arr[:, None] / R_scale) ** (ks + 1.0)) * (R_scale / (ks + 1.0))
        return P @ basis.T  # (P, g)

    # 4. Matriz de períodos exacta mediante la palabra cíclica de frontera de F_K
    #    (cada emparejamiento s tiene un arco fuente y un arco destino a lo largo de dF_K).
    n_p = len(pairings)
    bdy_events = []
    P_raw = np.zeros((g, n_p), dtype=np.complex128)
    for s_idx, (h, a, b) in enumerate(pairings):
        mid = complex(_geodesic_sample(a, b, 1)[0])
        h_mid = complex(_mobius_apply(h, mid))
        # Período exacto de las g formas holomorfas a lo largo del lazo [h_s]: F(h(mid)) - F(mid)
        vals = _eval_antideriv(np.array([mid, h_mid], dtype=np.complex128))
        P_raw[:, s_idx] = vals[1] - vals[0]
        # Ángulo polar de los puntos medios en dF_K (F_K es estrellado alrededor del circuncentro 0)
        bdy_events.append((cmath.phase(mid), s_idx, +1))
        bdy_events.append((cmath.phase(h_mid), s_idx, -1))

    bdy_events.sort(key=lambda item: item[0])
    pos_plus = {}
    pos_minus = {}
    for pos_i, (_, s_idx, sgn) in enumerate(bdy_events):
        if sgn > 0:
            pos_plus[s_idx] = pos_i
        else:
            pos_minus[s_idx] = pos_i

    # Matriz antisimétrica de intersección de los emparejamientos en el borde cíclico
    W_bdy = np.zeros((n_p, n_p), dtype=np.int64)
    for s1_i in range(n_p):
        p1, q1 = pos_plus[s1_i], pos_minus[s1_i]
        s1_flip = 1
        if p1 > q1:
            p1, q1 = q1, p1
            s1_flip = -1
        for s2_i in range(s1_i + 1, n_p):
            p2, q2 = pos_plus[s2_i], pos_minus[s2_i]
            s2_flip = 1
            if p2 > q2:
                p2, q2 = q2, p2
                s2_flip = -1
            if p1 < p2 < q1 < q2:
                W_bdy[s1_i, s2_i] = s1_flip * s2_flip
                W_bdy[s2_i, s1_i] = -W_bdy[s1_i, s2_i]
            elif p2 < p1 < q2 < q1:
                W_bdy[s1_i, s2_i] = -s1_flip * s2_flip
                W_bdy[s2_i, s1_i] = -W_bdy[s1_i, s2_i]

    omega_mat = None
    riem_err = float("inf")
    symp = _general_symplectic_basis_int(W_bdy, g)
    if symp is not None:
        M_A, M_B = symp
        P_A = P_raw @ M_A.T  # (g, g)
        P_B = P_raw @ M_B.T  # (g, g)
        if abs(np.linalg.det(P_A)) > 1e-12:
            Om = np.linalg.solve(P_A, P_B)
            # Asegurar Im(Om) definida positiva (cambio de orientación global b -> -b)
            eig_im = np.linalg.eigvalsh(0.5 * (Om.imag + Om.imag.T))
            if eig_im.max() < 0:
                Om = -Om
                eig_im = -eig_im
            if np.all(eig_im > 1e-6):
                riem_err = float(np.max(np.abs(Om - Om.T)))
                omega_mat = 0.5 * (Om + Om.T)

    # 5. Reconstrucción de la ecuación algebraica de S (y beta) sobre puntos interiores de F_K
    sample_pts = []
    for e in range(N):
        gm = gammas_c[e]
        for u_r, u_a in ((0.2, 0.2), (0.35, 0.45), (0.5, 0.22), (0.25, -0.35), (0.45, -0.18)):
            z0 = u_r * v1 + u_a * v_inf
            if abs(z0) < 0.95:
                sample_pts.append(_mobius_apply(gm, z0))
    pts_arr = np.array(sample_pts, dtype=np.complex128)
    F_s = _eval_f(pts_arr)
    dF_s = _eval_df(pts_arr)

    w_pts = np.array([_mobius_apply(gammas_c[cyc[0] - 1], v0) for cyc in inv.sigma_0], dtype=np.complex128)
    b_pts = np.array([_mobius_apply(gammas_c[cyc[0] - 1], v1) for cyc in inv.sigma_1], dtype=np.complex128)
    f_pts = np.array([_mobius_apply(gammas_c[cyc[0] - 1], v_inf) for cyc in inv.sigma_inf], dtype=np.complex128)
    Fw, Fb, Ff = _eval_f(w_pts), _eval_f(b_pts), _eval_f(f_pts)

    curve_eq = ""
    beta_str = ""
    alg_res = aut_res
    alg_lines: List[str] = []
    hyp_roots: Optional[np.ndarray] = None
    hyp_belyi: Optional[Tuple[complex, np.ndarray, np.ndarray]] = None

    if g == 2:
        curve_eq, beta_str, alg_res, alg_lines, hyp_roots, hyp_belyi = _fit_and_normalize_hyperelliptic_general(
            F_s, dF_s, Fw, Fb, Ff, inv
        )
    elif g == 3:
        is_hyp3, curve_eq, beta_str, alg_res, alg_lines = _fit_canonical_g3(F_s, Fw, Fb, Ff)
        if is_hyp3:
            curve_eq, beta_str, alg_res, hyp_lines, hyp_roots, hyp_belyi = _fit_and_normalize_hyperelliptic_general(
                F_s, dF_s, Fw, Fb, Ff, inv
            )
            alg_lines = alg_lines[:1] + hyp_lines
    else:
        # g >= 4: verificar relaciones cuadráticas canónicas en P^{g-1}
        scale = np.max(np.abs(F_s), axis=1, keepdims=True)
        Fn = F_s / np.maximum(scale, 1e-15)
        q_cols = [Fn[:, i] * Fn[:, j] for i in range(g) for j in range(i, g)]
        _, sq, _ = np.linalg.svd(np.column_stack(q_cols), full_matrices=False)
        n_quad = int(np.sum(sq < 1e-4 * sq[0]))
        expected_nh = (g - 2) * (g - 3) // 2
        expected_h = (g - 1) * (g - 2) // 2
        is_hyp = n_quad >= expected_h
        if is_hyp:
            curve_eq, beta_str, alg_res, hyp_lines, hyp_roots, hyp_belyi = _fit_and_normalize_hyperelliptic_general(
                F_s, dF_s, Fw, Fb, Ff, inv
            )
            alg_lines = [
                f"Embebimiento canónico en ℙ^{g - 1}(ℂ): curva racional normal ({n_quad}/{expected_h} cuádricas)"
            ] + hyp_lines
        else:
            curve_eq = f"Curva canónica en ℙ^{g - 1}(ℂ) ({n_quad} cuádricas independientes)"
            alg_res = float(sq[-1] / max(sq[0], 1e-15)) if n_quad > 0 else aut_res
            alg_lines = [
                f"Embebimiento canónico en ℙ^{g - 1}(ℂ): {curve_eq}",
                f"Cuádricas canónicas detectadas: {n_quad} (no hiperel.: {expected_nh}, hiperel.: {expected_h})",
            ]

    summary = [
        f"Uniformización hiperbólica: S ≅ 𝔻 / K  (K ≤ Γ_{{{n},{m},{l}}}, índice {N})",
        f"Dominio fundamental en 𝔻: {2 * N} triángulos hiperbólicos, radio máx = {max_r:.4f} (M = {M})",
        f"Formas holomorfas (KMSV): residuo = {aut_res:.2e}, brecha espectral = {gap:.1e}",
    ]
    summary.extend(alg_lines)
    summary.extend(quotient_lines)

    return UniformizationResult(
        genus=g,
        triangle_type=(n, m, l),
        max_radius=max_r,
        truncation_M=M,
        automorphy_residual=aut_res,
        spectral_gap=gap,
        period_matrix=omega_mat,
        riemann_error=riem_err,
        curve_equation=curve_eq,
        belyi_formula=beta_str,
        algebraic_residual=alg_res,
        summary_lines=summary,
        poincare_triangles=poincare_tris,
        hyperelliptic_roots=hyp_roots,
        hyperelliptic_belyi=hyp_belyi,
    )
