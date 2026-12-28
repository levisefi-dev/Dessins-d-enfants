"""
tests/test_engine.py
====================
Pruebas automatizadas del motor matemático puro `belyi_engine` (sin GUI):
  - Invariantes combinatorios y de categorías de Galois para los 13 presets (g=0,1,2,3)
  - Precisión numérica del estimador de Belyi (residuo < 1e-12 en g=0, j=0 y j=1728 en g=1,
    distinción de la órbita de Galois C_+ vs C_-, y matriz de periodos de Riemann en g=2,3)
  - Integridad geométrica de las superficies 3D (esfera, dona, doble dona, triple dona).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from belyi_engine import analyze_dessin, get_presets


def run_all_tests():
    presets = get_presets()
    assert len(presets) == 16

    # 1. Validar todos los presets
    results = {}
    for p in presets:
        res = analyze_dessin(p, subdivision_level=3)
        results[p.name] = res
        s = res.surface_3d
        assert np.all(np.isfinite(s.vertices)), f"NaN en vértices de {p.name}"
        assert np.all(np.isfinite(s.normals)), f"NaN en normales de {p.name}"
        norms_len = np.linalg.norm(s.normals, axis=1)
        assert np.allclose(norms_len, 1.0, atol=1e-3), f"Normales no unitarias en {p.name}"
        assert len(s.dessin_polylines) >= res.invariants.degree

        # Verificar > 98% caras orientadas hacia afuera respecto a normales analíticas
        v0, v1, v2 = s.vertices[s.faces[:, 0]], s.vertices[s.faces[:, 1]], s.vertices[s.faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        out_frac = float(np.mean(np.sum(fn * s.normals[s.faces[:, 0]], axis=1) >= 0))
        assert out_frac > 0.98, f"Caras invertidas en {p.name}: out={out_frac:.3f}"

    # 2. Comprobaciones numéricas exactas en género 0
    for p in presets[:7]:
        res = results[p.name]
        assert res.invariants.genus == 0
        assert res.belyi.converged and res.belyi.residual < 1e-12, (
            f"Residuo alto en {p.name}: {res.belyi.residual}"
        )

    # 3. Comprobaciones numéricas exactas en género 1
    r_hex = results[presets[7].name]
    assert r_hex.invariants.genus == 1 and r_hex.invariants.is_regular
    assert abs(r_hex.belyi.j_invariant) < 1e-3, f"j(E_3) esperado 0, obtenido {r_hex.belyi.j_invariant}"

    r_sq = results[presets[8].name]
    assert r_sq.invariants.genus == 1 and r_sq.invariants.is_regular
    assert abs(r_sq.belyi.j_invariant - 1728.0) < 1e-2, f"j(E_2) esperado 1728, obtenido {r_sq.belyi.j_invariant}"

    r_cp = results[presets[9].name]
    r_cm = results[presets[10].name]
    assert abs(r_cp.belyi.j_invariant.real - (2432 + 384 * math.sqrt(2))) < 30.0
    assert abs(r_cm.belyi.j_invariant.real - (2432 - 384 * math.sqrt(2))) < 30.0

    # 4. Comprobaciones en géneros 2, 3 y 4 (Teorema de Uniformización KMSV + ecuación algebraica + Omega)
    for idx, expected_g in ((11, 2), (12, 3), (13, 3), (14, 3), (15, 4)):
        r = results[presets[idx].name]
        assert r.invariants.genus == expected_g
        assert r.belyi.converged and r.belyi.residual < 1e-8, (
            f"Residuo alto en uniformización g={expected_g} ({presets[idx].name}): {r.belyi.residual}"
        )
        Om = r.belyi.period_matrix
        assert Om.shape == (expected_g, expected_g)
        assert np.allclose(Om, Om.T, atol=1e-9)
        eigvals = np.linalg.eigvalsh(Om.imag)
        assert np.all(eigvals > 0), f"Im(Omega) no definida positiva en g={expected_g}"

    r_g2 = results[presets[11].name]
    assert "x^6 - 1" in r_g2.belyi.formula_str and "x^6" in r_g2.belyi.formula_str, (
        f"No se recuperó y^2 = x^6 - 1 en g=2: {r_g2.belyi.formula_str}"
    )
    r_klein = results[presets[12].name]
    assert "X^3Y" in r_klein.belyi.formula_str and "Y^3Z" in r_klein.belyi.formula_str and "XZ^3" in r_klein.belyi.formula_str, (
        f"No se recuperó la cuártica de Klein en g=3: {r_klein.belyi.formula_str}"
    )
    assert "β([X:Y:Z])" in " ".join(r_klein.belyi.summary_lines), "No se recuperó β en Klein"

    r_fermat = results[presets[13].name]
    assert "X^4 + Y^4 + Z^4 = 0" in r_fermat.belyi.formula_str, (
        f"No se recuperó la cuártica de Fermat K4,4 en g=3: {r_fermat.belyi.formula_str}"
    )
    assert "β([X:Y:Z])" in " ".join(r_fermat.belyi.summary_lines), "No se recuperó β en Fermat K4,4"

    r_h3 = results[presets[14].name]
    assert "x^8 - 1" in r_h3.belyi.formula_str and r_h3.belyi.hyperelliptic_roots is not None, (
        f"No se recuperó y^2 = x^8 - 1 en g=3: {r_h3.belyi.formula_str}"
    )
    r_h4 = results[presets[15].name]
    assert "x^10 - 1" in r_h4.belyi.formula_str and r_h4.belyi.hyperelliptic_roots is not None, (
        f"No se recuperó y^2 = x^10 - 1 en g=4: {r_h4.belyi.formula_str}"
    )

    # 5. Casos personalizados de género 2 no regulares / con hojas (uniformización general)
    from belyi_engine import RibbonGraph
    r_g2_min = analyze_dessin(
        RibbonGraph(sigma_0_override=[(1, 2, 3, 4, 5)], sigma_1_override=[(1, 2, 3, 4, 5)], name="g2_5"),
        subdivision_level=2,
    )
    assert r_g2_min.invariants.genus == 2 and "x^5 - 1" in r_g2_min.belyi.formula_str
    assert r_g2_min.belyi.residual < 1e-10

    r_g2_leaf = analyze_dessin(
        RibbonGraph(sigma_0_override=[(1, 2, 3, 4, 5, 6)], sigma_1_override=[(1, 2, 3, 4, 5), (6,)], name="g2_leaf"),
        subdivision_level=2,
    )
    assert r_g2_leaf.invariants.genus == 2 and r_g2_leaf.belyi.residual < 1e-10

    print("TODAS LAS PRUEBAS DE belyi_engine SUPERADAS CON ÉXITO (16 presets g=0..4 + 2 casos g=2 KMSV).")


if __name__ == "__main__":
    run_all_tests()
