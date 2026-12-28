"""
belyi_engine
============
Paquete matemático puro (sin dependencias de Qt ni VisPy) para el análisis de
dessins d'enfants desde categorías de Galois, estimación numérica de pares de Belyi
y construcción geométrica de superficies 3D de género g con teselación bipartita.
"""
from __future__ import annotations

from .models import (
    AnalysisResult,
    BelyiEstimate,
    DessinInvariants,
    Edge2D,
    RibbonGraph,
    SubdividedMesh,
    Surface3DData,
    Vertex2D,
)
from .combinatorics import analyze_combinatorics, build_subdivided_triangulation
from .belyi_solver import estimate_belyi_pair
from .uniformization import UniformizationResult, uniformize_hyperbolic_belyi
from .surface_builder import build_surface_3d
from .presets import get_presets


def analyze_dessin(graph: RibbonGraph, subdivision_level: int = 3) -> AnalysisResult:
    """
    Ejecuta la tubería completa de cálculo puro:
      RibbonGraph -> (sigma_0, sigma_1, invariantes)
                  -> malla equilátera subdividida T(D)
                  -> estimación numérica del par de Belyi (S, beta)
                  -> geometría 3D lista para renderizar sobre la superficie de género g.
    """
    inv, n, s0, s1 = analyze_combinatorics(graph)
    # Ajustar subdivisión automáticamente para grafos de grado alto para mantener respuesta ágil
    eff_sub = subdivision_level
    if n >= 12 and eff_sub > 2:
        eff_sub = 2
    mesh = build_subdivided_triangulation(n, s0, s1, subdivision_level=eff_sub)
    belyi = estimate_belyi_pair(inv, mesh)
    surf = build_surface_3d(inv, mesh, belyi)
    return AnalysisResult(invariants=inv, mesh=mesh, belyi=belyi, surface_3d=surf)
