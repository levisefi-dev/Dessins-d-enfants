"""
belyi_engine.models
===================
Estructuras de datos puras (sin dependencias de Qt ni VisPy) que actúan como
contrato entre el motor matemático y la capa gráfica 2D/3D.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class Vertex2D:
    """Vértice de un grafo bipartito en el editor 2D."""
    vid: int
    x: float
    y: float
    color: str  # "white" (sobre 0) o "black" (sobre 1)


@dataclass
class Edge2D:
    """Arista bipartita entre un vértice blanco y uno negro."""
    eid: int          # Etiqueta 1..N (o id interno)
    white_id: int
    black_id: int
    curve_offset: float = 0.0  # Desplazamiento perpendicular para aristas múltiples


@dataclass
class RibbonGraph:
    """
    Grafo bipartito con estructura de cinta (orden cíclico antihorario en cada vértice).
    Puede construirse desde vértices/aristas 2D (deduciendo el orden cíclico por ángulos)
    o especificando explícitamente los órdenes cíclicos (para grafos no planares g >= 1).
    """
    vertices: List[Vertex2D] = field(default_factory=list)
    edges: List[Edge2D] = field(default_factory=list)
    # Opcional: órdenes cíclicos explícitos por vértice (dict vid -> lista de eids antihorarios)
    explicit_cyclic_white: Optional[Dict[int, List[int]]] = None
    explicit_cyclic_black: Optional[Dict[int, List[int]]] = None
    # Opcional: construcción directa desde pares de permutaciones (sigma_0, sigma_1)
    sigma_0_override: Optional[List[Tuple[int, ...]]] = None
    sigma_1_override: Optional[List[Tuple[int, ...]]] = None
    name: str = "Grafo personalizado"


@dataclass
class DessinInvariants:
    """Invariantes combinatorios y de categorías de Galois de un dessin d'enfant."""
    degree: int
    genus: int
    euler_char: int
    connected: bool
    n_components: int
    sigma_0: List[Tuple[int, ...]]     # Ciclos en vértices blancos (1..N)
    sigma_1: List[Tuple[int, ...]]     # Ciclos en vértices negros (1..N)
    sigma_inf: List[Tuple[int, ...]]   # Ciclos de caras sigma_1 o sigma_0
    passport_white: Tuple[int, ...]
    passport_black: Tuple[int, ...]
    passport_face: Tuple[int, ...]
    monodromy_order: Optional[int]
    automorphism_order: int
    is_regular: bool
    is_uniform: bool
    is_clean: bool
    is_tree: bool
    triangle_type: Tuple[int, int, int]  # (n, m, l) = mcm de valencias
    geometry_type: str                   # "esférica", "euclídea" o "hiperbólica"


@dataclass
class SubdividedMesh:
    """
    Malla simplicial orientada obtenida subdividiendo el Delta-complejo T(D).
    Cada triángulo se modela como triángulo euclídeo equilátero (métrica canónica de Belyi).
    """
    n_vertices: int
    triangles: np.ndarray           # (F, 3) int32, orientación positiva
    twin: np.ndarray                # (3*F,) int32, semi-arista opuesta exacta en el complejo
    tri_is_shaded: np.ndarray       # (F,) bool: True = H^-, False = H^+
    tri_orig_edge: np.ndarray       # (F,) int32: arista 1..N del dessin padre
    # Índices de vértices originales del dessin dentro de 0..n_vertices-1
    white_vids: List[int]
    black_vids: List[int]
    face_vids: List[int]
    # Cadenas de vértices de la malla subdividida correspondientes a aristas originales
    dessin_edge_chains: List[List[int]]    # N aristas [0, 1] (de blanco a negro)
    ray_zero_chains: List[List[int]]       # N arcos (-inf, 0) (de cara a blanco)
    ray_one_chains: List[List[int]]        # N arcos (1, +inf) (de negro a cara)
    subdivision_level: int


@dataclass
class BelyiEstimate:
    """Resultado de la estimación numérica del par de Belyi (S, beta)."""
    genus: int
    method: str
    converged: bool
    residual: float
    formula_str: str
    summary_lines: List[str] = field(default_factory=list)
    # --- Género 0 ---
    poly_num: Optional[np.ndarray] = None  # coeficientes P(z) en potencias crecientes c_0 + c_1 z + ...
    poly_den: Optional[np.ndarray] = None  # coeficientes Q(z) en potencias crecientes
    mesh_z: Optional[np.ndarray] = None    # (V,) complejo en C U {inf} para cada vértice de la malla
    white_z: Optional[np.ndarray] = None
    black_z: Optional[np.ndarray] = None
    face_z: Optional[np.ndarray] = None
    # --- Género 1 ---
    tau: Optional[complex] = None
    j_invariant: Optional[complex] = None
    g2: Optional[complex] = None
    g3: Optional[complex] = None
    mesh_uv: Optional[np.ndarray] = None       # (V, 2) en R^2 (coordenadas planas por vértice de triángulo o cortadas)
    tri_uv: Optional[np.ndarray] = None        # (F, 3, 2) coordenadas (u, v) continuas por triángulo en el toro
    dessin_uv_chains: Optional[List[np.ndarray]] = None
    ray_zero_uv_chains: Optional[List[np.ndarray]] = None
    ray_one_uv_chains: Optional[List[np.ndarray]] = None
    white_uv: Optional[np.ndarray] = None
    black_uv: Optional[np.ndarray] = None
    face_uv: Optional[np.ndarray] = None
    # --- Género >= 2 ---
    period_matrix: Optional[np.ndarray] = None  # (g, g) matriz de periodos de Riemann Omega
    hyperbolic_area: float = 0.0
    poincare_mesh: Optional[np.ndarray] = None  # opcional para vista 2D hiperbólica
    hyperelliptic_roots: Optional[np.ndarray] = None  # raíces finitas de y^2 = P(x) en g=2
    hyperelliptic_belyi: Optional[Tuple[complex, np.ndarray, np.ndarray]] = None  # (c_b, p_num, p_den)


@dataclass
class Surface3DData:
    """Geometría 3D lista para renderizar en OpenGL/VisPy (totalmente separada del cálculo)."""
    genus: int
    vertices: np.ndarray              # (V, 3) float32
    faces: np.ndarray                 # (F, 3) int32
    normals: np.ndarray               # (V, 3) float32
    face_is_shaded: np.ndarray        # (F,) bool
    dessin_polylines: List[np.ndarray]    # curvas 3D de D = beta^{-1}([0,1])
    ray_zero_polylines: List[np.ndarray]  # curvas 3D de beta^{-1}((-inf,0))
    ray_one_polylines: List[np.ndarray]   # curvas 3D de beta^{-1}((1,+inf))
    white_pts: np.ndarray             # (c0, 3) float32
    black_pts: np.ndarray             # (c1, 3) float32
    face_pts: np.ndarray              # (cinf, 3) float32


@dataclass
class AnalysisResult:
    """Paquete completo devuelto por el motor matemático a la interfaz."""
    invariants: DessinInvariants
    mesh: SubdividedMesh
    belyi: BelyiEstimate
    surface_3d: Surface3DData
