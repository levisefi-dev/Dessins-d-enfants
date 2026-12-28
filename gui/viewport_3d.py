"""
gui.viewport_3d
===============
Visor 3D interactivo basado en VisPy / OpenGL embebido en PyQt6.
Consume exclusivamente `Surface3DData` (sin importar lógica matemática del motor)
y renderiza superficies suaves ("donas bonitas" de género g) usando únicamente
mallas triangulares 3D (GL_TRIANGLES) para máxima estabilidad en Windows OpenGL
(evita el crash de _GLLineVisual / glDrawArrays(GL_LINES) en drivers gráficos):
  - Teselación bipartita H+ (blanco porcelana) / H- (azul cobalto) con normales analíticas
  - Grafo bipartito D = beta^{-1}([0,1]) como tubos cilíndricos 3D dorados volumétricos
  - Rayos reales beta^{-1}((-inf, 0)) y beta^{-1}((1, +inf)) como filamentos 3D suaves
  - Esferas 3D brillantes para vértices blancos (o), negros (*) y octaedros para centros (x)
  - Cámara orbital suave, auto-rotación opcional y exportación de capturas PNG.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple
import numpy as np

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QVBoxLayout, QWidget

import vispy
vispy.use("pyqt6")
from vispy import scene  # noqa: E402
from vispy.geometry import MeshData  # noqa: E402
from vispy.visuals.filters import WireframeFilter  # noqa: E402

from belyi_engine.models import Surface3DData


def _build_tubes_mesh(
    polylines: List[np.ndarray],
    radius: float,
    n_sides: int = 6,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Convierte una lista de polilíneas 3D en una malla triangular de tubos cilíndricos suaves.
    100% vectorizado en NumPy; nunca usa GL_LINES.
    """
    p0_list = []
    p1_list = []
    for pl in polylines:
        if len(pl) < 2:
            continue
        p0_list.append(pl[:-1])
        p1_list.append(pl[1:])
    if not p0_list:
        return None

    p0 = np.vstack(p0_list).astype(np.float64)
    p1 = np.vstack(p1_list).astype(np.float64)
    diff = p1 - p0
    lengths = np.linalg.norm(diff, axis=1)
    valid = lengths > 1e-6
    if not np.any(valid):
        return None

    p0 = p0[valid]
    p1 = p1[valid]
    t = diff[valid] / lengths[valid, None]  # (M, 3)

    # Solapar ligeramente los extremos para cerrar las uniones entre segmentos consecutivos
    ext = 0.45 * radius
    p0_ext = p0 - ext * t
    p1_ext = p1 + ext * t

    # Marco ortonormal (u, v) perpendicular a cada segmento t
    ref = np.zeros_like(t)
    use_z = np.abs(t[:, 2]) < 0.9
    ref[use_z, 2] = 1.0
    ref[~use_z, 0] = 1.0

    u = np.cross(t, ref)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    v = np.cross(t, u)

    angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
    ca = np.cos(angles)[None, :, None]  # (1, S, 1)
    sa = np.sin(angles)[None, :, None]  # (1, S, 1)

    ring_n = ca * u[:, None, :] + sa * v[:, None, :]  # (M, S, 3)
    ring0 = p0_ext[:, None, :] + radius * ring_n
    ring1 = p1_ext[:, None, :] + radius * ring_n

    M = len(p0)
    S = n_sides
    verts = np.concatenate([ring0, ring1], axis=1).reshape(M * 2 * S, 3)
    norms = np.concatenate([ring_n, ring_n], axis=1).reshape(M * 2 * S, 3)

    # Índices de caras para los M cilindros
    base = (np.arange(M, dtype=np.int32) * (2 * S))[:, None]  # (M, 1)
    i0 = np.arange(S, dtype=np.int32)[None, :]
    i1 = (i0 + 1) % S
    a = base + i0
    b = base + i1
    c = base + S + i1
    d = base + S + i0

    f1 = np.stack([a, b, c], axis=-1).reshape(-1, 3)
    f2 = np.stack([a, c, d], axis=-1).reshape(-1, 3)
    faces = np.vstack([f1, f2]).astype(np.int32)

    return verts.astype(np.float32), faces, norms.astype(np.float32)


def _unit_uv_sphere(n_lat: int = 8, n_lon: int = 14) -> Tuple[np.ndarray, np.ndarray]:
    """Plantilla de esfera unitaria (vértices == normales, triángulos)."""
    verts = [[0.0, 0.0, 1.0]]
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(n_lon):
            th = 2.0 * math.pi * j / n_lon
            verts.append([sp * math.cos(th), sp * math.sin(th), cp])
    verts.append([0.0, 0.0, -1.0])
    v_arr = np.array(verts, dtype=np.float64)

    faces = []
    # Casquete norte
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([0, 1 + j, 1 + jn])
    # Bandas intermedias
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = r0 + n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])
    # Casquete sur
    south = len(verts) - 1
    r_last = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([south, r_last + jn, r_last + j])
    return v_arr, np.array(faces, dtype=np.int32)


_SPHERE_V, _SPHERE_F = _unit_uv_sphere(n_lat=8, n_lon=14)

_OCTA_V = np.array(
    [[0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]],
    dtype=np.float64,
)
_OCTA_F = np.array(
    [
        [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1],
        [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4],
    ],
    dtype=np.int32,
)


def _build_instanced_mesh(
    centers: np.ndarray,
    radius: float,
    template_v: np.ndarray,
    template_f: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Instancia esferas u octaedros 3D en todas las posiciones `centers` (K, 3)."""
    if len(centers) == 0:
        return None
    K = len(centers)
    nv = len(template_v)
    verts = (centers[:, None, :].astype(np.float64) + radius * template_v[None, :, :]).reshape(-1, 3)
    norms = np.tile(template_v, (K, 1))
    offsets = (np.arange(K, dtype=np.int32) * nv)[:, None, None]
    faces = (template_f[None, :, :] + offsets).reshape(-1, 3)
    return verts.astype(np.float32), faces.astype(np.int32), norms.astype(np.float32)


def _configure_studio_lighting(mesh_vis: scene.visuals.Mesh, ambient: float = 0.48, diffuse: float = 0.68, specular: float = 0.30, shininess: float = 64.0):
    if mesh_vis.shading_filter is not None:
        sf = mesh_vis.shading_filter
        sf.light_dir = (6.0, 5.0, -10.0)
        sf.ambient_light = (1.0, 1.0, 1.0, ambient)
        sf.diffuse_light = (1.0, 1.0, 1.0, diffuse)
        sf.specular_light = (1.0, 1.0, 1.0, specular)
        sf.ambient_coefficient = (1.0, 1.0, 1.0, 1.0)
        sf.diffuse_coefficient = (1.0, 1.0, 1.0, 1.0)
        sf.specular_coefficient = (1.0, 1.0, 1.0, 1.0)
        sf.shininess = shininess


class TessellationViewport3D(QWidget):
    """Widget PyQt6 que aloja el SceneCanvas OpenGL de VisPy para renderizar la dona 3D."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.canvas = scene.SceneCanvas(
            keys="interactive",
            bgcolor="#0e1420",
            show=False,
            parent=self,
        )
        layout.addWidget(self.canvas.native)

        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.cameras.TurntableCamera(
            fov=40.0,
            distance=5.0,
            elevation=36.0,
            azimuth=32.0,
            up="+z",
        )

        # Estado de capas visibles
        self._show_tessellation = True
        self._show_dessin = True
        self._show_rays = True
        self._show_vertices = True
        self._show_faces = True
        self._show_wireframe = False

        # Referencias a los visuales activos (todos son Mesh GL_TRIANGLES)
        self._surface_data: Optional[Surface3DData] = None
        self._mesh_visual = None
        self._wireframe_filter = None
        self._dessin_mesh = None
        self._ray_zero_mesh = None
        self._ray_one_mesh = None
        self._white_mesh = None
        self._black_mesh = None
        self._face_mesh = None

        # Temporizador para rotación automática suave
        self._rot_timer = QTimer(self)
        self._rot_timer.setInterval(25)
        self._rot_timer.timeout.connect(self._step_rotation)

    def _clear_visuals(self):
        for attr in (
            "_mesh_visual",
            "_dessin_mesh",
            "_ray_zero_mesh",
            "_ray_one_mesh",
            "_white_mesh",
            "_black_mesh",
            "_face_mesh",
        ):
            vis = getattr(self, attr)
            if vis is not None:
                vis.parent = None
                setattr(self, attr, None)
        self._wireframe_filter = None

    def _make_colored_mesh(
        self,
        geom: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        rgba: Tuple[float, float, float, float],
        visible: bool,
        ambient: float = 0.56,
        diffuse: float = 0.62,
        specular: float = 0.35,
        shininess: float = 48.0,
    ):
        if geom is None:
            return None
        verts, faces, norms = geom
        mdata = MeshData(vertices=verts, faces=faces)
        mdata._vertex_normals = norms
        vis = scene.visuals.Mesh(
            meshdata=mdata,
            color=rgba,
            shading="smooth",
            parent=self.view.scene,
        )
        _configure_studio_lighting(vis, ambient=ambient, diffuse=diffuse, specular=specular, shininess=shininess)
        vis.set_gl_state("opaque")
        vis.visible = visible
        return vis

    def set_surface(self, data: Surface3DData, reset_camera: bool = False):
        """Actualiza la escena 3D con una nueva superficie Surface3DData."""
        self._surface_data = data
        self._clear_visuals()

        n_f = len(data.faces)
        face_colors = np.empty((n_f, 4), dtype=np.float32)
        if self._show_tessellation:
            # H+ (blanco porcelana brillante) vs H- (azul cobalto vibrante)
            face_colors[~data.face_is_shaded] = [0.97, 0.98, 1.00, 1.0]
            face_colors[data.face_is_shaded] = [0.24, 0.52, 0.86, 1.0]
        else:
            face_colors[:] = [0.80, 0.87, 0.95, 1.0]

        mdata = MeshData(
            vertices=data.vertices,
            faces=data.faces,
            face_colors=face_colors,
        )
        # Normales analíticas exactas para sombreado porcelana sin facetas
        mdata._vertex_normals = data.normals.astype(np.float32)

        self._mesh_visual = scene.visuals.Mesh(
            meshdata=mdata,
            shading="smooth",
            parent=self.view.scene,
        )
        _configure_studio_lighting(self._mesh_visual, ambient=0.48, diffuse=0.68, specular=0.30, shininess=64.0)
        self._mesh_visual.set_gl_state("opaque", polygon_offset_fill=True, polygon_offset=(2.0, 2.0))

        self._wireframe_filter = WireframeFilter(
            color=(0.12, 0.18, 0.28, 0.38),
            width=0.8,
            enabled=self._show_wireframe,
        )
        self._mesh_visual.attach(self._wireframe_filter)

        # Escala de grosor ligeramente adaptada al género para que todo se lea nítido
        tube_r = 0.022 if data.genus <= 1 else 0.017
        ray_r = 0.0085 if data.genus <= 1 else 0.0065
        vtx_r = 0.064 if data.genus <= 1 else 0.052
        face_r = 0.044 if data.genus <= 1 else 0.036

        # 1. Aristas del dessin D = beta^{-1}([0,1]) como tubos cilíndricos 3D dorados
        self._dessin_mesh = self._make_colored_mesh(
            _build_tubes_mesh(data.dessin_polylines, radius=tube_r, n_sides=6),
            rgba=(1.00, 0.74, 0.05, 1.0),
            visible=self._show_dessin,
            ambient=0.62,
            diffuse=0.55,
            specular=0.45,
            shininess=48.0,
        )

        # 2. Rayos reales (-inf, 0) en turquesa y (1, +inf) en coral
        self._ray_zero_mesh = self._make_colored_mesh(
            _build_tubes_mesh(data.ray_zero_polylines, radius=ray_r, n_sides=5),
            rgba=(0.16, 0.82, 0.70, 1.0),
            visible=self._show_rays,
            ambient=0.60,
            diffuse=0.50,
            specular=0.25,
        )
        self._ray_one_mesh = self._make_colored_mesh(
            _build_tubes_mesh(data.ray_one_polylines, radius=ray_r, n_sides=5),
            rgba=(0.95, 0.44, 0.48, 1.0),
            visible=self._show_rays,
            ambient=0.60,
            diffuse=0.50,
            specular=0.25,
        )

        # 3. Vértices blancos (o), negros (*) como esferas 3D y centros de caras (x) como octaedros 3D
        self._white_mesh = self._make_colored_mesh(
            _build_instanced_mesh(data.white_pts, radius=vtx_r, template_v=_SPHERE_V, template_f=_SPHERE_F),
            rgba=(0.99, 0.99, 1.00, 1.0),
            visible=self._show_vertices,
            ambient=0.58,
            diffuse=0.62,
            specular=0.45,
            shininess=80.0,
        )
        self._black_mesh = self._make_colored_mesh(
            _build_instanced_mesh(data.black_pts, radius=vtx_r, template_v=_SPHERE_V, template_f=_SPHERE_F),
            rgba=(0.10, 0.13, 0.22, 1.0),
            visible=self._show_vertices,
            ambient=0.45,
            diffuse=0.55,
            specular=0.55,
            shininess=90.0,
        )
        self._face_mesh = self._make_colored_mesh(
            _build_instanced_mesh(data.face_pts, radius=face_r, template_v=_OCTA_V, template_f=_OCTA_F),
            rgba=(0.10, 0.86, 0.74, 1.0),
            visible=self._show_faces,
            ambient=0.58,
            diffuse=0.60,
            specular=0.45,
        )

        if reset_camera:
            self.reset_camera()
        self.canvas.update()

    def reset_camera(self):
        if self._surface_data is None:
            return
        pts = self._surface_data.vertices
        center = pts.mean(axis=0)
        radius = float(np.max(np.linalg.norm(pts - center, axis=1)))
        self.view.camera.center = tuple(center.tolist())
        self.view.camera.distance = max(4.3, 3.05 * radius)
        self.view.camera.elevation = 38.0 if self._surface_data.genus >= 1 else 26.0
        self.view.camera.azimuth = 32.0 if self._surface_data.genus != 2 else 18.0
        self.canvas.update()

    # --- Conmutadores de capas visuales ---

    def set_show_tessellation(self, enabled: bool):
        self._show_tessellation = enabled
        if self._surface_data is not None:
            self.set_surface(self._surface_data, reset_camera=False)

    def set_show_dessin(self, enabled: bool):
        self._show_dessin = enabled
        if self._dessin_mesh is not None:
            self._dessin_mesh.visible = enabled
            self.canvas.update()

    def set_show_rays(self, enabled: bool):
        self._show_rays = enabled
        if self._ray_zero_mesh is not None:
            self._ray_zero_mesh.visible = enabled
        if self._ray_one_mesh is not None:
            self._ray_one_mesh.visible = enabled
        self.canvas.update()

    def set_show_vertices(self, enabled: bool):
        self._show_vertices = enabled
        if self._white_mesh is not None:
            self._white_mesh.visible = enabled
        if self._black_mesh is not None:
            self._black_mesh.visible = enabled
        self.canvas.update()

    def set_show_faces(self, enabled: bool):
        self._show_faces = enabled
        if self._face_mesh is not None:
            self._face_mesh.visible = enabled
            self.canvas.update()

    def set_show_wireframe(self, enabled: bool):
        self._show_wireframe = enabled
        if self._wireframe_filter is not None:
            self._wireframe_filter.enabled = enabled
            self.canvas.update()

    def set_auto_rotate(self, enabled: bool):
        if enabled:
            self._rot_timer.start()
        else:
            self._rot_timer.stop()

    def _step_rotation(self):
        self.view.camera.azimuth = (self.view.camera.azimuth + 0.55) % 360.0
        self.canvas.update()

    def render_to_image(self) -> np.ndarray:
        """Renderiza el viewport actual a un array RGBA uint8 (usando el framebuffer 24-bit nativo)."""
        from PyQt6.QtGui import QImage

        native = self.canvas.native
        if hasattr(native, "grabFramebuffer") and native.isVisible():
            qimg = native.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
            w, h = qimg.width(), qimg.height()
            ptr = qimg.bits()
            ptr.setsize(w * h * 4)
            return np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 4)).copy()
        return self.canvas.render()
