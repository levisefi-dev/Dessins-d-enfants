"""
gui.main_window
===============
Ventana principal PyQt6 de Dessin Belyi Studio.
Conecta el editor 2D (`RibbonGraphEditor`), el motor de cálculo en hilo separado
(`BelyiWorker` sobre `belyi_engine.analyze_dessin`), el visor OpenGL 3D
(`TessellationViewport3D`) y el inspector matemático (`MathInspectorPanel`).
"""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from belyi_engine import AnalysisResult, RibbonGraph, analyze_dessin, get_presets
from .graph_editor import PermutationDialog, RibbonGraphEditor, format_cycles
from .info_panel import MathInspectorPanel
from .viewport_3d import TessellationViewport3D


DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #111824;
    color: #dce7f7;
    font-family: 'Segoe UI', sans-serif;
    font-size: 12px;
}
QPushButton {
    background-color: #1d2a3f;
    color: #dce7f7;
    border: 1px solid #2e4363;
    border-radius: 5px;
    padding: 6px 10px;
}
QPushButton:hover {
    background-color: #263956;
    border-color: #4a72a8;
}
QPushButton:checked {
    background-color: #24578a;
    border-color: #66b3ff;
    color: #ffffff;
    font-weight: bold;
}
QPushButton#computeBtn {
    background-color: #1f6f54;
    border: 1px solid #35a881;
    color: #ffffff;
    font-weight: bold;
    padding: 8px 14px;
    font-size: 12.5px;
}
QPushButton#computeBtn:hover {
    background-color: #268666;
}
QComboBox {
    background-color: #182334;
    color: #e6f0ff;
    border: 1px solid #2e4363;
    border-radius: 5px;
    padding: 5px 8px;
}
QComboBox QAbstractItemView {
    background-color: #182334;
    color: #e6f0ff;
    selection-background-color: #264d7a;
}
QCheckBox {
    spacing: 6px;
    color: #c8d8ee;
}
QSplitter::handle {
    background-color: #202d42;
    width: 3px;
}
QStatusBar {
    background-color: #0c121b;
    color: #8ea4c4;
    border-top: 1px solid #1f2c40;
}
"""


class BelyiWorker(QThread):
    """Ejecuta el motor matemático puro en un hilo en segundo plano sin congelar la GUI."""

    finishedResult = pyqtSignal(object)
    failedError = pyqtSignal(str)

    def __init__(self, graph: RibbonGraph, subdivision_level: int):
        super().__init__()
        self.graph = graph
        self.subdivision_level = subdivision_level

    def run(self):
        try:
            res = analyze_dessin(self.graph, subdivision_level=self.subdivision_level)
            self.finishedResult.emit(res)
        except Exception as exc:
            self.failedError.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Dessin Belyi Studio — Categorías de Galois, Pares de Belyi y Teselaciones 3D")
        self.resize(1440, 860)
        self.setStyleSheet(DARK_STYLESHEET)

        self.presets = get_presets()
        self._worker: Optional[BelyiWorker] = None
        self._pending_recompute: bool = False
        self._last_result: Optional[AnalysisResult] = None
        self._last_genus: Optional[int] = None

        self._build_ui()

        # Cargar el toro hexagonal (dona bonita de género 1) al inicio para impacto inmediato
        self.preset_combo.setCurrentIndex(7)
        self._on_preset_selected(7)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(8, 8, 8, 4)
        root_layout.setSpacing(6)

        # --- Barra superior: presets + acción principal ---
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        lbl_preset = QLabel("Ejemplo:")
        lbl_preset.setStyleSheet("font-weight: bold; color: #9ec5ff;")
        top_bar.addWidget(lbl_preset)

        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumWidth(310)
        for p in self.presets:
            self.preset_combo.addItem(p.name)
        self.preset_combo.activated.connect(self._on_preset_selected)
        top_bar.addWidget(self.preset_combo)

        btn_perms = QPushButton("Editar (σ₀, σ₁)…")
        btn_perms.setToolTip("Introduce o edita directamente el par de permutaciones (permite cualquier género g ≥ 0)")
        btn_perms.clicked.connect(self._open_permutation_dialog)
        top_bar.addWidget(btn_perms)

        top_bar.addSpacing(12)
        lbl_sub = QLabel("Resolución:")
        top_bar.addWidget(lbl_sub)
        self.sub_combo = QComboBox()
        self.sub_combo.addItem("Rápida (subdiv. 2)", 2)
        self.sub_combo.addItem("Alta (subdiv. 3)", 3)
        self.sub_combo.setCurrentIndex(1)
        top_bar.addWidget(self.sub_combo)

        top_bar.addStretch(1)

        self.compute_btn = QPushButton("▶ Calcular Par de Belyi y Teselación 3D")
        self.compute_btn.setObjectName("computeBtn")
        self.compute_btn.clicked.connect(self.compute_current_graph)
        top_bar.addWidget(self.compute_btn)

        root_layout.addLayout(top_bar)

        # --- Divisor principal de 3 paneles ---
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter, 1)

        # Panel Izquierdo: Editor 2D de grafos bipartitos
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(4, 4, 4, 4)
        left_layout.setSpacing(6)

        lbl_ed = QLabel("Editor 2D de Grafo Bipartito (Dessin d'Enfant)")
        lbl_ed.setStyleSheet("font-size: 13px; font-weight: bold; color: #e2eeff;")
        left_layout.addWidget(lbl_ed)

        # Barra de herramientas del editor 2D
        tool_row = QHBoxLayout()
        tool_row.setSpacing(4)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)

        tools = [
            ("○ Blanco", RibbonGraphEditor.MODE_ADD_WHITE, "Añadir vértice blanco (sobre 0)"),
            ("● Negro", RibbonGraphEditor.MODE_ADD_BLACK, "Añadir vértice negro (sobre 1)"),
            ("➰ Arista", RibbonGraphEditor.MODE_ADD_EDGE, "Conectar un vértice blanco con uno negro"),
            ("✋ Mover", RibbonGraphEditor.MODE_MOVE, "Arrastrar vértices"),
            ("✕ Borrar", RibbonGraphEditor.MODE_DELETE, "Eliminar vértice o arista"),
        ]
        for label, mode_key, tip in tools:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _chk, mk=mode_key: self.editor.set_mode(mk))
            self.mode_group.addButton(btn)
            tool_row.addWidget(btn)
            if mode_key == RibbonGraphEditor.MODE_MOVE:
                btn.setChecked(True)

        btn_clear = QPushButton("Limpiar")
        btn_clear.setToolTip("Vaciar el lienzo 2D")
        btn_clear.clicked.connect(lambda: self.editor.clear_graph())
        tool_row.addWidget(btn_clear)
        left_layout.addLayout(tool_row)

        self.editor = RibbonGraphEditor()
        left_layout.addWidget(self.editor, 1)

        ed_hint = QLabel(
            "Consejo: añade vértices ○ y ●, únelos con Arista (aristas repetidas se curvan automáticamente) "
            "y pulsa Calcular. Para géneros g ≥ 1 no planares, usa «Editar (σ₀, σ₁)…»."
        )
        ed_hint.setWordWrap(True)
        ed_hint.setStyleSheet("color: #8ba3c4; font-size: 11px;")
        left_layout.addWidget(ed_hint)

        splitter.addWidget(left_panel)

        # Panel Central: Visor OpenGL 3D (VisPy)
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(4, 4, 4, 4)
        center_layout.setSpacing(6)

        header_3d = QHBoxLayout()
        lbl_3d = QLabel("Superficie 3D de Género g y Teselación Bipartita T(D)")
        lbl_3d.setStyleSheet("font-size: 13px; font-weight: bold; color: #e2eeff;")
        header_3d.addWidget(lbl_3d)
        header_3d.addStretch(1)

        btn_reset_cam = QPushButton("Centrar cámara")
        btn_reset_cam.clicked.connect(lambda: self.viewport.reset_camera())
        header_3d.addWidget(btn_reset_cam)

        btn_snap = QPushButton("Guardar PNG…")
        btn_snap.clicked.connect(self._export_png)
        header_3d.addWidget(btn_snap)
        center_layout.addLayout(header_3d)

        self.viewport = TessellationViewport3D()
        center_layout.addWidget(self.viewport, 1)

        # Controles de capas 3D
        controls_3d = QHBoxLayout()
        controls_3d.setSpacing(12)
        chk_tess = QCheckBox("Teselación ℍ±")
        chk_tess.setChecked(True)
        chk_tess.toggled.connect(self.viewport.set_show_tessellation)
        controls_3d.addWidget(chk_tess)

        chk_dessin = QCheckBox("Grafo D")
        chk_dessin.setChecked(True)
        chk_dessin.toggled.connect(self.viewport.set_show_dessin)
        controls_3d.addWidget(chk_dessin)

        chk_rays = QCheckBox("Rayos reales")
        chk_rays.setChecked(True)
        chk_rays.toggled.connect(self.viewport.set_show_rays)
        controls_3d.addWidget(chk_rays)

        chk_verts = QCheckBox("Vértices ○/●")
        chk_verts.setChecked(True)
        chk_verts.toggled.connect(self.viewport.set_show_vertices)
        controls_3d.addWidget(chk_verts)

        chk_faces = QCheckBox("Centros ×")
        chk_faces.setChecked(True)
        chk_faces.toggled.connect(self.viewport.set_show_faces)
        controls_3d.addWidget(chk_faces)

        chk_wire = QCheckBox("Malla")
        chk_wire.setChecked(False)
        chk_wire.toggled.connect(self.viewport.set_show_wireframe)
        controls_3d.addWidget(chk_wire)

        chk_rot = QCheckBox("Auto-rotar")
        chk_rot.setChecked(False)
        chk_rot.toggled.connect(self.viewport.set_auto_rotate)
        controls_3d.addWidget(chk_rot)

        controls_3d.addStretch(1)
        center_layout.addLayout(controls_3d)

        splitter.addWidget(center_panel)

        # Panel Derecho: Inspector Matemático
        self.inspector = MathInspectorPanel()
        splitter.addWidget(self.inspector)

        splitter.setSizes([380, 680, 360])

        # Barra de estado
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage(
            "Listo · Arrastra en el visor 3D para rotar la dona · Rueda para zoom · Shift+arrastrar para desplazar"
        )

    def _on_preset_selected(self, index: int):
        if 0 <= index < len(self.presets):
            self.editor.load_ribbon_graph(self.presets[index])
            self.compute_current_graph()

    def _open_permutation_dialog(self):
        s0_init = ""
        s1_init = ""
        if self._last_result is not None:
            s0_init = format_cycles(self._last_result.invariants.sigma_0)
            s1_init = format_cycles(self._last_result.invariants.sigma_1)
        dlg = PermutationDialog(s0_init, s1_init, parent=self)
        if dlg.exec():
            graph = RibbonGraph(
                sigma_0_override=dlg.result_s0,
                sigma_1_override=dlg.result_s1,
                name="Permutaciones personalizadas",
            )
            self.editor.load_ribbon_graph(graph)
            self.compute_current_graph()

    def compute_current_graph(self):
        if self._worker is not None and self._worker.isRunning():
            self._pending_recompute = True
            return
        self._pending_recompute = False
        graph = self.editor.export_ribbon_graph()
        if not graph.edges and graph.sigma_0_override is None:
            self.inspector.show_error("Añade al menos un vértice blanco, uno negro y una arista.")
            return

        sub_level = int(self.sub_combo.currentData())
        self.compute_btn.setEnabled(False)
        self.inspector.show_computing()
        self.status_bar.showMessage("Calculando monodromía, par de Belyi y superficie 3D…")

        self._worker = BelyiWorker(graph, sub_level)
        self._worker.finishedResult.connect(self._on_compute_finished)
        self._worker.failedError.connect(self._on_compute_failed)
        self._worker.start()

    def _on_compute_finished(self, result: AnalysisResult):
        self.compute_btn.setEnabled(True)
        self._last_result = result
        reset_cam = (self._last_genus != result.invariants.genus)
        self._last_genus = result.invariants.genus

        self.inspector.update_result(result)
        self.viewport.set_surface(result.surface_3d, reset_camera=reset_cam)
        self.status_bar.showMessage(
            f"Listo · g = {result.invariants.genus}, N = {result.invariants.degree}, "
            f"residuo = {result.belyi.residual:.2e}"
        )
        if self._pending_recompute:
            self._pending_recompute = False
            self.compute_current_graph()

    def _on_compute_failed(self, err: str):
        self.compute_btn.setEnabled(True)
        self.inspector.show_error(f"Error de cálculo: {err}")
        self.status_bar.showMessage(f"Error: {err}")
        if self._pending_recompute:
            self._pending_recompute = False
            self.compute_current_graph()

    def _export_png(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar captura 3D", "dessin_3d.png", "Imágenes PNG (*.png)"
        )
        if not path:
            return
        try:
            rgba = self.viewport.render_to_image()
            h, w, _ = rgba.shape
            img = QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
            img.save(path, "PNG")
            self.status_bar.showMessage(f"Captura guardada en {path}")
        except Exception as exc:
            QMessageBox.warning(self, "Error al exportar", str(exc))
