"""
gui.graph_editor
================
Editor interactivo 2D de grafos bipartitos con estructura de cinta (dessins d'enfants)
construido sobre PyQt6 QGraphicsView.

Características:
  - Modos: Añadir vértice blanco (o), Añadir vértice negro (*), Añadir arista (curvas
    automáticas para aristas múltiples), Mover vértices, Borrar elementos.
  - Conversión fiel a coordenadas matemáticas (y hacia arriba) para que el orden
    cíclico antihorario en pantalla coincida exactamente con (sigma_0, sigma_1).
  - Diálogo de edición directa de pares de permutaciones (sigma_0, sigma_1) para
    construir grafos no planares arbitrarios de género g >= 1.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
)

from belyi_engine.models import Edge2D, RibbonGraph, Vertex2D


SCALE = 68.0  # píxeles por unidad matemática
VERT_R = 11.0


def parse_cycle_string(text: str) -> List[Tuple[int, ...]]:
    """
    Parsea notación de ciclos disjuntos como '(1,2,3)(4,5,6)' o '(1 2 3)(4 5)'.
    Devuelve lista de tuplas de enteros positivos.
    """
    text = text.strip()
    if not text or text.lower() in ("id", "()"):
        return []
    groups = re.findall(r"\(([^()]+)\)", text)
    if not groups:
        raise ValueError("Usa notación de ciclos entre paréntesis, por ejemplo: (1,2,3)(4,5)")
    cycles: List[Tuple[int, ...]] = []
    seen = set()
    for grp in groups:
        nums = [int(tok) for tok in re.split(r"[\s,;]+", grp.strip()) if tok]
        if not nums:
            continue
        for x in nums:
            if x <= 0:
                raise ValueError("Las etiquetas de aristas deben ser enteros positivos (1..N).")
            if x in seen:
                raise ValueError(f"La arista {x} aparece repetida en más de un ciclo.")
            seen.add(x)
        cycles.append(tuple(nums))
    return cycles


def format_cycles(cycles: List[Tuple[int, ...]]) -> str:
    if not cycles:
        return "id"
    return "".join("(" + ",".join(str(x) for x in c) + ")" for c in cycles)


class PermutationDialog(QDialog):
    """Diálogo para introducir o editar directamente un par (sigma_0, sigma_1)."""

    def __init__(self, s0_str: str = "", s1_str: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Editar par de permutaciones (σ₀, σ₁)")
        self.setMinimumWidth(440)
        layout = QVBoxLayout(self)

        hint = QLabel(
            "Introduce las permutaciones en notación de ciclos disjuntos sobre {1, …, N}.\n"
            "• σ₀: orden antihorario alrededor de los vértices blancos (○)\n"
            "• σ₁: orden antihorario alrededor de los vértices negros (●)\n"
            "Ejemplo (toro hexagonal g=1): σ₀ = (1,2,3)(4,5,6),  σ₁ = (1,4)(2,5)(3,6)"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #b8c7dc; font-size: 11px; margin-bottom: 6px;")
        layout.addWidget(hint)

        form = QFormLayout()
        self.edit_s0 = QLineEdit(s0_str)
        self.edit_s0.setPlaceholderText("(1,2,3)(4,5,6)")
        self.edit_s1 = QLineEdit(s1_str)
        self.edit_s1.setPlaceholderText("(1,4)(2,5)(3,6)")
        form.addRow("σ₀ (blancos ○):", self.edit_s0)
        form.addRow("σ₁ (negros ●):", self.edit_s1)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.result_s0: List[Tuple[int, ...]] = []
        self.result_s1: List[Tuple[int, ...]] = []

    def _validate_and_accept(self):
        try:
            s0 = parse_cycle_string(self.edit_s0.text())
            s1 = parse_cycle_string(self.edit_s1.text())
            all_elems = set()
            for c in s0 + s1:
                all_elems.update(c)
            if not all_elems:
                raise ValueError("Introduce al menos un ciclo no vacío.")
            n = max(all_elems)
            # Completar 1-ciclos implícitos
            s0_present = {x for c in s0 for x in c}
            s1_present = {x for c in s1 for x in c}
            for x in range(1, n + 1):
                if x not in s0_present:
                    s0.append((x,))
                if x not in s1_present:
                    s1.append((x,))
            self.result_s0 = s0
            self.result_s1 = s1
            self.accept()
        except Exception as exc:
            QMessageBox.warning(self, "Permutación inválida", str(exc))


class VertexItem(QGraphicsEllipseItem):
    """Vértice interactivo (blanco o negro) en la escena 2D."""

    def __init__(self, vid: int, color: str, x_scene: float, y_scene: float, editor: "RibbonGraphEditor"):
        super().__init__(-VERT_R, -VERT_R, 2 * VERT_R, 2 * VERT_R)
        self.vid = vid
        self.color = color
        self.editor = editor
        self.setPos(x_scene, y_scene)
        self.setZValue(10)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self._apply_style(selected=False)

    def _apply_style(self, selected: bool = False):
        if selected:
            pen = QPen(QColor("#f5b841"), 3.0)
        else:
            pen = QPen(QColor("#7cb4ff") if self.color == "black" else QColor("#253752"), 2.2)
        brush = QBrush(QColor("#f8fbff") if self.color == "white" else QColor("#152033"))
        self.setPen(pen)
        self.setBrush(brush)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.editor._on_vertex_moved(self.vid)
        return super().itemChange(change, value)


class EdgeItem(QGraphicsPathItem):
    """Arista bipartita (curva cuadrática) con etiqueta de índice."""

    def __init__(self, eid: int, wid: int, bid: int, curve_offset: float):
        super().__init__()
        self.eid = eid
        self.wid = wid
        self.bid = bid
        self.curve_offset = curve_offset
        self.setZValue(2)
        pen = QPen(QColor("#5aa0ff"), 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        self.setPen(pen)

        self.label = QGraphicsSimpleTextItem(str(eid), self)
        self.label.setBrush(QBrush(QColor("#d9e8ff")))
        font = QFont("Segoe UI", 9, QFont.Weight.Bold)
        self.label.setFont(font)
        self.label.setZValue(5)

    def update_geometry(self, pw: QPointF, pb: QPointF):
        dx = pb.x() - pw.x()
        dy = pb.y() - pw.y()
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            dx, dy, dist = 1.0, 0.0, 1.0
        # En escena Qt (y hacia abajo), el offset matemático positivo apunta hacia (+dy, -dx)
        nx, ny = dy / dist, -dx / dist
        off_px = self.curve_offset * SCALE
        ctrl = QPointF(0.5 * (pw.x() + pb.x()) + off_px * nx, 0.5 * (pw.y() + pb.y()) + off_px * ny)

        path = QPainterPath()
        path.moveTo(pw)
        path.quadTo(ctrl, pb)
        self.setPath(path)

        # Punto medio exacto de la curva de Bézier cuadrática (t = 0.5)
        mid = QPointF(
            0.25 * pw.x() + 0.5 * ctrl.x() + 0.25 * pb.x(),
            0.25 * pw.y() + 0.5 * ctrl.y() + 0.25 * pb.y(),
        )
        self.label.setPos(mid.x() - 4, mid.y() - 16)


class RibbonGraphEditor(QGraphicsView):
    """Lienzo interactivo para dibujar grafos bipartitos (dessins d'enfants)."""

    graphModified = pyqtSignal()

    MODE_ADD_WHITE = "white"
    MODE_ADD_BLACK = "black"
    MODE_ADD_EDGE = "edge"
    MODE_MOVE = "move"
    MODE_DELETE = "delete"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene_obj = QGraphicsScene(-320, -260, 640, 520, self)
        self.setScene(self.scene_obj)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setBackgroundBrush(QBrush(QColor("#141b26")))
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setMinimumWidth(340)

        self.mode = self.MODE_MOVE
        self.vertex_items: Dict[int, VertexItem] = {}
        self.edge_items: Dict[int, EdgeItem] = {}
        self._next_vid = 0
        self._next_eid = 1
        self._pending_edge_vid: Optional[int] = None
        self._explicit_white: Optional[Dict[int, List[int]]] = None
        self._explicit_black: Optional[Dict[int, List[int]]] = None
        self._graph_name = "Grafo personalizado"

        self._draw_subtle_grid()

    def _draw_subtle_grid(self):
        pen = QPen(QColor("#1e293b"), 1.0)
        for x in range(-320, 321, 40):
            line = self.scene_obj.addLine(x, -260, x, 260, pen)
            line.setZValue(-10)
        for y in range(-260, 261, 40):
            line = self.scene_obj.addLine(-320, y, 320, y, pen)
            line.setZValue(-10)

    def set_mode(self, mode: str):
        self.mode = mode
        if self._pending_edge_vid is not None and self._pending_edge_vid in self.vertex_items:
            self.vertex_items[self._pending_edge_vid]._apply_style(False)
        self._pending_edge_vid = None

        movable = (mode == self.MODE_MOVE)
        for v_item in self.vertex_items.values():
            v_item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, movable)

    def clear_graph(self):
        for e in list(self.edge_items.values()):
            self.scene_obj.removeItem(e)
        for v in list(self.vertex_items.values()):
            self.scene_obj.removeItem(v)
        self.vertex_items.clear()
        self.edge_items.clear()
        self._next_vid = 0
        self._next_eid = 1
        self._pending_edge_vid = None
        self._explicit_white = None
        self._explicit_black = None
        self._graph_name = "Grafo personalizado"
        self.graphModified.emit()

    def load_ribbon_graph(self, graph: RibbonGraph):
        """Carga un RibbonGraph (preset o editado) en el editor 2D."""
        self.clear_graph()
        self._graph_name = graph.name
        self._explicit_white = (
            {k: list(v) for k, v in graph.explicit_cyclic_white.items()}
            if graph.explicit_cyclic_white is not None
            else None
        )
        self._explicit_black = (
            {k: list(v) for k, v in graph.explicit_cyclic_black.items()}
            if graph.explicit_cyclic_black is not None
            else None
        )

        # Si el grafo viene solo de permutaciones sin vértices 2D, generar layout bipartito limpio
        if not graph.vertices and graph.sigma_0_override and graph.sigma_1_override:
            s0 = graph.sigma_0_override
            s1 = graph.sigma_1_override
            n_w, n_b = len(s0), len(s1)
            verts = []
            w_of = {}
            for i, cyc in enumerate(s0):
                y = (i - 0.5 * (n_w - 1)) * (3.2 / max(n_w, 1))
                verts.append(Vertex2D(i, -1.8, y, "white"))
                for e in cyc:
                    w_of[e] = i
            b_of = {}
            for j, cyc in enumerate(s1):
                y = (j - 0.5 * (n_b - 1)) * (3.2 / max(n_b, 1))
                bid = n_w + j
                verts.append(Vertex2D(bid, 1.8, y, "black"))
                for e in cyc:
                    b_of[e] = bid
            pair_counts: Dict[Tuple[int, int], int] = {}
            edges = []
            for e in sorted(w_of):
                key = (w_of[e], b_of[e])
                cnt = pair_counts.get(key, 0)
                pair_counts[key] = cnt + 1
                off = 0.0 if cnt == 0 else (0.55 * ((cnt + 1) // 2) * (1 if cnt % 2 == 1 else -1))
                edges.append(Edge2D(e, w_of[e], b_of[e], curve_offset=off))
            self._explicit_white = {i: list(cyc) for i, cyc in enumerate(s0)}
            self._explicit_black = {n_w + j: list(cyc) for j, cyc in enumerate(s1)}
        else:
            verts = graph.vertices
            edges = graph.edges

        for v in verts:
            item = VertexItem(v.vid, v.color, v.x * SCALE, -v.y * SCALE, self)
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, self.mode == self.MODE_MOVE)
            self.scene_obj.addItem(item)
            self.vertex_items[v.vid] = item
            self._next_vid = max(self._next_vid, v.vid + 1)

        for e in edges:
            eitem = EdgeItem(e.eid, e.white_id, e.black_id, e.curve_offset)
            self.scene_obj.addItem(eitem)
            self.edge_items[e.eid] = eitem
            self._next_eid = max(self._next_eid, e.eid + 1)
            eitem.update_geometry(
                self.vertex_items[e.white_id].pos(),
                self.vertex_items[e.black_id].pos(),
            )

        self.fitInView(self.scene_obj.itemsBoundingRect().adjusted(-60, -60, 60, 60), Qt.AspectRatioMode.KeepAspectRatio)
        self.graphModified.emit()

    def export_ribbon_graph(self) -> RibbonGraph:
        """Exporta el estado actual del editor como un RibbonGraph puro."""
        verts = []
        for vid, vitem in self.vertex_items.items():
            pos = vitem.pos()
            verts.append(Vertex2D(vid=vid, x=pos.x() / SCALE, y=-pos.y() / SCALE, color=vitem.color))
        edges = []
        for eid in sorted(self.edge_items):
            eitem = self.edge_items[eid]
            edges.append(
                Edge2D(eid=eid, white_id=eitem.wid, black_id=eitem.bid, curve_offset=eitem.curve_offset)
            )
        return RibbonGraph(
            vertices=verts,
            edges=edges,
            explicit_cyclic_white=self._explicit_white,
            explicit_cyclic_black=self._explicit_black,
            name=self._graph_name,
        )

    def _on_vertex_moved(self, vid: int):
        for eitem in self.edge_items.values():
            if eitem.wid == vid or eitem.bid == vid:
                eitem.update_geometry(
                    self.vertex_items[eitem.wid].pos(),
                    self.vertex_items[eitem.bid].pos(),
                )

    def _add_vertex_at(self, scene_pos: QPointF, color: str):
        vid = self._next_vid
        self._next_vid += 1
        item = VertexItem(vid, color, scene_pos.x(), scene_pos.y(), self)
        item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, self.mode == self.MODE_MOVE)
        self.scene_obj.addItem(item)
        self.vertex_items[vid] = item
        self._explicit_white = None
        self._explicit_black = None
        self._graph_name = "Grafo personalizado"
        self.graphModified.emit()

    def _add_edge_between(self, vid_a: int, vid_b: int):
        va = self.vertex_items[vid_a]
        vb = self.vertex_items[vid_b]
        if va.color == vb.color:
            return  # Debe ser bipartito (blanco <-> negro)
        wid = vid_a if va.color == "white" else vid_b
        bid = vid_b if va.color == "white" else vid_a

        # Calcular desplazamiento curvo automático si ya existen aristas entre wid y bid
        existing = [e for e in self.edge_items.values() if e.wid == wid and e.bid == bid]
        cnt = len(existing)
        if cnt == 0:
            offset = 0.0
        else:
            step = (cnt + 1) // 2
            offset = 0.62 * step * (1.0 if cnt % 2 == 1 else -1.0)

        eid = self._next_eid
        self._next_eid += 1
        eitem = EdgeItem(eid, wid, bid, offset)
        self.scene_obj.addItem(eitem)
        self.edge_items[eid] = eitem
        eitem.update_geometry(self.vertex_items[wid].pos(), self.vertex_items[bid].pos())
        self._explicit_white = None
        self._explicit_black = None
        self._graph_name = "Grafo personalizado"
        self.graphModified.emit()

    def _delete_item(self, item: QGraphicsItem):
        if isinstance(item, VertexItem):
            vid = item.vid
            to_rem = [eid for eid, e in self.edge_items.items() if e.wid == vid or e.bid == vid]
            for eid in to_rem:
                self.scene_obj.removeItem(self.edge_items.pop(eid))
            self.scene_obj.removeItem(self.vertex_items.pop(vid))
            self._explicit_white = None
            self._explicit_black = None
            self.graphModified.emit()
        elif isinstance(item, EdgeItem):
            self.scene_obj.removeItem(self.edge_items.pop(item.eid))
            self._explicit_white = None
            self._explicit_black = None
            self.graphModified.emit()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            hit = self.itemAt(event.pos())
            if isinstance(hit, QGraphicsSimpleTextItem) and isinstance(hit.parentItem(), EdgeItem):
                hit = hit.parentItem()

            if self.mode == self.MODE_ADD_WHITE:
                self._add_vertex_at(scene_pos, "white")
                return
            if self.mode == self.MODE_ADD_BLACK:
                self._add_vertex_at(scene_pos, "black")
                return
            if self.mode == self.MODE_DELETE:
                if hit is not None:
                    self._delete_item(hit)
                return
            if self.mode == self.MODE_ADD_EDGE:
                if isinstance(hit, VertexItem):
                    if self._pending_edge_vid is None:
                        self._pending_edge_vid = hit.vid
                        hit._apply_style(True)
                    else:
                        prev = self._pending_edge_vid
                        self.vertex_items[prev]._apply_style(False)
                        self._pending_edge_vid = None
                        if prev != hit.vid:
                            self._add_edge_between(prev, hit.vid)
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self.mode == self.MODE_MOVE and event.button() == Qt.MouseButton.LeftButton:
            # Al soltar un vértice movido, si el usuario alteró la geometría de un grafo planar,
            # notificamos para que pueda recalcularse si lo desea
            self.graphModified.emit()
