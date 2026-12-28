"""
gui.info_panel
==============
Panel lateral de inspección matemática: muestra los invariantes de categoría de Galois,
el par de permutaciones (sigma_0, sigma_1, sigma_1 o sigma_0) y la estimación numérica
del par de Belyi (S, beta) (función racional para g=0, módulo tau y j(E) para g=1,
matriz de periodos de Riemann Omega para g >= 2).
"""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFrame,
    QLabel,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from belyi_engine.models import AnalysisResult
from .graph_editor import format_cycles


class MathInspectorPanel(QWidget):
    """Inspector de solo lectura que presenta el análisis matemático de `belyi_engine`."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(300)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        title = QLabel("Inspector Matemático (Categoría de Galois)")
        title.setStyleSheet("font-size: 13px; font-weight: bold; color: #e2eeff;")
        layout.addWidget(title)

        self.badge_label = QLabel("Dibuja un grafo o elige un ejemplo y pulsa Calcular.")
        self.badge_label.setWordWrap(True)
        self.badge_label.setStyleSheet(
            "background: #1b2536; border: 1px solid #2b3c57; border-radius: 6px; "
            "padding: 8px; color: #9ec5ff; font-size: 12px;"
        )
        layout.addWidget(self.badge_label)

        self.text = QTextEdit()
        self.text.setReadOnly(True)
        self.text.setStyleSheet(
            "QTextEdit { background: #101722; color: #dce7f7; border: 1px solid #25344b; "
            "border-radius: 6px; font-family: 'Consolas', 'Cascadia Code', monospace; "
            "font-size: 11.5px; padding: 8px; }"
        )
        layout.addWidget(self.text, 1)

    def show_error(self, message: str):
        self.badge_label.setText(f"⚠ {message}")
        self.badge_label.setStyleSheet(
            "background: #331c22; border: 1px solid #7f3142; border-radius: 6px; "
            "padding: 8px; color: #ffb4c2; font-size: 12px;"
        )

    def show_computing(self):
        self.badge_label.setText("⏳ Calculando invariantes, par de Belyi y superficie 3D…")
        self.badge_label.setStyleSheet(
            "background: #1e2a3d; border: 1px solid #3c5b8c; border-radius: 6px; "
            "padding: 8px; color: #f6d379; font-size: 12px;"
        )

    def update_result(self, result: AnalysisResult):
        inv = result.invariants
        est = result.belyi
        s3d = result.surface_3d

        surf_name = {
            0: "Esfera de Riemann 𝕊²",
            1: "Toro suave (dona) 𝕋²",
            2: "Doble dona (género 2)",
            3: "Triple dona (género 3)",
        }.get(inv.genus, f"Dona de {inv.genus} asas (género {inv.genus})")

        conn_note = "" if inv.connected else f"  [⚠ {inv.n_components} comp.; mostrando la mayor]"
        self.badge_label.setText(
            f"Género g = {inv.genus}  ·  Grado N = {inv.degree}  ·  {surf_name}{conn_note}"
        )
        self.badge_label.setStyleSheet(
            "background: #16293a; border: 1px solid #2e6087; border-radius: 6px; "
            "padding: 8px; color: #8de0ff; font-size: 12px; font-weight: bold;"
        )

        mon_str = str(inv.monodromy_order) if inv.monodromy_order is not None else "> 30 000"
        t_n, t_m, t_l = inv.triangle_type

        lines = [
            "══ 1. INVARIANTES DE GALOIS (FinSet_{F̂₂}) ══",
            f"  Grado (aristas) N     : {inv.degree}",
            f"  Género topológico g   : {inv.genus}   (χ = 2 − 2g = {inv.euler_char})",
            f"  Pasaporte (○; ●; ×)   : ({inv.passport_white}; {inv.passport_black}; {inv.passport_face})",
            f"  |Mon(D)|              : {mon_str}",
            f"  |Aut(D)| = |Z(Mon)|   : {inv.automorphism_order}",
            f"  Regular (de Galois)   : {'Sí (objeto de Galois)' if inv.is_regular else 'No'}",
            f"  Uniforme / Limpio     : {'Sí' if inv.is_uniform else 'No'} / {'Sí' if inv.is_clean else 'No'}",
            f"  Grupo triangular      : Γ_{{{t_n},{t_m},{t_l}}}  ({inv.geometry_type})",
            "",
            "══ 2. PAR DE PERMUTACIONES (monodromía) ══",
            f"  σ₀ (blancos ○)        : {format_cycles(inv.sigma_0)}",
            f"  σ₁ (negros ●)         : {format_cycles(inv.sigma_1)}",
            f"  σ∞ = σ₁∘σ₀ (caras ×)  : {format_cycles(inv.sigma_inf)}",
            "",
            "══ 3. ESTIMACIÓN NUMÉRICA DEL PAR DE BELYI ══",
            f"  Método: {est.method}",
            "",
        ]
        lines.extend(f"  {ln}" for ln in est.summary_lines)
        lines.extend([
            "",
            "══ 4. MALLA 3D RENDERIZADA ══",
            f"  Superficie : {surf_name}",
            f"  Triángulos : {len(s3d.faces)}   (Vértices: {len(s3d.vertices)})",
            f"  Aristas D  : {len(s3d.dessin_polylines)} curvas 3D sobre la superficie",
        ])

        self.text.setPlainText("\n".join(lines))
