"""
main.py
=======
Punto de entrada de Dessin Belyi Studio (aplicación de escritorio PyQt6 + VisPy OpenGL).
"""
from __future__ import annotations

import sys
from PyQt6.QtWidgets import QApplication

from gui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Dessin Belyi Studio")
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
