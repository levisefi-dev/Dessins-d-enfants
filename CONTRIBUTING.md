# Contribuir a Dessin Belyi Studio

¡Gracias por tu interés en contribuir! Este proyecto combina matemática pura (categorías de Galois, *dessins d'enfants*, uniformización hiperbólica) con visualización interactiva 3D en escritorio y web.

## Reglas de arquitectura

1. **Desacoplamiento estricto:** el paquete `belyi_engine/` debe permanecer **100 % puro** (solo biblioteca estándar de Python, `numpy` y `scipy`). Nunca importes `PyQt6`, `vispy` ni `gui` dentro de `belyi_engine/`. Esto garantiza que el mismo motor funcione tanto en escritorio como en GitHub Pages vía Pyodide.
2. **Estabilidad OpenGL en Windows:** en `gui/viewport_3d.py`, renderiza todas las primitivas como mallas triangulares (`GL_TRIANGLES`) y evita `scene.visuals.Line` (`_GLLineVisual`).
3. **Compatibilidad WebAssembly (Pyodide):** evita sintaxis exclusiva de versiones experimentales de Python en `belyi_engine/` para mantener compatibilidad con Python 3.11–3.14 y Pyodide (Python 3.12).

## Cómo añadir un nuevo ejemplo (preset)

1. Crea una función constructora `_make_<nombre>() -> RibbonGraph` en `belyi_engine/presets.py`.
2. Agrégala a la lista devuelta por `get_presets()`.
3. Aparecerá automáticamente en:
   - El selector de la app de escritorio (`gui/main_window.py`).
   - El selector de la app web en GitHub Pages (`web/worker.js` + `web/app.js`).
4. Actualiza las aserciones en `tests/test_engine.py` y ejecuta las pruebas.

## Verificación antes de abrir un Pull Request

```bash
# 1. Suite completa de pruebas matemáticas y geométricas
python tests/test_engine.py

# 2. Auditoría AST de desacoplamiento de belyi_engine/
python -c "import ast, pathlib; bad=[(f.name,a.name) for f in pathlib.Path('belyi_engine').glob('*.py') for n in ast.walk(ast.parse(f.read_text(encoding='utf-8'))) if isinstance(n,ast.Import) for a in n.names if any(k in a.name.lower() for k in ('qt','vispy','gui'))]; assert not bad, bad; print('AST OK')"
```

## Recompilar el artículo formal LaTeX (opcional)

Si modificas `docs/dessin_belyi_studio_paper.tex`:

```bash
cd docs
pdflatex -interaction=nonstopmode dessin_belyi_studio_paper.tex
pdflatex -interaction=nonstopmode dessin_belyi_studio_paper.tex
pdflatex -interaction=nonstopmode dessin_belyi_studio_paper.tex
```
