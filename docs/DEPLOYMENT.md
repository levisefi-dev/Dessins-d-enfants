# Guía de Publicación en GitHub y Deploy en GitHub Pages

Esta guía explica cómo subir **Dessin Belyi Studio** a un repositorio de GitHub y activar su **versión web interactiva en GitHub Pages** (ejecutando `belyi_engine/` en el navegador mediante Pyodide WebAssembly + Three.js, sin necesitar ningún servidor backend).

---

## 1. Probar la versión web localmente antes de subir

Desde la raíz del proyecto (`dessin_belyi_studio/`):

```bash
python -m http.server 8000
```

Luego abre en tu navegador:

```text
http://localhost:8000/web/
```

> **Nota:** `web/worker.js` detecta automáticamente `../belyi_engine/` cuando se sirve desde la raíz local, y `./belyi_engine/` cuando está desplegado en GitHub Pages. La primera carga descarga NumPy y SciPy en WebAssembly (~15–20 s una sola vez; luego queda en caché del navegador).

---

## 2. Crear el repositorio en GitHub y subir el proyecto

1. El repositorio destino en GitHub es [`levisefi-dev/Dessins-d-enfants`](https://github.com/levisefi-dev/Dessins-d-enfants).
2. Desde una terminal (PowerShell o Git Bash) en la carpeta `dessin_belyi_studio`:

```bash
git init
git add .
git commit -m "Initial release: Dessin Belyi Studio (desktop + GitHub Pages web studio + formal paper)"
git branch -M main
git remote add origin https://github.com/levisefi-dev/Dessins-d-enfants.git
git push -u origin main
```

---

## 3. Activar el Deploy automático en GitHub Pages

El archivo [`.github/workflows/deploy-pages.yml`](../.github/workflows/deploy-pages.yml) ya está configurado para construir y publicar automáticamente el sitio cada vez que hagas `push` a `main`.

Solo necesitas habilitar GitHub Pages **una vez**:

1. En tu repositorio de GitHub, ve a **Settings** → **Pages** (en la barra lateral izquierda).
2. En **Build and deployment** → **Source**, selecciona **`GitHub Actions`** (no *Deploy from a branch*).
3. Ve a la pestaña **Actions**, selecciona el workflow **Deploy Dessin Belyi Studio to GitHub Pages** y pulsa **Run workflow** (o haz cualquier `push` a `main`).
4. Al terminar (~30 segundos), tu aplicación estará en vivo en:

```text
https://levisefi-dev.github.io/Dessins-d-enfants/
```

Y el artículo formal PDF estará accesible directamente en:

```text
https://levisefi-dev.github.io/Dessins-d-enfants/docs/dessin_belyi_studio_paper.pdf
```

---

## 4. Qué hace exactamente el workflow de deploy

El workflow `.github/workflows/deploy-pages.yml` ensambla una carpeta limpia `_site/` con:

```text
_site/
├── index.html                          # Desde web/
├── styles.css
├── app.js
├── worker.js
├── belyi_engine/*.py                   # Motor matemático puro copiado automáticamente (cero duplicación en git)
├── docs/
│   ├── dessin_belyi_studio_paper.pdf   # Artículo formal de 20 páginas
│   └── figuras/*.png                   # Galería 3D
└── .nojekyll                           # Evita que Jekyll ignore archivos/carpetas
```

Además, [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) ejecuta automáticamente en cada `push` y *Pull Request*:
- La suite completa `python tests/test_engine.py` (16 presets $g = 0\dots 4$ + 2 casos $g = 2$).
- La auditoría AST verificando que `belyi_engine/` mantiene $0$ dependencias de GUI.

---

## 5. Solución de problemas frecuentes

- **La página en GitHub Pages muestra 404 tras el primer push:** asegúrate de haber cambiado **Settings → Pages → Source** a **GitHub Actions** y re-ejecuta el workflow en la pestaña **Actions**.
- **Error de CORS al abrir `web/index.html` con doble clic (`file://`):** los navegadores bloquean `Web Workers` y `fetch()` sobre el protocolo `file://`. Usa siempre `python -m http.server 8000` en local o la URL `https://` de GitHub Pages.
- **Tarda unos segundos en iniciar la primera vez:** Pyodide descarga los paquetes compilados de NumPy y SciPy para WebAssembly desde jsDelivr CDN; las cargas siguientes son casi instantáneas gracias a la caché HTTP del navegador.
