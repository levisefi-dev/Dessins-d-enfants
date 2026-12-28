# Dessin Belyi Studio

> **Categorías de Galois, pares de Belyi $(S, \beta)$ y teselaciones bipartitas $\mathcal{T}(\mathcal{D})$ sobre superficies suaves de género $g$ — en escritorio (PyQt6 + VisPy OpenGL) y directamente en el navegador mediante GitHub Pages (Pyodide WebAssembly + Three.js).**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Live Demo — GitHub Pages](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages%20(Pyodide%20%2B%20Three.js)-1f8a5b?logo=githubpages&logoColor=white)](https://levisefi-dev.github.io/Dessins-d-enfants/)
[![License: MIT](https://img.shields.io/badge/License-MIT-f5c542.svg)](LICENSE)
[![Paper PDF](https://img.shields.io/badge/Documentación%20Formal-Paper%20PDF%20(20%20págs.)-2b6cb0)](docs/dessin_belyi_studio_paper.pdf)

> **Demo interactiva en vivo (sin instalar nada):** **[https://levisefi-dev.github.io/Dessins-d-enfants/](https://levisefi-dev.github.io/Dessins-d-enfants/)**

<p align="center">
  <img src="docs/figuras/fig_app_gui.png" alt="Interfaz de Dessin Belyi Studio" width="92%" />
</p>

**Dessin Belyi Studio** permite dibujar grafos bipartitos (*dessins d'enfants*) en un editor 2D o introducir directamente pares de permutaciones $(\sigma_0, \sigma_1) \in \Sigma_N^2$, calcular sus invariantes en la categoría de Galois $\mathbf{FinSet}_{\widehat{F}_2}$, estimar numéricamente su par de Belyi $(S, \beta)$ (ecuaciones algebraicas, invariantes $j(E)$, matrices de períodos de Riemann $\Omega \in \mathbb{H}_g$, cocientes de Galois) y visualizar la teselación bipartita $\mathcal{T}(\mathcal{D}) = \beta^{-1}(\mathbb{P}^1(\mathbb{R}))$ sobre superficies suaves 3D de género $g = 0, 1, 2, 3, 4, \dots$ así como en el **disco de Poincaré $\mathbb{D}$** (en la versión web).

---

## Galería 3D ($g = 0, 1, 2, 3, 4$)

<table>
  <tr>
    <td align="center"><img src="docs/figuras/fig_g0_jnorm.png" width="210" /><br/><sub><b>g = 0:</b> $j_{\mathrm{norm}}$ ($\Sigma_3$)</sub></td>
    <td align="center"><img src="docs/figuras/fig_g1_k33.png" width="210" /><br/><sub><b>g = 1:</b> $K_{3,3}$ ($\Gamma_{3,3,3}$, $j=0$)</sub></td>
    <td align="center"><img src="docs/figuras/fig_g2_double.png" width="210" /><br/><sub><b>g = 2:</b> $y^2 = x^6 - 1$, $\beta = x^6$</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/figuras/fig_g3_klein.png" width="210" /><br/><sub><b>g = 3:</b> Cuártica de Klein ($X^3Y+XZ^3+Y^3Z=0$)</sub></td>
    <td align="center"><img src="docs/figuras/fig_g3_fermat.png" width="210" /><br/><sub><b>g = 3:</b> Cuártica de Fermat $K_{4,4}$ ($X^4+Y^4+Z^4=0$)</sub></td>
    <td align="center"><img src="docs/figuras/fig_g3_hyp_x8.png" width="210" /><br/><sub><b>g = 3:</b> Triple dona conforme ($y^2 = x^8 - 1$)</sub></td>
  </tr>
  <tr>
    <td align="center" colspan="3"><img src="docs/figuras/fig_g4_hyp_x10.png" width="320" /><br/><sub><b>g = 4:</b> Cuádruple dona hiperelíptica conforme ($y^2 = x^{10} - 1$, $\beta = x^{10}$)</sub></td>
  </tr>
</table>

---

## Dos modos de uso (cero código duplicado)

Gracias al **desacoplamiento estricto** del motor matemático puro [`belyi_engine/`](belyi_engine/) (solo Python + NumPy + SciPy, **cero** importaciones de Qt/VisPy), el **mismo motor exacto** alimenta dos interfaces:

| Modo | Tecnología | Cómo ejecutar / desplegar |
| :--- | :--- | :--- |
| **Web (GitHub Pages)** | **Pyodide (Python + NumPy + SciPy en WebAssembly)** + **Three.js WebGL** + **Canvas 2D (Editor + Disco $\mathbb{D}$)** | Deploy automático con [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) o local con `python -m http.server 8000` → `http://localhost:8000/web/` |
| **Escritorio (Desktop)** | **PyQt6** + **VisPy OpenGL** (arquitectura 100 % `GL_TRIANGLES`, tubos cilíndricos y esferas 3D) | `pip install -r requirements.txt` → `python main.py` |

> Consulta la guía paso a paso para subir a GitHub y activar GitHub Pages en **[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)**.

---

## Arquitectura del repositorio

```text
dessin_belyi_studio/
├── belyi_engine/                  # Motor matemático PURO (NumPy + SciPy; 0 imports de GUI)
│   ├── __init__.py                # Fachada principal: analyze_dessin(graph, subdivision_level)
│   ├── models.py                  # 8 dataclasses puras de contrato (RibbonGraph -> AnalysisResult)
│   ├── combinatorics.py           # (σ₀, σ₁, σ∞), género g, |Mon|, |Aut|, Γ_{n,m,l}, Δ-complejo T(D)
│   ├── conformal.py               # Cálculo exterior discreto (DEC), Eppstein, reducción simpléctica Z, Ω
│   ├── uniformization.py          # Uniformización hiperbólica KMSV (D/K en PSU(1,1)), Guillot Prop. 3.15
│   ├── belyi_solver.py            # Estimadores numéricos por género (g=0 LM, g=1 j(τ), g>=2 KMSV)
│   ├── surface_builder.py         # Superficies suaves 3D (S², T², cadena hiperelíptica conforme, trébol M_g)
│   └── presets.py                 # Galería de 16 ejemplos clásicos (géneros g = 0, 1, 2, 3, 4)
├── gui/                           # Aplicación de escritorio (PyQt6 + VisPy OpenGL)
│   ├── main_window.py             # Ventana principal + BelyiWorker(QThread)
│   ├── graph_editor.py            # Editor interactivo 2D + diálogo directo de ciclos (σ₀, σ₁)
│   ├── viewport_3d.py             # Visor OpenGL 100 % GL_TRIANGLES + captura PNG 24-bit
│   └── info_panel.py              # Inspector matemático de 4 secciones
├── web/                           # Versión estática para GitHub Pages (sin servidor backend)
│   ├── index.html                 # Interfaz web completa de 3 paneles + modal (σ₀, σ₁)
│   ├── styles.css                 # Tema oscuro científico responsivo
│   ├── worker.js                  # Web Worker con Pyodide montando belyi_engine/ en WebAssembly
│   └── app.js                     # Editor 2D Canvas + Three.js WebGL + Vista Disco de Poincaré 𝔻
├── docs/                          # Documentación formal y artículo científico
│   ├── DOCUMENTATION.md           # Documentación técnica y matemática completa en Markdown
│   ├── DEPLOYMENT.md              # Guía paso a paso para GitHub y deploy en GitHub Pages
│   ├── dessin_belyi_studio_paper.tex  # Artículo formal en LaTeX (20 páginas)
│   ├── dessin_belyi_studio_paper.pdf  # Versión compilada lista para lectura
│   └── figuras/                   # Capturas OpenGL de alta resolución (g = 0..4)
├── tests/
│   └── test_engine.py             # Suite automatizada (16 presets g=0..4 + 2 casos g=2 KMSV)
├── .github/workflows/
│   ├── ci.yml                     # CI automático: pruebas + auditoría AST de desacoplamiento
│   └── deploy-pages.yml           # Deploy automático de web/ + belyi_engine/ + PDF a GitHub Pages
├── main.py                        # Punto de entrada de escritorio
├── requirements.txt               # Dependencias de escritorio (numpy, scipy, PyQt6, vispy)
├── CONTRIBUTING.md                # Guía para contribuciones y extensión
└── LICENSE                        # Licencia MIT
```

---

## Métodos matemáticos implementados

1. **Categorías de Galois ($\mathbf{FinSet}_{\widehat{F}_2}$):** extracción exacta de $(\sigma_0, \sigma_1, \sigma_\infty = \sigma_1 \circ \sigma_0)$, género $2 - 2g = c(\sigma_0) + c(\sigma_1) + c(\sigma_\infty) - N$, cálculo de $|\mathrm{Mon}(\mathcal{D})|$ y centralizador $|\mathrm{Aut}(\mathcal{D})| = |Z_{\Sigma_N}(\mathrm{Mon})|$, detección de regularidad/uniformidad/limpieza y construcción del $\Delta$-complejo equilátero $\mathcal{T}_k(\mathcal{D})$ mediante semi-aristas gemelas `twin`.
2. **Género $g = 0$ ($\mathbb{S}^2$):** aplanamiento armónico conforme en $\mathbb{P}^1(\mathbb{C})$ (con carta auxiliar $1/z$ para caras de grado $1$) + optimización Levenberg–Marquardt sobre $P(z) - R(z) = c^{-1} Q(z)$ (residuos $\sim 10^{-16}$, separación de árboles quirales sobre $\mathbb{Q}(i)$).
3. **Género $g = 1$ ($\mathbb{T}^2$):** $1$-formas armónicas discretas sobre $\mathcal{T}_k(\mathcal{D})$, reducción simpléctica entera de Frobenius–Darboux, módulo reducido $\tau \in \mathbb{H}/\mathrm{PSL}(2, \mathbb{Z})$, series de Eisenstein $E_4, E_6$, invariante modular $j(E)$ (recupera $j = 0$, $j = 1728$ y distingue la órbita de Galois $C_\pm$ sobre $\mathbb{Q}(\sqrt{2})$).
4. **Género $g \ge 2$ — Teorema de Uniformización ($S \cong \mathbb{D}/K$ en $\mathrm{PSU}(1,1)$) + método KMSV + cocientes de Guillot:**
   - Dominio fundamental hiperbólico minimax $\mathcal{F}_K \subset \mathbb{D}$ y generadores fuchsianos $h_s \in K$.
   - Colocación automorfa ponderada por Petersson $(1 - |w|^2)$ con **radio de Hardy adaptativo** y control automático de brecha espectral.
   - **Cocientes intermedios de Galois (Guillot, Prop. 3.15)** y **diagonalización isotípica simultánea** de un subgrupo abeliano maximal $A_{\max} \le \mathrm{Aut}(\mathcal{D})$ sobre $H^0(S, \Omega^1_S)$.
   - Matriz de períodos analítica $\Omega \in \mathbb{H}_g$ ($\|\Omega - \Omega^\top\|_\infty \sim 10^{-11}\text{--}10^{-15}$).
   - **Recuperación algebraica universal:**
     - Curvas hiperelípticas en **cualquier género $g \ge 2$** por proyección de la curva racional normal en $\mathbb{P}^{g-1}(\mathbb{C})$ + QR–Vandermonde ($y^2 = x^6 - 1$, $y^2 = x^8 - 1$, $y^2 = x^{10} - 1$ con $\beta = x^{2g+2}$).
     - Cuárticas planas no hiperelípticas ($g = 3$) con recuperación de ecuación y mapa homogéneo $\beta([X:Y:Z])$: **Klein** ($X^3Y + XZ^3 + Y^3Z = 0$, $\beta = -X^2Y/Z^3$) y **Fermat $K_{4,4}$** ($X^4 + Y^4 + Z^4 = 0$, $\beta = -Z^4/Y^4$).
5. **Superficies suaves 3D:**
   - **Hiperelípticas concíclicas ($g \ge 2$):** cadena lineal $C^\infty$ `LinearChainGenusGSurface(g)` + mapa armónico cotangente de $4$ cuadrantes con reflexión de Schwarz $u \mapsto 1/\bar{u}$ ($100\%$ conforme, sin cortes).
   - **No hiperelípticas ($g \ge 3$):** canonicación combinatoria directa sobre la triangulación + $3$ barridos de **acortamiento geodésico en anillo** + único embebido armónico de Tutte en $P_{4g}^{\mathrm{can}}$ + *Marching Triangles* + difeomorfismo de toro perforado cizallado sobre $F_g(\mathbf{p}) = 0$.

---

## Instalación rápida y pruebas

### Opción A — Versión Web (local o GitHub Pages)

```bash
# Desde la raíz del repositorio (sin instalar PyQt6 ni VisPy):
python -m http.server 8000
# Abrir en el navegador: http://localhost:8000/web/
```

### Opción B — Aplicación de escritorio (PyQt6 + VisPy OpenGL)

```bash
pip install -r requirements.txt
python main.py
```

### Ejecutar la suite de pruebas y auditoría de desacoplamiento

```bash
python tests/test_engine.py
```

---

## Documentación completa

- **[`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md)**: referencia matemática y de arquitectura módulo por módulo (`belyi_engine/`, `gui/`, `web/`).
- **[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)**: guía paso a paso para crear el repositorio en GitHub y publicar el deploy interactivo en GitHub Pages.
- **[`docs/dessin_belyi_studio_paper.pdf`](docs/dessin_belyi_studio_paper.pdf)**: artículo formal de 20 páginas en estilo paper científico (fuente en [`docs/dessin_belyi_studio_paper.tex`](docs/dessin_belyi_studio_paper.tex)).
- **[`CONTRIBUTING.md`](CONTRIBUTING.md)**: reglas de arquitectura, pruebas y cómo añadir nuevos *dessins*.

---

## Referencias principales

- G. V. Belyi, *On Galois extensions of a maximal cyclotomic field*, Izv. Akad. Nauk SSSR **43** (1979), 267–276.
- A. Grothendieck, *Revêtements Étales et Groupe Fondamental (SGA 1)*, Springer LNM 224 (1971); *Esquisse d'un Programme* (1984).
- T. Szamuely, *Galois Groups and Fundamental Groups*, Cambridge University Press (2009).
- E. Girondo & G. González-Diez, *Introduction to Compact Riemann Surfaces and Dessins d'Enfants*, Cambridge University Press (2012).
- M. Klug, M. Musty, S. Schiavone & J. Voight, *Numerical calculation of three-point branched covers of the projective line*, LMS J. Comput. Math. **17** (2014), 379–430.
- P. Guillot, *An elementary approach to dessins d'enfants and the Grothendieck–Teichmüller group*, Enseign. Math. **60** (2014), `arXiv:1309.1968v2`.
