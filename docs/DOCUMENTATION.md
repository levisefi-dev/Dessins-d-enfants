# Documentación Técnica y Matemática — Dessin Belyi Studio

Este documento complementa al artículo formal ([`dessin_belyi_studio_paper.pdf`](dessin_belyi_studio_paper.pdf)) con una referencia práctica en Markdown del marco teórico, la arquitectura de software desacoplada y la API de cada módulo de `belyi_engine/`, `gui/` y `web/`.

---

## 1. Marco Matemático

### 1.1 Categorías de Galois y *Dessins d'Enfants*

Sea $X_0 = \mathbb{P}^1(\mathbb{C}) \setminus \{0, 1, \infty\}$, cuyo grupo fundamental es el grupo libre $F_2 = \langle \gamma_0, \gamma_1 \rangle$. Por el formalismo de categorías de Galois de Grothendieck (SGA 1) y el Teorema de Existencia de Riemann, existe una equivalencia de categorías entre:

1. Cubrientes finitos no ramificados de $X_0$, $\mathbf{Cov}_{\mathrm{fin}}(X_0)$.
2. Conjuntos finitos con acción continua del grupo profinito $\widehat{F}_2$, $\mathbf{FinSet}_{\widehat{F}_2}$.
3. **Pares de Belyi** $(S, \beta)$, donde $S$ es una superficie de Riemann compacta y $\beta \colon S \to \mathbb{P}^1(\mathbb{C})$ es una función holomorfa no constante ramificada únicamente sobre $\{0, 1, \infty\}$.
4. **Dessins d'enfants** (grafos cinta bipartitos) $\mathcal{D} = \beta^{-1}([0, 1]) \subset S$, codificados combinatoriamente (hasta conjugación en $\Sigma_N$) por un par transitivo de permutaciones $(\sigma_0, \sigma_1) \in \Sigma_N^2$, con $\sigma_\infty = \sigma_1 \circ \sigma_0$.

Los invariantes combinatorios fundamentales calculados por el motor son:

- **Grado:** $N = |E(\mathcal{D})|$ (número de aristas).
- **Pasaporte:** las particiones de longitudes de ciclos de $\sigma_0$ (vértices blancos $\circ \in \beta^{-1}(0)$), $\sigma_1$ (vértices negros $\bullet \in \beta^{-1}(1)$) y $\sigma_\infty$ (caras $\times \in \beta^{-1}(\infty)$).
- **Fórmula de Riemann–Hurwitz / género:**
  $$2 - 2g = c(\sigma_0) + c(\sigma_1) + c(\sigma_\infty) - N.$$
- **Grupo de monodromía:** $\mathrm{Mon}(\mathcal{D}) = \langle \sigma_0, \sigma_1 \rangle \le \Sigma_N$.
- **Grupo de automorfismos:** $\mathrm{Aut}(\mathcal{D}) \cong Z_{\Sigma_N}(\mathrm{Mon}(\mathcal{D}))$; el *dessin* es **regular (de Galois)** si y solo si $|\mathrm{Aut}(\mathcal{D})| = N$.
- **Tipo triangular:** $(n, m, l) = (\operatorname{ord}(\sigma_0), \operatorname{ord}(\sigma_1), \operatorname{ord}(\sigma_\infty))$, cuya suma $\frac{1}{n} + \frac{1}{m} + \frac{1}{l}$ determina la geometría esférica ($>1$), euclídea ($=1$) o hiperbólica ($<1$) del recubrimiento universal.

### 1.2 Teselación Bipartita y Métrica Canónica

La preimagen $\mathcal{T}(\mathcal{D}) = \beta^{-1}(\mathbb{P}^1(\mathbb{R}))$ descompone $S$ en exactamente $2N$ triángulos: $N$ triángulos blancos $T_e^+ \cong \mathbb{H}^+$ y $N$ triángulos sombreados $T_e^- \cong \mathbb{H}^-$. Equipando cada triángulo con la métrica euclídea equilátera (o con la métrica hiperbólica exacta de $\Delta(n, m, l) \subset \mathbb{D}$), $\mathcal{T}(\mathcal{D})$ determina completamente la estructura compleja de $S$.

### 1.3 Estimación Numérica del Par de Belyi por Género

| Género | Estrategia numérica | Salida principal | Precisión típica |
| :---: | :--- | :--- | :---: |
| **$g = 0$** | Aplanamiento armónico discreto en $\mathbb{P}^1(\mathbb{C})$ (con carta $1/z$ para caras de valencia $1$) + Levenberg–Marquardt sobre $P(z) - R(z) = c^{-1} Q(z)$ | Función racional factorizada $\beta(z) = c \frac{P(z)}{Q(z)}$ | $10^{-16}\text{--}10^{-17}$ |
| **$g = 1$** | $1$-formas armónicas discretas (DEC) + reducción simpléctica entera de Frobenius–Darboux + media geométrica simpléctica + $E_4, E_6$ | Módulo reducido $\tau \in \mathbb{H}/\mathrm{PSL}(2,\mathbb{Z})$, $j(E)$, $y^2 = 4x^3 - g_2 x - g_3$ | $< 0.6\%$ en $j(E)$ ($0$ exacto en regulares) |
| **$g \ge 2$** | Uniformización hiperbólica $S \cong \mathbb{D}/K$ ($K \le \Gamma_{n,m,l} \le \mathrm{PSU}(1,1)$), colocación KMSV con radio de Hardy adaptativo + cocientes de Galois (Guillot, Prop. 3.15) + diagonalización isotípica por $A_{\max} \le \mathrm{Aut}(\mathcal{D})$ | Matriz de períodos $\Omega \in \mathbb{H}_g$, ecuación algebraica ($y^2 = P_{2g+2}(x)$ o cuártica plana $Q(X,Y,Z)=0$), mapa $\beta$, triángulos exactos en $\mathbb{D}$ | $\|\Omega - \Omega^\top\|_\infty \sim 10^{-11}\text{--}10^{-15}$ |

---

## 2. Arquitectura y Principio de Desacoplamiento

```text
  [ Capa Escritorio: gui/ (PyQt6 + VisPy) ] ──┐
                                              ├──► belyi_engine/models.py ──► belyi_engine/ (PURO)
  [ Capa Web: web/ (Pyodide + Three.js)   ] ──┘                                (solo NumPy + SciPy)
```

**Regla inviolable de arquitectura:** ningún archivo dentro de `belyi_engine/` puede importar `PyQt6`, `vispy`, `gui` ni librerías de interfaz. Esto se verifica automáticamente mediante una auditoría estática de AST en [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), y es lo que permite ejecutar `belyi_engine/` **sin modificar una sola línea** dentro del navegador con Pyodide.

---

## 3. Referencia de Módulos

### 3.1 Motor Matemático Puro (`belyi_engine/`)

#### `belyi_engine/__init__.py`
Exporta la API pública y la fachada principal:
- `analyze_dessin(graph: RibbonGraph, subdivision_level: int = 3) -> AnalysisResult`: ejecuta la tubería completa `combinatorics -> mesh -> belyi_solver -> surface_builder`. Para grafos de grado $N \ge 12$, ajusta automáticamente `eff_sub = min(subdivision_level, 2)` para mantener respuesta ágil.

#### `belyi_engine/models.py`
Define las 8 `@dataclass` inmutables de contrato:
- `Vertex2D(vid, x, y, color)` y `Edge2D(eid, white_id, black_id, curve_offset)`
- `RibbonGraph(vertices, edges, explicit_cyclic_white, explicit_cyclic_black, sigma_0_override, sigma_1_override, name)`
- `DessinInvariants`: grado, género, característica de Euler, ciclos `sigma_0/1/inf`, pasaportes, $|\mathrm{Mon}|$, $|\mathrm{Aut}|$, banderas `is_regular/uniform/clean/tree`, `triangle_type`, `geometry_type`.
- `SubdividedMesh`: triángulos, arreglo exacto de semi-aristas gemelas `twin`, sombreado `tri_is_shaded`, IDs de vértices base y cadenas `dessin_edge_chains`, `ray_zero_chains`, `ray_one_chains`.
- `BelyiEstimate`: resultado unificado para $g=0$ (`poly_num/den`, `mesh_z`), $g=1$ (`tau`, `j_invariant`, `g2`, `g3`, `mesh_uv`) y $g \ge 2$ (`period_matrix`, `hyperbolic_area`, `poincare_mesh`, `hyperelliptic_roots`, `hyperelliptic_belyi`).
- `Surface3DData`: geometría 3D (`vertices`, `faces`, `normals`, `face_is_shaded`, polilíneas 3D y puntos 3D de vértices/centros) lista para VisPy OpenGL o Three.js WebGL.
- `AnalysisResult(invariants, mesh, belyi, surface_3d)`.

#### `belyi_engine/combinatorics.py`
- `extract_permutations(graph)`: deduce $(\sigma_0, \sigma_1)$ por orden angular de tangentes de Bézier o respeta `explicit_cyclic_*` / `sigma_*_override`.
- `analyze_combinatorics(graph)`: valida conexidad (seleccionando la componente mayor si hay varias) y calcula todos los campos de `DessinInvariants`.
- `build_subdivided_triangulation(n, s0, s1, subdivision_level=3)`: construye el $\Delta$-complejo de $2N$ triángulos con pegado exacto por `twin` (robusto ante hojas y caras de valencia $1$) y subdivide $1$-a-$4$.

#### `belyi_engine/conformal.py`
- `build_edge_structures(mesh)`: extrae aristas topológicas y matriz coborde $d_0$.
- `tree_cotree_cocycles(...)`: descomposición árbol–coárbol de Eppstein $(T, T^*, G)$.
- `symplectic_reduction_int(W_float)`: algoritmo exacto de Frobenius–Darboux sobre $\mathbb{Z}$.
- `compute_harmonic_basis_and_periods(mesh, genus)`: proyección armónica discreta y matriz de períodos $\Omega \in \mathbb{H}_g$.
- `integrate_torus_coordinates(mesh, harm_data)` y `conformal_sphere_flatten_genus0(mesh, inf_vid)`.

#### `belyi_engine/uniformization.py`
- `_hyperbolic_triangle(n, m, l)`: construye $\Delta(n, m, l) \subset \mathbb{D}$ y las rotaciones elípticas exactas $\delta_0, \delta_1, \delta_\infty \in \mathrm{PSU}(1,1)$.
- `_recenter_domain(gammas, local_verts)`: recentrado iterativo al circuncentro hiperbólico minimax.
- `_compute_automorphisms_and_quotients(N, s0, s1)`: enumera $\mathrm{Aut}(\mathcal{D})$, extrae cocientes intermedios de género $0$ y $1$ (Guillot, Prop. 3.15) y un subgrupo abeliano maximal $A_{\max}$.
- `_extract_hyperelliptic_xy(...)` y `_fit_and_normalize_hyperelliptic_general(...)`: extracción universal de $(x(w), y(w))$, $y^2 = P_{2g+2}(x)$ y $\beta(x)$ para **todo género hiperelíptico $g \ge 2$**.
- `_fit_canonical_g3(F, Fw, Fb, Ff)`: recuperación de cuárticas planas trinomiales ($X^4 + Y^4 + Z^4 = 0$, $X^3Y + XZ^3 + Y^3Z = 0$) y su mapa racional homogéneo $\beta([X:Y:Z])$.
- `uniformize_hyperbolic_belyi(inv)`: orquesta toda la colocación KMSV con radio de Hardy adaptativo y retorna `UniformizationResult` (incluyendo `poincare_triangles`).

#### `belyi_engine/belyi_solver.py`
- `solve_genus0_belyi`, `solve_genus1_belyi`, `solve_higher_genus_belyi` y el despachador `estimate_belyi_pair(inv, mesh)`.

#### `belyi_engine/surface_builder.py`
- `_build_sphere_g0` ($\mathbb{S}^2$), `_build_torus_g1` ($\mathbb{T}^2$).
- `LinearChainGenusGSurface(g)`, `_get_smoothed_hyperelliptic_quadrant(g)`, `_mobius_circle_to_unit`, `_build_conformal_hyperelliptic_genus_g(inv, est)`: cadenas lineales hiperelípticas $100\%$ conformes por reflexión de Schwarz para todo $g \ge 2$ concíclico.
- `SmoothGenusGSurface(g)`, `_combinatorial_canonical_4g_tutte(mesh, genus)`, `_build_higher_genus_surface(mesh, genus)`: superficie implícita *log-sum-exp* $F_g(\mathbf{p}) = 0$, canonicación combinatoria con subdivisión dinámica y acortamiento geodésico en anillo, único Tutte en $P_{4g}^{\mathrm{can}}$, *Marching Triangles* y mapa $\Phi_g$ sin costuras (con respaldo MVC para grafos con hojas no simpliciales).

#### `belyi_engine/presets.py`
Expone `get_presets()` con **16 ejemplos clásicos** cubriendo $g = 0$ (7 ejemplos), $g = 1$ (4 ejemplos), $g = 2$ (1 ejemplo), $g = 3$ (3 ejemplos: Klein, Fermat $K_{4,4}$, triple dona hiperelíptica $y^2 = x^8 - 1$) y $g = 4$ (cuádruple dona hiperelíptica $y^2 = x^{10} - 1$).

---

### 3.2 Capa de Escritorio (`gui/`)

- `gui/main_window.py`: ventana principal PyQt6 con `QSplitter` de 3 paneles y ejecución asíncrona en `BelyiWorker(QThread)`.
- `gui/graph_editor.py`: editor interactivo `QGraphicsView` + diálogo modal `PermutationDialog`.
- `gui/viewport_3d.py`: visor VisPy OpenGL **100 % `GL_TRIANGLES`** (tubos cilíndricos, esferas UV y octaedros, inmune al fallo `_GLLineVisual` en Windows).
- `gui/info_panel.py`: inspector matemático formateado en 4 secciones.

---

### 3.3 Capa Web para GitHub Pages (`web/`)

- `web/index.html` y `web/styles.css`: estudio interactivo oscuro responsivo de 3 paneles con conmutador `Vista 𝔻 (Poincaré)` y enlace directo al paper PDF.
- `web/worker.js`: Web Worker dedicado que carga Pyodide (`v0.27.5`), instala `numpy` y `scipy` en WebAssembly, monta los 8 archivos de `belyi_engine/` en `/home/pyodide/belyi_engine/` (autodetectando `./belyi_engine/` en GitHub Pages o `../belyi_engine/` en servidor local) y expone los comandos `init` y `analyze`.
- `web/app.js`: editor 2D HTML5 Canvas, visor WebGL 3D en **Three.js** (malla de caras no indexada con colores nítidos $\mathbb{H}^\pm$, tubos cilíndricos 3D vectorizados, instancias de esferas/octaedros, exportación PNG) y renderizador exacto del **disco de Poincaré $\mathbb{D}$** trazando arcos geodésicos ortogonales a $|z| = 1$.

---

## 4. Validación y Pruebas

Ejecuta la batería completa de pruebas (16 presets $g = 0\dots 4$ + 2 casos no regulares/con hojas de $g = 2$):

```bash
python tests/test_engine.py
```

Todas las pruebas verifican:
- Finitud y normalidad unitaria ($\|\mathbf{n}_i\| = 1$) y $> 98\%$ de orientación exterior en todas las mallas 3D.
- Residuos $< 10^{-12}$ en $g = 0$; $j(E) = 0, 1728$ y separación de la órbita $C_\pm$ sobre $\mathbb{Q}(\sqrt{2})$ en $g = 1$.
- Simetría de Riemann $\Omega = \Omega^\top$, $\operatorname{Im}\Omega \succ 0$ y recuperación exacta de las ecuaciones $y^2 = x^6 - 1$, $y^2 = x^5 - 1$, $y^2 = x^8 - 1$, $y^2 = x^{10} - 1$, $X^3Y + XZ^3 + Y^3Z = 0$ (con $\beta = -X^2Y/Z^3$) y $X^4 + Y^4 + Z^4 = 0$ (con $\beta = -Z^4/Y^4$).
