# Visualization

## Overview

The solver and `FieldObservables` live on the pattern grid of the model: $n_x \times n_y$ pixels of the unit cell spanned by $\mathbf a_1$, $\mathbf a_2$ ([Fields inside the stack](fields.md), "Implementation"). The visualization module `metarcwa.viz` shows the structure and the fields on planes given in Cartesian coordinates: any window, any lattice (oblique included), several cells at once. This document states how a Cartesian point is mapped onto the grid data, how the fields are evaluated at it, and what changes under a lateral PML.

Two kinds of data are plotted. *Grid data* (material ids, permittivity, PML mask) is piecewise constant on the pixels and is sampled at the nearest pixel. *Fields* are truncated Fourier series and are summed exactly at the plotted points, without interpolation.

---

## Points and pixels

Pixel $(j, i)$ of the grid sits at

$$
\begin{align}
\mathbf r_{ji} = \frac{i}{n_x}\,\mathbf a_1 + \frac{j}{n_y}\,\mathbf a_2, \qquad 0 \le i < n_x, \quad 0 \le j < n_y,
\end{align}
$$

the convention of the FFT (`convolution_matrix`), of metashapes rasterization and of `FieldObservables`. A Cartesian point $\mathbf r = (x, y)$ has fractional coordinates

$$
\begin{align}
\mathbf r = f_1\,\mathbf a_1 + f_2\,\mathbf a_2, \qquad
f_1 = \frac{a_{2y}\,x - a_{2x}\,y}{a_{1x}a_{2y} - a_{2x}a_{1y}}, \qquad
f_2 = \frac{a_{1x}\,y - a_{1y}\,x}{a_{1x}a_{2y} - a_{2x}a_{1y}},
\end{align}
$$

and its nearest pixel, folded into the cell, is

$$
\begin{align}
i = \lfloor f_1 n_x + \tfrac12 \rfloor \bmod n_x, \qquad j = \lfloor f_2 n_y + \tfrac12 \rfloor \bmod n_y.
\end{align}
$$

Eq. (3) is the rule metashapes' `UnitCell(cartesian=True)` uses to show an oblique cell in a rectangular window: every point of the window is folded back through fractional coordinates, so a window larger than the cell shows the periodic tiling. The pixel cells of Eq. (3) cover $f_1 \in [-\tfrac{1}{2n_x}, 1 - \tfrac{1}{2n_x})$, $f_2 \in [-\tfrac{1}{2n_y}, 1 - \tfrac{1}{2n_y})$: this parallelogram is "the cell" below, and its bounding box is the default window.

The depth $z$ (absolute, $z = 0$ at the top of the first layer, increasing towards the transmission side) selects the stack element through the interfaces $z_0 = 0 < z_1 < \dots < z_L$: element $0$ (incidence) for $z < z_0$, layer $k$ for $z_k \le z < z_{k+1}$, element $L + 1$ (transmission) for $z \ge z_L$. Grid data is then the value of that element's plane at pixel $(j, i)$. Patterned layers show the material with `pattern > 0.5` as the solid medium; the permittivity is the blend $\varepsilon_\text{solid}\,p + \varepsilon_\text{void}(1 - p)$ the solver uses (`LayerSolver.eps_grid`).

---

## Fields at a point

`FieldObservables.fourier` gives the harmonics $c_h(z)$ of each component, $h = (m_h, n_h)$, without the Bloch factor. With $\mathbf k_\parallel = (k_x, k_y)$ the $k_0$-normalized in-plane wavevector of the specular harmonic, the field at a point is

$$
\begin{align}
F(\mathbf r, z) = e^{j k_0 \mathbf k_\parallel \cdot \mathbf r} \sum_h c_h(z)\, e^{2\pi j (m_h f_1 + n_h f_2)},
\end{align}
$$

the exact value of the truncated series, equal to `field_xy` at the pixels of Eq. (1). A shift by a lattice vector $\mathbf a$ multiplies it by $e^{j k_0 \mathbf k_\parallel \cdot \mathbf a}$, so a window over several cells shows the Bloch phase.

With `reconstruct="continuous"` the in-plane $\mathbf E$ of TVF-factorized layers is rebuilt from Eq. (12) of [Fields inside the stack](fields.md):

$$
\begin{align}
\mathbf E_\parallel(\mathbf r, z) = \mathbf E_T(\mathbf r, z) + \frac{\mathbf D_N(\mathbf r, z)}{\varepsilon_{ji}},
\end{align}
$$

$\mathbf E_T$ and $\mathbf D_N$ by Eq. (4) from the harmonics of `continuous_fourier`, $1/\varepsilon_{ji}$ the pixel average $\langle\varepsilon^{-1}\rangle$ at the pixel of Eq. (3), regularized by `Config.grazing_eps_reg` as in the solver. Both series are continuous, so Eq. (5) is exact everywhere up to the pixel shape of $\varepsilon$; at the pixels it equals `field_xy(reconstruct="continuous")`.

---

## Lateral PML

Under a PML the cell is an isolated supercell along the PML axes, not a period ([PML](PML.md)): points outside it along a PML axis (Eq. (3) before the fold) are not tiled but left empty (`nan`), for grid data and fields alike; a periodic axis still tiles. The PML pixels are those with nonzero depth into the absorber (`PMLSpec.physical_mask`); plots shade them. Along a PML axis $\mathbf k_\parallel$ has no component, so under the scattered-field formulation with the incident wave tilted along that axis the background $\mathbf E_\text{inc}\,e^{j\mathbf k_\text{inc}\cdot\mathbf r}$ is not periodic over the cell, and its grid series rings at the cell edges (up to half its amplitude). Eq. (4) is therefore applied to the scattered harmonics only, and the background of each layer is added as the exact plane wave, as `field_xy` does. With `reconstruct="continuous"` the split of Eq. (11) of [Fields inside the stack](fields.md) holds for the total field, so the background is split as well, in the frame of its own wavevector, where it is the single harmonic $(0, 0)$.

---

## Validation

`tests/viz/`, `float64`:

| Check | Setup | Result |
|---|---|---|
| Eq. (4) at the pixels vs `field_xy` | 1D ridge; hexagonal lattice, disk, $\theta = 0.3$, $\varphi = 0.5$ | round-off |
| Eq. (5) at the pixels vs `field_xy(reconstruct="continuous")` | hexagonal lattice, TVF | round-off |
| Bloch phase, shift by $\mathbf a_1 - 2\mathbf a_2$ | hexagonal lattice | round-off |
| PML, `which` = total / scattered / background | ridge, PML along $x$; normal incidence, tilt along $x$ (PML) and $y$ | round-off at every pixel, cell edges included; `nan` outside the cell |
| plotted arrays vs `material_xz`, `eps_xy`, `field_xz` | rectangular, at pixel positions | exact |

---

## Implementation

`src/metarcwa/viz/`, needs the optional extra `viz` (matplotlib); `metarcwa` itself does not import it.

`_sampling.py`: `fractional` (Eq. (2)), `pixel_index` (Eq. (3), plus the inside-the-cell flag), `sample_planes` (nearest-pixel values of per-element planes `[L+2, *E, ny, nx]`), `plane_points` (points of a plane and the default window), `field_series` (Eqs. (4)–(5), chunked over points; `[*B, Nz, C, *P, 2]`). `structure.py` holds the structure plots and the shared plotting helpers, `fields.py` the field plots. The structure comes from `StackView` (`model/view.py`: material ids by `Medium` identity, permittivity planes `eps_planes`) or, for a field solution, from its `model_spec`.

All plots are functions that take `ax=None` (current axes) and return `ax`; overlays are calls on the same axes with the same window.

| Function | Shows | Source |
|---|---|---|
| `plot_structure(view, plane, ...)` | material ids, legend | `StackView` |
| `plot_eps(source, plane, wavelength, part)` | `real`, `imag`, `abs`, `n`, `k` of $\varepsilon$ | `StackView` (with `wavelength`) or `FieldObservables` |
| `plot_field(fo, plane, component, part, ...)` | `real`, `imag`, `abs`, `phase`, `intensity` of a component, or `abs` / `intensity` of `"E"`, `"H"` | `FieldObservables` |
| `plot_line(fo, x, y, z, component, part, ...)` | the same quantities along a line: one of `x`, `y`, `z` an array, the others scalars | `FieldObservables` |
| `plot_outline(source, plane, ...)` | contours of material boundaries | `StackView` or `FieldObservables` (thresholded $\varepsilon$) |

Common arguments: `plane` (`"xy"` at `z`, `"xz"` at `y`, `"yz"` at `x`), the in-plane axes as 1-D coordinate arrays (default: the cell's bounding box and the stack with a quarter of its thickness on each side, `n` points per axis), `batch` (index into the batch axes, right-aligned; size-1 axes take 0: `[*G, N_wl]` for a `StackView`, `[*G, N_wl, N_θ, N_φ]` for a field solution, with $G$ the geometry batch of the patterns), `pml` (shading), `interfaces` (dashed lines at $z_k$). `plot_field` also takes `which`, `reconstruct` and `excitation` (`"s"`, `"p"` or $(a_s, a_p)$). In `xz` / `yz` planes $z$ increases downwards, the incidence side on top.

```python
from metarcwa import StackView
from metarcwa.viz import plot_eps, plot_field, plot_outline, plot_structure

view = StackView(model.stack, nx=256, ny=256)
plot_structure(view, "xz", y=0.0)
plot_eps(view, "xy", z=0.1, wavelength=1.0, part="n")

fo = FieldObservables(Solver(model, config).run(fields=True))
ax = plot_field(fo, "xz", "E", "intensity", excitation="p", x=torch.linspace(-1, 2, 400))
plot_outline(fo, "xz", x=torch.linspace(-1, 2, 400), ax=ax)
```

Data stays on the model's device (GPU included) until it is handed to matplotlib, detached and on the CPU. Patterns returned by a `shape_fn` on another device are moved to the lattice's.
