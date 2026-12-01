# Visualization module — plan

Goal: plot structure (`StackView`), fields (`FieldObservables`) and their overlay at
**real coordinates** on any lattice (incl. oblique), in a new `metarcwa.viz` package.
Core (`model/`, `solver/`, `observables/`) stays on the pattern grid; everything
off-grid lives in `viz`.

## Decisions

- Library: matplotlib only, optional extra `viz`; imported only inside `metarcwa.viz`.
- Sample positions are fixed by the data: pixel `(j, i)` at `r = (i/nx) a1 + (j/ny) a2`
  (metashapes, FFT, `FieldObservables`). The display window is free (real `x, y, z`).
- Oblique lattices as in metashapes `UnitCell(cartesian=True)`: display points →
  `to_fractional` → `mod 1` → sample. Windows larger than a cell tile periodically;
  under a PML the window is not tiled (isolated supercell).
- Structure (material ids, PML mask): nearest-neighbour sampling. ε: nearest too
  (a blend across an edge is not a physical value).
- Fields: exact evaluation of the truncated Fourier series at the points,
  `sum_h c_h exp(j k0 (kx_h x + ky_h y))` (includes the Bloch phase), from
  `FieldObservables.fourier`. `reconstruct="continuous"`: `E = E_T + D_N / eps`,
  `E_T`, `D_N` from the new `FieldObservables.continuous_fourier`, `eps` sampled
  nearest-neighbour.
- Functions, not classes; each takes `ax=None`, returns `ax`; overlay = calls on one `ax`.

## Stages (test + commit each)

1. **`FieldObservables.continuous_fourier(z, which)`** → `(E_T, D_N)` harmonics,
   `[*B, Nz, 2, Nh, 2]` each; `D_N = 0` outside TVF layers. Tests: synthesized on the
   grid equals `field_xy(reconstruct="continuous")`; equals `fourier` without TVF.
   Docs: `docs/fields.md`.
2. **`viz/_sampling.py`**: plane point sets (`xy` at `z`, `xz` at `y`, `yz` at `x`),
   fractional fold, nearest sampling of grid tensors, Fourier-series evaluation of
   fields (+ continuous mode), PML window clip. Tests: at grid pixels equals
   `field_xy` / `material_xy`; periodicity incl. Bloch phase; oblique lattice.
3. **Structure plots** (`viz/structure.py`): `plot_structure` (material ids + legend),
   `plot_eps` (part re/im/abs/n), PML shading, interface lines. ε planes from a spec,
   so `fo.modal.prepared.model_spec` can be used as well as a `StackView`.
   Tests: Agg backend smoke + plotted arrays.
4. **Field plots + overlay** (`viz/fields.py`): `plot_field` (component, part
   re/abs/phase/intensity, `which`, `reconstruct`, `excitation`, `batch`),
   `plot_outline` (material-boundary contours). Tests as in 3.
5. **Docs + example**: `docs/visualization.md`, `examples/visualization.ipynb`,
   CLAUDE.md tables.
