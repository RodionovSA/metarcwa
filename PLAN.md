# Field solver — implementation plan

**Status:** phases 0–7 implemented (branch `fieldsolver`); see `docs/fields.md`.

Goal: `run(prepared, fields=True)` returns a `FieldSolution` that holds enough
per-element data to evaluate the full E/H field (all six components) anywhere in
the stack, for both modesolvers and for the PML scattered-field formulation.
Real-space fields are evaluated on demand by `FieldObservables`.

## What is stored (and what is not)

The compact, storable result is **mode amplitudes per vacuum gap**, not grids.

- The stack is composed as `S_0 ⋆ S_1 ⋆ … ⋆ S_{L+1}`, every element referenced to
  the shared vacuum background, so between consecutive elements there is a
  zero-thickness vacuum "gap" `k` (after element `k`, `k = 0..L`).
- `FieldSolution` stores, per gap, forward/backward vacuum amplitudes
  `a_plus[k]`, `a_minus[k]`, shape `[*B, 2Nh, 2]` (columns: unit s, p incidence,
  same convention as `ModalSolution.e_L/e_R`), plus reflected/transmitted
  amplitudes in the half-spaces. Any `(a_s, a_p)` excitation is a linear combination.
- Size: `(L+1) · 2 · 2Nh · 2` complex numbers per batch entry — negligible
  next to the operators. `torch.save` of the amplitudes + the `PreparedStack`
  is everything needed to rebuild any field later.
- Grids `[*B, Nz, 6, Ny, Nx, 2]` are never stored by the solver; they are produced by
  `FieldObservables` for the `z` samples and components that are asked for.

## Algorithm

### 1. Gap amplitudes: one forward sweep, one backward vector sweep

Forward (already done in `run()`): prefix `P_k = S_0 ⋆ … ⋆ S_k`. Keep
`P_k.c`, `P_k.d` (and `e_R` of the affine prefix), and the element's own
`S_{k+1}.a`, `S_{k+1}.b` (and `e_L`). The full blocks are dropped as today.

Backward, from the transmission side (`a_minus` = 0 beyond element `L+1`):

```
a_minus[k] = S_{k+1}.a a_plus[k] + S_{k+1}.b a_minus[k+1] + e_L^{(k+1)}
a_plus[k]  = P_k.c c_inc + P_k.d a_minus[k] + e_R^{P_k}
⇒ a_plus[k] = (I − P_k.d S_{k+1}.a)^{-1} (P_k.c c_inc + e_R^{P_k}
                                          + P_k.d (S_{k+1}.b a_minus[k+1] + e_L^{(k+1)}))
```

One dense `2Nh` solve with 2 right-hand-side columns per gap. Stable: no
`S21^{-1}` (unlike a naive back-propagation), and only prefixes are kept (no suffix sweep).
`c_inc` = tangential E of the unit s/p specular waves in the incidence medium
basis (same `sp_vectors` basis as `Observables`); under the scattered formulation
`c_inc = 0` (the scattered field has no incoming wave).

Under `matexp`, `S_{k+1}` comes from the sliced `matrix_exp`, which is expensive, so
`run(fields=True)` keeps the element S-matrices it has already built. They are never rebuilt.

### 2. Interior of an element, `psi(z) = (Sx, Sy, Ux, Uy)` at local depth `z`

Vacuum field at the two faces: `psi_L = Phi0 (a_plus[k-1], a_minus[k-1])`,
`psi_R = Phi0 (a_plus[k], a_minus[k])`, `Phi0 = [[W0, W0], [V0, −V0]]`.

- **`ModalOperator`** (homogeneous + `eig`): layer amplitudes
  `b+ = [Phi^{-1} psi_L]_+` (referenced to the left face),
  `b− = [Phi^{-1} psi_R]_−` (referenced to the right face), then
  `psi(z) = Phi (b+ e^{lam k0 z}, b− e^{−lam k0 (z−d)})`. Both exponentials are ≤ 1. This is
  exact and stable for any thickness. It reuses `source.phi_lu` when present.
  `LayerOperator.transfer` (`Phi D Phi^{-1}`) is **not** used, because it is unstable for thick layers.
- **`TransferOperator`** (`matexp`): no eigenbasis, so the layer is treated as a sub-stack of
  `n` identical gap-medium slices (the same `n` as `smatrix`). The same
  step-1 routine is applied to `[S_in, S_slice × n, S_out]`. This gives gap-medium
  amplitudes at every slice boundary. Inside a slice,
  `psi(z) = expm(A k0 δ) psi(z_j)` with `δ ≤ h`, which is bounded by the exponent budget.
  Cost: `n` star products (prefixes, not `O(log n)` squaring) per layer, and only
  for layers whose fields are requested.

### 3. Longitudinal components

`Uz = j (K̃y Sx − K̃x Sy)` (in a uniform medium, as in `BackgroundField.waves`),
`Sz = j [[eps]]^{-1} (K̃y Ux − K̃x Uy)` (+ source term under scattered, see 5).
`[[eps]]` is needed for patterned layers. It is recomputed from
`prepared.model_spec` in the field pass rather than stored on every operator, by
factoring the eps-grid build out of `LayerSolver._patterned` so both paths share
it (regularization included). Under the scattered formulation
`op.source.eps_conv` already exists and is reused.

### 4. Evaluation over many `z` (cut planes, volumes)

Everything expensive is `z`-independent and is cached per element the first time that
element is requested (in `FieldObservables`):

- the gap amplitudes (from `run(fields=True)`);
- eig/homogeneous layers: `b+`, `b−` (one `Phi` solve each);
- patterned layers: LU of `[[eps]]` for `Ez`;
- matexp layers: slice-boundary amplitudes (sub-stack sweep).

The `z`-dependent part is vectorized:

- **eig/homogeneous**: `z` is a tensor `[Nz]`; the phases `exp(lam k0 z)` form
  `[Nz, 2Nh]` and the product with `Phi` is one batched matmul over all `z`.
- **matexp**: `z = z_j + δ` (slice boundary + offset). Each distinct
  `expm(A k0 δ)` is computed once and applied to every slice. A uniform `z` grid aligned
  with the slices needs only a few of them. Any `z` is allowed; an unaligned grid
  costs one `expm` per distinct `δ`.

Absolute `z` is grouped by element (half-spaces included: incident + reflected,
transmitted), and each group is evaluated in one batch.

### 5. Real space

Harmonic coefficients → coordinates, choosing the projection by geometry:

- **xy plane(s)**: `ifft2` on an `(Ny, Nx)` grid (default `Config.nx/ny`, any size
  ≥ harmonic span).
- **xz / yz cuts and arbitrary points**: direct contraction with the phase matrix
  `exp(j(kx x + ky y))`, `[Npts, Nh]`, with no full grid. The result is `[Nz, Nx]` directly.
- **volumes**: loop over `z` chunks (bounded memory).

Optional Bloch factor `exp(j(kx0 x + ky0 y))`. `H = j sqrt(eps0/mu0) U` is returned
as `U` (normalized), as in `Observables.scattered_field`. A component selector
(`"E"`, `"H"`, `"Ez"`, …) skips work that is not needed (e.g. the `[[eps]]^{-1}`
solve without `Ez`).

### 6. PML scattered formulation

- Prefixes/elements are `AffineS`, so step 1 already carries `e_L`/`e_R`.
- Modal layers add the particular solution
  `Phi (g+ ∫_0^z e^{lam(z−t)} e^{±mu t} dt, −g− ∫_z^d …)`, in closed form with the
  stable `phi1`/`exp_integral` from `scattered.py`.
- Matexp layers use the affine slice from `_affine_slice` with the per-slice phase
  shift (the same rule as `transfer_affine`'s `join`), and the augmented `expm` inside a slice.
- `Sz` gains the `−[[eps]]^{-1} F_z` term (sign to be verified against the `fs` term of
  `layer_source`). Here `[[eps]]` is `op.source.eps_conv`, so no recompute is needed.
- Total field = `background.waves(i)` evaluated at `z` + scattered. Both
  can be returned (`which="total" | "scattered" | "background"`).

## API sketch

```python
sol = solver.run(fields=True)            # FieldSolution (superset of ModalSolution)
fo  = FieldObservables(sol)
fo.R, fo.T, fo.jones(...)                # everything from Observables still works

# core: harmonic coefficients, all z at once (absolute z, any shape)
fo.fourier(z, components="all")              # [*B, Nz, C, Nh, 2]

# real-space wrappers (all accept components=, excitation=, bloch=)
fo.field_xy(z, grid=(ny, nx))                # [*B, Nz, C, Ny, Nx, 2]   ifft2
fo.field_xz(y=y0, z=z, x=nx)                 # [*B, Nz, C, Nx, 2]       direct sum
fo.field_yz(x=x0, z=z, y=ny)                 # [*B, Nz, C, Ny, 2]
fo.field_points(x, y, z)                     # [*B, Npts, C, 2]

# excitation=None → s/p columns kept; (a_s, a_p) → contracted, last axis dropped
fo.poynting_z(z)                             # [*B, Nz, 2]   flux through z planes
fo.intensity(...), fo.absorption_map(...)    # replace the current stubs
```

`FieldSolution` (replacing the stub in `solver/base.py`):
`modal: ModalSolution`, `a_plus: tuple`, `a_minus: tuple`, `excitation: Tensor`
(`c_inc`, `[*B, 2Nh, 2]`), plus the per-element S-matrices `run` already built
(reused for the matexp sub-stack, no re-`expm`). Per-layer interior data
(section 4) are computed lazily in `FieldObservables` and cached per element, not in `run`.

Gradients: everything is differentiable by default. Nothing is detached, so any
input that requires grad (thickness, pattern, eps parameters) propagates to the
fields. Visualization without a graph is left to the caller (`torch.no_grad()`).

## Phases (stop for validation after each)

0. **`run` refactor, no behaviour change.** `run(prepared, fields=False)`;
   with `fields=True`, keep per-element S blocks + prefix `c/d` (and affine `e`).
   Test: `S11/S21` bitwise-identical with/without, `eig` / `matexp` / PML.
1. **Gap amplitudes + `FieldSolution` (no PML).** Backward sweep, excitation
   vector, half-space amplitudes. Tests: reflected/transmitted amplitudes equal
   `S11 c_inc`/`S21 c_inc`; z-flux constant at every gap for lossless stacks;
   uniform layer vs analytic TMM amplitudes.
2. **Interior, `ModalOperator`, vectorized over `z`.** Transverse `psi` for a
   `z` tensor, absolute-`z` grouping by element, per-element cache (`b±`).
   Tests: TMM field profile inside slab/multilayer; continuity of `psi` across
   every interface (patterned `eig`); thick evanescent layer stays finite;
   batched `z` equals per-`z` evaluation.
3. **Longitudinal components + `FieldObservables` real space.** Shared eps-grid
   helper (recompute `[[eps]]`, cached LU), `Ez`/`Hz`, component selector,
   `fourier()`, `field_xy` (`ifft2`), `field_xz`/`field_yz`/`field_points`
   (direct phase-matrix sum), Bloch phase, `excitation` contraction.
   Tests: `Ez` of a homogeneous layer vs TMM; `D_z = eps Ez` continuity at
   interfaces; `field_xz` equals the corresponding row of `field_xy`;
   1D grating vs a reference profile (fmmax if available).
4. **Interior, `TransferOperator`.** Sub-stack sweep over the cached element
   S-matrix slices, slice-boundary amplitudes, intra-slice `expm` deduplicated
   by offset `δ`. Tests: `matexp` vs `eig` fields agree on 1D/2D gratings; result
   independent of `matexp_slices`; aligned and unaligned `z` grids agree.
5. **PML scattered formulation.** Affine sweep, particular solutions,
   background addition. Tests: scattered field at faces equals
   `Observables.scattered_field`; total(scattered) = total-formulation field at
   normal incidence; zero structure → scattered field is zero.
6. **Derived observables + docs.** `poynting_z`, `intensity`, `absorption_map`
   (`Im eps |E|²`), energy balance `1 − R − T = ∫ absorption`; autograd check
   (gradient of `|E(r0)|²` w.r.t. thickness and a pattern parameter vs finite
   difference); `docs/fields.md`, `examples/fields.ipynb`, CLAUDE.md update.

7. **Grid-only real space + continuous reconstruction.** All real-space output on the
   model's pattern grid; cuts/points by grid index (interpolation is left to a future
   visualization module). Operators keep the TVF tangent field; optional
   `reconstruct="continuous"` sets `E = E_T + D_N / eps` from the factorization's continuous
   parts. Tests: absorption integral = flux difference in a lossy TVF ridge; `eps Ex`
   continuous at the edge; no-factorization = Fourier; eig = matexp; scattered = total.

## Decisions

1. **Prefix storage**: kept inside `run(fields=True)` (prefix `c/d`, affine `e`,
   element S-matrices). No separate `solve_fields` pass.
2. **`[[eps]]` for `Ez`**: recomputed from `model_spec` via a shared eps-grid helper.
   Operators are unchanged (scattered formulation reuses `op.source.eps_conv`).
3. **Matexp interior sampling**: any `z` (slice boundary + intra-slice `expm`,
   deduplicated by offset).
4. **Gradients**: differentiable by default; whatever requires grad propagates.
   Nothing is detached.
5. **Real space on the model grid only** (phase 7): no custom grids or off-grid points in the
   core; interpolation goes to the visualization module.
