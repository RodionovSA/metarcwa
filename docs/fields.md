# Fields inside the stack

`run(prepared, fields=True)` (`Solver.run(fields=True)`) returns a `FieldSolution`;
`FieldObservables(field_solution)` evaluates E and H anywhere from it. This document
describes what is stored, how the amplitudes are obtained, and how fields are evaluated
in each kind of element. Code: `solver/fields.py` (numerics), `observables/fields.py`
(API), `FieldSolution` / `StackSweep` in `solver/base.py`.

## What is stored

Every element of the stack (`prepared.ops`: incidence, layers, transmission) has its
S-matrix referenced to the shared vacuum background. Between elements `k` and `k + 1`
there is therefore a zero-thickness vacuum *gap* `k` (`k = 0..L` for `L` layers). The
field in gap `k` is fixed by its forward and backward vacuum amplitudes
`a_plus[k]`, `a_minus[k]`, each `[*B, 2Nh, 2]`.

`FieldSolution` holds:

| Attribute | Meaning |
|-----------|---------|
| `modal` | the `ModalSolution` (`S11`, `S21`, prepared stack, PML scattered data) |
| `a_plus`, `a_minus` | gap amplitudes, one tensor per gap |
| `excitation` | incident amplitudes in the incidence-medium mode basis (zero under the scattered formulation) |
| `reflected`, `transmitted` | outgoing amplitudes in the half-spaces |

The last axis is the excitation: column 0 a unit s-polarized incident wave, column 1 a unit
p-polarized one (the s/p basis of `polarization.py`, shared with `Observables`). Any
`(a_s, a_p)` is a linear combination. The amplitudes are a few vectors per gap; together
with the prepared stack they are everything needed to evaluate any field later. Nothing
depends on the evaluation point.

## Gap amplitudes

`_compose(prepared, keep=True)` keeps, while it star-composes the stack, the prefixes
`P_k = E_0 ⋆ … ⋆ E_k` (only `S21`, `S22`, `e_R`) and the elements `E_k` (only `S11`, `S12`,
`e_L`). With `c_inc` the incident amplitudes:

```
a_plus[k]  = P_k.c c_inc + P_k.d a_minus[k] + e_R(P_k)
a_minus[k] = E_{k+1}.a a_plus[k] + E_{k+1}.b a_minus[k+1] + e_L(E_{k+1})
```

with nothing incoming from the right of the last element. Eliminating `a_minus[k]` gives

```
a_plus[k] = (I − P_k.d E_{k+1}.a)^{-1} (P_k.c c_inc + e_R(P_k) + P_k.d (E_{k+1}.b a_minus[k+1] + e_L(E_{k+1})))
```

swept from the transmission side to the incidence side (`gap_amplitudes`). This is not
autograd backpropagation: `a_minus[k]` is light reflected by everything to the right of
gap `k`, which a single left-to-right sweep cannot know. Only vectors travel backward, one
`2Nh` solve per gap, and no transmission block is inverted. Propagating a transfer matrix
forward from `c_inc` instead would be unstable for evanescent harmonics.

## Inside an element

The tangential field `psi = (Sx, Sy, Ux, Uy)` on the two faces of element `k` is the
vacuum field of gaps `k − 1` and `k`, `psi = [W0 (a+ + a−); V0 (a+ − a−)]`.

**Eigenmode elements** (homogeneous layers, `modesolver="eig"`, half-spaces).
`Phi^{-1} (s, u) = ((W^{-1} s + V^{-1} u)/2, (W^{-1} s − V^{-1} u)/2)` with
`Phi = [[W, W], [V, −V]]`. The forward amplitude `b+` is read on the left face and the backward
amplitude `b−` on the right face (`modal_coefficients`), so

```
psi(z) = [W (b+ X+ + b− X−); V (b+ X+ − b− X−)],   X+ = e^{lam k0 z},  X− = e^{−lam k0 (z − d)}
```

has every exponential bounded by 1. The result is exact for any thickness.
`LayerOperator.transfer` (`Phi D Phi^{-1}`) is not used because it grows exponentially in
thick evanescent layers. In the half-spaces both amplitudes are referenced to the interface,
and a wave that is absent (no incident wave below, nothing coming back up from the
transmission side) is dropped, not multiplied by zero.

**Matrix-exponential layers** (`modesolver="matexp"`). There is no eigenbasis, so the layer
is treated as the sub-stack of its `n` identical gap-medium slices (the same `n` as
`TransferOperator.smatrix`). The slice S-matrix is rebuilt once (one `expm`). The incoming
gap-medium amplitudes are taken from the faces, and `gap_amplitudes` over the prefixes
`S^{⋆j}` gives the fields on all slice boundaries (`transfer_slices`). Inside slice `j`,
`psi(z) = expm(A k0 δ) psi(j h)` with `δ = z − j h ≤ h`, bounded by the slicing exponent
budget (`transfer_field`). There is one `expm` per distinct offset `δ`, so a `z` grid aligned
with the slices needs only a few. Any `z` is allowed.

**Normal components** (`longitudinal`, `docs/rcwa_core.md` Eqs. 33–34):

```
Sz = j [[eps]]^{-1} (Ky Ux − Kx Uy),     Uz = j (Ky Sx − Kx Sy)
```

with the stretched `K̃` under a PML. For a patterned layer `[[eps]]` is rebuilt from the
model (`LayerSolver.eps_grid`, the grid the operators were built from) and its LU is cached.
Under the scattered formulation it is `op.source.eps_conv`. The LU is factorized after the
batch dims are added: `torch.linalg.lu_solve` returns wrong results for LU factors that were
reshaped afterwards (column-major strides).

## Evaluation and caching

`FieldObservables.fourier(z, components, which)` groups the absolute depths by element
(`interfaces`: `z = 0` at the top of the first layer, cumulative thicknesses below; a depth
on an interface belongs to the element below it). The `z`-independent data of each element
is computed on first use and cached: `b±`, slice-boundary fields, the `[[eps]]` LU and the
source terms. All depths of an element are then evaluated in one batched call. The result is
`[*B, Nz, C, Nh, 2]`.

Real space is always the pattern grid `(Config.ny, Config.nx)` of the model; nothing is
interpolated (that belongs to visualization). Pixel `(j, i)` is at
`r = (i/nx) a1 + (j/ny) a2`, the pattern-grid convention. Cuts and points are given by grid
indices; `z` can be any depth.

| Method | Projection | Shape |
|--------|------------|-------|
| `field_xy(z)` | `ifft2` | `[*B, Nz, C, ny, nx, 2]` |
| `field_xz(j, z)`, `field_yz(i, z)` | grid row `j` / column `i`, direct sum over harmonics | `[*B, Nz, C, nx \| ny, 2]` |
| `field_points(i, j, z)` | pixel `(j[p], i[p])` at depth `z[p]` | `[*B, Np, C, 2]` |

`bloch=False` omits the Bloch factor of the specular harmonic.
`excitation=(a_s, a_p)` contracts the last axis. `components` accepts names or the groups
`"all"`, `"E"`, `"H"`, `"tangential"`. `Ez` is computed only when it is requested.

### `reconstruct="continuous"`

With a TVF factorization the solver's in-plane relation is

```
D = [[eps]] E − ([[eps]] − [[1/eps]]^{-1}) [[N N^H]] E,   [[N N^H]] = [[Axx, −Axy], [−Ayx, Ayy]]
```

(`compute_A` / `compute_Qfact`). The normal component of `E` jumps at a material edge, so
the truncated Fourier sum of `Ex`, `Ey` rings there (`reconstruct="fourier"`, the default).
`"continuous"` takes the harmonics of the two parts that are continuous across edges,

```
E_T = E − [[N N^H]] E,     D_N = [[1/eps]]^{-1} [[N N^H]] E
```

(`continuous_parts`), sums those, and sets `E(r) = E_T(r) + D_N(r) / eps(r)` pixelwise. The
operators keep the TVF tangent field they were built from (`tvf_fields`); the projector and
the `[[1/eps]]` LU are cached per layer. Only `Ex`, `Ey` in factorized layers change; `Ez`
(tangential to vertical walls), `H`, and every other element are the Fourier sums. Under the
scattered formulation the split is applied to the total field (`D_N` of the scattered part
alone jumps). The background is split in the frame of its own in-plane wavevector, where it
is the single `(0, 0)` harmonic, and put back with its exact phase, so the reconstruction
adds no plane-wave truncation error for any tilt (its grid harmonics would ring from the
phase jump at the cell boundary along a PML axis: about 1% of the incident amplitude in the
whole layer at `m = 40`). Without tilt along a PML axis this equals splitting the total
harmonics. What remains is the solver's own: the TVF part of the source uses the grid
harmonics of `exp(j k∥·r)` (`layer_source`). `field_xy`, the cuts, `field_points`, `intensity` and
`absorption_map` accept it.

Derived quantities, normalized to the incident flux (a unit-amplitude wave):

- `poynting_z(z)`: cell-averaged z-flux through each plane (Parseval). Below the stack this
  is `T`; above a lossless stack it is `1 − R`.
- `intensity(z)`: `|E|²` on the grid.
- `absorption_map(z)`: `(k0/2) Im(eps) |E|²` on the pattern grid (units 1/length). Its `z`
  integral, cell-averaged, is the absorbed fraction.

**Absorbed fraction of a layer: use the flux difference.** `poynting_z(z_top) −
poynting_z(z_bottom)` equals the absorption of the truncated system at any `Nh`, because it
uses only the tangential fields. The `z` integral of `absorption_map` agrees with it only
when the operator is the Laurent `[[eps]]`: the cell average of `Im(eps) |E|²` is then
`E^H [[Im eps]] E`, the term in the truncated Poynting theorem. With a factorization (TVF)
the solver's operator is not `[[eps]]`. The map multiplies `Im(eps)` by the truncated
Fourier series of `E`, and the normal component of `E` jumps where `Im(eps)` jumps, so it
rings (Gibbs) at the edges. Example: a lossy 1D ridge (`eps = 4 + 0.5j`, fill 0.5), TVF,
p-polarization. The volume integral is 10% / 5% / 2.6% above the flux difference at
`m = 5 / 10 / 20`. Under the Laurent rule they agree to 1e-6. s-polarization (`E` parallel to
the edges) is barely affected.

The same applies to `E` maps inside patterned layers under a factorization. The tangential
`E` and `H`, and `D_n`, are continuous and converge; the Fourier sum of the normal component
of `E` near material edges converges as `O(1/Nh)`. `reconstruct="continuous"` (below) removes
this: on the same ridge the volume integral matches the flux difference to 0.3% / 0.005% /
0.002% at `m = 5 / 10 / 20`, and the jump of `eps Ex` across the edge drops from 55% to 2%.

Everything is differentiable: nothing is detached, so gradients flow to any input that
requires grad (thickness, pattern, permittivity parameters).

## PML scattered-field formulation

The amplitudes are those of the scattered field (`c_inc = 0`; the `AffineS` sources are
carried by the sweep). Inside a patterned layer the scattered field also has the part driven
by the source `f(z) = f_fwd e^{mu z̃} + f_bwd e^{−mu (z̃ − d̃)}` (`docs/PML.md`):

- eigenmode layers: with `(g+, g−) = Phi^{-1} f`, the particular solution with nothing
  incoming, `c+ = ∫_0^z̃ e^{lam (z̃−t)} g+(t) dt`, `c− = −∫_z̃^d̃ e^{lam (t−z̃)} g−(t) dt`,
  in closed form with `exp_integral` (`modal_particular`);
- matrix-exponential layers: affine slices (`_affine_slice`), slice `j` emitting the forward
  terms times `e^{mu k0 j h}` and the backward ones times `e^{mu k0 (n−1−j) h}`. Inside a
  slice the augmented `expm([[A, f], [0, Γ]] k0 δ)` adds the driven part.

`Sz` of the scattered field subtracts the source:
`Sz = [[eps]]^{-1} (j (Ky Ux − Kx Uy) − [[Δε]] E_inc,z)`, where `[[Δε]] E_inc,z = g E_inc,z` and
`g` holds the harmonics of `Δε exp(j k∥·r)` (`SourceTerms.g`).

`which="total"` (default) adds the background field (`BackgroundField.waves`, a plane wave
per layer), `"scattered"` / `"background"` return one part. In real space the background is
evaluated exactly. In `fourier` it is represented by the grid harmonics of `exp(j k∥·r)`,
which is exact when the incident wave has no tilt along a PML axis. At normal incidence, or
with a tilt along the periodic axis only, the total field equals the one of
`pml_formulation="total"` to round-off.

## Validation (`tests/fields/`)

- Gap amplitudes: tangential continuity at every face (through `op.transfer` for thin
  layers), flux conservation, outgoing amplitudes = Jones matrices of `Observables`.
- Eigenmode interior: 1D TMM (incl. frustrated TIR through a thick evanescent gap),
  continuity between elements, batched `z` = single `z`.
- Normal components: `∇·E = 0` in homogeneous regions, `∇·H = 0` everywhere, continuity of
  `[[eps]] Ez` and `Hz`.
- Matrix exponential: agrees with eig (periodic and PML) and does not depend on the slice
  count; aligned grids reuse offsets.
- Scattered formulation: total = total formulation, faces = `Observables.scattered_coefficients`,
  the source ODE `dpsi/dz̃ = A psi + f` holds inside the ridge, continuity under tilt along the
  PML axis.
- Continuous reconstruction: absorption integral = flux difference in a lossy TVF ridge,
  `eps Ex` continuous across the edge, equal to `"fourier"` without a factorization, eig =
  matexp, scattered = total formulation; under tilt along a PML axis it agrees with
  `"fourier"` away from the edges (2e-3 at `m = 40`, 8e-3 with the background's grid
  harmonics); cuts and points = rows / pixels of `field_xy`.
- Derived: flux = `T` / `1 − R`; absorption integrates to `1 − R − T`; autograd gradients of
  `|E(r0)|²` with respect to width and thickness match finite differences (eig and matexp).
