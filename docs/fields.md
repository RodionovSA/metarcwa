# Fields inside the stack

## Overview

The composition of [S-matrix algebra](smatrix.md) keeps only the blocks $S_{11}$, $S_{21}$ of the whole stack, which is enough for reflection and transmission but not for the field inside it. This document derives what else has to be kept and how the field is evaluated at any depth $z$: the mode amplitudes between the elements of the stack (a backward sweep over the composition), the field inside each kind of element, the normal components, a reconstruction that removes the Gibbs ringing of $\mathbf E$ at material edges, and the energy observables built on them.

Every element (incidence half-space, layers, transmission half-space) has its S-matrix referenced to the vacuum background ("Layer embedded in vacuum" in [S-matrix algebra](smatrix.md)). Between two consecutive elements there is therefore a zero-thickness vacuum *gap*, and the field in it is fixed by two vectors of vacuum amplitudes $c^\pm$. These vectors, together with the prepared layer operators, are all that is needed to evaluate any field afterwards.

---

## Gap amplitudes

Number the elements $0$ (incidence) to $L + 1$ (transmission), and the gaps $k = 0, \dots, L$, gap $k$ lying between elements $k$ and $k + 1$. With the convention of [S-matrix algebra](smatrix.md) and the affine form of [PML](PML.md) (sources $e = 0$ outside the scattered-field formulation), element $k$ relates the amplitudes of the gaps on its two sides:

$$
\begin{align}
\begin{pmatrix} c_{k-1}^- \\ c_k^+ \end{pmatrix} = S^{(k)} \begin{pmatrix} c_{k-1}^+ \\ c_k^- \end{pmatrix} + \begin{pmatrix} e_L^{(k)} \\ e_R^{(k)} \end{pmatrix},
\end{align}
$$

where $c_{-1}^+ = c_\text{inc}$ is the incident wave and $c_{L+1}^- = 0$ (nothing comes back from the transmission side). The prefix $P^{(k)} = S^{(0)} \star \cdots \star S^{(k)}$ maps $(c_\text{inc}, c_k^-)$ to $(c_{-1}^-, c_k^+)$, so at gap $k$:

$$
\begin{align}
c_k^+ &= P_{21}^{(k)} c_\text{inc} + P_{22}^{(k)} c_k^- + e_R(P^{(k)}), \\
c_k^- &= S_{11}^{(k+1)} c_k^+ + S_{12}^{(k+1)} c_{k+1}^- + e_L^{(k+1)}.
\end{align}
$$

Eliminating $c_k^-$:

$$
\begin{align}
c_k^+ = \bigl(I - P_{22}^{(k)} S_{11}^{(k+1)}\bigr)^{-1} \Bigl[ P_{21}^{(k)} c_\text{inc} + e_R(P^{(k)}) + P_{22}^{(k)} \bigl( S_{12}^{(k+1)} c_{k+1}^- + e_L^{(k+1)} \bigr) \Bigr].
\end{align}
$$

Eqs. (4) and (3) are swept from $k = L$ down to $k = 0$. The backward direction is forced by the physics: $c_k^-$ is the light returned by everything to the right of gap $k$, which the left-to-right composition does not know yet. The sweep is not autograd backpropagation; only vectors travel back, one $2N_h$ solve per gap. The matrix inverted in Eq. (4) is the Fabry–Pérot denominator of the star product $P^{(k)} \star S^{(k+1)}$ that the composition evaluates anyway, and all blocks are $O(1)$, so the sweep has the stability of the S-matrix itself. No transmission block is inverted; propagating a transfer matrix forward from $c_\text{inc}$ instead would overflow for evanescent harmonics.

The tangential field in gap $k$ is

$$
\begin{align}
\psi_k = \Phi_0 \begin{pmatrix} c_k^+ \\ c_k^- \end{pmatrix}, \qquad \Phi_0 = \begin{pmatrix} W_0 & W_0 \\ V_0 & -V_0 \end{pmatrix},
\end{align}
$$

and $\psi_{k-1}$, $\psi_k$ are the fields on the left and right faces of element $k$.

---

## Field inside an element

### Eigenmode elements

For a layer with modes $(\Lambda^{1/2}, W, V)$ and thickness $d$ (homogeneous layers, patterned layers under `modesolver="eig"`), Eq. (6) of [Eigenvalue problem](eigenproblem.md) references both amplitudes to $z = 0$; the backward factor $e^{-\Lambda^{1/2} k_0 z}$ then grows across a thick evanescent layer. Referencing the backward amplitude to the right face instead,

$$
\begin{align}
\psi(z) = \Phi \begin{pmatrix} e^{\Lambda^{1/2} k_0 z} & 0 \\ 0 & e^{-\Lambda^{1/2} k_0 (z - d)} \end{pmatrix} \begin{pmatrix} b^+ \\ b^- \end{pmatrix}, \qquad 0 \le z \le d,
\end{align}
$$

each amplitude is read on the face it is referenced to:

$$
\begin{align}
b^+ = \bigl[\Phi^{-1}\psi_{k-1}\bigr]^+, \qquad b^- = \bigl[\Phi^{-1}\psi_k\bigr]^-,
\end{align}
$$

with $\Phi^{-1}(s, u) = \tfrac12\bigl(W^{-1}s + V^{-1}u,\; W^{-1}s - V^{-1}u\bigr)$. With the branch convention $\mathrm{Re}\,\lambda \le 0$ ([S-matrix algebra](smatrix.md)) both exponentials in Eq. (6) are bounded by $1$ on $[0, d]$, so the field is exact for any thickness; the layer transfer matrix $\Phi\,e^{\pm\Lambda^{1/2}k_0 z}\,\Phi^{-1}$ is never formed. In the half-spaces both amplitudes are referenced to the interface, and an absent wave (no incident wave on the transmission side, none under the scattered formulation) is dropped rather than multiplied by zero.

### Matrix-exponential layers

A `modesolver="matexp"` layer has no eigenbasis. It is the sub-stack of its $n$ identical slices of thickness $h = d/n$, each with the S-matrix $S_h$ referenced to the gap medium $\Phi_g$ ([Matrix exponential](matrixexp.md), same $n$). The incoming gap-medium amplitudes are read on the faces, $a_0^+ = [\Phi_g^{-1}\psi_{k-1}]^+$ and $a_n^- = [\Phi_g^{-1}\psi_k]^-$, and Eq. (4) over the prefixes $S_h^{\star j}$, with $a_0^+$ in place of $c_\text{inc}$ and $a_n^-$ in place of zero, gives the amplitudes $a_j^\pm$ on every slice boundary. Inside slice $j$:

$$
\begin{align}
\psi(jh + \delta) = e^{A k_0 \delta}\, \Phi_g \begin{pmatrix} a_j^+ \\ a_j^- \end{pmatrix}, \qquad 0 \le \delta < h,
\end{align}
$$

with $A = \bigl(\begin{smallmatrix} 0 & P \\ Q & 0 \end{smallmatrix}\bigr)$. The exponent stays within the slicing budget of [Matrix exponential](matrixexp.md). One matrix exponential is needed per distinct offset $\delta$, so a $z$ grid aligned with the slices costs only a few.

### Normal components

$[S_z]$ and $[U_z]$ follow from the tangential field (Eqs. (33)–(34) of [RCWA Core](rcwa_core.md)):

$$
\begin{align}
[S_z] = j[[\varepsilon]]^{-1}\bigl(\tilde K_y[U_x] - \tilde K_x[U_y]\bigr), \qquad [U_z] = j\bigl(\tilde K_y[S_x] - \tilde K_x[S_y]\bigr),
\end{align}
$$

with the stretched $\tilde K$ under a PML ([PML](PML.md)). $[[\varepsilon]]$ is the Laurent matrix of the grid the layer operators were built from: $E_z$ is tangential to the vertical walls, so no factorization applies to it.

---

## Continuous reconstruction

The harmonics $[S_x]$, $[S_y]$ converge quickly under a factorization, but their Fourier sum in real space does not: the component of $\mathbf E$ normal to a material edge jumps there, and its truncated series rings with an $O(1/N_h)$ error near the edge. The pair that is continuous everywhere is $(E_t, D_N)$ of [Factorization rules](factorization.md). With the normal $\mathbf N = (-T_y^*, T_x^*)$ of Eq. (4) there, the solver's relation (Eq. (13) there) is

$$
\begin{align}
\begin{pmatrix} [D_x] \\ [D_y] \end{pmatrix} = \bigl([[\varepsilon]] - \Delta\,\mathcal N\bigr) \begin{pmatrix} [S_x] \\ [S_y] \end{pmatrix}, \qquad
\mathcal N = [[\mathbf N^* \mathbf N^\mathsf{T}]] = \begin{pmatrix} [[|T_y|^2]] & -[[T_x^*T_y]] \\ -[[T_xT_y^*]] & [[|T_x|^2]] \end{pmatrix},
\end{align}
$$

$\mathcal N$ being the Fourier form of the projection onto the normal. Since $\Delta = [[\varepsilon]] - [[\varepsilon^{-1}]]^{-1}$, Eq. (10) splits into the Laurent product of the tangential part and the inverse-rule product of the normal part:

$$
\begin{align}
[\mathbf D] = [[\varepsilon]]\,[\mathbf E_T] + [\mathbf D_N], \qquad
[\mathbf E_T] = (I - \mathcal N)\begin{pmatrix} [S_x] \\ [S_y] \end{pmatrix}, \qquad
[\mathbf D_N] = [[\varepsilon^{-1}]]^{-1}\,\mathcal N \begin{pmatrix} [S_x] \\ [S_y] \end{pmatrix}.
\end{align}
$$

$\mathbf E_T$ (in-plane $\mathbf E$ along the edges) and $\mathbf D_N$ (normal $\mathbf D$) are continuous, so their Fourier sums converge without ringing, and the in-plane field is rebuilt pixelwise:

$$
\begin{align}
\mathbf E_\parallel(\mathbf r) = \mathbf E_T(\mathbf r) + \frac{\mathbf D_N(\mathbf r)}{\varepsilon(\mathbf r)}.
\end{align}
$$

In pixels crossed by an edge $1/\varepsilon$ is the pixel average $\langle\varepsilon^{-1}\rangle$ of [Factorization rules](factorization.md), the one $[[\varepsilon^{-1}]]$ is built from.

Only $E_x$, $E_y$ of factorized layers change; $E_z$, $\mathbf H$ and all other elements are plain Fourier sums.

The harmonics of $\mathbf E_T$ and $\mathbf D_N$ are available themselves, so Eq. (12) can be evaluated at any point $\mathbf r$: the two series exactly, and $\varepsilon(\mathbf r)$ from the pattern pixel that contains $\mathbf r$. Outside factorized layers $\mathbf E_T = \mathbf E_\parallel$ and $\mathbf D_N = 0$.

**Scattered formulation.** The continuity of $\mathbf D_N$ holds for the total field, not for $\mathbf E_s$ alone (the same reason the source carries $Q_\text{fact}$, [PML](PML.md)), so Eq. (11) is applied to $\mathbf E_s + \mathbf E_\text{inc}$. Along a PML axis the harmonics carry no Bloch phase, so the plane wave $\mathbf E_\text{inc}\,e^{j\mathbf k_\parallel\cdot\mathbf r}$ is not a finite sum of them: its grid series rings from the phase jump at the cell boundary (about $1\%$ of $|\mathbf E_\text{inc}|$ inside the cell at $m = 40$). The Toeplitz matrices in Eq. (11) depend only on index differences, however, so in the frame of $\mathbf k_\parallel$ the plane wave is the single harmonic $(0, 0)$. Eq. (11) is applied to it there and the result multiplied by the exact $e^{j\mathbf k_\parallel\cdot\mathbf r}$; with $\mathbf k_\parallel$ along periodic axes only this equals splitting the total harmonics.

**Accuracy.** Lossy ridge, $\varepsilon = 4 + 0.5j$, fill $0.5$, TVF, p-polarization ($\mathbf E$ normal to the edges); absorbed fraction of the layer from Eq. (16), relative error against the flux difference (see "Energy"):

| $m$ | 5 | 10 | 20 |
|---|---|---|---|
| Fourier sum | $10\%$ | $5\%$ | $2.6\%$ |
| Eq. (12) | $0.3\%$ | $5\times10^{-5}$ | $1.5\times10^{-5}$ |

The jump of $\varepsilon E_x$ across the edge ($m = 10$) drops from $55\%$ to $2.4\%$ of its maximum. Under a PML-axis tilt ($\theta = 0.3$) the frame change of the background takes the error of $\mathbf E$ away from the edges from $8\times10^{-3}$ to $5\times10^{-4}$ at $m = 40$, the level of normal incidence. What remains there is the solver's own: the TVF part of the source uses the grid harmonics of $e^{j\mathbf k_\parallel\cdot\mathbf r}$.

---

## Scattered-field formulation

Under the PML scattered-field formulation ([PML](PML.md)) the amplitudes are those of the scattered field: $c_\text{inc} = 0$ and the layer sources enter Eq. (4) through $e_L$, $e_R$. Inside a patterned layer the field also has the part driven by the source $f(\tilde z)$ of $\partial_{\tilde z}\psi = A\psi + f$. In an eigenmode layer, with $(g^+, g^-) = \Phi^{-1}f$ and nothing incoming, it adds to Eq. (6) the amplitudes

$$
\begin{align}
b_p^+(\tilde z) = \int_0^{\tilde z} e^{\lambda(\tilde z - t)}\,g^+(t)\,dt, \qquad
b_p^-(\tilde z) = -\int_{\tilde z}^{\tilde d} e^{\lambda(t - \tilde z)}\,g^-(t)\,dt,
\end{align}
$$

evaluated in closed form with the bounded integral $I(a, b)$ of [PML](PML.md). In a matrix-exponential layer the slices are affine (slice $j$ carries the source of slice $0$ times its phase), and Eq. (8) is replaced by the augmented exponential of [PML](PML.md). The normal component subtracts the source $F_z = [[\Delta\varepsilon\,E_{\text{inc},z}]]$:

$$
\begin{align}
[S_z] = [[\varepsilon]]^{-1}\Bigl( j\bigl(\tilde K_y[U_x] - \tilde K_x[U_y]\bigr) - F_z \Bigr).
\end{align}
$$

The total field adds the background solution (one plane wave per layer, exact in real space). The harmonics returned by `fourier` represent it by its grid series, exact unless the incident wave is tilted along a PML axis. At normal incidence, or with a tilt along the periodic axis only, the total field equals the one of `pml_formulation="total"` to round-off.

---

## Energy

The cell-averaged $z$-flux through a plane follows from the harmonics by Parseval, normalized to the incident flux $I_\text{inc}$:

$$
\begin{align}
\bar S_z(z) = \frac{1}{2 I_\text{inc}}\,\mathrm{Im} \sum_{m,n} \bigl( S_{x,mn} U_{y,mn}^* - S_{y,mn} U_{x,mn}^* \bigr).
\end{align}
$$

It equals $T$ below the stack and $1 - R$ above a lossless one. The absorbed power density is

$$
\begin{align}
p(\mathbf r, z) = \frac{k_0}{2 I_\text{inc}}\,\mathrm{Im}\,\varepsilon(\mathbf r)\,|\mathbf E(\mathbf r, z)|^2,
\end{align}
$$

and the cell average of its $z$ integral over a layer is the absorbed fraction. The flux uses only tangential components, so the difference of Eq. (15) between the faces of a layer converges like $R$ and $T$. Under the Laurent rule the cell average of Eq. (16) is $[\mathbf S]^H[[\mathrm{Im}\,\varepsilon]][\mathbf S]$ ($[\mathbf S]$ the stacked $[S_x]$, $[S_y]$, $[S_z]$), the term of the truncated Poynting theorem, and the two agree at any $N_h$. Under a factorization they do not: Eq. (16) multiplies the jump of $\mathrm{Im}\,\varepsilon$ by the ringing normal $\mathbf E$, and Eq. (12) is needed (table above).

---

## Validation

Tests in `tests/fields/`, `float64`:

| Check | Agreement |
|---|---|
| Gap amplitudes: tangential continuity at every face, flux conservation, outgoing waves = Jones matrices of `Observables` | round-off |
| Eigenmode interior vs 1D transfer-matrix method, incl. frustrated TIR through a thick evanescent gap | $10^{-6}$ (limited by `grazing_eps_reg`) |
| $\nabla\cdot\mathbf E = 0$ in homogeneous regions, $\nabla\cdot\mathbf H = 0$, continuity of $[[\varepsilon]][S_z]$ and $[U_z]$ | round-off |
| Matrix exponential vs eigenmodes (periodic and PML); independence of the slice count | $10^{-6}$ |
| Scattered formulation: total vs `pml_formulation="total"` (normal, periodic-axis tilt); faces vs `scattered_coefficients`; source ODE inside the ridge | $10^{-7}$ |
| Flux vs $T$, $1 - R$; integral of Eq. (16) vs $1 - R - T$ (homogeneous lossy film) | $10^{-6}$ |
| Continuous reconstruction: Eq. (16) vs flux difference (lossy TVF ridge), $\varepsilon E_x$ continuity, eig vs matexp, scattered vs total, PML-axis tilt | see "Accuracy" |
| `continuous_fourier` synthesized with Eq. (12) vs `field_xy(reconstruct="continuous")` (periodic; PML total/scattered/background, normal and periodic-axis tilt) | round-off |
| Autograd gradient of $|\mathbf E(\mathbf r_0)|^2$ w.r.t. width and thickness vs central differences (eig, matexp) | $10^{-4}$ |

---

## Implementation

Numerics in `src/metarcwa/solver/fields.py`, API in `src/metarcwa/observables/fields.py`.

`run(prepared, fields=True)` composes the stack once and keeps, besides $S_{11}$, $S_{21}$, the blocks Eq. (4) needs: $P_{21}^{(k)}$, $P_{22}^{(k)}$, $e_R(P^{(k)})$ of the prefixes and $S_{11}^{(k)}$, $S_{12}^{(k)}$, $e_L^{(k)}$ of the elements (`_compose(keep=True)` → `StackSweep`). `gap_amplitudes` runs the sweep and returns a `FieldSolution`:

| Attribute | Content |
|---|---|
| `modal` | the `ModalSolution` |
| `a_plus`, `a_minus` | $c_k^\pm$, one `[*B, 2Nh, 2]` tensor per gap |
| `excitation` | $c_\text{inc}$ (zero under the scattered formulation) |
| `reflected`, `transmitted` | outgoing half-space amplitudes |

The last axis is the excitation: unit s- and p-polarized incident waves (the basis of `Observables`). Interior fields: `modal_coefficients` / `modal_field` (Eqs. (6)–(7)), `modal_particular` (Eq. (13)), `transfer_slices` / `transfer_field` (Eq. (8)), `longitudinal` (Eqs. (9), (14)), `normal_projector` / `continuous_parts` (Eqs. (10)–(11)). Patterned-layer operators keep the TVF field `tvf_fields` they were built from.

`FieldObservables(field_solution)` (a subclass of `Observables`) takes absolute depths, $z = 0$ at the top of the first layer (`interfaces`), groups them by element and evaluates each element in one batched call. The $z$-independent data of an element ($b^\pm$, slice-boundary fields, LU factors of $[[\varepsilon]]$ and $[[\varepsilon^{-1}]]$, source terms) is computed on first use and cached. Real space is the pattern grid of the model only, pixel $(j, i)$ at $\mathbf r = (i/n_x)\,\mathbf a_1 + (j/n_y)\,\mathbf a_2$; any interpolation is left to visualization.

| Method | Result | Shape |
|---|---|---|
| `fourier(z, components, which)` | harmonics | `[*B, Nz, C, Nh, 2]` |
| `continuous_fourier(z, which)` | harmonics of $\mathbf E_T$, $\mathbf D_N$ (Eq. (12)) | `[*B, Nz, 2, Nh, 2]` each |
| `field_xy(z)` | full planes, `ifft2` | `[*B, Nz, C, ny, nx, 2]` |
| `field_xz(j, z)`, `field_yz(i, z)` | grid row / column, direct sum | `[*B, Nz, C, nx \| ny, 2]` |
| `field_points(i, j, z)` | pixel $(j_p, i_p)$ at depth $z_p$ | `[*B, Np, C, 2]` |
| `poynting_z(z)` | Eq. (15) | `[*B, Nz, 2]` |
| `intensity(z)`, `absorption_map(z)` | $|\mathbf E|^2$, Eq. (16) | `[*B, Nz, ny, nx, 2]` |

`*B = [*G, N_wl, N_θ, N_φ]`: the source sweep, preceded by the geometry batch $G$ of the patterns (a `shape_fn` returning `[*G, ny, nx]`; the $G$ of different layers broadcast against each other, empty for single patterns). The incident amplitudes carry only the sweep; every other amplitude carries the full batch.

Common arguments: `components` (`Ex` … `Hz`, or `"E"`, `"H"`, `"tangential"`, `"all"`; $\mathbf H$ is the normalized $U$), `which` (`"total"`, `"scattered"`, `"background"`), `excitation=(a_s, a_p)` (contracts the last axis), `bloch` (Bloch factor of the specular harmonic), `reconstruct` (`"fourier"` or `"continuous"`, Eq. (12)). Nothing is detached: gradients flow to thickness, pattern and permittivity parameters.
