# Perfectly matched layers (PML)

## Overview

RCWA describes infinite periodic arrays: the permittivity of every layer is a Fourier series over the lattice (Eq. (5) in [RCWA core](rcwa_core.md)). Along $z$ no truncation is needed, since the half-spaces are exact semi-infinite media and outgoing waves leave through the S-matrix boundaries ([S-matrix algebra](smatrix.md)).

A **lateral** PML occupies a band at the edges of a rectangular supercell and absorbs the field before it reaches the neighbouring cells. The periodic solver then describes aperiodic problems: isolated scatterers, finite arrays and waveguides, under plane-wave illumination at any angle.

The implementation has two parts:

1. **RCWA + PML.** The PML is a complex coordinate stretch. In Fourier space it replaces the diagonal $K_x$, $K_y$ by dense $\tilde K_x$, $\tilde K_y$; $P$, $Q$, the TVF, both mode solvers and the S-matrix algebra keep their form.
2. **Scattered-field formulation.** The field is split into the known solution of a planar background stack and a scattered field. Only the scattered field is solved with RCWA + PML, driven by a source localized in the structure. Each patterned layer then carries a source vector next to its S-matrix.

The PML follows Silberstein et al. (2001) and Hugonin & Lalanne (2005); the scattered-field formulation follows Pisarenco et al. (2010).

---

## Complex coordinate stretching

The in-plane derivatives are replaced by stretched ones:

$$
\begin{align}
\frac{\partial}{\partial x} \;\to\; \frac{1}{s_x(x)}\frac{\partial}{\partial x}, \qquad
\frac{\partial}{\partial y} \;\to\; \frac{1}{s_y(y)}\frac{\partial}{\partial y},
\end{align}
$$

equivalent to the complex coordinate $\tilde x = \int^x s_x(x')\,dx'$. In the physical region $s_x = 1$. Inside the PML an outgoing wave becomes

$$
\begin{align}
\exp(jk_x\tilde x) = \exp\!\Big(jk_x\!\int^x \mathrm{Re}\,s_x\,dx'\Big)\,\exp\!\Big(-k_x\!\int^x \mathrm{Im}\,s_x\,dx'\Big),
\end{align}
$$

which decays without reflection at the PML entrance in the continuum limit. With the `exp(−jωt)` convention absorption requires $\mathrm{Im}\,s > 0$.

### Profile

$s$ is a function of the normalized distance $d \in [0, 1]$ into the PML ($0$ at the inner edge, $1$ at the cell edge). For a cell of period $p$ and PML width $w$, centred at $x = 0$,

$$
\begin{align}
d(x) = \operatorname{clamp}\!\Big(\frac{|x| - (p/2 - w)}{w},\ 0,\ 1\Big),
\end{align}
$$

evaluated at the pixel centres of the pattern grid (`PML._distance`). The profile is an `nn.Module` `profile(d) -> s` and must satisfy $s(0) = 1$, $\mathrm{Re}\,s > 0$, $\mathrm{Im}\,s \ge 0$ (checked in `PML.spec`). Built in:

$$
\begin{align}
s_\text{StretchAbsorb}(d) &= \big(1 + a_\text{max}\,d^{\,p}\big)\big(1 + j\,\sigma_\text{max}\sin^2(\tfrac{\pi}{2}d)\big),\\
s_\text{Polynomial}(d) &= 1 + j\,\sigma_\text{max}\,d^{\,p}.
\end{align}
$$

`StretchAbsorbProfile` is the fmmax profile and the default ($a_\text{max} = 4$, $p = 4$, $\sigma_\text{max} = 1$). Both are continuous, including across the cell edge where the PMLs of neighbouring cells meet.

The real factor $1 + a_\text{max}d^{\,p}$ attenuates evanescent fields inside the PML; a purely imaginary stretch (`PolynomialProfile`) does not. An evanescent tail that reaches the cell edge then couples to the neighbouring cell. For a weakly guided slab (cell $3$, PML width $0.75$) this gives the guided mode a spurious gain $13$–$18\times$ larger than the PML loss of the default profile, and the mode is returned with the opposite sign of $k_z$. Guided and evanescent-dominated problems need a profile with a real stretch.

### Choosing parameters

The defaults come from a sweep of $a_\text{max}$, $p$ and $\sigma_\text{max}$ on two structures that test the two things a PML must absorb, at wavelength $1$:

- evanescent fields: the guided mode of a slab waveguide (core index $1.6$, cladding $1.45$, evanescent decay length $0.45$, cell $3$, PML width $0.75$), error in $n_\text{eff}$;
- radiation: an isolated dielectric ridge on a substrate, error in the specular scattering amplitude.

The table gives the sensitivity of each error to each parameter.

| Parameter | Slab (evanescent) | Ridge (radiation) |
|---|---|---|
| $a_\text{max}$ | $\ge 4$; $1$–$2$ give errors $\sim 5\times10^{-5}$ and a spurious gain | insensitive ($0$–$8$) |
| $p$ | insensitive ($1$–$4$) | $p = 1$ worse; $2$–$4$ equivalent |
| $\sigma_\text{max}$ | insensitive ($0.5$–$2$) | $0.5$–$2$ equivalent; $\ge 4$ worse |

A PML width of about one wavelength and a margin of a few evanescent decay lengths between the structure and the PML are sufficient for both.

### Geometry inside the PML

A PML is reflectionless only if the medium does not vary along its normal. `PML.pad` therefore edge-pads every pattern into the PML: each PML pixel takes the value of the nearest physical pixel along the PML normal. A film or waveguide core that reaches the cell edge continues unchanged through the PML. The physical region is the set of pixels with $d = 0$ (`PMLSpec.physical_x`, `physical_y`), the same test as the padding.

### Rectangular lattices only

The PML requires $\mathbf a_1 \parallel \hat x$, $\mathbf a_2 \parallel \hat y$ (`Lattice.rectangular`); `PML.check` raises otherwise, and also when $2w$ is not smaller than the period. For an aperiodic problem the supercell is a free choice, and every lattice has a rectangular supercell (hexagonal: $a \times a\sqrt3$, two sites). On an oblique cell the edge normals $\hat{\mathbf b}_1$, $\hat{\mathbf b}_2$ are not grid directions, and stretching along $\mathbf a_1$ fails for near-grazing waves: they decay only if $\mathbf k\cdot\mathbf a_1 > 0$ but are outgoing when $\mathbf k\cdot\mathbf b_1 > 0$.

---

## Fourier-space form

In the RCWA derivation every $\partial_x$ acting on a field becomes multiplication by $jK_x$ ([RCWA core](rcwa_core.md), "RCWA equations"). With stretching, $\partial_x f$ is multiplied by the periodic function $1/s_x(x)$, a convolution in Fourier space:

$$
\begin{align}
\tilde K_x = [[1/s_x]]\,K_x, \qquad \tilde K_y = [[1/s_y]]\,K_y.
\end{align}
$$

$[[1/s_x]]$ is the Toeplitz matrix of the Fourier coefficients of $1/s_x$ (same construction as $[[\varepsilon]]$). Since $s_x$ depends on $x$ only, it couples the index $m$ only:

$$
\begin{align}
\big([[1/s_x]]\big)_{mn,\,m'n'} = (1/s_x)_{m-m'}\,\delta_{nn'}, \qquad
\big([[1/s_y]]\big)_{mn,\,m'n'} = \delta_{mm'}\,(1/s_y)_{n-n'}.
\end{align}
$$

Consequences:

- $\tilde K_x$, $\tilde K_y$ are dense in the $N_h$ harmonic basis ($\tilde K_x$ is block-diagonal over $n$). Along an axis without PML $K$ stays diagonal.
- $\tilde K_x$ and $\tilde K_y$ commute for a rectangular truncation (they act on different indices) and when only one axis has a PML. With a circular truncation and a PML on both axes they do not, so every product keeps the order of the derivation.
- Neither commutes with $[[\varepsilon]]$, and $\tilde K_x^2 = [[1/s_x]]K_x[[1/s_x]]K_x \ne [[1/s_x^2]]K_x^2$.

**Bloch phase.** With the PML the cells are decoupled, so the Bloch phase is set to $0$ along PML axes ($k_{x0} = 0$ in $K_x$). Along a periodic axis it is the incident tangential wavevector, as without PML. The incident angle along a PML axis enters only through the scattered-field source (see "Illumination").

### Factorization

The stretched derivative is the product $\frac{1}{s_x}\cdot\partial_x f$, so Li's rules apply ([Factorization rules](factorization.md)). $1/s_x$ is continuous everywhere for any admissible profile ($s(0) = 1$ at the PML entrance, equal values at the cell edge), so the **Laurent rule** $[[1/s_x]]$ is exact in the limit (`Config.pml_factorization="laurent"`, default). The inverse rule $[[s_x]]^{-1}$ (`"inverse"`) is correct only for a profile with a jump, where $s_x$ and $\partial_x f$ jump together; it is kept for comparison.

**TVF.** Inside an $x$-PML the edge-padded geometry does not depend on $x$, so every interface there has its normal along $\hat y$, which the $x$-stretch leaves unchanged. The TVF is computed from the padded pattern without modification.

---

## Modified P and Q

The derivation of $P$ and $Q$ in [RCWA core](rcwa_core.md) never moves $K_x$, $K_y$ past $[[\varepsilon]]$, so it holds with $K \to \tilde K$:

$$
\begin{align}
P =
\begin{pmatrix}
-\tilde K_x[[\varepsilon]]^{-1}\tilde K_y & -I + \tilde K_x[[\varepsilon]]^{-1}\tilde K_x\\
I - \tilde K_y[[\varepsilon]]^{-1}\tilde K_y & \tilde K_y[[\varepsilon]]^{-1}\tilde K_x
\end{pmatrix},\\
Q =
\begin{pmatrix}
-\tilde K_x\tilde K_y - \Delta[[A_{yx}]] & \tilde K_x^2 - [[\varepsilon]] + \Delta[[A_{yy}]]\\
[[\varepsilon]] - \tilde K_y^2 - \Delta[[A_{xx}]] & \tilde K_y\tilde K_x + \Delta[[A_{xy}]]
\end{pmatrix}.
\end{align}
$$

`compute_P`, `compute_Q0` and `compute_Q` (`layersolver/isotropic.py`) take $K_x$, $K_y$ as `Block`s (DIAG without PML, DENSE along a PML axis); the bottom-right block of $Q_0$ is computed as $\tilde K_y\tilde K_x$. The TVF correction ($\Delta$, $[[A_{ij}]]$) describes the $\mathbf D$–$\mathbf E$ relation, not the derivatives, and is unchanged.

### Patterned layers

`Config.modesolver=None` selects `"matexp"` under a PML. The stretched operator is strongly non-normal: the eigenvector matrix of a patterned layer becomes numerically singular in large cells ($\mathrm{cond} \sim 10^{12}$–$10^{17}$ for a 16-wavelength cell), and `eig` results become erratic. `matexp` needs no eigenvectors ([Matrix exponential](matrixexp.md)). Its slice count is sized from $\max|\lambda| \lesssim (\|\tilde K_x\|_\infty^2 + \|\tilde K_y\|_\infty^2 + \max|\varepsilon|)^{1/2}$, the $\infty$-norm bounding the spectral radius of the dense $\tilde K$.

The discretized stretched operator is not exactly passive: truncation can give a nearly lossless mode of a patterned layer a small gain ($\mathrm{Im}\,\lambda^2$ of the wrong sign, $|\mathrm{Re}\,\lambda/\lambda| \sim 10^{-6}$–$10^{-4}$), so `_branch_select` may label it backward. The S-matrix of a finite layer does not depend on this labelling. In uniform half-spaces, where the label defines the outgoing wave, no such mode was found (270 configurations scanned).

### Uniform media

For uniform $\varepsilon$, $P = Q_0/\varepsilon$, and the closed form of [Homogeneous layer](homogeneous.md) no longer applies. When $\tilde K_x$ and $\tilde K_y$ commute,

$$
\begin{align}
Q_0^2 = \varepsilon\,\big(\tilde K_x^2 + \tilde K_y^2 - \varepsilon\big)\otimes I_2, \qquad
PQ = \big(\tilde K_x^2 + \tilde K_y^2 - \varepsilon\big)\otimes I_2 .
\end{align}
$$

With $X$, $\mu$ the eigenvectors and eigenvalues of $\tilde K_x^2 + \tilde K_y^2$, every uniform medium has

$$
\begin{align}
W = \operatorname{diag}(X, X), \qquad \lambda^2 = \mu - \varepsilon, \qquad V = Q_0\,W\,\lambda^{-1},
\end{align}
$$

with the branch selection and $1/\lambda$ regularization of `eigsolver`. `LayerSolver._prepare_uniform_basis` computes $(\mu, X)$ once (one $N_h\times N_h$ eigendecomposition) for all homogeneous layers and both half-spaces. When the operators do not commute, each medium is solved by `eigsolver` from $P = Q_0/\varepsilon$, $Q_0$ ($2N_h\times2N_h$). The two paths agree to $\sim 10^{-15}$; the shared basis makes `prepare()` $10$–$17\times$ faster for a 3D stack with $N_h = 121$–$225$.

The zeroth harmonic is an exact mode of every uniform medium when the Bloch phase is $0$ along the PML axes: $K_x e_0 = 0$ implies $\tilde K_x e_0 = 0$, so the plane wave at normal incidence is unaffected by the stretch.

**Gap medium.** The zero-thickness vacuum gap between layers keeps the unstretched modes ($W_0 = I$, diagonal $V_0$): the gap is exact for any basis, and a stretched gap gives the same stack S-matrix to $\sim 10^{-12}$.

---

## Illumination: scattered-field formulation

### Total field

Solving for the total field (`Config.pml_formulation="total"`) is valid only when the incident tangential wavevector vanishes along every PML axis. An oblique plane wave varies along $x$; the stretch attenuates it on one side of the cell and amplifies it on the other, so it is no longer a solution. At $k_{x0} = 0$ the plane wave is an exact mode (see "Uniform media") and the total field is correct. `build_layersolver` raises a `ValueError` for a tilt along a PML axis under `"total"`.

### Splitting the field

With $\mathbf E = \mathbf E_\text{inc} + \mathbf E_s$ (`"scattered"`, the default):

- $\mathbf E_\text{inc}$ is the solution of the **background stack**: the same stack with every patterned layer replaced by its `medium_void`. It is planar, so the incident plane wave stays a plane wave with in-plane wavevector $(k_{x0}, k_{y0})$ in every layer.
- Subtracting the background equations from the full ones leaves, for $\mathbf E_s$,

$$
\begin{align}
\nabla\times\mathbf H_s = -j\omega\epsilon_0\,\varepsilon\,\mathbf E_s - j\omega\epsilon_0\,\Delta\varepsilon\,\mathbf E_\text{inc},
\qquad \Delta\varepsilon = \varepsilon - \varepsilon_\text{void}.
\end{align}
$$

$\Delta\varepsilon = (\varepsilon_\text{solid} - \varepsilon_\text{void})\cdot\text{pattern}$ is nonzero only inside the structure, which must lie in the physical region. $\mathbf E_s$ is outgoing and is absorbed by the PML.

### Background solve

`solve_background` (`solver/background.py`) solves the background stack with one harmonic at the true $(k_{x0}, k_{y0})$, with the main solver's building blocks: `homogeneous_modes` ($W = I$, $V = Q\,\mathrm{diag}(1/\lambda)$), `S_boundary`, `S_prop` and `Block2x2.star` with size-1 DIAG leaves, and the same `grazing_eps_reg`. The excitation columns are unit s and p waves in the basis of `sp_matrix` (`solver/polarization.py`), the basis `Observables` uses. Inside layer $i$ (local $z \in [0, d_i]$)

$$
\begin{align}
\psi(z) = \begin{pmatrix} I\\ V\end{pmatrix} c^+ e^{\lambda k_0 z} + \begin{pmatrix} I\\ -V\end{pmatrix} c^- e^{-\lambda k_0 (z - d_i)},
\end{align}
$$

with $c^+$ referenced to the left face and $c^-$ to the right face, so both exponentials are bounded by $1$. From the partial S-matrices $R_L$ (everything left of the layer) and $R_R$ (everything right of it) and the transmitted amplitude $t$ into the layer,

$$
\begin{align}
c^+ = \big(I - R_L X R_R X\big)^{-1} t, \qquad c^- = R_R X c^+, \qquad X = e^{\lambda k_0 d_i}.
\end{align}
$$

The thicknesses are read from the prepared operators, so `dataclasses.replace(op, thickness=...)` applies to the background as well. `BackgroundField.waves(i)` returns the full $(E_x, E_y, E_z, U_x, U_y, U_z)$ of both waves; $E_z$ enters the source below.

### Source term

The scattered field obeys the RCWA + PML equations with a source:

$$
\begin{align}
\frac{\partial\psi}{\partial\tilde z} = A\,\psi + f(\tilde z), \qquad A = \begin{pmatrix}0 & P\\ Q & 0\end{pmatrix}, \qquad \tilde z = k_0 z.
\end{align}
$$

With $F_i = [[\Delta\varepsilon\,E_{\text{inc},i}]]$ (a vector over harmonics), $F_x$, $F_y$ enter the $u$-equations directly and $F_z$ enters the $s$-equations through the $[S_z]$ elimination ([RCWA core](rcwa_core.md)):

$$
\begin{align}
f = \begin{pmatrix} -j\tilde K_x[[\varepsilon]]^{-1}F_z\\ -j\tilde K_y[[\varepsilon]]^{-1}F_z\\ -F_y\\ F_x\end{pmatrix} + \begin{pmatrix} 0\\ Q_\text{fact}\,\big(\phi\,E_{\text{inc},x},\ \phi\,E_{\text{inc},y}\big)\end{pmatrix}.
\end{align}
$$

- $\mathbf E_\text{inc}$ is continuous, so the Laurent rule for $[[\Delta\varepsilon\,E_\text{inc}]]$ is exact in the limit. In each layer $\mathbf E_\text{inc}$ is a sum of two plane waves, so $F_i = E_i^{\pm}\,g\,e^{\pm\lambda_\text{bg}(\cdots)}$ with $g$ the FFT of $\Delta\varepsilon\,e^{j\mathbf k_\parallel\cdot\mathbf r}$ on the pattern grid (pixel $i$ at $x = i\,p_x/N_x$, the FFT convention of the convolution matrices). The phase $e^{j\mathbf k_\parallel\cdot\mathbf r}$ is applied along PML axes only; along a periodic axis it is the Bloch phase already carried by $K$. It is not periodic over the cell, but $\Delta\varepsilon$ vanishes before the cell edge.
- **TVF.** The TVF rule describes the $\mathbf D$–$\mathbf E$ relation of the total field: the normal component of $\mathbf D$ is continuous for the total field, not for $\mathbf E_s$. The source therefore carries the TVF correction applied to $\mathbf E_\text{inc}$, the second term above, with $Q_\text{fact} = Q - Q_0$ and $\phi$ the Fourier coefficients of $e^{j\mathbf k_\parallel\cdot\mathbf r}$. Without it, scattered and total field differ by $\sim 10^{-2}$ at normal incidence for a finite $N_h$; with it they agree to $\sim 10^{-14}$.

$f$ has four columns: forward-s, forward-p (amplitudes referenced to the left face), backward-s, backward-p (referenced to the right face). The data it is built from ($\Delta\varepsilon$ on the grid, regularized as the layer operators, $[[\varepsilon]]$, $Q_\text{fact}$, and for eigenmode layers the LU factorization of $\Phi$) is computed in `prepare()` (`SourceData`); `run()` builds $f$ for the current source.

**Structure in the PML.** `prepare()` and `reprepare()` warn when $|\Delta\varepsilon|$ inside the PML exceeds $10^{-4}\max|\Delta\varepsilon|$: an edge-padded structure with $\varepsilon_\text{solid} \ne \varepsilon_\text{void}$ invalidates the formulation. Under `"total"` such a structure (e.g. a waveguide core through the PML) is valid.

---

## S-matrices with sources

### Affine S-matrix

In the convention of [S-matrix algebra](smatrix.md), a layer with an internal source satisfies

$$
\begin{align}
\begin{pmatrix}c_L^-\\ c_R^+\end{pmatrix} = S\begin{pmatrix}c_L^+\\ c_R^-\end{pmatrix} + \begin{pmatrix}e_L\\ e_R\end{pmatrix},
\end{align}
$$

where $(e_L, e_R)$ are the waves emitted through the two faces with no incoming waves, and $S$ is the source-free S-matrix. Homogeneous layers, half-spaces and boundaries have $e = 0$. `AffineS(S, e_L, e_R)` (`smatrix.py`) stores this; `None` stands for $e = 0$.

### Composition

For $S_A \star S_B$ the matrix part is the Redheffer star product; eliminating the waves between $A$ and $B$ gives

$$
\begin{align}
e_L &= e_{A,L} + S_{A,12}\,(I - S_{B,11}S_{A,22})^{-1}\big(e_{B,L} + S_{B,11}\,e_{A,R}\big),\\
e_R &= e_{B,R} + S_{B,21}\,(I - S_{A,22}S_{B,11})^{-1}\big(e_{A,R} + S_{A,22}\,e_{B,L}\big).
\end{align}
$$

`AffineS.star` factorizes each of the two matrices once for the matrix and vector right-hand sides; with both sources `None` it reduces to `Block2x2.star`. The product is associative.

### Source vector of an eigenmode layer

A layer's S-matrix is `S_boundary(gap, layer) ⋆ S_prop ⋆ S_boundary(layer, gap)`, and the source enters the middle factor. In the eigenbasis $\Phi = \bigl(\begin{smallmatrix}W & W\\ V & -V\end{smallmatrix}\bigr)$, $\Phi^{-1}f = (g^+, g^-)$ and the modes decouple:

$$
\begin{align}
\frac{\partial c^+}{\partial\tilde z} = \lambda c^+ + g^+, \qquad \frac{\partial c^-}{\partial\tilde z} = -\lambda c^- + g^-.
\end{align}
$$

With $c^+(0) = 0$, $c^-(\tilde d) = 0$, $\tilde d = k_0 d$, $\mu = \lambda_\text{bg}$ and

$$
\begin{align}
I(a, b) = \int_0^{\tilde d} e^{at}\,e^{b(\tilde d - t)}\,dt = \frac{e^{a\tilde d} - e^{b\tilde d}}{a - b},
\end{align}
$$

each column integrates in closed form (`modal_affine`):

| Term | $e_R$ | $e_L$ |
|---|---|---|
| forward, $f\,e^{\mu\tilde z}$ | $g^+\,I(\mu, \lambda)$ | $-g^-\,I(\lambda + \mu, 0)$ |
| backward, $f\,e^{\mu(\tilde d - \tilde z)}$ | $g^+\,I(0, \lambda + \mu)$ | $-g^-\,I(\lambda, \mu)$ |

$I$ is evaluated as $\tilde d\,e^{h\tilde d}\,\varphi_1\big((l - h)\tilde d\big)$, $h$ the argument with the larger real part and $\varphi_1(x) = (e^x - 1)/x$ (Taylor series for $|x| < 0.1$). It is bounded for $\mathrm{Re}\,a, \mathrm{Re}\,b \le 0$, and $a = b$ ($\mu = \lambda$) is a removable singularity, not a resonance. $(e_L, e_R)$ is then carried through the two boundary factors by the extended star product.

### Source vector of a matrix-exponential layer

`TransferOperator` has no eigenbasis. For a slice of thickness $h$ the exponential of the augmented system gives the propagator and the particular solution together (`_affine_slice`):

$$
\begin{align}
\exp\!\left[\begin{pmatrix}A & f\\ 0 & \Gamma\end{pmatrix}k_0h\right] = \begin{pmatrix}T & p\\ 0 & e^{\Gamma k_0 h}\end{pmatrix}, \qquad \Gamma = \operatorname{diag}(\mu, \mu, -\mu, -\mu),
\end{align}
$$

with $T = e^{Ak_0h}$ and $p = \int_0^h e^{A k_0(h - t)} f\,e^{\Gamma k_0 t}\,dt$ (one `matrix_exp` of size $4N_h + 4$). The backward columns of $p$ are re-referenced to the right face of the slice (factor $e^{\mu k_0 h}$, $|\cdot| \le 1$). $\psi(h) = T\psi(0) + p$ is converted to gap-medium amplitudes as in `transfer_to_smatrix` ([Matrix exponential](matrixexp.md)), with $e = \text{left}^{-1}p$ from the same factorization.

The $n$ slices are identical up to the phase of the source: slice $k$ carries the source of slice $0$ times $e^{\mu k_0 kh}$ (forward columns) or $e^{\mu k_0 (n-1-k)h}$ (backward columns). Joining a left block of length $L_A$ to a right block of length $L_B$ therefore scales the right block's forward columns by $e^{\mu k_0 L_A}$ and the left block's backward columns by $e^{\mu k_0 L_B}$. This join is passed to `star_power`, so the repeated squaring and its resonance guard are shared with the source-free path. The result is sandwiched between the vacuum and gap-medium boundaries as in `TransferOperator.smatrix`.

### Polarization

$S$ does not depend on polarization; $e$ does, through $\mathbf E_\text{inc}$. `layer_affine` adds the forward and backward contributions of each polarization, so every $e$ has two columns (unit s and unit p incidence) and `Observables` applies $(a_s, a_p)$ downstream.

---

## Pipeline

| Stage | Module | Under a PML |
|-------|--------|-------------|
| Model | `model/pml.py`, `model/stack.py` | `Stack(pml=PML(...))`; `PML.check` validates the lattice and widths; `Stack.spec` edge-pads patterned layers and stores `PMLSpec` ($s_x$, $s_y$, physical masks) in `ModelSpec.pml` |
| Wavevectors | `solver/base.py::build_layersolver`, `solver/pml.py::stretched_k` | Bloch phase $0$ along PML axes; DENSE $\tilde K_x$, $\tilde K_y$ (Laurent or inverse) |
| Patterned layers | `layersolver/isotropic.py`, `matexpsolver.py`, `eigsolver.py` | $P$, $Q$ with $\tilde K$; `matexp` by default; `SourceData` stored on the operator |
| Uniform media | `layersolver/base.py` | Shared eigenbasis of $\tilde K_x^2 + \tilde K_y^2$, or `eigsolver` per medium |
| Gap medium | `layersolver/base.py` | Unstretched vacuum `W0`, `V0` |
| Background | `solver/background.py` | One-harmonic solve, $\mathbf E_\text{inc}$ per layer (`BackgroundField`), in `run()` |
| Sources | `solver/scattered.py` | $f$ per patterned layer, affine S-matrix (`modal_affine` / `transfer_affine`), in `run()` |
| Composition | `solver/smatrix.py::AffineS`, `blockmatrix.apply_vec` / `solve_vec` | Extended star product |
| Result | `solver/base.py::ModalSolution` | `S11`, `S21`, plus `e_L`, `e_R` (`[..., 2N_h, 2]`, half-space mode amplitudes, columns s, p) and `background` |

The cost split of the solver is preserved: eigendecompositions and source data are computed in `prepare()`; the background solve and the source vectors depend on the incident wave and are computed in `run()`.

### Usage

```python
pml = PML(width=(0.75, 0.0),                       # per axis (x, y); 0 disables an axis
          profile=StretchAbsorbProfile(a_max=4.0, p=4.0, sigma_max=1.0))
stack = Stack(incidence=air, layers=layers, transmission=glass,
              lattice=Lattice.rectangular(px, py), pml=pml)
model = Model(stack, Source(wavelength=0.8, theta=0.4, phi=0.0))
obs = Observables(Solver(model, Config(truncation="rectangular")).run())
```

`PML` and its profile are `nn.Module`s and move with `Model.to()`; a width per axis can be passed as a 2-element `nn.Parameter`. Any callable profile is wrapped in `CallableModule`. `Config.pml_factorization` (`"laurent"` | `"inverse"`) and `Config.pml_formulation` (`"scattered"` | `"total"`) select the variants above.

---

## Observables

**Periodic case.** The half-space modes are the harmonics ($W = I$), and `S11`/`S21` act on tangential-E Fourier coefficients directly. The incident wave is $a = R_\text{in}(a_s, a_p)$, and each outgoing harmonic is projected on s/p with its own $R_\text{out}$.

**Total-field formulation.** The half-space modes are the columns of a dense $W$, and $S$ acts on their amplitudes:

$$
\begin{align}
J = R_\text{out}^{-1}\,W_\text{out}\,S\,W_\text{in}^{-1}\,R_\text{in}.
\end{align}
$$

Only the $(0,0)$ entry is defined, since only the zeroth harmonic is a plane-wave mode of the half-spaces. $k_z$ of that order is taken from the closed form $k_z^2 = \varepsilon - k_x^2 - k_y^2$, which is exact for it.

**Scattered-field formulation.** The scattered field has no incoming waves ($c_L^+ = c_R^- = 0$), so its outgoing waves at the two faces are $(e_L, e_R)$; `S11`/`S21` are kept in `ModalSolution` but not used. The tangential fields on the faces are

$$
\begin{align}
\text{reflection: } s = W e_L,\ u = -V e_L, \qquad \text{transmission: } s = W e_R,\ u = V e_R,
\end{align}
$$

in the half-space mode bases (`scattered_coefficients`), and on the pattern grid by an inverse FFT (`scattered_field`, `[..., 4, 2, N_y, N_x]`: $E_x$, $E_y$, $U_x$, $U_y$ × s, p). With $A$ the cell area and `region` either `"cell"` or `"physical"` (PML pixels excluded, still normalized by $A$):

- **Specular Jones matrix** (`jones`, `reflection`, `transmission`; order $(0,0)$): the background plane wave plus the specular projection of the scattered field,
  $$
  \begin{align}
  J = J_\text{bg} + R_\text{out}^{-1}\,\frac{1}{A}\int_\text{region}\mathbf E_{s,t}\,e^{-j\mathbf k_\parallel\cdot\mathbf r}\,dA .
  \end{align}
  $$
  With `region="cell"` (default) it equals the total-field $(0,0)$ order at normal incidence. For an isolated structure $A\,(J - J_\text{bg})$ is the cell-independent specular scattering amplitude.
- **Background Jones matrix** (`background_jones`): $J_\text{bg}$, the background stack alone.
- **Scattered power** (`scattered_power(kind, region="physical")`): the flux $\tfrac12\mathrm{Im}(S_xU_y^* - S_yU_x^*)$ of the scattered field through one face, integrated over `region` and normalized to the incident power on one cell. $A\times$ this is a cross section.
- **Extinction** (`extinction(region="physical")`): minus the outward flux of the interference term between background and scattered fields through both faces, i.e. scattered plus absorbed power, with the same normalization. Interference flux through the lateral boundaries (e.g. into a guided mode of a film) is not included.
- **Scattering pattern** (`scattering_pattern(kind, theta, phi=None, region="physical")`): the angular spectrum $\tilde{\mathbf E}(\mathbf k_\parallel) = \int_\text{region}\mathbf E_{s,t}\,e^{-j\mathbf k_\parallel\cdot\mathbf r}\,dA$ on one face. A propagating $\mathbf k_\parallel$ is a plane wave at $\sin\theta = |\mathbf k_\parallel|/(n k_0)$, split into s/p in the `jones` basis. PML on both axes:
  $$
  \begin{align}
  \frac{d\sigma}{d\Omega} = \frac{(nk_0)^2\cos\theta\ \tfrac12 n\cos\theta\,\big(|a_s|^2 + |a_p|^2\big)}{(2\pi)^2\,I_\text{inc}} .
  \end{align}
  $$
  PML on one axis: $d\sigma'/d\theta$ per unit length along the periodic axis, for the diffraction order `periodic_order` along it. `polarization_resolved=True` returns the s and p parts separately. Integrated over angles it returns `scattered_power` × cell area (one axis: × cell length along the PML axis). The angular resolution is $\Delta k \sim 2\pi/\text{(region width)}$. The half-space must be lossless; an absorbing half-space raises.

Scattered fields and Jones matrices are cached per face. Fields inside the stack, scattered and total, are evaluated by `FieldObservables` ([Fields](fields.md)).

---

## Validation

| Check | Result | Where |
|---|---|---|
| Uniform stack under PML vs transfer matrix, normal incidence | exact (plane wave is a mode) | `examples/pml_isolated_structures.ipynb` |
| Slab waveguide $n_\text{eff}$ vs analytic, vs cell size | PML reaches the truncation floor ($\sim 5\times10^{-6}$) at cell $3$ | `examples/pml_isolated_structures.ipynb` |
| Isolated ridge, $C = L(t_{00} - t_{00}^\text{bg})$ vs cell size | stable to $\sim 2\times10^{-4}$ from cell $8$; periodic error $\propto 1/L$ | `examples/pml_isolated_structures.ipynb` |
| Scattered vs total field, normal incidence, {eig, matexp} × {Laurent, TVF} | $\le 5\times10^{-14}$ | `tests/pml_scattered_validation_bench.py` |
| Tilt along a periodic axis, scattered vs total | $\le 2\times10^{-14}$ | `tests/pml_scattered_validation_bench.py` |
| Tilt along the PML axis ($\theta = 0.4$) vs periodic supercell $L_p = 24$ | $2$–$3\times10^{-3}$ (amplitudes $\sim 0.8$) | `tests/pml_scattered_validation_bench.py` |
| Energy balance, lossless ridge, $L = 16$ | extinction = scattered power to $\sim 10^{-3}$ | `examples/pml_oblique_incidence.ipynb` |
| `scattering_pattern` integrated vs `scattered_power`, 2D ridge | $\sim 2\times10^{-4}$ | `tests/solver/test_pml_scattered.py` |
| fmmax (UPML material), leaky slab $n_\text{eff}$, $M = 120$ | $2\times10^{-8}$ (TE), $6\times10^{-9}$ (TM); both $3.6\times10^{-6}$ / $1.2\times10^{-5}$ from the exact root | `examples/pml_fmmax_comparison.ipynb` |
| fmmax, isolated ridge, specular amplitude, $M = 120$ | $\sim 10^{-8}$ (s), $\sim 10^{-6}$ (p, normal-vector rule) | `examples/pml_fmmax_comparison.ipynb` |
| fmmax, square pillar, PML on both axes, $M = 16$ | $4\times10^{-5}$ (R), $1.1\times10^{-4}$ (T), below either code's truncation error | `examples/pml_fmmax_comparison.ipynb` |

In the fmmax comparison both codes use the same pixels and the same sampled $s_x$, $s_y$; the differences are those of the two discretizations (stretched $\tilde K$ vs UPML tensors $\varepsilon\Lambda$, $\Lambda$, $\Lambda = \operatorname{diag}(s_y/s_x, s_x/s_y, s_xs_y)$).

---

## Known limitations

- Rectangular lattices only.
- Isotropic media only, as for the solver in general. A uniaxial PML material (as in fmmax) would need anisotropic and magnetic media.
- Under a PML `Observables` defines only the specular order $(0,0)$; fields inside the stack need `FieldSolution`.
- Embedded sources (e.g. dipoles) are not supported; they would reuse the source-vector machinery but need `FieldSolution`.
- The Hugonin–Lalanne nonlinear coordinate map is not available as a profile.
- No comparison with an analytic isolated scatterer (Mie theory) yet.

---

## References

- E. Silberstein, P. Lalanne, J.-P. Hugonin, Q. Cao, "Use of grating theories in integrated optics," *JOSA A* **18**, 2865 (2001).
- J.-P. Hugonin, P. Lalanne, "Perfectly matched layers as nonlinear coordinate transforms: a generalized formalization," *JOSA A* **22**, 1844 (2005).
- M. Pisarenco, J. Maubach, I. Setija, R. Mattheij, "Aperiodic Fourier modal method in contrast-field formulation for simulation of scattering from finite structures," *JOSA A* **27**, 2423 (2010).
- L. Li, "Use of Fourier series in the analysis of discontinuous periodic structures," *JOSA A* **13**, 1870 (1996).
- fmmax: [github.com/facebookresearch/fmmax](https://github.com/facebookresearch/fmmax) (PML profile, `src/fmmax/pml.py`).
