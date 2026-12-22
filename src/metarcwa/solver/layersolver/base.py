# metarcwa/solver/layersolver/base.py
"""
base — LayerSolver: per-element modal solver and S-matrix assembler
=====================================================================

``LayerSolver`` is the central mode-solving orchestrator. It splits work into
two phases with very different cost (for the default ``"eig"`` modesolver —
see the note on ``"matexp"`` below):

  - :meth:`prepare` — EXPENSIVE. Solves the per-element eigenproblem (TVF
    field, convolution matrices, eigendecomposition for patterned layers;
    closed-form modes for homogeneous layers/media) and returns a
    :class:`~metarcwa.solver.layersolver.operator.LayerOperator` — a plain
    snapshot of the modal solution.
  - :meth:`smatrix` — CHEAP. Assembles the ``Block2x2`` S-matrix from an
    already-prepared operator via boundary matching + propagation.

:meth:`solve` composes the two for callers that don't need to reuse the
prepared operator. The caller owns the operator's lifetime: rebuild it
whenever the underlying geometry/pattern/source changes (e.g. every
inverse-design step); reuse it across repeated ``smatrix()`` calls at fixed
geometry (e.g. a thickness sweep, where only ``op.thickness`` changes).

Supported element types and their solvers:

  HomogeneousLayer   → :func:`homogeneous_modes` (closed-form, no eigensolver)
                       → :class:`~metarcwa.solver.layersolver.operator.ModalOperator`
  PatternedLayer     → :func:`compute_isotropic`, then either:
                         "eig"    → :func:`eigsolver` → ``ModalOperator``
                         "matexp" → :mod:`~metarcwa.solver.layersolver.matexpsolver`
                                    → :class:`~metarcwa.solver.layersolver.matexpsolver.TransferOperator`
                       (``Config.modesolver`` selects the branch)
  MediumSpec         → :func:`homogeneous_modes` → ``ModalOperator``
                       (semi-infinite input/output medium; boundary-only,
                       no propagation)

``LayerOperator`` itself is a structural contract (see ``operator.py``), not
a single concrete type — ``ModalOperator`` and ``TransferOperator`` both
satisfy it. ``smatrix()`` below therefore delegates to the operator itself
(``op.smatrix(self.background, left)``) rather than assuming a
``(lam, W, V)`` triple.

Note on cost model under ``"matexp"``: it inverts. ``prepare()`` becomes
cheap (no eigendecomposition — just ``P``/``Q``) and ``smatrix()`` becomes
the expensive step (a sliced matrix exponential, computed there rather than
in ``prepare()`` specifically so it stays responsive to
``dataclasses.replace(op, thickness=...)``, matching the eig path's
late-binding of ``thickness``). See ``docs/matrixexp.md``.
"""

import torch
from dataclasses import replace
from torch.utils.checkpoint import checkpoint
from typing import Tuple

from metarcwa._batch import align_pattern, align_wavelength
from metarcwa._dtypes import to_complex
from metarcwa.model.layer import HomogeneousLayer, PatternedLayer
from metarcwa.model.medium import MediumSpec, IsotropicMediumSpec
from metarcwa.solver.blockmatrix import Block, Block2x2
from metarcwa.solver.layersolver.homogeneous import homogeneous_modes
from metarcwa.solver.layersolver.isotropic import compute_isotropic, compute_P, compute_Q0
from metarcwa.solver.layersolver.eigsolver import Eig, eigsolver
from metarcwa.solver.layersolver.matexpsolver import TransferOperator
from metarcwa.solver.layersolver.operator import Background, LayerOperator, ModalOperator, SourceData
from metarcwa.solver.layersolver._modes import _branch_select, _lam_inv_block, _regularize_eps
from metarcwa.solver.config import Config


class LayerSolver:
    """
    Per-element modal solver and S-matrix assembler for RCWA layer stacks.

    Pre-computes the background (vacuum) mode matrices ``W0`` and ``V0``
    from ``kx``, ``ky`` at construction time; reuses them for every
    homogeneous and patterned layer in the stack.

    Attributes
    ----------
    config : Config
        Solver hyperparameters (grid, truncation, factorization, modesolver).
    wvl : torch.Tensor
        Free-space wavelengths on the sweep's wavelength axis, shape
        ``[N_wvl, 1, 1]`` (one axis per batch axis of ``kx``).
    kx : torch.Tensor
        In-plane x-wavevectors for all harmonics, shape ``[N_wvl, N_theta, N_phi, Nh]``.
    ky : torch.Tensor
        In-plane y-wavevectors for all harmonics, shape ``[N_wvl, N_theta, N_phi, Nh]``.
    m_flat : torch.Tensor
        Integer harmonic indices along a1, shape ``[Nh]``.
    n_flat : torch.Tensor
        Integer harmonic indices along a2, shape ``[Nh]``.
    tvf : TVF or None
        Configured TVF instance for Li-factorization, or ``None``.
    Kx, Ky : Block
        Wavevector operators used for patterned layers: DIAG ``kx``/``ky``,
        or the DENSE stretched operators under a lateral PML.
    modesolver : str
        Resolved ``Config.modesolver``: ``"matexp"`` under a PML and
        ``"eig"`` otherwise when the config leaves it ``None``.
    W0 : Block2x2
        Background E-mode matrix (identity for vacuum).
    V0 : Block2x2
        Background H-mode matrix computed from vacuum dispersion.
    background : Background
        ``W0``/``V0``/``wvl`` bundled into the reference every
        :class:`~metarcwa.solver.layersolver.operator.LayerOperator` is
        assembled against; passed to ``op.smatrix()``/``op.transfer()``.
    """

    def __init__(self, config: Config, wvl: torch.Tensor,
                 kx: torch.Tensor, ky: torch.Tensor,
                 m_flat: torch.Tensor, n_flat: torch.Tensor,
                 tvf=None, K: Tuple[Block, Block] | None = None):
        """
        Parameters
        ----------
        config : Config
            Solver hyperparameters.
        wvl : torch.Tensor
            Free-space wavelengths, shape ``[N_wvl]``; stored aligned with
            the batch axes of ``kx``.
        kx : torch.Tensor
            In-plane x-wavevectors, shape ``[*S, Nh]`` with the sweep batch
            ``S``, wavelength first (``[N_wvl, N_theta, N_phi]`` from the
            solver).
        ky : torch.Tensor
            In-plane y-wavevectors, shape ``[*S, Nh]``.
        m_flat : torch.Tensor
            Integer harmonic indices along a1, shape ``[Nh]``.
        n_flat : torch.Tensor
            Integer harmonic indices along a2, shape ``[Nh]``.
        tvf : TVF or None, optional
            Configured TVF instance for Li-factorization.  Pass ``None``
            (default) to use the plain Laurent convolution rule.
        K : tuple of Block, optional
            Stretched wavevector operators ``(K̃x, K̃y)`` of a lateral PML
            (see :func:`~metarcwa.solver.pml.stretched_k`). ``None``
            (default) uses DIAG ``kx``, ``ky``.
        """
        self.config  = config
        self.kx      = kx
        self.wvl     = self.align_wavelength(wvl)
        self.ky      = ky
        self.m_flat  = m_flat
        self.n_flat  = n_flat
        self.tvf     = tvf
        self.stretched = K is not None
        self.Kx, self.Ky = K if K is not None else (Block(Block.DIAG, kx), Block(Block.DIAG, ky))
        self.modesolver = config.modesolver or ("matexp" if self.stretched else "eig")
        self.W0, self.V0 = self._prepare_vacuum()
        self._uniform_basis = self._prepare_uniform_basis()
        self.background = Background(self.W0, self.V0, self.wvl)

    def _prepare_vacuum(self) -> Tuple[Block2x2, Block2x2]:
        """Compute the vacuum background mode matrices W0 = I and V0.

        Called once at construction.  Uses ε = 1 (vacuum) with the same
        ``kx``/``ky`` grid as the rest of the stack. Regularized by
        ``config.grazing_eps_reg`` — the lossless reference is otherwise
        itself exactly grazing whenever a harmonic's specular in-plane
        wavevector reaches unit magnitude (see :func:`_regularize_eps`).
        """
        eps = torch.ones(self.kx.shape[0], dtype=self.kx.dtype, device=self.kx.device)
        eps = _regularize_eps(eps, self.config.grazing_eps_reg)
        _, V0 = homogeneous_modes(eps, self.kx, self.ky)
        return V0.eye_like(), V0

    def prepare(self, element: HomogeneousLayer | PatternedLayer | MediumSpec
                ) -> LayerOperator:
        """
        Solve the modal eigenproblem for a single stack element (expensive).

        Dispatches to :meth:`_homogeneous`, :meth:`_patterned`, or
        :meth:`_medium` depending on the element type. The returned
        :class:`LayerOperator` is pure data — reuse it across multiple
        :meth:`smatrix` calls (e.g. a thickness sweep) instead of calling
        ``prepare`` again.

        Parameters
        ----------
        element : HomogeneousLayer or PatternedLayer or MediumSpec
            The layer or medium specification to solve.

        Returns
        -------
        op : LayerOperator
            Precomputed modal solution; pass to :meth:`smatrix` to assemble
            the S-matrix.
        """
        if isinstance(element, HomogeneousLayer):
            return self._homogeneous(element)
        elif isinstance(element, PatternedLayer):
            return self._patterned(element)
        elif isinstance(element, MediumSpec):
            return self._medium(element)
        else:
            raise TypeError(
                f"element must be HomogeneousLayer, PatternedLayer, or "
                f"MediumSpec, but got {type(element)}"
            )

    def smatrix(self, op: LayerOperator, left: bool = True) -> Block2x2:
        """
        Assemble the S-matrix from a prepared operator (cheap for the "eig"
        modesolver; see the module docstring's note on "matexp").

        Delegates to the operator itself — ``op.smatrix(self.background,
        left)`` — since different operator families (``ModalOperator``,
        ``TransferOperator``) assemble it differently (modal boundary
        matching + propagation vs. a sliced matrix exponential). See
        ``operator.py`` for the shared contract.

        Parameters
        ----------
        op : LayerOperator
            Result of :meth:`prepare`.
        left : bool, optional
            For semi-infinite media only: ``True`` (default) treats the
            medium as the left (input) semi-infinite region; ``False``
            treats it as the right (output) semi-infinite region. Has no
            effect for finite layers.

        Returns
        -------
        S : Block2x2
            S-matrix of the element; compose successive elements with
            ``S1.star(S2)`` (Redheffer star product).
        """
        return op.smatrix(self.background, left)

    def run(self, element: HomogeneousLayer | PatternedLayer | MediumSpec,
            left: bool = True) -> Block2x2:
        """
        Compute the S-matrix for a single stack element.

        Convenience wrapper equivalent to ``smatrix(prepare(element), left)``.
        Prefer calling :meth:`prepare` once and :meth:`smatrix` repeatedly
        when the same element is run more than once (e.g. spectral sweeps
        or thickness-only optimization at fixed geometry).

        Parameters
        ----------
        element : HomogeneousLayer or PatternedLayer or MediumSpec
            The layer or medium specification to solve.
        left : bool, optional
            For ``MediumSpec`` only: ``True`` (default) treats the medium
            as the left (input) semi-infinite region;  ``False`` treats it
            as the right (output) semi-infinite region.  Has no effect for
            layer types.

        Returns
        -------
        S : Block2x2
            S-matrix of the element; compose successive elements with
            ``S1.star(S2)`` (Redheffer star product).
        """
        return self.smatrix(self.prepare(element), left)

    def _homogeneous(self, layer: HomogeneousLayer) -> LayerOperator:
        """
        Solve the modes of a homogeneous layer using closed-form modes.
        """
        medium = layer.medium
        if isinstance(medium, IsotropicMediumSpec):
            eps = _regularize_eps(medium.eps, self.config.grazing_eps_reg)
            if self.stretched:
                lam, W, V = self._stretched_uniform_modes(eps)
            else:
                lam, V = homogeneous_modes(eps, self.kx, self.ky)
                W      = V.eye_like()
        else:
            raise NotImplementedError(
                f"Homogeneous solver not implemented for {type(medium)}"
            )
        return ModalOperator(lam, W, V, layer.thickness)

    def _prepare_uniform_basis(self) -> Tuple[torch.Tensor, torch.Tensor] | None:
        """Shared eigenbasis of every uniform medium under a lateral PML.

        When ``K̃x`` and ``K̃y`` commute, a uniform medium has
        ``P Q = (K̃x² + K̃y² − ε) ⊗ I₂`` (``P = Q₀/ε`` and
        ``Q₀² = ε (K̃x² + K̃y² − ε) ⊗ I₂``), so all uniform media share the
        eigenvectors ``X`` of ``K̃x² + K̃y²`` and only ``λ² = μ − ε`` depends
        on the medium. One ``Nh`` eigendecomposition here replaces one
        ``2Nh`` eigendecomposition per homogeneous layer and half-space.

        ``K̃x``, ``K̃y`` commute for a rectangular truncation (they act on
        different harmonic indices) and whenever only one axis has a PML
        (the other ``K`` is diagonal and constant within each block of the
        stretched one). With a circular truncation and a PML on both axes
        they do not; ``None`` is returned and each medium is solved on its
        own (:meth:`_stretched_uniform_modes`).

        Returns
        -------
        (mu, X) or None
            Eigenvalues ``[..., Nh]`` and eigenvectors ``[..., Nh, Nh]`` of
            ``K̃x² + K̃y²``.
        """
        if not self.stretched:
            return None
        both_axes = self.Kx.kind == Block.DENSE and self.Ky.kind == Block.DENSE
        if both_axes and self.config.truncation != "rectangular":
            return None
        Nh = self.m_flat.shape[0]
        M = (self.Kx @ self.Kx + self.Ky @ self.Ky).to(Block.DENSE, Nh).data
        if self.config.eigsolver_stable:
            return Eig.apply(M)
        return torch.linalg.eig(M)

    def _stretched_uniform_modes(self, eps: torch.Tensor
                                 ) -> Tuple[torch.Tensor, Block2x2, Block2x2]:
        """Modes of a uniform medium under a lateral PML.

        The stretched ``K̃`` is dense, so the closed form of
        :func:`homogeneous_modes` does not apply. With the shared basis
        (:meth:`_prepare_uniform_basis`) the modes are
        ``W = diag(X, X)``, ``λ² = μ − ε``, ``V = Q₀ W diag(1/λ)``, with the
        same branch selection and ``1/λ`` regularization as
        :func:`eigsolver`. Without it (``K̃x``, ``K̃y`` do not commute),
        ``P = Q₀/ε`` and ``Q₀`` are built with ε as a SCALAR block and
        solved by :func:`eigsolver`.
        """
        eps = to_complex(eps)
        eps = eps.reshape(*eps.shape, *([1] * (self.kx.ndim - 1 - eps.ndim)))
        eps_block = Block(Block.SCALAR, eps)
        Q = compute_Q0(self.Kx, self.Ky, eps_block)
        if self._uniform_basis is None:
            P = compute_P(self.Kx, self.Ky, eps_block)
            return eigsolver(P, Q, self.config.eigsolver_stable)

        mu, X = self._uniform_basis
        Nh = mu.shape[-1]
        lam_half = _branch_select(torch.sqrt(mu - eps[..., None]))
        lam = torch.cat([lam_half, lam_half], dim=-1)             # [..., 2Nh]
        Xb = Block(Block.DENSE, X)
        zero = Block.zeros(device=X.device, dtype=X.dtype)
        W = Block2x2(Xb, zero, zero, Xb)
        V = Q @ W @ _lam_inv_block(lam, Nh)
        return lam, W, V

    def _patterned(self, layer: PatternedLayer) -> LayerOperator:
        """Solve a patterned layer via ``Config.modesolver`` ("eig" or
        "matexp").

        Builds the permittivity grid from ``medium_solid`` and ``medium_void``
        weighted by ``pattern``, computes P and Q operators via
        :func:`compute_isotropic` (shared by both modesolvers — same TVF
        correction, same convolution matrices), then dispatches:

          "eig"    → :func:`eigsolver` → :class:`ModalOperator`
          "matexp" → :class:`~metarcwa.solver.layersolver.matexpsolver.TransferOperator`
                     (no eigendecomposition; P/Q and a cheap modal-exponent
                     bound are carried directly, exponentiated at
                     ``smatrix()`` time). Also builds a per-layer "gap medium"
                     ``Background`` (``Config.matexp_gap``) that
                     ``TransferOperator.smatrix()`` references its slices to
                     instead of the shared vacuum ``self.background`` — see
                     that method's docstring.
        """
        medium_solid = layer.medium_solid
        medium_void  = layer.medium_void

        if isinstance(medium_solid, IsotropicMediumSpec) and \
                isinstance(medium_void, IsotropicMediumSpec):
            eps_void = medium_void.eps     # [*B]
            eps_grid, eps_inv_grid, pattern = self.eps_grid(layer)

            if self.tvf is not None:
                # TVF is geometry-only (detached, sign/scale-invariant in the A-blocks):
                # computed once per distinct pattern of the batch G, not per
                # wavelength/angle, then gathered back onto the eps_grid layout.
                ny, nx = pattern.shape[-2:]
                flat = pattern.detach().reshape(-1, ny * nx)
                uniq, inv = torch.unique(flat, dim=0, return_inverse=True)
                Tx, Ty = self.tvf.compute(uniq.reshape(-1, ny, nx))     # [U, Ny, Nx]
                tvf_fields = tuple(t[inv].reshape(pattern.shape) for t in (Tx, Ty))
            else:
                tvf_fields = None

            P, Q, eps_conv, qfact = compute_isotropic(
                eps_grid, self.m_flat, self.n_flat,
                self.Kx, self.Ky, tvf_fields,
                return_parts=True, epsilon_inv_grid=eps_inv_grid,
            )
            # PML scattered-field formulation: keep what the layer's source
            # vector is built from (metarcwa.solver.scattered), so run() does
            # not rebuild the eps grid or [[eps]].
            source = None
            if self.stretched and self.config.pml_formulation == "scattered":
                eps_void_reg = _regularize_eps(self.align_wavelength(eps_void)[..., None, None],
                                               self.config.grazing_eps_reg)
                source = SourceData(d_eps=to_complex(eps_grid) - eps_void_reg,
                                    eps_conv=eps_conv, qfact=qfact)
            if self.modesolver == "eig":
                if self.config.checkpoint_eig:
                    lam, W, V = checkpoint(
                        eigsolver, P, Q, self.config.eigsolver_stable,
                        use_reentrant=False,
                    )
                else:
                    lam, W, V = eigsolver(P, Q, self.config.eigsolver_stable)
                if source is not None:
                    Phi = Block2x2(W, W, V, -V).to_dense(self.m_flat.shape[0])
                    source = replace(source, phi_lu=torch.linalg.lu_factor(Phi))
                return ModalOperator(lam, W, V, layer.thickness, source=source,
                                     tvf_fields=tvf_fields)
            elif self.modesolver == "matexp":
                # Cheap upper bound on the modal exponent, no eigenvalues
                # needed: lam^2 ~ kx^2 + ky^2 - eps for the isotropic system,
                # so max|lam| <~ sqrt(max(kx^2+ky^2) + max|eps|). Detached —
                # only sizes the auto slice count (matexpsolver.slice_count),
                # never enters autograd.
                Nh = self.m_flat.shape[0]
                if self.stretched:
                    # Dense K̃: bound its spectral radius by the inf-norm
                    # (max row sum); a DIAG axis reduces to max|k|.
                    kxy2_max = sum(
                        (K.data.detach().abs().sum(-1) if K.kind == Block.DENSE
                         else K.data.detach().abs()).amax() ** 2
                        for K in (self.Kx, self.Ky)
                    )
                else:
                    kxy2_max = (self.kx.detach().abs() ** 2
                                + self.ky.detach().abs() ** 2).amax()
                eps_max = eps_grid.detach().abs().amax().to(kxy2_max.dtype)
                lam_bound = torch.sqrt(kxy2_max + eps_max)

                # The gap medium each slice's S-matrix is referenced to
                # (Config.matexp_gap) -- built from the *undetached* eps_grid
                # (separately from lam_bound's detached copy above) so eps_gap
                # stays differentiable w.r.t. eps_solid/eps_void/pattern; the
                # sandwich in TransferOperator.smatrix() is exact for any gap
                # choice, so this only affects conditioning, not the gradient
                # of the physical result.
                if self.config.matexp_gap == "vacuum":
                    gap_background = self.background
                else:
                    # eps_grid may still be real here if grazing_eps_reg==0
                    # (the only case _regularize_eps is a no-op); .imag below
                    # requires complex, so promote unconditionally first --
                    # matches what compute_isotropic does internally anyway.
                    eps_grid_c = to_complex(eps_grid)
                    if self.config.matexp_gap == "mean":
                        eps_gap = eps_grid_c.mean(dim=(-2, -1))
                    else:  # "max"
                        eps_gap = (eps_grid_c.real.amax(dim=(-2, -1))
                                   + 1j * eps_grid_c.imag.amax(dim=(-2, -1)))
                    eps_gap = _regularize_eps(eps_gap, self.config.grazing_eps_reg)
                    _, Vg = homogeneous_modes(eps_gap[..., None], self.kx, self.ky)
                    gap_background = Background(Vg.eye_like(), Vg, self.wvl)

                return TransferOperator(
                    P, Q, Nh, lam_bound, self.config,
                    gap_background=gap_background, thickness=layer.thickness,
                    source=source, tvf_fields=tvf_fields,
                )
            else:
                raise NotImplementedError(
                    f"modesolver '{self.modesolver}' is not supported. "
                    "Currently 'eig' and 'matexp' are implemented."
                )
        else:
            raise NotImplementedError(
                f"Patterned solver not implemented for "
                f"({type(medium_solid)}, {type(medium_void)})"
            )

    def eps_grid(self, layer: PatternedLayer) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Regularized grids of ``eps`` and ``1/eps`` of an isotropic patterned layer.

        ``Config.grazing_eps_reg`` is applied to ``eps_solid`` and ``eps_void``
        before blending. Both grids are pixel averages: where
        ``0 < pattern < 1`` the second is not the reciprocal of the first.

        Returns
        -------
        eps_grid : torch.Tensor
            ``eps_solid * pattern + eps_void * (1 - pattern)``,
            ``[*G, N_wvl, 1, 1, Ny, Nx]`` for a pattern ``[*G, Ny, Nx]`` (one
            singleton per batch axis of ``kx`` after the wavelength).
        eps_inv_grid : torch.Tensor
            ``pattern / eps_solid + (1 - pattern) / eps_void``, same shape.
        pattern : torch.Tensor
            The pattern cast to ``config.dtype`` and the solver device,
            ``[*G, 1, 1, 1, Ny, Nx]``.
        """
        medium_solid, medium_void = layer.medium_solid, layer.medium_void
        if not (isinstance(medium_solid, IsotropicMediumSpec)
                and isinstance(medium_void, IsotropicMediumSpec)):
            raise NotImplementedError(
                f"Patterned solver not implemented for "
                f"({type(medium_solid)}, {type(medium_void)})"
            )
        # shape_fn output is built fresh at spec() time, so Model.to() can't
        # cast it — align with the solver's dtype/device here (no-op if equal).
        pattern = align_pattern(layer.pattern.to(dtype=self.config.dtype, device=self.kx.device),
                                self.kx.ndim - 1)
        eps_solid, eps_void = (
            _regularize_eps(self.align_wavelength(m.eps)[..., None, None], self.config.grazing_eps_reg)
            for m in (medium_solid, medium_void))
        eps_grid = eps_solid * pattern + (1 - pattern) * eps_void
        eps_inv_grid = pattern / eps_solid + (1 - pattern) / eps_void
        return eps_grid, eps_inv_grid, pattern

    def align_wavelength(self, t: torch.Tensor) -> torch.Tensor:
        """Per-wavelength ``[N_wvl]`` tensor on the wavelength axis of the
        sweep batch of ``kx`` (``[N_wvl, 1, 1]`` from the solver)."""
        return align_wavelength(t, self.kx.ndim - 1)

    def _medium(self, medium: MediumSpec) -> LayerOperator:
        """Solve the modes of a semi-infinite medium.

        Parameters
        ----------
        medium : MediumSpec
            The semi-infinite medium specification.
        """
        if isinstance(medium, IsotropicMediumSpec):
            eps = _regularize_eps(medium.eps, self.config.grazing_eps_reg)
            if self.stretched:
                lam, W, V = self._stretched_uniform_modes(eps)
            else:
                lam, V = homogeneous_modes(eps, self.kx, self.ky)
                W      = V.eye_like()
        else:
            raise NotImplementedError(
                f"Medium solver not implemented for {type(medium)}"
            )
        return ModalOperator(lam, W, V, thickness=None)
