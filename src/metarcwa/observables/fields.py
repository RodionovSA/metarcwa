# metarcwa/observables/fields.py
"""
FieldObservables — fields anywhere in the stack
================================================

:class:`FieldObservables` wraps a :class:`~metarcwa.solver.base.FieldSolution`
(gap amplitudes from ``run(prepared, fields=True)``) and evaluates the field
at any set of depths ``z``.

Coordinates: ``z = 0`` is the interface between the incidence half-space and
the first layer; the layers follow in order, so layer ``i`` (``ops`` index
``i``) spans ``[z_{i-1}, z_i]`` with ``z_i`` the cumulative thickness
(:attr:`FieldObservables.interfaces`). ``z < 0`` is the incidence half-space,
``z >= z_L`` the transmission half-space. In-plane, every real-space result
is on the pattern grid ``(Config.ny, Config.nx)``: pixel ``(j, i)`` sits at
``r = (i / nx) a1 + (j / ny) a2``. Cuts and points are given by grid indices.

Shapes start with the batch ``*B = [*G, N_wl, N_theta, N_phi]``: the
geometry batch of the patterns, then the source sweep (see
:mod:`metarcwa.observables.base`).

Components are ``Ex, Ey, Ez, Hx, Hy, Hz`` where ``H`` is the normalized
magnetic field ``U`` (``H_SI = j sqrt(eps0/mu0) U``). The last axis of every
result is the excitation (unit s, p incident wave) unless an
``excitation=(a_s, a_p)`` is given, which is contracted with it.

Under the PML scattered-field formulation the solution holds the scattered
field; ``which="total"`` (default) adds the background (incident) field of
:class:`~metarcwa.solver.background.BackgroundField`, ``"scattered"`` and
``"background"`` return one part. In real space the background is evaluated
exactly (a plane wave per layer); in :meth:`FieldObservables.fourier` it is
represented by the harmonics of ``exp(j k_par . r)`` on the grid, exact when
the incident wave has no tilt along a PML axis.

Everything that does not depend on ``z`` (an element's mode amplitudes, the
factorized ``[[eps]]`` of a patterned layer) is computed the first time the
element is evaluated and cached; the ``z``-dependent part is evaluated for
all requested depths of an element in one batched call. Real space uses
``ifft2`` for full ``xy`` planes and a direct sum over harmonics for grid rows,
columns and pixels, so no full plane is built for a cut.

``reconstruct="continuous"`` rebuilds ``Ex``, ``Ey`` in layers with a TVF
factorization from ``E_T`` and ``D_N``, the parts continuous across material
edges, instead of summing the Fourier series of the discontinuous normal ``E``.
"""

from __future__ import annotations

from typing import Sequence

import torch

from metarcwa._dtypes import to_complex
from metarcwa.model.layer import PatternedLayer
from metarcwa.observables.base import Observables
from metarcwa.solver.base import FieldSolution
from metarcwa.solver.blockmatrix import apply_vec
from metarcwa.solver.convolution import convolution_matrix
from metarcwa.solver import scattered
from metarcwa.solver.fields import (continuous_parts, longitudinal, modal_coefficients,
                                    modal_field, modal_particular, normal_projector,
                                    specular_index, transfer_field, transfer_slices)
from metarcwa.solver.layersolver._modes import _regularize_eps
from metarcwa.solver.layersolver.matexpsolver import TransferOperator
from metarcwa.solver.layersolver.operator import ModalOperator

COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
_WHICH = ("total", "scattered", "background")
_RECONSTRUCT = ("fourier", "continuous")
_GROUPS = {"all": COMPONENTS, "E": COMPONENTS[:3], "H": COMPONENTS[3:],
           "tangential": ("Ex", "Ey", "Hx", "Hy")}
#: Row of each tangential component in psi = (Sx, Sy, Ux, Uy).
_TANGENTIAL_ROW = {"Ex": 0, "Ey": 1, "Hx": 2, "Hy": 3}


def _components(components: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(components, str):
        comps = _GROUPS.get(components, (components,))
    else:
        comps = tuple(components)
    bad = [c for c in comps if c not in COMPONENTS]
    if bad:
        raise ValueError(f"unknown field components {bad}; use {COMPONENTS} or {tuple(_GROUPS)}")
    return comps


class FieldObservables(Observables):
    """Field observables built from a :class:`FieldSolution`.

    Superset of :class:`Observables` (reflection/transmission stay
    available).

    Attributes
    ----------
    fields : FieldSolution
        The solution the fields are evaluated from.
    """

    def __init__(self, fields: FieldSolution):
        super().__init__(fields.modal)
        self.fields = fields
        self._coeffs: dict[int, tuple] = {}
        self._eps: dict[int, object] = {}
        self._fact: dict[int, tuple | None] = {}

    # -- geometry -------------------------------------------------------------

    @property
    def interfaces(self) -> torch.Tensor:
        """Positions ``z_0 = 0, z_1, …, z_L`` of the element boundaries."""
        ops = self.modal.prepared.ops
        z0 = torch.zeros((), dtype=self.modal.prepared.layersolver.kx.dtype,
                         device=self.fields.excitation.device)
        return torch.stack([z0, *(z0 + torch.as_tensor(op.thickness) for op in ops[1:-1])]).cumsum(0)

    @property
    def _k0(self) -> torch.Tensor:
        """``2 pi / wavelength`` on the sweep's wavelength axis, ``[N_wl, 1, 1]``."""
        return 2 * torch.pi / self.modal.prepared.layersolver.wvl

    @property
    def _batch(self) -> torch.Size:
        """Full batch ``[*G, N_wl, N_theta, N_phi]`` (the excitation has no ``G``)."""
        fs = self.fields
        return torch.broadcast_shapes(*(t.shape[:-2] for t in (fs.excitation, fs.reflected,
                                                               fs.transmitted)))

    # -- per-element data --------------------------------------------------

    def _gap_psi(self, k: int) -> torch.Tensor:
        bg = self.modal.prepared.layersolver.background
        ap, am = self.fields.a_plus[k], self.fields.a_minus[k]
        return torch.cat(torch.broadcast_tensors(apply_vec(bg.W0, ap + am),
                                                 apply_vec(bg.V0, ap - am)), dim=-2)

    def _element_coefficients(self, k: int) -> tuple:
        """``z``-independent data of element ``k`` (cached).

        ``(b_plus, b_minus, z_minus, q, src)`` for an eigenmode element and
        ``(h, psi_slices, src)`` for a matrix-exponential layer; ``src`` (the
        scattered-field source) and ``q = Phi^-1 f`` are ``None`` without one.
        """
        if k in self._coeffs:
            return self._coeffs[k]
        fs = self.fields
        prepared = self.modal.prepared
        ls, spec, ops = prepared.layersolver, prepared.model_spec, prepared.ops
        op = ops[k]
        bg = self.modal.background
        if k == 0:
            out = (None if bg is not None else fs.excitation, fs.reflected, 0.0, None, None)
        elif k == len(ops) - 1:
            out = (fs.transmitted, None, 0.0, None, None)
        else:
            src = None
            if bg is not None and getattr(op, "source", None) is not None:
                src = scattered.layer_source(op.source, k, bg, ls.Kx, ls.Ky, spec.pml,
                                             spec.a1, spec.a2, ls.m_flat, ls.n_flat)
            psi_L, psi_R = self._gap_psi(k - 1), self._gap_psi(k)
            if isinstance(op, ModalOperator):
                bp, bm = modal_coefficients(op.W, op.V, psi_L, psi_R)
                q = None if src is None else scattered.phi_solve(op, src.f)
                out = (bp, bm, op.thickness, q, src)
            elif isinstance(op, TransferOperator):
                out = (*transfer_slices(op, psi_L, psi_R, ls.wvl, src), src)
            else:
                raise NotImplementedError(f"fields inside {type(op).__name__} are not supported")
        self._coeffs[k] = out
        return out

    def _element_psi(self, k: int, z: torch.Tensor) -> torch.Tensor:
        """Tangential field of element ``k`` at local depths ``z``, ``[*B', Nz, 4Nh, 2]``."""
        op = self.modal.prepared.ops[k]
        data = self._element_coefficients(k)
        if isinstance(op, TransferOperator):
            h, psi_slices, src = data
            return transfer_field(op, h, psi_slices, self._k0, z, src)
        b_plus, b_minus, z_minus, q, src = data
        k0 = self._k0
        psi = modal_field(op.lam, op.W, op.V, b_plus, b_minus, z_minus, k0, z)
        if q is not None:
            psi = psi + modal_particular(op.lam, op.W, op.V, q, src.lam_bg, op.thickness, k0, z)
        return psi

    def _lu_solver(self, conv: torch.Tensor):
        """``v -> conv^-1 v`` for a ``[*E, Nh, Nh]`` matrix, ``v`` ``[*B, Nh, M]``."""
        # Batch dims are added before factorizing: lu_solve gives wrong
        # results on reshaped LU factors (column-major strides).
        lead = len(self._batch)
        conv = conv.reshape(*([1] * (lead - (conv.ndim - 2))), *conv.shape)
        LU, piv = torch.linalg.lu_factor(conv)

        def solve(v):
            batch = torch.broadcast_shapes(LU.shape[:-2], v.shape[:-2])
            return torch.linalg.lu_solve(LU.expand(*batch, *LU.shape[-2:]),
                                         piv.expand(*batch, piv.shape[-1]),
                                         v.expand(*batch, *v.shape[-2:]).to(LU.dtype))
        return solve

    def _element_spec(self, k: int):
        spec = self.modal.prepared.model_spec
        if k == 0:
            return spec.incidence
        return spec.transmission if k == len(self.modal.prepared.ops) - 1 else spec.layers[k - 1]

    def _eps_solve(self, k: int):
        """``v -> [[eps]]^-1 v`` of element ``k`` (factorization cached)."""
        if k in self._eps:
            return self._eps[k]
        ls = self.modal.prepared.layersolver
        element = self._element_spec(k)
        if isinstance(element, PatternedLayer):
            source = getattr(self.modal.prepared.ops[k], "source", None)
            if source is not None:
                conv = source.eps_conv.data
            else:
                conv = convolution_matrix(to_complex(ls.eps_grid(element)[0]), ls.m_flat, ls.n_flat)
            solve = self._lu_solver(conv)
        else:
            eps = _regularize_eps(getattr(element, "medium", element).eps, ls.config.grazing_eps_reg)
            eps = ls.align_wavelength(eps)
            lead = len(self._batch)

            def solve(v):
                return v / eps.reshape(eps.shape + (1,) * (v.ndim - lead))
        self._eps[k] = solve
        return solve

    def _factorization(self, k: int):
        """``(projector, [[1/eps]]^-1 solve, 1/eps grid [*B', ny, nx])`` of a layer
        with a TVF factorization (cached), ``None`` for any other element."""
        if k in self._fact:
            return self._fact[k]
        tvf = getattr(self.modal.prepared.ops[k], "tvf_fields", None)
        out = None
        if tvf is not None:
            ls = self.modal.prepared.layersolver
            eps_inv = to_complex(ls.eps_grid(self._element_spec(k))[1])   # [*G, N_wl, 1, 1, ny, nx]
            inv = convolution_matrix(eps_inv, ls.m_flat, ls.n_flat)
            out = (normal_projector(tvf, ls.m_flat, ls.n_flat), self._lu_solver(inv), eps_inv)
        self._fact[k] = out
        return out

    def _element_fields(self, k: int, z: torch.Tensor, comps: tuple[str, ...]) -> torch.Tensor:
        """Harmonics of ``comps`` in element ``k`` at local ``z``, ``[*B, Nz, C, Nh, 2]``
        (the scattered field under the scattered-field formulation)."""
        psi = self._element_psi(k, z)                                 # [*B', Nz, 4Nh, ncol]
        psi = psi.expand(*self._batch, *psi.shape[-3:])
        Nz, n4, ncol = psi.shape[-3:]
        Nh = n4 // 4
        out = {c: psi[..., _TANGENTIAL_ROW[c] * Nh:(_TANGENTIAL_ROW[c] + 1) * Nh, :]
               for c in comps if c in _TANGENTIAL_ROW}
        if "Ez" in comps or "Hz" in comps:
            ls = self.modal.prepared.layersolver
            flat = psi.movedim(-3, -2).reshape(*psi.shape[:-3], n4, Nz * ncol)
            ez_source = None
            src = self._element_coefficients(k)[-1]
            if "Ez" in comps and src is not None:
                # [[eps]] Ez_s = j (Ky Ux - Kx Uy)_s - [[Delta eps]] Ez_inc
                ez_inc = self._background_element(k, z, ("Ez",))[..., 0, :]   # [*B, Nz, ncol]
                ez_source = src.g * ez_inc.reshape(*ez_inc.shape[:-2], 1, Nz * ncol)
            sz, uz = longitudinal(flat, ls.Kx, ls.Ky, self._eps_solve(k),
                                  want_ez="Ez" in comps, want_hz="Hz" in comps,
                                  ez_source=ez_source)
            for name, v in (("Ez", sz), ("Hz", uz)):
                if v is not None:
                    out[name] = v.reshape(*v.shape[:-1], Nz, ncol).movedim(-2, -3)
        return torch.stack([out[c] for c in comps], dim=-3)

    def _background_element(self, k: int, z: torch.Tensor, comps: tuple[str, ...]) -> torch.Tensor:
        """Background (incident) field of element ``k`` at local ``z``, ``[*B, Nz, C, 2]``."""
        bg = self.modal.background
        ops = self.modal.prepared.ops
        rows = [COMPONENTS.index(c) for c in comps]
        plus, minus = bg.waves(k)                                     # [*B, 6, 2]
        mz = (bg.lam[k] * 2 * torch.pi / bg.wavelength)[..., None]    # [*B, 1]
        w = plus[..., None, rows, :] * torch.exp(mz * z)[..., None, None]
        if k < len(ops) - 1:                    # the transmission half-space has no backward wave
            z_ref = ops[k].thickness if k > 0 else 0.0
            w = w + minus[..., None, rows, :] * torch.exp(-mz * (z - z_ref))[..., None, None]
        return w.expand(*self._batch, *w.shape[-3:])

    # -- harmonics ------------------------------------------------------------

    def _check_which(self, which: str) -> None:
        if which not in _WHICH:
            raise ValueError(f"which must be one of {_WHICH}, got {which!r}")
        if which != "total" and self.modal.background is None:
            raise ValueError(f"which={which!r} needs the PML scattered-field formulation")

    def _by_element(self, z, fn, dim: int) -> torch.Tensor:
        """Evaluate ``fn(k, z_local, idx)`` (``idx``: positions in ``z``) per element and reassemble in ``z`` order
        along the depth axis ``dim``."""
        bounds = self.interfaces
        z = torch.as_tensor(z, dtype=bounds.dtype, device=bounds.device).reshape(-1)
        elem = torch.bucketize(z.detach(), bounds.detach(), right=True)
        starts = torch.cat([bounds[:1], bounds])                     # element k starts at starts[k]
        pieces, order = [], []
        for k in torch.unique(elem).tolist():
            idx = (elem == k).nonzero(as_tuple=True)[0]
            pieces.append(fn(k, z[idx] - starts[k], idx))
            order.append(idx)
        out = torch.cat(pieces, dim=dim)
        return out.index_select(dim % out.ndim, torch.argsort(torch.cat(order)))

    def _background(self, z, comps) -> torch.Tensor:
        """Background field amplitudes at depths ``z``, ``[*B, Nz, C, 2]``."""
        return self._by_element(z, lambda k, zl, idx: self._background_element(k, zl, comps), -3)

    def fourier(self, z, components: str | Sequence[str] = "all",
                which: str = "total") -> torch.Tensor:
        """Field harmonics at depths ``z``.

        Parameters
        ----------
        z : torch.Tensor or float
            Absolute depths (flattened), same length unit as the wavelength.
        components : str or sequence of str, default "all"
            Components (``"Ex"``, …, ``"Hz"``) or a group (``"all"``,
            ``"E"``, ``"H"``, ``"tangential"``). ``Ez`` needs a
            ``[[eps]]^-1`` solve and is only computed when requested.
        which : {"total", "scattered", "background"}, default "total"
            Scattered-field formulation only (otherwise only ``"total"``):
            which part of the field (see the module docstring).

        Returns
        -------
        torch.Tensor
            ``[*B, Nz, C, Nh, 2]``: depth, component, harmonic, excitation.
        """
        comps = _components(components)
        self._check_which(which)
        out = 0
        if which != "background":
            out = self._by_element(z, lambda k, zl, idx: self._element_fields(k, zl, comps), -4)
        if which != "scattered" and self.modal.background is not None:
            out = out + self._background(z, comps)[..., None, :] * self._grid_phase_harmonics()
        return out

    def continuous_fourier(self, z, which: str = "total") -> tuple[torch.Tensor, torch.Tensor]:
        """Harmonics of the in-plane ``E`` parts continuous across material edges.

        ``E_T = E - [[N N^H]] E`` and ``D_N = [[1/eps]]^-1 [[N N^H]] E`` in layers
        with a TVF factorization, so that in real space
        ``E(r) = E_T(r) + D_N(r) / eps(r)``; ``E_T = (Ex, Ey)`` and ``D_N = 0`` in
        every other element. Built from :meth:`fourier`, so under the
        scattered-field formulation the background enters as the grid harmonics of
        ``exp(j k_par . r)``.

        Parameters
        ----------
        z : torch.Tensor or float
            Absolute depths.
        which : {"total", "scattered", "background"}, default "total"
            As in :meth:`field_xy`: the split is of the total field;
            ``"scattered"`` is it minus the background (subtracted from ``E_T``),
            ``"background"`` is not split (``D_N = 0``).

        Returns
        -------
        e_t, d_n : torch.Tensor
            ``[*B, Nz, 2, Nh, 2]`` each: depth, component (x, y), harmonic,
            excitation.
        """
        self._check_which(which)
        if which == "background":
            e = self.fourier(z, ("Ex", "Ey"), "background")
            return e, torch.zeros_like(e)
        e_t, d_n = self._continuous_split(z, self.fourier(z, ("Ex", "Ey")))
        if which == "scattered":
            e_t = e_t - self.fourier(z, ("Ex", "Ey"), "background")
        return e_t, d_n

    def _continuous_split(self, z, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(E_T, D_N)`` harmonics of in-plane harmonics ``e`` ``[*B, Nz, 2, Nh, n]``
        at depths ``z`` (TVF layers; ``(e, 0)`` elsewhere)."""
        def split(k, zl, idx):
            h = e.index_select(-4, idx)
            fact = self._factorization(k)
            if fact is None:
                return torch.cat([h, torch.zeros_like(h)], -3)
            proj, inv_solve, _ = fact
            Nz, _, Nh, ncol = h.shape[-4:]
            flat = [h[..., i, :, :].movedim(-3, -2).reshape(*h.shape[:-4], Nh, Nz * ncol) for i in (0, 1)]
            parts = [v.reshape(*v.shape[:-1], Nz, ncol).movedim(-2, -3)
                     for v in continuous_parts(*flat, proj, inv_solve)]
            return torch.stack(parts, -3)

        out = self._by_element(z, split, -4)                           # [*B, Nz, 4, Nh, n]
        return out[..., :2, :, :], out[..., 2:, :, :]

    def _grid_phase_harmonics(self) -> torch.Tensor:
        """Harmonics of the incident in-plane phase on the grid, ``[*B, 1, 1, Nh, 1]``."""
        ls = self.modal.prepared.layersolver
        spec, bg = self.modal.prepared.model_spec, self.modal.background
        ph = scattered._grid_phase(spec.pml, bg.kx0, bg.ky0, 2 * torch.pi / bg.wavelength,
                                   spec.a1, spec.a2, ls.config.ny, ls.config.nx)
        g = torch.fft.fft2(ph, norm="forward")[..., ls.n_flat % ls.config.ny, ls.m_flat % ls.config.nx]
        return g[..., None, None, :, None]

    # -- real space ------------------------------------------------------------
    #
    # Real space is the pattern grid (Config.ny, Config.nx). ``pix`` selects
    # pixels: ``None`` is the full grid (ifft2), else index tensors ``(jj, ii)``
    # of shape [P] (direct sum over harmonics). With ``zipped`` pixel p is
    # evaluated at depth z[p] only.

    def _background_phase(self, x: torch.Tensor, y: torch.Tensor, bloch: bool) -> torch.Tensor:
        """In-plane phase of the background field at points ``(x, y)`` (any
        shape ``P``), ``[*B, *P]``: ``exp(j k0 (kx0 x + ky0 y))``, divided by
        the Bloch factor of the harmonics when ``bloch`` is off."""
        ls = self.modal.prepared.layersolver
        bg = self.modal.background
        kx, ky = bg.kx0, bg.ky0
        if not bloch:
            i0 = specular_index(ls.m_flat, ls.n_flat)
            kx, ky = kx - ls.kx[..., i0], ky - ls.ky[..., i0]
        k0 = 2 * torch.pi / bg.wavelength
        pad = (1,) * x.ndim
        arg = (k0 * kx).reshape(*kx.shape, *pad) * x + (k0 * ky).reshape(*ky.shape, *pad) * y
        return torch.exp(1j * arg)

    def _excite(self, t: torch.Tensor, excitation, ndim_after: int) -> torch.Tensor:
        """Contract the excitation axis (last) with ``(a_s, a_p)``."""
        if excitation is None:
            return t
        a = torch.as_tensor(excitation, device=t.device).to(t.dtype)
        a = a.reshape(*a.shape[:-1], *([1] * ndim_after), a.shape[-1])
        return (t * a).sum(-1)

    def _pixels_xy(self, pix):
        """Cartesian coordinates of the pixels, shape ``(ny, nx)`` or ``[P]``."""
        ls = self.modal.prepared.layersolver
        spec = self.modal.prepared.model_spec
        ny, nx = ls.config.ny, ls.config.nx
        dt, dev = self.interfaces.dtype, self.interfaces.device
        if pix is None:
            fi = (torch.arange(nx, dtype=dt, device=dev) / nx)[None, :]
            fj = (torch.arange(ny, dtype=dt, device=dev) / ny)[:, None]
        else:
            fi, fj = pix[1].to(dt) / nx, pix[0].to(dt) / ny
        return fi * spec.a1[0] + fj * spec.a2[0], fi * spec.a1[1] + fj * spec.a2[1]

    @staticmethod
    def _place(t: torch.Tensor, pix, zipped: bool) -> torch.Tensor:
        """Broadcast a per-pixel ``[*B, *S]`` tensor against a real-space result."""
        if pix is None:
            return t[..., None, None, :, :, None]
        return t[..., :, None, None] if zipped else t[..., None, None, :, None]

    @staticmethod
    def _place_amplitude(t: torch.Tensor, pix, zipped: bool) -> torch.Tensor:
        """Broadcast a per-depth ``[*B, Nz, C, n]`` tensor against a real-space result."""
        if pix is None:
            return t[..., None, None, :]
        return t if zipped else t[..., None, :]

    def _synth(self, h: torch.Tensor, pix, zipped: bool) -> torch.Tensor:
        """Harmonics ``[*B, Nz, C, Nh, n]`` to the pixels, without Bloch factor:
        ``[*B, Nz, C, ny, nx, n]``, ``[*B, Nz, C, P, n]`` or zipped ``[*B, P, C, n]``."""
        ls = self.modal.prepared.layersolver
        m, n = ls.m_flat, ls.n_flat
        ny, nx = ls.config.ny, ls.config.nx
        if pix is None:
            c = h.movedim(-1, -2)                                      # [..., ncol, Nh]
            g = torch.zeros(*c.shape[:-1], ny, nx, dtype=c.dtype, device=c.device)
            g[..., n % ny, m % nx] = c
            return torch.fft.ifft2(g, norm="forward").movedim(-3, -1)
        jj, ii = pix
        frac = ii[:, None].to(h.real.dtype) * m / nx + jj[:, None].to(h.real.dtype) * n / ny
        ph = torch.exp(2j * torch.pi * frac).to(h.dtype)               # [P, Nh]
        if zipped:
            return torch.einsum("...pchn,ph->...pcn", h, ph)
        return torch.einsum("...zchn,ph->...zcpn", h, ph)

    def _element_real(self, k: int, z: torch.Tensor, idx: torch.Tensor, comps: tuple[str, ...],
                      pix, zipped: bool, continuous: bool) -> torch.Tensor:
        """Real-space field of element ``k`` without the Bloch factor and the
        background part (the scattered field under the scattered formulation).

        With ``continuous`` and a factorized layer, ``Ex``/``Ey`` are rebuilt
        from the continuous parts, ``E = E_T + D_N / eps`` (:func:`continuous_parts`),
        of the total field.
        """
        if zipped:
            pix = (pix[0][idx], pix[1][idx])
        fact = self._factorization(k) if continuous else None
        in_plane = [c for c in comps if c in ("Ex", "Ey")]
        if fact is None or not in_plane:
            return self._synth(self._element_fields(k, z, comps), pix, zipped)
        cdim = -2 if zipped else (-4 if pix is None else -3)
        others = [c for c in comps if c not in in_plane]
        parts = {}
        if others:
            o = self._synth(self._element_fields(k, z, tuple(others)), pix, zipped)
            parts.update({c: o.select(cdim, i) for i, c in enumerate(others)})

        proj, inv_solve, eps_inv = fact
        inv_pix = self._place(eps_inv if pix is None else eps_inv[..., pix[0], pix[1]], pix, zipped)

        def split(h):                                               # [*B, Nz, 2, Nh, n] -> real space
            Nz, _, Nh, ncol = h.shape[-4:]
            flat = [h[..., i, :, :].movedim(-3, -2).reshape(*h.shape[:-4], Nh, Nz * ncol) for i in (0, 1)]
            etx, ety, dnx, dny = (v.reshape(*v.shape[:-1], Nz, ncol).movedim(-2, -3)
                                  for v in continuous_parts(*flat, proj, inv_solve))
            return (self._synth(torch.stack([etx, ety], -3), pix, zipped)
                    + self._synth(torch.stack([dnx, dny], -3), pix, zipped) * inv_pix)

        e = split(self._element_fields(k, z, ("Ex", "Ey")))
        if self.modal.background is not None:
            # The TVF relation holds for the total field, so the background is
            # split too: in the frame of its own in-plane wavevector it is the
            # single (0, 0) harmonic (exact for any tilt); the result is put
            # back with the exact phase, the plane wave itself removed.
            ls = self.modal.prepared.layersolver
            inc = self._background_element(k, z, ("Ex", "Ey"))       # [*B, Nz, 2, n]
            e0 = torch.zeros(ls.m_flat.shape[0], 1, dtype=inc.dtype, device=inc.device)
            e0[specular_index(ls.m_flat, ls.n_flat)] = 1
            X, Y = self._pixels_xy(pix)
            ph = self._place(self._background_phase(X, Y, False), pix, zipped)
            e = e + (split(inc[..., None, :] * e0) - self._place_amplitude(inc, pix, zipped)) * ph
        parts.update({"Ex": e.select(cdim, 0), "Ey": e.select(cdim, 1)})
        return torch.stack([parts[c] for c in comps], cdim)

    def _real(self, z, components, which: str, excitation, bloch: bool, reconstruct: str,
              pix=None, zipped: bool = False) -> torch.Tensor:
        """Fields on the pixels ``pix`` (see :meth:`_synth` for the layouts)."""
        comps = _components(components)
        self._check_which(which)
        if reconstruct not in _RECONSTRUCT:
            raise ValueError(f"reconstruct must be one of {_RECONSTRUCT}, got {reconstruct!r}")
        ls = self.modal.prepared.layersolver
        X, Y = self._pixels_xy(pix)
        f = 0
        if which != "background":
            dim = -3 if zipped else (-5 if pix is None else -4)
            f = self._by_element(z, lambda k, zl, idx: self._element_real(
                k, zl, idx, comps, pix, zipped, reconstruct == "continuous"), dim)
            if bloch:
                i0 = specular_index(ls.m_flat, ls.n_flat)
                kx, ky = ls.kx[..., i0], ls.ky[..., i0]
                k0 = self._k0
                pad = (1,) * X.ndim
                arg = (k0 * kx).reshape(*kx.shape, *pad) * X + (k0 * ky).reshape(*ky.shape, *pad) * Y
                f = f * self._place(torch.exp(1j * arg), pix, zipped).to(f.dtype)
        if which != "scattered" and self.modal.background is not None:
            ph = self._background_phase(X, Y, bloch)                  # [*B, *S]
            f = f + (self._place_amplitude(self._background(z, comps), pix, zipped)
                     * self._place(ph, pix, zipped))
        return self._excite(f, excitation, 2 if zipped else (4 if pix is None else 3))

    def _index(self, v, n: int, name: str) -> torch.Tensor:
        t = torch.as_tensor(v, dtype=torch.long, device=self.interfaces.device).reshape(-1)
        if ((t < 0) | (t >= n)).any():
            raise ValueError(f"{name} must index the pattern grid, 0 <= {name} < {n}")
        return t

    def field_xy(self, z, components: str | Sequence[str] = "all", which: str = "total",
                 excitation=None, bloch: bool = True, reconstruct: str = "fourier") -> torch.Tensor:
        """Fields on the pattern grid ``(Config.ny, Config.nx)`` at depths ``z`` (``ifft2``).

        Parameters
        ----------
        z : torch.Tensor or float
            Absolute depths.
        components, which
            See :meth:`fourier`.
        excitation : torch.Tensor, optional
            ``(a_s, a_p)``, ``[..., 2]``; contracts the excitation axis.
        bloch : bool, default True
            Include the Bloch factor ``exp(j k_par . r)`` of the specular
            harmonic (along periodic axes).
        reconstruct : {"fourier", "continuous"}, default "fourier"
            ``"fourier"`` sums the harmonics of every component.
            ``"continuous"`` rebuilds ``Ex``, ``Ey`` in layers with a TVF
            factorization from the parts continuous across material edges,
            ``E = E_T + D_N / eps`` (the normal ``E`` jumps at an edge, so its
            truncated Fourier series rings there); elsewhere it equals
            ``"fourier"``. Under the scattered formulation the split is of the
            total field, with the background as an exact plane wave.

        Returns
        -------
        torch.Tensor
            ``[*B, Nz, C, ny, nx, 2]`` (last axis dropped with ``excitation``).
        """
        return self._real(z, components, which, excitation, bloch, reconstruct)

    def field_xz(self, j: int, z, components: str | Sequence[str] = "all",
                 which: str = "total", excitation=None, bloch: bool = True,
                 reconstruct: str = "fourier") -> torch.Tensor:
        """Fields on grid row ``j`` (along ``a1``) at depths ``z``, ``[*B, Nz, C, nx, 2]``.

        Equals ``field_xy(...)[..., j, :, :]`` without building the plane.
        Parameters as in :meth:`field_xy`.
        """
        ls = self.modal.prepared.layersolver
        jj = self._index(j, ls.config.ny, "j")
        ii = torch.arange(ls.config.nx, device=jj.device)
        pix = (jj.expand_as(ii), ii)
        return self._real(z, components, which, excitation, bloch, reconstruct, pix)

    def field_yz(self, i: int, z, components: str | Sequence[str] = "all",
                 which: str = "total", excitation=None, bloch: bool = True,
                 reconstruct: str = "fourier") -> torch.Tensor:
        """Fields on grid column ``i`` (along ``a2``) at depths ``z``, ``[*B, Nz, C, ny, 2]``.

        Equals ``field_xy(...)[..., :, i, :]`` without building the plane.
        Parameters as in :meth:`field_xy`.
        """
        ls = self.modal.prepared.layersolver
        ii = self._index(i, ls.config.nx, "i")
        jj = torch.arange(ls.config.ny, device=ii.device)
        pix = (jj, ii.expand_as(jj))
        return self._real(z, components, which, excitation, bloch, reconstruct, pix)

    def field_points(self, i, j, z, components: str | Sequence[str] = "all",
                     which: str = "total", excitation=None, bloch: bool = True,
                     reconstruct: str = "fourier") -> torch.Tensor:
        """Fields at grid pixels ``(j[p], i[p])`` and depths ``z[p]`` (same
        lengths), ``[*B, Np, C, 2]``. Parameters as in :meth:`field_xy`."""
        ls = self.modal.prepared.layersolver
        ii = self._index(i, ls.config.nx, "i")
        jj = self._index(j, ls.config.ny, "j")
        z = torch.as_tensor(z, dtype=self.interfaces.dtype, device=self.interfaces.device).reshape(-1)
        if not ii.shape == jj.shape == z.shape:
            raise ValueError("i, j and z must have the same length")
        return self._real(z, components, which, excitation, bloch, reconstruct, (jj, ii), True)

    # -- derived quantities ----------------------------------------------------

    def _incident_power(self, excitation) -> torch.Tensor:
        """z-flux density of the incident wave (units of ``sqrt(eps0/mu0)``):
        ``[*B, 2]`` per unit s/p wave, ``[*B]`` for an excitation."""
        if self.modal.background is not None:
            inc = self._incident_flux()
        else:
            op = self.modal.prepared.ops[0]
            c = self.fields.excitation
            s, u = apply_vec(op.W, c), apply_vec(op.V, c)
            Nh = s.shape[-2] // 2
            inc = self._flux(s[..., :Nh, :], s[..., Nh:, :], u[..., :Nh, :], u[..., Nh:, :]).sum(-2)
        if excitation is None:
            return inc
        a = torch.as_tensor(excitation, device=inc.device)
        return inc[..., 0] * (a.abs() ** 2).sum(-1)

    def poynting_z(self, z, which: str = "total", excitation=None) -> torch.Tensor:
        """Cell-averaged z-flux through the planes ``z``, normalized to the
        incident flux (the transmittance below the stack, ``1 - R`` above it
        for a lossless stack without a PML).

        Computed from the field harmonics (Parseval). Under a PML the
        background part uses the grid harmonics of ``exp(j k_par . r)`` (see
        :meth:`fourier`).

        Returns
        -------
        torch.Tensor
            ``[*B, Nz, 2]`` (unit s, p), or ``[*B, Nz]`` with ``excitation``.
        """
        f = self._excite(self.fourier(z, "tangential", which), excitation, 0)
        if excitation is None:
            sx, sy, ux, uy = (f[..., i, :, :] for i in range(4))     # [*B, Nz, Nh, 2]
        else:
            sx, sy, ux, uy = (f[..., i, :] for i in range(4))        # [*B, Nz, Nh]
        flux = self._flux(sx, sy, ux, uy).sum(-2 if excitation is None else -1)
        inc = self._incident_power(excitation)
        return flux / inc.unsqueeze(-2 if excitation is None else -1)

    def intensity(self, z, which: str = "total", excitation=None,
                  reconstruct: str = "fourier") -> torch.Tensor:
        """``|E|^2`` on the pattern grid (incident wave of unit amplitude);
        ``reconstruct`` as in :meth:`field_xy`.

        Returns
        -------
        torch.Tensor
            ``[*B, Nz, ny, nx, 2]``, or ``[*B, Nz, ny, nx]`` with ``excitation``.
        """
        E = self.field_xy(z, "E", which, excitation, False, reconstruct)
        return (E.abs() ** 2).sum(-4 if excitation is None else -3)

    def absorption_map(self, z, which: str = "total", excitation=None,
                       reconstruct: str = "fourier") -> torch.Tensor:
        """Absorbed power density ``(k0 / 2) Im(eps) |E|^2``, normalized to the
        incident flux, on the pattern grid ``(Config.ny, Config.nx)``.

        Its integral over ``z`` (cell-averaged in ``xy``) is the absorbed
        fraction; units are ``1 / length``. Under a TVF factorization use
        ``reconstruct="continuous"`` (see :meth:`field_xy`): with
        ``"fourier"`` the normal ``E`` rings at lossy edges and the integral
        converges slowly. The absorbed fraction of a layer is also the
        :meth:`poynting_z` difference between its faces.

        Returns
        -------
        torch.Tensor
            ``[*B, Nz, ny, nx, 2]``, or ``[*B, Nz, ny, nx]`` with ``excitation``.
        """
        ls = self.modal.prepared.layersolver
        ny, nx = ls.config.ny, ls.config.nx
        reg = ls.config.grazing_eps_reg

        def eps_of(k, zl, idx):
            element = self._element_spec(k)
            if isinstance(element, PatternedLayer):
                e = to_complex(ls.eps_grid(element)[0])               # [*G, N_wl, 1, 1, ny, nx]
            else:
                eps = getattr(element, "medium", element).eps
                e = to_complex(ls.align_wavelength(_regularize_eps(eps, reg)))[..., None, None]
            return e[..., None, :, :].expand(*self._batch, len(zl), ny, nx)

        eps = self._by_element(z, eps_of, -3)                          # [*B', Nz, ny, nx]
        k0 = self._k0[..., None, None, None]
        I = self.intensity(z, which, excitation, reconstruct)
        inc = self._incident_power(excitation)
        if excitation is None:
            return 0.5 * k0[..., None] * eps.imag[..., None] * I / inc[..., None, None, None, :]
        return 0.5 * k0 * eps.imag * I / inc[..., None, None, None]
