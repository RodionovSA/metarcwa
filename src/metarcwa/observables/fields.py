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
``z >= z_L`` the transmission half-space. In-plane, pixel ``(j, i)`` of a
grid with ``(ny, nx)`` pixels sits at ``r = (i / nx) a1 + (j / ny) a2``, the
convention of the pattern grid.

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
``ifft2`` for full ``xy`` planes and a direct sum over harmonics for cuts and
points, so no full grid is built for a cut.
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
from metarcwa.solver.fields import (longitudinal, modal_coefficients, modal_field,
                                    modal_particular, specular_index, transfer_field,
                                    transfer_slices)
from metarcwa.solver.layersolver._modes import _regularize_eps
from metarcwa.solver.layersolver.matexpsolver import TransferOperator
from metarcwa.solver.layersolver.operator import ModalOperator

COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
_WHICH = ("total", "scattered", "background")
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

    # -- geometry -------------------------------------------------------------

    @property
    def interfaces(self) -> torch.Tensor:
        """Positions ``z_0 = 0, z_1, …, z_L`` of the element boundaries."""
        ops = self.modal.prepared.ops
        z0 = torch.zeros((), dtype=self.modal.prepared.layersolver.kx.dtype,
                         device=self.fields.excitation.device)
        return torch.stack([z0, *(z0 + torch.as_tensor(op.thickness) for op in ops[1:-1])]).cumsum(0)

    def _k0(self, ndim: int) -> torch.Tensor:
        """``2 pi / wavelength`` shaped to broadcast against ``ndim`` batch dims."""
        wvl = self.modal.prepared.layersolver.wvl
        return 2 * torch.pi / wvl.reshape(-1, *([1] * (ndim - 1)))

    @property
    def _batch(self) -> torch.Size:
        return self.fields.excitation.shape[:-2]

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
            return transfer_field(op, h, psi_slices, self._k0(psi_slices.ndim - 3), z, src)
        b_plus, b_minus, z_minus, q, src = data
        k0 = self._k0(op.lam.ndim - 1)
        psi = modal_field(op.lam, op.W, op.V, b_plus, b_minus, z_minus, k0, z)
        if q is not None:
            psi = psi + modal_particular(op.lam, op.W, op.V, q, src.lam_bg, op.thickness, k0, z)
        return psi

    def _eps_solve(self, k: int):
        """``v -> [[eps]]^-1 v`` of element ``k`` (factorization cached)."""
        if k in self._eps:
            return self._eps[k]
        prepared = self.modal.prepared
        ls, spec, ops = prepared.layersolver, prepared.model_spec, prepared.ops
        reg = ls.config.grazing_eps_reg
        if k == 0 or k == len(ops) - 1:
            element = spec.incidence if k == 0 else spec.transmission
        else:
            element = spec.layers[k - 1]
        if isinstance(element, PatternedLayer):
            source = getattr(ops[k], "source", None)
            if source is not None:
                conv = source.eps_conv.data
            else:
                eps_grid = to_complex(ls.eps_grid(element)[0])
                conv = convolution_matrix(eps_grid, ls.m_flat, ls.n_flat)
            # Batch dims are added before factorizing: lu_solve gives wrong
            # results on reshaped LU factors (column-major strides).
            lead = len(self._batch)
            conv = conv.reshape(*conv.shape[:-2], *([1] * (lead - (conv.ndim - 2))), *conv.shape[-2:])
            LU, piv = torch.linalg.lu_factor(conv)

            def solve(v):
                batch = torch.broadcast_shapes(LU.shape[:-2], v.shape[:-2])
                return torch.linalg.lu_solve(LU.expand(*batch, *LU.shape[-2:]),
                                             piv.expand(*batch, piv.shape[-1]),
                                             v.expand(*batch, *v.shape[-2:]).to(LU.dtype))
        else:
            medium = getattr(element, "medium", element)
            eps = _regularize_eps(medium.eps, reg)

            def solve(v):
                return v / eps.reshape(eps.shape + (1,) * (v.ndim - eps.ndim))
        self._eps[k] = solve
        return solve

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
        """Evaluate ``fn(k, z_local)`` per element and reassemble in ``z`` order
        along the depth axis ``dim``."""
        bounds = self.interfaces
        z = torch.as_tensor(z, dtype=bounds.dtype, device=bounds.device).reshape(-1)
        elem = torch.bucketize(z.detach(), bounds.detach(), right=True)
        starts = torch.cat([bounds[:1], bounds])                     # element k starts at starts[k]
        pieces, order = [], []
        for k in torch.unique(elem).tolist():
            idx = (elem == k).nonzero(as_tuple=True)[0]
            pieces.append(fn(k, z[idx] - starts[k]))
            order.append(idx)
        out = torch.cat(pieces, dim=dim)
        return out.index_select(dim % out.ndim, torch.argsort(torch.cat(order)))

    def _background(self, z, comps) -> torch.Tensor:
        """Background field amplitudes at depths ``z``, ``[*B, Nz, C, 2]``."""
        return self._by_element(z, lambda k, zl: self._background_element(k, zl, comps), -3)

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
            out = self._by_element(z, lambda k, zl: self._element_fields(k, zl, comps), -4)
        if which != "scattered" and self.modal.background is not None:
            out = out + self._background(z, comps)[..., None, :] * self._grid_phase_harmonics()
        return out

    def _grid_phase_harmonics(self) -> torch.Tensor:
        """Harmonics of the incident in-plane phase on the grid, ``[*B, 1, 1, Nh, 1]``."""
        ls = self.modal.prepared.layersolver
        spec, bg = self.modal.prepared.model_spec, self.modal.background
        ph = scattered._grid_phase(spec.pml, bg.kx0, bg.ky0, 2 * torch.pi / bg.wavelength,
                                   spec.a1, spec.a2, ls.config.ny, ls.config.nx)
        g = torch.fft.fft2(ph, norm="forward")[..., ls.n_flat % ls.config.ny, ls.m_flat % ls.config.nx]
        return g[..., None, None, :, None]

    # -- real space ------------------------------------------------------------

    def _phase(self, x: torch.Tensor, y: torch.Tensor, bloch: bool) -> torch.Tensor:
        """``exp(j k0 (kx x + ky y))`` per harmonic at points ``(x, y)``, ``[*B, Np, Nh]``."""
        ls = self.modal.prepared.layersolver
        kx, ky = ls.kx, ls.ky
        if not bloch:
            i0 = specular_index(ls.m_flat, ls.n_flat)
            kx, ky = kx - kx[..., i0:i0 + 1], ky - ky[..., i0:i0 + 1]
        k0 = self._k0(kx.ndim - 1)[..., None, None]
        arg = k0 * (kx[..., None, :] * x[..., None] + ky[..., None, :] * y[..., None])
        return torch.exp(1j * arg)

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

    def _points(self, z, x, y, comps, which, excitation, bloch) -> torch.Tensor:
        """Fields on the product ``z × points(x, y)``, ``[*B, Nz, C, Np, ncol]``."""
        comps = _components(comps)
        self._check_which(which)
        out = 0
        if which != "background":
            coef = self.fourier(z, comps, "scattered" if self.modal.background is not None else "total")
            ph = self._phase(x, y, bloch)                             # [*B, Np, Nh]
            out = torch.einsum("...zchn,...ph->...zcpn", coef, ph.to(coef.dtype))
        if which != "scattered" and self.modal.background is not None:
            ph = self._background_phase(x, y, bloch)                  # [*B, Np]
            out = out + self._background(z, comps)[..., None, :] * ph[..., None, None, :, None]
        return self._excite(out, excitation, 3)

    def _coords(self, v, n_default: int, axis: int) -> torch.Tensor:
        """Coordinate samples along Cartesian ``axis``: a tensor, or a sample
        count over one period of the lattice vector ``a1``/``a2``."""
        spec = self.modal.prepared.model_spec
        dt = self.interfaces.dtype
        if v is None or isinstance(v, int):
            n = n_default if v is None else v
            a = (spec.a1 if axis == 0 else spec.a2)[axis]
            return torch.arange(n, dtype=dt, device=self.interfaces.device) / n * a
        return torch.as_tensor(v, dtype=dt, device=self.interfaces.device).reshape(-1)

    def field_xy(self, z, grid: tuple[int, int] | None = None,
                 components: str | Sequence[str] = "all", which: str = "total",
                 excitation=None, bloch: bool = True) -> torch.Tensor:
        """Fields on full ``xy`` planes (``ifft2``).

        Parameters
        ----------
        z : torch.Tensor or float
            Absolute depths.
        grid : (ny, nx), optional
            Pixels per cell; defaults to ``(Config.ny, Config.nx)``. Must
            hold the harmonic span (no aliasing).
        components, which
            See :meth:`fourier`.
        excitation : torch.Tensor, optional
            ``(a_s, a_p)``, ``[..., 2]``; contracts the excitation axis.
        bloch : bool, default True
            Include the Bloch factor ``exp(j k_par . r)`` of the specular
            harmonic (along periodic axes).

        Returns
        -------
        torch.Tensor
            ``[*B, Nz, C, ny, nx, 2]`` (last axis dropped with ``excitation``).
        """
        comps = _components(components)
        self._check_which(which)
        ls = self.modal.prepared.layersolver
        spec = self.modal.prepared.model_spec
        ny, nx = grid if grid is not None else (ls.config.ny, ls.config.nx)
        m, n = ls.m_flat, ls.n_flat
        if int(m.max() - m.min()) >= nx or int(n.max() - n.min()) >= ny:
            raise ValueError(f"grid {(ny, nx)} is too small for the harmonic span "
                             f"m in [{int(m.min())}, {int(m.max())}], n in [{int(n.min())}, {int(n.max())}]")
        dt, dev = self.interfaces.dtype, self.interfaces.device
        fi = torch.arange(nx, dtype=dt, device=dev) / nx
        fj = torch.arange(ny, dtype=dt, device=dev) / ny
        X = fi[None, :] * spec.a1[0] + fj[:, None] * spec.a2[0]
        Y = fi[None, :] * spec.a1[1] + fj[:, None] * spec.a2[1]
        f = 0
        if which != "background":
            coef = self.fourier(z, comps, "scattered" if self.modal.background is not None else "total")
            c = coef.movedim(-1, -2)                                  # [..., ncol, Nh]
            g = torch.zeros(*c.shape[:-1], ny, nx, dtype=c.dtype, device=c.device)
            g[..., n % ny, m % nx] = c
            f = torch.fft.ifft2(g, norm="forward").movedim(-3, -1)    # [*B, Nz, C, ny, nx, ncol]
            if bloch:
                i0 = specular_index(m, n)
                k0 = self._k0(ls.kx.ndim - 1)[..., None, None]
                arg = k0 * (ls.kx[..., i0, None, None] * X + ls.ky[..., i0, None, None] * Y)
                f = f * torch.exp(1j * arg)[..., None, None, :, :, None].to(f.dtype)
        if which != "scattered" and self.modal.background is not None:
            ph = self._background_phase(X, Y, bloch)                  # [*B, ny, nx]
            f = f + self._background(z, comps)[..., None, None, :] * ph[..., None, None, :, :, None]
        return self._excite(f, excitation, 4)

    def field_xz(self, y: float, z, x=None, components: str | Sequence[str] = "all",
                 which: str = "total", excitation=None, bloch: bool = True) -> torch.Tensor:
        """Fields on an ``xz`` cut at fixed ``y`` (direct sum, no grid).

        ``x`` is a tensor of coordinates or a sample count over one period
        ``a1`` (default ``Config.nx``). Returns ``[*B, Nz, C, Nx, 2]``.
        """
        xs = self._coords(x, self.modal.prepared.layersolver.config.nx, 0)
        ys = torch.full_like(xs, float(y))
        return self._points(z, xs, ys, components, which, excitation, bloch)

    def field_yz(self, x: float, z, y=None, components: str | Sequence[str] = "all",
                 which: str = "total", excitation=None, bloch: bool = True) -> torch.Tensor:
        """Fields on a ``yz`` cut at fixed ``x`` (direct sum, no grid).

        ``y`` is a tensor of coordinates or a sample count over one period
        ``a2`` (default ``Config.ny``). Returns ``[*B, Nz, C, Ny, 2]``.
        """
        ys = self._coords(y, self.modal.prepared.layersolver.config.ny, 1)
        xs = torch.full_like(ys, float(x))
        return self._points(z, xs, ys, components, which, excitation, bloch)

    def field_points(self, x, y, z, components: str | Sequence[str] = "all",
                     which: str = "total", excitation=None, bloch: bool = True) -> torch.Tensor:
        """Fields at points ``(x[i], y[i], z[i])`` (same shapes, flattened).

        Returns ``[*B, Np, C, 2]``.
        """
        comps = _components(components)
        self._check_which(which)
        dt, dev = self.interfaces.dtype, self.interfaces.device
        x, y, z = (torch.as_tensor(v, dtype=dt, device=dev).reshape(-1) for v in (x, y, z))
        out = 0
        if which != "background":
            coef = self.fourier(z, comps, "scattered" if self.modal.background is not None else "total")
            ph = self._phase(x, y, bloch)                             # [*B, Np, Nh]
            out = torch.einsum("...pchn,...ph->...pcn", coef, ph.to(coef.dtype))
        if which != "scattered" and self.modal.background is not None:
            ph = self._background_phase(x, y, bloch)                  # [*B, Np]
            out = out + self._background(z, comps) * ph[..., None, None]
        return self._excite(out, excitation, 2)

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

    def intensity(self, z, grid: tuple[int, int] | None = None, which: str = "total",
                  excitation=None, bloch: bool = True) -> torch.Tensor:
        """``|E|^2`` on ``xy`` planes (incident wave of unit amplitude).

        Returns
        -------
        torch.Tensor
            ``[*B, Nz, ny, nx, 2]``, or ``[*B, Nz, ny, nx]`` with ``excitation``.
        """
        E = self.field_xy(z, grid, "E", which, excitation, bloch)
        return (E.abs() ** 2).sum(-4 if excitation is None else -3)

    def absorption_map(self, z, which: str = "total", excitation=None) -> torch.Tensor:
        """Absorbed power density ``(k0 / 2) Im(eps) |E|^2``, normalized to the
        incident flux, on the pattern grid ``(Config.ny, Config.nx)``.

        Its integral over ``z`` (cell-averaged in ``xy``) is the absorbed
        fraction; units are ``1 / length``.

        Returns
        -------
        torch.Tensor
            ``[*B, Nz, ny, nx, 2]``, or ``[*B, Nz, ny, nx]`` with ``excitation``.
        """
        prepared = self.modal.prepared
        ls, spec = prepared.layersolver, prepared.model_spec
        ny, nx = ls.config.ny, ls.config.nx
        lead = len(self._batch)
        reg = ls.config.grazing_eps_reg
        ops = prepared.ops

        def eps_of(k, zl):
            element = (spec.incidence if k == 0 else
                       spec.transmission if k == len(ops) - 1 else spec.layers[k - 1])
            if isinstance(element, PatternedLayer):
                e = to_complex(ls.eps_grid(element)[0])               # [*E, ny, nx]
            else:
                eps = getattr(element, "medium", element).eps
                e = to_complex(_regularize_eps(eps, reg))[..., None, None].expand(*eps.shape, ny, nx)
            e = e.reshape(*e.shape[:-2], *([1] * (lead - (e.ndim - 2))), 1, ny, nx)
            return e.expand(*self._batch, len(zl), ny, nx)

        eps = self._by_element(z, eps_of, -3)                          # [*B', Nz, ny, nx]
        k0 = self._k0(lead)[..., None, None, None]
        I = self.intensity(z, (ny, nx), which, excitation)
        inc = self._incident_power(excitation)
        if excitation is None:
            return 0.5 * k0[..., None] * eps.imag[..., None] * I / inc[..., None, None, None, :]
        return 0.5 * k0 * eps.imag * I / inc[..., None, None, None]
