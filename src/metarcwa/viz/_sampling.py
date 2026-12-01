# metarcwa/viz/_sampling.py
"""
Sampling at real coordinates
============================

Points ``(x, y)`` are Cartesian, in the units of the lattice vectors; pixel
``(j, i)`` of the pattern grid sits at ``r = (i / nx) a1 + (j / ny) a2``.

Grid data (material ids, permittivity, PML mask) is sampled at the pixel
nearest to a point in fractional coordinates, after folding into the cell, so
any window shows the periodic tiling and any lattice (incl. oblique) works.
Fields are the exact sum of their truncated Fourier series at the points,
``sum_h c_h exp(2 pi j (m_h f1 + n_h f2))`` times the Bloch factor
``exp(j k0 k_par . r)`` of the specular harmonic. With a PML the cell is an
isolated supercell, not a period: points outside it are ``nan``.
"""

import torch

from metarcwa.model.view import eps_planes
from metarcwa.observables.fields import FieldObservables, _components
from metarcwa.solver.fields import specular_index
from metarcwa.solver.layersolver._modes import _regularize_eps

#: Points per block of the Fourier-series sum (bounds the ``[P, Nh]`` phase matrix).
_CHUNK = 4096


def fractional(a1: torch.Tensor, a2: torch.Tensor, x: torch.Tensor, y: torch.Tensor):
    """Cartesian ``(x, y)`` -> fractional ``(f1, f2)``, ``r = f1 a1 + f2 a2``."""
    det = a1[0] * a2[1] - a2[0] * a1[1]
    return (a2[1] * x - a2[0] * y) / det, (a1[0] * y - a1[1] * x) / det


def pixel_index(a1: torch.Tensor, a2: torch.Tensor, nx: int, ny: int,
                x: torch.Tensor, y: torch.Tensor):
    """Nearest pattern pixel of each point, folded into the cell.

    Returns
    -------
    j, i : torch.Tensor
        Row (``a2``) and column (``a1``) indices, shape of ``x``.
    inside : torch.Tensor
        Boolean, ``True`` where the point lies in the cell itself (before
        folding), i.e. in the pixel cells of the grid.
    """
    f1, f2 = fractional(a1, a2, x, y)
    i = torch.floor(f1 * nx + 0.5).long()
    j = torch.floor(f2 * ny + 0.5).long()
    inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    return j % ny, i % nx, inside


def field_series(fo: FieldObservables, x, y, z, components="E", which: str = "total",
                 reconstruct: str = "fourier", excitation=None) -> torch.Tensor:
    """Fields at Cartesian points ``(x, y)`` and depths ``z``.

    Parameters
    ----------
    fo : FieldObservables
        The field solution.
    x, y : array_like
        Point coordinates, broadcast to a common shape ``P``.
    z : array_like
        Absolute depths, flattened to ``[Nz]``; every point at every depth.
    components, which
        See :meth:`FieldObservables.fourier`.
    reconstruct : {"fourier", "continuous"}, default "fourier"
        ``"continuous"`` rebuilds ``Ex``, ``Ey`` as ``E_T + D_N / eps``
        (:meth:`FieldObservables.continuous_fourier`), ``eps`` (with
        ``Config.grazing_eps_reg``, as in the solver) from the pixel nearest to
        each point.
    excitation : array_like, optional
        ``(a_s, a_p)``, ``[..., 2]``; contracts the excitation axis.

    Returns
    -------
    torch.Tensor
        ``[*B, Nz, C, *P, 2]`` (last axis dropped with ``excitation``);
        ``nan`` outside the cell under a PML.
    """
    if reconstruct not in ("fourier", "continuous"):
        raise ValueError(f"reconstruct must be 'fourier' or 'continuous', got {reconstruct!r}")
    prepared = fo.modal.prepared
    ls, spec = prepared.layersolver, prepared.model_spec
    nx, ny = ls.config.nx, ls.config.ny
    comps = _components(components)
    dt, dev = fo.interfaces.dtype, fo.interfaces.device
    x, y = torch.broadcast_tensors(torch.as_tensor(x, dtype=dt, device=dev),
                                   torch.as_tensor(y, dtype=dt, device=dev))
    shape = x.shape
    x, y = x.reshape(-1), y.reshape(-1)
    z = torch.as_tensor(z, dtype=dt, device=dev).reshape(-1)
    f1, f2 = fractional(spec.a1, spec.a2, x, y)
    m, n = ls.m_flat.to(dt), ls.n_flat.to(dt)

    def series(h):                                                    # [*B, Nz, C, Nh, k] -> [*B, Nz, C, P, k]
        out = []
        for g1, g2 in zip(f1.split(_CHUNK), f2.split(_CHUNK)):
            ph = torch.exp(2j * torch.pi * (g1[:, None] * m + g2[:, None] * n)).to(h.dtype)
            out.append(torch.einsum("...zchk,ph->...zcpk", h, ph))
        return torch.cat(out, -2)

    h = fo.fourier(z, comps, which)                                   # [*B, Nz, C, Nh, 2]
    in_plane = [(comps.index(c), r) for r, c in enumerate(("Ex", "Ey")) if c in comps]
    if reconstruct == "continuous" and in_plane:
        e_t, d_n = fo.continuous_fourier(z, which)
        cols, rows = zip(*in_plane)
        h = h.index_copy(-3, torch.tensor(cols, device=dev), e_t[..., list(rows), :, :])
        val = series(h)
        planes = _regularize_eps(eps_planes(spec, ny, nx), ls.config.grazing_eps_reg)   # [L+2, *E, ny, nx]
        elem = torch.bucketize(z.detach(), fo.interfaces.detach(), right=True)
        j, i, _ = pixel_index(spec.a1, spec.a2, nx, ny, x, y)
        eps = planes[elem][..., j, i].movedim(0, -2)                  # [*E, Nz, P]
        lead = h.ndim - 4
        eps = eps.reshape(*eps.shape[:-2], *([1] * (lead - (eps.ndim - 2))), *eps.shape[-2:])
        d = series(d_n[..., list(rows), :, :]) / eps[..., :, None, :, None]
        val = val.index_add(-3, torch.tensor(cols, device=dev), d.to(val.dtype))
    else:
        val = series(h)

    i0 = specular_index(ls.m_flat, ls.n_flat)
    kx, ky = ls.kx[..., i0], ls.ky[..., i0]                           # [*B]
    k0 = (2 * torch.pi / ls.wvl).reshape(-1, *([1] * (kx.ndim - 1)))
    bloch = torch.exp(1j * k0[..., None] * (kx[..., None] * x + ky[..., None] * y))   # [*B, P]
    val = val * bloch[..., None, None, :, None].to(val.dtype)

    if spec.pml is not None:
        inside = pixel_index(spec.a1, spec.a2, nx, ny, x, y)[2]
        val = torch.where(inside[:, None], val, torch.full_like(val, float("nan")))
    if excitation is not None:
        a = torch.as_tensor(excitation, device=dev).to(val.dtype)
        val = (val * a.reshape(*a.shape[:-1], 1, 1, 1, a.shape[-1])).sum(-1)
        return val.reshape(*val.shape[:-1], *shape)
    return val.reshape(*val.shape[:-2], *shape, val.shape[-1])
