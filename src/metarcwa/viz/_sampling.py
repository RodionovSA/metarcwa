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
isolated supercell along the PML axes: points outside it along those axes are
``nan`` (periodic axes still tile); under the
scattered-field formulation the background is added as the exact plane wave
of each layer, as in :meth:`FieldObservables.field_xy`.
"""

import torch

from metarcwa.observables.fields import FieldObservables, _components
from metarcwa.solver.fields import specular_index

#: Points per block of the Fourier-series sum (bounds the ``[P, Nh]`` phase matrix).
_CHUNK = 4096


def fractional(a1: torch.Tensor, a2: torch.Tensor, x: torch.Tensor, y: torch.Tensor):
    """Cartesian ``(x, y)`` -> fractional ``(f1, f2)``, ``r = f1 a1 + f2 a2``."""
    det = a1[0] * a2[1] - a2[0] * a1[1]
    return (a2[1] * x - a2[0] * y) / det, (a1[0] * y - a1[1] * x) / det


def pixel_index(a1: torch.Tensor, a2: torch.Tensor, nx: int, ny: int,
                x: torch.Tensor, y: torch.Tensor, clip: tuple[bool, bool] = (True, True)):
    """Nearest pattern pixel of each point, folded into the cell.

    ``clip`` selects the axes (``a1``, ``a2``) along which ``inside`` tests the
    cell bounds.

    Returns
    -------
    j, i : torch.Tensor
        Row (``a2``) and column (``a1``) indices, shape of ``x``.
    inside : torch.Tensor
        Boolean, ``True`` where the point lies in the cell itself (before
        folding) along the ``clip`` axes.
    """
    f1, f2 = fractional(a1, a2, x, y)
    i = torch.floor(f1 * nx + 0.5).long()
    j = torch.floor(f2 * ny + 0.5).long()
    inside = torch.ones_like(i, dtype=torch.bool)
    if clip[0]:
        inside = inside & (i >= 0) & (i < nx)
    if clip[1]:
        inside = inside & (j >= 0) & (j < ny)
    return j % ny, i % nx, inside


def sample_planes(planes: torch.Tensor, interfaces: torch.Tensor, a1: torch.Tensor,
                  a2: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor,
                  clip: tuple[bool, bool] = (False, False)) -> torch.Tensor:
    """Nearest-pixel values of per-element grid planes at points and depths.

    Parameters
    ----------
    planes : torch.Tensor
        ``[L+2, *E, ny, nx]``, one plane per stack element.
    interfaces : torch.Tensor
        ``[L+1]`` layer boundaries.
    a1, a2 : torch.Tensor
        Lattice vectors.
    x, y : torch.Tensor
        ``[P]`` point coordinates.
    z : torch.Tensor
        ``[Nz]`` depths.
    clip : tuple of bool, default (False, False)
        ``nan`` at points outside the cell along ``a1`` / ``a2`` (no tiling
        along that axis, e.g. a PML axis); needs a float dtype.

    Returns
    -------
    torch.Tensor
        ``[*E, Nz, P]``.
    """
    ny, nx = planes.shape[-2:]
    j, i, inside = pixel_index(a1, a2, nx, ny, x, y, clip)
    elem = torch.bucketize(z.detach(), interfaces.detach(), right=True)
    out = planes[elem][..., j, i].movedim(0, -2)
    if any(clip):
        out = torch.where(inside, out, torch.full_like(out, float("nan")))
    return out


def plane_points(a1: torch.Tensor, a2: torch.Tensor, nx: int, ny: int,
                 interfaces: torch.Tensor, plane: str, x=None, y=None, z=None, n: int = 256):
    """Sample points of a display plane.

    ``plane="xy"`` at depth ``z``, ``"xz"`` at ``y``, ``"yz"`` at ``x`` (scalars);
    the in-plane axes are 1-D coordinate arrays. Defaults: the cell's bounding
    box (pixel cells included) laterally, the stack plus a quarter of its
    thickness on each side in ``z``, ``n`` points per axis; the cut through the
    middle of the bounding box, or of the first layer for ``"xy"``.

    Returns
    -------
    px, py : torch.Tensor
        ``[P]`` point coordinates.
    pz : torch.Tensor
        ``[Nz]`` depths (``Nz = 1`` for ``"xy"``).
    shape : tuple[int, int]
        Image shape, ``P * Nz`` = ``(Nv, Nh)``.
    h, v : torch.Tensor
        Horizontal and vertical axis coordinates.
    """
    if plane not in ("xy", "xz", "yz"):
        raise ValueError(f"plane must be 'xy', 'xz' or 'yz', got {plane!r}")
    dt, dev = a1.dtype, a1.device
    f1 = torch.tensor([-0.5 / nx, 1 - 0.5 / nx], dtype=dt, device=dev)[:, None]
    f2 = torch.tensor([-0.5 / ny, 1 - 0.5 / ny], dtype=dt, device=dev)[None, :]
    cx, cy = (f1 * a1[0] + f2 * a2[0]).detach(), (f1 * a1[1] + f2 * a2[1]).detach()
    z0, zl = float(interfaces[0]), float(interfaces[-1])
    pad = 0.25 * ((zl - z0) or max(float(cx.max() - cx.min()), float(cy.max() - cy.min())))
    lin = lambda lo, hi: lo + (torch.arange(n, dtype=dt, device=dev) + 0.5) * (hi - lo) / n
    axis = lambda v, lo, hi: (lin(lo, hi) if v is None
                              else torch.as_tensor(v, dtype=dt, device=dev).reshape(-1))
    cut = lambda v, mid: torch.as_tensor(mid if v is None else v, dtype=dt, device=dev).reshape(())
    if plane == "xy":
        h, v = axis(x, cx.min(), cx.max()), axis(y, cy.min(), cy.max())
        mid = 0.5 * float(interfaces[:2].sum()) if len(interfaces) > 1 else z0
        pz = cut(z, mid).reshape(1)
        py, px = torch.meshgrid(v, h, indexing="ij")
        return px.reshape(-1), py.reshape(-1), pz, (len(v), len(h)), h, v
    v = axis(z, z0 - pad, zl + pad)
    if plane == "xz":
        h = axis(x, cx.min(), cx.max())
        return h, cut(y, 0.5 * (cy.min() + cy.max())).expand_as(h), v, (len(v), len(h)), h, v
    h = axis(y, cy.min(), cy.max())
    return cut(x, 0.5 * (cx.min() + cx.max())).expand_as(h), h, v, (len(v), len(h)), h, v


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

    fo._check_which(which)
    bg = fo.modal.background
    i0 = specular_index(ls.m_flat, ls.n_flat)
    kx, ky = ls.kx[..., i0], ls.ky[..., i0]                           # [*B]
    k0 = 2 * torch.pi / ls.wvl                                        # [N_wl, 1, 1]

    def phase(kx, ky):                                                # [*B, 1, 1, P, 1]
        return torch.exp(1j * k0[..., None] * (kx[..., None] * x + ky[..., None] * y))[..., None, None, :, None]

    in_plane = [(comps.index(c), r) for r, c in enumerate(("Ex", "Ey")) if c in comps]
    continuous = reconstruct == "continuous" and bool(in_plane)
    if continuous:
        cols, rows = zip(*in_plane)
        cols, rows = torch.tensor(cols, device=dev), list(rows)
        # 1/eps per element; D_N = 0 without a factorization, any value will do there.
        facts = [fo._factorization(k) for k in range(len(fo.modal.prepared.ops))]
        planes = torch.broadcast_tensors(*(kx.new_zeros(ny, nx) if f is None else f[2] for f in facts))
        eps_inv = sample_planes(torch.stack(planes),
                                fo.interfaces, spec.a1, spec.a2, x, y, z)       # [*G, N_wl, 1, 1, Nz, P]

        def series_split(e):                                          # [*B, Nz, 2, Nh, n] -> E_T + D_N / eps
            e_t, d_n = fo._continuous_split(z, e)
            return series(e_t[..., rows, :, :]) + series(d_n[..., rows, :, :]) * eps_inv[..., :, None, :, None]

    # Scattered harmonics (all of the field without a background) with the
    # Bloch factor; the background added as an exact plane wave.
    val = 0
    if bg is None or which != "background":
        part = "total" if bg is None else "scattered"
        val = series(fo.fourier(z, comps, part))                      # [*B, Nz, C, P, 2]
        if continuous:
            val = val.index_copy(-3, cols, series_split(fo.fourier(z, ("Ex", "Ey"), part)).to(val.dtype))
        val = val * phase(kx, ky).to(val.dtype)
    if bg is not None:
        ph = phase(bg.kx0, bg.ky0)
        if continuous and which != "background":
            # The split holds for the total field: the background is split in the
            # frame of its own wavevector, where it is the single specular harmonic.
            inc = fo._background(z, ("Ex", "Ey"))                     # [*B, Nz, 2, 2]
            e0 = torch.zeros(len(ls.m_flat), 1, dtype=inc.dtype, device=dev)
            e0[i0] = 1
            corr = series_split(inc[..., None, :] * e0) - inc[..., rows, None, :]
            val = val.index_add(-3, cols, (corr * ph).to(val.dtype))
        if which != "scattered":
            val = val + fo._background(z, comps)[..., None, :] * ph

    if spec.pml is not None:
        inside = pixel_index(spec.a1, spec.a2, nx, ny, x, y, (spec.pml.sx is not None, spec.pml.sy is not None))[2]
        val = torch.where(inside[:, None], val, torch.full_like(val, float("nan")))
    if excitation is not None:
        a = torch.as_tensor(excitation, device=dev).to(val.dtype)
        val = (val * a.reshape(*a.shape[:-1], 1, 1, 1, a.shape[-1])).sum(-1)
        return val.reshape(*val.shape[:-1], *shape)
    return val.reshape(*val.shape[:-2], *shape, val.shape[-1])
