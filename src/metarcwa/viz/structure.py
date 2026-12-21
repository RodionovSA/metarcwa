# metarcwa/viz/structure.py
"""Structure plots: material ids and permittivity on a plane at real coordinates."""

import dataclasses

import matplotlib.pyplot as plt
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from metarcwa.model.layer import PatternedLayer
from metarcwa.model.view import StackView, eps_planes
from metarcwa.observables.fields import FieldObservables

from ._sampling import plane_points, sample_planes

_AXES = {"xy": ("x", "y"), "xz": ("x", "z"), "yz": ("y", "z")}
_PARTS = {"real": lambda e: e.real, "imag": lambda e: e.imag, "abs": lambda e: e.abs(),
          "n": lambda e: torch.sqrt(e).real, "k": lambda e: torch.sqrt(e).imag}


def pick_batch(t: torch.Tensor, batch, nd: int = 2) -> torch.Tensor:
    """The ``nd`` trailing axes of ``t`` at batch index ``batch``.

    ``batch`` indexes the leading axes right-aligned (broadcast axes of size 1
    take index 0); ``None`` takes index 0 everywhere.
    """
    lead = t.shape[:t.ndim - nd]
    b = (0,) * len(lead) + tuple(batch or ())
    b = b[len(b) - len(lead):]
    return t[tuple(k if s > 1 else 0 for k, s in zip(b, lead))]


def draw_plane(ax, plane: str, h: torch.Tensor, v: torch.Tensor, data: torch.Tensor, **kwargs):
    """``pcolormesh`` of ``data`` ``[Nv, Nh]`` at pixel centres ``h``, ``v``;
    equal aspect, ``z`` increasing downwards."""
    mesh = ax.pcolormesh(*(t.detach().cpu().numpy() for t in (h, v, data)),
                         shading="nearest", **kwargs)
    ax.set_aspect("equal")
    ax.set_xlabel(_AXES[plane][0])
    ax.set_ylabel(_AXES[plane][1])
    if plane != "xy":
        ax.set_ylim(sorted(ax.get_ylim(), reverse=True))
    return mesh


def geometry(source: StackView | FieldObservables):
    """``(a1, a2, nx, ny, interfaces, pml_mask, clip)`` of a stack view or field
    solution; ``pml_mask`` is the boolean ``[ny, nx]`` PML mask (``None``
    without a PML), ``clip`` the PML axes (``a1``, ``a2``), not tiled."""
    if isinstance(source, StackView):
        lat = source.stack.lattice
        a1, a2, nx, ny, bounds = lat.a1, lat.a2, source.nx, source.ny, source.interfaces
        pml = source.stack.pml.spec(lat, nx, ny) if source.stack.pml is not None else None
    else:
        spec = source.modal.prepared.model_spec
        cfg = source.modal.prepared.layersolver.config
        a1, a2, nx, ny, bounds, pml = spec.a1, spec.a2, cfg.nx, cfg.ny, source.interfaces, spec.pml
    if pml is None:
        return a1, a2, nx, ny, bounds, None, (False, False)
    return (a1, a2, nx, ny, bounds, ~pml.physical_mask(ny, nx, a1.device),
            (pml.sx is not None, pml.sy is not None))


def sample_image(planes: torch.Tensor, geom, pts, batch) -> torch.Tensor:
    """Per-element grid ``planes`` ``[L+2, *E, ny, nx]`` as a ``[Nv, Nh]`` image
    on the plane points ``pts``; ``nan`` outside the cell under a PML."""
    a1, a2, _, _, bounds, _, clip = geom
    out = sample_planes(planes, bounds, a1, a2, *pts[:3], clip=clip)
    return pick_batch(out.reshape(*out.shape[:-2], *pts[3]), batch)


def decorate(ax, plane: str, geom, pts, pml: bool, interfaces: bool):
    """PML shading and dashed interface lines (``"xz"``, ``"yz"``)."""
    a1, a2, _, _, bounds, mask, clip = geom
    px, py, pz, shape, h, v = pts
    if pml and mask is not None:
        m = sample_planes(mask[None].to(a1.dtype), bounds[:0], a1, a2, px, py, pz,
                          clip=clip).reshape(shape)
        draw_plane(ax, plane, h, v, torch.where(m == 1, 1.0, float("nan")),
                   cmap=ListedColormap(["k"]), alpha=0.2)
    if interfaces and plane != "xy":
        for zi in bounds.detach().cpu().tolist():
            ax.axhline(zi, color="k", lw=0.6, ls="--")


def plot_structure(view: StackView, plane: str = "xz", x=None, y=None, z=None, n: int = 256,
                   batch=None, labels=None, pml: bool = True, interfaces: bool = True,
                   legend: bool = True, ax=None, **kwargs):
    """Material map of a stack on a plane.

    Parameters
    ----------
    view : StackView
        The stack and its pattern grid.
    plane : {"xy", "xz", "yz"}, default "xz"
        ``"xy"`` at depth ``z``, ``"xz"`` at ``y``, ``"yz"`` at ``x``.
    x, y, z : array_like or float, optional
        The cut coordinate (scalar) and the in-plane axes (1-D Cartesian
        coordinates, any window; periodic tiling, none under a PML). Default:
        the cell's bounding box, the stack with margins, the middle cut.
    n : int, default 256
        Points per defaulted axis.
    batch : tuple of int, optional
        Index into the pattern batch axes.
    labels : sequence of str, optional
        Legend entries in material-id order (default ``"medium <id>"``).
    pml : bool, default True
        Shade the PML.
    interfaces : bool, default True
        Dashed lines at the layer boundaries (``"xz"``, ``"yz"``).
    legend : bool, default True
        Legend of the media.
    ax : matplotlib.axes.Axes, optional
        Target axes (default: current axes).
    **kwargs
        Passed to ``pcolormesh``.

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = plt.gca() if ax is None else ax
    geom = geometry(view)
    planes, media = view._material_planes()
    pts = plane_points(*geom[:5], plane, x, y, z, n)
    ids = sample_image(planes.to(geom[0].dtype), geom, pts, batch)
    colors = plt.get_cmap("tab10" if len(media) <= 10 else "tab20").colors[:len(media)]
    kwargs.setdefault("cmap", ListedColormap(colors))
    draw_plane(ax, plane, pts[4], pts[5], ids, vmin=-0.5, vmax=len(media) - 0.5, **kwargs)
    decorate(ax, plane, geom, pts, pml, interfaces)
    if legend:
        labels = labels or [f"medium {k}" for k in range(len(media))]
        cmap = kwargs["cmap"]
        ax.legend(handles=[Patch(color=cmap(k), label=l) for k, l in enumerate(labels)],
                  loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    return ax


def plot_eps(source: StackView | FieldObservables, plane: str = "xz", wavelength=None,
             part: str = "real", x=None, y=None, z=None, n: int = 256, batch=None,
             pml: bool = True, interfaces: bool = True, colorbar: bool = True, ax=None, **kwargs):
    """Permittivity map on a plane.

    Patterned layers blend ``eps_solid * pattern + eps_void * (1 - pattern)``,
    sampled at the nearest pixel.

    Parameters
    ----------
    source : StackView or FieldObservables
        A stack view (needs ``wavelength``) or a field solution (its model's
        permittivity, ``wavelength`` not allowed; pick one with ``batch``).
    plane, x, y, z, n, pml, interfaces, ax
        As in :func:`plot_structure`.
    wavelength : float, optional
        Free-space wavelength for a :class:`StackView`.
    part : {"real", "imag", "abs", "n", "k"}, default "real"
        Plotted quantity; ``n``, ``k`` are the real and imaginary parts of
        ``sqrt(eps)``.
    batch : tuple of int, optional
        Index into the batch axes, right-aligned: ``[*G, N_wl]`` (pattern
        batch, wavelength) for a view, ``[*G, N_wl, N_theta, N_phi]`` for a
        field solution.
    colorbar : bool, default True
        Add a colorbar.
    **kwargs
        Passed to ``pcolormesh``.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if part not in _PARTS:
        raise ValueError(f"part must be one of {tuple(_PARTS)}, got {part!r}")
    ax = plt.gca() if ax is None else ax
    if isinstance(source, StackView):
        if wavelength is None:
            raise ValueError("plot_eps of a StackView needs a wavelength")
        lat = source.stack.lattice
        wvl = torch.as_tensor(wavelength, dtype=lat.dtype, device=lat.device).reshape(-1)
        spec, sweep_ndim = source.stack.spec(wvl, source.nx, source.ny), 1
    elif wavelength is not None:
        raise ValueError("plot_eps of a FieldObservables takes its wavelengths; select with batch")
    else:
        spec, sweep_ndim = source.modal.prepared.model_spec, 3
    geom = geometry(source)
    pts = plane_points(*geom[:5], plane, x, y, z, n)
    eps = sample_image(eps_planes(spec, geom[3], geom[2], sweep_ndim), geom, pts, batch)
    mesh = draw_plane(ax, plane, pts[4], pts[5], _PARTS[part](eps), **kwargs)
    decorate(ax, plane, geom, pts, pml, interfaces)
    if colorbar:
        label = {"real": r"Re $\varepsilon$", "imag": r"Im $\varepsilon$",
                 "abs": r"$|\varepsilon|$", "n": "n", "k": "k"}[part]
        ax.figure.colorbar(mesh, ax=ax, label=label)
    return ax


def plot_outline(source: StackView | FieldObservables, plane: str = "xz", x=None, y=None,
                 z=None, n: int = 256, batch=None, ax=None, **kwargs):
    """Contours of the material boundaries, to overlay on another plot.

    Regions are material ids for a :class:`StackView`, distinct permittivities
    (patterns thresholded at 0.5) for a :class:`FieldObservables`.

    Parameters
    ----------
    source : StackView or FieldObservables
        The structure.
    plane, x, y, z, n, batch, ax
        As in :func:`plot_structure` / :func:`plot_eps`; pass the same window
        as the plot underneath.
    **kwargs
        Passed to ``contour`` (default white lines of width 0.8).

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = plt.gca() if ax is None else ax
    geom = geometry(source)
    pts = plane_points(*geom[:5], plane, x, y, z, n)
    if isinstance(source, StackView):
        ids = sample_image(source._material_planes()[0].to(geom[0].dtype), geom, pts, batch)
    else:
        spec = source.modal.prepared.model_spec
        spec = dataclasses.replace(spec, layers=tuple(
            dataclasses.replace(l, pattern=(l.pattern > 0.5).to(l.pattern.dtype))
            if isinstance(l, PatternedLayer) else l for l in spec.layers))
        eps = torch.view_as_real(sample_image(eps_planes(spec, geom[3], geom[2], sweep_ndim=3),
                                              geom, pts, batch))
        ok = ~eps.isnan().any(-1)
        ids = torch.full(ok.shape, float("nan"), dtype=geom[0].dtype, device=ok.device)
        ids[ok] = torch.unique(eps[ok], dim=0, return_inverse=True)[1].to(ids.dtype)
    levels = torch.arange(int(ids.nan_to_num(0).max()), dtype=ids.dtype) + 0.5
    if len(levels):
        kwargs.setdefault("colors", "w")
        kwargs.setdefault("linewidths", 0.8)
        ax.contour(*(t.detach().cpu().numpy() for t in (pts[4], pts[5], ids)),
                   levels=levels.tolist(), **kwargs)
    if plane != "xy":
        ax.set_ylim(sorted(ax.get_ylim(), reverse=True))
    return ax

