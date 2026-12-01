# metarcwa/viz/structure.py
"""Structure plots: material ids and permittivity on a plane at real coordinates."""

import matplotlib.pyplot as plt
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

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


def _decorate(ax, plane, mask, a1, a2, interfaces, pts, lines):
    """Shading of the PML ``mask`` (``[ny, nx]`` or ``None``) and interface lines."""
    px, py, pz, shape, h, v = pts
    if mask is not None:
        m = sample_planes(mask[None].to(a1.dtype), interfaces[:0], a1, a2,
                          px, py, pz, clip=True).reshape(shape)
        draw_plane(ax, plane, h, v, torch.where(m == 1, 1.0, float("nan")),
                   cmap=ListedColormap(["k"]), alpha=0.2)
    if lines and plane != "xy":
        for zi in interfaces.detach().cpu().tolist():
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
    lattice = view.stack.lattice
    planes, media = view._material_planes()
    bounds = view.interfaces
    pts = plane_points(lattice.a1, lattice.a2, view.nx, view.ny, bounds, plane, x, y, z, n)
    has_pml = view.stack.pml is not None
    ids = sample_planes(planes.to(lattice.dtype), bounds, lattice.a1, lattice.a2,
                        *pts[:3], clip=has_pml)
    ids = pick_batch(ids.reshape(*ids.shape[:-2], *pts[3]), batch)
    colors = plt.get_cmap("tab10" if len(media) <= 10 else "tab20").colors[:len(media)]
    kwargs.setdefault("cmap", ListedColormap(colors))
    draw_plane(ax, plane, pts[4], pts[5], ids, vmin=-0.5, vmax=len(media) - 0.5, **kwargs)
    _decorate(ax, plane, view.pml_mask if pml and has_pml else None,
              lattice.a1, lattice.a2, bounds, pts, interfaces)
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
        Index into the batch axes (wavelength / pattern batch for a view,
        ``[N_wl, N_theta, N_phi]`` for a field solution).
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
        lattice = source.stack.lattice
        wvl = torch.as_tensor(wavelength, dtype=lattice.dtype, device=lattice.device).reshape(-1)
        nx, ny, bounds = source.nx, source.ny, source.interfaces
        spec = source.stack.spec(wvl, nx, ny)
    else:
        if wavelength is not None:
            raise ValueError("plot_eps of a FieldObservables takes its wavelengths; select with batch")
        spec = source.modal.prepared.model_spec
        cfg = source.modal.prepared.layersolver.config
        nx, ny, bounds = cfg.nx, cfg.ny, source.interfaces
    pts = plane_points(spec.a1, spec.a2, nx, ny, bounds, plane, x, y, z, n)
    eps = sample_planes(eps_planes(spec, ny, nx), bounds, spec.a1, spec.a2, *pts[:3],
                        clip=spec.pml is not None)
    eps = pick_batch(eps.reshape(*eps.shape[:-2], *pts[3]), batch)
    mesh = draw_plane(ax, plane, pts[4], pts[5], _PARTS[part](eps), **kwargs)
    mask = ~spec.pml.physical_mask(ny, nx, spec.a1.device) if pml and spec.pml is not None else None
    _decorate(ax, plane, mask, spec.a1, spec.a2, bounds, pts, interfaces)
    if colorbar:
        label = {"real": r"Re $\varepsilon$", "imag": r"Im $\varepsilon$",
                 "abs": r"$|\varepsilon|$", "n": "n", "k": "k"}[part]
        ax.figure.colorbar(mesh, ax=ax, label=label)
    return ax
