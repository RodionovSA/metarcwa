# metarcwa/viz/fields.py
"""Field maps on a plane at real coordinates."""

import matplotlib.pyplot as plt
import torch

from metarcwa.observables.fields import FieldObservables

from ._sampling import field_series, plane_points, sample_planes
from .structure import decorate, draw_plane, geometry, pick_batch

_PARTS = ("real", "imag", "abs", "phase", "intensity")


def plot_field(fo: FieldObservables, plane: str = "xz", component: str = "Ex",
               part: str = "real", which: str = "total", reconstruct: str = "fourier",
               excitation="s", x=None, y=None, z=None, n: int = 256, batch=None,
               pml: bool = True, interfaces: bool = True, colorbar: bool = True,
               ax=None, **kwargs):
    """Field map on a plane, the exact Fourier series at the plotted points.

    Parameters
    ----------
    fo : FieldObservables
        The field solution.
    plane, x, y, z, n, pml, interfaces, ax
        As in :func:`~metarcwa.viz.plot_structure`.
    component : str, default "Ex"
        ``"Ex"`` … ``"Hz"``, or a group ``"E"`` / ``"H"`` (with ``part``
        ``"abs"`` or ``"intensity"``: the vector norm / its square).
    part : {"real", "imag", "abs", "phase", "intensity"}, default "real"
        Plotted quantity; ``"intensity"`` is ``|.|^2``.
    which : {"total", "scattered", "background"}, default "total"
        See :meth:`FieldObservables.fourier`.
    reconstruct : {"fourier", "continuous"}, default "fourier"
        See :func:`metarcwa.viz._sampling.field_series`.
    excitation : {"s", "p"} or array_like, default "s"
        Unit s or p incidence, or amplitudes ``(a_s, a_p)``, ``[..., 2]``.
    batch : tuple of int, optional
        Index into the batch axes ``[*excitation batch, *G, N_wl, N_theta, N_phi]``.
    colorbar : bool, default True
        Add a colorbar.
    **kwargs
        Passed to ``pcolormesh`` (default colormaps: ``RdBu_r`` symmetric for
        real/imag, ``twilight`` for phase, ``inferno`` otherwise).

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = plt.gca() if ax is None else ax
    geom = geometry(fo)
    pts = plane_points(*geom[:5], plane, x, y, z, n)
    data, label = _quantity(fo, *pts[:4], component, part, which, reconstruct, excitation, batch)
    if part in ("real", "imag"):
        vmax = float(data.detach().abs().nan_to_num(0).max())
        kwargs.setdefault("cmap", "RdBu_r")
        kwargs.setdefault("vmin", -vmax)
        kwargs.setdefault("vmax", vmax)
    elif part == "phase":
        kwargs.setdefault("cmap", "twilight")
        kwargs.setdefault("vmin", -torch.pi)
        kwargs.setdefault("vmax", torch.pi)
    else:
        kwargs.setdefault("cmap", "inferno")
    mesh = draw_plane(ax, plane, pts[4], pts[5], data, **kwargs)
    decorate(ax, plane, geom, pts, pml, interfaces)
    if colorbar:
        ax.figure.colorbar(mesh, ax=ax, label=label)
    return ax


def plot_line(fo: FieldObservables, x, y, z, component: str = "Ex", part: str = "real",
              which: str = "total", reconstruct: str = "fourier", excitation="s", batch=None,
              pml: bool = True, interfaces: bool = True, ax=None, **kwargs):
    """Field profile along a line parallel to ``x``, ``y`` or ``z``.

    Parameters
    ----------
    fo : FieldObservables
        The field solution.
    x, y, z : array_like or float
        One of them a 1-D array of coordinates along the line, the other two
        scalars.
    component, part, which, reconstruct, excitation, batch
        As in :func:`plot_field`.
    pml : bool, default True
        Shade the PML (lines along ``x`` or ``y``).
    interfaces : bool, default True
        Dashed lines at the layer boundaries (lines along ``z``).
    ax : matplotlib.axes.Axes, optional
        Target axes (default: current axes).
    **kwargs
        Passed to ``plot``.

    Returns
    -------
    matplotlib.axes.Axes
    """
    geom = geometry(fo)
    a1, _, _, _, bounds, mask, clip = geom
    x, y, z = (torch.as_tensor(v, dtype=a1.dtype, device=a1.device) for v in (x, y, z))
    along = [name for name, v in zip("xyz", (x, y, z)) if v.ndim > 0]
    if len(along) != 1:
        raise ValueError(f"exactly one of x, y, z must be an array, got {along or 'none'}")
    t = {"x": x, "y": y, "z": z}[along[0]].reshape(-1)
    px, py = torch.broadcast_tensors(x.reshape(-1), y.reshape(-1))
    pz = z.reshape(-1)
    ax = plt.gca() if ax is None else ax
    data, label = _quantity(fo, px, py, pz, (len(t),), component, part, which, reconstruct,
                            excitation, batch)
    ax.plot(t.detach().cpu().numpy(), data.detach().cpu().numpy(), **kwargs)
    ax.set_xlabel(along[0])
    ax.set_ylabel(label)
    if pml and mask is not None and along[0] != "z":
        m = sample_planes(mask[None].to(a1.dtype), bounds[:0], a1, geom[1], px, py, pz, clip=clip)
        ax.fill_between(t.detach().cpu().numpy(), 0, 1, where=(m.reshape(-1) == 1).cpu().numpy(),
                        transform=ax.get_xaxis_transform(), color="k", alpha=0.1, lw=0)
    if interfaces and along[0] == "z":
        for zi in bounds.detach().cpu().tolist():
            ax.axvline(zi, color="k", lw=0.6, ls="--")
    return ax


def _quantity(fo, px, py, pz, shape, component, part, which, reconstruct, excitation, batch):
    """Plotted field quantity ``[*shape]`` at the points (``Nz * P`` of them) and its label."""
    if part not in _PARTS:
        raise ValueError(f"part must be one of {_PARTS}, got {part!r}")
    if isinstance(excitation, str):
        if excitation not in ("s", "p"):
            raise ValueError(f"excitation must be 's', 'p' or amplitudes, got {excitation!r}")
        excitation = (1.0, 0.0) if excitation == "s" else (0.0, 1.0)
    f = field_series(fo, px, py, pz, component, which, reconstruct, excitation)  # [*B, Nz, C, P]
    f = f.movedim(-2, -3)
    f = pick_batch(f.reshape(*f.shape[:-2], *shape), batch, nd=1 + len(shape))  # [C, *shape]
    if len(f) > 1 and part not in ("abs", "intensity"):
        raise ValueError(f"component {component!r} has {len(f)} components; use part 'abs' or 'intensity'")
    if part in ("abs", "intensity"):
        data = (f.abs() ** 2).sum(0)
        data = data.sqrt() if part == "abs" else data
    else:
        data = {"real": f[0].real, "imag": f[0].imag, "phase": f[0].angle()}[part]
    label = {"real": f"Re {component}", "imag": f"Im {component}", "abs": f"|{component}|",
             "phase": f"arg {component}", "intensity": f"|{component}|$^2$"}[part]
    return data, label
