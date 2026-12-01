# metarcwa/viz/fields.py
"""Field maps on a plane at real coordinates."""

import matplotlib.pyplot as plt
import torch

from metarcwa.observables.fields import FieldObservables

from ._sampling import field_series, plane_points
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
        Index into the batch axes ``[*excitation batch, N_wl, N_theta, N_phi]``.
    colorbar : bool, default True
        Add a colorbar.
    **kwargs
        Passed to ``pcolormesh`` (default colormaps: ``RdBu_r`` symmetric for
        real/imag, ``twilight`` for phase, ``inferno`` otherwise).

    Returns
    -------
    matplotlib.axes.Axes
    """
    if part not in _PARTS:
        raise ValueError(f"part must be one of {_PARTS}, got {part!r}")
    if isinstance(excitation, str):
        if excitation not in ("s", "p"):
            raise ValueError(f"excitation must be 's', 'p' or amplitudes, got {excitation!r}")
        excitation = (1.0, 0.0) if excitation == "s" else (0.0, 1.0)
    ax = plt.gca() if ax is None else ax
    geom = geometry(fo)
    pts = plane_points(*geom[:5], plane, x, y, z, n)
    f = field_series(fo, *pts[:3], component, which, reconstruct, excitation)  # [*B, Nz, C, P]
    f = f.movedim(-2, -3)
    f = pick_batch(f.reshape(*f.shape[:-2], *pts[3]), batch, nd=3)           # [C, Nv, Nh]
    if len(f) > 1 and part not in ("abs", "intensity"):
        raise ValueError(f"component {component!r} has {len(f)} components; use part 'abs' or 'intensity'")
    if part in ("abs", "intensity"):
        data = (f.abs() ** 2).sum(0)
        data = data.sqrt() if part == "abs" else data
    else:
        data = {"real": f[0].real, "imag": f[0].imag, "phase": f[0].angle()}[part]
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
        label = {"real": f"Re {component}", "imag": f"Im {component}", "abs": f"|{component}|",
                 "phase": f"arg {component}", "intensity": f"|{component}|$^2$"}[part]
        ax.figure.colorbar(mesh, ax=ax, label=label)
    return ax
