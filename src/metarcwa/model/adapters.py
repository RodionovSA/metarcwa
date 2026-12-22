# metarcwa/model/adapters.py
# Adapters converting external-package objects (MetaShapes, DisperTorch)
# into metarcwa-native CallableModule callables.

import torch

from .nn_helpers import CallableModule


def from_metashapes(shape, soft: bool = False, softness: float | None = None,
                    samples: int = 1) -> CallableModule:
    """Convert a MetaShapes ``Shape`` into a ``shape_fn(lattice, nx, ny)`` callable.

    The returned ``CallableModule`` registers ``shape`` as a submodule so its
    geometry parameters (center, size, angle, …) appear in ``model.parameters()``
    / ``model.buffers()`` and move with ``model.to()``.

    Parameters
    ----------
    shape : metashapes.Shape
        MetaShapes shape object defining the geometry.
    soft : bool
        If ``True``, use a smooth (differentiable) transition at the
        shape boundary instead of a hard 0/1 step.
    softness : float or None
        Edge scale of the sigmoid when ``soft=True``, in the lattice's length
        units. ``None`` (default): one pixel.
    samples : int
        Hard mask only: sub-samples per pixel along each axis, ``1`` or even.
        Every pixel is the mean of ``samples x samples`` hard samples at the
        midpoints of its sub-pixels, i.e. the filled fraction of the pixel
        centered on its grid point. ``1`` (default): a single sample at the
        grid point, a 0/1 mask. The mask is evaluated on a
        ``samples**2`` times larger grid and, like any hard mask, carries no
        gradient to the shape parameters.

    Returns
    -------
    CallableModule
        A callable ``shape_fn(lattice, nx, ny) -> mask`` registered as an
        ``nn.Module``.

    Raises
    ------
    ValueError
        If ``samples`` is neither ``1`` nor a positive even integer, or is combined with
        ``soft=True``.
    """
    if samples != 1 and (samples < 2 or samples % 2 != 0):
        raise ValueError(f"samples must be 1 or a positive even integer, got {samples}")
    if soft and samples > 1:
        raise ValueError("samples > 1 averages a hard mask; it cannot be combined with soft=True")

    try:
        from metashapes import UnitCell
    except ImportError:
        raise ImportError("metashapes must be installed to use from_metashapes")

    def shape_fn(lattice, nx, ny):
        if samples == 1:
            return UnitCell(lattice=lattice, scene=shape).mask(nx=nx, ny=ny, soft=soft, softness=softness)
        with torch.no_grad():
            # Half a sub-pixel: samples at midpoints, not on edges at round sizes.
            d = lattice.a1 / (2 * nx * samples) + lattice.a2 / (2 * ny * samples)
            cell = UnitCell(lattice=lattice, scene=shape.translate(-d[0], -d[1]))
            fine = cell.mask(nx=nx * samples, ny=ny * samples)
            # Pixel i is centered on its grid point i / nx: sub-pixels i * samples -+ samples / 2.
            fine = fine.roll((samples // 2, samples // 2), dims=(0, 1))
            return fine.reshape(ny, samples, nx, samples).mean(dim=(1, 3))

    return CallableModule(shape_fn, shape)


def from_dispertorch(dispersion) -> CallableModule:
    """Convert a DisperTorch dispersion model into an ``eps_fn(wavelength)`` callable.

    The returned ``CallableModule`` registers ``dispersion`` as a submodule so
    its coefficients appear in ``model.parameters()`` / ``model.buffers()`` and
    move with ``model.to()``.

    Parameters
    ----------
    dispersion : dispertorch.DispersionModel
        A DisperTorch dispersion model (e.g. ``dispertorch.material("Au")``).

    Returns
    -------
    CallableModule
        A callable ``eps_fn(wavelength) -> complex eps`` registered as an
        ``nn.Module``.

    Notes
    -----
    ``DispersionModel`` is already callable (its ``forward`` aliases
    ``permittivity``), so you may also pass the model directly as
    ``eps_solid_fn`` without this adapter — both approaches propagate tensors
    correctly.
    """
    return CallableModule(dispersion.permittivity, dispersion)
