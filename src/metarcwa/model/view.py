# metarcwa/model/view.py
"""Material-id and permittivity slices of a :class:`Stack` on the pattern grid."""

import torch

from .._batch import align_pattern, align_wavelength
from .base import ModelSpec
from .stack import Stack, StackSpec
from .medium import Medium
from .layer import PatternedLayer

def eps_planes(spec: StackSpec | ModelSpec, ny: int, nx: int, sweep_ndim: int = 1) -> torch.Tensor:
    """Permittivity plane per element (incidence, *layers, transmission).

    Patterned layers blend ``eps_solid * pattern + eps_void * (1 - pattern)``.

    Parameters
    ----------
    spec : StackSpec or ModelSpec
        Resolved stack.
    ny, nx : int
        Pattern grid.
    sweep_ndim : int, default 1
        Sweep axes after the geometry axes, wavelength first: ``1`` gives
        ``[*G, N_wl]``, ``3`` the solver batch ``[*G, N_wl, 1, 1]``.

    Returns
    -------
    torch.Tensor
        ``[L+2, *G, N_wl, (1, 1,) ny, nx]``, complex; ``G`` the broadcast of
        the pattern batch shapes.
    """
    def eps(medium):
        return align_wavelength(medium.eps, sweep_ndim)[..., None, None]

    planes = [eps(spec.incidence)]
    for layer in spec.layers:
        if isinstance(layer, PatternedLayer):
            solid = eps(layer.medium_solid)
            p = align_pattern(layer.pattern.to(device=solid.device, dtype=solid.real.dtype), sweep_ndim)
            planes.append(solid * p + (1 - p) * eps(layer.medium_void))
        else:
            planes.append(eps(layer.medium))
    planes.append(eps(spec.transmission))
    shape = torch.broadcast_shapes(*(p.shape for p in planes), (ny, nx))
    return torch.stack([p.expand(shape) for p in planes])


class StackView:
    """Slices of a stack's structure on the pattern grid ``(ny, nx)``.

    Coordinates follow :class:`~metarcwa.observables.fields.FieldObservables`:
    ``z = 0`` is the top of the first layer, ``z < 0`` the incidence
    half-space, ``z >= z_L`` the transmission half-space; cuts are given by
    grid indices. Under a PML the patterns are edge-padded into it, as the
    solver sees them.

    Media are distinguished by object identity: reuse one :class:`Medium`
    instance for one material. Ids are assigned in stack order, starting from
    the incidence medium.

    Parameters
    ----------
    stack : Stack
        The stack to slice.
    nx, ny : int
        Grid resolution along ``a1`` and ``a2``.
    """
    def __init__(self, stack: Stack, nx: int, ny: int):
        self.stack = stack
        self.nx = nx
        self.ny = ny

    # Helpers
    @property
    def interfaces(self) -> torch.Tensor:
        """Positions ``z_0 = 0, z_1, …, z_L`` of the layer boundaries."""
        lattice = self.stack.lattice
        z0 = torch.zeros((), dtype=lattice.dtype, device=lattice.device)
        return torch.stack([z0, *(torch.as_tensor(l.thickness) for l in self.stack.layers)]).cumsum(0)

    @property
    def pml_mask(self) -> torch.Tensor:
        """Boolean ``[ny, nx]`` mask of the PML pixels, the same at every depth
        (all ``False`` without a PML). Cuts: ``pml_mask[j, :]``, ``pml_mask[:, i]``."""
        lattice = self.stack.lattice
        if self.stack.pml is None:
            return torch.zeros(self.ny, self.nx, dtype=torch.bool, device=lattice.device)
        spec = self.stack.pml.spec(lattice, self.nx, self.ny)
        return ~spec.physical_mask(self.ny, self.nx, lattice.device)

    def element_index(self, z) -> torch.Tensor:
        """Stack element of each depth: 0 incidence, k + 1 layer k, L + 1 transmission."""
        bounds = self.interfaces
        z = torch.as_tensor(z, dtype=bounds.dtype, device=bounds.device).reshape(-1)
        return torch.bucketize(z.detach(), bounds.detach(), right=True)

    def _material_ids(self) -> tuple[list[tuple[int, int | None]], list[Medium]]:
        """Per element (incidence, *layers, transmission): (solid_id, void_id | None), plus the unique media."""
        ids: dict[Medium, int] = {}
        def get(m):
            return ids.setdefault(m, len(ids))
        elems = [(get(self.stack.incidence), None)]
        for layer in self.stack.layers:
            void = get(layer.medium_void) if layer.medium_void is not None else None
            elems.append((get(layer.medium_solid), void))
        elems.append((get(self.stack.transmission), None))
        return elems, list(ids)

    def _material_planes(self) -> tuple[torch.Tensor, list[Medium]]:
        """Material-id plane per element, ``[L+2, *G, ny, nx]``, and the unique media."""
        elems, media = self._material_ids()
        lattice = self.stack.lattice
        planes = []
        for k, (solid, void) in enumerate(elems):
            if void is None:                                   # half-space / homogeneous
                planes.append(torch.tensor(solid, device=lattice.device))
            else:
                layer = self.stack.layers[k - 1]
                pattern = layer.shape_fn(lattice, self.nx, self.ny).to(lattice.device)
                if self.stack.pml is not None:
                    pattern = self.stack.pml.pad(pattern, lattice)
                planes.append(torch.where(pattern > 0.5, solid, void))
        shape = torch.broadcast_shapes(*(p.shape for p in planes), (self.ny, self.nx))
        planes = torch.stack([p.expand(shape) for p in planes])  # [L+2, *G, ny, nx]
        return planes, media

    def _eps_planes(self, wavelength) -> torch.Tensor:
        """Permittivity plane per element, ``[L+2, *G, N_wl, ny, nx]``."""
        wavelength = torch.as_tensor(wavelength, dtype=self.stack.lattice.dtype,
                                     device=self.stack.lattice.device).reshape(-1)
        return eps_planes(self.stack.spec(wavelength, self.nx, self.ny), self.ny, self.nx)

    # API
    def material_xy(self, z) -> tuple[torch.Tensor, list[Medium]]:
        """Material ids on the pattern grid at depths ``z``.

        A patterned pixel is the solid medium where ``pattern > 0.5``.

        Parameters
        ----------
        z : torch.Tensor or float
            Absolute depths.

        Returns
        -------
        ids : torch.Tensor
            ``[*G, Nz, ny, nx]``, ``int64``; index into ``media``.
        media : list of Medium
            The unique media, in id order.
        """
        planes, media = self._material_planes()
        return planes[self.element_index(z)].movedim(0, -3), media

    def material_xz(self, j: int, z) -> tuple[torch.Tensor, list[Medium]]:
        """Material ids on grid row ``j`` (along ``a1``), ``[*G, Nz, nx]``.
        Parameters as in :meth:`material_xy`."""
        planes, media = self._material_planes()
        return planes[..., j, :][self.element_index(z)].movedim(0, -2), media

    def material_yz(self, i: int, z) -> tuple[torch.Tensor, list[Medium]]:
        """Material ids on grid column ``i`` (along ``a2``), ``[*G, Nz, ny]``.
        Parameters as in :meth:`material_xy`."""
        planes, media = self._material_planes()
        return planes[..., :, i][self.element_index(z)].movedim(0, -2), media

    def eps_xy(self, z, wavelength) -> torch.Tensor:
        """Permittivity on the pattern grid at depths ``z``.

        Patterned layers blend ``eps_solid * pattern + eps_void * (1 - pattern)``.

        Parameters
        ----------
        z : torch.Tensor or float
            Absolute depths.
        wavelength : torch.Tensor or float
            Free-space wavelength(s), flattened to ``[N_wl]``.

        Returns
        -------
        torch.Tensor
            ``[*G, N_wl, Nz, ny, nx]``, complex.
        """
        return self._eps_planes(wavelength)[self.element_index(z)].movedim(0, -3)

    def eps_xz(self, j: int, z, wavelength) -> torch.Tensor:
        """Permittivity on grid row ``j`` (along ``a1``), ``[*G, N_wl, Nz, nx]``.
        Parameters as in :meth:`eps_xy`."""
        return self._eps_planes(wavelength)[..., j, :][self.element_index(z)].movedim(0, -2)

    def eps_yz(self, i: int, z, wavelength) -> torch.Tensor:
        """Permittivity on grid column ``i`` (along ``a2``), ``[*G, N_wl, Nz, ny]``.
        Parameters as in :meth:`eps_xy`."""
        return self._eps_planes(wavelength)[..., :, i][self.element_index(z)].movedim(0, -2)
