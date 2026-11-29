# tests/fields/common.py
# Small shared stacks for the field-solver tests (1D, uniform along y).

import torch

from metarcwa import Config, IsotropicMedium, Lattice, Layer, Model, PML, Source, Stack
from metarcwa.model.nn_helpers import CallableModule

DT, CDT = torch.float64, torch.complex128


def medium(eps):
    return IsotropicMedium(CallableModule(lambda wl: torch.full_like(wl, eps, dtype=CDT)))


def ridge(L, frac=0.15):
    def shape_fn(lattice, nx, ny):
        x = ((torch.arange(nx, dtype=DT) + 0.5) / nx - 0.5) * L
        return ((x.abs() < frac * L).to(DT))[None, :].expand(ny, nx)
    return CallableModule(shape_fn)


def make_model(pml=False, theta=0.2, eps_film=2.0, eps_inc=1.0, eps_t=2.25,
               patterned=True, wavelength=(0.8, 0.9), phi=0.0, ridge_thickness=0.3):
    """Incidence | film 0.2 | (ridge) | transmission."""
    L = 2.0 if pml else 1.0
    layers = [Layer(medium_solid=medium(eps_film), thickness=0.2)]
    if patterned:
        layers.append(Layer(medium_solid=medium(4.0), medium_void=medium(1.0),
                            shape_fn=ridge(L), thickness=ridge_thickness))
    stack = Stack(medium(eps_inc), layers, medium(eps_t), Lattice.rectangular(L, 0.5),
                  pml=PML(width=(0.5, 0.0)) if pml else None)
    as64 = lambda v: torch.as_tensor(v, dtype=DT)
    return Model(stack, Source(wavelength=as64(list(wavelength)), theta=as64(theta),
                               phi=as64(phi)))


def make_config(**kw):
    base = dict(dtype=DT, nx=64, ny=4, m=6, n=0, truncation="rectangular", factorization=None)
    base.update(kw)
    return Config(**base)
