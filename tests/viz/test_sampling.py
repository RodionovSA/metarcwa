# tests/viz/test_sampling.py
# Real-coordinate sampling: nearest-pixel folding and Fourier-series field evaluation.

import math

import pytest
import torch
from torch.testing import assert_close

from metarcwa import (FieldObservables, Lattice, Layer, Model, Solver, Source, Stack)
from metarcwa.model.nn_helpers import CallableModule
from metarcwa.solver.config import Factorization
from metarcwa.viz._sampling import field_series, fractional, pixel_index
from tests.fields.common import DT, make_config, make_model, medium


def _pixels(spec, nx, ny):
    """Cartesian coordinates of all pixels, ``[ny, nx]`` each."""
    fi = (torch.arange(nx, dtype=DT) / nx)[None, :]
    fj = (torch.arange(ny, dtype=DT) / ny)[:, None]
    return fi * spec.a1[0] + fj * spec.a2[0], fi * spec.a1[1] + fj * spec.a2[1]


def _disk(r):
    """Disk of radius ``r`` (fraction of |a1|) at the cell centre, on any lattice."""
    def shape_fn(lattice, nx, ny):
        f1 = (torch.arange(nx, dtype=DT) / nx)[None, :]
        f2 = (torch.arange(ny, dtype=DT) / ny)[:, None]
        f1, f2 = torch.broadcast_tensors(f1 - 0.5, f2 - 0.5)
        x, y = lattice.to_cartesian(f1, f2)
        return ((x ** 2 + y ** 2).sqrt() < r * lattice.a1.norm()).to(DT)
    return CallableModule(shape_fn)


def _hex_fo(factorization=None, shape_fn=None):
    as64 = lambda v: torch.as_tensor(v, dtype=DT)
    layers = [Layer(medium_solid=medium(4.0 + 0.3j), medium_void=medium(1.0),
                    shape_fn=shape_fn or _disk(0.3), thickness=0.25)]
    stack = Stack(medium(1.0), layers, medium(2.25), Lattice.hexagonal(0.6).to(DT))
    model = Model(stack, Source(wavelength=as64([0.9, 1.0]), theta=as64(0.3), phi=as64(0.5)))
    cfg = make_config(nx=24, ny=24, m=3, n=3, truncation="circular", factorization=factorization)
    return FieldObservables(Solver(model, cfg).run(fields=True))


# -- grid folding -------------------------------------------------------------

def test_fractional_roundtrip_oblique():
    lat = Lattice.hexagonal(0.6).to(DT)
    f1, f2 = torch.rand(10, dtype=DT) * 3 - 1, torch.rand(10, dtype=DT) * 3 - 1
    x, y = lat.to_cartesian(f1, f2)
    g1, g2 = fractional(lat.a1, lat.a2, x, y)
    assert_close(g1, f1)
    assert_close(g2, f2)


def test_pixel_index_at_pixels_and_periodic():
    lat = Lattice.hexagonal(0.6).to(DT)
    nx, ny = 8, 6
    i, j = torch.meshgrid(torch.arange(nx), torch.arange(ny), indexing="xy")
    x, y = lat.to_cartesian(i.to(DT) / nx, j.to(DT) / ny)
    jj, ii, inside = pixel_index(lat.a1, lat.a2, nx, ny, x, y)
    assert (ii == i).all() and (jj == j).all() and inside.all()
    jj2, ii2, inside2 = pixel_index(lat.a1, lat.a2, nx, ny, x + 2 * lat.a1[0] - lat.a2[0],
                                    y + 2 * lat.a1[1] - lat.a2[1])
    assert (ii2 == i).all() and (jj2 == j).all() and not inside2.any()


def test_pixel_index_nearest():
    lat = Lattice.rectangular(1.0, 1.0).to(DT)
    x = torch.tensor([0.0, 0.124, 0.126, 0.99, -0.01], dtype=DT)     # nx = 4: pixels at 0, .25, .5, .75
    jj, ii, inside = pixel_index(lat.a1, lat.a2, 4, 4, x, torch.zeros_like(x))
    assert ii.tolist() == [0, 0, 1, 0, 0]
    assert inside.tolist() == [True, True, True, False, True]


# -- field series ---------------------------------------------------------------

def test_series_at_pixels_equals_field_xy_1d():
    fo = FieldObservables(Solver(make_model(theta=0.3, phi=0.4), make_config()).run(fields=True))
    spec = fo.modal.prepared.model_spec
    X, Y = _pixels(spec, 64, 4)
    z = torch.tensor([-0.1, 0.1, 0.35, 0.6], dtype=DT)
    assert_close(field_series(fo, X, Y, z, "all"), fo.field_xy(z, "all"))


def test_series_at_pixels_equals_field_xy_hexagonal():
    fo = _hex_fo()
    spec = fo.modal.prepared.model_spec
    X, Y = _pixels(spec, 24, 24)
    z = torch.tensor([-0.05, 0.1, 0.3], dtype=DT)
    assert_close(field_series(fo, X, Y, z, "all"), fo.field_xy(z, "all"))


def test_series_bloch_periodicity():
    """Shifting by a lattice vector multiplies the field by the Bloch phase."""
    fo = _hex_fo()
    spec, ls = fo.modal.prepared.model_spec, fo.modal.prepared.layersolver
    x, y = torch.tensor([0.07, 0.21], dtype=DT), torch.tensor([0.11, -0.3], dtype=DT)
    z = torch.tensor([0.1], dtype=DT)
    shift = spec.a1 - 2 * spec.a2
    e0 = field_series(fo, x, y, z, "E")
    e1 = field_series(fo, x + shift[0], y + shift[1], z, "E")
    k0 = 2 * math.pi / ls.wvl.reshape(-1, 1, 1)
    ph = torch.exp(1j * k0 * (spec.kx0 * shift[0] + spec.ky0 * shift[1]))   # [*B]
    assert_close(e1, e0 * ph[..., None, None, None, None])


def _gray_disk(lattice, nx, ny):
    """Disk pattern with averaged edge pixels."""
    p = _disk(0.3)(lattice, nx, ny)
    return (p + p.roll(1, -1) + p.roll(1, -2) + p.roll((1, 1), (-2, -1))) / 4


@pytest.mark.parametrize("shape_fn", [None, CallableModule(_gray_disk)])
def test_series_continuous_at_pixels(shape_fn):
    fo = _hex_fo(Factorization(), shape_fn)
    spec = fo.modal.prepared.model_spec
    X, Y = _pixels(spec, 24, 24)
    z = torch.tensor([-0.05, 0.1, 0.2, 0.3], dtype=DT)
    got = field_series(fo, X, Y, z, "E", reconstruct="continuous")
    ref = fo.field_xy(z, "E", reconstruct="continuous")
    assert_close(got, ref)
    assert not torch.allclose(got, fo.field_xy(z, "E"), rtol=1e-3, atol=0)


def test_series_excitation_and_point_shape():
    fo = _hex_fo()
    x = torch.linspace(-0.5, 0.5, 7, dtype=DT)[:, None]
    y = torch.linspace(0.0, 0.4, 5, dtype=DT)[None, :]
    z = torch.tensor([0.1, 0.2], dtype=DT)
    full = field_series(fo, x, y, z, ("Ex", "Hz"))
    assert full.shape == (2, 1, 1, 2, 2, 7, 5, 2)
    a = torch.tensor([0.6, 0.8j])
    assert_close(field_series(fo, x, y, z, ("Ex", "Hz"), excitation=a), (full * a).sum(-1))


@pytest.mark.parametrize("which", ["total", "scattered", "background"])
@pytest.mark.parametrize("theta, phi", [(0.0, 0.0), (0.3, 0.0), (0.4, math.pi / 2)])
def test_series_pml(which, theta, phi):
    """Normal incidence, tilt along the PML axis x (the background is not
    periodic: added as an exact plane wave, no ringing at the cell edges) and
    along the periodic axis y."""
    cfg = make_config(factorization=Factorization())
    fo = FieldObservables(Solver(make_model(pml=True, theta=theta, phi=phi, ridge_thickness=0.4,
                                            wavelength=(0.9,)), cfg).run(fields=True))
    spec = fo.modal.prepared.model_spec
    X, Y = _pixels(spec, 64, 4)
    z = torch.tensor([-0.1, 0.3, 0.7], dtype=DT)
    for r in ("fourier", "continuous"):
        got = field_series(fo, X, Y, z, "E", which=which, reconstruct=r)
        assert_close(got, fo.field_xy(z, "E", which=which, reconstruct=r))
    out = field_series(fo, torch.tensor([-0.3, 1.0, 2.2], dtype=DT), 0.1, z, "Ey")
    assert out[..., 0, :].isnan().all() and out[..., 2, :].isnan().all()
    assert not out[..., 1, :].isnan().any()
    # periodic axis y tiles: a shift by a2 is the Bloch phase of the background along y
    ky = fo.modal.background.ky0 * 2 * math.pi / fo.modal.background.wavelength
    shifted = field_series(fo, 1.0, 0.1 + spec.a2[1], z, "Ey", which=which)
    ref = field_series(fo, 1.0, 0.1, z, "Ey", which=which)
    assert_close(shifted, ref * torch.exp(1j * ky * spec.a2[1]).reshape(*ky.shape, 1, 1, 1))
