# tests/fields/test_continuous.py
# reconstruct="continuous": E rebuilt from E_T and D_N in TVF-factorized layers.

import pytest
import torch
from torch.testing import assert_close

from metarcwa import FieldObservables, Lattice, Layer, Model, PML, Solver, Source, Stack
from metarcwa.solver.config import Factorization
from tests.fields.common import DT, make_config, make_model, medium, ridge


def _lossy_ridge(modesolver="eig", factorization=True, m=10):
    as64 = lambda v: torch.as_tensor(v, dtype=DT)
    layers = [Layer(medium_solid=medium(4.0 + 0.5j), medium_void=medium(1.0),
                    shape_fn=ridge(1.0, 0.25), thickness=0.3)]
    stack = Stack(medium(1.0), layers, medium(2.25), Lattice.rectangular(1.0, 0.5))
    model = Model(stack, Source(wavelength=as64([0.9]), theta=as64(0.2), phi=as64(0.0)))
    cfg = make_config(m=m, nx=128, modesolver=modesolver,
                      factorization=Factorization() if factorization else None)
    return FieldObservables(Solver(model, cfg).run(fields=True))


def _layer_absorption(fo, reconstruct, n=100):
    z0, z1 = fo.interfaces[0], fo.interfaces[1]
    z = z0 + (torch.arange(n, dtype=DT) + 0.5) * (z1 - z0) / n        # midpoint rule
    a = fo.absorption_map(z, reconstruct=reconstruct).mean((-3, -2))   # [*B, Nz, 2]
    flux = fo.poynting_z(torch.stack([z0 + 1e-9, z1 - 1e-9]))         # [*B, 2, 2]
    return a.sum(-2) * (z1 - z0) / n, flux[..., 0, :] - flux[..., 1, :]


def test_absorption_matches_flux_difference():
    fo = _lossy_ridge()
    A_c, A_flux = _layer_absorption(fo, "continuous")
    A_f, _ = _layer_absorption(fo, "fourier")
    assert_close(A_c, A_flux, rtol=1e-3, atol=0)
    # p-polarization (E normal to the edges) is where the Fourier series rings.
    assert (A_f[..., 1] - A_flux[..., 1]).abs() > 10 * (A_c[..., 1] - A_flux[..., 1]).abs()


def test_without_factorization_equals_fourier():
    fo = _lossy_ridge(factorization=False, m=5)
    z = torch.tensor([-0.1, 0.1, 0.2, 0.4], dtype=DT)
    assert_close(fo.field_xy(z, reconstruct="continuous"), fo.field_xy(z))


def test_cuts_match_plane():
    fo = _lossy_ridge(m=5)
    z = torch.tensor([0.05, 0.15, 0.25], dtype=DT)
    xy = fo.field_xy(z, reconstruct="continuous")
    assert_close(fo.field_xz(1, z, reconstruct="continuous"), xy[..., 1, :, :])
    assert_close(fo.field_yz(40, z, reconstruct="continuous"), xy[..., :, 40, :])
    pts = fo.field_points([40, 7, 64], [2, 1, 0], z, reconstruct="continuous")
    ref = torch.stack([xy[..., 0, :, 2, 40, :], xy[..., 1, :, 1, 7, :], xy[..., 2, :, 0, 64, :]], -3)
    assert_close(pts, ref)


def test_normal_d_continuous_across_edge():
    """D_x = eps Ex is continuous across the ridge edge with "continuous";
    the Fourier sum of Ex jumps by a ringing overshoot there."""
    fo = _lossy_ridge()
    z = torch.tensor([0.15], dtype=DT)
    eps = 1 / fo._factorization(1)[2][..., 0, :]                         # [*B', nx]
    edge = int((eps.real.flatten(0, -2)[0] > 2).nonzero()[0, 0])                     # first ridge pixel
    jump = {}
    for r in ("fourier", "continuous"):
        ex = fo.field_xz(0, z, "Ex", reconstruct=r)[..., 0, 0, :, 1]  # p excitation, [*B, nx]
        d = eps * ex
        jump[r] = (d[..., edge] - d[..., edge - 1]).abs().max() / d.abs().max()
    assert jump["continuous"] < 0.1
    assert jump["fourier"] > 3 * jump["continuous"]


def test_matexp_matches_eig():
    z = torch.tensor([0.05, 0.15, 0.25], dtype=DT)
    e = _lossy_ridge("eig", m=5).field_xy(z, "E", reconstruct="continuous")
    x = _lossy_ridge("matexp", m=5).field_xy(z, "E", reconstruct="continuous")
    assert_close(x, e, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("phi", [0.0, 1.5707963267948966])         # normal, tilt along periodic y
def test_scattered_formulation(phi):
    theta = 0.0 if phi == 0.0 else 0.4
    fos = {}
    for form in ("total", "scattered"):
        cfg = make_config(pml_formulation=form, factorization=Factorization())
        model = make_model(pml=True, theta=theta, phi=phi, ridge_thickness=0.4,
                           wavelength=(0.9,))
        fos[form] = FieldObservables(Solver(model, cfg).run(fields=True))
    z = torch.tensor([0.25, 0.4, 0.55], dtype=DT)                    # inside the ridge
    sca = fos["scattered"]
    tot = sca.field_xz(1, z, reconstruct="continuous")
    assert_close(tot, fos["total"].field_xz(1, z, reconstruct="continuous"), rtol=1e-6, atol=1e-8)
    parts = (sca.field_xz(1, z, which="scattered", reconstruct="continuous")
             + sca.field_xz(1, z, which="background", reconstruct="continuous"))
    assert_close(tot, parts)


def test_tilt_along_pml_axis_background_exact():
    """Under a tilt along the PML axis the background is split in its own
    frame (exact plane wave): away from the ridge, where E is continuous,
    "continuous" agrees with "fourier" (which adds the exact background)."""
    L = 2.0
    layers = [Layer(medium_solid=medium(4.0 + 0.5j), medium_void=medium(1.0),
                    shape_fn=ridge(L, 0.15), thickness=0.3)]
    stack = Stack(medium(1.0), layers, medium(2.25), Lattice.rectangular(L, 0.5),
                  pml=PML(width=(0.5, 0.0)))
    as64 = lambda v: torch.as_tensor(v, dtype=DT)
    model = Model(stack, Source(wavelength=as64([0.9]), theta=as64(0.3), phi=as64(0.0)))
    nx = 256
    cfg = make_config(m=40, nx=nx, modesolver="matexp", factorization=Factorization())
    fo = FieldObservables(Solver(model, cfg).run(fields=True))
    z = torch.tensor([0.15], dtype=DT)
    x = (torch.arange(nx, dtype=DT) + 0.5) / nx * L - L / 2
    far = ((x.abs() - 0.15 * L).abs() > 0.15) & (x.abs() < L / 2 - 0.5)
    ef = fo.field_xz(0, z, "E")[..., 0, :, :, 0]                     # s excitation, [*B, 3, nx]
    ec = fo.field_xz(0, z, "E", reconstruct="continuous")[..., 0, :, :, 0]
    assert ((ec - ef)[..., far].abs().max() / ef.abs().max()) < 2e-3      # 8e-3 with grid harmonics


# -- continuous_fourier ---------------------------------------------------------

def _synth_continuous(fo, k, e_t, d_n):
    """``E_T + D_N * (1/eps)`` on the grid (no Bloch factor), ``[*B, Nz, 2, ny, nx, n]``."""
    eps_inv = fo._factorization(k)[2]                                 # [*B', ny, nx]
    return fo._synth(e_t, None, False) + fo._synth(d_n, None, False) * eps_inv[..., None, None, :, :, None]


def test_continuous_fourier_matches_field_xy():
    fo = _lossy_ridge(m=5)
    z = torch.tensor([0.05, 0.15, 0.25], dtype=DT)                    # inside the ridge (element 1)
    e_t, d_n = fo.continuous_fourier(z)
    assert e_t.shape == d_n.shape == fo.fourier(z, ("Ex", "Ey")).shape
    ref = fo.field_xy(z, ("Ex", "Ey"), bloch=False, reconstruct="continuous")
    assert_close(_synth_continuous(fo, 1, e_t, d_n), ref)


def test_continuous_fourier_outside_factorized_layers():
    fo = _lossy_ridge(m=5)
    z = torch.tensor([-0.1, 0.4], dtype=DT)                           # incidence, transmission
    e_t, d_n = fo.continuous_fourier(z)
    assert_close(e_t, fo.fourier(z, ("Ex", "Ey")))
    assert (d_n == 0).all()


def test_continuous_fourier_without_factorization():
    fo = _lossy_ridge(factorization=False, m=5)
    z = torch.tensor([-0.1, 0.15, 0.4], dtype=DT)
    e_t, d_n = fo.continuous_fourier(z)
    assert_close(e_t, fo.fourier(z, ("Ex", "Ey")))
    assert (d_n == 0).all()


def test_continuous_fourier_mixed_depths_order():
    """Depths spanning several elements, unsorted, are returned in input order."""
    fo = _lossy_ridge(m=5)
    z = torch.tensor([0.4, 0.15, -0.1, 0.05], dtype=DT)
    e_t, d_n = fo.continuous_fourier(z)
    for i, zi in enumerate(z):
        et_i, dn_i = fo.continuous_fourier(zi)
        assert_close(e_t[..., i:i + 1, :, :, :], et_i)
        assert_close(d_n[..., i:i + 1, :, :, :], dn_i)


@pytest.mark.parametrize("phi", [0.0, 1.5707963267948966])         # normal, tilt along periodic y
@pytest.mark.parametrize("which", ["total", "scattered", "background"])
def test_continuous_fourier_scattered_formulation(phi, which):
    theta = 0.0 if phi == 0.0 else 0.4
    cfg = make_config(factorization=Factorization())
    model = make_model(pml=True, theta=theta, phi=phi, ridge_thickness=0.4, wavelength=(0.9,))
    fo = FieldObservables(Solver(model, cfg).run(fields=True))
    z = torch.tensor([0.25, 0.4, 0.55], dtype=DT)                    # inside the ridge (element 2)
    e_t, d_n = fo.continuous_fourier(z, which)
    ref = fo.field_xy(z, ("Ex", "Ey"), which=which, bloch=False, reconstruct="continuous")
    assert_close(_synth_continuous(fo, 2, e_t, d_n), ref, rtol=1e-6, atol=1e-9)
