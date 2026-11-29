# tests/fields/test_scattered.py
# Fields under the PML scattered-field formulation.

import math

import pytest
import torch
from torch.testing import assert_close

from metarcwa import FieldObservables, Solver
from metarcwa.solver.layersolver.matexpsolver import system_matrix
from tests.fields.common import DT, make_config, make_model

Z = torch.tensor([-0.2, 0.0, 0.1, 0.21, 0.33, 0.47, 0.5, 0.8], dtype=DT)


def _fo(modesolver, formulation="scattered", theta=0.0, phi=0.0, **kw):
    model = make_model(pml=True, theta=theta, phi=phi, **kw)
    solver = Solver(model, make_config(modesolver=modesolver, pml_formulation=formulation))
    return solver, FieldObservables(solver.run(fields=True))


@pytest.mark.parametrize("modesolver", ["eig", "matexp"])
@pytest.mark.parametrize("phi", [0.0, math.pi / 2])            # normal, tilt along periodic y
def test_total_matches_total_formulation(modesolver, phi):
    theta = 0.0 if phi == 0.0 else 0.4
    _, tot = _fo(modesolver, "total", theta=theta, phi=phi, ridge_thickness=0.9)
    _, sca = _fo(modesolver, theta=theta, phi=phi, ridge_thickness=0.9)
    z = torch.cat([Z, torch.tensor([0.95, 1.05], dtype=DT)])
    assert_close(sca.fourier(z), tot.fourier(z), rtol=1e-7, atol=1e-9)
    assert_close(sca.field_xz(0.1, z), tot.field_xz(0.1, z), rtol=1e-7, atol=1e-9)
    assert_close(sca.field_xy(z[:3]), tot.field_xy(z[:3]), rtol=1e-7, atol=1e-9)


def test_faces_match_observables():
    """Scattered tangential field at both outer faces = Observables.scattered_coefficients."""
    solver, fo = _fo("matexp", theta=0.3)
    f = fo.fourier(torch.stack([torch.zeros((), dtype=DT), fo.interfaces[-1]]),
                   "tangential", which="scattered")                 # [*B, 2, 4, Nh, 2]
    for i, kind in enumerate(("reflection", "transmission")):
        s, u = fo.scattered_coefficients(kind)
        Nh = s.shape[-2] // 2
        ref = torch.stack([s[..., :Nh, :], s[..., Nh:, :], u[..., :Nh, :], u[..., Nh:, :]], dim=-3)
        assert_close(f[..., i, :, :, :], ref.expand_as(f[..., i, :, :, :]), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("modesolver", ["eig", "matexp"])
def test_scattered_continuity_oblique(modesolver):
    """Tilt along the PML axis: the scattered field is continuous between elements."""
    solver, fo = _fo(modesolver, theta=0.3)
    ops = solver._ops
    zero = torch.zeros(1, dtype=DT)
    for k in range(len(ops) - 1):
        d = zero if ops[k].thickness is None else zero + ops[k].thickness
        right = fo._element_fields(k, d, ("Ex", "Ey", "Hx", "Hy", "Hz"))
        left = fo._element_fields(k + 1, zero, ("Ex", "Ey", "Hx", "Hy", "Hz"))
        assert_close(right, left, rtol=1e-7, atol=1e-9)


def test_eig_matches_matexp_oblique():
    _, fe = _fo("eig", theta=0.3)
    _, fm = _fo("matexp", theta=0.3)
    assert_close(fm.fourier(Z, which="scattered"), fe.fourier(Z, which="scattered"),
                 rtol=1e-6, atol=1e-8)


def test_source_ode_residual_inside_ridge():
    """d psi / d(k0 z) = A psi + f(z) for the scattered field inside the ridge."""
    solver, fo = _fo("matexp", theta=0.3, wavelength=(0.8,))
    op = solver._ops[2]
    src = fo._element_coefficients(2)[-1]
    d = op.thickness
    zl = torch.tensor([0.05, 0.13, 0.22], dtype=DT)
    h = 1e-5
    psi = lambda z: fo._element_psi(2, z)                           # [*B, Nz, 4Nh, 2]
    k0 = 2 * math.pi / 0.8
    dpsi = (psi(zl + h) - psi(zl - h)) / (2 * h * k0)
    A = system_matrix(op.P, op.Q).to_dense(op.Nh)
    mu = src.lam_bg[..., None, None, None]
    zt = (k0 * zl)[:, None, None]
    f = src.f[..., None, :, :]
    f = f[..., :2] * torch.exp(mu * zt) + f[..., 2:] * torch.exp(-mu * (zt - k0 * d))
    assert_close(dpsi, A[..., None, :, :] @ psi(zl) + f, rtol=1e-6, atol=1e-6)


def test_background_and_which():
    _, fo = _fo("matexp", theta=0.3)
    tot = fo.field_xz(0.1, Z)
    assert_close(tot, fo.field_xz(0.1, Z, which="scattered") + fo.field_xz(0.1, Z, which="background"))
    _, fo_u = _fo("matexp", theta=0.3, patterned=False)
    assert fo_u.fourier(Z, which="scattered").abs().max() == 0
    fo_p = FieldObservables(Solver(make_model(), make_config()).run(fields=True))
    with pytest.raises(ValueError):
        fo_p.fourier(Z, which="scattered")
