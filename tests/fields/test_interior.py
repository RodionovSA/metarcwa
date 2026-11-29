# tests/fields/test_interior.py
# FieldObservables.tangential: fields inside eigenmode elements.

import math

import pytest
import torch
from torch.testing import assert_close

from metarcwa import FieldObservables, Lattice, Layer, Model, Solver, Source, Stack
from tests.fields.common import CDT, DT, make_config, make_model, medium


def _tmm_te(eps, d, kx, wvl, z):
    """Ey(z) of a unit TE (s) wave, eps = [inc, layers..., trans], 1D TMM.

    Region r has Ey = A_r e^{j kz (z - z_r)} + B_r e^{-j kz (z - z_r)} with
    z_r its left face (0 for the incidence half-space)."""
    k0 = 2 * math.pi / wvl
    eps = torch.as_tensor(eps, dtype=CDT)
    kz = torch.sqrt(eps - kx ** 2)
    kz = torch.where(kz.imag < 0, -kz, kz)
    bounds = torch.cat([torch.zeros(1, dtype=DT), torch.tensor(d, dtype=DT).cumsum(0)])
    ref = torch.cat([torch.zeros(1, dtype=DT), bounds])           # left face per region
    n = len(eps)
    M = torch.zeros(2 * n, 2 * n, dtype=CDT)
    rhs = torch.zeros(2 * n, dtype=CDT)
    M[0, 0], rhs[0] = 1, 1                                # A_inc = 1
    M[1, 2 * n - 1] = 1                                   # B_trans = 0
    for i in range(n - 1):                                # interface region i | i+1
        h = bounds[i] - ref[i]
        ep, em = torch.exp(1j * kz[i] * k0 * h), torch.exp(-1j * kz[i] * k0 * h)
        r = 2 + 2 * i
        M[r, 2 * i:2 * i + 4] = torch.stack([ep, em, -torch.ones_like(ep), -torch.ones_like(ep)])
        M[r + 1, 2 * i:2 * i + 4] = torch.stack([kz[i] * ep, -kz[i] * em, -kz[i + 1], kz[i + 1]])
    AB = torch.linalg.solve(M, rhs)
    reg = torch.bucketize(z, bounds, right=True)
    zl, k = z - ref[reg], kz[reg] * k0
    return AB[2 * reg] * torch.exp(1j * k * zl) + AB[2 * reg + 1] * torch.exp(-1j * k * zl)


def _homogeneous_model(eps, d, theta, wvl):
    layers = [Layer(medium_solid=medium(e), thickness=t) for e, t in zip(eps[1:-1], d)]
    stack = Stack(medium(eps[0]), layers, medium(eps[-1]), Lattice.rectangular(0.5, 0.5))
    as64 = lambda v: torch.as_tensor(v, dtype=DT)
    return Model(stack, Source(wavelength=as64([wvl]), theta=as64(theta), phi=as64(0.0)))


@pytest.mark.parametrize("eps,d,theta", [
    ([1.0, 2.25, 4.0 + 0.2j, 1.5], [0.3, 0.2], 0.4),
    # Frustrated TIR: a thick vacuum gap is evanescent (decays ~e^-10).
    ([2.25, 1.0, 2.25], [0.6], 1.0),
])
def test_homogeneous_stack_matches_tmm(eps, d, theta):
    wvl = 0.7
    solver = Solver(_homogeneous_model(eps, d, theta, wvl),
                    make_config(m=0, n=0, nx=8, ny=8))
    fo = FieldObservables(solver.run(fields=True))
    z = torch.linspace(-0.4, sum(d) + 0.4, 97, dtype=DT)
    Ey = fo.tangential(z)[0, 0, 0, :, 1, 0, 0]                      # Sy, harmonic 0, s
    kx = math.sqrt(eps[0].real if isinstance(eps[0], complex) else eps[0]) * math.sin(theta)
    # grazing_eps_reg (1e-8) bounds the agreement.
    assert_close(Ey, _tmm_te(eps, d, kx, wvl, z), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("pml", [False, True])
def test_continuity_between_elements(pml):
    """psi at the right face of element k equals psi at the left face of k+1."""
    model = make_model(pml=pml, theta=0.0 if pml else 0.2)
    solver = Solver(model, make_config(modesolver="eig", pml_formulation="total"))
    fo = FieldObservables(solver.run(fields=True))
    ops = solver._ops
    zero = torch.zeros(1, dtype=DT)
    for k in range(len(ops) - 1):
        d = zero if ops[k].thickness is None else zero + ops[k].thickness
        right = fo._element_psi(k, d)
        left = fo._element_psi(k + 1, zero)
        assert_close(right.expand_as(left), left, rtol=1e-7, atol=1e-9)
    for k in range(1, len(ops) - 1):                  # faces equal the gap fields
        assert_close(fo._element_psi(k, zero)[..., 0, :, :], fo._gap_psi(k - 1).expand(
            fo._element_psi(k, zero)[..., 0, :, :].shape), rtol=1e-7, atol=1e-9)


def test_batched_z_equals_single_z():
    solver = Solver(make_model(), make_config(modesolver="eig"))
    fo = FieldObservables(solver.run(fields=True))
    z = torch.tensor([0.45, -0.1, 0.05, 0.6, 0.25], dtype=DT)
    full = fo.tangential(z)
    for i, zi in enumerate(z):
        assert_close(full[..., i:i + 1, :, :, :], fo.tangential(zi[None]))


def test_thick_evanescent_layer_is_finite():
    """High harmonics are strongly evanescent in a thick layer; the stable
    reference planes keep every exponential bounded."""
    model = make_model(eps_film=2.0, wavelength=(0.8,))
    model.stack.layers[0].thickness.data.fill_(5.0)
    solver = Solver(model, make_config(modesolver="eig", m=10))
    fo = FieldObservables(solver.run(fields=True))
    z = torch.linspace(-1.0, 6.5, 200, dtype=DT)
    psi = fo.tangential(z)
    assert torch.isfinite(psi).all()
    assert psi.abs().max() < 50
