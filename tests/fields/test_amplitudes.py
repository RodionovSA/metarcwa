# tests/fields/test_amplitudes.py
# run(fields=True): gap amplitudes, excitation, FieldSolution.

import pytest
import torch
from torch.testing import assert_close

from metarcwa import Solver
from metarcwa.solver.base import FieldSolution
from metarcwa.solver.blockmatrix import apply_vec
from tests.fields.common import make_config, make_model


def _psi(W, V, plus, minus):
    """Tangential (S, U) from forward/backward amplitudes."""
    return torch.cat([apply_vec(W, plus + minus), apply_vec(V, plus - minus)], dim=-2)


def _gap_psi(ls, fs, k):
    bg = ls.background
    return _psi(bg.W0, bg.V0, fs.a_plus[k], fs.a_minus[k])


def _flux(psi):
    """z-flux ∝ Im Σ (Sx Uy* − Sy Ux*), per excitation column."""
    Nh = psi.shape[-2] // 4
    sx, sy, ux, uy = (psi[..., i * Nh:(i + 1) * Nh, :] for i in range(4))
    return (sx * uy.conj() - sy * ux.conj()).sum(-2).imag


CASES = [dict(pml=False, modesolver="eig"), dict(pml=False, modesolver="matexp"),
         dict(pml=True, modesolver="matexp", pml_formulation="total")]


def _solve(case, **model_kw):
    case = dict(case)
    pml = case.pop("pml")
    if pml:
        model_kw.setdefault("theta", 0.0)
    solver = Solver(make_model(pml=pml, **model_kw), make_config(**case))
    return solver, solver.run(fields=True)


@pytest.mark.parametrize("case", CASES)
def test_continuity_at_every_face(case):
    """Tangential fields match across both half-space interfaces and,
    through each layer's propagator, across every finite layer."""
    solver, fs = _solve(case)
    assert isinstance(fs, FieldSolution)
    ls, ops = solver.layersolver, solver._ops
    inc = _psi(ops[0].W, ops[0].V, fs.excitation, fs.reflected)
    assert_close(inc, _gap_psi(ls, fs, 0))
    trans = _psi(ops[-1].W, ops[-1].V, fs.transmitted, torch.zeros_like(fs.transmitted))
    assert_close(trans, _gap_psi(ls, fs, len(ops) - 2))
    for k, op in enumerate(ops[1:-1], start=1):
        T = op.transfer(ls.background, op.thickness)
        assert_close(apply_vec(T, _gap_psi(ls, fs, k - 1)), _gap_psi(ls, fs, k))


@pytest.mark.parametrize("case", CASES[:2])
def test_flux_conserved_through_lossless_stack(case):
    solver, fs = _solve(case)
    fluxes = [_flux(_gap_psi(solver.layersolver, fs, k)) for k in range(len(fs.a_plus))]
    for f in fluxes[1:]:
        assert_close(f, fluxes[0])
    assert (fluxes[0] > 0).all()


def test_flux_decreases_in_lossy_film():
    solver, fs = _solve(CASES[0], eps_film=2.0 + 0.3j)
    f0, f1 = (_flux(_gap_psi(solver.layersolver, fs, k)) for k in (0, 1))
    assert (f1 < f0 - 1e-3).all()


def test_excitation_is_specular_sp():
    """Unit s/p waves: only the (0, 0) harmonic, s ⟂ p, |s| = 1."""
    solver, fs = _solve(CASES[0])
    ls = solver.layersolver
    Nh = ls.m_flat.shape[0]
    i0 = int(((ls.m_flat == 0) & (ls.n_flat == 0)).nonzero()[0])
    c = fs.excitation
    mask = torch.zeros(2 * Nh, dtype=torch.bool)
    mask[[i0, Nh + i0]] = True
    assert c[..., ~mask, :].abs().max() == 0
    s = c[..., mask, 0]
    assert_close(s.abs().pow(2).sum(-1), torch.ones_like(s[..., 0].real))


@pytest.mark.parametrize("kind", ["reflection", "transmission"])
def test_outgoing_matches_observables(kind):
    """Specular outgoing tangential E = (s/p basis of the outgoing wave) @ Jones."""
    from metarcwa import Observables
    from metarcwa.solver.layersolver.homogeneous import homogeneous_kz
    from metarcwa.solver.polarization import sp_matrix
    solver, fs = _solve(CASES[0])
    ls, spec = solver.layersolver, solver.model_spec
    Nh = ls.m_flat.shape[0]
    i0 = int(((ls.m_flat == 0) & (ls.n_flat == 0)).nonzero()[0])
    medium, out, sign = ((spec.incidence, fs.reflected, -1.0) if kind == "reflection"
                         else (spec.transmission, fs.transmitted, 1.0))
    kz = sign * homogeneous_kz(medium.eps, ls.kx, ls.ky)[..., i0]
    n = medium.refractive_index()
    n = n.reshape(n.shape + (1,) * (kz.ndim - n.ndim))
    R = sp_matrix(ls.kx[..., i0], ls.ky[..., i0], kz, n, torch.atan2(spec.ky0, spec.kx0))
    J = Observables(fs.modal).jones(kind)
    assert_close(out[..., [i0, Nh + i0], :], R @ J)


def test_scattered_formulation():
    """Scattered amplitudes: continuity at the incidence face with no
    incoming wave, and zero field without a patterned layer."""
    solver, fs = _solve(dict(pml=True, modesolver="matexp"))
    ls, ops = solver.layersolver, solver._ops
    assert fs.excitation.abs().max() == 0
    inc = _psi(ops[0].W, ops[0].V, fs.excitation, fs.reflected)
    assert_close(inc, _gap_psi(ls, fs, 0))
    assert_close(fs.reflected, fs.modal.e_L)
    assert fs.reflected.abs().max() > 1e-4

    _, fs0 = _solve(dict(pml=True, modesolver="matexp"), patterned=False)
    for a in fs0.a_plus + fs0.a_minus:
        assert a.abs().max() == 0
