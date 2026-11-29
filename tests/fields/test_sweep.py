# tests/fields/test_sweep.py
# run(fields=True): the retained element / prefix S-matrices.

import pytest
import torch

from metarcwa import Config, IsotropicMedium, Lattice, Layer, Model, PML, Solver, Source, Stack
from metarcwa.model.nn_helpers import CallableModule
from metarcwa.solver.base import run

DT, CDT = torch.float64, torch.complex128


def _medium(eps):
    return IsotropicMedium(CallableModule(lambda wl: torch.full_like(wl, eps, dtype=CDT)))


def _ridge(L):
    def shape_fn(lattice, nx, ny):
        x = ((torch.arange(nx, dtype=DT) + 0.5) / nx - 0.5) * L
        return ((x.abs() < 0.15 * L).to(DT))[None, :].expand(ny, nx)
    return CallableModule(shape_fn)


def _model(pml=False, theta=0.2):
    L = 2.0 if pml else 1.0
    layers = [Layer(medium_solid=_medium(2.0), thickness=0.2),
              Layer(medium_solid=_medium(4.0), medium_void=_medium(1.0),
                    shape_fn=_ridge(L), thickness=0.3)]
    stack = Stack(_medium(1.0), layers, _medium(2.25), Lattice.rectangular(L, 0.5),
                  pml=PML(width=(0.5, 0.0)) if pml else None)
    as64 = lambda v: torch.as_tensor(v, dtype=DT)
    return Model(stack, Source(wavelength=as64([0.8, 0.9]), theta=as64(theta), phi=as64(0.0)))


def _config(**kw):
    base = dict(dtype=DT, nx=64, ny=4, m=6, n=0, truncation="rectangular", factorization=None)
    base.update(kw)
    return Config(**base)


CASES = [dict(pml=False, modesolver="eig"), dict(pml=False, modesolver="matexp"),
         dict(pml=True, modesolver="matexp")]


@pytest.mark.parametrize("case", CASES)
def test_fields_flag_keeps_result(case):
    solver = Solver(_model(pml=case["pml"]), _config(modesolver=case["modesolver"]))
    sol = run(solver._prepared)
    sol_f, sweep = run(solver._prepared, fields=True)
    Nh = solver.layersolver.m_flat.shape[0]
    assert torch.equal(sol.S11.to_dense(Nh), sol_f.S11.to_dense(Nh))
    assert torch.equal(sol.S21.to_dense(Nh), sol_f.S21.to_dense(Nh))
    if sol.e_L is not None:
        assert torch.equal(sol.e_L, sol_f.e_L)
    n_el = len(solver._ops)
    assert len(sweep.elements) == n_el
    assert len(sweep.prefixes) == n_el - 1


def test_prefixes_compose_to_full_stack():
    """Prefix L star the last element equals the full S-matrix."""
    solver = Solver(_model(), _config())
    ls = solver.layersolver
    sol, sweep = run(solver._prepared, fields=True)
    Nh = ls.m_flat.shape[0]
    S_last = ls.smatrix(solver._ops[-1], left=False)
    S = ls.smatrix(solver._ops[0], left=True)
    for op in solver._ops[1:-1]:
        S = S.star(ls.smatrix(op))
    torch.testing.assert_close(sweep.prefixes[-1].S.d.to_dense(Nh), S.d.to_dense(Nh))
    torch.testing.assert_close(sweep.prefixes[-1].S.c.to_dense(Nh), S.c.to_dense(Nh))
    torch.testing.assert_close(sweep.elements[-1].S.a.to_dense(Nh), S_last.a.to_dense(Nh))
