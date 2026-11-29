# tests/fields/test_sweep.py
# _compose(keep=True): the retained element / prefix S-matrices.

import pytest
import torch

from metarcwa import Solver
from metarcwa.solver.base import _compose
from tests.fields.common import make_config as _config, make_model as _model

CASES = [dict(pml=False, modesolver="eig"), dict(pml=False, modesolver="matexp"),
         dict(pml=True, modesolver="matexp")]


@pytest.mark.parametrize("case", CASES)
def test_fields_flag_keeps_result(case):
    solver = Solver(_model(pml=case["pml"]), _config(modesolver=case["modesolver"]))
    sol, _ = _compose(solver._prepared, keep=False)
    sol_f, sweep = _compose(solver._prepared, keep=True)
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
    sol, sweep = _compose(solver._prepared, keep=True)
    Nh = ls.m_flat.shape[0]
    S_last = ls.smatrix(solver._ops[-1], left=False)
    S = ls.smatrix(solver._ops[0], left=True)
    for op in solver._ops[1:-1]:
        S = S.star(ls.smatrix(op))
    torch.testing.assert_close(sweep.prefixes[-1].S.d.to_dense(Nh), S.d.to_dense(Nh))
    torch.testing.assert_close(sweep.prefixes[-1].S.c.to_dense(Nh), S.c.to_dense(Nh))
    torch.testing.assert_close(sweep.elements[-1].S.a.to_dense(Nh), S_last.a.to_dense(Nh))
