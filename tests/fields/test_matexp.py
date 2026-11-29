# tests/fields/test_matexp.py
# Fields inside matrix-exponential (modesolver="matexp") layers.

import pytest
import torch
from torch.testing import assert_close

from metarcwa import FieldObservables, Solver
from tests.fields.common import DT, make_config, make_model

# Points in every element, several inside the ridge (z in [0.2, 0.5]).
Z = torch.tensor([-0.15, 0.05, 0.2, 0.2137, 0.29, 0.333, 0.41, 0.4999, 0.5, 0.7], dtype=DT)


def _fo(modesolver, pml=False, **kw):
    model = make_model(pml=pml, theta=0.0 if pml else 0.3)
    extra = {"pml_formulation": "total"} if pml else {}
    solver = Solver(model, make_config(modesolver=modesolver, **extra, **kw))
    return solver, FieldObservables(solver.run(fields=True))


@pytest.mark.parametrize("pml", [False, True])
def test_matexp_matches_eig(pml):
    _, fo_e = _fo("eig", pml=pml)
    _, fo_m = _fo("matexp", pml=pml)
    assert_close(fo_m.fourier(Z), fo_e.fourier(Z), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("slices", [1, 3, 6])
def test_independent_of_slice_count(slices):
    _, fo_ref = _fo("eig")
    _, fo = _fo("matexp", matexp_slices=slices)
    assert_close(fo.fourier(Z, "tangential"), fo_ref.fourier(Z, "tangential"),
                 rtol=1e-6, atol=1e-7)


def test_aligned_grid_reuses_offsets():
    """A z grid aligned with the slices needs one expm per distinct offset;
    it gives the same fields as an unaligned grid evaluated point by point."""
    solver, fo = _fo("matexp", matexp_slices=4)
    h = solver._ops[2].thickness / 4
    z = fo.interfaces[1] + torch.arange(1, 16, dtype=DT) * (h / 4)  # 4 offsets per slice
    calls = []
    orig = torch.linalg.matrix_exp
    torch.linalg.matrix_exp = lambda x: (calls.append(x.shape), orig(x))[1]
    try:
        full = fo.fourier(z, "tangential")
    finally:
        torch.linalg.matrix_exp = orig
    expm_batches = [s for s in calls if s[-1] == s[-2] and s[-1] > 4]
    assert any(s[-3] == 4 for s in expm_batches)                     # 4 unique offsets
    for i in (0, 5, 11):
        assert_close(full[..., i:i + 1, :, :, :], fo.fourier(z[i:i + 1], "tangential"))


def test_hz_continuous_at_ridge_faces():
    """Hz continuity at the ridge faces with matexp."""
    solver, fo = _fo("matexp")
    zero = torch.zeros(1, dtype=DT)
    d = zero + solver._ops[2].thickness
    assert_close(fo._element_fields(2, zero, ("Hz",)), fo._element_fields(1, zero + 0.2, ("Hz",)),
                 rtol=1e-6, atol=1e-8)
    assert_close(fo._element_fields(2, d, ("Hz",)), fo._element_fields(3, zero, ("Hz",)),
                 rtol=1e-6, atol=1e-8)
