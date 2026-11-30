# tests/fields/test_realspace.py
# Normal components (Ez, Hz) and the real-space wrappers of FieldObservables.

import pytest
import torch
from torch.testing import assert_close

from metarcwa import FieldObservables, Solver
from metarcwa.solver.convolution import convolution_matrix
from tests.fields.common import DT, make_config, make_model


def _fo(pml=False, **kw):
    model = make_model(pml=pml, theta=0.0 if pml else 0.3)
    cfg = make_config(modesolver="eig", **({"pml_formulation": "total"} if pml else {}), **kw)
    solver = Solver(model, cfg)
    return solver, FieldObservables(solver.run(fields=True))


def _dz(fo, z, comp, h=1e-5):
    return (fo.fourier(z + h, comp) - fo.fourier(z - h, comp)) / (2 * h)


def _k_dot(fo, z, comps):
    """-j k0 (kx F_x + ky F_y) per harmonic (DIAG K, no PML)."""
    ls = fo.modal.prepared.layersolver
    f = fo.fourier(z, comps)                                         # [*B, Nz, 2, Nh, 2]
    k0 = fo._k0(ls.kx.ndim - 1)[..., None, None, None]
    kx, ky = ls.kx[..., None, :, None], ls.ky[..., None, :, None]
    return -1j * k0 * (kx * f[..., 0, :, :] + ky * f[..., 1, :, :])


def test_div_E_zero_in_homogeneous_regions():
    """∂z Ez = -j k0 (kx Ex + ky Ey) in the film and both half-spaces."""
    _, fo = _fo()
    z = torch.tensor([-0.2, 0.1, 0.8], dtype=DT)                    # inc, film, trans
    assert_close(_dz(fo, z, "Ez")[..., 0, :, :], _k_dot(fo, z, ("Ex", "Ey")),
                 rtol=1e-6, atol=1e-6)


def test_div_H_zero_everywhere():
    """∂z Hz = -j k0 (kx Hx + ky Hy), including inside the patterned layer."""
    _, fo = _fo()
    z = torch.tensor([-0.2, 0.1, 0.35, 0.45, 0.8], dtype=DT)
    assert_close(_dz(fo, z, "Hz")[..., 0, :, :], _k_dot(fo, z, ("Hx", "Hy")),
                 rtol=1e-6, atol=1e-6)


def test_normal_D_and_B_continuous():
    """[[eps]] Ez and Hz are continuous across the film | ridge | substrate faces."""
    solver, fo = _fo()
    ls, spec, ops = solver.layersolver, solver.model_spec, solver._ops
    zero = torch.zeros(1, dtype=DT)

    def d_z(k, z):
        ez = fo._element_fields(k, z, ("Ez",))[..., 0, :, :]          # [*B, 1, Nh, 2]
        if k == 2:                                                   # ridge
            conv = convolution_matrix(ls.eps_grid(spec.layers[1])[0].to(ez.dtype),
                                      ls.m_flat, ls.n_flat)
            return conv[:, None, None, None] @ ez
        return fo._eps_solve(k)(torch.ones_like(ez)).reciprocal() * ez

    for k in (1, 2):                                                 # faces k | k+1
        d = zero + ops[k].thickness
        assert_close(d_z(k, d), d_z(k + 1, zero), rtol=1e-6, atol=1e-8)
        assert_close(fo._element_fields(k, d, ("Hz",)), fo._element_fields(k + 1, zero, ("Hz",)),
                     rtol=1e-6, atol=1e-8)


def test_cuts_and_points_match_xy_plane():
    solver, fo = _fo()
    cfg = solver.config
    z = torch.tensor([-0.1, 0.25, 0.4], dtype=DT)
    xy = fo.field_xy(z)                                              # [*B, Nz, 6, ny, nx, 2]
    j, i = 2, 5
    assert_close(fo.field_xz(j, z), xy[..., j, :, :])               # [*B, Nz, 6, nx, 2]
    assert_close(fo.field_yz(i, z), xy[..., :, i, :])
    ii, jj = [i, 0, 7], [j, 3, 1]
    pts = fo.field_points(ii, jj, z)
    assert_close(pts, torch.stack([xy[..., q, :, jj[q], ii[q], :] for q in range(len(z))], dim=-3))


def test_bloch_phase_and_excitation():
    solver, fo = _fo()
    z = torch.tensor([0.25], dtype=DT)
    with_b = fo.field_xz(1, z)
    no_b = fo.field_xz(1, z, bloch=False)
    ls, cfg, spec = solver.layersolver, solver.config, solver.model_spec
    x = torch.arange(cfg.nx, dtype=DT) / cfg.nx * spec.a1[0]
    y = 1 / cfg.ny * spec.a2[1]
    k0 = fo._k0(ls.kx.ndim - 1)
    i0 = int(((ls.m_flat == 0) & (ls.n_flat == 0)).nonzero()[0])
    ph = torch.exp(1j * k0[..., None] * (ls.kx[..., i0, None] * x + ls.ky[..., i0, None] * y))
    assert_close(with_b, no_b * ph[..., None, None, :, None])
    a = torch.tensor([0.6, 0.8j], dtype=torch.complex128)
    assert_close(fo.field_xz(1, z, excitation=a), (with_b * a).sum(-1))


def test_pml_total_field_runs_and_hz_continuous():
    solver, fo = _fo(pml=True)
    zero = torch.zeros(1, dtype=DT)
    d = zero + solver._ops[2].thickness
    assert_close(fo._element_fields(2, d, ("Hz",)), fo._element_fields(3, zero, ("Hz",)),
                 rtol=1e-6, atol=1e-8)
    E = fo.field_xy(torch.tensor([0.3], dtype=DT), components="E")
    assert torch.isfinite(E).all()


def test_off_grid_index_raises():
    solver, fo = _fo()
    with pytest.raises(ValueError):
        fo.field_xz(solver.config.ny, 0.1)
    with pytest.raises(ValueError):
        fo.field_points([0], [0, 1], [0.1, 0.2])


def test_unknown_component_raises():
    _, fo = _fo()
    with pytest.raises(ValueError):
        fo.fourier(0.1, "Bz")
