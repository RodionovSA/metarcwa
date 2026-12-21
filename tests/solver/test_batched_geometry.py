# tests/solver/test_batched_geometry.py
# Batched geometry: a patterned layer with pattern [*G, Ny, Nx] solved together
# with a wavelength/angle sweep equals a per-geometry loop. Batch convention
# [*G, N_wl, N_theta, N_phi].

import pytest
import torch
import torch.nn as nn
from torch.testing import assert_close

from metarcwa import (Config, Factorization, FieldObservables, IsotropicMedium, Lattice, Layer,
                      Model, Observables, PML, Solver, Source, Stack, StackView)
from metarcwa.model.nn_helpers import CallableModule

DT, CDT = torch.float64, torch.complex128
WVL = (1.5, 1.6)
THETA = (0.0, 0.2)
PHI = 0.3
NX = NY = 24
RADII = (0.15, 0.25, 0.32)


def _medium(eps0, slope=0.0):
    """Dispersive eps(wl) = eps0 + slope * (wl - 1.5): the wavelength axis matters."""
    return IsotropicMedium(CallableModule(lambda wl: (eps0 + slope * (wl - 1.5)).to(CDT)))


def _pillar(r):
    """Soft disk of radius ``r`` (tensor, any shape ``G``) -> ``[*G, Ny, Nx]``."""
    def shape_fn(lattice, nx, ny):
        x = (torch.arange(nx, dtype=DT) + 0.5) / nx - 0.5
        y = (torch.arange(ny, dtype=DT) + 0.5) / ny - 0.5
        rho = torch.sqrt(x[None, :] ** 2 + y[:, None] ** 2)
        return torch.sigmoid((r[..., None, None] - rho) / 0.03)
    return CallableModule(shape_fn, r) if isinstance(r, nn.Parameter) else CallableModule(shape_fn)


def _model(r_top, r_bottom=None):
    """Incidence | pillar(r_top) | film | (pillar(r_bottom)) | substrate."""
    t = lambda v: v if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=DT)
    solid, void = _medium(4.0 + 0.2j, 1.5), _medium(1.0)
    layers = [Layer(solid, thickness=0.3, medium_void=void, shape_fn=_pillar(t(r_top))),
              Layer(_medium(2.0, -0.5), thickness=0.1)]
    if r_bottom is not None:
        layers.append(Layer(solid, thickness=0.2, medium_void=void, shape_fn=_pillar(t(r_bottom))))
    stack = Stack(_medium(1.0), layers, _medium(2.25), Lattice.rectangular(1.0, 1.0))
    source = Source(wavelength=torch.tensor(WVL, dtype=DT), theta=torch.tensor(THETA, dtype=DT),
                    phi=torch.tensor(PHI, dtype=DT))
    return Model(stack, source)


def _config(**kw):
    base = dict(dtype=DT, nx=NX, ny=NY, m=2, n=2, truncation="rectangular", factorization=None)
    base.update(kw)
    return Config(**base)


def _dense(sol):
    Nh = sol.prepared.layersolver.m_flat.shape[0]
    return sol.S11.to_dense(Nh), sol.S21.to_dense(Nh)


def _jones(sol):
    obs = Observables(sol)
    return torch.stack([obs.jones("reflection"), obs.jones("transmission"),
                        obs.jones("transmission", out_order=(1, 0))])


SWEEP = (len(WVL), len(THETA), 1)


# -- S-matrix and Observables ------------------------------------------------

@pytest.mark.parametrize("modesolver", ["eig", "matexp"])
def test_batched_equals_loop(modesolver):
    cfg = _config(modesolver=modesolver)
    sol = Solver(_model(torch.tensor(RADII, dtype=DT)), cfg).run()
    S11, S21 = _dense(sol)
    J = _jones(sol)
    assert S11.shape[:-2] == (len(RADII), *SWEEP)
    assert J.shape == (3, len(RADII), *SWEEP, 2, 2)
    for g, r in enumerate(RADII):
        ref = Solver(_model(r), cfg).run()
        R11, R21 = _dense(ref)
        assert_close(S11[g], R11)
        assert_close(S21[g], R21)
        assert_close(J[:, g], _jones(ref))


def test_unbatched_shapes_unchanged():
    sol = Solver(_model(RADII[0]), _config()).run()
    assert _dense(sol)[0].shape[:-2] == SWEEP
    assert Observables(sol).jones("reflection").shape == (*SWEEP, 2, 2)


def test_singleton_batch_equals_unbatched():
    cfg = _config()
    S1 = _dense(Solver(_model(torch.tensor([RADII[1]], dtype=DT)), cfg).run())[0]
    S0 = _dense(Solver(_model(RADII[1]), cfg).run())[0]
    assert S1.shape == (1, *S0.shape)
    assert_close(S1[0], S0)


def test_broadcast_geometry_between_layers():
    """Top layer G = [2, 3], bottom layer G = [3]: batch [2, 3, *sweep]."""
    cfg = _config()
    r_top = torch.tensor([RADII, [0.2, 0.28, 0.1]], dtype=DT)
    r_bot = torch.tensor([0.3, 0.12, 0.22], dtype=DT)
    S11 = _dense(Solver(_model(r_top, r_bot), cfg).run())[0]
    assert S11.shape[:-2] == (2, 3, *SWEEP)
    for i in range(2):
        for j in range(3):
            ref = _dense(Solver(_model(float(r_top[i, j]), float(r_bot[j])), cfg).run())[0]
            assert_close(S11[i, j], ref)


def test_broadcast_singleton_layer_batch():
    """G = [3] with G = [1] in another layer."""
    cfg = _config()
    r_bot = torch.tensor([0.27], dtype=DT)
    S11 = _dense(Solver(_model(torch.tensor(RADII, dtype=DT), r_bot), cfg).run())[0]
    assert S11.shape[:-2] == (len(RADII), *SWEEP)
    for g, r in enumerate(RADII):
        assert_close(S11[g], _dense(Solver(_model(r, 0.27), cfg).run())[0])


# -- batched TVF ----------------------------------------------------------------

def _tvf(modesolver=None, **kw):
    return _config(modesolver=modesolver, factorization=Factorization(**kw))


def test_tvf_singleton_batch_equals_unbatched():
    cfg = _tvf()
    S1 = _dense(Solver(_model(torch.tensor([RADII[1]], dtype=DT)), cfg).run())[0]
    S0 = _dense(Solver(_model(RADII[1]), cfg).run())[0]
    assert S1.shape == (1, *S0.shape)
    assert_close(S1[0], S0)


@pytest.mark.parametrize("modesolver", ["eig", "matexp"])
def test_tvf_batched_equals_loop(modesolver):
    cfg = _tvf(modesolver)
    sol = Solver(_model(torch.tensor(RADII, dtype=DT)), cfg).run()
    S11, S21 = _dense(sol)
    J = _jones(sol)
    for g, r in enumerate(RADII):
        ref = Solver(_model(r), cfg).run()
        R11, R21 = _dense(ref)
        assert_close(S11[g], R11)
        assert_close(S21[g], R21)
        assert_close(J[:, g], _jones(ref))


def test_tvf_broadcast_geometry_between_layers():
    cfg = _tvf()
    r_top = torch.tensor([RADII, [0.2, 0.28, 0.1]], dtype=DT)
    r_bot = torch.tensor([0.3, 0.12, 0.22], dtype=DT)
    S11 = _dense(Solver(_model(r_top, r_bot), cfg).run())[0]
    for i in range(2):
        for j in range(3):
            ref = _dense(Solver(_model(float(r_top[i, j]), float(r_bot[j])), cfg).run())[0]
            assert_close(S11[i, j], ref)


def test_tvf_once_per_unique_pattern(monkeypatch):
    """Duplicates are merged and wavelength/angle sweeps add no TVF solves."""
    from metarcwa.solver.tvf.tvf import TVF
    solved = []
    original = TVF._optimize

    def spy(self, field):
        solved.append(field.shape[0])
        return original(self, field)

    monkeypatch.setattr(TVF, "_optimize", spy)
    radii = torch.tensor([RADII[0], RADII[1], RADII[0], RADII[2], RADII[1]], dtype=DT)
    sol = Solver(_model(radii), _tvf(batch_chunk_size=None)).run()
    assert solved == [3]                          # 3 unique patterns, 2 wavelengths x 2 angles
    S11 = _dense(sol)[0]
    assert torch.equal(S11[0], S11[2]) and torch.equal(S11[1], S11[4])

    solved.clear()
    Solver(_model(RADII[0]), _tvf()).run()
    assert solved == [1]


def test_tvf_chunk_size_invariant():
    radii = torch.tensor(RADII, dtype=DT)
    ref = _dense(Solver(_model(radii), _tvf(batch_chunk_size=1)).run())[0]
    for chunk in (2, None):
        assert_close(_dense(Solver(_model(radii), _tvf(batch_chunk_size=chunk)).run())[0], ref)


def test_tvf_continuous_fields_batched_equals_loop():
    cfg = _tvf()
    fo = FieldObservables(Solver(_model(torch.tensor(RADII, dtype=DT)), cfg).run(fields=True))
    xy = fo.field_xy(Z, ("Ex", "Ey"), reconstruct="continuous")
    et, dn = fo.continuous_fourier(Z)
    for g, r in enumerate(RADII):
        ref = FieldObservables(Solver(_model(r), cfg).run(fields=True))
        assert_close(xy[g], ref.field_xy(Z, ("Ex", "Ey"), reconstruct="continuous"))
        ret, rdn = ref.continuous_fourier(Z)
        assert_close(et[g], ret)
        assert_close(dn[g], rdn)


def test_batch_chunk_size_config(tmp_path):
    cfg = _tvf(batch_chunk_size=4)
    path = tmp_path / "config.yaml"
    cfg.to_yaml(path)
    assert Config.from_yaml(path).factorization.batch_chunk_size == 4
    cfg = _tvf(batch_chunk_size=None)
    cfg.to_yaml(path)
    assert Config.from_yaml(path).factorization.batch_chunk_size is None
    assert Factorization().batch_chunk_size == 1
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="batch_chunk_size"):
            Factorization(batch_chunk_size=bad)


# -- reprepare and autograd ---------------------------------------------------

def test_reprepare_batched_layer():
    cfg = _config()
    r = nn.Parameter(torch.tensor(RADII, dtype=DT))
    model = _model(r)
    solver = Solver(model, cfg)
    with torch.no_grad():
        r.add_(0.03)
    S11 = _dense(solver.reprepare([0]).run())[0]
    assert_close(S11, _dense(Solver(model, cfg).run())[0])


def test_gradient_equals_per_geometry_gradients():
    cfg = _config()
    loss = lambda sol: Observables(sol).jones("transmission").abs().pow(2).sum()
    r = nn.Parameter(torch.tensor(RADII, dtype=DT))
    loss(Solver(_model(r), cfg).run()).backward()
    for g, r0 in enumerate(RADII):
        rg = nn.Parameter(torch.tensor(r0, dtype=DT))
        loss(Solver(_model(rg), cfg).run()).backward()
        assert_close(r.grad[g], rg.grad)


# -- PML scattered-field formulation -------------------------------------------

def _ridge(w):
    def shape_fn(lattice, nx, ny):
        x = ((torch.arange(nx, dtype=DT) + 0.5) / nx - 0.5) * 2.0
        return (x.abs() < w[..., None, None]).to(DT).expand(*w.shape, ny, nx)
    return CallableModule(shape_fn)


def _pml_model(w):
    w = torch.as_tensor(w, dtype=DT)
    layers = [Layer(_medium(2.0, 0.5), thickness=0.15),
              Layer(_medium(4.0, 1.0), medium_void=_medium(1.0), shape_fn=_ridge(w), thickness=0.25)]
    stack = Stack(_medium(1.0), layers, _medium(2.25), Lattice.rectangular(2.0, 0.5),
                  pml=PML(width=(0.5, 0.0)))
    return Model(stack, Source(wavelength=torch.tensor((0.8, 0.9), dtype=DT),
                               theta=torch.tensor((0.0, 0.2), dtype=DT),
                               phi=torch.tensor(0.0, dtype=DT)))


def _pml_config(**kw):
    return _config(nx=64, ny=4, m=8, n=0, **kw)


@pytest.mark.parametrize("modesolver", ["eig", "matexp"])
def test_pml_scattered_batched_equals_loop(modesolver):
    widths = (0.1, 0.2, 0.3)
    cfg = _pml_config(modesolver=modesolver)
    sol = Solver(_pml_model(widths), cfg).run()
    obs = Observables(sol)
    J = torch.stack([obs.jones("reflection"), obs.jones("transmission")])
    ext = obs.extinction()
    assert J.shape[1:-2] == (3, 2, 2, 1)
    for g, w in enumerate(widths):
        ref = Observables(Solver(_pml_model(w), cfg).run())
        assert_close(J[:, g], torch.stack([ref.jones("reflection"), ref.jones("transmission")]))
        assert_close(ext[g], ref.extinction())


def test_pml_scattered_tvf_batched_equals_loop():
    widths = (0.1, 0.2, 0.3)
    cfg = _pml_config(factorization=Factorization())
    obs = Observables(Solver(_pml_model(widths), cfg).run())
    J = obs.jones("transmission")
    for g, w in enumerate(widths):
        assert_close(J[g], Observables(Solver(_pml_model(w), cfg).run()).jones("transmission"))


# -- fields -------------------------------------------------------------------

Z = torch.tensor([-0.1, 0.15, 0.35, 0.5], dtype=DT)


@pytest.mark.parametrize("modesolver", ["eig", "matexp"])
def test_fields_batched_equals_loop(modesolver):
    cfg = _config(modesolver=modesolver)
    fo = FieldObservables(Solver(_model(torch.tensor(RADII, dtype=DT)), cfg).run(fields=True))
    four = fo.fourier(Z)
    xy = fo.field_xy(Z, ("Ex", "Ez", "Hy"))
    sz = fo.poynting_z(Z)
    assert four.shape[:4] == (len(RADII), *SWEEP)
    for g, r in enumerate(RADII):
        ref = FieldObservables(Solver(_model(r), cfg).run(fields=True))
        assert_close(four[g], ref.fourier(Z))
        assert_close(xy[g], ref.field_xy(Z, ("Ex", "Ez", "Hy")))
        assert_close(sz[g], ref.poynting_z(Z))


def test_absorption_map_batched_equals_loop():
    cfg = _config()
    fo = FieldObservables(Solver(_model(torch.tensor(RADII, dtype=DT)), cfg).run(fields=True))
    a = fo.absorption_map(Z, excitation=(1.0, 0.0))
    assert a[:, ..., 1, :, :].abs().amax() > 0                       # inside the lossy pillar layer
    for g, r in enumerate(RADII):
        ref = FieldObservables(Solver(_model(r), cfg).run(fields=True))
        assert_close(a[g], ref.absorption_map(Z, excitation=(1.0, 0.0)))


def test_pml_fields_batched_equals_loop():
    widths = (0.1, 0.3)
    cfg = _pml_config()
    fo = FieldObservables(Solver(_pml_model(widths), cfg).run(fields=True))
    for which in ("total", "scattered"):
        f = fo.fourier(Z, ("Ex", "Ez"), which=which)
        for g, w in enumerate(widths):
            ref = FieldObservables(Solver(_pml_model(w), cfg).run(fields=True))
            assert_close(f[g], ref.fourier(Z, ("Ex", "Ez"), which=which))


# -- viz ----------------------------------------------------------------------

def test_viz_smoke_batched():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from metarcwa.viz import plot_eps, plot_field, plot_structure
    from metarcwa.viz._sampling import field_series

    cfg = _config()
    model = _model(torch.tensor(RADII, dtype=DT))
    fo = FieldObservables(Solver(model, cfg).run(fields=True))
    x = torch.linspace(-0.5, 0.5, 7, dtype=DT)
    vals = field_series(fo, x, torch.zeros_like(x), Z)
    for g, r in enumerate(RADII):
        ref = FieldObservables(Solver(_model(r), cfg).run(fields=True))
        assert_close(vals[g], field_series(ref, x, torch.zeros_like(x), Z))

    view = StackView(model.stack, NX, NY)
    assert view.eps_xy(Z, WVL).shape == (len(RADII), len(WVL), len(Z), NY, NX)
    _, ax = plt.subplots(1, 4)
    plot_structure(view, "xz", batch=(2,), ax=ax[0])
    plot_eps(view, "xy", wavelength=WVL, batch=(2, 1), ax=ax[1])
    plot_eps(fo, "xz", batch=(2, 1, 0, 0), ax=ax[2])
    plot_field(fo, "xz", "Ex", batch=(2, 1, 1, 0), n=16, ax=ax[3])
    plt.close("all")
