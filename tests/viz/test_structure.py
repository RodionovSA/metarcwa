# tests/viz/test_structure.py
# Structure plots: plane sampling, plotted arrays, PML window, decorations.

import pytest
import torch
from torch.testing import assert_close

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from metarcwa import FieldObservables, Lattice, Layer, Solver, Stack, StackView  # noqa: E402
from metarcwa.viz import plot_eps, plot_structure  # noqa: E402
from metarcwa.viz._sampling import plane_points, sample_planes  # noqa: E402
from metarcwa.viz.structure import pick_batch  # noqa: E402
from tests.fields.common import DT, make_config, make_model, medium  # noqa: E402
from tests.viz.test_sampling import _disk  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _image(ax, shape, k=0):
    """The ``k``-th plotted mesh as a float tensor, ``nan`` where masked."""
    a = ax.collections[k].get_array()
    return torch.as_tensor(a.filled(float("nan")) if hasattr(a, "filled") else a,
                           dtype=DT).reshape(shape)


def _hex_view():
    layers = [Layer(medium_solid=medium(4.0), medium_void=medium(1.0),
                    shape_fn=_disk(0.3), thickness=0.25)]
    stack = Stack(medium(1.0), layers, medium(2.25), Lattice.hexagonal(0.6).to(DT))
    return StackView(stack, 32, 32)


# -- sampling -------------------------------------------------------------------

def test_plane_points_defaults():
    view = _hex_view()
    a1, a2 = view.stack.lattice.a1, view.stack.lattice.a2
    bounds = view.interfaces
    px, py, pz, shape, h, v = plane_points(a1, a2, 32, 32, bounds, "xz", n=50)
    assert shape == (50, 50) and px.shape == py.shape == (50,) and pz.shape == (50,)
    corners = torch.stack([a1 * s + a2 * t for s in (0, 1) for t in (0, 1)])
    assert h.min() > corners[:, 0].min() - 0.05 and h.max() < corners[:, 0].max() + 0.05
    assert (py == 0.5 * (a1[1] + a2[1]) - 0.5 / 32 * (a1[1] + a2[1])).all()   # bbox middle
    assert v.min() < bounds[0] and v.max() > bounds[-1]
    px, py, pz, shape, _, _ = plane_points(a1, a2, 32, 32, bounds, "xy", n=20)
    assert shape == (20, 20) and px.shape == (400,) and pz.shape == (1,)
    assert_close(pz, bounds[:2].mean().reshape(1))                    # middle of the first layer
    with pytest.raises(ValueError, match="plane"):
        plane_points(a1, a2, 32, 32, bounds, "zx")


def test_sample_planes_at_pixels_and_periodic():
    view = _hex_view()
    lat = view.stack.lattice
    planes, _ = view._material_planes()
    i, j = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="xy")
    x, y = lat.to_cartesian(i.reshape(-1).to(DT) / 32, j.reshape(-1).to(DT) / 32)
    z = torch.tensor([-0.1, 0.1, 0.3], dtype=DT)
    ids = sample_planes(planes, view.interfaces, lat.a1, lat.a2, x, y, z)
    assert (ids.reshape(3, 32, 32) == view.material_xy(z)[0]).all()
    shifted = sample_planes(planes, view.interfaces, lat.a1, lat.a2,
                            x + 2 * lat.a1[0] - lat.a2[0], y + 2 * lat.a1[1] - lat.a2[1], z)
    assert (shifted == ids).all()


def test_pick_batch():
    t = torch.arange(2 * 1 * 3 * 4 * 5).reshape(2, 1, 3, 4, 5)
    assert (pick_batch(t, None) == t[0, 0, 0]).all()
    assert (pick_batch(t, (1, 2, 2)) == t[1, 0, 2]).all()            # size-1 axis -> 0
    assert (pick_batch(t, (2,)) == t[0, 0, 2]).all()                 # right-aligned
    assert pick_batch(t[0, 0, 0], (1, 2)).shape == (4, 5)            # no batch axes


# -- plotted arrays ------------------------------------------------------------

def test_plot_structure_xz_matches_material_xz():
    view = StackView(make_model().stack, 64, 4)
    x = torch.arange(64, dtype=DT) / 64                               # pixel positions, L = 1
    z = torch.tensor([-0.1, 0.1, 0.3, 0.6], dtype=DT)
    ax = plot_structure(view, "xz", x=x, y=0.125, z=z)                # row j = 1
    ref = view.material_xz(1, z)[0]
    assert_close(_image(ax, (4, 64)), ref.to(DT))
    assert len(ax.get_legend().get_texts()) == len(view.material_xy(0.0)[1]) == 5
    assert len(ax.lines) == len(view.interfaces)                     # interface lines
    assert ax.get_ylim()[0] > ax.get_ylim()[1]                       # z downwards
    plot_structure(view, "xz", x=x, y=0.125, z=z, ax=ax)              # overlay keeps z downwards
    assert ax.get_ylim()[0] > ax.get_ylim()[1]


def test_plot_structure_yz_and_labels():
    view = StackView(make_model().stack, 64, 4)
    y = torch.arange(4, dtype=DT) / 4 * 0.5
    z = torch.tensor([0.3], dtype=DT)
    labels = ["air", "film", "Si", "gap", "glass"]
    ax = plot_structure(view, "yz", x=0.5, y=y, z=z, labels=labels, interfaces=False)
    assert_close(_image(ax, (1, 4)), view.material_yz(32, z)[0].to(DT))
    assert [t.get_text() for t in ax.get_legend().get_texts()] == labels
    assert len(ax.lines) == 0


def test_plot_eps_view_and_fields_agree():
    model = make_model(wavelength=(0.8, 0.9))
    view = StackView(model.stack, 64, 4)
    fo = FieldObservables(Solver(model, make_config()).run(fields=True))
    x = torch.arange(64, dtype=DT) / 64
    y = torch.arange(4, dtype=DT) / 4 * 0.5
    z = 0.35                                                          # ridge
    ref = view.eps_xy(z, 0.9)[0, 0]
    for part, f in (("real", lambda e: e.real), ("n", lambda e: e.sqrt().real)):
        _, (a, b) = plt.subplots(1, 2)
        plot_eps(view, "xy", wavelength=0.9, part=part, x=x, y=y, z=z, ax=a)
        plot_eps(fo, "xy", part=part, x=x, y=y, z=z, batch=(1, 0, 0), ax=b)
        assert_close(_image(a, (4, 64)), f(ref))
        assert_close(_image(b, (4, 64)), f(ref))
    assert len(a.figure.axes) == 4                                    # two colorbars


def test_plot_eps_errors():
    model = make_model()
    view = StackView(model.stack, 64, 4)
    with pytest.raises(ValueError, match="wavelength"):
        plot_eps(view)
    with pytest.raises(ValueError, match="part"):
        plot_eps(view, wavelength=0.9, part="phase")
    fo = FieldObservables(Solver(model, make_config()).run(fields=True))
    with pytest.raises(ValueError, match="batch"):
        plot_eps(fo, wavelength=0.9)


def test_hex_plots_smoke():
    view = _hex_view()
    _, axs = plt.subplots(1, 3)
    plot_structure(view, "xy", x=torch.linspace(-1, 1, 40), y=torch.linspace(-1, 1, 30), ax=axs[0])
    plot_structure(view, "xz", ax=axs[1], n=32)
    plot_eps(view, "yz", wavelength=1.0, part="abs", ax=axs[2], n=32)
    img = _image(axs[0], (30, 40))
    assert not img.isnan().any() and set(img.unique().tolist()) == {1.0, 2.0}


# -- PML ----------------------------------------------------------------------

def test_pml_window_not_tiled_and_shaded():
    model = make_model(pml=True)                                      # L = 2, PML width 0.5 along x
    view = StackView(model.stack, 64, 4)
    x = torch.linspace(-1.0, 3.0, 81, dtype=DT)
    ax = plot_structure(view, "xz", x=x, y=0.1, z=torch.tensor([0.3], dtype=DT))
    img = _image(ax, (1, 81))[0]
    inside = (x >= -1 / 64) & (x < 2 - 1 / 64)
    assert img[inside].isfinite().all() and img[~inside].isnan().all()
    shade = _image(ax, (1, 81), k=1)[0]
    pml = inside & ((x < 0.5 - 1 / 64) | (x >= 1.5 - 1 / 64))      # nearest-pixel edges
    assert (shade[pml] == 1).all() and shade[~pml].isnan().all()
    ax = plot_eps(view, "xz", wavelength=0.9, x=x, y=0.1, pml=False, colorbar=False,
                  ax=plt.figure().gca())
    assert len(ax.collections) == 1


def test_pml_clips_only_pml_axes():
    """PML along x only: the periodic y axis still tiles, x does not."""
    view = StackView(make_model(pml=True).stack, 64, 4)              # cell [0, 2) x [0, 0.5)
    x = torch.tensor([-0.5, 0.5, 1.0, 2.5], dtype=DT)
    y = torch.tensor([0.1, 0.6, 1.1, -0.4], dtype=DT)                 # 0.1 + k * 0.5
    ax = plot_structure(view, "xy", x=x, y=y, z=0.35)
    img = _image(ax, (4, 4))
    assert img[:, [0, 3]].isnan().all()                               # outside along x
    assert img[:, [1, 2]].isfinite().all() and (img[:, [1, 2]] == img[0, [1, 2]]).all()   # tiled along y
