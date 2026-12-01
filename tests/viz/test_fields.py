# tests/viz/test_fields.py
# Field plots and the material outline overlay.

import pytest
import torch
from torch.testing import assert_close

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from metarcwa import FieldObservables, Solver, StackView  # noqa: E402
from metarcwa.solver.config import Factorization  # noqa: E402
from metarcwa.viz import plot_field, plot_outline, plot_structure  # noqa: E402
from tests.fields.common import DT, make_config, make_model  # noqa: E402
from tests.viz.test_structure import _image  # noqa: E402

X = torch.arange(64, dtype=DT) / 64                                   # pixel positions, L = 1
Z = torch.tensor([-0.1, 0.1, 0.35, 0.6], dtype=DT)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def fo():
    cfg = make_config(factorization=Factorization())
    return FieldObservables(Solver(make_model(), cfg).run(fields=True))


@pytest.mark.parametrize("reconstruct", ["fourier", "continuous"])
def test_plot_field_matches_field_xz(fo, reconstruct):
    ref = fo.field_xz(1, Z, "Ey", excitation=(0.0, 1.0), reconstruct=reconstruct)[1, 0, 0, :, 0]
    ax = plot_field(fo, "xz", "Ey", "imag", excitation="p", x=X, y=0.125, z=Z,
                    batch=(1, 0, 0), reconstruct=reconstruct)
    assert_close(_image(ax, (4, 64)), ref.imag)
    lo, hi = ax.collections[0].get_clim()
    assert lo == -hi and hi == pytest.approx(float(ref.imag.abs().max()))


def test_plot_field_parts_and_groups(fo):
    e = fo.field_xz(1, Z, "E", excitation=(0.6, 0.8))[0, 0, 0]          # [Nz, 3, nx]
    _, axs = plt.subplots(1, 3)
    plot_field(fo, "xz", "E", "intensity", excitation=(0.6, 0.8), x=X, y=0.125, z=Z, ax=axs[0])
    plot_field(fo, "xz", "E", "abs", excitation=(0.6, 0.8), x=X, y=0.125, z=Z, ax=axs[1])
    plot_field(fo, "xz", "Ez", "phase", excitation=(0.6, 0.8), x=X, y=0.125, z=Z, ax=axs[2])
    inten = (e.abs() ** 2).sum(1)
    assert_close(_image(axs[0], (4, 64)), inten)
    assert_close(_image(axs[1], (4, 64)), inten.sqrt())
    assert_close(_image(axs[2], (4, 64)), e[:, 2].angle())
    assert axs[2].collections[0].get_clim() == (-torch.pi, torch.pi)


def test_plot_field_xy_default_window(fo):
    ax = plot_field(fo, "xy", "Hx", "abs", z=0.35, n=16)
    img = _image(ax, (16, 16))
    assert img.isfinite().all() and (img >= 0).all()
    assert ax.get_xlabel() == "x" and ax.get_ylabel() == "y"


def test_plot_field_errors(fo):
    with pytest.raises(ValueError, match="part"):
        plot_field(fo, part="norm")
    with pytest.raises(ValueError, match="excitation"):
        plot_field(fo, excitation="te")
    with pytest.raises(ValueError, match="intensity"):
        plot_field(fo, component="E", part="real")


def test_plot_field_pml_scattered():
    cfg = make_config(factorization=Factorization())
    model = make_model(pml=True, theta=0.0, wavelength=(0.9,))
    fo = FieldObservables(Solver(model, cfg).run(fields=True))
    x = torch.linspace(-0.5, 2.5, 61, dtype=DT)
    ax = plot_field(fo, "xz", "Ex", "abs", which="scattered", x=x, y=0.1, z=Z)
    img = _image(ax, (4, 61))
    inside = (x >= -1 / 64) & (x < 2 - 1 / 64)
    assert img[:, inside].isfinite().all() and img[:, ~inside].isnan().all()
    assert len(ax.collections) == 2                                   # field + PML shading


# -- outline -----------------------------------------------------------------

def _contour_x(ax):
    """x of all contour vertices."""
    cs = [c for c in ax.collections if hasattr(c, "levels")][0]
    return torch.cat([torch.as_tensor(p.vertices[:, 0]) for p in cs.get_paths() if len(p.vertices)])


@pytest.mark.parametrize("source", ["view", "fo"])
def test_outline_overlay(fo, source):
    src = StackView(make_model().stack, 64, 4) if source == "view" else fo
    z = torch.linspace(0.25, 0.45, 9, dtype=DT)                       # inside the ridge
    ax = plot_field(fo, "xz", "Ex", "abs", x=X, y=0.125, z=z)
    plot_outline(src, "xz", x=X, y=0.125, z=z, ax=ax)
    xs = _contour_x(ax)
    for edge in (0.35, 0.65):                                         # ridge |x - 0.5| < 0.15
        assert (xs - edge).abs().min() < 1 / 64
    assert ax.get_ylim()[0] > ax.get_ylim()[1]


def test_outline_on_structure_xy_and_pml():
    model = make_model(pml=True)
    view = StackView(model.stack, 64, 4)
    x = torch.linspace(-0.5, 2.5, 121, dtype=DT)
    ax = plot_structure(view, "xy", x=x, z=0.35)
    plot_outline(view, "xy", x=x, z=0.35, ax=ax, colors="k")
    xs = _contour_x(ax)
    assert ((xs - 0.7).abs().min() < 0.05) and ((xs - 1.3).abs().min() < 0.05)   # ridge |x - 1| < 0.3
    assert xs.min() > -0.1 and xs.max() < 2.1                         # nothing outside the cell


# -- line profiles -------------------------------------------------------------

def test_plot_line_along_x_and_z(fo):
    from metarcwa.viz import plot_line
    ax = plot_line(fo, X, 0.125, 0.35, "Ey", "imag", excitation="p", batch=(1, 0, 0))
    ref = fo.field_xz(1, torch.tensor([0.35], dtype=DT), "Ey", excitation=(0.0, 1.0))[1, 0, 0, 0, 0]
    assert_close(torch.as_tensor(ax.lines[0].get_ydata()), ref.imag)
    assert ax.get_xlabel() == "x" and ax.get_ylabel() == "Im Ey"
    ax = plot_line(fo, 5 / 64, 0.125, Z, "E", "intensity", ax=plt.figure().gca(), color="r")
    e = fo.field_points([5] * 4, [1] * 4, Z, "E", excitation=(1.0, 0.0))[0, 0, 0]   # [Nz, 3]
    assert_close(torch.as_tensor(ax.lines[0].get_ydata()), (e.abs() ** 2).sum(-1))
    assert ax.lines[0].get_color() == "r"
    assert len(ax.lines) == 1 + len(fo.interfaces)                    # profile + interface lines


def test_plot_line_pml_and_errors():
    from metarcwa.viz import plot_line
    model = make_model(pml=True, theta=0.0, wavelength=(0.9,))
    pfo = FieldObservables(Solver(model, make_config()).run(fields=True))
    x = torch.linspace(-0.5, 2.5, 61, dtype=DT)
    ax = plot_line(pfo, x, 0.1, 0.1, "Ey", "abs")
    y = torch.as_tensor(ax.lines[0].get_ydata())
    inside = (x >= -1 / 64) & (x < 2 - 1 / 64)
    assert y[inside].isfinite().all() and y[~inside].isnan().all()
    assert len(ax.collections) == 1                                   # PML shading
    with pytest.raises(ValueError, match="exactly one"):
        plot_line(pfo, x, x, 0.1)
    with pytest.raises(ValueError, match="exactly one"):
        plot_line(pfo, 0.1, 0.1, 0.1)


# -- GPU -------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_viz_on_gpu(fo):
    from metarcwa.viz import plot_eps, plot_line
    model = make_model()
    cfg = make_config(factorization=Factorization(), device="cuda")
    gfo = FieldObservables(Solver(model, cfg).run(fields=True))     # moves model to the GPU
    view = StackView(model.stack, 64, 4)
    _, axs = plt.subplots(2, 3)
    kw = dict(x=X, y=0.125, z=Z)
    plot_field(gfo, "xz", "E", "intensity", reconstruct="continuous", ax=axs[0, 0], **kw)
    plot_field(fo, "xz", "E", "intensity", reconstruct="continuous", ax=axs[1, 0], **kw)
    assert_close(_image(axs[0, 0], (4, 64)), _image(axs[1, 0], (4, 64)))
    plot_outline(gfo, "xz", ax=axs[0, 0], **kw)
    plot_outline(view, "xz", ax=axs[0, 0], **kw)
    plot_structure(view, "xy", z=0.35, ax=axs[0, 1])
    plot_eps(view, "xz", wavelength=0.9, ax=axs[0, 2])
    plot_eps(gfo, "xz", ax=axs[1, 2])
    plot_line(gfo, X, 0.125, 0.35, "Ex", "abs", ax=axs[1, 1])
