# tests/model/test_adapters.py
# Tests for metarcwa.model.adapters: importable standalone from its new
# location (A2 -- split out of the model/utils.py grab-bag). Full behavioral
# coverage already exists in tests/model/test_utils.py via the
# metarcwa.model.utils re-export (and shares this directory's conftest.py
# fixtures); this file locks in the new import path with a couple of smoke
# checks.

import pytest
import torch

from metarcwa.model.adapters import from_metashapes, from_dispertorch
from metarcwa.model.lattice import Lattice
from metarcwa.model.nn_helpers import CallableModule


class TestFromMetashapes:
    def test_returns_callable_module(self, rect_shape_fn):
        assert isinstance(rect_shape_fn, CallableModule)

    def test_mask_shape(self, rect_shape_fn, lattice):
        mask = rect_shape_fn(lattice, 32, 32)
        assert mask.shape == (32, 32)

    def test_soft_default_softness_is_finite(self, lattice):
        """soft=True without softness uses one pixel (was 0 -> NaN on edges)."""
        pytest.importorskip("metashapes")
        from metashapes.shape import Rectangle
        shape_fn = from_metashapes(Rectangle(center=(200, 200), size=(200, 200)), soft=True)
        mask = shape_fn(lattice, 32, 32)
        assert torch.isfinite(mask).all()
        assert ((mask > 0) & (mask < 1)).any()

    def test_samples_one_is_hard_mask(self, lattice):
        pytest.importorskip("metashapes")
        from metashapes.shape import Rectangle
        rect = Rectangle(center=(200, 200), size=(130, 210))
        assert torch.equal(from_metashapes(rect, samples=1)(lattice, 24, 32),
                           from_metashapes(rect)(lattice, 24, 32))

    @pytest.mark.parametrize("make_lattice", [
        lambda: Lattice.rectangular(1.0, 1.0), lambda: Lattice.hexagonal(1.0)])
    def test_samples_average_centered_on_grid_points(self, make_lattice):
        """Each pixel equals the mean of point samples around its own grid point."""
        pytest.importorskip("metashapes")
        from metashapes import UnitCell
        from metashapes.shape import Ellipse
        lat, s, nx, ny = make_lattice().to(torch.float64), 4, 12, 16
        ellipse = Ellipse((0.1, 0.2), (0.63, 0.41), 0.3).to(torch.float64)  # crosses the cell seam
        mask = from_metashapes(ellipse, samples=s)(lat, nx, ny)
        assert mask.shape == (ny, nx)
        cell = UnitCell(lat, ellipse)
        ref = torch.zeros(ny, nx, dtype=torch.float64)
        off = (torch.arange(s, dtype=torch.float64) + 0.5) / s - 0.5
        fx, fy = torch.arange(nx, dtype=torch.float64), torch.arange(ny, dtype=torch.float64)
        for dy in off:
            for dx in off:
                f2, f1 = torch.meshgrid((fy + dy) / ny, (fx + dx) / nx, indexing="ij")
                x = f1 * lat.a1[0] + f2 * lat.a2[0]
                y = f1 * lat.a1[1] + f2 * lat.a2[1]
                ref += (cell.sdf(x, y) <= 0).to(ref.dtype) / s ** 2
        torch.testing.assert_close(mask, ref)

    def test_samples_fill_fraction_converges(self):
        pytest.importorskip("metashapes")
        from metashapes.shape import Ellipse
        lat, w, h = Lattice.rectangular(1.0, 1.0), 0.63, 0.41
        fill = from_metashapes(Ellipse((0.5, 0.5), (w, h), 0.3), samples=8)(lat, 32, 32).mean()
        assert abs(fill.item() - torch.pi * w * h / 4) < 1e-3

    def test_samples_edges_on_grid_lines(self):
        """Edges at round coordinates are not counted on both sides."""
        pytest.importorskip("metashapes")
        from metashapes.shape import Rectangle
        lat = Lattice.rectangular(1.0, 1.0).to(torch.float64)
        rect = Rectangle(center=(0.5, 0.5), size=(0.5, 0.625)).to(torch.float64)
        mask = from_metashapes(rect, samples=8)(lat, 32, 32)
        assert mask.mean().item() == pytest.approx(0.5 * 0.625, abs=1e-12)

    @pytest.mark.parametrize("kw", [{"samples": 0}, {"samples": -3}, {"samples": 9},
                                    {"samples": 2.5}, {"samples": 3, "soft": True}])
    def test_invalid_samples(self, kw):
        with pytest.raises(ValueError):
            from_metashapes(None, **kw)


class TestFromDispertorch:
    def test_returns_callable_module(self, au_eps_fn):
        assert isinstance(au_eps_fn, CallableModule)

    def test_eps_is_complex(self, au_eps_fn, wl):
        assert au_eps_fn(wl).is_complex()
