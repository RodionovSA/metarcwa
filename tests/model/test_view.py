# tests/model/test_view.py
# StackView: material ids, permittivity slices, interfaces, PML mask.

import torch
from torch.testing import assert_close

from metarcwa import Lattice, Layer, PML, Stack, StackView
from metarcwa.model.view import eps_planes
from tests.fields.common import DT, medium, ridge


def _stack(pml=None, air=None):
    air = air or medium(1.0)
    layers = [Layer(medium(4.0), 0.25, medium_void=air, shape_fn=ridge(1.0, 0.2)),
              Layer(medium(2.0 + 0.1j), 0.1)]
    return Stack(air, layers, medium(2.25), Lattice.rectangular(1.0, 1.0).to(DT), pml=pml)


def test_interfaces():
    assert_close(StackView(_stack(), 8, 4).interfaces, torch.tensor([0.0, 0.25, 0.35], dtype=DT))
    empty = Stack(medium(1.0), [], medium(2.25), Lattice.rectangular(1.0, 1.0).to(DT))
    assert_close(StackView(empty, 8, 4).interfaces, torch.tensor([0.0], dtype=DT))


def test_element_index_boundaries():
    v = StackView(_stack(), 8, 4)
    b = v.interfaces                                                 # thicknesses may be float32-rounded
    z = torch.stack([b[0] - 0.1, b[0], b[0] + 0.1, b[1], b[1] + 0.05, b[2], b[2] + 1])
    assert v.element_index(z).tolist() == [0, 1, 1, 2, 2, 3, 3]


def test_material_ids_identity():
    v = StackView(_stack(), 16, 4)
    ids, media = v.material_xz(0, torch.tensor([-0.1, 0.1, 0.3, 0.5], dtype=DT))
    assert ids.shape == (4, 16) and ids.dtype == torch.long
    assert len(media) == 4                                           # air reused: incidence + void
    assert (ids[0] == 0).all() and (ids[2] == 2).all() and (ids[3] == 3).all()
    assert set(ids[1].tolist()) == {0, 1}
    assert media[0] is v.stack.incidence


def test_material_two_air_objects_are_two_materials():
    stack = _stack()
    stack.layers[0].medium_void = medium(1.0)
    assert len(StackView(stack, 16, 4).material_xy(0.1)[1]) == 5


def test_cuts_match_planes():
    v = StackView(_stack(), 16, 4)
    z = torch.tensor([-0.1, 0.1, 0.3], dtype=DT)
    ids = v.material_xy(z)[0]
    assert (v.material_xz(2, z)[0] == ids[..., 2, :]).all()
    assert (v.material_yz(5, z)[0] == ids[..., :, 5]).all()
    eps = v.eps_xy(z, [0.8, 0.9])
    assert eps.shape == (2, 3, 4, 16)
    assert_close(v.eps_xz(2, z, [0.8, 0.9]), eps[..., 2, :])
    assert_close(v.eps_yz(5, z, [0.8, 0.9]), eps[..., :, 5])


def test_eps_values_and_spec_planes():
    v = StackView(_stack(), 16, 4)
    eps = v.eps_xz(0, torch.tensor([-0.1, 0.1, 0.3, 0.5], dtype=DT), 0.9)[0]
    assert_close(eps[0], torch.full((16,), 1.0 + 0j, dtype=eps.dtype))
    assert set(eps[1].real.tolist()) == {1.0, 4.0}
    assert_close(eps[2], torch.full((16,), 2.0 + 0.1j, dtype=eps.dtype))
    spec = v.stack.spec(torch.tensor([0.9], dtype=DT), 16, 4)
    planes = eps_planes(spec, 4, 16)                                 # [L+2, N_wl, ny, nx]
    assert planes.shape == (4, 1, 4, 16)
    assert_close(planes[:, 0, 0], eps)


def test_pml_mask_and_padding():
    v = StackView(_stack(pml=PML(width=(0.25, 0.0))), 16, 4)
    mask = v.pml_mask
    assert mask.shape == (4, 16)
    assert mask[:, :4].all() and mask[:, -4:].all() and not mask[:, 4:-4].any()
    assert not StackView(_stack(), 16, 4).pml_mask.any()
