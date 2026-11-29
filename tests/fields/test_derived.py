# tests/fields/test_derived.py
# Flux, intensity, absorption and gradients of the reconstructed fields.

import math

import pytest
import torch
import torch.nn as nn
from torch.testing import assert_close

from metarcwa import (FieldObservables, Lattice, Layer, Model,
                      Solver, Source, Stack)
from metarcwa.model.nn_helpers import CallableModule
from metarcwa.solver.blockmatrix import apply_vec
from tests.fields.common import CDT, DT, make_config, make_model, medium


def _wave_flux(fo, W, V, c, sign):
    s, u = apply_vec(W, c), sign * apply_vec(V, c)
    Nh = s.shape[-2] // 2
    return fo._flux(s[..., :Nh, :], s[..., Nh:, :], u[..., :Nh, :], u[..., Nh:, :]).sum(-2)


def test_flux_constant_and_matches_r_and_t():
    """Lossless stack: the flux is the same through every plane, equals T
    below the stack and 1 - R above it (R, T from the outgoing amplitudes)."""
    solver = Solver(make_model(theta=0.3, eps_t=2.25), make_config())
    fo = FieldObservables(solver.run(fields=True))
    z = torch.tensor([-0.3, -0.01, 0.1, 0.3, 0.45, 0.6, 1.2], dtype=DT)
    F = fo.poynting_z(z)                                             # [*B, Nz, 2]
    # grazing_eps_reg (1e-8) makes the half-spaces very slightly lossy.
    assert_close(F, F[..., :1, :].expand_as(F), rtol=1e-6, atol=1e-9)
    ops, fs = solver._ops, fo.fields
    inc = fo._incident_power(None)
    R = -_wave_flux(fo, ops[0].W, ops[0].V, fs.reflected, -1.0) / inc
    T = _wave_flux(fo, ops[-1].W, ops[-1].V, fs.transmitted, 1.0) / inc
    assert_close(F[..., 0, :], 1 - R, rtol=1e-7, atol=1e-9)
    assert_close(F[..., 5, :], T, rtol=1e-7, atol=1e-9)
    assert (R > 1e-3).all() and (T > 0.1).all()


def test_flux_with_excitation():
    solver = Solver(make_model(theta=0.3), make_config())
    fo = FieldObservables(solver.run(fields=True))
    z = torch.tensor([0.6], dtype=DT)
    a = torch.tensor([1.0, 1.0j], dtype=CDT) / math.sqrt(2)
    F = fo.poynting_z(z)
    Fa = fo.poynting_z(z, excitation=a)
    assert_close(Fa, F.mean(-1))                                     # s and p do not interfere


def test_absorption_integrates_to_one_minus_r_minus_t():
    eps = [1.0, 2.25, 4.0 + 0.4j, 1.5]
    layers = [Layer(medium_solid=medium(e), thickness=t) for e, t in zip(eps[1:-1], (0.3, 0.25))]
    stack = Stack(medium(eps[0]), layers, medium(eps[-1]), Lattice.rectangular(0.5, 0.5))
    as64 = lambda v: torch.as_tensor(v, dtype=DT)
    model = Model(stack, Source(wavelength=as64([0.7, 0.9]), theta=as64(0.4), phi=as64(0.3)))
    solver = Solver(model, make_config(m=0, n=0, nx=8, ny=8))
    fo = FieldObservables(solver.run(fields=True))
    above = fo.poynting_z(torch.tensor([-0.01], dtype=DT))[..., 0, :]
    below = fo.poynting_z(torch.tensor([0.56], dtype=DT))[..., 0, :]
    z0, z1 = fo.interfaces[1], fo.interfaces[2]                      # the lossy layer
    n = 400
    z = z0 + (torch.arange(n, dtype=DT) + 0.5) * (z1 - z0) / n       # midpoint rule
    a = fo.absorption_map(z).mean((-3, -2))                          # [*B, Nz, 2]
    A = a.sum(-2) * (z1 - z0) / n
    assert_close(A, above - below, rtol=1e-4, atol=1e-6)
    assert (A > 0.05).all()


def test_intensity_matches_field():
    solver = Solver(make_model(), make_config())
    fo = FieldObservables(solver.run(fields=True))
    z = torch.tensor([0.1, 0.3], dtype=DT)
    E = fo.field_xy(z, components="E")
    assert_close(fo.intensity(z), (E.abs() ** 2).sum(-4))


def _soft_ridge_model(width, thickness):
    L = 1.0

    def shape_fn(lattice, nx, ny):
        x = ((torch.arange(nx, dtype=DT) + 0.5) / nx - 0.5) * L
        return torch.sigmoid((width - x.abs()) / 0.03)[None, :].expand(ny, nx)
    layers = [Layer(medium_solid=medium(4.0), medium_void=medium(1.0),
                    shape_fn=CallableModule(shape_fn, width), thickness=thickness)]
    stack = Stack(medium(1.0), layers, medium(2.25), Lattice.rectangular(L, 0.5))
    as64 = lambda v: torch.as_tensor(v, dtype=DT)
    return Model(stack, Source(wavelength=as64([0.8]), theta=as64(0.2), phi=as64(0.0)))


@pytest.mark.parametrize("modesolver", ["eig", "matexp"])
def test_gradient_of_point_intensity(modesolver):
    """d|E(r0)|^2 / d(width, thickness) by autograd matches central differences."""
    def value(w, t, grad=False):
        width = nn.Parameter(torch.tensor(w, dtype=DT))
        thick = nn.Parameter(torch.tensor(t, dtype=DT))
        model = _soft_ridge_model(width, thick)
        fo = FieldObservables(Solver(model, make_config(modesolver=modesolver, m=4)).run(fields=True))
        E = fo.field_points([0.13], [0.0], [0.17], components="E", excitation=[1.0, 0.0])
        v = (E.abs() ** 2).sum()
        if grad:
            v.backward()
            return v, width.grad, thick.grad
        return v.detach()

    w0, t0, h = 0.2, 0.3, 1e-5
    _, gw, gt = value(w0, t0, grad=True)
    fd_w = (value(w0 + h, t0) - value(w0 - h, t0)) / (2 * h)
    fd_t = (value(w0, t0 + h) - value(w0, t0 - h)) / (2 * h)
    assert_close(gw, fd_w, rtol=1e-4, atol=1e-6)
    assert_close(gt, fd_t, rtol=1e-4, atol=1e-6)
