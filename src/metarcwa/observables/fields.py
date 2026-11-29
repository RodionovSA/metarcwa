# metarcwa/observables/fields.py
"""
FieldObservables — fields anywhere in the stack
================================================

:class:`FieldObservables` wraps a :class:`~metarcwa.solver.base.FieldSolution`
(gap amplitudes from ``run(prepared, fields=True)``) and evaluates the field
at any set of depths ``z``.

Coordinates: ``z = 0`` is the interface between the incidence half-space and
the first layer; the layers follow in order, so layer ``i`` (``ops`` index
``i``) spans ``[z_{i-1}, z_i]`` with ``z_i`` the cumulative thickness
(:attr:`FieldObservables.interfaces`). ``z < 0`` is the incidence half-space,
``z >= z_L`` the transmission half-space.

Everything that does not depend on ``z`` (the mode amplitudes of an element)
is computed the first time the element is evaluated and cached; the
``z``-dependent part is evaluated for all requested depths of an element in
one batched call.
"""

from __future__ import annotations

import torch

from metarcwa.observables.base import Observables
from metarcwa.solver.base import FieldSolution
from metarcwa.solver.blockmatrix import apply_vec
from metarcwa.solver.fields import modal_coefficients, modal_field
from metarcwa.solver.layersolver.operator import ModalOperator


class FieldObservables(Observables):
    """Field observables built from a :class:`FieldSolution`.

    Superset of :class:`Observables` (reflection/transmission stay
    available).

    Attributes
    ----------
    fields : FieldSolution
        The solution the fields are evaluated from.
    """

    def __init__(self, fields: FieldSolution):
        super().__init__(fields.modal)
        self.fields = fields
        self._coeffs: dict[int, tuple] = {}

    # -- geometry -------------------------------------------------------------

    @property
    def interfaces(self) -> torch.Tensor:
        """Positions ``z_0 = 0, z_1, …, z_L`` of the element boundaries."""
        ops = self.modal.prepared.ops
        z0 = torch.zeros((), dtype=self.modal.prepared.layersolver.kx.dtype,
                         device=self.fields.excitation.device)
        return torch.stack([z0, *(z0 + torch.as_tensor(op.thickness) for op in ops[1:-1])]).cumsum(0)

    def _k0(self, ndim: int) -> torch.Tensor:
        """``2 pi / wavelength`` shaped to broadcast against ``ndim`` batch dims."""
        wvl = self.modal.prepared.layersolver.wvl
        return 2 * torch.pi / wvl.reshape(-1, *([1] * (ndim - 1)))

    # -- per-element data --------------------------------------------------

    def _gap_psi(self, k: int) -> torch.Tensor:
        bg = self.modal.prepared.layersolver.background
        ap, am = self.fields.a_plus[k], self.fields.a_minus[k]
        return torch.cat(torch.broadcast_tensors(apply_vec(bg.W0, ap + am),
                                                 apply_vec(bg.V0, ap - am)), dim=-2)

    def _element_coefficients(self, k: int) -> tuple:
        """``(b_plus, b_minus, z_minus)`` of element ``k`` (cached)."""
        if k in self._coeffs:
            return self._coeffs[k]
        fs = self.fields
        ops = self.modal.prepared.ops
        op = ops[k]
        if not isinstance(op, ModalOperator):
            raise NotImplementedError(f"fields inside {type(op).__name__} are not implemented yet")
        if k == 0:
            b_plus = None if self.modal.background is not None else fs.excitation
            out = (b_plus, fs.reflected, 0.0)
        elif k == len(ops) - 1:
            out = (fs.transmitted, None, 0.0)
        else:
            if self.modal.background is not None and op.source is not None:
                raise NotImplementedError(
                    "scattered fields inside patterned layers are not implemented yet")
            bp, bm = modal_coefficients(op.W, op.V, self._gap_psi(k - 1), self._gap_psi(k))
            out = (bp, bm, op.thickness)
        self._coeffs[k] = out
        return out

    def _element_psi(self, k: int, z: torch.Tensor) -> torch.Tensor:
        """Tangential field of element ``k`` at local depths ``z``, ``[*B', Nz, 4Nh, 2]``."""
        op = self.modal.prepared.ops[k]
        b_plus, b_minus, z_minus = self._element_coefficients(k)
        k0 = self._k0(op.lam.ndim - 1)
        return modal_field(op.lam, op.W, op.V, b_plus, b_minus, z_minus, k0, z)

    # -- public API ----------------------------------------------------------

    def tangential(self, z: torch.Tensor) -> torch.Tensor:
        """Tangential field harmonics ``(Sx, Sy, Ux, Uy)`` at depths ``z``.

        Parameters
        ----------
        z : torch.Tensor
            Absolute depths, any shape (flattened), same length unit as the
            wavelength.

        Returns
        -------
        torch.Tensor
            ``[*B, Nz, 4, Nh, 2]``: component, harmonic, excitation (unit s,
            p). ``U`` is the normalized magnetic field,
            ``H = j sqrt(eps0/mu0) U``.
        """
        z = torch.as_tensor(z, dtype=self.interfaces.dtype, device=self.interfaces.device).reshape(-1)
        bounds = self.interfaces
        elem = torch.bucketize(z.detach(), bounds.detach(), right=True)
        starts = torch.cat([bounds[:1], bounds])                     # element k starts at starts[k]
        batch = self.fields.excitation.shape[:-2]
        pieces, order = [], []
        for k in torch.unique(elem).tolist():
            idx = (elem == k).nonzero(as_tuple=True)[0]
            psi = self._element_psi(k, z[idx] - starts[k])
            pieces.append(psi.expand(*batch, *psi.shape[-3:]))
            order.append(idx)
        psi = torch.cat(pieces, dim=-3)
        psi = psi[..., torch.argsort(torch.cat(order)), :, :]
        Nh = psi.shape[-2] // 4
        return psi.reshape(*psi.shape[:-2], 4, Nh, psi.shape[-1])
