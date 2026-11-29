# metarcwa/solver/fields.py
"""
fields — mode amplitudes inside the stack
==========================================

Every stack element is referenced to the shared vacuum background, so between
elements ``k`` and ``k + 1`` (``prepared.ops`` indices) there is a
zero-thickness vacuum *gap* ``k`` (``k = 0..L`` for ``L`` finite layers). The
field in gap ``k`` is fixed by its forward / backward vacuum amplitudes
``a_plus[k]``, ``a_minus[k]``.

With the prefix ``P_k = E_0 ⋆ … ⋆ E_k`` and the element ``E_{k+1}``::

    a_plus[k]  = P_k.c c_inc + P_k.d a_minus[k] + e_R(P_k)
    a_minus[k] = E_{k+1}.a a_plus[k] + E_{k+1}.b a_minus[k+1] + e_L(E_{k+1})

with ``a_minus = 0`` to the right of the last element. Eliminating
``a_minus[k]`` gives one ``2Nh`` solve per gap, swept from the transmission
side back to the incidence side; only vectors travel, and no transmission
block is inverted.
"""

from __future__ import annotations

import torch

from metarcwa.solver.blockmatrix import apply_vec, solve_vec
from metarcwa.solver.layersolver._modes import _regularize_eps
from metarcwa.solver.layersolver.homogeneous import homogeneous_kz
from metarcwa.solver.polarization import sp_matrix
from metarcwa.solver.smatrix import _add


def specular_index(m_flat: torch.Tensor, n_flat: torch.Tensor) -> int:
    """Flat index of the ``(0, 0)`` harmonic."""
    return int(((m_flat == 0) & (n_flat == 0)).nonzero(as_tuple=True)[0].item())


def incident_amplitudes(prepared, scattered: bool) -> torch.Tensor:
    """Incidence-medium mode amplitudes of the unit s and p incident waves.

    Returns
    -------
    torch.Tensor
        Shape ``[*B, 2Nh, 2]``, columns s, p. Zero under the scattered-field
        formulation (the scattered field has no incoming wave).
    """
    ls = prepared.layersolver
    spec = prepared.model_spec
    Nh = ls.m_flat.shape[0]
    i0 = specular_index(ls.m_flat, ls.n_flat)
    eps = _regularize_eps(spec.incidence.eps, ls.config.grazing_eps_reg)
    kz = homogeneous_kz(eps, ls.kx, ls.ky)[..., i0]                   # [*B]
    n = spec.incidence.refractive_index()
    n = n.reshape(n.shape + (1,) * (kz.ndim - n.ndim))
    phi0 = torch.atan2(spec.ky0, spec.kx0)
    M = sp_matrix(ls.kx[..., i0], ls.ky[..., i0], kz, n, phi0)       # [*B, 2, 2]
    t = torch.zeros(*M.shape[:-2], 2 * Nh, 2, dtype=M.dtype, device=M.device)
    if scattered:
        return t
    t[..., i0, :] = M[..., 0, :]
    t[..., Nh + i0, :] = M[..., 1, :]
    return solve_vec(prepared.ops[0].W, t) if ls.stretched else t


def gap_amplitudes(sweep, c_inc: torch.Tensor):
    """Forward / backward vacuum amplitudes in every gap.

    Parameters
    ----------
    sweep : StackSweep
        Element and prefix S-matrices from ``run(fields=True)``.
    c_inc : torch.Tensor
        Incident amplitudes, ``[*B, 2Nh, ncol]``.

    Returns
    -------
    a_plus, a_minus : tuple of torch.Tensor
        One ``[*B, 2Nh, ncol]`` tensor per gap ``k = 0..L``.
    """
    E, P = sweep.elements, sweep.prefixes
    n_gap = len(P)
    a_plus, a_minus = [None] * n_gap, [None] * n_gap
    right = None                                    # a_minus[k + 1]
    for k in reversed(range(n_gap)):
        el, pk = E[k + 1], P[k]
        r = el.e_L if right is None else _add(apply_vec(el.S.b, right), el.e_L)
        rhs = _add(apply_vec(pk.S.c, c_inc), pk.e_R)
        if r is not None:
            rhs = rhs + apply_vec(pk.S.d, r)
        M = pk.S.d @ el.S.a
        a_plus[k] = solve_vec(M.eye_like() - M, rhs)
        a_minus[k] = _add(apply_vec(el.S.a, a_plus[k]), r)
        right = a_minus[k]
    return tuple(a_plus), tuple(a_minus)
