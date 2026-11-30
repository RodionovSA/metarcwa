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

import itertools

import torch

from metarcwa.solver.blockmatrix import apply_vec, solve_vec
from metarcwa.solver.layersolver._modes import _regularize_eps
from metarcwa.solver.layersolver.homogeneous import homogeneous_kz
from metarcwa.solver.layersolver.isotropic import compute_A
from metarcwa.solver.layersolver.matexpsolver import (
    slice_count, system_matrix, transfer_matrix, transfer_to_smatrix)
from metarcwa.solver.polarization import sp_matrix
from metarcwa.solver.scattered import _affine_slice, exp_integral
from metarcwa.solver.smatrix import AffineS, _add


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


def gap_amplitudes(prefixes, elements, c_left: torch.Tensor,
                   c_right: torch.Tensor | None = None):
    """Forward / backward amplitudes in every gap of a composed stack.

    Gap ``k`` lies between the part ``prefixes[k]`` (everything to its left,
    composed) and ``elements[k + 1]``; nothing but ``c_right`` comes in from
    the right of the last element.

    Parameters
    ----------
    prefixes : sequence of AffineS
        Left parts; only ``.S.c``, ``.S.d`` and ``e_R`` are read.
    elements : sequence of AffineS
        Elements; only ``.S.a``, ``.S.b`` and ``e_L`` are read.
    c_left : torch.Tensor
        Amplitude incoming from the left, ``[*B, 2Nh, ncol]``.
    c_right : torch.Tensor, optional
        Amplitude incoming from the right of the last element.

    Returns
    -------
    a_plus, a_minus : tuple of torch.Tensor
        One ``[*B, 2Nh, ncol]`` tensor per gap.
    """
    n_gap = len(prefixes)
    a_plus, a_minus = [None] * n_gap, [None] * n_gap
    right = c_right                                 # a_minus[k + 1]
    for k in reversed(range(n_gap)):
        el, pk = elements[k + 1], prefixes[k]
        r = el.e_L if right is None else _add(apply_vec(el.S.b, right), el.e_L)
        rhs = _add(apply_vec(pk.S.c, c_left), pk.e_R)
        if r is not None:
            rhs = rhs + apply_vec(pk.S.d, r)
        M = pk.S.d @ el.S.a
        a_plus[k] = solve_vec(M.eye_like() - M, rhs)
        a_minus[k] = _add(apply_vec(el.S.a, a_plus[k]), r)
        right = a_minus[k]
    return tuple(a_plus), tuple(a_minus)


def _mode_to_psi(W, V, fp: torch.Tensor, fm: torch.Tensor) -> torch.Tensor:
    """``[W (fp + fm); V (fp - fm)]`` for ``[*B, 2Nh, Nz, ncol]`` amplitudes,
    returned as ``[*B, Nz, 4Nh, ncol]``."""
    fp, fm = torch.broadcast_tensors(fp, fm)
    shape = fp.shape
    flat = lambda t: t.reshape(*shape[:-2], shape[-2] * shape[-1])
    s = apply_vec(W, flat(fp + fm))
    u = apply_vec(V, flat(fp - fm))
    psi = torch.cat(torch.broadcast_tensors(s, u), dim=-2)          # [*B, 4Nh, Nz*ncol]
    return psi.reshape(*psi.shape[:-1], shape[-2], shape[-1]).movedim(-3, -2)


def modal_coefficients(W, V, psi_L: torch.Tensor, psi_R: torch.Tensor):
    """Mode amplitudes of an eigenmode element from the fields on its faces.

    With ``Phi = [[W, W], [V, -V]]``, ``Phi^-1 (s, u) = ((W^-1 s + V^-1 u) / 2,
    (W^-1 s - V^-1 u) / 2)``. The forward amplitude is read on the left face
    and the backward one on the right face, so each is referenced to the face
    where its wave enters.

    Parameters
    ----------
    W, V : Block2x2
        Mode matrices of the element.
    psi_L, psi_R : torch.Tensor
        Tangential fields ``(Sx, Sy, Ux, Uy)`` on the left / right face,
        ``[*B, 4Nh, ncol]``.

    Returns
    -------
    b_plus, b_minus : torch.Tensor
        ``[*B, 2Nh, ncol]``.
    """
    n = psi_L.shape[-2] // 2
    ncol = psi_L.shape[-1]
    s = torch.cat(torch.broadcast_tensors(psi_L[..., :n, :], psi_R[..., :n, :]), dim=-1)
    u = torch.cat(torch.broadcast_tensors(psi_L[..., n:, :], psi_R[..., n:, :]), dim=-1)
    ws, vu = solve_vec(W, s), solve_vec(V, u)
    return 0.5 * (ws + vu)[..., :ncol], 0.5 * (ws - vu)[..., ncol:]


def modal_field(lam: torch.Tensor, W, V, b_plus: torch.Tensor, b_minus: torch.Tensor,
                z_minus, k0: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Tangential field ``psi(z)`` of an eigenmode element, all ``z`` at once.

    ``psi(z) = [W (b+ X+ + b- X-); V (b+ X+ - b- X-)]`` with
    ``X+ = exp(lam k0 z)``, ``X- = exp(-lam k0 (z - z_minus))``.

    Parameters
    ----------
    lam : torch.Tensor
        Forward modal exponents, ``[*B', 2Nh]``.
    W, V : Block2x2
        Mode matrices.
    b_plus, b_minus : torch.Tensor or None
        Forward amplitude at ``z = 0`` and backward amplitude at
        ``z = z_minus``, ``[*B, 2Nh, ncol]``. ``None`` drops the wave (its
        exponential is not evaluated, so it cannot overflow).
    z_minus : torch.Tensor or float
        Reference plane of the backward amplitude.
    k0 : torch.Tensor
        Free-space wavenumber, broadcastable against ``lam[..., 0]``.
    z : torch.Tensor
        Local positions, ``[Nz]``.

    Returns
    -------
    torch.Tensor
        ``[*B, Nz, 4Nh, ncol]``.
    """
    kl = (lam * k0[..., None])[..., :, None]                        # [*B', 2Nh, 1]
    terms = []
    if b_plus is not None:
        terms.append(b_plus[..., :, None, :] * torch.exp(kl * z)[..., None])
    if b_minus is not None:
        terms.append(b_minus[..., :, None, :] * torch.exp(-kl * (z - z_minus))[..., None])
    if len(terms) == 1:
        terms.append(torch.zeros_like(terms[0]))
    terms = torch.broadcast_tensors(*terms)
    fp, fm = terms                                                  # [*B, 2Nh, Nz, ncol]
    if b_plus is None:
        fp, fm = fm, fp
    return _mode_to_psi(W, V, fp, fm)


def modal_particular(lam: torch.Tensor, W, V, q: torch.Tensor, mu: torch.Tensor,
                     d: torch.Tensor, k0: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Field driven by the scattered-field source inside an eigenmode layer,
    with nothing incoming (forward amplitude 0 at ``z = 0``, backward 0 at ``d``).

    With ``q = Phi^-1 f = (g+, g-)`` (columns forward-s, forward-p,
    backward-s, backward-p of :class:`~metarcwa.solver.scattered.SourceTerms`)
    and ``z~ = k0 z``, ``D = d~ - z~``::

        c+(z~) =  ∫_0^z~ e^{lam (z~ - t)} g+(t) dt
        c-(z~) = -∫_z~^d~ e^{lam (t - z~)} g-(t) dt

    in closed form with :func:`~metarcwa.solver.scattered.exp_integral`
    (every exponential bounded). Forward and backward source terms are summed.

    Parameters
    ----------
    lam, W, V
        Modes of the layer (``lam`` ``[*B', 2Nh]``).
    q : torch.Tensor
        ``Phi^-1 f``, ``[*B, 4Nh, 4]``.
    mu : torch.Tensor
        Forward exponent of the background medium of the layer, ``B``.
    d : torch.Tensor
        Layer thickness.
    k0 : torch.Tensor
        Free-space wavenumber, broadcastable against ``lam[..., 0]``.
    z : torch.Tensor
        Local depths ``[Nz]``.

    Returns
    -------
    torch.Tensor
        ``[*B, Nz, 4Nh, 2]``.
    """
    Nh2 = lam.shape[-1]
    gp, gm = q[..., :Nh2, None, :], q[..., Nh2:, None, :]          # [*B, 2Nh, 1, 4]
    lt = lam[..., :, None]                                          # [*B', 2Nh, 1]
    m = mu[..., None, None]                                         # [*B, 1, 1]
    zt = k0[..., None, None] * z                                    # [N_wl, 1.., 1, Nz]
    dt = k0[..., None, None] * d
    D = dt - zt
    zero = torch.zeros_like(m)
    cp = (gp[..., :2] * exp_integral(m, lt, zt)[..., None]
          + gp[..., 2:] * (torch.exp(m * D) * exp_integral(zero, lt + m, zt))[..., None])
    cm = -(gm[..., :2] * (torch.exp(m * zt) * exp_integral(lt + m, zero, D))[..., None]
           + gm[..., 2:] * exp_integral(lt, m, D)[..., None])
    return _mode_to_psi(W, V, cp, cm)


def longitudinal(psi: torch.Tensor, Kx, Ky, eps_solve, want_ez: bool = True,
                 want_hz: bool = True, ez_source: torch.Tensor | None = None):
    """Normal components from the tangential field (docs/rcwa_core.md Eqs. 33-34)::

        Sz = j [[eps]]^-1 (Ky Ux - Kx Uy),     Uz = j (Ky Sx - Kx Sy)

    Parameters
    ----------
    psi : torch.Tensor
        ``(Sx, Sy, Ux, Uy)`` harmonics, ``[*B, 4Nh, M]``.
    Kx, Ky : Block
        Wavevector operators (k0-normalized; stretched under a PML).
    eps_solve : callable
        ``v -> [[eps]]^-1 v`` for ``v`` of shape ``[*B, Nh, M]``.
    want_ez, want_hz : bool
        Which components to compute.
    ez_source : torch.Tensor, optional
        Subtracted inside the solve, ``Sz = [[eps]]^-1 (j (Ky Ux - Kx Uy) - ez_source)``
        (``[[Delta eps]] E_inc,z`` of the scattered-field formulation).

    Returns
    -------
    sz, uz : torch.Tensor or None
        ``[*B, Nh, M]`` each (``None`` when not requested).
    """
    Nh = psi.shape[-2] // 4
    sx, sy, ux, uy = (psi[..., i * Nh:(i + 1) * Nh, :] for i in range(4))
    sz = None
    if want_ez:
        v = 1j * (apply_vec(Ky, ux) - apply_vec(Kx, uy))
        sz = eps_solve(v if ez_source is None else v - ez_source)
    uz = 1j * (apply_vec(Ky, sx) - apply_vec(Kx, sy)) if want_hz else None
    return sz, uz


def normal_projector(tvf_fields, m_flat: torch.Tensor, n_flat: torch.Tensor):
    """Blocks of ``E -> [[N N^H]] E``, the part of ``E`` normal to the
    material edges in the factorization of ``compute_isotropic``.

    The factorized ``D = [[eps]] E - ([[eps]] - [[1/eps]]^-1) [[N N^H]] E``
    has ``[[N N^H]] = [[Axx, -Axy], [-Ayx, Ayy]]`` with the blocks of
    :func:`~metarcwa.solver.layersolver.isotropic.compute_A`.

    Returns
    -------
    tuple of torch.Tensor
        ``(Axx, Axy, Ayx, Ayy)``, ``[1, Nh, Nh]`` each.
    """
    return tuple(b.data for b in compute_A(*tvf_fields, m_flat, n_flat))


def continuous_parts(ex: torch.Tensor, ey: torch.Tensor, proj, inv_eps_solve):
    """Harmonics of the fields that are continuous across material edges.

    ``E_T = E - [[N N^H]] E`` (tangential to the edges) and
    ``D_N = [[1/eps]]^-1 [[N N^H]] E`` (normal ``D``), so that in real space
    ``E(r) = E_T(r) + D_N(r) / eps(r)``.

    Parameters
    ----------
    ex, ey : torch.Tensor
        ``Ex``, ``Ey`` harmonics, ``[*B, Nh, M]``.
    proj : tuple of torch.Tensor
        :func:`normal_projector`.
    inv_eps_solve : callable
        ``v -> [[1/eps]]^-1 v``.

    Returns
    -------
    etx, ety, dnx, dny : torch.Tensor
        ``[*B, Nh, M]`` each.
    """
    Axx, Axy, Ayx, Ayy = proj
    nx = Axx @ ex - Axy @ ey
    ny = Ayy @ ey - Ayx @ ex
    return ex - nx, ey - ny, inv_eps_solve(nx), inv_eps_solve(ny)


def transfer_slices(op, psi_L: torch.Tensor, psi_R: torch.Tensor, wvl: torch.Tensor,
                    src=None):
    """Tangential fields on the slice boundaries of a matrix-exponential layer.

    The layer is the sub-stack of ``n`` identical slices of
    :meth:`TransferOperator.smatrix`, each an S-matrix ``S`` referenced to the
    gap medium. The incoming waves are the gap-medium forward amplitude on the
    left face and backward amplitude on the right face; the slice-boundary
    amplitudes then follow from :func:`gap_amplitudes` with the prefixes
    ``S^{⋆j}``. With a scattered-field source the slices are affine
    (:func:`~metarcwa.solver.scattered._affine_slice`), slice ``j`` emitting
    the forward source terms times ``e^{mu k0 j h}`` and the backward ones
    times ``e^{mu k0 (n - 1 - j) h}``.

    Parameters
    ----------
    op : TransferOperator
        The layer operator.
    psi_L, psi_R : torch.Tensor
        Tangential fields on the left / right face, ``[*B, 4Nh, ncol]``.
    wvl : torch.Tensor
        Free-space wavelengths, ``[N_wl]``.
    src : SourceTerms, optional
        Scattered-field source of the layer.

    Returns
    -------
    h : torch.Tensor
        Slice thickness.
    psi : torch.Tensor
        Fields at depths ``j h``, ``j = 0..n-1``, ``[*B, n, 4Nh, ncol]``.
    """
    k0 = 2 * torch.pi / torch.as_tensor(wvl)
    n = slice_count(op.lam_bound, k0, op.thickness, op.config)
    h = op.thickness / n
    gb = op.gap_background
    if src is None:
        S = transfer_to_smatrix(transfer_matrix(system_matrix(op.P, op.Q), op.Nh, k0, h), gb)
        slices = [AffineS(S)] * n
    else:
        base = _affine_slice(op, src, k0, h)
        k0b = k0.reshape(-1, *([1] * (src.lam_bg.ndim - 1)))
        phi = lambda m: torch.exp(src.lam_bg * k0b * h * m)[..., None, None]
        emit = lambda e, j: e[..., :2] * phi(j) + e[..., 2:] * phi(n - 1 - j)
        slices = [AffineS(base.S, emit(base.e_L, j), emit(base.e_R, j)) for j in range(n)]
    b_plus, b_minus = modal_coefficients(gb.W0, gb.V0, psi_L, psi_R)

    prefixes = list(itertools.accumulate(slices[:-1], AffineS.star))   # S^{⋆j}, j = 1..n-1
    f, g = gap_amplitudes(prefixes, slices, b_plus, b_minus)        # boundaries j = 1..n-1
    first = slices[0]
    right = g[0] if n > 1 else b_minus
    f = (b_plus, *f)
    g = (_add(apply_vec(first.S.a, b_plus) + apply_vec(first.S.b, right), first.e_L), *g)
    psi = [torch.cat(torch.broadcast_tensors(apply_vec(gb.W0, fj + gj), apply_vec(gb.V0, fj - gj)),
                     dim=-2) for fj, gj in zip(f, g)]
    return h, torch.stack(torch.broadcast_tensors(*psi), dim=-3)


def transfer_field(op, h: torch.Tensor, psi_slices: torch.Tensor, k0: torch.Tensor,
                   z: torch.Tensor, src=None) -> torch.Tensor:
    """Tangential field of a matrix-exponential layer at local depths ``z``.

    ``psi(z) = expm(A k0 delta) psi(j h)`` with ``j`` the slice holding ``z``
    and ``delta = z - j h <= h`` (bounded by the slicing exponent budget).
    With a source, the exponential of the augmented system
    ``[[A, f], [0, Gamma]]`` (as in
    :func:`~metarcwa.solver.scattered._affine_slice`) also gives the field
    the source drives inside the slice; its forward / backward columns are
    scaled by ``e^{mu k0 j h}`` / ``e^{mu k0 (d - j h)}``. One exponential
    per distinct offset ``delta``.

    Parameters
    ----------
    op : TransferOperator
        The layer operator.
    h : torch.Tensor
        Slice thickness.
    psi_slices : torch.Tensor
        Slice-boundary fields from :func:`transfer_slices`, ``[*B, n, 4Nh, ncol]``.
    k0 : torch.Tensor
        Free-space wavenumber, broadcastable against the batch dims of ``A``.
    z : torch.Tensor
        Local depths ``[Nz]`` in ``[0, d]``.
    src : SourceTerms, optional
        Scattered-field source of the layer.

    Returns
    -------
    torch.Tensor
        ``[*B, Nz, 4Nh, ncol]``.
    """
    n = psi_slices.shape[-3]
    # Round-off tolerance: a depth on a slice boundary belongs to the next slice.
    j = torch.clamp(torch.floor(z.detach() / h.detach() + 1e-9), 0, n - 1).long()
    delta = z - j * h
    key = torch.round(delta.detach() / h.detach() * 1e9).long()
    uniq, inv = torch.unique(key, return_inverse=True)
    rep = torch.zeros(len(uniq), dtype=torch.long, device=z.device)
    rep[inv] = torch.arange(len(z), device=z.device)
    A = system_matrix(op.P, op.Q).to_dense(op.Nh)                  # [*B', 4Nh, 4Nh]
    n4 = A.shape[-1]
    kd = k0[..., None] * delta[rep]                                 # [*B', U]
    if src is not None:
        mu = src.lam_bg
        batch = torch.broadcast_shapes(A.shape[:-2], src.f.shape[:-2], mu.shape)
        aug = torch.zeros(*batch, n4 + 4, n4 + 4, dtype=A.dtype, device=A.device)
        aug[..., :n4, :n4] = A
        aug[..., :n4, n4:] = src.f.to(A.dtype)
        aug[..., n4:, n4:] = torch.diag_embed(torch.stack([mu, mu, -mu, -mu], dim=-1).to(A.dtype))
        A = aug
    E = torch.linalg.matrix_exp(A[..., None, :, :] * kd[..., None, None])   # [*B', U, ., .]
    psi_j = psi_slices[..., j, :, :].to(E.dtype)                   # [*B, Nz, 4Nh, ncol]
    if src is not None:
        k0b = k0.reshape(k0.shape + (1,) * (mu.ndim - k0.ndim))
        fwd = torch.exp(mu[..., None] * k0b[..., None] * (j * h))   # [*B, Nz]
        bwd = torch.exp(mu[..., None] * k0b[..., None] * (op.thickness - j * h))
    pieces, order = [], []
    for u in range(len(uniq)):
        idx = (inv == u).nonzero(as_tuple=True)[0]
        Eu = E[..., u:u + 1, :, :]
        piece = Eu[..., :n4, :n4] @ psi_j[..., idx, :, :]
        if src is not None:
            p = Eu[..., :n4, n4:]                                   # [*B, 1, 4Nh, 4]
            piece = piece + (p[..., :2] * fwd[..., idx, None, None]
                             + p[..., 2:] * bwd[..., idx, None, None])
        pieces.append(piece)
        order.append(idx)
    out = torch.cat(pieces, dim=-3)
    return out[..., torch.argsort(torch.cat(order)), :, :]
