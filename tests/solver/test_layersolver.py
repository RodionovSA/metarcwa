# tests/solver/test_layersolver.py
# Tests for LayerSolver: construction, element dispatch, homogeneous layers,
# patterned layers, and semi-infinite medium boundaries.

import pytest
import torch
from torch.testing import assert_close

import dataclasses

from metarcwa import IsotropicMedium, Lattice, Layer, Model, Observables, Solver, Source, Stack
from metarcwa.model.nn_helpers import CallableModule
from metarcwa.solver.config import Config, Factorization
from metarcwa.solver.layersolver.base import LayerSolver, LayerOperator
from metarcwa.solver.layersolver.homogeneous import homogeneous_modes
from metarcwa.solver.layersolver.isotropic import compute_isotropic
from metarcwa.solver.blockmatrix import Block, Block2x2
from metarcwa.solver.smatrix import S_prop
from metarcwa.solver.harmonics import harmonic_index_map, compute_kxy
from metarcwa.solver.tvf import TVF
from metarcwa.model.layer import HomogeneousLayer, PatternedLayer
from metarcwa.model.medium import MediumSpec, IsotropicMediumSpec


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

Nh_half = 1   # (2·1+1)² = 9 harmonics — small for speed


# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------

@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA not available"
            ),
        ),
    ]
)
def device(request):
    return request.param


def _make_solver(device: str):
    """Build a LayerSolver for normal incidence on a square unit cell.

    Returns (solver, kx, ky, m_flat, wvl, Nh).
    """
    a1 = torch.tensor([1.0, 0.0], dtype=torch.float64, device=device)
    a2 = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
    # Oblique incidence so kx*ky ≠ 0 for every harmonic; normal incidence
    # (kx0=ky0=0) creates harmonics with kx*ky=0, which makes V.d singular.
    kx0 = torch.tensor([0.0], dtype=torch.float64, device=device)
    ky0 = torch.tensor([0.0], dtype=torch.float64, device=device)
    m_flat, n_flat = harmonic_index_map(Nh_half, Nh_half, device=device)
    wvl    = torch.tensor([0.3], dtype=torch.float64, device=device)   # avoid kx=eps grazing coincidence at wvl=1.0
    kx, ky = compute_kxy(kx0, ky0, a1, a2, m_flat, n_flat, k0=2 * torch.pi / wvl)   # [1, Nh]
    solver = LayerSolver(Config(), wvl, kx, ky, m_flat, n_flat, tvf=None)
    Nh = m_flat.shape[0]
    return solver, kx, ky, m_flat, wvl, Nh


def _make_solver_tvf(device: str):
    """Same as `_make_solver` but with a real TVF instance wired in (not `None`),
    so patterned-layer solves exercise the Li factorization correction path."""
    a1 = torch.tensor([1.0, 0.0], dtype=torch.float64, device=device)
    a2 = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
    kx0 = torch.tensor([0.0], dtype=torch.float64, device=device)
    ky0 = torch.tensor([0.0], dtype=torch.float64, device=device)
    m_flat, n_flat = harmonic_index_map(Nh_half, Nh_half, device=device)
    wvl    = torch.tensor([0.3], dtype=torch.float64, device=device)   # avoid kx=eps grazing coincidence at wvl=1.0
    kx, ky = compute_kxy(kx0, ky0, a1, a2, m_flat, n_flat, k0=2 * torch.pi / wvl)   # [1, Nh]
    tvf    = TVF(a1, a2, Nh_half, Nh_half, method="Jones")
    solver = LayerSolver(Config(), wvl, kx, ky, m_flat, n_flat, tvf=tvf)
    Nh = m_flat.shape[0]
    return solver, kx, ky, m_flat, wvl, Nh


def _make_solver_cfg(device: str, config: Config):
    """Same as `_make_solver` but with a caller-supplied `Config`."""
    a1 = torch.tensor([1.0, 0.0], dtype=torch.float64, device=device)
    a2 = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
    kx0 = torch.tensor([0.0], dtype=torch.float64, device=device)
    ky0 = torch.tensor([0.0], dtype=torch.float64, device=device)
    m_flat, n_flat = harmonic_index_map(Nh_half, Nh_half, device=device)
    wvl    = torch.tensor([0.3], dtype=torch.float64, device=device)   # avoid kx=eps grazing coincidence at wvl=1.0
    kx, ky = compute_kxy(kx0, ky0, a1, a2, m_flat, n_flat, k0=2 * torch.pi / wvl)   # [1, Nh]
    solver = LayerSolver(config, wvl, kx, ky, m_flat, n_flat, tvf=None)
    Nh = m_flat.shape[0]
    return solver, kx, ky, m_flat, wvl, Nh


def _make_solver_full(device: str, config: Config, tvf=None):
    """Same as `_make_solver_cfg`, but also takes an optional `TVF` instance
    (combines `_make_solver_cfg`'s custom-Config support with
    `_make_solver_tvf`'s TVF wiring)."""
    a1 = torch.tensor([1.0, 0.0], dtype=torch.float64, device=device)
    a2 = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
    kx0 = torch.tensor([0.0], dtype=torch.float64, device=device)
    ky0 = torch.tensor([0.0], dtype=torch.float64, device=device)
    m_flat, n_flat = harmonic_index_map(Nh_half, Nh_half, device=device)
    wvl    = torch.tensor([0.3], dtype=torch.float64, device=device)   # avoid kx=eps grazing coincidence at wvl=1.0
    kx, ky = compute_kxy(kx0, ky0, a1, a2, m_flat, n_flat, k0=2 * torch.pi / wvl)   # [1, Nh]
    solver = LayerSolver(config, wvl, kx, ky, m_flat, n_flat, tvf=tvf)
    Nh = m_flat.shape[0]
    return solver, kx, ky, m_flat, wvl, Nh


def _eps(val: float, device: str) -> torch.Tensor:
    return torch.tensor([val + 0j], dtype=torch.complex128, device=device)


def _eps_batch(vals: list, device: str) -> torch.Tensor:
    return torch.tensor([v + 0j for v in vals], dtype=torch.complex128, device=device)


def _d(val: float, device: str) -> torch.Tensor:
    return torch.tensor([val], dtype=torch.float64, device=device)


def _medium(eps_val: float, device: str) -> IsotropicMediumSpec:
    return IsotropicMediumSpec(eps=_eps(eps_val, device))


def _hom(eps_val: float, d_val: float, device: str) -> HomogeneousLayer:
    return HomogeneousLayer(thickness=_d(d_val, device),
                            medium=_medium(eps_val, device))


def _pat(eps_solid: float, eps_void: float, d_val: float,
         pattern: torch.Tensor, device: str) -> PatternedLayer:
    return PatternedLayer(
        thickness=_d(d_val, device),
        medium_solid=_medium(eps_solid, device),
        medium_void=_medium(eps_void, device),
        pattern=pattern.to(device),
    )


def _checkerboard(device: str) -> torch.Tensor:
    """8×8 checkerboard (50% fill) — ensures non-degenerate Ω² eigenvectors."""
    pat = torch.zeros(8, 8, dtype=torch.float64)
    pat[::2, ::2]   = 1.0
    pat[1::2, 1::2] = 1.0
    return pat.to(device)


def _get_leaf(entry):
    """Walk nested Block2x2 down to the first leaf Block."""
    while hasattr(entry, 'a'):
        entry = entry.a
    return entry


def _is_block2x2_like(x) -> bool:
    """Duck-type check: has .a, .b, .c, .d attributes (Block2x2-like)."""
    return all(hasattr(x, attr) for attr in ('a', 'b', 'c', 'd'))


def _dense_is_star_id(M: torch.Tensor, atol: float = 1e-5) -> bool:
    """Check that a dense [..., 2N, 2N] tensor equals [[0, I], [I, 0]]."""
    N2 = M.shape[-1]
    N  = N2 // 2
    I  = torch.eye(N, dtype=M.dtype, device=M.device)
    return (M[..., :N, :N].abs().max().item() < atol and
            M[..., N:, N:].abs().max().item() < atol and
            (M[..., :N, N:] - I).abs().max().item() < atol and
            (M[..., N:, :N] - I).abs().max().item() < atol)


# ---------------------------------------------------------------------------
# Construction and vacuum pre-computation
# ---------------------------------------------------------------------------

class TestLayerSolverInit:

    def test_w0_is_identity_matrix(self, device):
        """W0 = I: to_dense should give the identity matrix [[I, 0], [0, I]]."""
        solver, *_, Nh = _make_solver(device)
        M  = solver.W0.to_dense(Nh)
        N2 = M.shape[-1]
        eye = torch.eye(N2, dtype=M.dtype, device=M.device)
        assert_close(M.squeeze(0), eye, atol=1e-10, rtol=0)

    def test_v0_is_block2x2_like(self, device):
        """V0 should be a Block2x2-like object with DIAG leaf entries."""
        solver, *_, Nh = _make_solver(device)
        v0 = solver.V0
        assert _is_block2x2_like(v0), "V0 is not Block2x2-like"
        for entry in (v0.a, v0.b, v0.c, v0.d):
            assert entry.kind == Block.DIAG

    def test_v0_no_nan(self, device):
        """Vacuum mode computation must not produce NaN (checks complex eps fix)."""
        solver, *_, Nh = _make_solver(device)
        M = solver.V0.to_dense(Nh)
        assert not torch.isnan(M).any(), "V0 contains NaN (eps was probably real)"

    def test_vacuum_modes_on_correct_device(self, device):
        solver, *_ = _make_solver(device)
        assert _get_leaf(solver.W0).data.device.type == device
        assert _get_leaf(solver.V0).data.device.type == device


# ---------------------------------------------------------------------------
# run() dispatch
# ---------------------------------------------------------------------------

class TestLayerSolverDispatch:

    def test_dispatches_homogeneous(self, device):
        solver, *_, Nh = _make_solver(device)
        S = solver.run(_hom(2.5, 0.3, device))
        assert _is_block2x2_like(S)

    def test_dispatches_patterned(self, device):
        solver, *_ = _make_solver(device)
        S = solver.run(_pat(2.5, 1.0, 0.3, _checkerboard(device), device))
        assert _is_block2x2_like(S)

    def test_dispatches_medium(self, device):
        solver, *_ = _make_solver(device)
        assert _is_block2x2_like(solver.run(_medium(2.5, device)))

    def test_unknown_element_type_raises(self, device):
        solver, *_ = _make_solver(device)
        with pytest.raises(TypeError):
            solver.run("not_an_element")


# ---------------------------------------------------------------------------
# _homogeneous
# ---------------------------------------------------------------------------

class TestLayerSolverHomogeneous:

    def test_returns_block2x2_like(self, device):
        solver, *_ = _make_solver(device)
        assert _is_block2x2_like(solver.run(_hom(2.5, 0.3, device)))

    def test_no_nan(self, device):
        solver, *_, Nh = _make_solver(device)
        M = solver.run(_hom(2.5, 0.3, device)).to_dense(Nh)
        assert not torch.isnan(M).any()

    def test_vacuum_layer_equals_s_prop(self, device):
        """HomogeneousLayer(ε=1) in vacuum → S = S_in ⋆ S_p ⋆ S_out = S_p
        because S_in = star_identity (same medium on both sides).
        """
        solver, kx, ky, _, wvl, Nh = _make_solver(device)
        eps_vac = torch.tensor([[1.0 + 0j]], dtype=torch.complex128, device=device)
        lam_vac, _ = homogeneous_modes(eps_vac, kx, ky)
        d_val = 0.3

        S_hom = solver.run(_hom(1.0, d_val, device))
        S_ref = S_prop(lam_vac, wvl, _d(d_val, device))

        assert_close(S_hom.to_dense(Nh), S_ref.to_dense(Nh), atol=1e-5, rtol=1e-5)

    def test_vacuum_zero_thickness_is_star_identity(self, device):
        """HomogeneousLayer(ε=1, d=0) → S_p = star_identity (exp(0)=I)."""
        solver, *_, Nh = _make_solver(device)
        S = solver.run(_hom(1.0, 0.0, device))
        assert _dense_is_star_id(S.to_dense(Nh))

    def test_non_vacuum_has_transmission(self, device):
        """For ε≠1 and d>0, both off-diagonal S blocks must be non-zero."""
        solver, *_, Nh = _make_solver(device)
        M = solver.run(_hom(2.5, 0.3, device)).to_dense(Nh)
        N = M.shape[-1] // 2
        assert M[..., :N, N:].abs().max().item() > 1e-6
        assert M[..., N:, :N].abs().max().item() > 1e-6

    def test_output_device(self, device):
        solver, *_ = _make_solver(device)
        S = solver.run(_hom(2.5, 0.3, device))
        assert _get_leaf(S).data.device.type == device


# ---------------------------------------------------------------------------
# _patterned
# ---------------------------------------------------------------------------

class TestLayerSolverPatterned:

    def test_returns_block2x2_like(self, device):
        solver, *_ = _make_solver(device)
        S = solver.run(_pat(2.5, 1.0, 0.3, _checkerboard(device), device))
        assert _is_block2x2_like(S)

    def test_no_nan(self, device):
        solver, *_, Nh = _make_solver(device)
        S = solver.run(_pat(2.5, 1.0, 0.3, _checkerboard(device), device))
        assert not torch.isnan(S.to_dense(Nh)).any()

    def test_non_vacuum_has_transmission(self, device):
        """For ε≠1 and d>0, the transmission block must be non-zero."""
        solver, *_, Nh = _make_solver(device)
        M = solver.run(_pat(4.0, 1.0, 0.3, _checkerboard(device), device)).to_dense(Nh)
        N = M.shape[-1] // 2
        assert M[..., :N, N:].abs().max().item() > 1e-6

    def test_non_vacuum_has_reflection(self, device):
        """For ε≠1, the reflection block must be non-zero."""
        solver, *_, Nh = _make_solver(device)
        M = solver.run(_pat(4.0, 1.0, 0.3, _checkerboard(device), device)).to_dense(Nh)
        N = M.shape[-1] // 2
        assert M[..., :N, :N].abs().max().item() > 1e-6

    def test_output_device(self, device):
        solver, *_ = _make_solver(device)
        S = solver.run(_pat(2.5, 1.0, 0.3, _checkerboard(device), device))
        assert _get_leaf(S).data.device.type == device


# ---------------------------------------------------------------------------
# TVF single-slice vs per-wavelength-batched equivalence (LAYERSOLVER_PLAN T5)
# ---------------------------------------------------------------------------

class TestTVFSingleSliceEquivalence:
    """`_patterned` computes the TVF field once from the pattern mask
    (batch=1) instead of once per wavelength from eps_grid. The A-blocks are
    quadratic in (Tx, Ty), and TVF.compute() normalizes away both the overall
    scale and (jointly, since target/initial field share the same gradient
    sign) the sign of the field it is fed — so the mask-derived field must
    give the same P, Q operators as the eps_grid-derived field, even at a
    wavelength where the solid/void contrast is negative.
    """

    def test_tvf_single_slice_matches_batched(self, device):
        a1 = torch.tensor([1.0, 0.0], dtype=torch.float64, device=device)
        a2 = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
        kx0 = torch.tensor([0.0, 0.0], dtype=torch.float64, device=device)
        ky0 = torch.tensor([0.0, 0.0], dtype=torch.float64, device=device)
        m_flat, n_flat = harmonic_index_map(Nh_half, Nh_half, device=device)
        wvl = torch.tensor([1.0, 1.0], dtype=torch.float64, device=device)
        kx, ky = compute_kxy(kx0, ky0, a1, a2, m_flat, n_flat, k0=2 * torch.pi / wvl)   # [2, Nh]
        Nh = m_flat.shape[0]

        tvf = TVF(a1, a2, Nh_half, Nh_half, method="Jones")
        pattern = _checkerboard(device)
        eps_void  = _eps_batch([2.0, 2.0], device)
        eps_solid = _eps_batch([1.0, 3.0], device)   # negative, then positive contrast
        eps_grid = (eps_solid[:, None, None] * pattern[None, ...]
                   + (1 - pattern[None, ...]) * eps_void[:, None, None])

        # New path: single-slice TVF field from the pattern mask (batch=1).
        tvf_fields_new = tvf.compute(pattern[None])
        P_new, Q_new = compute_isotropic(eps_grid, m_flat, n_flat, kx, ky, tvf_fields_new)

        # Old path: TVF field computed per-wavelength from the full eps_grid batch.
        tvf_fields_old = tvf.compute(eps_grid)
        P_old, Q_old = compute_isotropic(eps_grid, m_flat, n_flat, kx, ky, tvf_fields_old)

        assert_close(P_new.to_dense(Nh), P_old.to_dense(Nh), atol=1e-8, rtol=1e-6)
        assert_close(Q_new.to_dense(Nh), Q_old.to_dense(Nh), atol=1e-8, rtol=1e-6)


# ---------------------------------------------------------------------------
# E7: end-to-end S-matrix identity — patterned(eps_solid==eps_void) == homogeneous
# ---------------------------------------------------------------------------

class TestPatternedEqualsHomogeneous:
    """A checkerboard pattern with eps_solid == eps_void is physically a
    homogeneous layer: the Li correction Delta = [[eps]] - [[1/eps]]^-1 must
    vanish exactly, since [[eps]] and [[1/eps]] are both eps*I / (1/eps)*I
    (well-defined constants, not degenerate/zero-gradient like a *constant*
    TVF target would be, because the TVF field itself is still computed from
    a non-trivial checkerboard mask). The S-matrix (basis/permutation
    invariant, unlike raw eig-derived lam/W/V) must then match the
    closed-form homogeneous solve, with TVF on and off. This is an
    end-to-end regression for E1-E3 (E1 in particular lives downstream of Q,
    so an operator-level Q-only test would not have caught it).
    """

    @pytest.mark.parametrize("modesolver", ["eig", "matexp"])
    @pytest.mark.parametrize("eps_val", [1.0, 2.5])
    @pytest.mark.parametrize("use_tvf", [False, True])
    def test_uniform_pattern_equals_homogeneous(self, device, use_tvf, eps_val, modesolver):
        cfg = Config(dtype=torch.float64, modesolver=modesolver)
        tvf = None
        if use_tvf:
            a1 = torch.tensor([1.0, 0.0], dtype=torch.float64, device=device)
            a2 = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
            tvf = TVF(a1, a2, Nh_half, Nh_half, method="Jones")
        solver, *_, Nh = _make_solver_full(device, cfg, tvf)
        d_val = 0.3

        # The homogeneous layer always goes through ModalOperator regardless
        # of `modesolver` (which only affects `_patterned`), so this is a
        # direct eig-vs-matexp cross-check whichever value is parametrized.
        S_pat = solver.run(_pat(eps_val, eps_val, d_val, _checkerboard(device), device))
        S_hom = solver.run(_hom(eps_val, d_val, device))

        assert_close(S_pat.to_dense(Nh), S_hom.to_dense(Nh), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# C3: gradient checkpointing for the patterned-layer eigensolver
# ---------------------------------------------------------------------------

class TestCheckpointEig:
    """`Config.checkpoint_eig` gates `torch.utils.checkpoint` around the
    `eigsolver` call in `LayerSolver._patterned` (ANALYSIS.md C3).
    Checkpointing must be exactly equivalent -- same S-matrix, same
    gradients -- just trading memory for a recomputed forward pass in
    backward, and must actually reduce peak memory when it matters (CUDA,
    several patterned layers)."""

    def test_checkpoint_matches_no_checkpoint(self, device):
        pattern = _checkerboard(device)
        layer = _pat(2.5, 1.0, 0.3, pattern, device)

        solver_off, *_, Nh = _make_solver_cfg(device, Config())
        solver_on,  *_      = _make_solver_cfg(device, Config(checkpoint_eig=True))

        S_off = solver_off.run(layer)
        S_on  = solver_on.run(layer)
        assert_close(S_on.to_dense(Nh), S_off.to_dense(Nh), atol=0, rtol=0)

    def test_checkpoint_gradients_match(self, device):
        base_pattern = _checkerboard(device)

        def _run(config: Config):
            pattern = base_pattern.clone().requires_grad_(True)
            layer = _pat(2.5, 1.0, 0.3, pattern, device)
            solver, *_, Nh = _make_solver_cfg(device, config)
            S = solver.run(layer)
            loss = S.to_dense(Nh).abs().sum()
            loss.backward()
            return pattern.grad

        grad_off = _run(Config())
        grad_on  = _run(Config(checkpoint_eig=True))
        assert_close(grad_on, grad_off, atol=1e-10, rtol=1e-8)

    def test_config_checkpoint_eig_roundtrips(self):
        cfg  = Config(checkpoint_eig=True)
        cfg2 = Config.from_dict(cfg.to_dict())
        assert cfg2.checkpoint_eig is True

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_checkpoint_reduces_peak_memory(self):
        """Several patterned layers in one backward pass: without
        checkpointing, every layer's saved eigvec stack is held
        simultaneously; with checkpointing, backward recomputes one layer
        at a time instead. Single wavelength (batch=1 throughout, matching
        kx/ky/eps) with enough harmonics + repeated layers to make the
        saved-activation memory dominate.
        """
        dev = "cuda"
        Nh_half_local = 8   # (2*8+1)^2 = 289 harmonics
        a1 = torch.tensor([1.0, 0.0], dtype=torch.float64, device=dev)
        a2 = torch.tensor([0.0, 1.0], dtype=torch.float64, device=dev)
        kx0 = torch.tensor([0.0], dtype=torch.float64, device=dev)
        ky0 = torch.tensor([0.0], dtype=torch.float64, device=dev)
        m_flat, n_flat = harmonic_index_map(Nh_half_local, Nh_half_local, device=dev)
        wvl = torch.tensor([0.3], dtype=torch.float64, device=dev)   # avoid kx=eps grazing coincidence at wvl=1.0
        kx, ky = compute_kxy(kx0, ky0, a1, a2, m_flat, n_flat, k0=2 * torch.pi / wvl)
        Nh = m_flat.shape[0]
        n_layers = 8

        def measure(checkpoint_eig: bool) -> float:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            config  = Config(checkpoint_eig=checkpoint_eig)
            solver  = LayerSolver(config, wvl, kx, ky, m_flat, n_flat, tvf=None)
            pattern = torch.rand(32, 32, dtype=torch.float64, device=dev,
                                 requires_grad=True)
            total = 0.0
            for _ in range(n_layers):
                layer = _pat(4.0, 1.0, 0.3, pattern, dev)
                S = solver.run(layer)
                total = total + S.to_dense(Nh).abs().sum()
            total.backward()
            return torch.cuda.max_memory_allocated() / 1e6

        peak_off = measure(False)
        peak_on  = measure(True)
        assert peak_on < peak_off


# ---------------------------------------------------------------------------
# _medium
# ---------------------------------------------------------------------------

class TestLayerSolverMedium:

    def test_returns_block2x2_like(self, device):
        solver, *_ = _make_solver(device)
        assert _is_block2x2_like(solver.run(_medium(2.5, device)))

    def test_no_nan(self, device):
        solver, *_, Nh = _make_solver(device)
        M = solver.run(_medium(2.5, device)).to_dense(Nh)
        assert not torch.isnan(M).any()

    def test_vacuum_medium_is_star_identity(self, device):
        """MediumSpec(ε=1) in vacuum background → S_boundary = star_identity."""
        solver, *_, Nh = _make_solver(device)
        S = solver.run(_medium(1.0, device))
        assert _dense_is_star_id(S.to_dense(Nh))

    def test_non_vacuum_has_reflection(self, device):
        """For ε≠1 the reflection block must be non-zero."""
        solver, *_, Nh = _make_solver(device)
        M = solver.run(_medium(4.0, device)).to_dense(Nh)
        N = M.shape[-1] // 2
        assert M[..., :N, :N].abs().max().item() > 1e-6

    def test_left_right_give_different_s_matrices(self, device):
        """left=True and left=False must yield different S-matrices for ε≠1.

        Uses one prepared operator for both sides, since `left` is now an
        smatrix()-time assembly choice, not a prepare()-time one.
        """
        solver, *_, Nh = _make_solver(device)
        op = solver.prepare(_medium(4.0, device))
        S_L = solver.smatrix(op, left=True)
        S_R = solver.smatrix(op, left=False)
        diff = (S_L.to_dense(Nh) - S_R.to_dense(Nh)).abs().max().item()
        assert diff > 1e-6

    def test_output_device(self, device):
        solver, *_ = _make_solver(device)
        S = solver.run(_medium(2.5, device))
        assert _get_leaf(S).data.device.type == device


# ---------------------------------------------------------------------------
# prepare() / smatrix() split (LAYERSOLVER_PLAN Step 2, T1-T4)
# ---------------------------------------------------------------------------

class TestLayerSolverPrepare:

    def test_prepare_returns_operator(self, device):
        """prepare() on all three element types returns a LayerOperator;
        thickness is None iff the element is a semi-infinite medium."""
        solver, *_ = _make_solver(device)

        op_hom = solver.prepare(_hom(2.5, 0.3, device))
        assert isinstance(op_hom, LayerOperator)
        assert op_hom.thickness is not None

        op_pat = solver.prepare(_pat(2.5, 1.0, 0.3, _checkerboard(device), device))
        assert isinstance(op_pat, LayerOperator)
        assert op_pat.thickness is not None

        op_med = solver.prepare(_medium(2.5, device))
        assert isinstance(op_med, LayerOperator)
        assert op_med.thickness is None

    def test_smatrix_prepare_equals_run(self, device):
        """smatrix(prepare(x), left) must exactly match run(x, left)."""
        solver, *_, Nh = _make_solver(device)
        elements = [
            _hom(2.5, 0.3, device),
            _pat(2.5, 1.0, 0.3, _checkerboard(device), device),
            _medium(2.5, device),
        ]
        for element in elements:
            for left in (True, False):
                S_ref = solver.run(element, left=left)
                S_got = solver.smatrix(solver.prepare(element), left=left)
                assert_close(S_got.to_dense(Nh), S_ref.to_dense(Nh))

    def test_operator_reuse_is_deterministic(self, device):
        """Calling smatrix() twice on one prepared operator gives identical S."""
        solver, *_, Nh = _make_solver(device)
        op = solver.prepare(_pat(2.5, 1.0, 0.3, _checkerboard(device), device))
        S1 = solver.smatrix(op)
        S2 = solver.smatrix(op)
        assert_close(S1.to_dense(Nh), S2.to_dense(Nh), atol=0, rtol=0)

    def test_thickness_change_without_reprepare(self, device):
        """Swapping op.thickness (no re-prepare) must match a fresh run()
        of a layer with that thickness — the eigendecomposition is reused."""
        solver, *_, Nh = _make_solver(device)
        op = solver.prepare(_hom(2.5, 0.3, device))
        op2 = dataclasses.replace(op, thickness=_d(0.7, device))

        S_reused = solver.smatrix(op2)
        S_fresh  = solver.run(_hom(2.5, 0.7, device))
        assert_close(S_reused.to_dense(Nh), S_fresh.to_dense(Nh))


# ---------------------------------------------------------------------------
# Pattern dtype alignment
# ---------------------------------------------------------------------------

def test_patterned_float32_pattern_under_float64_tvf(device):
    """A float32 pattern (e.g. a user ``shape_fn`` that returns ``.float()``)
    must be cast to the solver's dtype: under ``float64`` + TVF it used to
    crash with a complex64/complex128 matmul mismatch in ``compute_Qfact``,
    and must give the same S-matrix as a float64 pattern."""
    a1 = torch.tensor([1.0, 0.0], dtype=torch.float64, device=device)
    a2 = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
    tvf = TVF(a1, a2, Nh_half, Nh_half, method="Jones")
    solver, *_ = _make_solver_full(device, Config(dtype=torch.float64), tvf=tvf)

    pat64 = _checkerboard(device)
    S32 = solver.smatrix(solver.prepare(_pat(4.0, 1.0, 0.1, pat64.float(), device)))
    S64 = solver.smatrix(solver.prepare(_pat(4.0, 1.0, 0.1, pat64, device)))

    r32, r64 = _get_leaf(S32.a).data, _get_leaf(S64.a).data
    assert r32.dtype == torch.complex128
    assert_close(r32, r64)


class TestAveragedPattern:
    """Gray pixels: eps and 1/eps are averaged separately."""

    DT = torch.float64

    def _solution(self, nx, pattern, factorization=Factorization()):
        eps = lambda v: IsotropicMedium(CallableModule(
            lambda w: torch.full_like(w, v, dtype=torch.complex128)))
        layer = Layer(medium_solid=eps(6.0), medium_void=eps(1.0), thickness=0.4,
                      shape_fn=CallableModule(lambda lattice, nx, ny: pattern(nx).expand(ny, nx)))
        stack = Stack(eps(1.0), [layer], eps(2.1), Lattice.rectangular(1.0, 0.5))
        model = Model(stack, Source(wavelength=torch.tensor(1.3, dtype=self.DT)))
        return Solver(model, Config(dtype=self.DT, nx=nx, ny=4, m=6, n=0, truncation="rectangular",
                                    factorization=factorization)).run()

    def _coverage(self, nx, w=0.4371):
        """Covered fraction of each pixel (centered on i / nx) by the ridge |x - 1/2| < w / 2."""
        x = torch.arange(nx, dtype=self.DT) / nx
        lo, hi = (x - 0.5 / nx).clamp_min(0.5 - w / 2), (x + 0.5 / nx).clamp_max(0.5 + w / 2)
        return (hi - lo).clamp_min(0) * nx

    def test_grids_are_pixel_averages(self):
        prepared = self._solution(32, self._coverage).prepared
        eps, eps_inv, p = prepared.layersolver.eps_grid(prepared.model_spec.layers[0])
        assert ((p > 0.01) & (p < 0.99)).any()
        reg = dict(atol=1e-7, rtol=0)
        torch.testing.assert_close(eps, (6 * p + (1 - p)).to(eps.dtype), **reg)
        torch.testing.assert_close(eps_inv, (p / 6 + (1 - p)).to(eps.dtype), **reg)

    def test_averaging_reduces_grid_error_with_tvf(self):
        """RMS over ridge widths, against a hard mask on a fine grid."""
        def t(nx, w, averaged):
            pattern = lambda nx: self._coverage(nx, w) if averaged else (self._coverage(nx, w) > 0.5).to(self.DT)
            return Observables(self._solution(nx, pattern)).jones("transmission")[..., 1, 1]

        widths = (0.4371, 0.4513, 0.4655, 0.4797)
        ref = [t(8192, w, False) for w in widths]
        rms = lambda averaged: torch.stack(
            [(t(48, w, averaged) - r).abs() for w, r in zip(widths, ref)]).square().mean().sqrt().item()
        assert rms(True) < 0.2 * rms(False)
