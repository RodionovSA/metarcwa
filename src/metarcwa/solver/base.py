# metarcwa/solver/base.py
"""
Solver — top-level RCWA solver
==============================

Functional core (:func:`build_layersolver`, :func:`prepare`, :func:`run`,
:func:`reprepare`) plus a thin :class:`Solver` class wrapper for convenience.

Binds a :class:`~metarcwa.model.base.Model` and a :class:`Config` into a
ready-to-run simulation. :func:`prepare` does the expensive work: the model
is moved to the requested device/dtype, harmonics and the optional TVF are
pre-computed (:func:`build_layersolver`), and every stack element's modal
eigenproblem is solved once via :meth:`LayerSolver.prepare`. The result is a
frozen :class:`PreparedStack` snapshot. :func:`run` is then genuinely
cheap: pure Redheffer star-product composition of the precomputed
:class:`~metarcwa.solver.layersolver.operator.LayerOperator` objects, with no
TVF, convolution, or eigendecomposition work. :func:`run` keeps only the
reflection (``S11``) and transmission (``S21``) blocks a single-side (left)
excitation needs, in a :class:`ModalSolution` that also retains the
:class:`PreparedStack`, so downstream observables can reach every layer's
modes without re-solving. ``run(prepared, fields=True)`` also keeps the
partial S-matrices of the composition and solves for the mode amplitudes
inside the stack (:class:`FieldSolution`, :mod:`metarcwa.solver.fields`).

With a lateral PML and ``Config.pml_formulation == "scattered"`` (the PML
default, ``docs/PML.md``) :func:`run` additionally solves the one-harmonic
background stack (the incident field), builds every patterned layer's source
vectors and composes affine S-matrices; the :class:`ModalSolution` then also
carries the scattered waves ``e_L``/``e_R`` and the ``background``. All of
that depends on the source only and stays cheap relative to :func:`prepare`.

There is a single solver for both regular (batched wavelength/angle sweep)
runs and inverse-design optimization steps — they differ only in autograd
context (``torch.no_grad()`` vs a retained graph), not in structure.

Because the pattern/geometry is resolved once in :func:`prepare`
(``model.spec()``), an inverse-design loop must re-resolve it whenever the
pattern changes. Two cases:

- **Whole-stack geometry change** (source, lattice, or more than one layer's
  pattern changes): call :func:`prepare` again — everything is rebuilt.
- **Single-layer (or few-layer) geometry change at fixed source/lattice**
  (e.g. optimizing one metasurface layer's pattern while the rest of the
  stack is held fixed): call :func:`reprepare` instead. It reuses the
  :class:`LayerSolver` context (``kx``/``ky``/``W0``/``V0``/TVF — all
  source-and-lattice-derived) and every *other* layer's already-prepared
  :class:`LayerOperator` unchanged, re-running :meth:`LayerSolver.prepare`
  only for the elements named in ``layer_indices``. This is the efficiency
  lever for single-layer inverse design: one eigendecomposition per step
  instead of one per stack element.

Thickness gradients/updates are a separate, cheaper case still: operators
hold a *reference* to each layer's thickness tensor and read it inside
:func:`run`, so autograd through thickness (and in-place ``nn.Parameter``
thickness updates) work without rebuilding or re-preparing anything.
"""

from dataclasses import dataclass, replace

import torch

from metarcwa.model.base import Model, ModelSpec
from metarcwa.solver.layersolver.base import LayerSolver
from metarcwa.solver.layersolver.operator import LayerOperator
from metarcwa.solver.tvf import TVF
from metarcwa.solver.config import Config
from metarcwa.solver.harmonics import compute_kxy, harmonic_index_map
from metarcwa.solver.pml import stretched_k
from metarcwa.solver.blockmatrix import Block2x2, Entry
from metarcwa.solver.background import BackgroundField, solve_background
from metarcwa.solver.smatrix import AffineS, _add
from metarcwa.solver.blockmatrix import apply_vec
from metarcwa.solver import scattered
from metarcwa.solver import fields as field_amps


def build_layersolver(model_spec: ModelSpec, config: Config) -> LayerSolver:
    """Build the harmonic + TVF context for a resolved model snapshot.

    This is the "context" tier: harmonic index map, ``kx``/``ky``, and the
    optional TVF are all derived from the source/lattice (``model_spec``)
    and ``config`` alone — not from any individual layer's pattern. The
    returned :class:`LayerSolver` also caches the vacuum background modes
    (``W0``/``V0``) at construction. It stays valid across
    :func:`reprepare` calls as long as source and lattice are unchanged.

    Parameters
    ----------
    model_spec : ModelSpec
        Resolved model snapshot (see :meth:`Model.spec`).
    config : Config
        Solver hyperparameters.

    Returns
    -------
    LayerSolver
        Pre-initialised layer-level modal solver / S-matrix assembler.
    """
    config.validate()
    pml = model_spec.pml
    kx0, ky0 = model_spec.kx0, model_spec.ky0
    if pml is not None:
        # Along a PML axis the cells are decoupled, so the Bloch phase is 0.
        # A nonzero incident tangential wavevector there needs the
        # scattered-field formulation (docs/PML.md "Illumination"), where
        # the incident phase is carried by the source instead. The
        # tolerance absorbs angle round-off (e.g. cos(pi/2) in float32).
        if config.pml_formulation == "total":
            for name, k0_axis, s in (("x", kx0, pml.sx), ("y", ky0, pml.sy)):
                if s is not None and (k0_axis.abs() > 1e-6).any():
                    raise ValueError(
                        f"Oblique incidence along the PML axis {name} (nonzero "
                        f"k{name}0) requires Config(pml_formulation='scattered')."
                    )
        if pml.sx is not None:
            kx0 = torch.zeros_like(kx0)
        if pml.sy is not None:
            ky0 = torch.zeros_like(ky0)

    m_flat, n_flat = harmonic_index_map(
        config.m, config.n, config.truncation == "circular", config.device
    )

    k0 = 2 * torch.pi / model_spec.wavelength.reshape(-1)   # [N_wvl]
    kx, ky = compute_kxy(
        kx0, ky0,
        model_spec.a1,  model_spec.a2,
        m_flat, n_flat, k0=k0,
    )
    K = None
    if pml is not None:
        K = stretched_k(kx, ky, pml, m_flat, n_flat, config.pml_factorization)

    if config.factorization is not None:
        f = config.factorization
        tvf = TVF(model_spec.a1, model_spec.a2,
                  config.m, config.n,
                  f.method, f.optimizer,
                  f.alpha, f.beta, f.gamma, f.steps,
                  newton_chunk_size=f.newton_chunk_size,
                  newton_cg_max_iter=f.newton_cg_max_iter,
                  newton_cg_tol=f.newton_cg_tol,
                  batch_chunk_size=f.batch_chunk_size)
    else:
        tvf = None

    return LayerSolver(config, model_spec.wavelength, kx, ky, m_flat, n_flat, tvf, K=K)


@dataclass(frozen=True)
class PreparedStack:
    """Frozen snapshot of a fully-prepared stack, ready for :func:`run`.

    Attributes
    ----------
    layersolver : LayerSolver
        The context tier (harmonics, vacuum modes, TVF) — reusable across
        :func:`reprepare` calls at fixed source/lattice.
    ops : tuple of LayerOperator
        One precomputed operator per stack element, ordered
        ``(incidence, *layers, transmission)``.
    model_spec : ModelSpec
        The resolved model snapshot ``ops`` was built from.
    """
    layersolver: LayerSolver
    ops: tuple  # tuple[LayerOperator, ...]
    model_spec: ModelSpec


def prepare(model: Model, config: Config) -> PreparedStack:
    """Resolve ``model`` and solve every stack element's modal eigenproblem.

    This is the expensive step (device transfer, harmonic pre-computation,
    TVF setup, and one modal eigensolve per element).

    Parameters
    ----------
    model : Model
        Stack + source description. Moved to ``config.dtype`` /
        ``config.device`` in-place.
    config : Config
        Solver hyperparameters (grid resolution, harmonic truncation, TVF
        factorization, eigensolver settings).

    Returns
    -------
    PreparedStack
        Frozen snapshot; pass to :func:`run` (cheap) or :func:`reprepare`
        (re-solve a subset of layers at fixed source/lattice).

    Notes
    -----
    ``model`` is mutated in place, not copied: ``nn.Module._apply`` (which
    backs ``Model.to()``) mutates and returns ``self``, so the caller's own
    ``model`` reference is silently cast to ``config.dtype``/``config.device``
    as a side effect of calling ``prepare`` — the stored ``model_spec`` is
    built from the *same object*, not a clone. If the caller needs to
    preserve the original (e.g. to build a second prepared stack at a
    different dtype/device from the same source model), pass a copy
    (``copy.deepcopy(model)``) instead of the original.
    """
    model = model.to(dtype=config.dtype, device=config.device)
    model_spec = model.spec(config.nx, config.ny)
    layersolver = build_layersolver(model_spec, config)

    # Solve the modal eigenproblem for every stack element once, here.
    # run() then only does cheap Redheffer star-product composition.
    ops = (
        layersolver.prepare(model_spec.incidence),
        *(layersolver.prepare(layer) for layer in model_spec.layers),
        layersolver.prepare(model_spec.transmission),
    )
    _check_pml_overlap(model_spec, ops)
    return PreparedStack(layersolver=layersolver, ops=ops, model_spec=model_spec)


def _check_pml_overlap(model_spec: ModelSpec, ops) -> None:
    """Scattered-field formulation: warn if a patterned layer's structure
    (``eps - eps_void``) reaches the PML. Operators carry ``source`` only
    under that formulation; under the total-field one a structure continuing
    through the PML is valid and nothing is checked."""
    for op in ops:
        source = getattr(op, "source", None)
        if source is not None:
            scattered.check_structure_in_physical_region(source.d_eps, model_spec.pml)


def _scattered(model_spec: ModelSpec, config: Config) -> bool:
    """True when the PML scattered-field formulation is active."""
    return model_spec.pml is not None and config.pml_formulation == "scattered"


def reprepare(prepared: PreparedStack, model: Model, config: Config,
              layer_indices) -> PreparedStack:
    """Re-solve only the named layers, reusing everything else.

    Re-resolves ``model.spec()`` (cheap rasterization) and rebuilds the
    :class:`LayerOperator` for each index in ``layer_indices`` via
    ``prepared.layersolver.prepare(...)``, but reuses ``prepared.layersolver``
    (the harmonics/vacuum-mode/TVF context) and every *other* element's
    already-prepared operator unchanged.

    This is the efficiency lever for single-layer (or few-layer) inverse
    design at fixed source/lattice: it costs one eigendecomposition per
    named layer instead of one per stack element.

    Parameters
    ----------
    prepared : PreparedStack
        A snapshot previously returned by :func:`prepare` (or
        :func:`reprepare`), built from the same ``model``/``config`` up to
        the layer patterns named in ``layer_indices``.
    model : Model
        The same model instance ``prepared`` was built from, with the
        targeted layers' pattern parameters updated in place.
    config : Config
        Same ``Config`` used to build ``prepared``.
    layer_indices : Iterable[int]
        Indices into ``model_spec.layers`` (0-based, *not* offset for the
        incidence/transmission boundaries) whose operators must be
        re-prepared.

    Returns
    -------
    PreparedStack
        New frozen snapshot with only the targeted operators rebuilt; all
        other operators and the ``layersolver`` are reused by reference
        (``is`` identity), not recomputed.

    Notes
    -----
    Assumes the source and lattice (wavelength, incidence angles, ``a1``,
    ``a2``) are unchanged from ``prepared`` — that is what makes reusing
    ``prepared.layersolver`` valid. If they *have* changed, call
    :func:`prepare` instead; reusing a stale ``layersolver`` in that case
    would silently produce wrong physics.

    Reused (non-rebuilt) operators still carry the autograd graph from the
    ``prepare``/``reprepare`` call that created them. In a long-running
    single-layer optimization, build the fixed layers once under
    ``torch.no_grad()`` (or ``.detach()`` their operators) so no stale graph
    is retained across steps.
    """
    model = model.to(dtype=config.dtype, device=config.device)
    model_spec = model.spec(config.nx, config.ny)
    layersolver = prepared.layersolver

    ops = list(prepared.ops)
    for i in layer_indices:
        ops[i + 1] = layersolver.prepare(model_spec.layers[i])
        _check_pml_overlap(model_spec, [ops[i + 1]])

    return replace(prepared, ops=tuple(ops), model_spec=model_spec)

@dataclass(frozen=True)
class ModalSolution:
    """Cheap, excitation-independent output of :func:`run`.

    Bundles the scattering blocks needed for **single-side (left) excitation**
    with a handle back to the :class:`PreparedStack` they were assembled from.
    That handle is what lets downstream code reach each element's modes
    (``W``/``V``/``lam`` on every
    :class:`~metarcwa.solver.layersolver.operator.LayerOperator` in
    ``prepared.ops``) and the harmonic context (``kx``/``ky``/wavelength on
    ``prepared.layersolver``) without re-solving anything.

    Only the first *column* of the full-stack S-matrix is retained. With the
    incidence medium on the left and no illumination from the right
    (``in_right = 0``), the outgoing fields are ``out_left = S11·in_left``
    (reflection) and ``out_right = S21·in_left`` (transmission); the
    ``S12``/``S22`` blocks act only on ``in_right`` and are never used, so
    they are dropped to save memory. This bakes in the left-illumination
    convention — a right-side or two-sided excitation would need them.

    Nothing stored here depends on the incident polarization/amplitude: the
    S-matrix blocks and modes are excitation-independent by design
    (:class:`Source` carries no polarization). Reflection/transmission
    efficiencies are obtained downstream by applying a specific excitation to
    ``S11``/``S21``; full internal fields require the heavier
    :class:`FieldSolution` (``run(prepared, fields=True)``, which keeps the
    partial S-matrices of the composition and does **not** rely on the
    dropped blocks).

    Attributes
    ----------
    S11 : Entry
        Reflection block (``a`` = ``S11`` = "reflection from left"). Maps the
        incident left-side amplitude to the reflected amplitude.
    S21 : Entry
        Transmission block (``c`` = ``S21`` = "transmission from left"). Maps
        the incident left-side amplitude to the transmitted amplitude.
    prepared : PreparedStack
        The snapshot the blocks were assembled from — carries the per-element
        :class:`~metarcwa.solver.layersolver.operator.LayerOperator` modes and
        the :class:`LayerSolver` context. Held by reference, not copied.
    e_L, e_R : torch.Tensor or None
        PML scattered-field formulation only (``None`` otherwise): the
        scattered waves leaving the stack into the incidence (``e_L``) and
        transmission (``e_R``) half-spaces, in their mode-amplitude bases,
        shape ``[..., 2Nh, 2]`` (columns: unit s and p incident wave). The
        scattered field has no incoming waves, so these are the whole
        scattered solution at the two faces.
    background : BackgroundField or None
        The incident field ``E_inc`` of the background stack (scattered-field
        formulation only); the total field is background + scattered.
    """
    S11: Entry
    S21: Entry
    prepared: PreparedStack
    e_L: torch.Tensor | None = None
    e_R: torch.Tensor | None = None
    background: BackgroundField | None = None

@dataclass(frozen=True)
class FieldSolution:
    """Output of ``run(prepared, fields=True)``: what full fields are built from.

    Holds the :class:`ModalSolution` (so reflection/transmission stay
    available) plus the mode amplitudes in every vacuum gap between stack
    elements (:mod:`metarcwa.solver.fields`). The mode matrices are reached
    through ``modal.prepared.ops``; nothing here depends on the evaluation
    point, so fields at any ``z`` are produced from it on demand
    (:class:`~metarcwa.observables.fields.FieldObservables`).

    The last axis of every amplitude is the excitation: column ``0`` a unit
    s-polarized incident wave, column ``1`` a unit p-polarized one. Under the
    PML scattered-field formulation the amplitudes are those of the
    scattered field (``modal.background`` holds the incident one).

    Attributes
    ----------
    modal : ModalSolution
        The S-matrix solution and prepared-stack handle.
    a_plus, a_minus : tuple of torch.Tensor
        Forward / backward vacuum amplitudes in gap ``k`` (between
        ``ops[k]`` and ``ops[k + 1]``, ``k = 0..L``), shape ``[*B, 2Nh, 2]``.
    excitation : torch.Tensor
        Incident amplitudes in the incidence-medium mode basis,
        ``[*B, 2Nh, 2]``.
    reflected, transmitted : torch.Tensor
        Outgoing amplitudes in the incidence / transmission medium mode
        bases (backward / forward waves at the respective interface),
        ``[*B, 2Nh, 2]``.
    """
    modal: ModalSolution
    a_plus: tuple
    a_minus: tuple
    excitation: torch.Tensor
    reflected: torch.Tensor
    transmitted: torch.Tensor


def run(prepared: PreparedStack, fields: bool = False) -> ModalSolution | FieldSolution:
    """Compute the full-stack scattering solution from a prepared snapshot.

    Assembles the S-matrix by star-multiplying the incidence boundary,
    every finite layer in order, and the transmission boundary, using the
    :class:`LayerOperator` objects in ``prepared.ops``. The full ``Block2x2``
    is formed transiently by the star product, but only its first column
    (``S11`` reflection, ``S21`` transmission) is retained in the returned
    :class:`ModalSolution` — the ``S12``/``S22`` blocks are unused for
    left-side excitation and are left to be garbage-collected.

    Under the PML scattered-field formulation the composition also carries
    the layers' source vectors and the solution holds ``e_L``, ``e_R`` and
    ``background`` as well.

    Parameters
    ----------
    prepared : PreparedStack
        Result of :func:`prepare` or :func:`reprepare`.
    fields : bool, default False
        If ``True``, also solve for the mode amplitudes in every gap of the
        stack and return a :class:`FieldSolution`.

    Returns
    -------
    ModalSolution or FieldSolution
        The reflection/transmission blocks (``S11``/``S21``) bundled with
        the :class:`PreparedStack` handle they were computed from; wrapped
        in a :class:`FieldSolution` with the gap amplitudes when
        ``fields=True``.
    """
    sol, sweep = _compose(prepared, keep=fields)
    if not fields:
        return sol
    c_inc = field_amps.incident_amplitudes(prepared, sol.background is not None)
    a_plus, a_minus = field_amps.gap_amplitudes(sweep.prefixes, sweep.elements, c_inc)
    reflected = _add(apply_vec(sol.S11, c_inc), sol.e_L)
    transmitted = _add(apply_vec(sol.S21, c_inc), sol.e_R)
    return FieldSolution(sol, a_plus, a_minus, c_inc, reflected, transmitted)


def _compose(prepared: PreparedStack, keep: bool):
    """Star-compose the stack; with ``keep`` also return the
    :class:`StackSweep` (``None`` otherwise)."""
    ls = prepared.layersolver
    ops = prepared.ops
    spec = prepared.model_spec
    bg = None
    if _scattered(spec, ls.config):
        # Thicknesses from the operators: they are what the layer S-matrices use.
        bg = solve_background(spec, ls.config.grazing_eps_reg,
                              thicknesses=[op.thickness for op in ops[1:-1]])

    elements = [AffineS(ls.smatrix(ops[0], left=True))]
    for i, op in enumerate(ops[1:-1], start=1):
        if bg is not None and getattr(op, "source", None) is not None:   # patterned layer
            src = scattered.layer_source(
                op.source, i, bg, ls.Kx, ls.Ky, spec.pml, spec.a1, spec.a2,
                ls.m_flat, ls.n_flat)
            elements.append(scattered.layer_affine(op, ls.background, src))
        else:
            elements.append(AffineS(ls.smatrix(op)))
    elements.append(AffineS(ls.smatrix(ops[-1], left=False)))

    acc = elements[0]
    prefixes = [acc]
    for el in elements[1:]:
        acc = acc.star(el)
        if keep:
            prefixes.append(acc)

    if bg is None:
        sol = ModalSolution(S11=acc.S.a, S21=acc.S.c, prepared=prepared)
    else:
        # No patterned layer -> no source: the scattered field is zero, not absent.
        e_L, e_R = acc.e_L, acc.e_R
        if e_L is None or e_R is None:
            zeros = torch.zeros(*bg.kx0.shape, 2 * ls.m_flat.shape[0], 2,
                                dtype=bg.c_plus[0].dtype, device=bg.kx0.device)
            e_L = zeros if e_L is None else e_L
            e_R = zeros if e_R is None else e_R
        sol = ModalSolution(S11=acc.S.a, S21=acc.S.c, prepared=prepared,
                            e_L=e_L, e_R=e_R, background=bg)
    if not keep:
        return sol, None
    # Keep only what the field sweep reads: S11/S12 + e_L of every element,
    # S21/S22 + e_R of every prefix.
    sweep = StackSweep(
        elements=tuple(AffineS(Block2x2(e.S.a, e.S.b, None, None), e.e_L, None)
                       for e in elements),
        prefixes=tuple(AffineS(Block2x2(None, None, p.S.c, p.S.d), None, p.e_R)
                       for p in prefixes[:-1]),
    )
    return sol, sweep


@dataclass(frozen=True)
class StackSweep:
    """Per-element and prefix S-matrices retained by :func:`_compose`.

    Attributes
    ----------
    elements : tuple of AffineS
        S-matrix of every element ``E_k`` (``k`` indexes ``prepared.ops``),
        holding only ``S11``/``S12`` (``.S.a``/``.S.b``) and ``e_L``.
    prefixes : tuple of AffineS
        ``E_0 ⋆ … ⋆ E_k`` for ``k = 0..L`` (``L`` finite layers), holding
        only ``S21``/``S22`` (``.S.c``/``.S.d``) and ``e_R``.
    """
    elements: tuple
    prefixes: tuple

class Solver:
    """Top-level RCWA solver — thin convenience wrapper over the functional
    core (:func:`prepare`, :func:`run`, :func:`reprepare`).

    Holds a fully-resolved model snapshot, a pre-initialised
    :class:`LayerSolver`, and the precomputed
    :class:`~metarcwa.solver.layersolver.operator.LayerOperator` for every stack
    element (incidence boundary, each finite layer, transmission boundary).
    Constructing a ``Solver`` is the expensive step (device transfer,
    harmonic pre-computation, TVF setup, and one modal eigensolve per
    element); calling :meth:`run` is then genuinely cheap — pure
    Redheffer star-product composition, no eigendecomposition.

    For single-layer (or few-layer) inverse design at fixed source/lattice,
    prefer :meth:`reprepare` over rebuilding a new ``Solver`` — see its
    docstring and :func:`reprepare`.

    Attributes
    ----------
    model : Model
        The simulation model, cast to the dtype/device given in ``config``.
    config : Config
        Solver hyperparameters.
    layersolver : LayerSolver
        Pre-initialised layer-level modal solver / S-matrix assembler.
    model_spec : ModelSpec
        The resolved model snapshot the current operators were built from.
    """

    def __init__(self, model: Model, config: Config) -> None:
        """
        Parameters
        ----------
        model : Model
            Stack + source description. Moved to ``config.dtype`` /
            ``config.device`` in-place.
        config : Config
            Solver hyperparameters (grid resolution, harmonic truncation,
            TVF factorization, eigensolver settings).

        Notes
        -----
        ``model`` is mutated in place, not copied: ``nn.Module._apply``
        (which backs ``Model.to()``) mutates and returns ``self``, so the
        caller's own ``model`` reference is silently cast to
        ``config.dtype``/``config.device`` as a side effect of constructing
        a ``Solver`` — ``self.model`` is the *same object*, not a clone. If
        the caller needs to preserve the original (e.g. to build a second
        ``Solver`` at a different dtype/device from the same source model),
        pass a copy (``copy.deepcopy(model)``) instead of the original.
        """
        self.config = config
        self._prepared = prepare(model, config)
        # prepare() moves `model` to config.dtype/device in place and returns
        # the same object from model.to(...); model_spec was built from it.
        self.model = model

    @property
    def layersolver(self) -> LayerSolver:
        return self._prepared.layersolver

    @property
    def model_spec(self) -> ModelSpec:
        return self._prepared.model_spec

    @property
    def _ops(self):
        return self._prepared.ops
    
    def reprepare(self, layer_indices) -> "Solver":
        """Re-solve only the named layers in place; reuse everything else.

        See :func:`reprepare` for the full contract (source/lattice must be
        unchanged; autograd-graph retention on reused operators).

        Parameters
        ----------
        layer_indices : Iterable[int]
            Indices into ``model_spec.layers`` whose operators must be
            re-prepared (e.g. after mutating that layer's pattern
            parameters in place).

        Returns
        -------
        Solver
            ``self``, updated in place, for chaining
            (``solver.reprepare([i]).run()``).
        """
        self._prepared = reprepare(self._prepared, self.model, self.config, layer_indices)
        return self

    def run(self, fields: bool = False) -> ModalSolution | FieldSolution:
        """Solve the bound stack and return its scattering solution.

        Cheap: pure Redheffer star-product composition of the precomputed
        operators, with no eigendecomposition. Safe to call repeatedly after
        :meth:`reprepare` or an in-place thickness update, without rebuilding
        the ``Solver``.

        Parameters
        ----------
        fields : bool, default False
            If ``False``, return only the excitation-independent
            :class:`ModalSolution` (S-matrix + prepared handle) — sufficient
            for reflection/transmission observables. If ``True``, also
            solve for the mode amplitudes inside the stack and return a
            :class:`FieldSolution` (internal fields).

        Returns
        -------
        ModalSolution or FieldSolution
            :class:`ModalSolution` when ``fields=False``;
            :class:`FieldSolution` when ``fields=True``.
        """
        return run(self._prepared, fields=fields)

    
