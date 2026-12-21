# metarcwa/_batch.py
"""
_batch — batch-axis alignment shared by ``model`` and ``solver``
=================================================================

Solver tensors carry the batch ``[*G, *S]``: the geometry batch ``G`` of the
patterns (leading, any shape, broadcast between layers), then the sweep ``S``
(``[N_wl, N_theta, N_phi]`` from :class:`~metarcwa.model.source.Source`).
Everything broadcasts right-aligned, so a per-wavelength tensor is placed on
the wavelength axis and a pattern ahead of the sweep, once, by these two
functions.
"""

import torch


def align_wavelength(t: torch.Tensor, sweep_ndim: int = 3) -> torch.Tensor:
    """Per-wavelength ``[N_wl]`` (or 0-d) tensor as ``[N_wl, 1, ..., 1]``,
    ``sweep_ndim`` axes in all."""
    return t.reshape(-1, *(1,) * (sweep_ndim - 1))


def align_pattern(pattern: torch.Tensor, sweep_ndim: int = 3) -> torch.Tensor:
    """Pattern ``[*G, Ny, Nx]`` as ``[*G, 1, ..., 1, Ny, Nx]``, with
    ``sweep_ndim`` singleton sweep axes."""
    return pattern.reshape(*pattern.shape[:-2], *(1,) * sweep_ndim, *pattern.shape[-2:])
