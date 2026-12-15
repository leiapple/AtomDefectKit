"""Load tabulated EAM potentials with matscipy, optionally thinned for speed."""

from __future__ import annotations

import os


def load_eam(path, kind: str | None = None, stride: int = 1):
    """Return a matscipy EAM calculator for a ``.fs``/``.eam.alloy`` file.

    Tabulated potentials often store 10^4-10^5 points per function, which makes
    spline evaluation the bottleneck. ``stride`` keeps every ``stride``-th point;
    for the Marinica W EAM4 (``tests/data/w_eam4.fs``), ``stride=50`` changes
    forces by less than 1e-4 eV/Angstrom and is about 30x faster.

    Args:
        path: Potential file.
        kind: ``"eam/fs"`` or ``"eam/alloy"``. Inferred from the file name
            (``.fs`` means Finnis-Sinclair) when omitted.
        stride: Keep every ``stride``-th tabulated point; 1 keeps all.

    Returns:
        matscipy.calculators.eam.EAM: The calculator.
    """
    from matscipy.calculators.eam import EAM

    path = os.fspath(path)
    kind = kind or ("eam/fs" if path.endswith(".fs") else "eam/alloy")
    if stride == 1:
        return EAM(path, kind=kind)

    from matscipy.calculators.eam.calculator import _make_splines
    from matscipy.calculators.eam.io import read_eam

    _, params, embedding, density, repulsion = read_eam(path, kind=kind)
    dr = params.distance_grid_spacing * stride
    return EAM(
        atomic_numbers=params.atomic_numbers,
        F=_make_splines(params.density_grid_spacing * stride, embedding[..., ::stride]),
        f=_make_splines(dr, density[..., ::stride]),
        rep=_make_splines(dr, repulsion[..., ::stride]),
        cutoff=params.cutoff,
    )
