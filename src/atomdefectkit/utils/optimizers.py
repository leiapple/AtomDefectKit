"""Shared ASE optimizer helpers.

Cell filters, as used in the package:

* ``"frechet"`` (:class:`ase.filters.FrechetCellFilter`): relaxes positions and
  the cell together with a well-conditioned cell parametrization. Use it for
  any combined relaxation, e.g. the NEB endpoints.
* ``"unitcell"`` (:class:`ase.filters.UnitCellFilter`): the older filter;
  traction separation still uses it with a mask so that only the cell
  vector normal to the surface changes, which keeps earlier results reproducible.
* ``"strain"`` (:class:`ase.filters.StrainFilter`): the cell only, with fixed
  fractional positions.

The bulk lattice constant is not relaxed with a filter; :mod:`atomdefectkit.bulk`
fits an equation of state instead.
"""

from __future__ import annotations

from ase.optimize import BFGS, FIRE, LBFGS
from ase.optimize.sciopt import SciPyFminCG

OPTIMIZER_REGISTRY = {
    "FIRE": FIRE,
    "BFGS": BFGS,
    "LBFGS": LBFGS,
    "SCIPYFMINCG": SciPyFminCG,
}

#: Alternative spellings of the optimizer names (upper case).
OPTIMIZER_ALIASES = {
    "SCIPY_FMIN_CG": "SCIPYFMINCG",
    "SCIPY-FMIN-CG": "SCIPYFMINCG",
    "SCIPY FMIN CG": "SCIPYFMINCG",
}


def normalize_optimizer_name(optimizer: str) -> str:
    """Normalize and validate an ASE optimizer name.

    Args:
        optimizer: User-provided optimizer label.

    Returns:
        str: Canonical optimizer name accepted by ``OPTIMIZER_REGISTRY``.

    Raises:
        ValueError: If the requested optimizer is not supported.
    """
    name = optimizer.upper()
    canonical_name = OPTIMIZER_ALIASES.get(name, name)
    if canonical_name not in OPTIMIZER_REGISTRY:
        allowed = "', '".join(OPTIMIZER_REGISTRY)
        raise ValueError(f"Optimizer must be '{allowed}', not {optimizer}")
    return canonical_name


def build_optimizer(target, optimizer: str, **kwargs):
    """Create an ASE optimizer for a structure, filter, or NEB object.

    Args:
        target: ASE object passed to the optimizer constructor.
        optimizer: Optimizer label such as ``FIRE``, ``BFGS``, ``LBFGS``,
            or ``SciPyFminCG``.
        **kwargs: Extra keyword arguments forwarded to the optimizer constructor.

    Returns:
        FIRE | BFGS | LBFGS | SciPyFminCG: Configured optimizer instance.
    """
    name = normalize_optimizer_name(optimizer)
    return OPTIMIZER_REGISTRY[name](target, **kwargs)


CELL_FILTERS = {
    "strain": "StrainFilter",
    "unitcell": "UnitCellFilter",
    "frechet": "FrechetCellFilter",
}


def relax(
    atoms,
    calculator=None,
    optimizer: str = "FIRE",
    fmax: float = 0.01,
    steps: int | None = None,
    logfile=None,
    cell_filter: str | None = None,
    **filter_kwargs,
):
    """Relax a structure in place with one ASE optimizer.

    Args:
        atoms: Structure to relax. It is modified in place and returned.
        calculator: Optional calculator attached before relaxing. When omitted,
            the calculator already attached to ``atoms`` is used.
        optimizer: Optimizer label accepted by ``build_optimizer``.
        fmax: Force convergence threshold in eV/Angstrom.
        steps: Optional maximum number of optimizer steps.
        logfile: Optional optimizer logfile path.
        cell_filter: Optional cell filter, one of ``"strain"``, ``"unitcell"`` or
            ``"frechet"``. When omitted, only atomic positions are relaxed.
        **filter_kwargs: Extra keyword arguments passed to the cell filter,
            for example ``mask``.

    Returns:
        ase.Atoms: The relaxed ``atoms``.
    """
    if calculator is not None:
        atoms.calc = calculator

    target = atoms
    if cell_filter is not None:
        import ase.filters

        try:
            filter_name = CELL_FILTERS[cell_filter.lower()]
        except KeyError as exc:
            allowed = "', '".join(CELL_FILTERS)
            raise ValueError(f"cell_filter must be '{allowed}', not {cell_filter!r}") from exc
        target = getattr(ase.filters, filter_name)(atoms, **filter_kwargs)

    run_kwargs = {"fmax": fmax}
    if steps is not None:
        run_kwargs["steps"] = steps
    build_optimizer(target, optimizer, logfile=logfile).run(**run_kwargs)
    return atoms


def relax_two_stage(
    atoms,
    calculator=None,
    fmax_fire=0.01,
    fmax_bfgs=0.001,
    logfile_prefix=None,
    optimizers=("FIRE", "BFGS"),
):
    """Relax atomic positions with a robust optimizer, then refine with a fast one.

    Args:
        atoms: Structure to relax in place.
        calculator: Optional calculator attached before relaxing.
        fmax_fire: Force threshold for the first stage.
        fmax_bfgs: Force threshold for the second stage.
        logfile_prefix: Optional path prefix; logs go to
            ``<prefix>_<optimizer>_relax.log`` for each stage (``fire`` and
            ``bfgs`` by default). ``None`` writes no logs.
        optimizers: Optimizer names of the two stages.

    Returns:
        ase.Atoms: The relaxed ``atoms``.
    """
    for optimizer, fmax in zip(optimizers, (fmax_fire, fmax_bfgs), strict=True):
        name = normalize_optimizer_name(optimizer)
        logfile = None if logfile_prefix is None else f"{logfile_prefix}_{name.lower()}_relax.log"
        relax(atoms, calculator, name, fmax=fmax, logfile=logfile)
    return atoms
