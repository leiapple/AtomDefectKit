"""Shared slab-construction helpers."""

from __future__ import annotations

from ase.build import surface


def build_surface_slab(
    structure,
    miller_indices,
    layers,
    repeat=(1, 1, 1),
    vacuum=0.0,
    center_axis=None,
):
    """Build a repeated surface slab from a bulk structure.

    Args:
        structure: Bulk structure used to generate the slab.
        miller_indices: Surface Miller index passed to ``ase.build.surface``.
        layers: Number of atomic layers in the slab.
        repeat: Repetition counts along the slab cell vectors.
        vacuum: Vacuum spacing added by ``ase.build.surface`` in Angstrom.
        center_axis: Retained for API compatibility. ``ase.build.surface``
            performs the required centering when positive vacuum is requested.

    Returns:
        ase.Atoms: Generated slab.
    """
    surface_vacuum = None if vacuum <= 0.0 else vacuum
    slab = surface(
        structure,
        miller_indices,
        layers=layers,
        periodic=True,
        vacuum=surface_vacuum,
    )
    slab = slab.repeat(tuple(repeat))
    # ``ase.build.surface`` already centers the slab when vacuum is requested.
    # Re-centering with zero vacuum shortens a periodic cell to the atomic span,
    # causing atoms on opposite boundaries to overlap through periodic images.
    return slab


def build_repeated_slab(structure, repeat=(1, 1, 1), vacuum=0.0, center_axis=2):
    """Repeat an existing slab or unit cell and center it along one axis.

    Args:
        structure: Structure to repeat.
        repeat: Repetition counts along the three cell vectors.
        vacuum: Vacuum spacing used when centering.
        center_axis: Cell axis passed to ``Atoms.center`` when ``vacuum`` is
            positive. No centering is applied for a zero-vacuum periodic cell.

    Returns:
        ase.Atoms: Repeated and centered structure.
    """
    slab = structure.repeat(tuple(repeat))
    if center_axis is not None and vacuum > 0.0:
        slab.center(vacuum=vacuum, axis=center_axis)
    return slab
