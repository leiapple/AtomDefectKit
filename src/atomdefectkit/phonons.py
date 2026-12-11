"""Phonon band structure with phonopy."""

from __future__ import annotations

import warnings

import numpy as np
from ase import Atoms

from atomdefectkit.results import PhononResult
from atomdefectkit.utils.deprecation import renamed_kwargs


def _ase_to_phonopy(structure):
    """Convert ASE ``Atoms`` to ``PhonopyAtoms``."""
    from phonopy.structure.atoms import PhonopyAtoms

    return PhonopyAtoms(
        symbols=structure.get_chemical_symbols(),
        cell=structure.cell.array,
        scaled_positions=structure.get_scaled_positions(),
    )


def _phonopy_to_ase(cell):
    """Convert a phonopy cell to periodic ASE ``Atoms``."""
    return Atoms(
        symbols=list(cell.symbols),
        cell=np.asarray(cell.cell),
        scaled_positions=np.asarray(cell.scaled_positions),
        pbc=True,
    )


@renamed_kwargs(npoints="n_points", labels_path="band_path")
def phonon_band_structure(
    atoms,
    calculator,
    special_points=None,
    band_path=None,
    supercell_matrix=None,
    primitive_matrix="auto",
    displacement=0.01,
    n_points=51,
) -> PhononResult:
    """Calculate the phonon band structure along a high-symmetry path.

    Args:
        atoms: Structure used for the phonon calculation. Not modified.
        calculator: ASE calculator.
        special_points: High-symmetry points in fractional reciprocal
            coordinates. When omitted, ASE derives them from the primitive cell.
        band_path: Special-point labels of each path segment, e.g.
            ``[['N', 'G', 'H', 'P', 'G']]`` (any nested sequence). Derived by
            ASE when omitted.
        supercell_matrix: Phonopy supercell matrix. Defaults to a 3x3x3 diagonal supercell.
        primitive_matrix: Primitive-cell setting passed to phonopy.
        displacement: Finite-displacement amplitude in Angstrom.
        n_points: Points per path segment.

    Returns:
        PhononResult: Band distances and frequencies (THz) per segment.

    Raises:
        ImportError: If ``phonopy`` or ``spglib`` is missing.
        RuntimeError: If the primitive cell cannot be determined.
    """
    try:
        import ase
        import spglib
        from ase.cell import Cell
        from phonopy import Phonopy
        from phonopy.phonon.band_structure import get_band_qpoints_and_path_connections
        from phonopy.structure.cells import PrimitiveMatrixAutoDefaultWarning
    except ImportError as exc:
        raise ImportError("Phonon dispersion requires the optional dependencies 'phonopy' and 'spglib'.") from exc

    if supercell_matrix is None:
        supercell_matrix = np.diag([3, 3, 3])

    with warnings.catch_warnings():
        if primitive_matrix == "auto":
            warnings.filterwarnings("ignore", category=PrimitiveMatrixAutoDefaultWarning)
        phonon = Phonopy(
            unitcell=_ase_to_phonopy(atoms),
            supercell_matrix=supercell_matrix,
            primitive_matrix=primitive_matrix,
        )
    phonon.generate_displacements(distance=displacement)

    set_of_forces = []
    for cell in phonon.supercells_with_displacements:
        displaced = _phonopy_to_ase(cell)
        displaced.calc = calculator
        forces = displaced.get_forces()
        forces -= np.mean(forces, axis=0)
        set_of_forces.append(forces)
    phonon.forces = np.array(set_of_forces)
    phonon.produce_force_constants()

    primitive = spglib.find_primitive((atoms.get_cell().T, atoms.get_scaled_positions(), atoms.get_atomic_numbers()))
    if primitive is None:
        raise RuntimeError("Failed to determine the primitive cell for the phonon calculation.")
    cell = Cell(primitive[0])

    if special_points is None:
        special_points = cell.get_bravais_lattice().get_special_points()
    if band_path is None:
        band_path = ase.dft.kpoints.parse_path_string(cell.bandpath().path)
    band_path = [list(segment) for segment in band_path]

    labels = []
    path = []
    for labels_of_segment in band_path:
        segment = []
        for label in labels_of_segment:
            labels.append(label)
            segment.append(list(special_points[label]))
        path.append(segment)

    qpoints, connections = get_band_qpoints_and_path_connections(path, npoints=n_points)
    phonon.run_band_structure(qpoints, path_connections=connections, labels=labels)
    bands = phonon.get_band_structure_dict()
    return PhononResult(
        distances=[np.asarray(d) for d in bands["distances"]],
        frequencies=[np.asarray(f) for f in bands["frequencies"]],
        band_path=band_path,
        formula="".join(phonon.primitive.symbols),
        force_constants=phonon.force_constants,
    )
