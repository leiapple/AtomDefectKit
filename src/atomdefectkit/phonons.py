"""Phonon band structure with phonopy."""

from __future__ import annotations

import warnings

import numpy as np

from atomdefectkit.results import PhononResult
from atomdefectkit.utils.deprecation import renamed_kwargs


@renamed_kwargs(npoints="n_points")
def phonon_band_structure(
    atoms,
    calculator,
    special_points=None,
    labels_path=None,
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
        labels_path: Band path as a sequence of label paths, e.g.
            ``[['N', 'G', 'H', 'P', 'G']]``. Derived by ASE when omitted.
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
        from ase import Atoms
        from ase.cell import Cell
        from phonopy import Phonopy
        from phonopy.phonon.band_structure import get_band_qpoints_and_path_connections
        from phonopy.structure.atoms import PhonopyAtoms
        from phonopy.structure.cells import PrimitiveMatrixAutoDefaultWarning
    except ImportError as exc:
        raise ImportError("Phonon dispersion requires the optional dependencies 'phonopy' and 'spglib'.") from exc

    def ase_to_phonopy(structure):
        return PhonopyAtoms(
            symbols=structure.get_chemical_symbols(),
            cell=structure.cell.array,
            scaled_positions=structure.get_scaled_positions(),
        )

    def phonopy_to_ase(cell):
        return Atoms(
            symbols=list(cell.symbols),
            cell=np.asarray(cell.cell),
            scaled_positions=np.asarray(cell.scaled_positions),
            pbc=True,
        )

    if supercell_matrix is None:
        supercell_matrix = np.diag([3, 3, 3])

    with warnings.catch_warnings():
        if primitive_matrix == "auto":
            warnings.filterwarnings("ignore", category=PrimitiveMatrixAutoDefaultWarning)
        phonon = Phonopy(
            unitcell=ase_to_phonopy(atoms),
            supercell_matrix=supercell_matrix,
            primitive_matrix=primitive_matrix,
        )
    phonon.generate_displacements(distance=displacement)

    set_of_forces = []
    for cell in phonon.supercells_with_displacements:
        displaced = phonopy_to_ase(cell)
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
    if labels_path is None:
        labels_path = ase.dft.kpoints.parse_path_string(cell.bandpath().path)
    labels_path = [list(segment) for segment in labels_path]

    labels = []
    path = []
    for label_path in labels_path:
        segment = []
        for label in label_path:
            labels.append(label)
            segment.append(list(special_points[label]))
        path.append(segment)

    qpoints, connections = get_band_qpoints_and_path_connections(path, npoints=n_points)
    phonon.run_band_structure(qpoints, path_connections=connections, labels=labels)
    bands = phonon.get_band_structure_dict()
    return PhononResult(
        distances=[np.asarray(d) for d in bands["distances"]],
        frequencies=[np.asarray(f) for f in bands["frequencies"]],
        labels_path=labels_path,
        formula="".join(phonon.primitive.symbols),
        force_constants=phonon.force_constants,
    )
