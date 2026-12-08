Workflows
=========

Materials and crystal prototypes
--------------------------------

The workflows take their structure-specific inputs from
:mod:`atomdefectkit.materials` instead of hard-coding BCC geometry:

* a :class:`~atomdefectkit.materials.CrystalPrototype` describes one crystal
  structure: the conventional-cell builder, interstitial sites, point-defect
  supercell, surfaces, phonon band path, stacking-fault slip systems,
  traction-separation surfaces and screw-dislocation geometry;
* a :class:`~atomdefectkit.materials.Material` combines a prototype with
  chemical species, a starting lattice constant and the id of its packaged
  reference data.

``BCC`` and ``B2`` prototypes ship with the package, and V, Nb, Ta, Mo and W are
registered BCC materials. :func:`atomdefectkit.benchmarks.run_benchmark` runs
every step the material's prototype defines and skips the rest:

.. code-block:: python

   from atomdefectkit import BasicProperties, Material, register_material
   from atomdefectkit.benchmarks import run_benchmark
   from atomdefectkit.materials import BCC

   register_material(Material("Cr", ("Cr",), BCC, initial_a0=2.88))
   workflow = BasicProperties(model_name="mace", working_dir="Test_Cr_mace")
   run_benchmark(workflow, "Cr", label="MACE", steps=["basic", "stacking_fault"])

Reference data
^^^^^^^^^^^^^^

DFT reference data live in ``atomdefectkit/data/<material id>/``. Each folder
has a ``manifest.json`` that maps data keys such as ``basic_properties``,
``stacking_fault_110`` or ``peierls_barrier`` to files and documents their
columns and units. Look files up with
:func:`atomdefectkit.data.reference_file`; adding data for a new material only
needs a new folder.

BasicProperties
---------------

``BasicProperties`` is the main high-level workflow entry point. It can be
initialized either from a registered model name or from an existing
ASE-compatible calculator.

Typical sequence
----------------

A common single-element workflow is:

1. build a bulk BCC cell
2. relax or fit the equilibrium lattice constant
3. compute elastic constants
4. compute point-defect properties
5. compute surface or stacking-fault properties
6. run screw-dislocation or traction-separation workflows if needed

Example
-------

.. code-block:: python

   import numpy as np
   from ase.build import bulk
   from atomdefectkit import BasicProperties

   workflow = BasicProperties(
       model_name="mace",
       model_parameters={"model_task": "omat_pbe", "default_dtype": "float64"},
       device="cuda",
       working_dir="Test_V_mace",
   )

   atoms = bulk("V", "bcc", a=2.997, cubic=True)

   a0_relax = workflow.calculate_equilibrium_a0_relax(atoms.copy(), fmax=0.001)
   volumes, energies, a0_fit = workflow.calculate_equilibrium_a0_birch_murnaghan(
       atoms.copy(),
       vol_range=np.linspace(0.95, 1.05, 40),
   )

   atoms.set_cell([a0_fit] * 3, scale_atoms=True)
   cij = workflow.calculate_elastic_constants(atoms.copy(), verbose=False)
   vacancy_energy = workflow.calculate_vacancy_formation_energy(atoms.copy())

Important sub-workflows
-----------------------

Stacking fault
^^^^^^^^^^^^^^

Create from ``BasicProperties.create_stacking_fault_workflow()`` to reuse the
same calculator and working directory conventions.

Traction separation
^^^^^^^^^^^^^^^^^^^

Create from ``BasicProperties.create_traction_separation_workflow()``.

This workflow is intended for opening-mode slab separation calculations and
plotting traction-separation curves for surfaces such as ``(100)`` and
``(110)``.

Screw dislocation
^^^^^^^^^^^^^^^^^

Create from ``BasicProperties.create_screw_dislocation_workflow()``, which
accepts a :class:`~atomdefectkit.materials.Material` or an element symbol. The
Burgers vector, slip plane, core shift and Peierls-valley spacing come from the
prototype's ``screw`` geometry (``BCC_SCREW`` for the 1/2<111>{110} screw).

The screw-dislocation workflow expects a physically reasonable cubic elastic
tensor. The package now checks the cubic stability conditions before building
the dislocation object:

* ``C11 - C12 > 0``
* ``C11 + 2*C12 > 0``
* ``C44 > 0``

If these conditions fail, the workflow raises a clear error and the example
scripts skip the screw-dislocation section instead of crashing the entire run.

NEB
^^^

:class:`~atomdefectkit.neb.PeierlsBarrier` (formerly
``BCCScrewDislocPeierlsBarrier``, still available under that name) runs the
screw-dislocation Peierls barrier NEB and writes optimizer progress to log
files in the chosen working directory.

Working directories and outputs
-------------------------------

Most workflows inherit from a shared path helper so they can write logs, plots,
and JSON outputs under a consistent working directory. This matters especially
for long HPC runs, where you want output files to be grouped by model and
element.
