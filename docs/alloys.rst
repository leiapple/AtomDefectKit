Alloys and high-entropy alloys
==============================

Scope
-----

``AlloyProperties`` provides the first composition-aware workflow in
AtomDefectKit. It currently supports random substitutional BCC alloys and
high-entropy alloys. The design follows the useful separation in
`GPUMD-Wizard <https://github.com/Jonsnow-willow/GPUMD-Wizard>`_: construct a
composition-aware ASE structure first, then apply a calculator-independent
property workflow.

The initial implementation provides:

* exact integer species counts using a largest-remainder allocation
* reproducible random site assignment with a local NumPy seed
* energy and volume per atom
* mixing enthalpy from explicit elemental reference energies
* supercell-aware relaxed and EOS lattice constants
* site- and species-resolved vacancy formation energies
* reproducible random-alloy stacking-fault slabs and curves
* chemically matched random-alloy screw-dislocation Peierls barriers
* JSON summaries of simple properties

Random BCC configuration
------------------------

.. code-block:: python

   from atomdefectkit import AlloyProperties

   workflow = AlloyProperties(
       composition={"Nb": 1, "Mo": 1, "Ta": 1, "W": 1},
       model_name="grace",
       model_parameters={"model_name": "GRACE-1L-OMAT-medium-ft-AM"},
       device="cuda",
       working_dir="NbMoTaW_grace",
   )

   atoms = workflow.build_random_supercell(
       lattice_constant=3.2,
       repetitions=(4, 4, 4),
       seed=42,
   )

The realized composition is stored in ``atoms.info["alloy_composition"]``.
The random seed and supercell repetitions are stored alongside it so a
configuration can be reproduced and interpreted later.

Simple properties
-----------------

.. code-block:: python

   reference_energies = {
       "Nb": -10.0,
       "Mo": -11.0,
       "Ta": -12.0,
       "W": -13.0,
   }

   properties = workflow.calculate_simple_properties(
       atoms,
       reference_energies=reference_energies,
   )
   workflow.save_simple_properties(properties)

Reference energies must be energies per atom calculated with the same model,
settings, and appropriate elemental reference phases. For a relaxed
zero-pressure alloy, the returned energy difference is conventionally
reported as the mixing enthalpy.

Lattice constant
----------------

The inherited elemental EOS method interprets the cube root of the total cell
volume as a lattice constant. For alloy supercells, use the alloy-aware
helpers, which account for the stored repetitions:

.. code-block:: python

   a0_relax = workflow.calculate_equilibrium_lattice_constant_relax(
       atoms.copy(), fmax=0.01
   )
   volumes, energies, a0_eos = (
       workflow.calculate_equilibrium_lattice_constant_birch_murnaghan(
           atoms.copy()
       )
   )

Vacancy formation energies
--------------------------

An alloy vacancy energy depends on both the removed site and species. The
implemented convention is

.. math::

   E_f^\mathrm{vac}(i) = E_\mathrm{defect}(i) - E_\mathrm{perfect} + \mu_{s(i)}.

Provide chemical potentials explicitly or at workflow initialization:

.. code-block:: python

   chemical_potentials = {
       "Nb": -10.0,
       "Mo": -11.0,
       "Ta": -12.0,
       "W": -13.0,
   }

   vacancy = workflow.calculate_vacancy_formation_energy(
       atoms,
       index=7,
       chemical_potentials=chemical_potentials,
   )

   site_results = workflow.calculate_site_vacancy_formation_energies(
       atoms,
       indices=[0, 1, 2, 3],
       chemical_potentials=chemical_potentials,
   )

For disordered alloys, calculate multiple sites and multiple random
configurations. A single site from one random cell is not a statistically
representative HEA vacancy energy.

Stacking-fault curves
---------------------

Create the stacking-fault workflow from the parent BCC lattice constant, not
from an already repeated random alloy supercell. The workflow first constructs
and orients the slab, then assigns exact alloy species counts using the supplied
seed. That chemical arrangement remains fixed for every displacement.

.. code-block:: python

   stacking_fault = workflow.create_stacking_fault_workflow(
       lattice_constant=a0_eos,
       seed=42,
       formula="NbMoTaW",
       info="GRACE seed 42",
       working_dir="NbMoTaW_grace/stacking_fault",
   )

   energies_110 = stacking_fault.stacking_fault(
       a=(1, 1, -1),
       b=(1, 1, 2),
       miller=(1, -1, 0),
       distance=a0_eos / 2,
       layers=30,
       num_steps=20,
       fmax=0.005,
       steps=1000,
   )

One random slab is one configurational sample. Run multiple seeds and report
the mean and spread when comparing alloy stacking-fault energies.

Peierls barrier
---------------

The alloy Peierls workflow constructs initial and translated BCC screw-dipole
cells from the effective cubic elastic constants. It then assigns one random
species array to both endpoints. Atom index ``i`` therefore has the same
chemical identity in the initial state, final state, and every interpolated NEB
image.

.. code-block:: python

   peierls = workflow.create_peierls_barrier_workflow(
       lattice_constant=a0_eos,
       elastic_constant=cij,
       seed=42,
       n_replicas=11,
       optimizer="FIRE",
       model_label="GRACE seed 42",
       working_dir="NbMoTaW_grace/peierls_barrier",
   )

Optionally insert a light atom into the initial and translated core before
relaxing the endpoints. Core positions are Cartesian coordinates in Angstrom
and can differ because the core moves along the Peierls path:

.. code-block:: python

   peierls.insert_light_element(
       "H",
       initial_core_position=(x_initial, y_initial, z_initial),
       final_core_position=(x_final, y_final, z_final),
       search_radius=1.0,
       grid_spacing=0.25,
       min_host_distance=0.6,
   )

The search is performed in the plane normal to the screw-line direction. It
selects the closest sampled position satisfying the requested host-atom
clearance and appends the light atom at the same index in both endpoints. Use
the dislocation structure or differential-displacement map to identify the
appropriate Cartesian core coordinates.

.. code-block:: python

   peierls.relax_light_element_endpoints(
       light_atom_index=-1,
       fmax=0.01,
       steps=1000,
   )
   peierls.run_light_element_neb(
       light_atom_index=-1,
       fmax=0.02,
       steps=5000,
       spring_constant=0.1,
   )
   _, _, diffusion_data = peierls.plot_light_element_diffusion_barrier(
       light_element="H"
   )

These light-element methods do not use a cell filter. They constrain every host
atom, require identical endpoint cells and host coordinates, and allow only the
selected light atom to move. The diffusion plot reports the barrier for one
light atom and therefore does not apply the factor-of-two normalization used
for a screw-dislocation dipole.

Unlike a pure periodic crystal, translated alloy dislocation cores generally
sample different local chemical environments. The endpoint energies need not
be equal, and barriers should be evaluated over multiple random seeds. The
reported curve is normalized per dislocation for the two-dislocation dipole
cell, following the existing BCC Peierls workflow.

GRACE example script
--------------------

The repository includes ``scripts/run_alloy_grace.py`` for an equiatomic BCC
NbMoTaW example. It calculates pure-element BCC reference energies with the
same GRACE model, fits the alloy EOS, saves simple properties, and calculates
``{110}`` and ``{112}`` stacking-fault curves and a screw-dislocation Peierls
barrier. Effective cubic elastic constants, representative vacancies, stacking
faults, and the Peierls calculation can be skipped.

.. code-block:: bash

   uv run --extra grace python scripts/run_alloy_grace.py

For a quick structure, EOS, energy, volume, and mixing-enthalpy run without the
more expensive calculations:

.. code-block:: bash

   uv run --extra grace python scripts/run_alloy_grace.py \
     --skip-elastic --skip-vacancies --skip-stacking-fault --skip-peierls
