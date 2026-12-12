Examples and scripts
====================

Benchmark command
-----------------

``atomdefectkit`` runs the defect benchmark for any registered model backend
and material. It calls :func:`atomdefectkit.benchmarks.run_benchmark`, which
performs the steps below that the material's crystal prototype defines:

* lattice-constant relaxation and EOS fit
* elastic constants
* vacancy and interstitial formation energies
* surface energies
* phonon dispersion
* stacking-fault curves
* traction-separation curves
* screw-dislocation dipoles and the Peierls barrier NEB, when the elastic
  constants are mechanically stable

Each backend has a parameter preset (``atomdefectkit.cli.MODEL_PRESETS``).
``--model-params`` overrides it, ``--steps`` runs a subset,
``--step-options`` changes step options, and a comma-separated
``--material`` list loops over registered materials. An unregistered
material needs ``--initial-a0`` (and ``--structure b2`` for a compound).

.. code-block:: bash

   uv run --extra mace atomdefectkit --model mace --material V --initial-a0 2.997

   # All five BCC metals with UPET
   uv run --extra upet atomdefectkit --model upet --material V,Nb,Ta,Mo,W

   # A local ACE potential, basic properties and screw dislocation only
   uv run --extra pace atomdefectkit --model pace \
     --model-params '{"potential_file": "/path/to/output_potential.yaml"}' \
     --label ACE2025 --material Nb --steps basic,screw

   # Finer stacking-fault curves
   atomdefectkit --model mace --material W --steps stacking_fault \
     --step-options '{"stacking_fault": {"n_points": {"110": 40}}}'

``python scripts/run_benchmark.py`` is the same command, kept for existing
job scripts. ``scripts/slurm_run_benchmark.sh`` submits it on a cluster
(:doc:`installation`).

Other scripts
-------------

``scripts/compare_with_dft.py``
   Overlays one or more finished runs on the packaged DFT data
   (:doc:`workflows`).

``scripts/run_b2_foundation.py``
   The B2 benchmark: elastic constants, APB energy, (110) gamma surface and
   paths, and quadrupole Peierls barriers, with any model backend or an EAM
   file (:doc:`b2-benchmark`).

``scripts/run_b2_grace.py``
   Older B2 driver: bulk properties, {011}<100> and {1-10}<111> slab gamma
   lines and a Peierls barrier from supplied endpoints.

``scripts/run_b2_dislocations.py``
   La Rosa et al. (2025) B2 edge and screw monopoles with an EAM potential
   (:doc:`b2`).

Notebooks
---------

``examples/notebooks/`` has three notebooks that use the Marinica W EAM
from ``tests/data`` and run in seconds on a laptop:

``basic_properties.ipynb``
   Lattice constant, elastic constants, vacancy and surface energies.

``stacking_fault.ipynb``
   A {110} stacking-fault curve.

``traction_separation.ipynb``
   A traction-separation curve, and how to run an adsorbate coverage scan
   with a potential that describes the adsorbate.

Start Jupyter from ``examples/notebooks/`` with the ``dev`` group installed
(``uv sync --group dev``).
