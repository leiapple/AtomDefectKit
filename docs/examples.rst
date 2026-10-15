Examples and scripts
====================

Single-element test scripts
---------------------------

The repository includes model-specific example scripts under ``scripts/``:

* ``run_tests_7net.py``
* ``run_tests_fairchem.py``
* ``run_tests_grace.py``
* ``run_tests_mace.py``
* ``run_tests_pace.py``
* ``run_tests_upet.py``

Alloy example
-------------

``run_alloy_grace.py`` demonstrates simple properties of a reproducible random
equiatomic BCC NbMoTaW configuration. It includes same-model elemental BCC
references for mixing enthalpy and alloy vacancy calculations.

.. code-block:: bash

   uv run --extra grace python scripts/run_alloy_grace.py \
     --skip-elastic --skip-vacancies --skip-stacking-fault --skip-peierls

Without the skip options, the script also calculates random-alloy ``{110}``
and ``{112}`` stacking-fault curves and an 11-image screw-dislocation Peierls
barrier using the same GRACE calculator.

The five-component equiatomic MoNbTaVW workflow is available separately:

.. code-block:: bash

   uv run --extra grace python scripts/run_alloy_monbtavw_grace.py

Its default ``5 5 5`` conventional-BCC repetitions contain 250 sites and
therefore exactly 50 atoms of Mo, Nb, Ta, V, and W.

MoNbTaVW SLURM submission
-------------------------

Create the GRACE environment once on the login node:

.. code-block:: bash

   export ADKIT_ENV_DIR="/scratch-shared/$USER/adkit-envs/grace"
   export UV_CACHE_DIR="/scratch-shared/$USER/uv-cache"
   export UV_LINK_MODE=copy
   ./scripts/install_adkit_grace_hpc.sh

Submit the inexpensive validation mode before the complete calculation:

.. code-block:: bash

   sbatch --export=ALL,QUICK=1 scripts/slurm_run_alloy_monbtavw_grace.sh
   sbatch scripts/slurm_run_alloy_monbtavw_grace.sh

The job uses ``/scratch-shared/$USER/adkit-envs/grace`` by default and writes
each job to a separate directory below
``/scratch-shared/$USER/adkit-runs/MoNbTaVW-grace``.

These scripts perform a relatively broad workflow:

* lattice-constant relaxation and EOS fitting
* elastic constants
* vacancy and interstitial formation energies
* stacking fault calculations
* traction-separation calculations
* screw-dislocation and NEB calculations, when the elastic tensor is stable

Five-element BCC batch scripts
------------------------------

The repository also includes wrappers that loop over the project BCC set:

* ``V``
* ``Nb``
* ``Ta``
* ``Mo``
* ``W``

Available wrappers include:

* ``run_tests_7net_bcc_elements.py``
* ``run_tests_fairchem_bcc_elements.py``
* ``run_tests_grace_bcc_elements.py``
* ``run_tests_upet_bcc_elements.py``

Running a script from a repository checkout
-------------------------------------------

.. code-block:: bash

   uv sync --extra mace
   uv run --extra mace python scripts/run_tests_mace.py --element V --initial-a0 2.997

Running from outside the repository
-----------------------------------

.. code-block:: bash

   uv run --project /path/to/AtomDefectKit --extra upet \
     python /path/to/AtomDefectKit/scripts/run_tests_upet_bcc_elements.py

SLURM usage
-----------

The repository includes ``scripts/slurm_run_model_test.sh`` as a starting point
for cluster submission. For example:

.. code-block:: bash

   sbatch --export=ALL,MODEL=upet,RUN_MODE=bcc_elements \
     scripts/slurm_run_model_test.sh

   sbatch --export=ALL,MODEL=mace,RUN_MODE=single,ELEMENT=V,INITIAL_A0=2.997 \
     scripts/slurm_run_model_test.sh

Documentation-local example
---------------------------

A minimal programmatic usage pattern is:

.. code-block:: python

   import atomdefectkit
   from atomdefectkit import BasicProperties

   calc = atomdefectkit.load_model(
       "pace",
       {"potential_file": "/path/to/potential.yaml"},
   )

   workflow = BasicProperties(calculator=calc, working_dir="Test_Nb_pace")
