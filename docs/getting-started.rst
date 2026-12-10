Getting started
===============

AtomDefectKit runs defect and surface calculations for BCC metals and ordered
B2 compounds with any ASE calculator: a machine-learned potential from the
model registry, an EAM potential, or your own. Model loading is separate from
the workflows, so the same workflow runs with any backend.

Install AtomDefectKit and one backend first (:doc:`installation`).

Command line
------------

.. code-block:: bash

   atomdefectkit --model mace --material W
   atomdefectkit --model upet --material V,Nb,Ta,Mo,W --steps basic,stacking_fault
   atomdefectkit --model pace --model-params '{"potential_file": "/path/to/potential.yaml"}' \
       --material Nb --label ACE --steps basic,screw

Each run writes to ``Test_<material>_<model>/`` (``--output-dir`` to change
it). :doc:`outputs` lists the files.

Python
------

.. code-block:: python

   import atomdefectkit
   from atomdefectkit import run_benchmark

   calc = atomdefectkit.load_model("mace", {"model_task": "omat_pbe"}, device="cuda")
   results = run_benchmark(calc, "W", working_dir="Test_W_mace", label="MACE",
                           steps=["basic", "stacking_fault"])

Any ASE calculator works the same way, for example an EAM potential:

.. code-block:: python

   from atomdefectkit import BasicProperties
   from atomdefectkit.utils.eam import load_eam

   calc = load_eam("w_eam4.fs")
   props = BasicProperties(calculator=calc, working_dir="Test_W_eam")

The notebooks in ``examples/notebooks/`` run in seconds with the W EAM that
ships with the tests (:doc:`examples`).

Listing the models
------------------

.. code-block:: python

   import atomdefectkit

   print(atomdefectkit.available_models())
   print(atomdefectkit.available_model_metadata())

Comparing with DFT
------------------

The package bundles DFT reference data for every registered material.
``scripts/compare_with_dft.py <run>`` overlays a finished run on it; see
:doc:`workflows`.
