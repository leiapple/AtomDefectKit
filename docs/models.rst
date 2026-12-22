Model loaders
=============

Overview
--------

AtomDefectKit discovers bundled model loaders from ``atomdefectkit.models`` and
registers them into a model registry at import time.

The public entry points are:

* ``atomdefectkit.available_models()``
* ``atomdefectkit.available_model_metadata()``
* ``atomdefectkit.load_model()``
* ``atomdefectkit.BasicProperties(model_name=...)``

Listing available models
------------------------

.. code-block:: python

   import atomdefectkit

   print(atomdefectkit.available_models())
   print(atomdefectkit.available_model_metadata())

Creating a calculator directly
------------------------------

.. code-block:: python

   import atomdefectkit

   calc = atomdefectkit.load_model(
       "mace",
       {
           "model_task": "omat_pbe",
           "default_dtype": "float64",
       },
       device="cuda",
   )

Creating a workflow from a model name
-------------------------------------

.. code-block:: python

   from atomdefectkit import BasicProperties

   workflow = BasicProperties(
       model_name="upet",
       model_parameters={},
       device="cuda",
       working_dir="Test_V_upet",
   )

   calc = workflow.calculator

Using an existing ASE calculator
--------------------------------

If you already have an ASE-compatible calculator, pass it directly and skip the
model registry:

.. code-block:: python

   from atomdefectkit import BasicProperties

   workflow = BasicProperties(
       calculator=existing_calc,
       working_dir="my_results",
   )

Error handling
--------------

The workflow layer validates model names and surfaces missing dependencies or
invalid model parameters as workflow-level errors. When a CUDA-backed model
fails to initialize because CUDA is unavailable, the package attempts a CPU
fallback and emits a warning.

Backend-specific notes
----------------------

``pace``
   Uses a local potential file and should currently be kept on Python 3.11.

``mace``
   Often benefits from ``default_dtype="float64"`` for geometry optimization
   and elastic-property calculations.

``grace``
   Foundation models are selected with ``model_name``; see :doc:`b2-benchmark`
   for downloading them.

``nep``
   NEP89 (``model_name="nep89"``, the default) or any NEP file in the legacy
   GPUMD layout via ``model_path``. Runs on the CPU through calorine.

``dpa``
   DPA4-Neo trained on OMat24 is the default. ``model_name`` also selects the
   Nano, Mini, Air and Plus sizes or a multi-task DPA-3 model, whose branch is
   set with ``head`` (default ``Omat24``). ``freeze=True`` compiles a DPA4
   checkpoint when it is loaded, which takes up to a minute and pays off in long
   runs. ``model_name="DPA-4.1C-Air-OAM"`` is a small, fast model for large
   dislocation cells; use it with ``freeze=True``, which also compresses it. The network runs in single precision. DeePMD-kit fixes the device when
   it is first loaded, so use one device per Python process.

Every backend runs through the same ``atomdefectkit`` command
(:doc:`examples`).

Parameters
----------

These tables are generated from ``atomdefectkit.available_model_metadata()``
when the documentation is built, so they always match the installed loaders.
Pass the parameters as ``model_parameters`` (Python) or ``--model-params``
(command line).

.. include:: _generated/model_parameters.rst
