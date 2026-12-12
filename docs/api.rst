API reference
=============

This section exposes the current Python API directly from the source modules.
For higher-level usage guidance, see :doc:`workflows` and :doc:`examples`.

Top-level package
-----------------

.. automodule:: atomdefectkit
   :members: available_models, available_model_metadata

The package root re-exports the main classes and functions, e.g.
``atomdefectkit.BasicProperties`` or ``atomdefectkit.run_benchmark``; they are
documented in their modules below.

Materials
---------

.. automodule:: atomdefectkit.materials

.. autofunction:: atomdefectkit.materials.resolve_material

.. automodule:: atomdefectkit.materials.base
   :members:

.. automodule:: atomdefectkit.materials.bcc
   :members:

.. automodule:: atomdefectkit.materials.b2
   :members:

Calculations and results
------------------------

.. automodule:: atomdefectkit.bulk
   :members:

.. automodule:: atomdefectkit.point_defects
   :members:

.. automodule:: atomdefectkit.surfaces
   :members:

.. automodule:: atomdefectkit.phonons
   :members:

.. automodule:: atomdefectkit.results
   :members:

.. automodule:: atomdefectkit.plotting
   :members:

Benchmark
---------

.. automodule:: atomdefectkit.benchmarks
   :members:

.. automodule:: atomdefectkit.steps
   :members:

Core workflows
--------------

.. automodule:: atomdefectkit.b2
   :members:

.. automodule:: atomdefectkit.basic_properties
   :members:

.. automodule:: atomdefectkit.screw
   :members:

.. automodule:: atomdefectkit.dislocation
   :members:

.. automodule:: atomdefectkit.interaction
   :members:
   :undoc-members:

.. automodule:: atomdefectkit.neb
   :members:

.. automodule:: atomdefectkit.stacking_fault
   :members:

.. automodule:: atomdefectkit.traction_separation
   :members:

Shared helpers
--------------

.. automodule:: atomdefectkit.data
   :members:

.. automodule:: atomdefectkit.units
   :members:

.. automodule:: atomdefectkit.utils.optimizers
   :members:

.. automodule:: atomdefectkit.utils.paths
   :members:

.. automodule:: atomdefectkit.utils.eam
   :members:

.. automodule:: atomdefectkit.utils.calculators
   :members:

.. automodule:: atomdefectkit.utils.deprecation
   :members:

Command line
------------

.. automodule:: atomdefectkit.cli
   :members: main, parse_args

Registry helpers
----------------

.. automodule:: atomdefectkit.model_loader
   :members:

.. automodule:: atomdefectkit.model_discovery
   :members:

.. automodule:: atomdefectkit.registry
   :members:
