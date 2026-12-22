Installation and environments
=============================

This is the one place for installing AtomDefectKit. The other pages assume
an environment set up as described here.

Python versions
---------------

The core package is tested on Python 3.11, 3.12 and 3.13. Use 3.11 when in
doubt: the ``pace`` backend supports only 3.11.

.. code-block:: bash

   curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is not installed
   uv python install 3.11

One backend per environment
---------------------------

AtomDefectKit supports several MLIP backends, which often need incompatible
versions of NumPy, PyTorch, TensorFlow, JAX or CUDA helper packages. The
extras are therefore mutually exclusive: install one backend per
environment. The extras are

``7net``, ``chgnet``, ``dpa``, ``fairchem``, ``grace``, ``mace``,
``mattersim``, ``nep``, ``nequip``, ``nequix``, ``pace``, ``upet``.

:doc:`models` lists each backend's parameters.

From a repository checkout
--------------------------

.. code-block:: bash

   git clone https://github.com/leiapple/AtomDefectKit.git
   cd AtomDefectKit
   uv sync --python 3.11 --extra mace
   uv run --extra mace atomdefectkit --model mace --material W

Keep ``--extra <backend>`` on every ``uv run``; without it, uv re-syncs the
environment and removes the backend.

To keep one persistent environment per backend, set
``UV_PROJECT_ENVIRONMENT``:

.. code-block:: bash

   UV_PROJECT_ENVIRONMENT=.venv-mace uv sync --extra mace
   UV_PROJECT_ENVIRONMENT=.venv-upet uv sync --extra upet
   UV_PROJECT_ENVIRONMENT=.venv-upet uv run --extra upet atomdefectkit --model upet

When you call ``uv`` from another directory, ``--extra`` applies only with
``--project``:

.. code-block:: bash

   uv sync --project /path/to/AtomDefectKit --extra upet
   uv run --project /path/to/AtomDefectKit --extra upet atomdefectkit --model upet

Without a checkout
------------------

Install straight from GitHub into a fresh virtual environment, swapping the
extra for the backend you need:

.. code-block:: bash

   uv venv --python 3.11
   source .venv/bin/activate
   uv pip install "atomdefectkit[mace] @ git+https://github.com/leiapple/AtomDefectKit.git@main"
   atomdefectkit --help

Once AtomDefectKit is on PyPI, ``pip install "atomdefectkit[mace]"`` will do
the same. The packaged DFT reference data ship with the package, so
``scripts/compare_with_dft.py`` works from any install.

Backend notes
-------------

``pace``
   Installed from the upstream ``ICAMS/python-ace`` repository, not the
   unrelated ``pyace`` package on PyPI. Python 3.11 only. Pass the potential
   with ``--model-params '{"potential_file": "/path/to/potential.yaml"}'``.

``grace``
   Foundation models are downloaded on first use; see :doc:`b2-benchmark` for
   downloading them.

``nep``
   NEP potentials from GPUMD through calorine's ``CPUNEP`` calculator (CPU
   only; ``--device`` is ignored). calorine ships as a source distribution, so
   the install compiles a small C++ extension and needs a C++ compiler. The
   NEP89 foundation model is downloaded from the GPUMD repository on first use
   into ``~/.cache/atomdefectkit/nep`` (or ``$ATOMDEFECTKIT_CACHE/nep``) and
   checked against a SHA-256 checksum. On compute nodes without internet,
   download it on a login node first, for example with
   ``python -c "from atomdefectkit.models.nep import pretrained_nep_path; print(pretrained_nep_path())"``,
   or pass a local file with ``--model-params '{"model_path": "/path/to/nep89_20250409.txt"}'``.

``dpa``
   DPA models through DeePMD-kit 3.2.1 or later (PyTorch backend). Pretrained
   models are downloaded on first use into ``~/.cache/atomdefectkit/dpa`` (or
   ``$ATOMDEFECTKIT_CACHE/dpa``) and checked against a SHA-256 checksum. On
   compute nodes without internet, download the model on a login node first with
   ``python -c "from atomdefectkit.models.dpa import pretrained_dpa_path; print(pretrained_dpa_path())"``,
   or pass a local file with ``--model-params '{"model_path": "/path/to/model.pt"}'``.
   The DPA4-OMat24 weights have a CC-BY-NC-4.0 (non-commercial) license;
   DPA-4.1C-Air-OAM is CC-BY-4.0.

HPC
---

Put the environment, caches and outputs on scratch storage. On Snellius,
for example:

.. code-block:: bash

   mkdir -p /scratch-shared/$USER/atomdefectkit-upet
   cd /scratch-shared/$USER/atomdefectkit-upet
   export UV_CACHE_DIR=/scratch-shared/$USER/uv-cache
   export HF_HOME=/scratch-shared/$USER/huggingface
   export TORCH_HOME=/scratch-shared/$USER/torch
   export MPLCONFIGDIR=/scratch-shared/$USER/matplotlib
   export UV_LINK_MODE=copy
   uv venv --python 3.11
   source .venv/bin/activate
   uv pip install "atomdefectkit[upet] @ git+https://github.com/leiapple/AtomDefectKit.git@main"

Download foundation models on a node with network access before submitting
jobs, and check that the compute nodes can read the cache.

``scripts/slurm_run_benchmark.sh`` is a SLURM template. ``MODEL`` and
``ELEMENTS`` select the run; set ``PROJECT_DIR`` when submitting from
outside the checkout. Adjust the partition and account for your allocation.

.. code-block:: bash

   sbatch --export=ALL,MODEL=upet scripts/slurm_run_benchmark.sh
   sbatch --export=ALL,MODEL=mace,ELEMENTS=V scripts/slurm_run_benchmark.sh

Development
-----------

.. code-block:: bash

   uv sync --group dev
   uv run pytest                    # everything, a few minutes
   uv run pytest -m "not eam"       # skip the slower EAM tests
   uv run ruff check .
   uv run --with sphinx --with sphinx-rtd-theme sphinx-build -b html docs docs/_build/html

Release checklist
^^^^^^^^^^^^^^^^^

.. code-block:: bash

   uv lock --check
   uv run --group dev pytest
   uv build --no-sources

Publish from a clean tagged commit, preferably with PyPI Trusted Publishing
through GitHub Actions (``uv publish`` for a manual upload).
