Installation and environments
=============================

This is the one place for installing AtomDefectKit. The other pages assume
an environment set up as described here.

Python versions
---------------

The core package is tested on Python 3.11, 3.12 and 3.13. Use 3.11 when in
doubt: the ``pace`` and ``eqv3`` backends support only 3.11.

.. code-block:: bash

   curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is not installed
   uv python install 3.11

One backend per environment
---------------------------

AtomDefectKit supports several MLIP backends, which often need incompatible
versions of NumPy, PyTorch, TensorFlow, JAX or CUDA helper packages. The
extras are therefore mutually exclusive: install one backend per
environment. The extras are

``7net``, ``chgnet``, ``eqv3``, ``fairchem``, ``grace``, ``mace``,
``mattersim``, ``nequip``, ``nequix``, ``pace``, ``upet``.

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
   Foundation models are downloaded on first use; see :doc:`b2-grace` for
   choosing and caching them.

``eqv3``
   The ``eqv3`` extra is aligned with the upstream Equiformer v3 environment
   described by Atomic Architects and should currently be treated as Python 3.11
   only, with
   ``torch==2.7.1``, ``torchvision==0.22.1``, ``torchaudio==2.7.1``,
   ``ase==3.25.0``, ``e3nn==0.5.6``, ``lmdb==1.7.3``, ``numba==0.61.2``,
   ``numpy==2.2.6``, ``orjson==3.11.1``, ``pandas==2.3.1``,
   ``pymatgen==2025.6.14``, ``pyyaml==6.0.2``, ``scipy==1.16.1``,
   ``submitit==1.5.3``, ``tensorboard==2.20.0``, ``timm==0.4.12``,
   ``torch-geometric``, ``tqdm==4.67.1``, ``wandb==0.21.0``, and the
   ``fairchem-core`` package from the Atomic Architects ``equiformer_v3``
   repository. This extra is packaged in this project for Linux only.

   For the closest match to the upstream EqV3 environment, install the
   supplemental pinned requirements after syncing the extra:

   .. code-block:: bash

      uv sync --extra eqv3
      uv pip install -r requirements/eqv3.txt

   The lower-level PyG companion wheels such as ``pyg_lib``,
   ``torch-scatter``, ``torch-sparse``, ``torch-cluster``, and
   ``torch-spline-conv`` should still be installed with the upstream wheel-index
   commands when required by your platform. If you are installing on a CUDA
   system, prefer the exact PyTorch and PyG wheel commands recommended by the
   upstream EqV3 environment guide so the binaries match your CUDA runtime:

   .. code-block:: bash

      uv pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
      uv pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
      uv pip install torch_geometric
      uv pip install "atomdefectkit[eqv3] @ git+https://github.com/leiapple/AtomDefectKit.git@main"
      uv pip install -r requirements/eqv3.txt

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
