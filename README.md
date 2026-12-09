## AtomDefectKit

![AtomDefectKit logo](assets/atomdefectkit_logo_primary.png)

`AtomDefectKit` is a Python package for atomistic defect simulations and analysis. It covers BCC metals (V, Nb, Ta, Mo, W) and ordered B2 compounds (NiAl, CoTi, FeAl), with screw and edge dislocations and related defect physics. Crystal structures are described by a materials layer, so more structures can be added without changing the workflows.

Current components:

- bulk, point-defect, surface and phonon calculations with any registered MLIP backend
- model loading through a registry-based `models/` package
- screw-dislocation dipoles and DD maps
- edge and screw dislocation monopoles, optionally split into partials, with core energies (B2 a[001] and a[-111] on (110), after La Rosa et al. 2025)
- B2 gamma lines and Peierls barriers
- a benchmark step registry and a command-line driver, plus DFT comparison
- NEB-based Peierls barrier workflow
- PACE training-log analysis and benchmark plotting
- stacking-fault and traction-separation curve containers

### Package layout

```text
src/atomdefectkit/
  basic_properties.py     # BasicProperties: one calculator + output dir over the modules below
  bulk.py                 # EOS fit, lattice constant, elastic constants
  point_defects.py        # vacancy and interstitial formation energies
  surfaces.py             # surface energies
  phonons.py              # phonon band structure
  results.py              # result objects returned by the calculations (to_dict/to_csv)
  plotting.py             # model-only figures; each takes one dataset or {label: dataset}
  stacking_fault.py       # generalized stacking-fault curves
  traction_separation.py  # traction-separation curves, incl. H coverage
  screw.py                # screw-dislocation dipoles and DD maps
  dislocation.py          # single edge/screw dislocations (monopoles), optional partial split
  neb.py                  # Peierls barrier NEB and core trajectory
  b2.py                   # ordered B2 (CsCl) compounds: gamma lines, Peierls barriers
  steps.py                # benchmark step registry: register_step()
  benchmarks.py           # built-in steps and run_benchmark()
  materials/              # crystal prototypes (bcc, b2) and the material registry
  model_loader.py         # load_model(): build a calculator from a backend
  models/                 # one registered loader per MLIP backend
  data/<material>/        # packaged DFT reference data + manifest.json; reference_file()
  units.py                # named unit conversions
  utils/                  # optimizers/relax, paths, plotting, slabs, progress
scripts/
  run_benchmark.py        # command-line benchmark driver for any backend
  compare_with_dft.py     # post-processing: overlay a benchmark run on DFT data
  run_b2_dislocations.py  # La Rosa 2025 B2 edge/screw monopoles with an EAM potential
  slurm_run_model_test.sh # SLURM template
```

### Materials and crystal structures

Workflows do not hard-code the crystal structure. Everything structure-specific
(how to build the cell, interstitial sites, surfaces, slip systems, phonon path,
screw-dislocation geometry, dislocation monopole geometries) lives in a `CrystalPrototype` in
`src/atomdefectkit/materials/`, and a `Material` combines a prototype with its
species and a starting lattice constant. V, Nb, Ta, Mo and W are registered BCC
materials; `B2` is a second prototype for ordered AB compounds, with NiAl, CoTi
and FeAl registered. Other compounds work from the command line with
`--structure b2 --initial-a0 ...`, e.g. `--element CuZn` (species in formula
order: Cu on the cube corners, Zn at the body centre).

Add a material in an existing structure with one call:

```python
from atomdefectkit import BasicProperties, Material, register_material
from atomdefectkit.benchmarks import run_benchmark
from atomdefectkit.materials import BCC

register_material(Material("Cr", ("Cr",), BCC, initial_a0=2.88))
run_benchmark(BasicProperties(model_name="mace"), "Cr", steps=["basic", "stacking_fault"])
```

Add a new crystal structure by defining a `CrystalPrototype` (see
`materials/bcc.py`); benchmark steps the prototype does not define are skipped.
No workflow code needs to change.

### Benchmark outputs and DFT comparison

`run_benchmark` writes model results only. File names and columns match the
packaged DFT data, so the comparison is a separate post-processing step:

```text
<working_dir>/
  results.json                   summary of every step that ran
  basic_properties.json          same schema as data/<material>/basic_properties.json
  phonon_bands.json
  stacking_fault_110.csv         reaction_coordinate,energy_J_per_m2
  traction_separation_100.csv    separation,traction (A, GPa)
  peierls_barrier.csv            reaction_coordinate,energy_meV_per_dislocation
  core_trajectory.csv
  figures/                       model-only figures
  logs/ stacking_fault/ traction_separation/ screw_disloc/   logs and trajectories
```

```bash
python scripts/compare_with_dft.py Test_W_mace                 # packaged DFT data for W
python scripts/compare_with_dft.py Test_W_mace Test_W_grace    # overlay two models
python scripts/compare_with_dft.py Test_W_mace --reference-dir my_dft/W
```

It writes overlay figures and `differences.csv` to `<run>/comparison/`. It is a
short script built on `atomdefectkit.plotting`; copy and adapt it.

Steps are registered functions, so a new property is one function:

```python
from atomdefectkit import BasicProperties, register_step, run_benchmark

@register_step("volume_per_atom", requires=("basic",))
def volume_per_atom(ctx):
    atoms = ctx.results["basic"]["atoms"]
    return {"value": atoms.get_volume() / len(atoms)}

workflow = BasicProperties(model_name="mace", working_dir="Test_W_mace")
run_benchmark(workflow, "W", steps=["volume_per_atom"],
              step_options={"stacking_fault": {"num_steps": {"110": 30}}})
```

### Model registration note

The registry-based model-loading pattern used in `src/atomdefectkit/models/`
and `atomdefectkit.load_model()` follows the same general idea used in
[MoltenSaltCalc](https://github.com/leiapple/MoltenSaltCalc/tree/main), where
individual model modules register themselves and are then exposed through a
shared loader interface.

### PACE calculator note

The atomistic PACE calculator used for BCC potentials is available through the optional `pace` dependency group. It is installed from the upstream `ICAMS/python-ace` repository instead of the unrelated package that is published on PyPI as `pyace`.

### Managing model environments with uv

This project uses `uv` for Python and dependency management. The package is tested on Python 3.11, 3.12, and 3.13. If the system Python is not suitable, let `uv` install and pin Python:

```bash
uv python install 3.11
uv python pin 3.11
```

The core package and most model backends are tested on Python 3.11-3.13. The
optional `pace` extra currently depends on `pyace`, which should be treated as
Python 3.11 only until its upstream packaging catches up.

Install the base environment with:

```bash
uv sync
```

Once the package is published to PyPI, the equivalent base install will be:

```bash
pip install atomdefectkit
```

Each MLIP backend is exposed as an optional dependency extra. These extras are intentionally marked as mutually exclusive because the upstream model stacks often require incompatible versions of NumPy, PyTorch, TensorFlow, JAX, or CUDA helper packages. Sync one model backend at a time:

```bash
uv sync --extra fairchem
uv run --extra fairchem python scripts/run_benchmark.py --model fairchem

uv sync --extra mace
uv run --extra mace python scripts/run_benchmark.py --model mace

uv sync --extra 7net
uv run --extra 7net python scripts/run_benchmark.py --model 7net

uv sync --extra upet
uv run --extra upet python scripts/run_benchmark.py --model upet

uv sync --extra grace
uv run --extra grace python scripts/run_benchmark.py --model grace

uv sync --extra eqv3
uv run --extra eqv3 python scripts/run_test_eqv3_adsorption.py --model-name eqV3-omat24-gradient
```

Once published to PyPI, install one backend extra in a fresh environment:

```bash
pip install "atomdefectkit[fairchem]"
pip install "atomdefectkit[mace]"
pip install "atomdefectkit[upet]"
```

For PACE-backed workflows, sync the PACE extra:

```bash
uv sync --extra pace
uv run --extra pace python scripts/run_benchmark.py --model pace --model-params '{"potential_file": "/path/to/potential.yaml"}'
```

If you run `uv` from outside the repository, `--extra` has no effect unless you point `uv` at this project. Use `--project` with the path to the cloned repository:

```bash
uv sync --project /path/to/AtomDefectKit --extra upet
uv run --project /path/to/AtomDefectKit --extra upet python /path/to/AtomDefectKit/scripts/run_benchmark.py --model upet
uv run --project /path/to/AtomDefectKit --extra upet python /path/to/AtomDefectKit/scripts/run_benchmark.py --model upet --element V,Nb,Ta,Mo,W
```

If you do not want to run inside the repository checkout, create a clean working
directory elsewhere and install directly from GitHub into a dedicated virtual
environment. This is a good fit for HPC scratch space such as
`/scratch-shared/$USER`:

```bash
mkdir -p /scratch-shared/$USER/atomdefectkit-upet
cd /scratch-shared/$USER/atomdefectkit-upet

uv python install 3.11
uv venv --python 3.11
source .venv/bin/activate

export UV_CACHE_DIR=/scratch-shared/$USER/uv-cache
export HF_HOME=/scratch-shared/$USER/huggingface
export TORCH_HOME=/scratch-shared/$USER/torch
export MPLCONFIGDIR=/scratch-shared/$USER/matplotlib

uv pip install "atomdefectkit[upet] @ git+https://github.com/leiapple/AtomDefectKit.git@main"
```

Use the same pattern for other backends by swapping the extra:

```bash
uv pip install "atomdefectkit[mace] @ git+https://github.com/leiapple/AtomDefectKit.git@main"
uv pip install "atomdefectkit[7net] @ git+https://github.com/leiapple/AtomDefectKit.git@main"
uv pip install "atomdefectkit[fairchem] @ git+https://github.com/leiapple/AtomDefectKit.git@main"
uv pip install "atomdefectkit[grace] @ git+https://github.com/leiapple/AtomDefectKit.git@main"
uv pip install "atomdefectkit[eqv3] @ git+https://github.com/leiapple/AtomDefectKit.git@main"
```

The `pace` backend should stay on Python 3.11:

```bash
uv pip install "atomdefectkit[pace] @ git+https://github.com/leiapple/AtomDefectKit.git@main"
```

The `eqv3` extra is aligned with the upstream Equiformer v3 environment guide
from Atomic Architects and should currently be treated as Python 3.11 only,
with
`torch==2.7.1`, `torchvision==0.22.1`, `torchaudio==2.7.1`,
`ase==3.25.0`, `e3nn==0.5.6`, `lmdb==1.7.3`, `numba==0.61.2`,
`numpy==2.2.6`, `orjson==3.11.1`, `pandas==2.3.1`,
`pymatgen==2025.6.14`, `pyyaml==6.0.2`, `scipy==1.16.1`,
`submitit==1.5.3`, `tensorboard==2.20.0`, `timm==0.4.12`,
`torch-geometric`, `tqdm==4.67.1`, `wandb==0.21.0`, and the
`fairchem-core` package from the Atomic Architects `equiformer_v3`
repository. It is packaged in this project for Linux only.

For the closest match to the upstream EqV3 evaluation environment, install the
supplemental pinned requirements in this repository after syncing the extra:

```bash
uv sync --extra eqv3
uv pip install -r requirements/eqv3.txt
```

The lower-level PyG companion wheels such as `pyg_lib`, `torch-scatter`,
`torch-sparse`, `torch-cluster`, and `torch-spline-conv` still need the
upstream wheel-index installation commands when your platform requires them.
On CUDA systems, use the matching PyTorch and PyG wheel commands recommended by
the upstream EqV3 project when your cluster requires a specific CUDA build:

```bash
uv pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
uv pip install torch_geometric
uv pip install "atomdefectkit[eqv3] @ git+https://github.com/leiapple/AtomDefectKit.git@main"
uv pip install -r requirements/eqv3.txt
```

If you want to install EqV3 directly from GitHub on HPC, this is the intended order:

```bash
uv pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
uv pip install torch_geometric
uv pip install "atomdefectkit[eqv3] @ git+https://github.com/leiapple/AtomDefectKit.git@main"
uv pip install -r requirements/eqv3.txt
```

If you want to keep separate persistent virtual environments for different models, set `UV_PROJECT_ENVIRONMENT` per backend:

```bash
UV_PROJECT_ENVIRONMENT=.venv-fairchem uv sync --extra fairchem
UV_PROJECT_ENVIRONMENT=.venv-fairchem uv run --extra fairchem python scripts/run_benchmark.py --model fairchem

UV_PROJECT_ENVIRONMENT=.venv-mace uv sync --extra mace
UV_PROJECT_ENVIRONMENT=.venv-mace uv run --extra mace python scripts/run_benchmark.py --model mace
```

On HPC systems, it is usually helpful to put caches on scratch storage:

```bash
export UV_CACHE_DIR=$SCRATCH/uv-cache
export HF_HOME=$SCRATCH/huggingface
export TORCH_HOME=$SCRATCH/torch
export MPLCONFIGDIR=$SCRATCH/matplotlib
```

The repository includes a SLURM template for model test workflows:

```bash
# Five-element UPET run: V, Nb, Ta, Mo, W
sbatch --export=ALL,MODEL=upet scripts/slurm_run_model_test.sh

# Single-element MACE run
sbatch --export=ALL,MODEL=mace,ELEMENTS=V scripts/slurm_run_model_test.sh
```

Set `PROJECT_DIR=/path/to/AtomDefectKit` in `--export` if you submit the job
from outside the repository.

All backends share one driver, `scripts/run_benchmark.py`, which calls
`atomdefectkit.benchmarks.run_benchmark`. Pass a comma-separated
`--element` (or `--material`) list to loop over several registered materials,
`--steps` to run a subset of
`basic,phonon,stacking_fault,traction_separation,screw`, and `--model-params`
to override the per-model preset:

```bash
uv run --extra pace python scripts/run_benchmark.py --model pace \
  --model-params '{"potential_file": "/path/to/output_potential.yaml"}' \
  --label ACE2025 --element Nb --steps basic,screw
```

Load a model calculator:

```python
import atomdefectkit
from atomdefectkit import BasicProperties

calc = atomdefectkit.load_model(
    "pace",
    {"potential_file": "/path/to/potential.yaml"},
)
workflow = BasicProperties(calculator=calc)
```

Available bundled model loaders currently include:

- `7net`
- `chgnet`
- `fairchem`
- `grace`
- `mace`
- `mattersim`
- `nequip`
- `nequix`
- `eqv3`
- `pace`
- `upet`

Inspect available loaders programmatically:

```python
import atomdefectkit

print(atomdefectkit.available_models())
print(atomdefectkit.available_model_metadata())
```

If you want to add a new backend, the easiest path is to follow the existing
per-model modules in `src/atomdefectkit/models/` and keep the same
registry-based pattern.

The package bundles DFT reference data, one folder per material under
`src/atomdefectkit/data/`, used by `scripts/compare_with_dft.py`. Each folder's
`manifest.json` lists its files with their columns and units; look files up with
`atomdefectkit.data.reference_file(material, kind, label)`. To add reference
data for a new material, add a folder with the data files and a manifest (copy
one of the existing folders).

### Documentation

The repository now includes a basic Read the Docs setup based on the v2
configuration file format:

- Documentation website: [atomdefectkit.readthedocs.io](https://atomdefectkit.readthedocs.io/)
- `.readthedocs.yaml`
- `docs/conf.py`
- `docs/index.rst`
- `docs/getting-started.rst`
- `docs/api.rst`

To build the documentation locally:

```bash
uv run --with sphinx --with sphinx-rtd-theme sphinx-build -b html docs docs/_build/html
```

### Release checklist

Before publishing to PyPI, run the lightweight checks:

```bash
uv lock --check
uv run --group dev pytest
uv build --no-sources
```

Publish releases from a clean tagged commit. PyPI Trusted Publishing through GitHub Actions is preferred; for a manual upload with uv, use:

```bash
uv publish
```

### Notes

This first migration pass keeps the code close to the existing source projects so functionality is preserved while the package structure becomes cleaner. A follow-up cleanup pass should standardize APIs, add tests, and separate reusable library code from workflow scripts more sharply.
