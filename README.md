# AtomDefectKit

![AtomDefectKit logo](assets/atomdefectkit_logo_primary.png)

AtomDefectKit is a Python package for atomistic simulations of crystal
defects with machine-learned interatomic potentials (MLIPs) or any other ASE
calculator. It computes the properties that control plasticity and fracture,
such as point-defect and surface energies, stacking faults,
traction-separation curves, and screw and edge dislocations. It compares them
with packaged DFT reference data.

Documentation: [atomdefectkit.readthedocs.io](https://atomdefectkit.readthedocs.io/)

## What it covers

| Calculation | BCC (V, Nb, Ta, Mo, W) | B2 (NiAl, CoTi, FeAl) |
| --- | --- | --- |
| EOS, lattice constant, elastic constants | yes | yes |
| Vacancy formation energy | yes | yes |
| Interstitial formation energies | yes | no |
| Surface energies | yes | yes |
| Phonon dispersion | yes | no |
| Generalized stacking-fault curves | {110}, {112} | La Rosa et al. (2025) gamma lines |
| Traction-separation curves, adsorbate coverage scans | yes | no |
| Screw-dislocation dipole, Peierls barrier (NEB), core trajectory | yes | from supplied endpoints |
| Edge and screw dislocation monopoles, core energies | no | yes |
| Packaged DFT reference data | yes | no |

Crystal structures are defined in a materials layer, so a new structure or
material needs no workflow changes. Calculations a structure does not define
are skipped.

## Install

Install one MLIP backend per environment, because the backends pin
incompatible dependencies. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install "atomdefectkit[mace] @ git+https://github.com/leiapple/AtomDefectKit.git@main"
```

The extras are `7net`, `chgnet`, `fairchem`, `grace`, `mace`,
`mattersim`, `nep` (NEP89), `nequip`, `nequix`, `pace` and `upet`. See
[Installation](https://atomdefectkit.readthedocs.io/en/latest/installation.html)
for repository checkouts, HPC and backend notes.

## Quick start

Run the benchmark from the command line:

```bash
atomdefectkit --model mace --material W
atomdefectkit --model upet --material V,Nb,Ta,Mo,W --steps basic,stacking_fault
atomdefectkit --model pace --model-params '{"potential_file": "potential.yaml"}' \
    --material Nb --steps basic,screw
```

Results go to `Test_<material>_<model>/`. Compare them with the packaged DFT
data:

```bash
python scripts/compare_with_dft.py Test_W_mace
```

Or from Python, with any ASE calculator:

```python
import atomdefectkit
from atomdefectkit import run_benchmark

calc = atomdefectkit.load_model("mace", {"model_task": "omat_pbe"}, device="cuda")
run_benchmark(calc, "W", working_dir="Test_W_mace", label="MACE")
```

The notebooks in `examples/notebooks/` run in seconds with the W EAM
potential in `tests/data/`.

## Documentation

- [Getting started](https://atomdefectkit.readthedocs.io/en/latest/getting-started.html)
- [Workflows](https://atomdefectkit.readthedocs.io/en/latest/workflows.html) and [B2 compounds](https://atomdefectkit.readthedocs.io/en/latest/b2.html)
- [Units and conventions](https://atomdefectkit.readthedocs.io/en/latest/conventions.html) and [output files](https://atomdefectkit.readthedocs.io/en/latest/outputs.html)
- [API reference](https://atomdefectkit.readthedocs.io/en/latest/api.html)
- [Changelog](CHANGELOG.md)

Build the documentation locally with

```bash
uv run --with sphinx --with sphinx-rtd-theme sphinx-build -b html docs docs/_build/html
```

## Development

```bash
uv sync --group dev
uv run pytest
uv run ruff check .
```

Model loaders register themselves from `src/atomdefectkit/models/`, following
the pattern of [MoltenSaltCalc](https://github.com/leiapple/MoltenSaltCalc).
To add a backend, copy one of the existing modules.

## References

- B2 dislocations and gamma lines: La Rosa et al., *Acta Materialia* 301,
  121561 (2025).
- W EAM potential used in tests and notebooks (`tests/data/w_eam4.fs`):
  M.-C. Marinica et al., *J. Phys.: Condens. Matter* 25, 395502 (2013).
- NiAl EAM potential (`tests/data/NiAl_Mishin2009.eam.alloy`):
  G. P. Purja Pun and Y. Mishin, *Phil. Mag.* 89, 3245 (2009).
