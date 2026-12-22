# AtomDefectKit

![AtomDefectKit logo](assets/atomdefectkit_logo_primary.png)

Atomistic defect calculations with machine-learned interatomic potentials
(MLIPs) or any ASE calculator: bulk and elastic properties, point defects,
surfaces, stacking faults and gamma surfaces, traction-separation curves, and
dislocations, for BCC metals and ordered B2 compounds.

Documentation: [atomdefectkit.readthedocs.io](https://atomdefectkit.readthedocs.io/)

## Install

One MLIP backend per environment (the extras are `7net`, `chgnet`,
`dpa`, `fairchem`, `grace`, `mace`, `mattersim`, `nep`, `nequip`, `nequix`, `pace`, `upet`):

```bash
git clone https://github.com/leiapple/AtomDefectKit.git
cd AtomDefectKit
uv sync --python 3.11 --extra mace
```

## Run

BCC benchmark (V, Nb, Ta, Mo, W), compared with packaged DFT data:

```bash
uv run --extra mace atomdefectkit --model mace --material W
uv run --extra mace python scripts/compare_with_dft.py Test_W_mace
```

B2 benchmark (NiAl, CoTi, FeAl): elastic constants, APB energy, (110) gamma
surface and paths, and Peierls barriers, following La Rosa et al. (2025):

```bash
uv sync --python 3.11 --extra grace
uv run --extra grace python scripts/run_b2_foundation.py --material NiAl,CoTi,FeAl \
    --model grace --model-param model_name=GRACE-2L-OMAT --device cuda
```

Step-by-step instructions: [B2 benchmark from a fresh installation](docs/b2-benchmark.rst).

From Python, with any ASE calculator:

```python
import atomdefectkit
from atomdefectkit import run_benchmark

calc = atomdefectkit.load_model("mace", {"model_task": "omat_pbe"}, device="cuda")
run_benchmark(calc, "W", working_dir="Test_W_mace", label="MACE")
```

## Development

```bash
uv sync --group dev
uv run pytest
```

## References

- B2 methods and reference data: L. La Rosa et al., *Acta Materialia* 301, 121561 (2025).
- W EAM (`tests/data/w_eam4.fs`): M.-C. Marinica et al., *J. Phys.: Condens. Matter* 25, 395502 (2013).
- NiAl EAM (`tests/data/NiAl_Mishin2009.eam.alloy`): G. P. Purja Pun and Y. Mishin, *Phil. Mag.* 89, 3245 (2009).
