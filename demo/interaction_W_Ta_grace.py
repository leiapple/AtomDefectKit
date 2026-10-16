"""Interaction-energy map of substitutional Ta around a screw dislocation in W.

Uses the GRACE-2L-OMAT foundation model, or a locally trained GRACE model
when ``GRACE_MODEL_PATH`` points to its folder. Every <111> column within ``R_CUT``
of the core is calculated once per symmetry-equivalent set (3-fold core axis),
with one Ta per cell next to the positive core of the dipole and the same
substitution in the perfect cell as reference.

Run from the repository root::

    uv run --extra grace python demo/interaction_W_Ta_grace.py
    GRACE_MODEL_PATH=/path/to/GRACE-2L/1/final_model uv run --extra grace python demo/interaction_W_Ta_grace.py

Outputs in ``W_Ta_grace2l/interaction/``:

* ``W_Ta_substitutional_map.csv``: one row per site (dx, dy, r, multiplicity,
  E_int and the four energies)
* ``W_Ta_substitutional_map.png``: E_int in the plane normal to the line and
  versus distance to the core
* ``interaction_results.csv``: every calculation so far; rerunning the script
  skips sites that are already done
"""

import os

from atomdefectkit import SoluteDislocationInteraction, load_model
from atomdefectkit.interaction import plot_interaction_map

MODEL = {"model_name": "GRACE-2L-OMAT"}
DEVICE = os.environ.get("DEVICE", "cpu")  # "cuda" on a GPU node
R_CUT = 8.0               # Angstrom, in-plane distance from the core
SIZEMULTS = (7, 5.5)      # in-plane dipole size; cores are ~27 A apart in W
LINE_REPEAT = 4           # cell thickness along the line, in b (Ta-Ta spacing 4b)

if os.environ.get("GRACE_MODEL_PATH"):
    from tensorpotential.calculator import TPCalculator

    calculator = TPCalculator(os.environ["GRACE_MODEL_PATH"])
else:
    calculator = load_model("grace", MODEL, device=DEVICE)
workflow = SoluteDislocationInteraction(
    "W",
    calculator=calculator,
    initial_lattice_constant=3.185,
    sizemults=SIZEMULTS,
    line_repeat=LINE_REPEAT,
    fmax=0.01,
    optimizer="BFGS",
    working_dir=os.environ.get("WORKING_DIR", "W_Ta_grace2l"),
)

print(f"a0 = {workflow.lattice_constant:.4f} A")
cij = workflow.elastic_constants
print(f"C11, C12, C44 = {cij[0, 0]:.0f}, {cij[0, 1]:.0f}, {cij[3, 3]:.0f} GPa")

sites = workflow.substitutional_sites(R_CUT)
print(f"{len(sites)} symmetry-distinct sites within {R_CUT} A ({sites.multiplicity.sum()} columns)")

frame = workflow.substitutional_map("Ta", r_cut=R_CUT)
plot_interaction_map(frame, workflow.path("W_Ta_substitutional_map.png"),
                     title="Ta–screw interaction in W (GRACE-2L-OMAT)")

print(frame[["r_A", "theta_deg", "multiplicity", "E_int_eV_per_solute", "converged"]]
      .to_string(index=False, float_format="{:.4f}".format))
