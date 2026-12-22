r"""Command-line benchmark driver, installed as the ``atomdefectkit`` command.

Runs the defect benchmark for one model and one or more materials.

Materials are registered ids (see ``atomdefectkit.available_materials()``): the
BCC metals V, Nb, Ta, Mo, W and the B2 compounds NiAl, CoTi, FeAl. Anything else
needs ``--initial-a0`` and, if it is not BCC, ``--structure``; its species are
read from the formula in order (``CuZn`` in B2: Cu on the corners, Zn at the centre).

Examples::

    uv run --extra mace atomdefectkit --model mace --material Nb
    uv run --extra grace atomdefectkit --model grace --material V,Nb,Ta,Mo,W
    uv run --extra grace atomdefectkit --model grace --material NiAl,CoTi,FeAl
    uv run --extra grace atomdefectkit --model grace --material CuZn --structure b2 --initial-a0 2.95
    uv run --extra pace atomdefectkit --model pace \
        --model-params '{"potential_file": "Nb/output_potential.yaml"}' --label ACE2025 \
        --material Nb --steps basic,screw
    uv run --extra mace atomdefectkit --model mace --material W \
        --step-options '{"stacking_fault": {"n_points": {"110": 30}}}'

``python scripts/run_benchmark.py`` runs the same command from a checkout.
Outputs model results only; compare with DFT afterwards with
``scripts/compare_with_dft.py <output directory>``.
"""

from __future__ import annotations

import argparse
import json
import logging

from atomdefectkit import BasicProperties, available_materials
from atomdefectkit.benchmarks import run_benchmark
from atomdefectkit.materials import available_prototypes, resolve_material
from atomdefectkit.steps import available_steps, merged_step_options, resolve_steps

#: Parameters, device and label used for each backend in the published benchmarks.
MODEL_PRESETS = {
    "mace": {
        "params": {"model_task": "omat_pbe", "default_dtype": "float64"},
        "label": "MACE-OMAT",
    },
    "fairchem": {
        "params": {"model_size": "s", "model_version": "1p2", "model_task": "omat"},
        "label": "FairChem-OMAT",
    },
    "grace": {
        "params": {"model_size": "small", "num_layers": 1, "model_task": "OMAT"},
        "device": "cpu",
        "label": "GRACE-OAM",
    },
    "7net": {
        "params": {"model_name": "7net-omni", "model_task": "omat24"},
        "label": "7net-omni",
    },
    "upet": {
        "params": {"model_task": "omat", "model_size": "s", "model_version": "latest"},
        "label": "UPET-OMAT-S",
    },
    "nep": {
        "params": {"model_name": "nep89"},
        "device": "cpu",
        "label": "NEP89",
    },
    "dpa": {
        "params": {"model_name": "DPA4-Neo-OMat24-v20260805"},
        "label": "DPA4-Neo-OMAT",
    },
    "pace": {
        "params": {},
        "label": "ACE",
        "step_options": {
            "stacking_fault": {"n_points": {"110": 50, "112": 50}},
            "traction_separation": {"cell_optimizer": "SciPyFminCG"},
        },
    },
}


def parse_args(argv=None):
    """Parse the command-line arguments of :func:`main`."""
    parser = argparse.ArgumentParser(prog="atomdefectkit", description="Run the defect benchmark for one model.")
    parser.add_argument("--model", required=True, help="Registered model backend, e.g. mace, grace, pace.")
    parser.add_argument(
        "--model-params",
        default=None,
        help="JSON object merged over the preset parameters, e.g. '{\"model_task\": \"omat\"}'.",
    )
    parser.add_argument("--device", default=None, help="cuda, cuda:<index> or cpu. Defaults to the preset or cuda.")
    parser.add_argument("--label", default=None, help="Model label for plots. Defaults to the preset label.")
    parser.add_argument(
        "--material",
        "--element",
        dest="material",
        default="Nb",
        help=f"Material id or comma-separated list. Registered: {','.join(available_materials())}.",
    )
    parser.add_argument(
        "--structure",
        default=None,
        type=str.lower,
        choices=available_prototypes(),
        help="Crystal structure of unregistered materials (default bcc); checked against registered ones.",
    )
    parser.add_argument(
        "--initial-a0",
        type=float,
        default=None,
        help="Initial lattice-parameter guess in Angstrom (single material only).",
    )
    parser.add_argument(
        "--steps",
        default=",".join(available_steps()),
        help=f"Comma-separated subset of: {','.join(available_steps())}.",
    )
    parser.add_argument(
        "--step-options",
        default=None,
        help="JSON object of per-step options merged over the preset, "
        "e.g. '{\"stacking_fault\": {\"fmax\": 0.01}}'.",
    )
    parser.add_argument("--no-plots", action="store_true", help="Do not write figures.")
    parser.add_argument(
        "--output-dir",
        "--working-dir",
        dest="output_dir",
        default=None,
        help="Output directory. Defaults to Test_<material>_<model>.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Run the benchmark; see ``atomdefectkit --help``."""
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    args = parse_args(argv)
    model = args.model.lower()
    preset = MODEL_PRESETS.get(model, {})
    params = {**preset.get("params", {}), **json.loads(args.model_params or "{}")}
    device = args.device or preset.get("device", "cuda")
    label = args.label or preset.get("label", model)
    elements = [element.strip() for element in args.material.split(",") if element.strip()]
    steps = [step.strip() for step in args.steps.split(",") if step.strip()]
    step_options = {name: dict(values) for name, values in preset.get("step_options", {}).items()}
    for name, values in json.loads(args.step_options or "{}").items():
        step_options.setdefault(name, {}).update(values)
    if args.initial_a0 is not None and len(elements) > 1:
        raise SystemExit("--initial-a0 can only be used with a single material.")
    if args.output_dir is not None and len(elements) > 1:
        raise SystemExit("--output-dir can only be used with a single material.")
    try:
        materials = [resolve_material(element, args.initial_a0, structure=args.structure) for element in elements]
        # Check steps and options before loading the model.
        merged_step_options(resolve_steps(steps), step_options)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    calculator = None
    for material in materials:
        workflow = BasicProperties(
            model_name=None if calculator else model,
            model_parameters=params,
            device=device,
            calculator=calculator,
            working_dir=args.output_dir or f"Test_{material.id}_{model}",
        )
        calculator = workflow.calculator  # Load the model once and reuse it.
        run_benchmark(
            workflow,
            material,
            label=label,
            steps=steps,
            step_options=step_options,
            plot=not args.no_plots,
        )

