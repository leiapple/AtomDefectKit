"""Atomistic defect workflows and model-loader utilities."""

from atomdefectkit.b2 import (
    B2Crystal,
    B2PeierlsBarrier,
    B2Workflow,
    estimate_sinusoidal_peierls_stress,
)
from atomdefectkit.basic_properties import BasicProperties
from atomdefectkit.benchmarks import run_benchmark
from atomdefectkit.interaction import SoluteDislocationInteraction
from atomdefectkit.materials import (
    CrystalPrototype,
    Material,
    available_materials,
    get_material,
    register_material,
)
from atomdefectkit.model_discovery import discover_models
from atomdefectkit.model_loader import import_model_module, load_model
from atomdefectkit.registry import MODEL_METADATA, MODEL_REGISTRY
from atomdefectkit.results import (
    ElasticResult,
    EOSResult,
    PeierlsBarrierResult,
    PhononResult,
    PointDefectResult,
    StackingFaultCurve,
    SurfaceEnergyResult,
    TractionSeparationCurve,
    TractionSeparationResult,
)
from atomdefectkit.stacking_fault import StackingFaultWorkflow
from atomdefectkit.steps import BenchmarkContext, available_steps, register_step
from atomdefectkit.traction_separation import TractionSeparationWorkflow

__all__ = [
    "MODEL_METADATA",
    "MODEL_REGISTRY",
    "B2Crystal",
    "B2PeierlsBarrier",
    "B2Workflow",
    "BasicProperties",
    "BenchmarkContext",
    "CrystalPrototype",
    "EOSResult",
    "ElasticResult",
    "Material",
    "PeierlsBarrierResult",
    "PhononResult",
    "PointDefectResult",
    "SoluteDislocationInteraction",
    "StackingFaultCurve",
    "StackingFaultWorkflow",
    "SurfaceEnergyResult",
    "TractionSeparationCurve",
    "TractionSeparationResult",
    "TractionSeparationWorkflow",
    "available_materials",
    "available_model_metadata",
    "available_models",
    "available_steps",
    "estimate_sinusoidal_peierls_stress",
    "get_material",
    "load_model",
    "register_material",
    "register_step",
    "run_benchmark",
]


def available_models() -> list[str]:
    """Return the names of model loaders bundled with AtomDefectKit."""
    return discover_models()


def available_model_metadata() -> dict:
    """Return metadata for bundled model loaders that can be imported."""
    for model_name in available_models():
        try:
            import_model_module(model_name)
        except ImportError:
            continue
    return dict(MODEL_METADATA)


def main(argv=None) -> None:
    """Command-line entry point; see :func:`atomdefectkit.cli.main`."""
    from atomdefectkit.cli import main as cli_main

    cli_main(argv)
