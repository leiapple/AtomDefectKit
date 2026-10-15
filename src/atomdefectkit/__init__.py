import importlib

from atomdefectkit.alloy_properties import AlloyProperties
from atomdefectkit.basic_properties import BasicProperties
from atomdefectkit.b2 import (
    B2Crystal,
    B2PeierlsBarrier,
    B2SlipSystem,
    B2Workflow,
    estimate_sinusoidal_peierls_stress,
)
from atomdefectkit.fracture import FractureSimulation, RiceCriterionResult
from atomdefectkit.model_discovery import discover_models
from atomdefectkit.registry import MODEL_METADATA, MODEL_REGISTRY
from atomdefectkit.screw import insert_light_element_at_dislocation_core
from atomdefectkit.stacking_fault import (
    AlloyStackingFaultWorkflow,
    StackingFaultCurve,
    StackingFaultWorkflow,
)
from atomdefectkit.traction_separation import (
    TractionSeparationCurve,
    TractionSeparationWorkflow,
)

__all__ = [
    "AlloyProperties",
    "AlloyStackingFaultWorkflow",
    "BasicProperties",
    "B2Crystal",
    "B2PeierlsBarrier",
    "B2SlipSystem",
    "B2Workflow",
    "FractureSimulation",
    "RiceCriterionResult",
    "StackingFaultCurve",
    "StackingFaultWorkflow",
    "TractionSeparationCurve",
    "TractionSeparationWorkflow",
    "available_model_metadata",
    "available_models",
    "load_model",
    "estimate_sinusoidal_peierls_stress",
    "insert_light_element_at_dislocation_core",
]


def _import_model(model_name: str) -> None:
    importlib.import_module(f"atomdefectkit.models.{model_name.lower()}")


def available_models() -> list[str]:
    """Return the names of model loaders bundled with AtomDefectKit."""
    return discover_models()


def available_model_metadata() -> dict:
    """Return metadata for bundled model loaders that can be imported."""
    for model_name in available_models():
        try:
            _import_model(model_name)
        except ImportError:
            continue
    return dict(MODEL_METADATA)


def load_model(model_name: str, model_parameters: dict | None = None, device: str = "cuda"):
    """Build an ASE-compatible calculator from a registered model loader."""
    model_name = model_name.lower()
    _import_model(model_name)
    return MODEL_REGISTRY[model_name](dict(model_parameters or {}), device=device)


def main() -> None:
    print("Hello from atomdefectkit!")
