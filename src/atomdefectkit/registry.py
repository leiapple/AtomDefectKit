"""Registry for storing and retrieving uMLIP models."""

from collections.abc import Callable

MODEL_REGISTRY = {}
MODEL_METADATA = {}


def register_model(name: str, metadata: dict | None = None) -> Callable:
    """Loads a uMLIP model and registers it with the simulator.

    Args:
        name (str): Name of the model to register.
        metadata (dict | None, optional): Metadata for the model. Defaults to None.

    Registering an existing name replaces the earlier loader and metadata, so a
    user module can override a built-in model.

    Returns:
        Callable: Decorator that stores the loader and returns it unchanged.
    """
    name = name.lower()
    metadata = metadata or {}

    def decorator(fn):
        MODEL_REGISTRY[name] = fn
        MODEL_METADATA[name] = metadata

        return fn

    return decorator
