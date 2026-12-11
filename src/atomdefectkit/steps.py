"""Benchmark step registry.

A benchmark step is a function ``step(ctx) -> dict`` registered with
:func:`register_step`. It reads the material, calculator and earlier results
from a :class:`BenchmarkContext`, writes its output files, and returns a
JSON-serializable summary that :func:`~atomdefectkit.benchmarks.run_benchmark`
stores under the step's name in ``results.json``.

Register a new step::

    from atomdefectkit.steps import register_step

    @register_step("my_property", requires=("basic",), options={"n_points": 10})
    def my_property(ctx):
        atoms = ctx.results["basic"]["atoms"]
        ...
        return {"value": 1.0}

and run it with ``run_benchmark(..., steps=["my_property"])``. Its options can be
changed per run with ``step_options={"my_property": {"n_points": 20}}``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from atomdefectkit.utils.paths import working_path


@dataclass(frozen=True)
class Step:
    """A registered benchmark step.

    Args:
        name: Step name used in ``steps=`` and ``results.json``.
        function: ``function(ctx) -> dict | None``.
        requires: Steps that must run first; they are added automatically.
        options: Option names and default values; see :func:`step_options`.
        description: One-line description, taken from the docstring by default.
        renamed_options: Old option names mapped to their new names; old names
            are still accepted, with a ``DeprecationWarning``.
    """

    name: str
    function: Callable[[BenchmarkContext], dict | None]
    requires: tuple[str, ...] = ()
    options: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""
    renamed_options: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "requires", tuple(self.requires))
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))
        object.__setattr__(self, "renamed_options", MappingProxyType(dict(self.renamed_options)))


#: Registered steps, in registration order.
STEP_REGISTRY: dict[str, Step] = {}


def register_step(
    name: str,
    *,
    requires: Iterable[str] = (),
    options: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    renamed_options: Mapping[str, str] | None = None,
):
    """Register ``function(ctx)`` as a benchmark step; use as a decorator.

    Args:
        name: Step name.
        requires: Steps whose results this step reads from ``ctx.results``.
        options: Option names and their default values.
        overwrite: Replace a step registered under the same name.
        renamed_options: Old option names mapped to their new names.

    Raises:
        ValueError: If ``name`` is already registered and ``overwrite`` is False.
    """

    def decorator(function):
        if name in STEP_REGISTRY and not overwrite:
            raise ValueError(f"Benchmark step {name!r} is already registered.")
        description = (function.__doc__ or "").strip().splitlines()[0] if function.__doc__ else ""
        STEP_REGISTRY[name] = Step(
            name, function, tuple(requires), options or {}, description, renamed_options or {}
        )
        return function

    return decorator


def available_steps() -> list[str]:
    """Return the registered step names in registration order."""
    return list(STEP_REGISTRY)


def get_step(name: str) -> Step:
    """Return a registered step.

    Raises:
        ValueError: If no step with that name is registered.
    """
    try:
        return STEP_REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"Unknown benchmark step {name!r}. Choose from {', '.join(available_steps())}."
        ) from None


def resolve_steps(steps: Iterable[str]) -> list[str]:
    """Return ``steps`` plus their requirements, ordered so requirements run first.

    Steps keep registration order where dependencies allow it.

    Raises:
        ValueError: For an unknown step or a dependency cycle.
    """
    selected: set[str] = set()

    def add(name, chain=()):
        if name in chain:
            raise ValueError(f"Benchmark steps have a dependency cycle: {' -> '.join((*chain, name))}.")
        step = get_step(name)
        for requirement in step.requires:
            add(requirement, (*chain, name))
        selected.add(name)

    for name in steps:
        add(name)

    ordered: list[str] = []

    def visit(name):
        if name in ordered:
            return
        for requirement in STEP_REGISTRY[name].requires:
            visit(requirement)
        ordered.append(name)

    for name in STEP_REGISTRY:
        if name in selected:
            visit(name)
    return ordered


def _rename_options(step: Step, values: Mapping[str, Any]) -> dict:
    renamed = {}
    for key, value in values.items():
        if key in step.renamed_options:
            new = step.renamed_options[key]
            warnings.warn(
                f"Option {key!r} of step {step.name!r} is deprecated; use {new!r}.", DeprecationWarning, stacklevel=4
            )
            key = new
        renamed[key] = value
    return renamed


def merged_step_options(steps: Iterable[str], overrides: Mapping[str, Mapping[str, Any]] | None = None) -> dict:
    """Merge per-step option overrides over each step's defaults.

    Args:
        steps: Steps that will run.
        overrides: ``{step: {option: value}}``. Steps that are not run are allowed,
            so one options mapping can serve several runs.

    Returns:
        dict: ``{step: {option: value}}`` for every step in ``steps``.

    Raises:
        ValueError: For an unknown step or option name.
    """
    overrides = {name: _rename_options(get_step(name), values) for name, values in (overrides or {}).items()}
    for name, values in overrides.items():
        step = get_step(name)
        unknown = set(values) - set(step.options)
        if unknown:
            known = ", ".join(step.options) or "none"
            raise ValueError(f"Unknown option(s) for step {name!r}: {', '.join(sorted(unknown))}. Options: {known}.")
    return {name: {**get_step(name).options, **overrides.get(name, {})} for name in steps}


@dataclass
class BenchmarkContext:
    """What a benchmark step can read and where it writes.

    Attributes:
        calculator: ASE calculator being benchmarked.
        working_dir: Output directory.
        material: Material being benchmarked.
        label: Model label for results and figure titles.
        options: Options of the running step (defaults merged with overrides).
        results: Return values of the steps that already ran, keyed by step name.
        plot: Whether steps should write figures.
        workflow: The object passed to ``run_benchmark``, if it was a workflow
            such as :class:`~atomdefectkit.basic_properties.BasicProperties`;
            otherwise ``None``. Built-in steps do not use it.
    """

    calculator: Any
    working_dir: str
    material: Any
    label: str
    options: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)
    plot: bool = True
    workflow: Any = None

    def path(self, *parts) -> str:
        """Return a path under the output directory, creating parent directories."""
        return working_path(self.working_dir, *parts)

    def figure_path(self, name: str) -> str:
        """Return ``figures/<name>`` under the output directory."""
        return self.path("figures", name)

    def log_path(self, *parts) -> str:
        """Return ``logs/<parts>`` under the output directory."""
        return self.path("logs", *parts)


__all__ = [
    "STEP_REGISTRY",
    "BenchmarkContext",
    "Step",
    "available_steps",
    "get_step",
    "merged_step_options",
    "register_step",
    "resolve_steps",
    "step_options",
]



def step_options(steps, overrides=None) -> dict:
    """Deprecated alias of :func:`merged_step_options`."""
    warnings.warn("step_options is deprecated; use merged_step_options", DeprecationWarning, stacklevel=2)
    return merged_step_options(steps, overrides)
