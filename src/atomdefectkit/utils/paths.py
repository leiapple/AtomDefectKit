"""Working-directory helpers and the base class of every calculator workflow.

``working_path`` creates the parent directories of the path it returns, so
output files can be written to it directly. ``ensure_working_dir`` creates a
directory itself and is used once, when a workflow sets up ``working_dir``.
"""

from __future__ import annotations

import os
from pathlib import Path


def model_cache_dir(backend: str) -> Path:
    """Return the folder that holds the downloaded model files of one backend.

    ``$ATOMDEFECTKIT_CACHE/<backend>`` if that variable is set, otherwise
    ``$XDG_CACHE_HOME/atomdefectkit/<backend>`` or ``~/.cache/atomdefectkit/<backend>``.
    """
    root = os.environ.get("ATOMDEFECTKIT_CACHE")
    if root:
        return Path(root).expanduser() / backend
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "atomdefectkit" / backend


def ensure_working_dir(working_dir=".", *parts) -> str:
    """Create and return a workflow output directory.

    Args:
        working_dir: Base output directory.
        *parts: Optional subdirectory components appended to ``working_dir``.

    Returns:
        str: Created directory path.
    """
    path = os.path.join(working_dir, *parts) if parts else working_dir
    os.makedirs(path, exist_ok=True)
    return path


def working_path(working_dir, *parts) -> str:
    """Join one or more path components under a working directory.

    Parent directories of the returned path are created, so the path can be
    passed directly to optimizers, ``savefig`` or ``open``.

    Args:
        working_dir: Base output directory.
        *parts: Path components below ``working_dir``.

    Returns:
        str: Joined output path.
    """
    path = os.path.join(working_dir, *parts)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return path


def safe_label(label: str) -> str:
    """Return ``label`` as a file-name fragment, e.g. ``"{1-10}<111>" -> "1-10_111"``."""
    fragment = "".join(c if c.isalnum() or c == "-" else "_" for c in str(label))
    return "_".join(part for part in fragment.split("_") if part)


class WorkingDirectoryMixin:
    """Mixin providing consistent working-directory setup and path helpers."""

    def init_working_dir(self, working_dir=".", *parts) -> str:
        """Create and store the workflow output directory on ``self``.

        Args:
            working_dir: Base output directory.
            *parts: Optional subdirectory components appended to ``working_dir``.

        Returns:
            str: Created directory path.
        """
        self.working_dir = ensure_working_dir(working_dir, *parts)
        return self.working_dir

    def path(self, *parts) -> str:
        """Join one or more path components under ``self.working_dir``.

        Args:
            *parts: Path components below ``self.working_dir``.

        Returns:
            str: Joined output path.
        """
        return working_path(self.working_dir, *parts)


class CalculatorWorkflow(WorkingDirectoryMixin):
    """Base class for workflows that hold an ASE calculator and an output directory.

    Subclasses store the calculator on ``self.calculator``. ASE calculators are
    wrapped in :class:`~atomdefectkit.utils.calculators.ScalarEnergyCalculator`
    on assignment, so every workflow gets scalar total energies, whether it is
    built by :class:`~atomdefectkit.basic_properties.BasicProperties` or directly.
    """

    _calculator = None

    @property
    def calculator(self):
        """ASE calculator used by the workflow."""
        return self._calculator

    @calculator.setter
    def calculator(self, calculator):
        from atomdefectkit.utils.calculators import ensure_scalar_energy_calculator

        self._calculator = ensure_scalar_energy_calculator(calculator)
