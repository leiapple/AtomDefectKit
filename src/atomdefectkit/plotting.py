"""Figures for result objects.

Every function accepts either one dataset or a mapping ``{label: dataset}``, so
the same functions draw a single model's results or an overlay of several
datasets (several models, or a model and your own reference data; see
``scripts/compare_with_dft.py``). Functions save the figure, close it, and
return the saved path.
"""

from __future__ import annotations

import contextlib
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from atomdefectkit.results import (
    FORMATION_ENERGY_SUFFIX,
    PeierlsBarrierResult,
    PhononResult,
    load_basic_properties,
)
from atomdefectkit.units import J_TO_MJ

#: Plot labels for the BCC benchmark's point defects.
POINT_DEFECT_LABELS = {
    "vacancy_formation_energy": "Vacancy",
    "octahedral_formation_energy": "Octahedral",
    "tetrahedral_formation_energy": "Tetrahedral",
    "inter_100_formation_energy": "Inter 100",
    "inter_110_formation_energy": "Inter 110",
    "inter_111_formation_energy": "Inter 111",
}

DEFAULT_LABEL = "Calculated"


@contextlib.contextmanager
def atomman_cmap_compat():
    """Provide ``matplotlib.cm.get_cmap`` while atomman draws a figure.

    Matplotlib 3.9 removed ``cm.get_cmap``, which atomman's DD-map plotting
    still calls. The shim is installed only inside this context, so importing
    AtomDefectKit does not change Matplotlib for anyone else.
    """
    if hasattr(matplotlib.cm, "get_cmap"):
        yield
        return

    def get_cmap(name=None, lut=None):
        cmap = matplotlib.colormaps.get_cmap(name)
        return cmap.resampled(lut) if lut is not None else cmap

    matplotlib.cm.get_cmap = get_cmap
    try:
        yield
    finally:
        del matplotlib.cm.get_cmap


def point_defect_label(key: str) -> str:
    """Return a plot label for a formation-energy key, e.g. ``"inter_100_formation_energy" -> "Inter 100"``."""
    if key in POINT_DEFECT_LABELS:
        return POINT_DEFECT_LABELS[key]
    return key.removesuffix(FORMATION_ENERGY_SUFFIX).replace("_", " ").title()


def _as_datasets(data, is_single) -> dict:
    """Wrap a single dataset as ``{DEFAULT_LABEL: data}``; pass mappings of datasets through."""
    if is_single(data):
        return {DEFAULT_LABEL: data}
    return dict(data)


def _save(fig, save_path) -> str:
    save_path = os.fspath(save_path)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


def _union_keys(datasets, getter):
    keys = []
    for data in datasets:
        for key in getter(data):
            if key not in keys:
                keys.append(key)
    return keys


def _grouped_bars(ax, categories, series, ylabel, title, rotate=False):
    x = np.arange(len(categories))
    width = 0.8 / max(len(series), 1)
    for i, (label, values) in enumerate(series.items()):
        offset = (i - (len(series) - 1) / 2) * width
        ax.bar(x + offset, values, width, label=label, alpha=0.85)
    ax.set_xticks(x)
    if rotate:
        ax.set_xticklabels(categories, rotation=45, ha="right", fontsize=12)
    else:
        ax.set_xticklabels(categories, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.7)
    if len(series) > 1:
        ax.legend(fontsize=11)


def plot_basic_properties(datasets, save_path, title=None) -> str:
    """Plot EOS, elastic constants, surface energies and point defects.

    Args:
        datasets: A ``basic_properties.json`` mapping or path, or a mapping
            ``{label: mapping_or_path}`` to overlay several datasets.
        save_path: Output figure path; the extension sets the format.
        title: Optional figure title.

    Returns:
        str: The saved path.
    """
    datasets = _as_datasets(datasets, lambda d: isinstance(d, (str, os.PathLike)) or "volumes" in d)
    datasets = {label: load_basic_properties(data) for label, data in datasets.items()}
    values = list(datasets.values())

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle(title or "Basic properties", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    for label, data in datasets.items():
        energies = np.asarray(data["energies"], dtype=float)
        ax.plot(data["volumes"], energies - energies.min(), "o-", label=label, linewidth=2, markersize=5)
    ax.set_xlabel("Volume (Å³/atom)", fontsize=14)
    ax.set_ylabel("Energy (eV/atom)", fontsize=14)
    ax.set_title("Energy-Volume Curve", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.7)
    if len(datasets) > 1:
        ax.legend(fontsize=11)

    elastic_keys = ["C11", "C12", "C44"]
    _grouped_bars(
        axes[0, 1],
        elastic_keys,
        {label: [data.get(key, np.nan) for key in elastic_keys] for label, data in datasets.items()},
        "Value (GPa)",
        "Elastic Constants",
    )

    millers = _union_keys(values, lambda data: data.get("surface_energies", {}))
    if millers:
        _grouped_bars(
            axes[1, 0],
            [str(miller) for miller in millers],
            {
                label: [data.get("surface_energies", {}).get(miller, np.nan) for miller in millers]
                for label, data in datasets.items()
            },
            "Surface Energy (J/m²)",
            "Surface Energies",
        )
    else:
        axes[1, 0].set_axis_off()

    defect_keys = _union_keys(values, lambda data: [k for k in data if k.endswith(FORMATION_ENERGY_SUFFIX)])
    if defect_keys:
        _grouped_bars(
            axes[1, 1],
            [point_defect_label(key) for key in defect_keys],
            {label: [data.get(key, np.nan) for key in defect_keys] for label, data in datasets.items()},
            "Formation Energy (eV)",
            "Point Defect Formation Energies",
            rotate=True,
        )
    else:
        axes[1, 1].set_axis_off()

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_path = os.fspath(save_path)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


def plot_phonon_dispersion(result: PhononResult, save_path, title=None) -> str:
    """Plot a phonon band structure.

    Args:
        result: Phonon band structure.
        save_path: Output figure path.
        title: Optional title; defaults to ``"<formula> phonon dispersion"``.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    for distances, frequencies in zip(result.distances, result.frequencies, strict=True):
        frequencies = np.asarray(frequencies)
        if frequencies.ndim == 1:
            frequencies = frequencies[:, None]
        for band in frequencies.T:
            ax.plot(distances, band, color="tab:blue", linewidth=1.5)

    def k_label(label):
        return "Γ" if label == "G" else label

    band_path = result.band_path
    tick_positions = [result.distances[0][0]]
    tick_labels = [k_label(band_path[0][0])]
    segment = 0
    for label_path in band_path:
        for label in label_path[1:]:
            tick_positions.append(result.distances[segment][-1])
            tick_labels.append(k_label(label))
            segment += 1

    for xpos in tick_positions:
        ax.axvline(x=xpos, color="0.8", linewidth=0.8)
    ax.axhline(y=0.0, color="0.4", linewidth=0.8, linestyle="--")
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel("Frequency (THz)")
    ax.set_title(title or f"{result.formula} phonon dispersion", fontsize=12)
    ax.set_xlim(result.distances[0][0], result.distances[-1][-1])
    return _save(fig, save_path)


def _plot_curves(curves, xlabel, ylabel, title, save_path, figsize=(5, 4), markers=("o", "s", "^", "v", "D")) -> str:
    fig, ax = plt.subplots(figsize=figsize)
    for i, (label, (x, y)) in enumerate(curves.items()):
        ax.plot(x, y, marker=markers[i % len(markers)], label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12)
    ax.grid(True, alpha=0.3)
    if len(curves) > 1:
        ax.legend()
    return _save(fig, save_path)


def plot_stacking_fault(curves, save_path, title="Stacking-Fault Curve") -> str:
    """Plot generalized stacking-fault curves in mJ/m^2.

    Args:
        curves: A :class:`~atomdefectkit.stacking_fault.StackingFaultCurve`
            (energies in J/m^2) or a mapping ``{label: curve}``.
        save_path: Output figure path.
        title: Figure title.
    """
    curves = _as_datasets(curves, lambda c: hasattr(c, "energies"))
    data = {label: (curve.reaction_coordinate, np.asarray(curve.energies) * J_TO_MJ) for label, curve in curves.items()}
    return _plot_curves(data, "Reaction Coordinate", "Energy (mJ/m²)", title, save_path)


def plot_gamma_surface(surface, save_path, title="Gamma surface", levels=20, marks=None) -> str:
    """Draw a :class:`~atomdefectkit.results.GammaSurface` as a filled contour map in mJ/m^2.

    Args:
        surface: Gamma surface with energies in J/m^2.
        save_path: Output figure path.
        title: Figure title.
        levels: Number of contour levels.
        marks: Optional ``{label: (u, v)}`` points to annotate, e.g. the APB.
    """
    x, y = surface.cartesian_grid()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    filled = ax.contourf(x, y, surface.energies * J_TO_MJ, levels=levels, cmap="viridis")
    fig.colorbar(filled, ax=ax, label="Energy (mJ/m²)")
    for label, (u, v) in (marks or {}).items():
        point = u * surface.vectors[0] + v * surface.vectors[1]
        ax.plot(point[0], point[1], "w+", markersize=10)
        ax.annotate(label, point[:2], color="white", xytext=(4, 4), textcoords="offset points")
    if surface.directions is not None:
        d1, d2 = ("[" + "".join(str(c) for c in d) + "]" for d in surface.directions)
        ax.set_xlabel(f"{d1} (Å)")
        ax.set_ylabel(f"{d2} (Å)")
    else:
        ax.set_xlabel("x (Å)")
        ax.set_ylabel("y (Å)")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)
    return _save(fig, save_path)


def plot_traction_separation(curves, save_path, title="Traction-Separation Curve") -> str:
    """Plot traction-separation curves.

    Args:
        curves: ``(separation, traction)`` arrays in Angstrom and GPa, or a
            mapping ``{label: (separation, traction)}``.
        save_path: Output figure path.
        title: Figure title.
    """
    curves = _as_datasets(curves, lambda c: isinstance(c, tuple) and len(c) == 2 and np.ndim(c[0]) == 1)
    return _plot_curves(curves, "Separation distance (Å)", "Normal stress (GPa)", title, save_path, figsize=(6, 4))


def plot_coverage_scan(results, save_dir) -> dict[str, str]:
    """Plot an adsorbate-coverage traction-separation scan.

    Writes ``ts_curves_colorbar_effcov.png`` (mean traction curves coloured by
    effective coverage, with a +-1 standard deviation band),
    ``surface_energy_bar_theta.png`` (surface energy from the traction integral)
    and ``theta_vs_sigma_max.png`` (peak traction) to ``save_dir``.

    Args:
        results: Dictionary returned by
            :meth:`~atomdefectkit.traction_separation.TractionSeparationWorkflow.run_adsorbate_separation`.
        save_dir: Output directory.

    Returns:
        dict[str, str]: Saved paths keyed ``"curves"``, ``"surface_energy"`` and ``"sigma_max"``.
    """
    from matplotlib import cm
    from matplotlib.colors import Normalize

    symbol = results.get("adsorbate", "H")
    coverages = results.get("coverages", results.get("nH_sorted"))
    thetas = np.array([results["theta_eff"][n] for n in coverages])
    paths = {}

    fig, ax = plt.subplots(figsize=(7, 5.5))
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=0.0, vmax=1.0)
    for n, theta in zip(coverages, thetas, strict=True):
        x = results["ts_data"][n]["x"]
        mean_y = results["mean_ts"][n]
        std_y = results["std_ts"][n]
        color = cmap(norm(theta))
        ax.plot(x, mean_y, lw=2.0, marker="v", color=color)
        ax.fill_between(x, mean_y - std_y, mean_y + std_y, color=color, alpha=0.2)
    ax.axhline(0.0, color="k", lw=1.0, alpha=0.5)
    ax.set_xlabel("Separation distance (Å)")
    ax.set_ylabel("Normal stress (GPa)")
    ax.set_title(f"TS curves with effective {symbol} coverage", fontsize=12)
    ax.set_xlim(left=0.0)
    mappable = cm.ScalarMappable(cmap=cmap, norm=norm)
    mappable.set_array([])
    fig.colorbar(mappable, ax=ax, pad=0.02).set_label(rf"Effective surface {symbol} coverage $\theta$")
    paths["curves"] = _save(fig, os.path.join(save_dir, "ts_curves_colorbar_effcov.png"))

    fig, ax = plt.subplots(figsize=(7, 5.0))
    gammas = np.array([results["gamma_data"][n] for n in coverages])
    ax.bar(thetas, gammas, width=0.03, color=cmap(thetas), edgecolor="black")
    for theta, gamma in zip(thetas, gammas, strict=True):
        ax.text(theta, gamma, f"{gamma:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(thetas, [f"{theta:.2f}" for theta in thetas])
    ax.set_xlabel(rf"Effective {symbol} coverage $\theta$")
    ax.set_ylabel("Surface energy (J/m²)")
    ax.set_title("Surface energy from TS integration vs effective coverage", fontsize=12)
    paths["surface_energy"] = _save(fig, os.path.join(save_dir, "surface_energy_bar_theta.png"))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(thetas, [results["sigma_max"][n] for n in coverages], marker="o", linestyle="-")
    ax.set_xlabel(rf"Effective {symbol} coverage $\theta$")
    ax.set_ylabel(r"Maximum normal stress $\sigma_\mathrm{max}$ (GPa)")
    ax.set_title(r"$\theta$-$\sigma_\mathrm{max}$ relation from TS curves", fontsize=12)
    paths["sigma_max"] = _save(fig, os.path.join(save_dir, "theta_vs_sigma_max.png"))
    return paths


def plot_peierls_barrier(barriers, save_path, title="Peierls Barrier") -> str:
    """Plot Peierls barriers in meV per dislocation.

    Args:
        barriers: A :class:`~atomdefectkit.results.PeierlsBarrierResult` or a
            mapping ``{label: result}``.
        save_path: Output figure path.
        title: Figure title.
    """
    barriers = _as_datasets(barriers, lambda b: isinstance(b, PeierlsBarrierResult))
    data = {label: (b.reaction_coordinate, b.energies_mev) for label, b in barriers.items()}
    return _plot_curves(data, "Reaction coordinate", "Energy (meV)", title, save_path, figsize=(4, 4))


def plot_core_trajectory(profile, save_path, title="Screw-core trajectory") -> str:
    """Plot the screw-core trajectory from :meth:`PeierlsBarrier.core_trajectory`."""
    x_values = np.asarray(profile["x_A"])
    y_values = np.asarray(profile["y_A"])
    min_index = int(np.argmin(y_values))
    angle = profile.attrs.get("angle_deg", float("nan"))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(x_values, y_values, "-o", label="Core trajectory")
    ax.plot([x_values[0], x_values[min_index]], [y_values[0], y_values[min_index]], "r-", linewidth=2,
            label=f"Angle: {angle:.2f}°")
    ax.plot(x_values[0], y_values[0], "go", markersize=8, label="Initial point")
    ax.plot(x_values[min_index], y_values[min_index], "ro", markersize=8, label="Lowest y")
    ax.set_xlabel("Reaction coordinate x (Å)")
    ax.set_ylabel("Core displacement y (Å)")
    ax.set_title(title, fontsize=12)
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return _save(fig, save_path)


__all__ = [
    "atomman_cmap_compat",
    "plot_basic_properties",
    "plot_core_trajectory",
    "plot_coverage_scan",
    "plot_peierls_barrier",
    "plot_phonon_dispersion",
    "plot_stacking_fault",
    "plot_traction_separation",
    "point_defect_label",
]
