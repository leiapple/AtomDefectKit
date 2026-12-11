"""Compare a finished benchmark run with DFT reference data.

The benchmark writes model results only. This script reads a benchmark output
directory, finds matching reference files and writes overlay figures and a table
of differences to ``<results_dir>/comparison/``. Edit it freely: it only uses the
public ``atomdefectkit.plotting`` functions and the packaged data files.

By default the reference is the packaged DFT data for the run's material
(``atomdefectkit/data/<material>/``). ``--reference-dir`` points at any folder
with the same file names instead, e.g. your own DFT results::

    basic_properties.json
    stacking_fault_<plane>.csv        reaction_coordinate,energy_J_per_m2
    traction_separation_<hkl>.csv     separation,traction (Angstrom, GPa)
    peierls_barrier.csv               reaction_coordinate,energy_meV_per_dislocation
                                      (or the packaged VASP-NEB peierls_barrier.dat)

Examples::

    python scripts/compare_with_dft.py Test_W_mace
    python scripts/compare_with_dft.py Test_W_mace --reference-dir my_dft/W --reference-label PBE
    python scripts/compare_with_dft.py run_a run_b --material W   # overlay two models
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from atomdefectkit import plotting
from atomdefectkit.data import reference_file
from atomdefectkit.neb import DISLOCATIONS_PER_DIPOLE
from atomdefectkit.results import PeierlsBarrierResult, StackingFaultCurve, load_basic_properties, miller_key, read_csv
from atomdefectkit.units import EV_TO_MEV

#: The packaged Peierls barriers are VASP NEB energies of a dipole cell (two dislocations).
REFERENCE_DISLOCATIONS_PER_CELL = DISLOCATIONS_PER_DIPOLE


# ----------------------------------------------------------------------
# Reading results and references
# ----------------------------------------------------------------------


def run_info(results_dir: Path) -> dict:
    """Return ``material`` and ``label`` from ``results.json``, if present."""
    path = results_dir / "results.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"material": data.get("material"), "label": data.get("label")}


def find_reference(material: str | None, reference_dir: Path | None, kind: str, label: str | None = None):
    """Return the reference file for ``kind``/``label``, or ``None``.

    Looks in ``reference_dir`` when given, else in the packaged data of ``material``.
    """
    if reference_dir is None:
        return reference_file(material, kind, label) if material else None
    if kind == "peierls_barrier":
        names = ["peierls_barrier.csv", "peierls_barrier.dat"]
    elif kind == "basic_properties":
        names = ["basic_properties.json"]
    else:
        names = [f"{kind}_{label}.csv"]
    for name in names:
        path = reference_dir / name
        if path.is_file():
            return path
    return None


def read_traction(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a ``separation,traction`` CSV (Angstrom, GPa)."""
    data = read_csv(path)
    return data["separation"], data["traction"]


def read_barrier(path: Path, label=None) -> PeierlsBarrierResult:
    """Read a barrier CSV, or a VASP-NEB ``.dat`` file (columns image, distance, energy in eV)."""
    if path.suffix == ".csv":
        return PeierlsBarrierResult.from_csv(path, label=label)
    data = np.loadtxt(path)
    return PeierlsBarrierResult(
        data[:, 1] / np.max(data[:, 1]),
        data[:, 2] * EV_TO_MEV / REFERENCE_DISLOCATIONS_PER_CELL,
        label=label,
    )


# ----------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------


def scalar_properties(data: dict) -> dict[str, float]:
    """Return the scalar properties of a ``basic_properties.json`` mapping."""
    values = {key: data[key] for key in ("C11", "C12", "C44") if key in data}
    for miller, energy in data.get("surface_energies", {}).items():
        values[f"surface_energy {miller_key(miller)}"] = energy
    values.update({key: value for key, value in data.items() if key.endswith("_formation_energy")})
    return values


def difference_rows(model: dict[str, float], reference: dict[str, float], kind: str) -> list[dict]:
    rows = []
    for key, value in model.items():
        ref = reference.get(key)
        if ref is None:
            continue
        diff = float(value) - float(ref)
        rows.append(
            {
                "kind": kind,
                "property": key,
                "model": float(value),
                "reference": float(ref),
                "difference": diff,
                "relative_difference": diff / float(ref) if ref else math.nan,
            }
        )
    return rows


def compare(
    results_dirs,
    material: str | None = None,
    labels=None,
    reference_dir=None,
    reference_label: str = "DFT",
    output_dir=None,
) -> dict:
    """Write overlay figures and ``differences.csv`` for one or more benchmark runs.

    Args:
        results_dirs: Benchmark output directory, or several to overlay.
        material: Material id of the packaged reference. Defaults to ``results.json``.
        labels: Legend labels, one per directory. Defaults to ``results.json``.
        reference_dir: Folder with reference files; defaults to the packaged data.
        reference_label: Legend label for the reference.
        output_dir: Defaults to ``<first results_dir>/comparison``.

    Returns:
        dict: Paths of the written figures and table.
    """
    if isinstance(results_dirs, (str, Path)):
        results_dirs = [results_dirs]
    results_dirs = [Path(path) for path in results_dirs]
    infos = [run_info(path) for path in results_dirs]
    material = material or next((info["material"] for info in infos if info.get("material")), None)
    if labels is None:
        labels = [info.get("label") or path.name for info, path in zip(infos, results_dirs, strict=False)]
    if len(set(labels)) != len(labels):
        labels = [f"{label} ({path.name})" for label, path in zip(labels, results_dirs, strict=False)]
    reference_dir = Path(reference_dir) if reference_dir else None
    if material is None and reference_dir is None:
        raise ValueError("Give --material or --reference-dir; no results.json names the material.")
    output_dir = Path(output_dir) if output_dir else results_dirs[0] / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    title = material or reference_dir.name
    written = {}
    rows = []

    # Basic properties.
    reference_path = find_reference(material, reference_dir, "basic_properties")
    datasets = {
        label: load_basic_properties(path / "basic_properties.json")
        for label, path in zip(labels, results_dirs, strict=False)
        if (path / "basic_properties.json").is_file()
    }
    if datasets:
        if reference_path is not None:
            reference = load_basic_properties(reference_path)
            for label, data in datasets.items():
                for row in difference_rows(scalar_properties(data), scalar_properties(reference), "basic"):
                    rows.append({"model_label": label, **row})
            datasets[reference_label] = reference
        written["basic_properties"] = plotting.plot_basic_properties(
            datasets, output_dir / "basic_properties.png", title=title
        )

    # Curves: the model files define which comparisons are made.
    def curve_files(pattern):
        names = sorted({f.name for path in results_dirs for f in path.glob(pattern)})
        return names

    for name in curve_files("stacking_fault_*.csv"):
        plane = name.removeprefix("stacking_fault_").removesuffix(".csv")
        curves = {
            label: StackingFaultCurve.from_csv(path / name, label=label)
            for label, path in zip(labels, results_dirs, strict=False)
            if (path / name).is_file()
        }
        reference_path = find_reference(material, reference_dir, "stacking_fault", plane)
        if reference_path is not None:
            reference = StackingFaultCurve.from_csv(reference_path, label=reference_label)
            curves[reference_label] = reference
            for label in labels:
                if label in curves:
                    rows.append(
                        {
                            "model_label": label,
                            **difference_rows(
                                {f"unstable_fault_energy {plane}": curves[label].unstable_fault_energy()},
                                {f"unstable_fault_energy {plane}": reference.unstable_fault_energy()},
                                "stacking_fault",
                            )[0],
                        }
                    )
        written[f"stacking_fault_{plane}"] = plotting.plot_stacking_fault(
            curves, output_dir / f"stacking_fault_{plane}.png", title=f"{title} {plane} stacking fault"
        )

    for name in curve_files("traction_separation_*.csv"):
        hkl = name.removeprefix("traction_separation_").removesuffix(".csv")
        curves = {
            label: read_traction(path / name)
            for label, path in zip(labels, results_dirs, strict=False)
            if (path / name).is_file()
        }
        reference_path = find_reference(material, reference_dir, "traction_separation", hkl)
        if reference_path is not None:
            curves[reference_label] = read_traction(reference_path)
            for label in labels:
                if label in curves:
                    rows.append(
                        {
                            "model_label": label,
                            **difference_rows(
                                {f"peak_traction {hkl}": float(np.max(curves[label][1]))},
                                {f"peak_traction {hkl}": float(np.max(curves[reference_label][1]))},
                                "traction_separation",
                            )[0],
                        }
                    )
        written[f"traction_separation_{hkl}"] = plotting.plot_traction_separation(
            curves, output_dir / f"traction_separation_{hkl}.png", title=f"{title} ({hkl}) traction-separation"
        )

    if curve_files("peierls_barrier.csv"):
        barriers = {
            label: PeierlsBarrierResult.from_csv(path / "peierls_barrier.csv", label=label)
            for label, path in zip(labels, results_dirs, strict=False)
            if (path / "peierls_barrier.csv").is_file()
        }
        reference_path = find_reference(material, reference_dir, "peierls_barrier")
        if reference_path is not None:
            reference = read_barrier(Path(reference_path), label=reference_label)
            barriers[reference_label] = reference
            for label in labels:
                if label in barriers:
                    rows.append(
                        {
                            "model_label": label,
                            **difference_rows(
                                {"peierls_barrier_meV": barriers[label].barrier_mev},
                                {"peierls_barrier_meV": reference.barrier_mev},
                                "peierls_barrier",
                            )[0],
                        }
                    )
        written["peierls_barrier"] = plotting.plot_peierls_barrier(
            barriers, output_dir / "peierls_barrier.png", title=f"{title} Peierls barrier"
        )

    if rows:
        table = output_dir / "differences.csv"
        with table.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        written["differences"] = str(table)
    return written


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare benchmark results with DFT reference data.")
    parser.add_argument("results_dirs", nargs="+", help="Benchmark output directory (several to overlay).")
    parser.add_argument("--material", default=None, help="Material id of the packaged reference data.")
    parser.add_argument("--labels", default=None, help="Comma-separated legend labels, one per directory.")
    parser.add_argument("--reference-dir", default=None, help="Folder with your own reference files.")
    parser.add_argument("--reference-label", default="DFT", help="Legend label of the reference.")
    parser.add_argument("--output-dir", default=None, help="Defaults to <first results dir>/comparison.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    labels = [label.strip() for label in args.labels.split(",")] if args.labels else None
    if labels is not None and len(labels) != len(args.results_dirs):
        raise SystemExit("--labels needs one label per results directory.")
    try:
        written = compare(
            args.results_dirs,
            material=args.material,
            labels=labels,
            reference_dir=args.reference_dir,
            reference_label=args.reference_label,
            output_dir=args.output_dir,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    for name, path in written.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
