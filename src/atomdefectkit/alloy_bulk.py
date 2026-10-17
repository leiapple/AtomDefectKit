"""Random BCC solid solutions: lattice parameter, misfit volumes and elastic constants.

Inputs of the Maresca--Curtin edge strengthening theory (Acta Mater. 182, 235
(2020)) as applied by Baruffi, Maresca and Curtin (MRS Commun. 12, 1111
(2022)), and alloy lattice parameters for both theories:

* ``a(c)`` and the average atomic volume ``V(c) = a^3/2``, averaged over random
  configurations relaxed in positions and isotropic cell size.
* Misfit volumes ``dV_n``, from finite differences of ``V(c)`` and from
  Vegard's law ``dV_n = V_n - V`` (Baruffi Eq. 10).
* Alloy ``C11, C12, C44`` from random cells and from the Vegard average of the
  elemental values, and the isotropic ``mu``, ``nu`` (Baruffi Eq. 11).
* The misfit parameter ``delta = [sum_n c_n dV_n^2 / (9 V^2)]^(1/2)``.

Every random configuration is built from an explicit integer seed, and the
seeds are written next to the results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from ase import Atoms
from ase.build import bulk

from atomdefectkit.basic_properties import BasicProperties
from atomdefectkit.utils.optimizers import relax
from atomdefectkit.utils.paths import CalculatorWorkflow


def normalize_composition(composition: Mapping[str, float]) -> dict[str, float]:
    """Return ``composition`` as fractions that sum to one (input may be in percent)."""
    total = float(sum(composition.values()))
    if total <= 0.0 or any(value < 0.0 for value in composition.values()):
        raise ValueError("Composition values must be non-negative with a positive sum.")
    return {element: float(value) / total for element, value in composition.items()}


def species_counts(composition: Mapping[str, float], n_atoms: int) -> dict[str, int]:
    """Integer atom counts closest to ``composition`` that add up to ``n_atoms``."""
    fractions = normalize_composition(composition)
    exact = {element: fraction * n_atoms for element, fraction in fractions.items()}
    counts = {element: int(np.floor(value)) for element, value in exact.items()}
    by_remainder = sorted(exact, key=lambda element: exact[element] - counts[element], reverse=True)
    for element in by_remainder[: n_atoms - sum(counts.values())]:
        counts[element] += 1
    return counts


def random_bcc_alloy(composition: Mapping[str, float], lattice_constant: float,
                     size: Sequence[int] = (4, 4, 4), seed: int = 0) -> Atoms:
    """A random BCC solid solution in a cubic supercell.

    The species are shuffled with ``numpy.random.default_rng(seed)``, so the
    same seed always gives the same decoration.
    """
    atoms = bulk("Fe", "bcc", a=lattice_constant, cubic=True).repeat(tuple(size))
    counts = species_counts(composition, len(atoms))
    symbols = np.concatenate([[element] * count for element, count in counts.items()])
    np.random.default_rng(seed).shuffle(symbols)
    atoms.set_chemical_symbols(list(symbols))
    atoms.info.update({"seed": int(seed), "composition": json.dumps(counts)})
    return atoms


def vegard_average(composition: Mapping[str, float], values: Mapping[str, float | np.ndarray]):
    """Concentration-weighted sum ``sum_n c_n X_n`` (Baruffi Eq. 10)."""
    fractions = normalize_composition(composition)
    return sum(fraction * np.asarray(values[element], dtype=float) for element, fraction in fractions.items())


def isotropic_elastic_constants(cij) -> tuple[float, float]:
    """Isotropic ``mu`` and ``nu`` of a cubic crystal (Baruffi Eq. 11).

    ``mu = [C44 (C11 - C12) / 2]^(1/2)``, ``B = (C11 + 2 C12) / 3`` and
    ``nu = (3B - 2mu) / (2(3B + mu))``. Eq. 11 as printed omits the 1/3 in
    ``B``; with it, the W--Ta values of Baruffi Table II are reproduced.
    """
    cij = np.asarray(cij, dtype=float)
    c11, c12, c44 = cij[0, 0], cij[0, 1], cij[3, 3]
    mu = float(np.sqrt(0.5 * c44 * (c11 - c12)))
    bulk_modulus = (c11 + 2.0 * c12) / 3.0
    nu = float((3.0 * bulk_modulus - 2.0 * mu) / (2.0 * (3.0 * bulk_modulus + mu)))
    return mu, nu


def misfit_parameter(composition: Mapping[str, float], misfit_volumes: Mapping[str, float],
                     average_volume: float) -> float:
    """``delta = [sum_n c_n dV_n^2 / (9 V^2)]^(1/2)`` (Baruffi, edge theory)."""
    fractions = normalize_composition(composition)
    total = sum(fraction * misfit_volumes[element] ** 2 for element, fraction in fractions.items())
    return float(np.sqrt(total / (9.0 * average_volume**2)))


def project_cubic(cij) -> np.ndarray:
    """Average a 6x6 matrix onto cubic symmetry (C11, C12, C44)."""
    cij = np.asarray(cij, dtype=float)
    c11 = np.mean(np.diag(cij)[:3])
    c12 = np.mean([cij[0, 1], cij[0, 2], cij[1, 2], cij[1, 0], cij[2, 0], cij[2, 1]])
    c44 = np.mean(np.diag(cij)[3:])
    cubic = np.zeros((6, 6))
    cubic[:3, :3] = c12
    np.fill_diagonal(cubic[:3, :3], c11)
    cubic[3, 3] = cubic[4, 4] = cubic[5, 5] = c44
    return cubic


class AlloyBulkProperties(CalculatorWorkflow):
    """Bulk properties of random BCC alloys of the given ``elements``.

    Args:
        elements: Alloy elements, e.g. ``["W", "Ta"]``.
        calculator, model_name, model_parameters, device: As for ``BasicProperties``.
        size: Cubic supercell repetitions of each random cell.
        n_configs: Random configurations per composition.
        seed: First seed; configuration ``k`` uses ``seed + k``.
        initial_lattice_constants: Optional starting guesses per element.
        fmax: Force threshold for the relaxations (eV/A).
        working_dir: Output folder (results go in ``alloy_bulk/``).
    """

    def __init__(self, elements: Sequence[str], *, calculator=None, model_name: str | None = None,
                 model_parameters: dict | None = None, device: str = "cuda", size: Sequence[int] = (4, 4, 4),
                 n_configs: int = 5, seed: int = 0,
                 initial_lattice_constants: Mapping[str, float] | None = None, fmax: float = 1e-3,
                 working_dir: str | Path = ".") -> None:
        self.elements = list(elements)
        self.properties = BasicProperties(model_name=model_name, model_parameters=model_parameters,
                                          device=device, calculator=calculator, working_dir=working_dir)
        self.calculator = self.properties.get_calculator()
        self.init_working_dir(working_dir, "alloy_bulk")
        self.size = tuple(int(value) for value in size)
        self.n_configs = int(n_configs)
        self.seed = int(seed)
        self.fmax = fmax
        self._initial_a0 = dict(initial_lattice_constants or {})
        self._elemental: dict[str, dict] = {}
        self._configs: dict[tuple, list[dict]] = {}

    # ------------------------------------------------------------------ elements
    def elemental(self, element: str) -> dict:
        """Lattice constant (BM EOS), atomic volume and cubic Cij of a pure element (cached)."""
        if element not in self._elemental:
            guess = self._initial_a0.get(element) or bulk(element, "bcc", cubic=True).cell[0, 0]
            atoms = bulk(element, "bcc", a=guess, cubic=True)
            _, _, a0 = self.properties.calculate_equilibrium_a0_birch_murnaghan(atoms)
            atoms = bulk(element, "bcc", a=a0, cubic=True)
            cij = self.properties.calculate_elastic_constants(atoms, verbose=False)
            self._elemental[element] = {"a0": float(a0), "volume": float(a0**3 / 2.0), "cij": cij}
        return self._elemental[element]

    def _start_a0(self, composition: Mapping[str, float]) -> float:
        return float(vegard_average(composition, {element: self.elemental(element)["a0"]
                                                   for element in composition}))

    # ------------------------------------------------------------------ random cells
    def configurations(self, composition: Mapping[str, float], *, elastic: bool = False) -> list[dict]:
        """Relax ``n_configs`` random cells at ``composition`` (positions + isotropic cell).

        Returns one dict per configuration with ``seed``, ``a``, ``volume``
        (per atom) and, with ``elastic``, the cubic-projected ``cij``.
        """
        fractions = normalize_composition(composition)
        key = tuple(sorted((element, round(value, 10)) for element, value in fractions.items()))
        configs = self._configs.setdefault(key, [])
        start = self._start_a0(fractions)
        for k in range(len(configs), self.n_configs):
            seed = self.seed + k
            atoms = random_bcc_alloy(fractions, start, self.size, seed)
            relax(atoms, self.calculator, optimizer="FIRE", fmax=self.fmax, steps=2000,
                  logfile=self.path(f"relax_{_label(fractions)}_seed{seed}.log"),
                  cell_filter="frechet", hydrostatic_strain=True)
            n = len(atoms)
            a = float((2.0 * atoms.get_volume() / n) ** (1.0 / 3.0))
            configs.append({"seed": seed, "a": a, "volume": float(atoms.get_volume() / n), "atoms": atoms})
        if elastic:
            for config in configs:
                if "cij" not in config:
                    cij = self.properties.calculate_elastic_constants(config["atoms"].copy(), verbose=False)
                    config["cij"] = project_cubic(cij)
        return configs

    def lattice_parameter(self, composition: Mapping[str, float]) -> dict:
        """Mean and standard deviation of ``a(c)`` and ``V(c)`` over the random cells."""
        configs = self.configurations(composition)
        a = np.array([config["a"] for config in configs])
        volume = np.array([config["volume"] for config in configs])
        return {"a_A": float(a.mean()), "a_std_A": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                "volume_A3": float(volume.mean()),
                "volume_std_A3": float(volume.std(ddof=1)) if len(volume) > 1 else 0.0,
                "seeds": [config["seed"] for config in configs]}

    def misfit_volumes(self, composition: Mapping[str, float], step: float = 0.05) -> pd.DataFrame:
        """Misfit volumes from finite differences of ``V(c)`` and from Vegard's law.

        ``dV_n`` is the change of the average atomic volume when the alloy
        moves towards pure ``n``: ``dV_n = dV/dt`` along ``c(t) = c + t (e_n - c)``,
        by central differences with ``t = +-step`` (forward when ``c_n`` is too
        close to one). With Vegard's law this gives exactly ``V_n - V``, and
        ``sum_n c_n dV_n = 0`` holds by construction.
        """
        fractions = normalize_composition(composition)
        v_bar = self.lattice_parameter(fractions)["volume_A3"]
        rows = []
        for element in self.elements:
            target = np.array([float(e == element) for e in self.elements])
            c = np.array([fractions.get(e, 0.0) for e in self.elements])
            direction = target - c
            low = -step if np.all(c - step * direction >= -1e-12) else 0.0
            volumes = {}
            for t in (low, step):
                shifted = dict(zip(self.elements, c + t * direction, strict=True))
                volumes[t] = v_bar if t == 0.0 else self.lattice_parameter(shifted)["volume_A3"]
            derivative = (volumes[step] - volumes[low]) / (step - low)
            vegard = self.elemental(element)["volume"] - vegard_average(
                fractions, {e: self.elemental(e)["volume"] for e in fractions})
            rows.append({"element": element, "c": fractions.get(element, 0.0), "dV_A3": float(derivative),
                         "dV_vegard_A3": float(vegard), "V_alloy_A3": v_bar,
                         "V_element_A3": self.elemental(element)["volume"]})
        frame = pd.DataFrame(rows)
        frame.to_csv(self.path(f"misfit_volumes_{_label(fractions)}.csv"), index=False)
        return frame

    def elastic_constants(self, composition: Mapping[str, float]) -> dict:
        """Alloy cubic Cij (random cells, averaged) and the Vegard average, with ``mu``, ``nu``."""
        fractions = normalize_composition(composition)
        configs = self.configurations(fractions, elastic=True)
        stack = np.array([config["cij"] for config in configs])
        alloy = stack.mean(axis=0)
        vegard = vegard_average(fractions, {e: project_cubic(self.elemental(e)["cij"]) for e in fractions})
        result = {}
        for label, cij, spread in (("alloy", alloy, stack.std(axis=0, ddof=1) if len(stack) > 1 else 0 * alloy),
                                   ("vegard", vegard, np.zeros((6, 6)))):
            mu, nu = isotropic_elastic_constants(cij)
            result[label] = {"C11_GPa": float(cij[0, 0]), "C12_GPa": float(cij[0, 1]), "C44_GPa": float(cij[3, 3]),
                             "C11_std_GPa": float(spread[0, 0]), "C12_std_GPa": float(spread[0, 1]),
                             "C44_std_GPa": float(spread[3, 3]), "mu_GPa": mu, "nu": nu}
        frame = pd.DataFrame(result).T.rename_axis("source").reset_index()
        frame.to_csv(self.path(f"alloy_cij_{_label(fractions)}.csv"), index=False)
        return result

    def edge_inputs(self, composition: Mapping[str, float], step: float = 0.05) -> dict:
        """All edge-theory inputs for one composition, also written to JSON."""
        fractions = normalize_composition(composition)
        lattice = self.lattice_parameter(fractions)
        misfit = self.misfit_volumes(fractions, step=step)
        cij = self.elastic_constants(fractions)
        volumes = dict(zip(misfit.element, misfit.dV_A3, strict=True))
        vegard_volumes = dict(zip(misfit.element, misfit.dV_vegard_A3, strict=True))
        v_vegard = vegard_average(fractions, {e: self.elemental(e)["volume"] for e in fractions})
        result = {
            "composition": fractions,
            "lattice": lattice,
            "misfit_volumes_A3": volumes,
            "misfit_volumes_vegard_A3": vegard_volumes,
            "delta": misfit_parameter(fractions, volumes, lattice["volume_A3"]),
            "delta_vegard": misfit_parameter(fractions, vegard_volumes, float(v_vegard)),
            "elastic": cij,
        }
        with open(self.path(f"edge_inputs_{_label(fractions)}.json"), "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        return result


def _label(fractions: Mapping[str, float]) -> str:
    return "".join(f"{element}{100 * value:g}" for element, value in fractions.items() if value > 0)
