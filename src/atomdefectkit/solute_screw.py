"""Solute--screw-dislocation site energies and the screw-theory parameter.

Inputs of the Maresca--Curtin screw strengthening theory (Acta Mater. 182,
144 (2020)) as applied by Baruffi, Maresca and Curtin (MRS Commun. 12, 1111
(2022)):

* ``U^n(x_i, y_j)``: interaction energy of one solute ``n`` on the atomic
  column at ``(x_i, y_j)`` relative to a screw core at the origin.
* ``dU^n_ij = U^n(x_i - a, y_j) - U^n(x_i, y_j)`` (Baruffi Eq. 2), the change
  of that energy when the core glides one Peierls valley ``a = a0*sqrt(6)/3``
  along ``+x``.
* ``dU_n,coll = [sum_ij (dU^n_ij)^2]^(1/2)``, an energy per ``b`` of line.

Every energy is a difference between cells with the same, fixed shape: the
dipole cell with and without the solute, and the perfect cell of the same
shape with and without the solute (see ``SoluteDislocationInteraction``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from atomdefectkit.interaction import SoluteDislocationInteraction, _columns, _in_plane_offsets


def _solute(site_energies: pd.DataFrame) -> str:
    return str(site_energies["solute"].iloc[0]) if len(site_energies) else "X"


def _as_bool(value) -> bool:
    """Read a flag that may come back from a CSV as text."""
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def delta_ep_binary(c_solute: float, du_solute_dilute: float, du_host_dilute: float) -> float:
    """Screw parameter dE_p of a binary alloy from dilute collective energies (Baruffi Eq. 13).

    ``dE_p = {c (1 - c) [(1 - c) dU_X^2 + c dU_H^2]}^(1/2)``, with ``c`` the
    solute concentration and ``dU_X``, ``dU_H`` the dilute collective values
    of the solute in the host and of the host in the solute-rich limit. Eq. 12
    supplies the concentration factors already contained in this form, so the
    dilute values go in directly; that is the form that reproduces Baruffi
    Table II (60, 79 and 84 meV for W80Ta20, W60Ta40, W50Ta50 with 136.9 and
    194 meV). Any energy unit; the result has the same unit.
    """
    c = float(c_solute)
    if not 0.0 <= c <= 1.0:
        raise ValueError("c_solute must be between 0 and 1.")
    return float(np.sqrt(c * (1.0 - c) * ((1.0 - c) * du_solute_dilute**2 + c * du_host_dilute**2)))


def host_dilute_from_matching(du_solute_dilute: float, c_match: float = 0.01) -> float:
    """``dU_H`` such that Eq. 13 equals the dilute limit ``(c dU_X^2)^(1/2)`` (Eq. 14) at ``c_match``.

    Solving ``(1 - c)[(1 - c) dU_X^2 + c dU_H^2] = dU_X^2`` gives
    ``dU_H = dU_X [(2 - c) / (1 - c)]^(1/2)``; Baruffi use ``c = 0.01``
    (136.9 meV -> 194 meV for Ta in W).
    """
    c = float(c_match)
    if not 0.0 < c < 1.0:
        raise ValueError("c_match must be strictly between 0 and 1.")
    return float(du_solute_dilute * np.sqrt((2.0 - c) / (1.0 - c)))


class SoluteScrewInteraction(SoluteDislocationInteraction):
    """Substitutional site energies around a screw core and ``dU_ij``.

    Same arguments as ``SoluteDislocationInteraction``, with defaults chosen
    for the strengthening theory: a ``7 x 5.5`` in-plane cell, 4b along the
    line, FIRE to 0.01 eV/A then BFGS to 1e-3 eV/A, positions only.

    Only one dipole is built per valley. Moving the core by one valley
    (``valley=1``) shifts the dipole centre, so both cores move by ``a``.
    """

    def __init__(self, host: str, *, sizemults: Sequence[float] = (7, 5.5), line_repeat: int = 4,
                 fmax: float = 1e-3, optimizer: str = "BFGS", pre_optimizer: str | None = "FIRE",
                 pre_fmax: float = 0.01, **kwargs) -> None:
        super().__init__(host, sizemults=sizemults, line_repeat=line_repeat, fmax=fmax, optimizer=optimizer,
                         pre_optimizer=pre_optimizer, pre_fmax=pre_fmax, **kwargs)

    # ------------------------------------------------------------------ site energies
    def site_energies(self, solute: str, *, shells: int = 7, min_core2_ratio: float = 2.5,
                      line_repeat: int | None = None) -> pd.DataFrame:
        """``U`` of one ``solute`` on each symmetry-distinct column in the first ``shells`` shells.

        Columns closer to the second core than ``min_core2_ratio * R_cut``
        are excluded (and reported in the log). The table is written to
        ``{host}_{solute}_site_energies.csv``.
        """
        frame = self.substitutional_map(solute, shells=shells, min_core2_ratio=min_core2_ratio,
                                        line_repeat=line_repeat)
        frame.to_csv(self.path(f"{self.host}_{solute}_site_energies.csv"), index=False)
        return frame

    def column_offsets(self, line_repeat: int | None = None) -> pd.DataFrame:
        """In-plane offset of every <111> column from the positive core (one row per column)."""
        cell = self.prepare(line_repeat)
        base = cell["base"]
        representatives, _ = _columns(base)
        offsets = _in_plane_offsets(base.positions[representatives], cell["cores"][0].center, base.cell.array)
        return pd.DataFrame({"atom_id": representatives, "dx_A": offsets[:, 0], "dy_A": offsets[:, 1],
                             "r_A": np.linalg.norm(offsets, axis=1)})

    @staticmethod
    def expand_sites(site_energies: pd.DataFrame) -> pd.Series:
        """Map every column of the symmetry-reduced table to its ``U`` (index: atom id)."""
        values = {}
        for row in site_energies.itertuples():
            for member in str(row.members).split(","):
                values[int(member)] = float(row.E_int_eV_per_solute)
        return pd.Series(values, name="U_eV")

    # ------------------------------------------------------------------ dU
    def delta_u_lattice(self, site_energies: pd.DataFrame, *, line_repeat: int | None = None,
                        tolerance: float = 0.2, save: bool = True) -> pd.DataFrame:
        """``dU_ij = U(x_i - a, y_j) - U(x_i, y_j)`` from one map, by lattice translation.

        The <111> columns form a triangular lattice in the plane normal to
        the line, with spacing ``a`` along the glide direction ``x``, so the
        point ``(x_i - a, y_j)`` is again a column. The two columns sit at
        different heights along the line (they differ by b/3), but a straight
        screw dislocation is invariant under translation along the line and
        ``U`` is defined per column (one solute per cell, the same for every
        atom of the column). The height therefore drops out and ``U`` can be
        read off the map of the unshifted core.

        ``U`` is taken as zero outside the calculated columns, so the sum
        runs over the columns where either term is non-zero. The table is
        written to ``{host}_{solute}_delta_u.csv``.
        """
        u = self.expand_sites(site_energies)
        columns = self.column_offsets(line_repeat)
        offsets = columns[["dx_A", "dy_A"]].to_numpy()
        shift = np.array([self.valley_spacing, 0.0])
        rows = []
        for i, atom_id in enumerate(columns.atom_id):
            distance = np.linalg.norm(offsets - (offsets[i] - shift), axis=1)
            source = int(np.argmin(distance))
            if distance[source] > tolerance:
                continue
            source_id = int(columns.atom_id.iloc[source])
            if atom_id not in u.index and source_id not in u.index:
                continue
            u_here, u_shifted = u.get(atom_id, 0.0), u.get(source_id, 0.0)
            rows.append({"atom_id": int(atom_id), "source_atom": source_id,
                         "dx_A": offsets[i, 0], "dy_A": offsets[i, 1], "r_A": float(np.hypot(*offsets[i])),
                         "U_eV": u_here, "U_shifted_eV": u_shifted, "dU_eV": u_shifted - u_here,
                         "inside_map": bool(atom_id in u.index and source_id in u.index)})
        frame = pd.DataFrame(rows)
        if save:
            frame.to_csv(self.path(f"{self.host}_{_solute(site_energies)}_delta_u.csv"), index=False)
        return frame

    def delta_u_direct(self, solute: str, atom_ids: Iterable[int], *,
                       line_repeat: int | None = None) -> pd.DataFrame:
        """``dU`` at ``atom_ids`` from calculations with the dipole moved one valley.

        For a solute on column ``i``, ``U`` with the core shifted by ``+a`` is
        ``U(x_i - a, y_j)``, so ``dU_i = E_int(valley 1) - E_int(valley 0)``.
        The reference terms are the same for both and cancel. Both cores of
        the dipole move, but the second one is far from the solute and its
        valley change costs nothing in the pure host.
        """
        rows = []
        for atom_id in atom_ids:
            atom_id = int(atom_id)
            here = self.substitutional(solute, [atom_id], line_repeat=line_repeat, label=f"direct_{atom_id}")
            moved = self.substitutional(solute, [atom_id], line_repeat=line_repeat, label=f"direct_{atom_id}",
                                        valley=1)
            rows.append({"atom_id": atom_id, "U_eV": here["E_int_eV_per_solute"],
                         "U_shifted_eV": moved["E_int_eV_per_solute"],
                         "dU_direct_eV": moved["E_int_eV_per_solute"] - here["E_int_eV_per_solute"],
                         "core_ok": _as_bool(here.get("core_ok")) and _as_bool(moved.get("core_ok"))})
        return pd.DataFrame(rows)

    def compare_delta_u(self, solute: str, site_energies: pd.DataFrame, atom_ids: Iterable[int], *,
                        line_repeat: int | None = None) -> pd.DataFrame:
        """Lattice-mapped and direct ``dU`` side by side; logs the largest difference."""
        lattice = self.delta_u_lattice(site_energies, line_repeat=line_repeat).set_index("atom_id")
        direct = self.delta_u_direct(solute, atom_ids, line_repeat=line_repeat)
        direct["dU_lattice_eV"] = [lattice["dU_eV"].get(atom_id, np.nan) for atom_id in direct.atom_id]
        direct["difference_eV"] = direct["dU_direct_eV"] - direct["dU_lattice_eV"]
        direct.to_csv(self.path(f"{self.host}_{solute}_delta_u_check.csv"), index=False)
        return direct

    @staticmethod
    def delta_u_collective(delta_u: pd.DataFrame, r_cut: float | None = None) -> float:
        """``dU_coll = [sum_ij dU_ij^2]^(1/2)`` in eV, optionally only columns with ``r <= r_cut``."""
        values = delta_u["dU_eV"] if r_cut is None else delta_u.loc[delta_u["r_A"] <= r_cut, "dU_eV"]
        return float(np.sqrt(np.sum(np.square(values))))

    def shell_convergence(self, site_energies: pd.DataFrame, *, line_repeat: int | None = None) -> pd.DataFrame:
        """``dU_coll`` when ``U`` is truncated after shell 1, 2, ... of the map.

        Uses the calculated map only: the columns beyond a shell are set to
        ``U = 0`` before mapping.
        """
        rows = []
        for shell in sorted(site_energies["shell"].unique()):
            subset = site_energies[site_energies["shell"] <= shell]
            delta_u = self.delta_u_lattice(subset, line_repeat=line_repeat, save=False)
            rows.append({"shells": int(shell), "r_cut_A": float(subset["r_A"].max()),
                         "dU_coll_eV": self.delta_u_collective(delta_u)})
        frame = pd.DataFrame(rows)
        frame.to_csv(self.path(f"{self.host}_{_solute(site_energies)}_shell_convergence.csv"), index=False)
        return frame

    # ------------------------------------------------------------------ random alloy (route B)
    def random_alloy_valley_energies(self, composition: dict[str, float], *, n_configs: int = 50,
                                     seed: int = 0, line_repeat: int | None = None) -> pd.DataFrame:
        """Energy change when the dipole glides one valley in random alloy cells.

        For each seed, the same random decoration is applied to the relaxed
        pure-host dipole at valley 0 and at valley 1 (identical cell and atom
        order), and both are relaxed at fixed cell. Both cores move, so
        ``dE_eV = E(valley 1) - E(valley 0)`` holds the contributions of two
        dislocations; ``dE_per_core_eV`` is half of it. Use the alloy lattice
        and elastic constants (``lattice_constant=``, ``elastic_constants=``)
        when constructing the workflow. Rows are appended to
        ``{host}_random_{label}_{L}b.csv`` and reused on restart.
        """
        from atomdefectkit.alloy_bulk import normalize_composition, species_counts

        fractions = normalize_composition(composition)
        cells = [self.prepare(line_repeat, valley) for valley in (0, 1)]
        label = "".join(f"{element}{100 * value:g}" for element, value in fractions.items())
        length = cells[0]["line_repeat"]
        path = self.path(f"{self.host}_random_{label}_{length}b.csv")
        done = pd.read_csv(path) if Path(path).is_file() else pd.DataFrame()
        rows = done.to_dict("records")
        finished = set(done["seed"]) if len(done) else set()
        counts = species_counts(fractions, len(cells[0]["base"]))
        for k in range(n_configs):
            config_seed = seed + k
            if config_seed in finished:
                continue
            symbols = np.concatenate([[element] * count for element, count in counts.items()])
            np.random.default_rng(config_seed).shuffle(symbols)
            energies, checks = [], []
            for valley, cell in enumerate(cells):
                atoms = cell["dislocation"].copy()
                atoms.set_chemical_symbols(list(symbols))
                logfile = f"random_{label}_{length}b_s{config_seed}_v{valley}.log"
                relaxed, energy, max_force = self._relax(atoms, logfile)
                energies.append(energy)
                checks.append({**self.check_core(cell, relaxed), "max_force": max_force})
            rows.append({"seed": config_seed, "line_repeat": length, "E_valley0_eV": energies[0],
                         "E_valley1_eV": energies[1], "dE_eV": energies[1] - energies[0],
                         "dE_per_core_eV": 0.5 * (energies[1] - energies[0]),
                         "core_ok": checks[0]["core_ok"] and checks[1]["core_ok"],
                         "core_shift_valley0_A": checks[0]["core_shift_A"],
                         "core_shift_valley1_A": checks[1]["core_shift_A"],
                         "max_force_eVA": max(check["max_force"] for check in checks)})
            pd.DataFrame(rows).to_csv(path, index=False)
        return pd.DataFrame(rows)

    @staticmethod
    def delta_ep_from_random(frame: pd.DataFrame, *, n_bootstrap: int = 2000, seed: int = 0) -> dict:
        """``dE_p = std(dE_per_core) / (L/b)^(1/2)`` with a bootstrap 95 % interval.

        ``dE_per_core`` is ``dE/2`` (both cores move). If the two cores sample
        independent environments the per-core spread is ``std(dE)/sqrt(2)``
        instead; that value is reported as ``dE_p_independent_eV``.
        """
        values = frame["dE_per_core_eV"].to_numpy()
        length = float(frame["line_repeat"].iloc[0])
        rng = np.random.default_rng(seed)
        samples = rng.choice(values, size=(n_bootstrap, len(values)), replace=True).std(axis=1, ddof=1)
        scale = 1.0 / np.sqrt(length)
        spread = values.std(ddof=1)
        return {"n_configs": len(values), "line_repeat": int(length), "dE_p_eV": float(spread * scale),
                "dE_p_ci95_eV": [float(np.percentile(samples, 2.5) * scale),
                                 float(np.percentile(samples, 97.5) * scale)],
                "dE_p_independent_eV": float(np.sqrt(2.0) * spread * scale),
                "n_core_not_ok": int((~frame["core_ok"].astype(str).str.lower().eq("true")).sum())}
