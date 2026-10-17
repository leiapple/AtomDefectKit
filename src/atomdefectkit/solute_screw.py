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
