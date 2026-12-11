"""Traction-separation workflows and helpers."""

from __future__ import annotations

import warnings

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from ase import Atom, Atoms
from ase.io import write
from matplotlib.colors import Normalize

from atomdefectkit import plotting
from atomdefectkit.materials.base import as_integer_triplet
from atomdefectkit.materials.bcc import BCC_SURFACE_H_SITES
from atomdefectkit.results import (
    TractionSeparationCurve,
    TractionSeparationResult,
    _integrate_trapezoid,
)
from atomdefectkit.units import EV_PER_A3_TO_GPA, GPA_A_TO_J_PER_M2
from atomdefectkit.utils.deprecation import renamed_kwargs
from atomdefectkit.utils.optimizers import normalize_optimizer_name, relax
from atomdefectkit.utils.paths import CalculatorWorkflow
from atomdefectkit.utils.slabs import build_repeated_slab, build_surface_slab


class TractionSeparationWorkflow(CalculatorWorkflow):
    """Build and analyze traction-separation curves for pure and adsorbate-decorated slabs."""

    def __init__(
        self,
        atoms,
        calculator,
        surface_index=None,
        repeat=(3, 3, 16),
        working_dir=".",
        optimizer="FIRE",
        adsorbate: str = "H",
        adsorption_sites=None,
    ) -> None:
        """Initialize the traction-separation workflow.

        Args:
            atoms: Reference bulk or slab structure.
            calculator: ASE-compatible calculator used for all energy evaluations.
            surface_index: Optional surface Miller index, e.g. ``(1, 0, 0)``.
                When omitted, the input ``atoms`` are assumed to already
                define the desired slab orientation.
            repeat: Supercell repetition counts along the three slab directions.
            working_dir: Directory where trajectories, logs, text files, and plots are saved.
            optimizer: Geometry optimizer label. Supported values are ``FIRE``,
                ``BFGS``, ``LBFGS``, and ``SciPyFminCG``.
            adsorbate: Chemical symbol of the adsorbate used in coverage scans.
            adsorption_sites: Adsorption sites in one in-plane slab cell, as
                ``(u, v, w, "top" | "bottom")`` fractional coordinates; ``w``
                is shifted by ``+eps`` for top and ``-eps`` for bottom sites.
                Defaults to the BCC tetrahedral H sites.

        Raises:
            ValueError: If an optimizer is not one of the supported names or
                ``surface_index`` is not a non-zero integer triplet.
        """
        self.atoms = atoms
        self.calculator = calculator
        self.surface_index = surface_index
        self.repeat = repeat
        self.init_working_dir(working_dir)
        self.optimizer = normalize_optimizer_name(optimizer)
        if self.surface_index is not None:
            self.surface_index = as_integer_triplet(self.surface_index, "surface_index")
        self.adsorbate = adsorbate
        self.adsorption_sites = tuple(BCC_SURFACE_H_SITES if adsorption_sites is None else adsorption_sites)

    def generate_tetra_sites(self, cell: np.ndarray, nx: int, ny: int, eps: float = 1e-3):
        """Tile ``self.adsorption_sites`` across the in-plane supercell.

        Args:
            cell: Simulation cell used for the slab.
            nx: Number of repeats along the first in-plane direction.
            ny: Number of repeats along the second in-plane direction.
            eps: Small z offset that places sites just above or below the centre plane.

        Returns:
            list[dict]: Site records containing positions, layer labels, and tile indices.
        """
        base_sites = [
            (u, v, w + (eps if layer == "top" else -eps), layer) for u, v, w, layer in self.adsorption_sites
        ]
        sites = []
        for ix in range(nx):
            for iy in range(ny):
                for site_id, (u, v, w, layer) in enumerate(base_sites):
                    u_frac = (ix + (u % 1.0)) / nx
                    v_frac = (iy + (v % 1.0)) / ny
                    cart = u_frac * cell[0] + v_frac * cell[1] + w * cell[2]
                    sites.append(
                        {
                            "pos": cart,
                            "layer": layer,
                            "ix": ix,
                            "iy": iy,
                            "site_id": site_id,
                        }
                    )
        return sites

    def build_slab(self):
        """Build the slab used for traction-separation scans.

        Returns:
            ase.Atoms: Repeated and centered slab structure.
        """
        if self.surface_index is None:
            slab = build_repeated_slab(self.atoms, repeat=self.repeat, vacuum=0.0, center_axis=2)
        else:
            slab = build_surface_slab(
                self.atoms,
                self.surface_index,
                layers=self.repeat[2],
                repeat=(self.repeat[0], self.repeat[1], 1),
                vacuum=0.0,
                center_axis=2,
            )
        return slab

    @staticmethod
    def make_gap_from_base(slab, vac):
        """Open a cleavage gap by extending the cell and shifting the top half.

        Args:
            slab: Reference slab structure.
            vac: Gap opening distance in Angstrom.

        Returns:
            ase.Atoms: Copied structure with the imposed opening displacement.
        """
        shifted = slab.copy()
        z = shifted.positions[:, 2]
        zmid = shifted.get_cell()[2][2] / 2.0
        top_mask = z >= zmid

        cell = shifted.get_cell()
        cell[2, 2] += vac
        shifted.set_cell(cell, scale_atoms=False)
        shifted.positions[top_mask, 2] += vac
        return shifted

    @staticmethod
    def surface_area_from_atoms(atoms):
        """Compute the in-plane surface area from the first two cell vectors.

        Args:
            atoms: Structure providing the simulation cell.

        Returns:
            float: In-plane area in Angstrom squared.
        """
        cell = atoms.get_cell()
        return np.linalg.norm(np.cross(cell[0], cell[1]))

    @staticmethod
    def _compute_traction_curve(seps, energies, areas):
        """Convert sampled separation energies into midpoint tractions.

        Args:
            seps: Separation distances in Angstrom.
            energies: Total energies in eV.
            areas: Surface areas in Angstrom squared.

        Returns:
            tuple[np.ndarray, np.ndarray]: Midpoint separations and tractions in GPa.
        """
        seps = np.asarray(seps, dtype=float)
        energies = np.asarray(energies, dtype=float)
        areas = np.asarray(areas, dtype=float)
        sepas = 0.5 * (seps[1:] + seps[:-1])
        area_avg = 0.5 * (areas[1:] + areas[:-1])
        tracs = EV_PER_A3_TO_GPA * np.diff(energies) / (area_avg * np.diff(seps))
        return sepas, tracs

    @staticmethod
    def count_surface_adsorbates(atoms, z_tol=1.6, adsorbate="H"):
        """Count adsorbate atoms associated with the top and bottom free surfaces.

        Args:
            atoms: Structure containing host and adsorbate atoms.
            z_tol: Distance cutoff used to assign adsorbate atoms to a surface.
            adsorbate: Chemical symbol of the adsorbate.

        Returns:
            tuple[int, int]: Number of H atoms on the top and bottom surfaces.
        """
        pos = atoms.get_positions()
        z = pos[:, 2]
        symbols = atoms.get_chemical_symbols()
        zmid = atoms.get_cell()[2, 2] / 2.0

        host_idx = [i for i, symbol in enumerate(symbols) if symbol != adsorbate]
        z_host = z[host_idx]
        bottom_surface_z = z_host[z_host < zmid].max()
        top_surface_z = z_host[z_host > zmid].min()

        n_bottom = 0
        n_top = 0
        for i, symbol in enumerate(symbols):
            if symbol != adsorbate:
                continue
            dz_bottom = z[i] - bottom_surface_z
            dz_top = top_surface_z - z[i]
            if 0.0 <= dz_bottom <= z_tol:
                n_bottom += 1
            elif 0.0 <= dz_top <= z_tol:
                n_top += 1
        return n_top, n_bottom

    @classmethod
    def count_surface_H(cls, atoms, z_tol=1.6, adsorbate="H"):  # noqa: N802 - deprecated alias keeps its name
        """Deprecated alias of :meth:`count_surface_adsorbates`."""
        warnings.warn(
            "count_surface_H is deprecated; use count_surface_adsorbates",
            DeprecationWarning,
            stacklevel=2,
        )
        return cls.count_surface_adsorbates(atoms, z_tol=z_tol, adsorbate=adsorbate)

    @renamed_kwargs(nH="n_adsorbates", steps="max_steps")
    def relax_base_structure(
        self,
        atoms,
        n_adsorbates,
        fmax_cell=1e-3,
        fmax_atoms=1e-2,
        max_steps=200000,
        optimizer=None,
        cell_optimizer="SciPyFminCG",
    ):
        """Run the two-stage relaxation used before opening traction-separation gaps.

        Args:
            atoms: H-decorated slab to relax.
            n_adsorbates: Initial number of H atoms, used in logfile names.
            fmax_cell: Force threshold for the cell relaxation stage.
            fmax_atoms: Force threshold for the atomic relaxation stage.
            max_steps: Maximum steps for each optimizer.
            optimizer: Optional atomic optimizer label for this relaxation call.
            cell_optimizer: Optional ``UnitCellFilter`` optimizer label for this
                relaxation call.

        Returns:
            ase.Atoms: Relaxed slab.
        """
        optimizer = normalize_optimizer_name(optimizer or self.optimizer)
        cell_optimizer = normalize_optimizer_name(cell_optimizer)

        relax(
            atoms,
            self.calculator,
            optimizer=cell_optimizer,
            fmax=fmax_cell,
            steps=max_steps,
            logfile=self.path(f"{cell_optimizer.lower()}_box_relax_H{n_adsorbates}.log"),
            cell_filter="unitcell",
        )
        relax(
            atoms,
            optimizer=optimizer,
            fmax=fmax_atoms,
            steps=max_steps,
            logfile=self.path(f"{optimizer.lower()}_relax_H{n_adsorbates}.log"),
        )
        atoms.set_constraint()
        return atoms

    @renamed_kwargs(nH="n_adsorbates")
    def add_hydrogen_sites(self, slab, n_adsorbates, top_sites, bot_sites):
        """Populate the slab with symmetric H coverages on the two free surfaces.

        Args:
            slab: Reference slab without H.
            n_adsorbates: Total number of H atoms to add; must be even.
            top_sites: Candidate adsorption sites on the top surface.
            bot_sites: Candidate adsorption sites on the bottom surface.

        Returns:
            ase.Atoms: Copied slab decorated with H atoms.
        """
        if n_adsorbates % 2:
            raise ValueError(f"n_adsorbates must be even so both surfaces get the same coverage, got {n_adsorbates}.")
        struct = slab.copy()
        k_each = n_adsorbates // 2
        chosen_top = top_sites[:k_each]
        chosen_bot = bot_sites[:k_each]
        for site in chosen_top + chosen_bot:
            struct.append(Atom(self.adsorbate, position=site["pos"]))
        return struct

    def _scan_separation_curve(self, base, label, separations, write_xyz=True):
        """Evaluate one traction-separation curve for a prepared base slab.

        Args:
            base: Relaxed reference slab before opening the separation gap.
            label: Short label used in trajectory and logfile names.
            separations: Separation distances used to open the cleavage gap.
            write_xyz: Whether to save an ``extxyz`` trajectory for the scan.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]:
            sampled separations, energies, and surface areas.
        """
        base_area = self.surface_area_from_atoms(base)
        energies = []
        seps = []
        areas = []
        frames = []

        for step_idx, vac in enumerate(separations):
            geom = self.make_gap_from_base(base, vac)
            geom.calc = self.calculator
            energy = geom.get_potential_energy()

            energies.append(energy)
            seps.append(vac)
            areas.append(base_area)
            if write_xyz:
                frame = Atoms(
                    numbers=geom.get_atomic_numbers(),
                    positions=geom.get_positions(),
                    cell=geom.get_cell(),
                    pbc=geom.get_pbc(),
                )
                frame.info["vacuum_gap_Ang"] = float(vac)
                frame.info["frame_index"] = int(step_idx)
                frames.append(frame)

        if write_xyz:
            traj_name = self.path(f"trajectory_{label}.extxyz")
            write(traj_name, frames, format="extxyz")

        return np.array(seps), np.array(energies), np.array(areas)

    @renamed_kwargs(vacuum_values="separations")
    def run_pure_separation(
        self,
        separations,
        write_xyz=True,
        optimizer=None,
        cell_optimizer="SciPyFminCG",
    ):
        """Run a traction-separation calculation for the pure metal slab.

        Args:
            separations: Separation distances used to open the cleavage gap.
            write_xyz: Whether to save an ``extxyz`` trajectory for the scan.
            optimizer: Optional atomic optimizer label for the base relaxation.
            cell_optimizer: ``UnitCellFilter`` optimizer label for the base relaxation.

        Returns:
            TractionSeparationResult: Energies, midpoint tractions (GPa), peak
            traction and the surface energy from the traction integral.
        """
        slab = self.build_slab()
        base = self.relax_base_structure(
            slab,
            n_adsorbates=0,
            optimizer=optimizer,
            cell_optimizer=cell_optimizer,
        )
        seps, energies, areas = self._scan_separation_curve(
            base,
            label="pure",
            separations=separations,
            write_xyz=write_xyz,
        )
        mid_seps, tractions = self._compute_traction_curve(seps, energies, areas)
        return TractionSeparationResult(
            separations=seps,
            energies=energies,
            area=float(areas[0]),
            midpoint_separations=np.insert(mid_seps, 0, 0.0),
            tractions=np.insert(tractions, 0, 0.0),
        )

    @renamed_kwargs(nH_list="coverages", vacuum_values="separations")
    def run_h_separation(
        self,
        coverages,
        separations,
        eps=1e-3,
        z_tol=1.6,
        write_xyz=True,
        optimizer=None,
        cell_optimizer="SciPyFminCG",
    ):
        """Run traction-separation scans across a list of H coverages.

        Args:
            coverages: Iterable of H counts to scan.
            separations: Separation distances used to open the cleavage gap.
            eps: Small z offset used when generating adsorption sites.
            z_tol: Distance cutoff used when counting surface H atoms.
            write_xyz: Whether to save an ``extxyz`` trajectory for each coverage.
            optimizer: Optional atomic optimizer label for each base relaxation.
            cell_optimizer: ``UnitCellFilter`` optimizer label for each base relaxation.

        Returns:
            dict: Raw TS curves, averaged metrics, effective coverage values,
            and output file paths for the completed scan.
        """
        slab = self.build_slab()
        nx, ny, _ = self.repeat
        all_sites = self.generate_tetra_sites(slab.get_cell(), nx=nx, ny=ny, eps=eps)
        top_sites = [site for site in all_sites if site["layer"] == "top"]
        bot_sites = [site for site in all_sites if site["layer"] == "bottom"]

        ts_data = {n_adsorbates: {"x": None, "ys": []} for n_adsorbates in coverages}
        effective_cov = {}
        manifest = ["# n_adsorbates\tvacuum_A\n"]

        for n_adsorbates in coverages:
            base = self.add_hydrogen_sites(slab, n_adsorbates, top_sites, bot_sites)
            base = self.relax_base_structure(
                base,
                n_adsorbates=n_adsorbates,
                optimizer=optimizer,
                cell_optimizer=cell_optimizer,
            )
            seps_arr, eners_arr, areas_arr = self._scan_separation_curve(
                base,
                label=f"H{n_adsorbates}",
                separations=separations,
                write_xyz=write_xyz,
            )
            for vac in seps_arr:
                manifest.append(f"{n_adsorbates}\t{vac:.6f}\n")
            n_top, n_bottom = self.count_surface_adsorbates(base, z_tol=z_tol, adsorbate=self.adsorbate)
            effective_cov[n_adsorbates] = n_top + n_bottom
            mid_seps, tracs = self._compute_traction_curve(seps_arr, eners_arr, areas_arr)
            mid_seps = np.insert(mid_seps, 0, 0.0)
            tracs = np.insert(tracs, 0, 0.0)

            if ts_data[n_adsorbates]["x"] is None:
                ts_data[n_adsorbates]["x"] = mid_seps
            elif not np.allclose(ts_data[n_adsorbates]["x"], mid_seps):
                raise RuntimeError("Midpoint separations differ between H coverages.")
            ts_data[n_adsorbates]["ys"].append(tracs)

        manifest_path = self.path("manifest_all_seeds.txt")
        with open(manifest_path, "w", encoding="utf-8") as file:
            file.writelines(manifest)

        n_sorted = sorted(coverages)
        n_max_surface = 2 * len(top_sites)
        theta_eff = {}
        gamma_data = {}
        sigma_max = {}
        mean_ts = {}
        std_ts = {}

        for n_adsorbates in n_sorted:
            x = ts_data[n_adsorbates]["x"]
            ys = np.vstack(ts_data[n_adsorbates]["ys"])
            mean_y = ys.mean(axis=0)
            std_y = ys.std(axis=0)
            mean_ts[n_adsorbates] = mean_y
            std_ts[n_adsorbates] = std_y

            n_surface = effective_cov.get(n_adsorbates, 0)
            theta = n_surface / n_max_surface
            theta_eff[n_adsorbates] = theta

            area_GPa_A = _integrate_trapezoid(mean_y, x)
            gamma_data[n_adsorbates] = area_GPa_A * GPA_A_TO_J_PER_M2 / 2.0
            sigma_max[n_adsorbates] = mean_y.max()

        results = {
            "ts_data": ts_data,
            "effective_cov": effective_cov,
            "theta_eff": theta_eff,
            "gamma_data": gamma_data,
            "sigma_max": sigma_max,
            "mean_ts": mean_ts,
            "std_ts": std_ts,
            "nH_sorted": n_sorted,
            "manifest_path": manifest_path,
        }
        self._write_outputs(results)
        return results

    def _write_outputs(self, results):
        """Write text summaries and plots for a completed H-coverage scan.

        Args:
            results: Results dictionary returned by ``run_h_separation``.
        """
        ts_txt = self.path("TS_curves_with_effective_coverage.txt")
        with open(ts_txt, "w", encoding="utf-8") as file:
            file.write("# theta_eff  nH_init  nH_surface  sep_A  mean_stress_GPa  std_stress_GPa\n")
            for n_adsorbates in results["nH_sorted"]:
                theta = results["theta_eff"][n_adsorbates]
                n_surface = results["effective_cov"].get(n_adsorbates, 0)
                x = results["ts_data"][n_adsorbates]["x"]
                mean_y = results["mean_ts"][n_adsorbates]
                std_y = results["std_ts"][n_adsorbates]
                for sep, mean_val, std_val in zip(x, mean_y, std_y, strict=True):
                    file.write(
                        f"{theta:8.5f}  {n_adsorbates:3d}  {n_surface:3d}  "
                        f"{sep:10.5f}  {mean_val:12.6f}  {std_val:12.6f}\n"
                    )
                file.write("\n")

        gamma_txt = self.path("surface_energy_from_TS_all_seeds.txt")
        with open(gamma_txt, "w", encoding="utf-8") as file:
            file.write("# theta_eff  nH_init  nH_surface  gamma_J_per_m2\n")
            for n_adsorbates in results["nH_sorted"]:
                theta = results["theta_eff"][n_adsorbates]
                n_surface = results["effective_cov"].get(n_adsorbates, 0)
                gamma = results["gamma_data"][n_adsorbates]
                file.write(f"{theta:8.5f}  {n_adsorbates:3d}  {n_surface:3d}  {gamma:.8f}\n")

        theta_sigma_txt = self.path("theta_sigma_max.txt")
        with open(theta_sigma_txt, "w", encoding="utf-8") as file:
            file.write("# theta_eff  nH_init  nH_surface  sigma_max_GPa\n")
            for n_adsorbates in results["nH_sorted"]:
                theta = results["theta_eff"][n_adsorbates]
                n_surface = results["effective_cov"].get(n_adsorbates, 0)
                sigma = results["sigma_max"][n_adsorbates]
                file.write(f"{theta:8.5f}  {n_adsorbates:3d}  {n_surface:3d}  {sigma:12.6f}\n")

        n_sorted = results["nH_sorted"]

        fig, ax = plt.subplots(figsize=(7, 5.5))
        cmap = plt.get_cmap("viridis")
        norm = Normalize(vmin=0.0, vmax=1.0)

        for n_adsorbates in n_sorted:
            x = results["ts_data"][n_adsorbates]["x"]
            mean_y = results["mean_ts"][n_adsorbates]
            std_y = results["std_ts"][n_adsorbates]
            color = cmap(norm(results["theta_eff"][n_adsorbates]))
            ax.plot(x, mean_y, lw=2.0, marker="v", color=color)
            ax.fill_between(x, mean_y - std_y, mean_y + std_y, color=color, alpha=0.2)

        xmin = min(results["ts_data"][n_adsorbates]["x"].min() for n_adsorbates in n_sorted)
        xmax = max(results["ts_data"][n_adsorbates]["x"].max() for n_adsorbates in n_sorted)
        xx = np.linspace(xmin, xmax, 200)
        ax.plot(xx, np.zeros_like(xx), "k-", lw=1.0, alpha=0.5)
        ax.set_xlabel("Separation distance (Å)")
        ax.set_ylabel("Normal stress (GPa)")
        ax.set_title("TS curves with effective H coverage", fontsize=12)
        ax.set_xlim(left=0.0)
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label(r"Effective surface H coverage $\theta$")
        fig.tight_layout()
        fig.savefig(self.path("ts_curves_H_colorbar_effcov.png"), dpi=300)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5.0))
        thetas = np.array([results["theta_eff"][n_adsorbates] for n_adsorbates in n_sorted])
        gammas = np.array([results["gamma_data"][n_adsorbates] for n_adsorbates in n_sorted])
        colors = plt.get_cmap("viridis")(thetas)
        ax.bar(thetas, gammas, width=0.03, color=colors, edgecolor="black")
        for theta, gamma in zip(thetas, gammas, strict=True):
            ax.text(theta, gamma, f"{gamma:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(thetas, [f"{theta:.2f}" for theta in thetas])
        ax.set_xlabel(r"Effective H coverage $\theta$")
        ax.set_ylabel("Surface energy (J/m²)")
        ax.set_title("Surface energy from TS integration vs effective coverage", fontsize=12)
        fig.tight_layout()
        fig.savefig(self.path("surface_energy_bar_theta.png"), dpi=300)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        sigma_vals = np.array([results["sigma_max"][n_adsorbates] for n_adsorbates in n_sorted])
        ax.plot(thetas, sigma_vals, marker="o", linestyle="-")
        ax.set_xlabel(r"Effective H coverage $\theta$")
        ax.set_ylabel(r"Maximum normal stress $\sigma_\mathrm{max}$ (GPa)")
        ax.set_title(r"$\theta$-$\sigma_\mathrm{max}$ relation from TS curves", fontsize=12)
        fig.tight_layout()
        fig.savefig(self.path("theta_vs_sigma_max.png"), dpi=300)
        plt.close(fig)

    @staticmethod
    def save_pure_separation(results: TractionSeparationResult, path) -> str:
        """Write the midpoint traction curve as ``separation,traction`` CSV (Angstrom, GPa).

        The columns match the packaged reference files.

        Args:
            results: Result returned by :meth:`run_pure_separation`.
            path: Output CSV path.

        Returns:
            str: The saved path.
        """
        return results.to_csv(path)

    def plot_pure_separation(
        self, results: TractionSeparationResult, save_name="pure_traction_separation.png", label=None
    ) -> str:
        """Plot traction against separation for a pure-slab run.

        To overlay other curves, such as reference data, call
        :func:`atomdefectkit.plotting.plot_traction_separation` with a mapping.

        Args:
            results: Result returned by :meth:`run_pure_separation`.
            save_name: Output figure name inside ``working_dir``.
            label: Optional legend label.

        Returns:
            str: Path to the saved figure.
        """
        curve = (results.midpoint_separations, results.tractions)
        return plotting.plot_traction_separation({label: curve} if label else curve, self.path(save_name))

    def plot_h_separation(self, results, save_name="h_traction_separation.png") -> str:
        """Plot stress versus separation for H-decorated traction-separation runs.

        Args:
            results: Results dictionary returned by ``run_h_separation``.
            save_name: Output figure name saved inside ``working_dir``.

        Returns:
            str: Path to the saved figure.
        """
        curves = {
            f"nH={n}": (np.asarray(results["ts_data"][n]["x"]), np.asarray(results["mean_ts"][n]))
            for n in results["nH_sorted"]
        }
        return plotting.plot_traction_separation(curves, self.path(save_name), title="Traction-Separation Curves")


__all__ = ["TractionSeparationCurve", "TractionSeparationWorkflow"]
