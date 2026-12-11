"""Traction-separation workflows and helpers."""

from __future__ import annotations

import warnings

import numpy as np
from ase import Atom, Atoms
from ase.io import write

from atomdefectkit import plotting
from atomdefectkit.materials.base import as_integer_triplet
from atomdefectkit.materials.bcc import BCC_SURFACE_TETRAHEDRAL_SITES
from atomdefectkit.results import (
    TractionSeparationCurve,
    TractionSeparationResult,
    midpoint_tractions,
    surface_energy_from_tractions,
)
from atomdefectkit.utils.deprecation import renamed_kwargs
from atomdefectkit.utils.optimizers import normalize_optimizer_name, relax
from atomdefectkit.utils.paths import CalculatorWorkflow
from atomdefectkit.utils.slabs import build_repeated_slab, build_surface_slab


class TractionSeparationWorkflow(CalculatorWorkflow):
    """Build and analyze traction-separation curves for pure and adsorbate-decorated slabs."""

    @renamed_kwargs(surface_index="miller")
    def __init__(
        self,
        atoms,
        calculator,
        miller=None,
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
            miller: Optional surface Miller index, e.g. ``(1, 0, 0)``.
                When omitted, the input ``atoms`` are assumed to already
                define the desired slab orientation.
            repeat: Supercell repetition counts along the three slab directions.
            working_dir: Directory where trajectories, logs, text files, and plots are saved.
            optimizer: Geometry optimizer label. Supported values are ``FIRE``,
                ``BFGS``, ``LBFGS``, and ``SciPyFminCG``.
            adsorbate: Chemical symbol of the adsorbate used in coverage scans,
                e.g. ``"H"``, ``"O"`` or ``"He"``.
            adsorption_sites: Adsorption sites in one in-plane slab cell, as
                ``(u, v, w, "top" | "bottom")`` fractional coordinates; ``w``
                is shifted by ``+eps`` for top and ``-eps`` for bottom sites.
                Defaults to the BCC tetrahedral H sites.

        Raises:
            ValueError: If an optimizer is not one of the supported names or
                ``miller`` is not a non-zero integer triplet.
        """
        self.atoms = atoms
        self.calculator = calculator
        self.miller = miller
        self.repeat = repeat
        self.init_working_dir(working_dir)
        self.optimizer = normalize_optimizer_name(optimizer)
        if self.miller is not None:
            self.miller = as_integer_triplet(self.miller, "miller")
        self.adsorbate = adsorbate
        self.adsorption_sites = tuple(BCC_SURFACE_TETRAHEDRAL_SITES if adsorption_sites is None else adsorption_sites)

    @property
    def surface_index(self):
        """Deprecated alias of :attr:`miller`."""
        warnings.warn("surface_index is deprecated; use miller", DeprecationWarning, stacklevel=2)
        return self.miller

    def generate_tetra_sites(self, cell: np.ndarray, nx: int, ny: int, eps: float = 1e-3):
        """Deprecated alias of :meth:`generate_adsorption_sites`."""
        warnings.warn(
            "generate_tetra_sites is deprecated; use generate_adsorption_sites", DeprecationWarning, stacklevel=2
        )
        return self.generate_adsorption_sites(cell, nx, ny, eps=eps)

    def generate_adsorption_sites(self, cell: np.ndarray, nx: int, ny: int, eps: float = 1e-3):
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
        if self.miller is None:
            slab = build_repeated_slab(self.atoms, repeat=self.repeat, vacuum=0.0, center_axis=2)
        else:
            slab = build_surface_slab(
                self.atoms,
                self.miller,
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
    def count_surface_adsorbates(atoms, z_tol=1.6, adsorbate="H"):
        """Count adsorbate atoms associated with the top and bottom free surfaces.

        Args:
            atoms: Structure containing host and adsorbate atoms.
            z_tol: Distance cutoff used to assign adsorbate atoms to a surface.
            adsorbate: Chemical symbol of the adsorbate.

        Returns:
            tuple[int, int]: Number of adsorbates on the top and bottom surfaces.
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
        tag=None,
    ):
        """Run the two-stage relaxation used before opening traction-separation gaps.

        Args:
            atoms: Adsorbate-decorated slab to relax.
            n_adsorbates: Number of adsorbates placed; used in logfile names
                when ``tag`` is not given.
            fmax_cell: Force threshold for the cell relaxation stage.
            fmax_atoms: Force threshold for the atomic relaxation stage.
            max_steps: Maximum steps for each optimizer. The default is large
                because the cell stage with ``SciPyFminCG`` converges slowly to the
                tight ``fmax_cell``; the run stops earlier once converged.
            optimizer: Optional atomic optimizer label for this relaxation call.
            cell_optimizer: Optional ``UnitCellFilter`` optimizer label for this
                relaxation call.
            tag: Logfile tag; defaults to ``<adsorbate><n_adsorbates>``, e.g. ``H4``.

        Returns:
            ase.Atoms: Relaxed slab.
        """
        tag = tag or f"{self.adsorbate}{n_adsorbates}"
        optimizer = normalize_optimizer_name(optimizer or self.optimizer)
        cell_optimizer = normalize_optimizer_name(cell_optimizer)

        relax(
            atoms,
            self.calculator,
            optimizer=cell_optimizer,
            fmax=fmax_cell,
            steps=max_steps,
            logfile=self.path(f"{cell_optimizer.lower()}_box_relax_{tag}.log"),
            cell_filter="unitcell",
        )
        relax(
            atoms,
            optimizer=optimizer,
            fmax=fmax_atoms,
            steps=max_steps,
            logfile=self.path(f"{optimizer.lower()}_relax_{tag}.log"),
        )
        atoms.set_constraint()
        return atoms

    @renamed_kwargs(nH="n_adsorbates")
    def add_adsorbates(self, slab, n_adsorbates, top_sites, bot_sites, rng=None):
        """Place ``n_adsorbates`` adsorbates, half on each free surface.

        Args:
            slab: Reference slab without adsorbates.
            n_adsorbates: Total number of adsorbates to add; must be even.
            top_sites: Candidate adsorption sites on the top surface.
            bot_sites: Candidate adsorption sites on the bottom surface.
            rng: Optional :class:`numpy.random.Generator`. With it, the sites on
                each surface are drawn at random; without it, the first sites
                in the lists are used.

        Returns:
            ase.Atoms: Copied slab decorated with ``self.adsorbate`` atoms.

        Raises:
            ValueError: If ``n_adsorbates`` is odd or larger than the number of sites.
        """
        chosen = self._choose_sites(n_adsorbates, top_sites, bot_sites, rng)
        return self._decorate(slab, chosen, top_sites, bot_sites)

    @renamed_kwargs(nH="n_adsorbates")
    def add_hydrogen_sites(self, slab, n_adsorbates, top_sites, bot_sites):
        """Deprecated alias of :meth:`add_adsorbates`."""
        warnings.warn("add_hydrogen_sites is deprecated; use add_adsorbates", DeprecationWarning, stacklevel=2)
        return self.add_adsorbates(slab, n_adsorbates, top_sites, bot_sites)

    @staticmethod
    def _choose_sites(n_adsorbates, top_sites, bot_sites, rng=None):
        """Return the chosen ``(top_indices, bottom_indices)``, each sorted."""
        if n_adsorbates % 2:
            raise ValueError(f"n_adsorbates must be even so both surfaces get the same coverage, got {n_adsorbates}.")
        k_each = n_adsorbates // 2
        if k_each > min(len(top_sites), len(bot_sites)):
            raise ValueError(
                f"n_adsorbates={n_adsorbates} needs {k_each} sites per surface; "
                f"there are {len(top_sites)} (top) and {len(bot_sites)} (bottom)."
            )
        if rng is None:
            return tuple(range(k_each)), tuple(range(k_each))
        top = tuple(sorted(int(i) for i in rng.choice(len(top_sites), k_each, replace=False)))
        bottom = tuple(sorted(int(i) for i in rng.choice(len(bot_sites), k_each, replace=False)))
        return top, bottom

    def _decorate(self, slab, chosen, top_sites, bot_sites):
        """Return a copy of ``slab`` with adsorbates on the chosen site indices."""
        struct = slab.copy()
        for index in chosen[0]:
            struct.append(Atom(self.adsorbate, position=top_sites[index]["pos"]))
        for index in chosen[1]:
            struct.append(Atom(self.adsorbate, position=bot_sites[index]["pos"]))
        return struct

    def _scan_separation_curve(self, base, label, separations, write_xyz=True):
        """Evaluate one traction-separation curve for a prepared base slab.

        Args:
            base: Relaxed reference slab before opening the separation gap.
            label: Short label used in trajectory and logfile names.
            separations: Separation distances used to open the cleavage gap.
            write_xyz: Whether to save an ``extxyz`` trajectory for the scan.

        Returns:
            tuple[np.ndarray, np.ndarray, float]: Sampled separations
            (Angstrom), energies (eV) and the in-plane area (Angstrom^2), which
            the opening does not change.
        """
        area = float(self.surface_area_from_atoms(base))
        energies = []
        seps = []
        frames = []

        for step_idx, vac in enumerate(separations):
            geom = self.make_gap_from_base(base, vac)
            geom.calc = self.calculator
            energy = geom.get_potential_energy()

            energies.append(energy)
            seps.append(vac)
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

        return np.array(seps), np.array(energies), area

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
        seps, energies, area = self._scan_separation_curve(
            base,
            label="pure",
            separations=separations,
            write_xyz=write_xyz,
        )
        mid_seps, tractions = midpoint_tractions(seps, energies, area)
        return TractionSeparationResult(
            separations=seps,
            energies=energies,
            area=area,
            midpoint_separations=mid_seps,
            tractions=tractions,
        )

    def run_adsorbate_separation(
        self,
        coverages,
        separations,
        seeds=(0, 1, 2),
        eps=1e-3,
        z_tol=1.6,
        write_xyz=True,
        optimizer=None,
        cell_optimizer="SciPyFminCG",
    ):
        """Run traction-separation scans for several adsorbate coverages.

        For each coverage and each seed, ``n / 2`` adsorbates are placed at
        random sites on each free surface (``numpy.random.default_rng(seed)``),
        the slab is relaxed and opened. The tractions are averaged over the
        distinct site arrangements; a coverage whose seeds all give the same
        arrangement (e.g. 0 or all sites filled) is run once.

        Args:
            coverages: Total adsorbate counts to scan; each must be even.
            separations: Separation distances used to open the cleavage gap.
            seeds: Random seeds of the site arrangements per coverage. ``None``
                uses one deterministic arrangement (the first sites).
            eps: Small z offset used when generating adsorption sites.
            z_tol: Distance cutoff used when counting surface adsorbates.
            write_xyz: Whether to save an ``extxyz`` trajectory for each run.
            optimizer: Optional atomic optimizer label for each base relaxation.
            cell_optimizer: ``UnitCellFilter`` optimizer label for each base relaxation.

        Returns:
            dict: ``coverages`` (sorted), and per coverage: ``ts_data`` (``x``
            and one traction array per arrangement in ``ys``), ``seeds_run``,
            ``mean_ts``/``std_ts`` (GPa), ``effective_cov`` (mean number of
            adsorbates within ``z_tol`` of a surface after relaxation),
            ``theta_eff``, ``gamma_data`` (J/m^2) and ``sigma_max`` (GPa); plus
            ``adsorbate`` and ``manifest_path``. ``nH_sorted`` repeats
            ``coverages`` for older scripts.
        """
        slab = self.build_slab()
        nx, ny, _ = self.repeat
        all_sites = self.generate_adsorption_sites(slab.get_cell(), nx=nx, ny=ny, eps=eps)
        top_sites = [site for site in all_sites if site["layer"] == "top"]
        bot_sites = [site for site in all_sites if site["layer"] == "bottom"]

        coverages = sorted(coverages)
        ts_data = {n: {"x": None, "ys": []} for n in coverages}
        surface_counts = {n: [] for n in coverages}
        seeds_run = {n: [] for n in coverages}
        manifest = ["# n_adsorbates\tseed\tvacuum_A\n"]

        for n_adsorbates in coverages:
            arrangements = {}
            for seed in [None] if seeds is None else seeds:
                rng = None if seed is None else np.random.default_rng(seed)
                chosen = self._choose_sites(n_adsorbates, top_sites, bot_sites, rng)
                arrangements.setdefault(chosen, seed)
            for chosen, seed in arrangements.items():
                tag = f"{self.adsorbate}{n_adsorbates}" + ("" if seed is None else f"_seed{seed}")
                base = self._decorate(slab, chosen, top_sites, bot_sites)
                base = self.relax_base_structure(
                    base,
                    n_adsorbates=n_adsorbates,
                    optimizer=optimizer,
                    cell_optimizer=cell_optimizer,
                    tag=tag,
                )
                seps_arr, eners_arr, area = self._scan_separation_curve(
                    base,
                    label=tag,
                    separations=separations,
                    write_xyz=write_xyz,
                )
                manifest.extend(f"{n_adsorbates}\t{seed}\t{vac:.6f}\n" for vac in seps_arr)
                surface_counts[n_adsorbates].append(
                    sum(self.count_surface_adsorbates(base, z_tol=z_tol, adsorbate=self.adsorbate))
                )
                seeds_run[n_adsorbates].append(seed)
                mid_seps, tracs = midpoint_tractions(seps_arr, eners_arr, area)
                if ts_data[n_adsorbates]["x"] is None:
                    ts_data[n_adsorbates]["x"] = mid_seps
                elif not np.allclose(ts_data[n_adsorbates]["x"], mid_seps):
                    raise RuntimeError("Midpoint separations differ between runs of one coverage.")
                ts_data[n_adsorbates]["ys"].append(tracs)

        manifest_path = self.path("manifest_all_seeds.txt")
        with open(manifest_path, "w", encoding="utf-8") as file:
            file.writelines(manifest)

        n_max_surface = len(top_sites) + len(bot_sites)
        results = {
            "adsorbate": self.adsorbate,
            "coverages": coverages,
            "nH_sorted": coverages,
            "ts_data": ts_data,
            "seeds_run": seeds_run,
            "effective_cov": {},
            "theta_eff": {},
            "gamma_data": {},
            "sigma_max": {},
            "mean_ts": {},
            "std_ts": {},
            "manifest_path": manifest_path,
        }
        for n in coverages:
            x = ts_data[n]["x"]
            ys = np.vstack(ts_data[n]["ys"])
            mean_y = ys.mean(axis=0)
            results["mean_ts"][n] = mean_y
            results["std_ts"][n] = ys.std(axis=0)
            results["effective_cov"][n] = float(np.mean(surface_counts[n]))
            results["theta_eff"][n] = results["effective_cov"][n] / n_max_surface
            results["gamma_data"][n] = surface_energy_from_tractions(x, mean_y)
            results["sigma_max"][n] = float(mean_y.max())
        self._write_outputs(results)
        return results

    @renamed_kwargs(nH_list="coverages", vacuum_values="separations")
    def run_h_separation(self, coverages, separations, **kwargs):
        """Deprecated: use :meth:`run_adsorbate_separation`.

        Keeps the old behavior of one deterministic site arrangement per
        coverage unless ``seeds`` is given.
        """
        warnings.warn("run_h_separation is deprecated; use run_adsorbate_separation", DeprecationWarning, stacklevel=2)
        kwargs.setdefault("seeds", None)
        return self.run_adsorbate_separation(coverages, separations, **kwargs)

    def _write_outputs(self, results):
        """Write text summaries and plots for a completed coverage scan.

        Files in ``working_dir``; ``theta_eff`` is the fraction of surface
        adsorption sites occupied after relaxation, ``n_init`` the number of
        adsorbates placed and ``n_surface`` the mean number still within
        ``z_tol`` of a surface:

        * ``TS_curves_with_effective_coverage.txt``: ``theta_eff n_init
          n_surface sep_A mean_stress_GPa std_stress_GPa``, one block per
          coverage; mean and standard deviation over the site arrangements.
        * ``surface_energy_from_TS_all_seeds.txt``: ``theta_eff n_init
          n_surface n_runs gamma_J_per_m2``.
        * ``theta_sigma_max.txt``: ``theta_eff n_init n_surface sigma_max_GPa``.
        * ``manifest_all_seeds.txt``: the coverage, seed and separations of every run.
        * The figures of :func:`atomdefectkit.plotting.plot_coverage_scan`.

        Args:
            results: Results dictionary returned by :meth:`run_adsorbate_separation`.
        """
        def rows():
            for n in results["coverages"]:
                yield n, results["theta_eff"][n], results["effective_cov"][n]

        with open(self.path("TS_curves_with_effective_coverage.txt"), "w", encoding="utf-8") as file:
            file.write("# theta_eff  n_init  n_surface  sep_A  mean_stress_GPa  std_stress_GPa\n")
            for n, theta, n_surface in rows():
                x, mean_y, std_y = results["ts_data"][n]["x"], results["mean_ts"][n], results["std_ts"][n]
                for sep, mean_val, std_val in zip(x, mean_y, std_y, strict=True):
                    file.write(
                        f"{theta:8.5f}  {n:3d}  {n_surface:6.2f}  "
                        f"{sep:10.5f}  {mean_val:12.6f}  {std_val:12.6f}\n"
                    )
                file.write("\n")

        with open(self.path("surface_energy_from_TS_all_seeds.txt"), "w", encoding="utf-8") as file:
            file.write("# theta_eff  n_init  n_surface  n_runs  gamma_J_per_m2\n")
            for n, theta, n_surface in rows():
                n_runs = len(results["ts_data"][n]["ys"])
                file.write(f"{theta:8.5f}  {n:3d}  {n_surface:6.2f}  {n_runs:3d}  {results['gamma_data'][n]:.8f}\n")

        with open(self.path("theta_sigma_max.txt"), "w", encoding="utf-8") as file:
            file.write("# theta_eff  n_init  n_surface  sigma_max_GPa\n")
            for n, theta, n_surface in rows():
                file.write(f"{theta:8.5f}  {n:3d}  {n_surface:6.2f}  {results['sigma_max'][n]:12.6f}\n")

        plotting.plot_coverage_scan(results, self.working_dir)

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

    def plot_adsorbate_separation(self, results, save_name="adsorbate_traction_separation.png") -> str:
        """Plot the mean traction curve of each coverage.

        Args:
            results: Results dictionary returned by :meth:`run_adsorbate_separation`.
            save_name: Output figure name saved inside ``working_dir``.

        Returns:
            str: Path to the saved figure.
        """
        symbol = results.get("adsorbate", self.adsorbate)
        curves = {
            f"n{symbol}={n}": (np.asarray(results["ts_data"][n]["x"]), np.asarray(results["mean_ts"][n]))
            for n in results.get("coverages", results.get("nH_sorted"))
        }
        return plotting.plot_traction_separation(curves, self.path(save_name), title="Traction-Separation Curves")

    def plot_h_separation(self, results, save_name="h_traction_separation.png") -> str:
        """Deprecated alias of :meth:`plot_adsorbate_separation`."""
        warnings.warn(
            "plot_h_separation is deprecated; use plot_adsorbate_separation", DeprecationWarning, stacklevel=2
        )
        return self.plot_adsorbate_separation(results, save_name=save_name)


__all__ = ["TractionSeparationCurve", "TractionSeparationWorkflow"]
