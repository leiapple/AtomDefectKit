# Changelog

## Unreleased

### B2 foundation-model workflow

- DPA backend: `load_model("dpa")` with DPA4-Neo (OMat24) by default, through
  DeePMD-kit; other DPA4-OMat24 sizes, DPA-4.1C-Air-OAM and the multi-task
  DPA-3 models by name.
  It gives per-atom energies, so core energies work, and lengthens the cell along
  non-periodic directions, which DeePMD-kit would otherwise treat as periodic.
- NEP backend (from main, PR #11): `load_model("nep")` with the NEP89 foundation
  model through calorine `CPUNEP`; it gives per-atom energies, so core energies work.
- `gamma_surface.GammaSurfaceWorkflow` and `results.GammaSurface`: 2D gamma
  surfaces with the tilt-cell method; `plotting.plot_gamma_surface`.
- `B2Workflow.calculate_gamma_surface`, `calculate_gamma_paths`,
  `calculate_apb_energy` and `calculate_peierls_barrier`; `b2.cubic_elastic_summary`.
- `quadrupole`: periodic dislocation quadrupoles for the four (110) B2
  dislocations, used for fixed-cell NEB Peierls barriers. Default layout is the
  standard (checkerboard) quadrupole with the cores on different glide planes;
  the NEB end point is the relaxed start point translated by one Peierls period
  (`translated_endpoint`), after a scan over core start offsets, and
  `locate_cores` tracks both cores along the path.
- `scripts/run_b2_foundation.py`: one command for all steps, writes `summary.json`.
- The quick core-energy cell grows to `r_core + 12 A` when the paper's core radius
  needs it (CoTi a<111>: r_core 36 and 31 A), so the plateau is sampled;
  `B2Workflow.core_energy_cell` returns the cell.
- `--core-line-periods N` (`line_periods` in `B2Workflow.calculate_core_energy`)
  sets the monopole length in lattice periods along the line; 1 is the smallest
  cell.
- Core energies in the B2 benchmark: `B2Workflow.calculate_core_energy` (relaxed
  monopole, `E_atm(R) - E(beta) ln(R / r_core)`, paper r_core by default) and the
  `core_energy` step of `run_b2_foundation.py`. Paper core radii and energies in
  `materials.LA_ROSA_2025_CORE_RADII_A` and `LA_ROSA_2025_CORE_ENERGIES_EV_PER_A`.
- `utils.eam.load_eam` returns `PerAtomEAM`, which also gives per-atom energies,
  so core energies work with EAM.
- `scripts/run_b2_dislocations.py` is renamed `scripts/run_b2_eam_test.py` and
  uses `load_eam` only (no LAMMPS path).
- `scripts/run_b2_grace.py` is removed; `scripts/run_b2_foundation.py` covers it.
- The GRACE loader returns per-atom energies too (the model's `atomic_energy`
  output), so core energies work with GRACE foundation models.
- `B2PeierlsBarrier` writes straight into its working directory (no
  `screw_disloc/` layer); B2 barriers land in `peierls_barrier/<name>/`.
- Docs: new `docs/b2-benchmark.rst` (fresh install to results, paper reference
  values); `docs/b2-grace.rst` removed; README shortened.

Cleanup from the redundancy, naming and documentation review (Part A). Old
argument names still work for now and raise a `DeprecationWarning`; removed
aliases and helpers are listed below with their replacements.

### Behavior changes

- `neb.core_trajectory()`: the `sigma_*_GPa` columns are now in GPa. They were
  ASE stresses in eV/Angstrom^3 before, despite the column names.
- `StackingFaultWorkflow.calculate()` defaults: 24 layers and 20 points
  (was 18 and 10), the same as the benchmark and the B2 workflow.
- `PeierlsBarrier` default: 11 NEB images (was 16), the same as the benchmark.
- `BasicProperties.calculate_surface_energy()` and `surfaces.surface_energy()`
  defaults: 20 Angstrom vacuum and 8 layers (was 10 and 5), the same as
  `surface_energies()` and the benchmark.
- `B2Workflow.calculate_equilibrium_lattice_constant()` uses the package EOS
  default, +-1% in 30 points (was +-3% in 13 points).
- B2 gamma-line CSV column `energy_J_per_m2` in J/m^2 (was `energy_mJ_per_m2`).
- Stacking-fault trajectory file: `stacking_fault_<material>_<plane>.xyz`.
- Surface energies relax the bulk once per call, and point-defect energies
  compute the perfect supercell once, instead of once per surface or defect.
- `PeierlsBarrier` default label is `"MLIP"` (was `"uMLFFs"`).

### Behavior changes (Part B)

- Every workflow wraps an ASE calculator in `ScalarEnergyCalculator` when it
  is assigned, not only `BasicProperties`.
- `run_benchmark` accepts a bare ASE calculator (`working_dir=` sets the
  output directory) as well as a workflow. `BenchmarkContext` has
  `calculator` and `working_dir` fields; `ctx.workflow` is the object passed
  in, or `None`.
- Progress messages go to the `atomdefectkit.progress` logger at INFO level
  instead of `print`. `scripts/run_benchmark.py` configures logging with
  timestamps.
- `BasicProperties.calculate_elastic_constants` defaults to `verbose=False`,
  like `bulk.elastic_constants`.
- `TractionSeparationCurve` has `tractions()` (GPa), `sigma_max_gpa` and
  `surface_energy_j_per_m2`, with the same definitions as
  `TractionSeparationResult`. `traction()`, `peak_traction()` and
  `work_of_separation()` are deprecated.
- Packaged Peierls barriers are `peierls_barrier.csv` in meV per dislocation
  (converted from the VASP NEB `.dat` files, which are removed).
  `compare_with_dft.py` no longer reads `.dat` files.
- `PhononResult` JSON uses the key `band_path` (old files with `labels_path`
  still load).
- The atomman `get_cmap` shim is active only while a DD map is drawn.
- Coverage scans place adsorbates at random sites: `run_adsorbate_separation(
  coverages, separations, seeds=(0, 1, 2))` runs each distinct site arrangement
  and reports the mean and standard deviation of the tractions over them. The
  tables gain an `n_runs` column, the `nH_*` headers become `n_*`, logs and
  trajectories are tagged `<adsorbate><n>_seed<seed>`, the manifest lists the
  seed, and the curve figure is `ts_curves_colorbar_effcov.png`.
  `run_h_separation` keeps the old single arrangement.
- Mechanically unstable cubic elastic constants, such as a negative C44, now
  abort `ScrewDislocation` and `DislocationMonopole` at construction with a
  message naming the violated criterion (`bulk.check_cubic_stability`). The
  screw dipole used to set C44 to 0.001 GPa and continue. The benchmark
  `screw` step reports the message as `skipped`.

### Renamed (old names deprecated)

| Where | Old | New |
| --- | --- | --- |
| `StackingFaultWorkflow(...)`, `BasicProperties.create_stacking_fault_workflow` | `formula`, `info` | `material`, `label` |
| `StackingFaultWorkflow.calculate` | `a`, `b`, `miller`, `distance`, `layers`, `num_steps`, `steps` | `direction`, `transverse_direction`, `plane`, `translation`, `n_layers`, `n_points`, `max_steps` |
| `B2Workflow.calculate_gamma_line(s)` | `layers`, `num_steps`, `steps` | `n_layers`, `n_points`, `max_steps` |
| `B2Workflow.calculate_equilibrium_lattice_constant` | `volume_scales` | `scales` |
| `B2Workflow.create_peierls_workflow` | `model_label`, `replicas` | `label`, `n_images` |
| `BasicProperties.calculate_equilibrium_a0_birch_murnaghan` | `vol_range` | `scales` |
| `BasicProperties.calculate_surface_energy` | `miller_indices` | `miller` |
| `BasicProperties.calculate_interstitial_formation_energy` | `inter_atom`, `interstitial_position`, `relax_flag` | `species`, `position`, `relax` |
| `BasicProperties.calculate_phonon_dispersion` | `formula`, `info` | `material`, `title` |
| `BasicProperties.save_properties` | `Cij`, `miller_indices_list` | `elastic_constants`, `millers` |
| `ScrewDislocation`, `DislocationMonopole`, `create_screw_dislocation_workflow` | `elastic_constant`, `element` | `elastic_constants`, `material` |
| `ScrewDislocation.relax_dislocation_dipole`, `build_dislocation_dipole_ase` | `disloc_center`, `steps` | `center`, `max_steps` |
| `DislocationMonopole.relax` | `steps` | `max_steps` |
| `PeierlsBarrier(...)` | `model_name` | `label` |
| `PeierlsBarrier.relax_initial_final`, `run_neb` | `steps` | `max_steps` |
| `PeierlsBarrier.plot_barrier` | `element` | `material` |
| `PeierlsBarrier.core_trajectory`, `plot_core_trajectory` | `Cij`, `a0_eq` | `elastic_constants`, `lattice_constant` |
| `TractionSeparationWorkflow.run_pure_separation`, `run_h_separation` | `vacuum_values`, `nH_list` | `separations`, `coverages` |
| `TractionSeparationWorkflow.relax_base_structure`, `add_hydrogen_sites` | `nH`, `steps` | `n_adsorbates`, `max_steps` |
| `TractionSeparationWorkflow.count_surface_H` | method | `count_surface_adsorbates` |
| `phonons.phonon_band_structure` | `npoints` | `n_points` |
| Benchmark `stacking_fault` step options | `num_steps`, `default_num_steps`, `layers` | `n_points`, `default_n_points`, `n_layers` |
| Benchmark `phonon` step option | `npoints` | `n_points` |
| `StackingFaultCurve` | `displacements` | `reaction_coordinate` |
| `TractionSeparationCurve` | `separation`, `energy` | `separations`, `energies` |
| `PeierlsBarrierResult` | `energy_mev` | `energies_mev` |
| `TractionSeparationWorkflow`, `create_traction_separation_workflow`, `utils.slabs.build_surface_slab` | `surface_index`, `miller_indices` | `miller` |
| `phonon_band_structure`, `calculate_phonon_dispersion`, `PhononResult` | `labels_path` | `band_path` |
| `run_benchmark` | `workflow` | `calculator` |
| `steps.step_options` | function | `merged_step_options` |
| `dislocation.la_rosa_2025_cell` (now `b2_monopole_cell`) | `prototype` | `quick` |
| `dislocation.PROTOTYPE_RADIUS`, `PROTOTYPE_BOUNDARY_WIDTH` | constants | `QUICK_RADIUS`, `QUICK_BOUNDARY_WIDTH` |
| `results.miller_key`, `data.miller_label` | functions | `miller_json_key`, `miller_file_label` |
| `TractionSeparationWorkflow.run_h_separation`, `plot_h_separation`, `add_hydrogen_sites`, `generate_tetra_sites` | methods | `run_adsorbate_separation`, `plot_adsorbate_separation`, `add_adsorbates`, `generate_adsorption_sites` |
| `materials.BCC_SURFACE_H_SITES` | constant | `BCC_SURFACE_TETRAHEDRAL_SITES` |
| `materials.bcc_material` | function | `resolve_material(element, a0, structure="bcc")` |
| `run_pure_separation()` result | dict keys | `TractionSeparationResult` attributes (dict access still works, deprecated) |

### Removed

- `run_bcc_benchmark`, `ALL_STEPS`, the `BCC_*` dicts and `BCC_INITIAL_A0` in
  `benchmarks` (use `run_benchmark` and `atomdefectkit.materials`).
- `BCCScrewDislocation` (use `ScrewDislocation`), `BCCScrewDislocPeierlsBarrier`
  (use `PeierlsBarrier`), `B2SlipSystem` (use `materials.SlipSystem`),
  `b2.EV_PER_ANGSTROM3_TO_GPA` (use `units.EV_PER_A3_TO_GPA`).
- `PeierlsBarrier.Nreplica` and its `calc=` argument (use `n_images` and
  `calculator`), `CalculatorWorkflow.calc` (use `calculator`).
- From `basic_properties`: `get_calculator` (use `.calculator`),
  `birch_murnaghan_eos`, `fit_birch_murnaghan`, `relax_fire_bfgs`,
  `POINT_DEFECT_KEYS`, `DEFAULT_SURFACES` (see `bulk`, `utils.optimizers` and
  `materials`).
- `stacking_fault.stacking_fault()`, `traction_separation.build_bcc_slab`,
  `run_coverage_scan`, `data.reference_path` and the legacy reference file
  patterns, `utils/plotting.py`.
- The `eqv3` (Equiformer v3 / OCPCalculator) backend: `load_model("eqv3")`,
  `atomdefectkit.models.eqv3`, the `eqv3` install extra and
  `requirements/eqv3.txt`, the `eqv3` entry in the CLI `--model` choices, and
  `examples/eqv3_adsorption.py` (formerly `scripts/run_test_eqv3_adsorption.py`).
  Use the `fairchem` backend for OMat24-family models.
- Names after authors, replaced by physical names without aliases:
  `dislocation.la_rosa_2025_cell` (use `b2_monopole_cell`),
  `materials.LA_ROSA_2025_MONOPOLE_CELLS` (use `B2_MONOPOLE_CELLS_NM`) and
  `materials.LA_ROSA_2025_MOBILE_RADIUS_NM` (use `B2_MONOPOLE_MOBILE_RADIUS_NM`).
  The source is still cited in their docstrings.

### Other

- New: `plotting.plot_coverage_scan` (the coverage-scan figures, moved out of
  the workflow), `plotting.atomman_cmap_compat`, `results.midpoint_tractions`,
  `results.surface_energy_from_tractions`, `data.REFERENCE_COLUMNS`,
  `relax_two_stage(optimizers=...)`.
- `PhononPath.labels_path` is removed; pass `PhononPath.path` as `band_path`.

- Result containers and CSV/JSON helpers live in `atomdefectkit.results`
  (`StackingFaultCurve`, `TractionSeparationCurve`, `TractionSeparationResult`,
  `write_csv`, `read_csv`, `to_jsonable`).
- Shared defaults are named constants: `bulk.DEFAULT_EOS_SCALES`,
  `surfaces.DEFAULT_VACUUM`/`DEFAULT_N_LAYERS`,
  `stacking_fault.DEFAULT_N_LAYERS`/`DEFAULT_N_POINTS`/`DEFAULT_MAX_STEPS`,
  `neb.DEFAULT_N_IMAGES`/`DEFAULT_MODEL_LABEL`. `SlipSystem` has an optional
  `n_points`.
- Ruff now also checks Google-style docstrings (`D`), naming (`N`), bugbear
  (`B`), pyupgrade (`UP`) and Ruff rules (`RUF`).

### Scripts, tests and documentation (Part C)

- The benchmark driver is part of the package: run `atomdefectkit --model
  <name> --material <id>` (`atomdefectkit.cli`). `scripts/run_benchmark.py`
  still works and calls the same code.
- Script flags are consistent: `--material` (was `--element`, or positional
  species in `run_b2_grace.py`), `--output-dir` (was `--working-dir` or
  `--out`), `--initial-a0` (was `--a0`), `--n-images` (was `--neb-replicas`),
  `--max-steps` (was `--steps` in `run_b2_dislocations.py`). The old flags are
  accepted as aliases.
- `scripts/slurm_run_model_test.sh` is now `scripts/slurm_run_benchmark.sh`.
- `utils.eam.load_eam(path, stride=...)` builds a matscipy EAM calculator and
  can thin large tables for fast tests.
- `demo/` is replaced by three notebooks in `examples/notebooks/` that run in
  seconds with the W EAM in `tests/data/`.
- Tests are split per module; new tests for surfaces and point defects,
  phonons, plotting, a small NEB, the notebooks and the import lines in the
  documentation. The EAM tests carry the `eam` marker.
- Documentation: a shorter README, one installation page, new pages for
  units and conventions, output files and this changelog, the B2 GRACE guide
  rendered as a page, model-parameter tables generated from the loaders, and
  `CalculatorWorkflow`, `utils.paths`, `utils.eam` and the CLI in the API
  reference.
