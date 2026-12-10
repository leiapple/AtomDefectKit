# Changelog

## Unreleased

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
- `scripts/run_test_eqv3_adsorption.py` moved to `examples/eqv3_adsorption.py`.

### Other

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
