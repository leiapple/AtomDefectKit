B2 benchmark from a fresh installation
======================================

This guide runs the full B2 benchmark for NiAl, CoTi and FeAl with a
foundation model, starting from an empty machine. It computes the properties
used by La Rosa et al., Acta Mater. 301 (2025) 121561 to explain slip
selection in B2 compounds:

============================  ==========================================  ===================
Property                      Method                                      Paper
============================  ==========================================  ===================
a0, C11, C12, C44, Zener A    Birch-Murnaghan EOS, cubic strain fit       Table 1
(110) APB energy              tilt cell, fault 1/2[1-11]                  Table 1
(110) gamma surface           tilt cell, 40 layers, relax along normal    App. A.1, Fig. A.9
[001], [1-10], [1-11] paths   same tilt cell                              Fig. 2
Peierls barriers              NEB in a periodic dislocation quadrupole    (paper: PAD stress)
Core energies                 relaxed monopole, Eq. A.1                   App. A.2, Table 2
============================  ==========================================  ===================

The four dislocations are the (110) a[001] and a[-111] edge and screw
dislocations of the paper.

1. Install
----------

Install ``uv`` and Python 3.11, then clone the repository and create an
environment with one model backend. GRACE is used here; any other extra
(``mace``, ``mattersim``, ``upet``, ...) works the same way, see
:doc:`installation` and :doc:`models`.

.. code-block:: bash

   curl -LsSf https://astral.sh/uv/install.sh | sh
   export PATH="$HOME/.local/bin:$PATH"
   uv python install 3.11

   git clone https://github.com/leiapple/AtomDefectKit.git
   cd AtomDefectKit
   uv sync --python 3.11 --extra grace

Keep ``--extra grace`` on every ``uv run``; without it uv re-syncs the
environment and removes the backend. Check the install:

.. code-block:: bash

   uv run --extra grace python -c "import atomdefectkit, tensorpotential; print('ok')"
   uv run --extra grace python scripts/run_b2_foundation.py --help

GRACE downloads a model the first time it is loaded (to ``~/.cache/grace``).
On a cluster, download it on a node with network access first:

.. code-block:: bash

   uv run --extra grace grace_models download GRACE-2L-OMAT

Pass the exact model name with ``--model-param model_name=...``. The names
AtomDefectKit accepts are listed by

.. code-block:: bash

   uv run --extra grace python -c "from atomdefectkit.models.grace import GRACE_MODEL_CHOICES; print(*GRACE_MODEL_CHOICES, sep='\\n')"

Record the exact model name and the ``tensorpotential`` version with each run.

2. Check the setup with EAM (2 minutes, CPU)
--------------------------------------------

The repository ships the EAM09 NiAl potential used in the paper. Running the
workflow with it reproduces the paper's numbers and confirms that the
installation works before any GPU time is spent:

.. code-block:: bash

   uv run python scripts/run_b2_foundation.py --material NiAl \
       --eam tests/data/NiAl_Mishin2009.eam.alloy \
       --grid 8 --path-points 10 --n-glide 6 \
       --dislocations edge_001_110,screw_001_110 \
       --output-dir B2_check_eam

Expected values in ``B2_check_eam/NiAl/summary.json``: a0 = 2.832 Angstrom,
C11, C12, C44 = 198, 144, 122 GPa, APB energy = 694 mJ/m squared (paper:
2.832 Angstrom, 191/143/121 GPa, 690 mJ/m squared), and core energies
0.79, 1.31, 2.66 and 0.92 eV/Angstrom for the a[001] edge, a[001] screw,
a<111> edge and a<111> screw (paper Table 2: 0.80, 1.30, 2.65, 0.90).
``scripts/run_b2_eam_test.py --material NiAl --eam
tests/data/NiAl_Mishin2009.eam.alloy`` checks the four monopoles alone and
prints the same comparison.

3. Run the benchmark
--------------------

One command runs every property for the three compounds:

.. code-block:: bash

   uv run --extra grace python scripts/run_b2_foundation.py \
       --material NiAl,CoTi,FeAl \
       --model grace --model-param model_name=GRACE-2L-OMAT \
       --device cuda \
       --output-dir B2_GRACE-2L-OMAT

Main options:

========================  =========  =============================================
Option                    Default    Meaning
========================  =========  =============================================
``--steps``               all but    subset of ``elastic,apb,gamma_surface,``
                          peierls    ``gamma_paths,peierls,core_energy``
                                     (elastic always runs; ``peierls`` is
                                     experimental and must be requested)
``--grid``                16         gamma-surface divisions per period
``--n-layers``            40         (110) planes in the tilt cell
``--path-points``         20         increments per gamma path
``--dislocations``        all four   ``edge_001_110, screw_001_110,``
                                     ``edge_-111_110, screw_-111_110``
``--n-glide``             8          dipole separation in Peierls periods
                                     (cell size of the quadrupole)
``--n-images``            9          NEB images, endpoints included
``--fmax``                1e-3       force tolerance, eV/Angstrom
``--core-cell``           quick      monopole cell: ``quick`` (40 Angstrom
                                     mobile radius, ~20 k atoms; r_core + 12
                                     Angstrom if larger, e.g. 48 Angstrom for
                                     CoTi a<111> edge) or ``paper``
                                     (28 nm, ~0.5 M atoms)
``--core-line-periods``   paper      monopole length in lattice periods along
                                     the line; default is the paper's length
                                     (15 to 22 Angstrom, 3 to 6 periods); 1 is
                                     the smallest cell
``--core-fmax``           1e-2       force tolerance for the monopoles
``--core-split N=S``                 start dislocation N as two partials S
                                     Angstrom apart, repeatable
``--model-param K=V``                model parameter, repeatable
========================  =========  =============================================

Unregistered B2 compounds need ``--initial-a0``, e.g.
``--material CuZn --initial-a0 2.95``. Other backends:
``--model mace --model-param model_task=omat_pbe``; NEP89 on CPU:
``uv sync --extra nep`` and ``--model nep --device cpu``; DPA4:
``uv sync --extra dpa`` and ``--model dpa``, or for the faster DPA-4.1C
``--model dpa --model-param model_name=DPA-4.1C-Air-OAM --model-param freeze=true``.

For a SLURM job, put the same command in a batch script with
``--device cuda`` and one GPU. The Peierls step is experimental in this
version: its NEB start sites and cell-size convergence are still being
fixed, so it is not part of the default run.

The core-energy step needs per-atom energies. EAM (``--eam``) and GRACE give
them (GRACE's ``atomic_energy`` output, which sums to the total energy); for
another model, the step records an error in ``summary.json`` if its ASE
calculator does not. With the quick cell and the Python EAM it takes about
30-60 minutes per dislocation on one CPU core.

4. Outputs
----------

For each compound, ``<output-dir>/<formula>/`` contains:

===========================================  ==========================================
File                                         Content
===========================================  ==========================================
``summary.json``                             all scalar results and run times
``gamma_surface/b2_gamma_surface.csv``       ``u, v, x_A, y_A, energy_J_per_m2``
``gamma_surface/b2_gamma_surface.png``       contour map in mJ/m squared, APB marked
``gamma_lines/b2_gamma_lines.csv``           the three paths, J/m squared
``gamma_lines/b2_gamma_lines.png``           the three paths, mJ/m squared
``peierls_barrier/<name>/``                  ``barrier_profile.csv``, ``neb.traj``,
                                             relaxation logs, barrier plot
``dislocation/<name>/``                      ``core_energy.csv`` (``radius_A``,
                                             ``E_atm_eV_per_A``,
                                             ``E_core_eV_per_A``), relaxed
                                             monopole, DD map, relaxation log
===========================================  ==========================================

``summary.json`` keys:

* ``lattice_constant_A`` and ``elastic``: ``C11_GPa``, ``C12_GPa``,
  ``C44_GPa``, ``zener_ratio``, full ``Cij_GPa``;
* ``apb_energy_mJ_per_m2``;
* ``gamma_surface``: maximum and the APB value read from the grid;
* ``gamma_paths_max_mJ_per_m2``: the maximum of each path;
* ``peierls``: one entry per dislocation with ``burgers_A``,
  ``peierls_period_A`` (lambda), ``line_length_A``,
  ``barrier_eV_per_dislocation``, ``E_P_peak_to_valley_eV_per_A``,
  ``E_P_amplitude_eV_per_A`` (half of it), ``tau_P_sinusoidal_GPa``
  (``2 pi E_amp / (b lambda)``), ``tau_P_max_slope_GPa`` (steepest slope of
  the NEB profile over ``b L``), the profile, and endpoint checks;
* ``core_energy``: one entry per dislocation with ``core_energy_eV_per_A``
  (mean of ``E_atm(R) - E(beta) ln(R / r_core)`` over ``R >= r_core``),
  ``core_radius_A`` and its source (the paper's value for NiAl, CoTi and FeAl,
  otherwise where the curve levels off), ``pre_log_factor_eV_per_A``
  (``E(beta)``), the plateau spread, the curves, and the paper's values.

For the Peierls-Nabarro estimate ``tau_P = 2 pi E_P / b^2``, use
``E_P_amplitude_eV_per_A`` and ``burgers_A``; that formula assumes the
period equals ``b``, which holds only for the a[001] edge. When the profile
has two valleys per period (the a[001] dislocations), ``tau_P_max_slope_GPa``
is the more reliable estimate.

5. Compare with the paper
-------------------------

Reference values from La Rosa et al. (2025): DFT from Table 1, the 0 K
Peierls stresses from periodic arrays of dislocations (Section 3.3) and the
core energies (Table 2), both computed with the EAM/MEAM potentials named
there.

======  =========  =====  =====  =====  ====  ============
Alloy   a (A)      C11    C12    C44    A     APB (mJ/m2)
======  =========  =====  =====  =====  ====  ============
NiAl    2.890      199    137    120    3.87  738
CoTi    2.970      281    195     56    1.30  818
FeAl    2.870      262    144    140    2.37  427
======  =========  =====  =====  =====  ====  ============

========  ============  =============  ==============  ===============
Alloy     edge a[001]   screw a[001]   edge a[-111]    screw a[-111]
========  ============  =============  ==============  ===============
NiAl      0.95 GPa      0.25 GPa       0.045 GPa       1.25 GPa
CoTi      1.85 GPa      4.75 GPa       0.15 GPa        3.05 GPa
FeAl      4.45 GPa      0.65 GPa       0.35 GPa        2.05 GPa
========  ============  =============  ==============  ===============

Core energies E_core in eV/Angstrom, with r_core in Angstrom in brackets
(Table 2, Figs. A.10-A.12; EAM/MEAM monopoles):

========  ============  =============  ==============  ===============
Alloy     edge a[001]   screw a[001]   edge a[-111]    screw a[-111]
========  ============  =============  ==============  ===============
NiAl      0.80 (6)      1.30 (14)      2.65 (19)       0.90 (8)
CoTi      0.90 (6)      1.60 (18)      3.86 (36)       2.40 (31)
FeAl      0.41 (3)      0.99 (15)      1.74 (18)       0.66 (11)
========  ============  =============  ==============  ===============

6. Known limits
---------------

* The quadrupole barrier depends on cell size; check convergence with
  ``--n-glide`` (for example 10, 14, 18) before quoting numbers.
* The a[-111] edge dislocation has a very low Peierls stress; in practice its
  NEB endpoints relax to the same structure (``endpoint_max_atomic_shift_A``
  near zero, with a warning), so its barrier is below the resolution of this
  setup.
* The a[-111] screw barrier from small cells is far above the paper's PAD
  stress and has not been validated.
* The paper's Peierls stresses come from shear-driven PAD runs, not from
  barriers; the two agree only as far as the Peierls-Nabarro model holds.
