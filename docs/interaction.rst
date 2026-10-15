Solute--dislocation interaction energies
========================================

``SoluteDislocationInteraction`` calculates the interaction energy of
substitutional and interstitial solutes with a 1/2<111> screw dislocation
dipole in a BCC host:

.. math::

   E_\mathrm{int} = \frac{E(\mathrm{disl} + nX) - E(\mathrm{disl})}{n}
                    - \frac{E(\mathrm{ref} + nX) - E(\mathrm{ref})}{n}

in eV per solute; negative values mean attraction.

* Substitutional reference: the perfect base cell of the dipole with the same
  atoms replaced.
* Interstitial reference: ``"bulk_octahedral"`` (default, isolated octahedral
  insertion energy in a 5x5x5 bulk cell) or ``"same_cell"`` (octahedral
  insertion in the perfect base cell, at the octahedral site nearest each
  solute).

Sites are generated relative to the cores, which are located with a Burgers
circuit around each triangle of atomic columns. This works for any host,
lattice constant and cell size:

* ``substitutional_map`` relaxes a solute on every <111> column within a
  cutoff radius, with symmetry-equivalent columns (3-fold axis of the core)
  calculated once.
* ``interstitial_map`` starts from every octahedral and tetrahedral site of
  the perfect lattice within a cutoff, moved into the dislocated cell with the
  displacement of their neighbours, and groups starting sites that relax into
  the same final site.
* ``interstitial(site="P" | "O5")`` uses named core sites defined in a core
  frame ``(dx/a0, dy/a0, dz/b)``; the frame of the negative core is mirrored,
  so one offset describes the equivalent site at both cores.
* ``line_repeat`` sets the cell thickness along the line (in b) and
  ``sizemults`` the in-plane size; ``scan_line_length`` loops over the
  thickness and ``core_pair_interaction`` returns E_int(1b) - E_int(2b).

Every calculation is appended to ``interaction/interaction_results.csv``; a
new workflow in the same folder reuses those rows, so an interrupted map
continues where it stopped.

.. code-block:: python

   from atomdefectkit import SoluteDislocationInteraction, load_model

   calc = load_model("grace", {"model_name": "GRACE-2L-OMAT"}, device="cuda")
   w = SoluteDislocationInteraction("W", calculator=calc, initial_lattice_constant=3.185,
                                    sizemults=(5, 4.5), line_repeat=2, working_dir="W_int")
   w.substitutional_map("Re", r_cut=10.0)
   w.interstitial("C", site="O5")                       # both cores, bulk reference
   w.interstitial("C", site="O5", reference="same_cell")
   w.scan_line_length("C", range(1, 11), site="P")
   w.interstitial_map("C", r_cut=6.0)

The command-line driver ``scripts/run_interaction.py`` wraps these calls and
also accepts a locally trained GRACE model (``--grace-model-path``).
