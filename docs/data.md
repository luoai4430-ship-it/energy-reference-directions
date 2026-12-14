# Data and provenance

## Source archives

All point estimates and interval checks in `scripts/replay.py` run on the supplied numerical summaries. Full model retraining separately requires the original inputs.

### JARVIS-DFT

Use the [NIST JARVIS-DFT database](https://jarvis.nist.gov/) and the [JARVIS tools dataset registry](https://jarvis-tools.readthedocs.io/en/develop/_modules/jarvis/db/figshare.html). The [12 December 2022 three-dimensional archive](https://ndownloader.figshare.com/files/38521619) contains `jdft_3d-12-12-2022.json`. The expected ZIP SHA-256 is `d4c64660e9e1fa45c82bd8868a96ec10162195eed69636445972c05550d8d0d6`.

The filter retains three-dimensional bulk OptB88vdW records, limits the cell to 64 atoms and checks consistency between formation energy, elemental references and the archived energy to 0.001 eV/atom. The exact filters and group construction are in `energyref/prepare.py`. The split uses reduced formulas and random state 1973.

### Materials Project (MP)

Use the [Materials Project](https://materialsproject.org/) 2018 formation-energy snapshot available to the investigators. The local archive was organized as `MP-formation/cif/<numeric_id>.cif` and `MP-formation/cif/id_prop.csv`. The CSV is headerless, with a numeric ID and energy in eV/atom. Its SHA-256 is `8a5ad07aca4233f2c5fe6147d0cfe0bd965f7aabc4675d3e54333fa3b10f8f56`. Files contain explicit P1 positions with unit occupancy. A current API export may differ in structures, atom order, energy corrections and material IDs. The exact raw archive is not redistributed here.

Two preparation modes are available.

1. `--from-index` uses `data/mp_split.csv` to select the 33,881 structures in the study. It needs only the selected CIFs and label CSV.
2. The default reconstructs the candidate pool and split. It also needs `description.csv` with at least `id,composition,prop` in archive order, plus the complete CIF collection. It checks the ordered digest over selected candidate CIF bytes and IDs. This pool contains 40,003 structures. Whole formula groups that provide elemental coverage enter training first, followed by a deterministic fill of train and test partitions.

The elemental table used to stress-test reference restoration on MP comes from JARVIS. It is an imposed shift and does not represent measured MP total energies.

## Released files and units

- `data/*_split.csv` gives zero-based material order, source identifier, a dataset-local reduced-formula group and membership in train, criterion or holdout.
- `provenance/inputs.json` and `provenance/graphs.json` contain SHA-256 values of the raw bytes of ordered arrays. Preparation checks all of them. Reordering chemically equivalent atoms can change floating-point reductions.
- `results/compact/*_trials.csv` lists original run-file digests and initial/final parameter digests, plus two holdout MAEs. A fresh training file has a different envelope from the original archive. Compare parameter digests and metrics using `scripts/check_fit.py`.
- `results/compact/criterion.csv` contains criterion-set MAE at even epochs 2 through 96 for 85 runs per database. Mirror-reference runs are excluded from the step-count comparison.
- `results/compact/*.npz` contains no pickle objects. `group_size` counts structures in each holdout formula. `<model>_axes` contains summed absolute errors indexed by axis, metric (mean across 24 evaluations, then final), paired seed and holdout formula. The two signs are averaged. `<model>_ref` lists conventional, mirror and residual runs. `long` and `long_ref` use final errors. `nonorthogonal` uses the same ordering as `selected`.
- `group_ptr` indexes the within-formula energies `gaps_eV` above each true minimum for multi-structure formulas in the full test set. `<model>_choice` holds the within-group candidate index by axis, sign, seed and group. The corresponding formation-energy choices are `<model>_base_choice`.
- `results/statistics.csv` links reported statistics to `results/source` by filename and selector. Brackets are paired percentile intervals. Unrounded values drive contrasts. The `legacy_display` field documents differences between the original two-decimal display and direct rounding.
- The files in `results/source` retain original result keys. `original` is CrystalEnergy. In choice tables only, legacy `D` denotes the cross-reference, cross-seed disagreement called Q in the paper. `symmetric` denotes excess disagreement S. The sign of `neg_align` is reversed for the positive composition-kernel alignment in Section S6.2.

Unless labeled otherwise, model errors and differences are in meV/atom. Frequencies are percentages. Differences in frequencies are percentage points. Ranks and relative quantities are dimensionless.

## Archival conversion

`scripts/export_evidence.py` defaults to the portable `work` directory created by the training commands. Its optional `--archive-layout` flag is intended for checking the authors' historical tree, which has separate `reference_seed_experiment`, `reference_learning_efficiency`, `reference_direction_experiment` (including `mp` and `robust`) and `reference_nonorthogonal_20261214` directories. That path verifies each historical file against its original hash. The compact export is sufficient for the main CPU audit. Full raw inputs and per-model predictions are outside this repository.
