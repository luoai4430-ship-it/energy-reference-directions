# Reproduction guide

## CPU audit

Use the commands in [the README](../README.md) from a clean checkout. `scripts/replay.py` checks the release manifest, the split, and the 816-row numerical index. It reconstructs error contrasts from per-formula error sums, choice statistics from candidate indices, the criterion crossing from assessment traces, and the placement contrast from the archived intervention results. The 76 numerical comparisons and eight additional rank correlations cover the main claims and selected sensitivity analyses. Additional supporting tables retain the estimates originally computed. The complete researcher working directory is not required.

- Table 1 uses 32 axes, five seeds and holdout formulas. Formula draws retain every structure and divide by the number of structures drawn.
- Table 2 uses eight preselected axes and five seeds with a fixed split. The interaction subtracts the frozen placement effect from the end-to-end effect. Placement means post-pooling minus pre-pooling.
- Table 3 uses all multi-structure test formulas. Compute disagreement for distinct seed identifiers, even if a bootstrap draw repeats a seed. Compare each signed target separately against conventional formation energy before averaging. The estimator can be negative.
- The time-to-threshold comparison uses 5 conventional runs and 80 replacement runs per dataset. The 96-epoch schedule evaluates every two epochs. Record the second consecutive evaluation with criterion MAE at most 80 meV/atom. The reference is +u alone. Timing uses update counts rather than wall-clock time.

## Build training inputs

The verified training stack was Python 3.10.12 on Linux, PyTorch 2.2.2 with CUDA 12.1 and NumPy 1.24.3. Use a dedicated environment. Choose a PyTorch build appropriate to the hardware. CPU and GPU training can differ even with matching seeds. Check [the input guide](data.md) before selecting an archive.

```bash
python -m pip install -r requirements-train.txt
python -m energyref.prepare jarvis /data/jdft_3d-12-12-2022.json.zip work/jarvis
python -m energyref.prepare mp /data/MP-formation work/mp --from-index
```

The output folders must be new. Remove `--from-index` to build the historical MP split from the full candidate archive. Preparation verifies the arrays for 25,443 training and 8,438 test structures in each database. For JARVIS, 4,224 structures are used for the criterion and 4,214 for holdout scoring. For MP these counts are 4,305 and 4,133. Candidate selection uses the 1,192 JARVIS and 923 MP formulas with multiple structures in the full test set.

## Train and verify

```bash
python -m energyref.train jarvis work/jarvis work/example.npz --model original --target a19p --seed 80931
python scripts/check_fit.py work/example.npz
python scripts/grid.py --dataset mp --model original --target n20p --seed 80931 --run
python scripts/check_fit.py work/runs/mp_original_n20p_24_80931.npz
```

Without `--run` the grid script prints commands. An unfiltered execution requests **1,680 training runs**. Each signed target is fitted independently. Files that already exist are skipped by the grid driver. The individual training command refuses to overwrite results. For a full regeneration use a separate output directory.

```bash
python scripts/grid.py > work/training-plan.txt
python scripts/grid.py --run
python scripts/export_evidence.py work work/regenerated
python scripts/replay.py --compact work/regenerated --intervals
```

The final command tests agreement with the paper, using the new compact errors, choices and criterion trajectories. The separate placement intervention still reads `results/source/representation/endpool`. A different software stack, graph order or precision may lead to a failed exact comparison. Inspect metric differences before interpreting them. `scripts/check_fit.py --metrics-only --atol 0.01` can check numerical MAEs without requiring identical parameter digests.

| Name | Target or setting |
| --- | --- |
| `base` and `mirror` | Conventional formation energy (+u) and the reversed linear component (−u) |
| `a17p` to `a48m` | Orthogonal replacement, positive or negative sign |
| `n19p` (JARVIS), `n20p` (MP) | Examples from the eight nonorthogonal pairs per database |
| `proj` | Train on the composition residual, then add the fitted baseline |
| `physical` | Impose the JARVIS elemental-reference shift |
| `proj-physical` | Refit and remove the linear component after imposing the shift |

For the 24-epoch matrix there are four model–dataset combinations, 67 targets and five seeds. This gives 1,340 runs. The nonorthogonal control contributes 160 more fits. The 96-epoch runs use two datasets, 18 signed targets including both original signs, five seeds and CrystalEnergy, adding 180. Seeds are 80931, 42, 7, 1234 and 617. The eight-axis subset uses SHA-256 of `budget-v1:<dataset>:<axis>` sorted in ascending order. The resulting IDs are 19, 23, 28, 31, 36, 37, 38, 42 for JARVIS and 20, 22, 27, 31, 33, 45, 46, 48 for MP.

## Additional controls

```bash
python -m energyref.projection jarvis work/jarvis
python -m energyref.projection mp work/mp
python -m energyref.readout jarvis work/jarvis
python -m energyref.readout mp work/mp
python -m energyref.train jarvis work/jarvis work/post.npz --target a19p --placement post --freeze backbone
python -m energyref.train jarvis work/jarvis work/gap0.npz --target a17p --seed 131201 --gap-weight 0
python -m energyref.train jarvis work/jarvis work/gap05.npz --target a17p --seed 131201 --gap-weight 0.5
```

The projection check refits 82 signed targets per dataset. In `energyref.targets.residual_protocol` use only training rows to fit coefficients, mean and population standard deviation. Six-decimal rounding in eV/atom reproduces the archived calculation. The returned mask checks the test composition against the training row space. An uncovered baseline cannot be recovered from training labels alone for arbitrary shifts.

The readout command extracts the 65 inputs to the frozen CrystalEnergy head under five initializations. It solves unregularized least squares with an intercept and checks Table S7 with 5,000 paired resamples. No graph parameter is optimized.

For projection placement use `--placement pre` and `--placement post` with both `--freeze none` and `--freeze backbone`. The latter trains the projection and output head. `--affine` removes only the projection activation. `--freeze head`, `wide`, `norm`, `update` and `partial` specify the module controls in Table S2. Run the same signed axes and seeds across conditions.

The exploratory gap experiment uses targets `base`, `mirror`, `a17p` and `a17m` with seeds 131201–131203. Explicitly specifying zero weight selects the same pair-preserving batches as a nonzero weight. Omitting the flag uses ordinary batches.

## Checks performed for this release

Both preprocessing pipelines were compared against 33,881 archived graphs per dataset. Four representative 24-epoch runs were retrained with the verified stack. The three JARVIS models used `a19p` and MP CrystalEnergy used `n20p`, all with seed 80931. The stored loss trajectories, predictions and initial/final parameter digests matched in all four runs. The frozen-readout control and signed-label checks were recomputed on both databases. The other entries in the compact dataset were replayed from the archived fits.
