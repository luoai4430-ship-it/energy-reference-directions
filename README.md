# Energy reference directions in crystal graph neural networks

Research code for *Physically equivalent energy references have different learning costs in crystal graph neural networks* by Huaijuan Zang, Yunfan Peng, Jing Jin and Jiajia Xu.

What does changing the elemental energy reference cost when target mean, target variance and energy differences between polymorphs are fixed? The study compares CrystalEnergy on two databases and periodic variants of CGCNN and SchNet on JARVIS-DFT. Each evaluation first restores predictions to formation energy.

## Reproduce the reported results

Use Python 3.10 or later. These commands run on CPU from the repository root. The numerical replay needs NumPy; the rank diagnostics also use SciPy.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/replay.py --intervals --out work/recomputed.csv
python scripts/probes.py
```

The replay compares **76 estimates and their paired 95% interval endpoints** to unrounded results at absolute tolerance 1e-7. Drop `--intervals` for a faster point-estimate check. `--out` requires a new filename. The rank script separately checks the eight probe and composition-kernel correlations with joint intervals. Do not run Python with `-O` because the audit uses assertions.

| Database | Backbone | Trajectory gap D (meV/atom) | Excess disagreement S (percentage points) |
| --- | --- | ---: | ---: |
| JARVIS | CrystalEnergy | 7.54 [5.82, 9.26] | 2.42 [1.66, 3.23] |
| JARVIS | CGCNN | 8.75 [7.22, 10.26] | 2.78 [1.96, 3.59] |
| JARVIS | SchNet | 5.92 [4.34, 7.29] | 1.76 [1.11, 2.44] |
| MP | CrystalEnergy | 8.51 [7.05, 10.14] | 2.85 [1.73, 4.02] |

D averages the two signs of each axis before comparing it with the two signs of the original axis. S compares each signed alternative with conventional formation energy and subtracts the mean within-reference disagreement across distinct seeds. S is a distributional contrast. It is not the fraction of formulas that switch their top choice. The hit-rate intervals span zero and do not establish equivalence.

## Commands for each experiment

Run the commands below from the repository root in a Bash shell. The CPU audit above checks the released numerical evidence without retraining. The commands in this section regenerate fits and require the original JARVIS and MP inputs, a CUDA-capable training environment, and substantial compute. See [data and provenance](docs/data.md) for the exact snapshots and [the reproduction guide](docs/reproduction.md) for split, target, and estimator definitions. Output paths under `work/` must be new for direct `energyref.train` calls; `scripts/grid.py --run` skips existing fits.

First prepare the inputs. `MP_ROOT` is the local `MP-formation` directory containing `cif/id_prop.csv` and the selected CIF files; the MP archive is not distributed here.

```bash
export JARVIS_ZIP=/absolute/path/to/jdft_3d-12-12-2022.json.zip
export MP_ROOT=/absolute/path/to/MP-formation
python -m pip install -r requirements-train.txt
python -m energyref.prepare jarvis "$JARVIS_ZIP" work/jarvis
python -m energyref.prepare mp "$MP_ROOT" work/mp --from-index
```

### 1. Matched direction and cross-model experiment (Table 1)

These four commands run the complete 24-epoch matrix: `base`, `mirror`, `proj`, both signs of 32 orthogonal axes, and (for CrystalEnergy) both signs of eight nonorthogonal axes. Each target is fitted under the five recorded seeds. The four commands request 1,500 fits in total; the target and seed selectors can narrow any command for a smoke check.

```bash
python scripts/grid.py --dataset jarvis --model original --epochs 24 --run
python scripts/grid.py --dataset jarvis --model cgcnn --epochs 24 --run
python scripts/grid.py --dataset jarvis --model schnet --epochs 24 --run
python scripts/grid.py --dataset mp --model original --epochs 24 --run
```

For one archived fit and its parameter/metric check:

```bash
python scripts/grid.py --dataset jarvis --model original --target a19p --seed 80931 --epochs 24 --run
python scripts/check_fit.py work/runs/jarvis_original_a19p_24_80931.npz
```

### 2. Unconstrained nonorthogonal axes (Figure S1)

These 160 fits are also included in experiment 1. Run them alone with the exact eight-axis selections for each database:

```bash
for axis in 19 23 28 31 36 37 38 42; do
  for sign in p m; do
    python scripts/grid.py --dataset jarvis --model original --target "n${axis}${sign}" --epochs 24 --run
  done
done
for axis in 20 22 27 31 33 45 46 48; do
  for sign in p m; do
    python scripts/grid.py --dataset mp --model original --target "n${axis}${sign}" --epochs 24 --run
  done
done
```

### 3. Training-budget and time-to-threshold experiment (Table 1)

The 96-epoch grid contains the conventional and mirror targets plus both signs of the eight preselected axes, five seeds, and CrystalEnergy on each database: 180 fits. The released criterion traces give the update-count comparison.

```bash
python scripts/grid.py --dataset jarvis --model original --epochs 96 --run
python scripts/grid.py --dataset mp --model original --epochs 96 --run
python scripts/replay.py --intervals
```

### 4. Polymorph choice and hit-rate analysis (Table 3)

This analysis uses the saved predictions from experiment 1, restores them to formation energy, and compares choices within each formula. No separate ranking model is trained. The command verifies excess disagreement, top-choice outcomes, hit rate, and paired intervals from the released evidence:

```bash
python scripts/replay.py --intervals --out work/ranking_audit.csv
```

### 5. Composition projection and physical reference shift (Section S6.3)

The first two commands check exact removal of the composition-linear term across 82 signed targets per database. The training commands illustrate the corresponding `base`, `physical`, `proj`, and `proj-physical` targets with a matched seed. On MP, `physical` is an imposed JARVIS elemental-reference shift, not an MP total-energy measurement.

```bash
python -m energyref.projection jarvis work/jarvis
python -m energyref.projection mp work/mp
for db in jarvis mp; do
  for target in base physical proj proj-physical; do
    python -m energyref.train "$db" "work/$db" "work/controls/${db}_${target}_80931.npz" --model original --target "$target" --seed 80931
  done
done
```

### 6. Projection position and module controls (Table 2 and Table S2)

The paired `pre`/`post` and `none`/`backbone` calls below reproduce the intervention design on the same axis, sign, and seed. The axis lists are the eight selections in experiment 2; repeat over both signs and the five seeds for the complete placement matrix. `--affine` removes the projection activation; `--freeze head`, `wide`, `norm`, `update`, and `partial` select the additional Table S2 controls.

```bash
for db in jarvis mp; do
  if [ "$db" = jarvis ]; then axes='19 23 28 31 36 37 38 42'; else axes='20 22 27 31 33 45 46 48'; fi
  for axis in $axes; do
    for sign in p m; do
      for seed in 80931 42 7 1234 617; do
        for placement in pre post; do
          for freeze in none backbone; do
            python -m energyref.train "$db" "work/$db" "work/placement/${db}_a${axis}${sign}_${seed}_${placement}_${freeze}.npz" --model original --target "a${axis}${sign}" --seed "$seed" --placement "$placement" --freeze "$freeze"
          done
        done
      done
    done
  done
done
```

The released Table 2 intervention statistics are checked by `python scripts/replay.py --intervals`; the compact-export script does not rebuild that separate intervention archive from `work/placement`.

### 7. Frozen-feature linear readout (Table S7)

These commands extract the frozen CrystalEnergy head inputs under five initializations and solve the least-squares readout. No graph parameters are trained.

```bash
python -m energyref.readout jarvis work/jarvis
python -m energyref.readout mp work/mp
python scripts/probes.py
```

The separate `scripts/probes.py` command audits the eight rank correlations in the released probe and composition-kernel evidence; it requires SciPy.

### 8. Exploratory energy-gap supervision

For each target, use the three pilot seeds and compare ordinary batches, pair-preserving batches with zero gap weight, and gap weight 0.5. The zero-weight control still changes the batch construction. This is an exploratory one-axis experiment.

```bash
for target in base mirror a17p a17m; do
  for seed in 131201 131202 131203; do
    python -m energyref.train jarvis work/jarvis "work/gap/${target}_${seed}_ordinary.npz" --target "$target" --seed "$seed"
    python -m energyref.train jarvis work/jarvis "work/gap/${target}_${seed}_paired0.npz" --target "$target" --seed "$seed" --gap-weight 0
    python -m energyref.train jarvis work/jarvis "work/gap/${target}_${seed}_paired05.npz" --target "$target" --seed "$seed" --gap-weight 0.5
  done
done
```

After all 1,680 grid fits in experiments 1 and 3 exist, regenerate the compact main evidence and compare it with the reported values. The placement and pilot runs have separate output directories and are not included in this exporter.

```bash
python scripts/export_evidence.py work work/regenerated
python scripts/replay.py --compact work/regenerated --intervals
```

## Contents

- [Reproduction guide](docs/reproduction.md) covers preprocessing, individual fits, the complete compact training matrix and auxiliary controls.
- [Data and provenance](docs/data.md) documents source archives, split definitions, hashes, and storage conventions.
- [Numerical index](results/statistics.csv) maps 816 records to 50 archived result files. These include additional analyses outside the automated replay.
- The published figure PDFs are available in [figures/](figures/); numerical results can be reproduced with the commands above.
- [Input ID lists](data) and [compact evidence](results/compact) support evaluation without the training archives. There are 1,680 fits in this compact subset. The remaining diagnostic experiments are documented separately.

## Scope

All reported comparisons use a single fixed formula-grouped split per database. The 96-epoch budget comparison uses eight preselected axes and CrystalEnergy. The frozen-feature experiment concerns a least-squares readout at initialization. It cannot identify how an end-to-end model compensates for a change of reference. The gap-loss experiment is exploratory and uses one axis.

The repository contains no raw crystal archives, model checkpoints, manuscript files or access credentials. Please consult [CITATION.cff](CITATION.cff) for attribution. Upstream data retain their respective access and use conditions.
