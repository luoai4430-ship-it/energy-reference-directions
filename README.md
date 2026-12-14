# Energy reference directions in crystal graph neural networks

Research code for *Physically equivalent energy references have different learning costs in crystal graph neural networks* by Huaijuan Zang, Yunfan Peng, Jing Jin and Jiajia Xu.

What does changing the elemental energy reference cost when target mean, target variance and energy differences between polymorphs are fixed? The study compares CrystalEnergy on two databases and periodic variants of CGCNN and SchNet on JARVIS-DFT. Each evaluation first restores predictions to formation energy.

## Reproduce the reported results

Use Python 3.10 or later. These commands run on CPU from the repository root. The first two checks need only NumPy. The rank diagnostics and vector plots also use SciPy and Matplotlib.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/replay.py --intervals --out work/recomputed.csv
python scripts/probes.py
python scripts/figures.py --out work/figures
```

The replay compares **76 estimates and their paired 95% interval endpoints** to unrounded results at absolute tolerance 1e-7. Drop `--intervals` for a faster point-estimate check. `--out` requires a new filename. The rank script separately checks the eight probe and composition-kernel correlations with joint intervals. Do not run Python with `-O` because the audit uses assertions.

| Database | Backbone | Trajectory gap D (meV/atom) | Excess disagreement S (percentage points) |
| --- | --- | ---: | ---: |
| JARVIS | CrystalEnergy | 7.54 [5.82, 9.26] | 2.42 [1.66, 3.23] |
| JARVIS | CGCNN | 8.75 [7.22, 10.26] | 2.78 [1.96, 3.59] |
| JARVIS | SchNet | 5.92 [4.34, 7.29] | 1.76 [1.11, 2.44] |
| MP | CrystalEnergy | 8.51 [7.05, 10.14] | 2.85 [1.73, 4.02] |

D averages the two signs of each axis before comparing it with the two signs of the original axis. S compares each signed alternative with conventional formation energy and subtracts the mean within-reference disagreement across distinct seeds. S is a distributional contrast. It is not the fraction of formulas that switch their top choice. The hit-rate intervals span zero and do not establish equivalence.

## Contents

- [Reproduction guide](docs/reproduction.md) covers preprocessing, individual fits, the complete compact training matrix and auxiliary controls.
- [Data and provenance](docs/data.md) documents source archives, split definitions, hashes, and storage conventions.
- [Numerical index](results/statistics.csv) maps 816 records to 50 archived result files. These include additional analyses outside the automated replay.
- [Figure 1](figures/fig1.pdf) shows the matched target geometry, axis-level errors and update counts. [Figure 2](figures/fig2.pdf) compares projection placements. [Figure 3](figures/fig3.pdf) separates screening outcomes. [Figure S1](figures/figS1.pdf) pairs orthogonal and unconstrained draws.
- [Input ID lists](data) and [compact evidence](results/compact) support evaluation without the training archives. There are 1,680 fits in this compact subset. The remaining diagnostic experiments are documented separately.

## Scope

All reported comparisons use a single fixed formula-grouped split per database. The 96-epoch budget comparison uses eight preselected axes and CrystalEnergy. The frozen-feature experiment concerns a least-squares readout at initialization. It cannot identify how an end-to-end model compensates for a change of reference. The gap-loss experiment is exploratory and uses one axis.

The repository contains no raw crystal archives, model checkpoints, manuscript files or access credentials. Please consult [CITATION.cff](CITATION.cff) for attribution. Upstream data retain their respective access and use conditions.
