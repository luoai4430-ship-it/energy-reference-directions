"""Match training outputs against the study ledger without requiring a GPU."""

import argparse
from pathlib import Path
import numpy as np
from grid import trials


def check(path, metrics_only=False, tol=1.0e-7):
    with np.load(path, allow_pickle=False) as f:
        if (
            str(f["placement"]) != "pre"
            or str(f["freeze"]) != "none"
            or bool(f["affine"])
            or float(f["gap_weight"]) >= 0
        ):
            raise ValueError("No compact entry for this diagnostic training condition")
        key = dict(
            dataset=str(f["dataset"]),
            model=str(f["model"]),
            seed=str(f["seed"]),
            target=str(f["method"]),
            epochs=str(f["checkpoints"][-1]),
        )
        matches = [r for r in trials(key["dataset"]) if all(r[k] == v for k, v in key.items())]
        if len(matches) != 1:
            raise ValueError(("No unique compact entry", key))
        r = matches[0]
        curve = f["curve"][:, 3]
        np.testing.assert_allclose(
            [curve.mean(), curve[-1]],
            [float(r[k]) for k in ("trajectory_mae", "final_mae")],
            rtol=0,
            atol=tol,
        )
        same = all(str(f[k]) == r[k] for k in ("init", "end"))
        if not same and not metrics_only:
            raise ValueError(("Parameter digests differ", key))
        print(path, "MAEs matched; parameter digests", "match" if same else "differ")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--metrics-only", action="store_true")
    p.add_argument("--atol", type=float, default=1.0e-7, help="maximum absolute error in meV/atom")
    args = p.parse_args()
    for file in args.files:
        check(file, args.metrics_only, args.atol)
