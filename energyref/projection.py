"""Check reference removal on the 82 targets per dataset from Section S6.3."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from .targets import axis_design, subset, target


def audit(folder, db):
    with np.load(folder / "data.npz", allow_pickle=False) as f:
        d = dict(f)
    x, y, t, i = [d[k] for k in ("c", "y", "train", "test")]
    fit = axis_design(x, y, t, db)
    beta, axes = fit
    base = x @ beta
    u = base - y[t].mean()
    changes = [np.zeros_like(u), -2 * u]
    for code, ids in [("a", range(17, 49)), ("n", subset(db))]:
        for axis in ids:
            v = x @ axes[code + str(axis)]
            changes.extend([v - u, -v - u])
    assert len(changes) == 82
    shifts = np.column_stack(changes)
    raw = y[t, None] + shifts[t]
    sol, _, rank, _ = np.linalg.lstsq(x[t], raw, rcond=1.0e-9)
    assert rank == np.count_nonzero(x[t].sum(0))
    residual = raw - x[t] @ sol
    clean = np.round(residual, 6)
    labels = ((clean - clean.mean(0)) / clean.std(0)).astype("f")
    proj = target(d, db, "proj", fit)
    test_delta = np.max(abs(x[i] @ sol - shifts[i] - proj.correction[:, None])) * 1000
    train_delta = np.max(abs(residual - (y[t] - base[t])[:, None]))
    assert train_delta < 1.0e-11 and test_delta < 1.0e-8
    for col in labels.T:
        np.testing.assert_array_equal(col, proj.labels[t])
    print(
        db,
        "rank",
        rank,
        "signed labels matched",
        len(changes),
        "max drift (eV, meV)",
        train_delta,
        test_delta,
    )
    print("Training label SHA-256", hashlib.sha256(proj.labels[t].tobytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["jarvis", "mp"])
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    audit(args.inputs, args.dataset)
