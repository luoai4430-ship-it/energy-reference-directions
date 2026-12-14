"""Reference changes, label normalization and restoration to formation energy."""

from dataclasses import dataclass
import hashlib
import re
import numpy as np

SEEDS = (80931, 42, 7, 1234, 617)


def subset(db):
    key = lambda j: hashlib.sha256(f"budget-v1:{db}:{j}".encode()).hexdigest()
    return sorted(sorted(range(17, 49), key=key)[:8])


@dataclass
class Target:
    labels: np.ndarray
    mean: float
    sd: float
    correction: np.ndarray

    def restore(self, standardized):
        return np.asarray(standardized, dtype=float) * self.sd + self.mean + self.correction


def axis_design(x, y, train, db):
    """All fits and all matching constraints use only the training rows."""
    if db not in ("jarvis", "mp"):
        raise ValueError(db)
    X = x[train]
    e = y[train]
    np.testing.assert_allclose(X.sum(1), 1.0, atol=1e-12, rtol=0)
    beta = np.linalg.lstsq(X, e, rcond=1e-9)[0]
    mu = e.mean()
    u = X @ beta - mu
    if u.std() < 1.0e-12:
        raise ValueError("The reference axis has negligible length")
    design = {}
    stream = 730000 if db == "jarvis" else 840000
    # MP uses the original simultaneous construction for the 32 test axes.
    keys = range(1 if db == "jarvis" else 17, 49)
    cols = []
    for j in keys:
        b = np.random.default_rng(stream + j).standard_normal(X.shape[1])
        b -= X.mean(0) @ b
        if j in subset(db):
            design["n%02d" % j] = b * (u.std() / (X @ b).std())
        if db == "jarvis":
            b -= (beta - mu) * (u @ (X @ b) / (u @ u))
            b *= u.std() / (X @ b).std()
            design["a%02d" % j] = b
        else:
            cols.append(np.random.default_rng(stream + j).standard_normal(X.shape[1]))
    if db == "mp":
        B = np.column_stack(cols)
        B -= X.mean(0) @ B
        B -= (beta - mu)[:, None] * (u @ (X @ B) / (u @ u))[None, :]
        B *= u.std() / (X @ B).std(0)
        design.update({"a%02d" % j: B[:, i] for i, j in enumerate(keys)})
    return beta, design


def target(data, db, name, fit=None):
    """The correction adds the inverse shift for the test set. No test-label fit."""
    t, i, x, y = [data[k] for k in ("train", "test", "c", "y")]
    beta, axes = fit if fit is not None else axis_design(x, y, t, db)
    mu, sd = y[t].mean(), y[t].std()
    lin = x @ beta
    u = lin - mu
    if name == "proj-physical":
        labels, mean, sd, lin_test, covered = residual_protocol(
            x[t], y[t] + data["offset"][t], x[i]
        )
        if not np.all(covered):
            raise ValueError("Some test compositions lie outside the training row space")
        output = np.zeros(len(y), dtype="f")
        output[t] = labels
        return Target(output, mean, sd, lin_test - data["offset"][i])
    if name == "mirror":
        return Target(((y - 2 * u - mu) / sd).astype("f"), mu, sd, 2 * u[i])
    if name == "base":
        delta = np.zeros_like(y)
    elif name == "physical":
        delta = -data["offset"]
    elif name == "proj":
        delta = lin
    elif re.fullmatch(r"[an]\d\d[pm]", name) and name[:-1] in axes:
        v = x @ axes[name[:-1]]
        sign = 1 if name[-1] == "p" else -1
        delta = u - sign * v
        if db == "jarvis":
            labels = mu + (y - lin) + sign * v
            return Target(((labels - mu) / sd).astype("f"), mu, sd, delta[i])
    else:
        raise ValueError(f"Unknown target {name!r} for {db}")
    values = y - delta
    if name == "proj":
        values = np.round(values, 6)
    mu, sd = values[t].mean(), values[t].std()
    labels = ((values - mu) / sd).astype("f")
    if db == "mp":
        labels[i] = 0.0
    return Target(labels, mu, sd, delta[i])


def residual_protocol(X, y, xt, decimals=6):
    """Fit one reference using training rows only, with an identifiability test.

    Returns standardized training labels, mean, standard deviation, fitted
    elemental baseline on the test set, and a row-space coverage mask.
    An uncovered test correction cannot be identified for arbitrary shifts.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xt = np.atleast_2d(np.asarray(xt, dtype=np.float64))
    beta = np.linalg.lstsq(X, y, rcond=1.0e-9)[0]
    projector = np.linalg.pinv(X, rcond=1.0e-9) @ X
    covered = np.max(abs(xt @ projector - xt), axis=1) < 1.0e-9
    residual = y - X @ beta
    if decimals is not None:
        residual = np.round(residual, decimals)
    mu, sd = residual.mean(), residual.std()
    if not sd > 1.0e-14:
        raise ValueError("Residual variance is zero or undefined")
    return ((residual - mu) / sd).astype("f"), mu, sd, xt @ beta, covered
