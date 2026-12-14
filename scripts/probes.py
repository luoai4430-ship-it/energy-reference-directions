"""Recompute Table S3 and the composition-kernel correlations in Section S6.2."""

from replay import MODEL, SEEDS, SRC, read, lookup
import numpy as np
from scipy.stats import rankdata


def rho(x, y):
    a, b = rankdata(x, axis=-1), rankdata(y, axis=-1)
    a -= a.mean(axis=-1, keepdims=True)
    b -= b.mean(axis=-1, keepdims=True)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def paired(x, y):
    rng = np.random.default_rng(79247)
    a = rng.integers(32, size=(10000, 32, 1))
    s = rng.integers(5, size=(10000, 1, 5))
    scores = rho(x[a, s].mean(-1), y[a, s].mean(-1))
    return np.r_[rho(x.mean(1), y.mean(1)), np.quantile(scores, [0.025, 0.975])]


def main():
    for db in ("jarvis", "mp"):
        base = SRC / "direction" / ("mp" if db == "mp" else "")
        rows = read(base / "axis_seed.csv")
        for m in (MODEL if db == "jarvis" else ["original"]):
            table = {(int(r["axis"]), int(r["seed"])): r for r in rows if r["model"] == m}

            def values(key):
                return np.array([[table[j, s][key] for s in SEEDS] for j in range(17, 49)], float)

            y = values("curve")
            for score in ["probe", "neg_align"]:
                result = paired(values(score), y)
                if score == "neg_align":
                    result = -result[[0, 2, 1]]
                    row = lookup(
                        read(SRC / "diagnostics/alignment.csv"), dataset=db.upper(), model=MODEL[m]
                    )
                    fields = ["rho", "joint_low95", "joint_high95"]
                else:
                    row = lookup(
                        read(base / "correlations.csv"), model=m, outcome="curve", score=score
                    )
                    fields = ["rho", "joint_low", "joint_high"]
                np.testing.assert_allclose(
                    result, [float(row[k]) for k in fields], rtol=0, atol=1.0e-7
                )
                print(
                    db,
                    MODEL[m],
                    "alignment" if score == "neg_align" else score,
                    np.round(result, 4),
                )


if __name__ == "__main__":
    main()
