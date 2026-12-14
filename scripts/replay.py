"""Replay the paired estimators from compact arrays. Only NumPy is required."""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SRC = RESULTS / "source"
DATA = RESULTS / "compact"
SEEDS = [80931, 42, 7, 1234, 617]
MODEL = {"original": "CrystalEnergy", "cgcnn": "CGCNN", "schnet": "SchNet"}
ROWS = []


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def lookup(rows, **where):
    hits = [r for r in rows if all(r[k] == str(v) for k, v in where.items())]
    if len(hits) != 1:
        raise ValueError((where, len(hits)))
    return hits[0]


def compare(db, model, label, estimate, samples, reference):
    """Compare unrounded values, including interval endpoints if resampling."""
    values = [float(estimate)]
    if samples is not None:
        values.extend(np.quantile(samples, [0.025, 0.975]))
    np.testing.assert_allclose(
        values,
        np.array(reference[: len(values)], float),
        rtol=0,
        atol=1e-7,
        err_msg=f"{db}/{model}/{label}",
    )
    ROWS.append([db, MODEL[model], label, *values] + (["", ""] if len(values) == 1 else []))


def interval(row, first="estimate"):
    return [row[k] for k in (first, "low", "high")]


def weights(n, rng, size=5000):
    return rng.multinomial(n, np.ones(n) / n, size=size) / n


def regression(db, k, z, full):
    """The reference is the mean of the two signs unless specified."""
    groups = z["group_size"]
    ref, mirror, proj = z[k + "_ref"]
    axis = z[k + "_axes"]
    assert axis.shape == (32, 2, 5, len(groups))
    gap = axis - (ref + mirror) / 2
    residual = (proj - ref)[None]
    np.testing.assert_allclose(axis - ref, gap + (mirror - ref) / 2, atol=1e-9)
    assert np.all(gap[:, 0].sum(-1).mean(-1) > 0)
    saved = read(SRC / "contrasts/axis_contrasts.csv")
    published = lookup(
        read(SRC / "diagnostics/residual_controls.csv"), dataset=db.upper(), model=MODEL[k]
    )
    # The formula resampling is independent of the axes and seeds, but shared
    # across all alternatives. Divide by the number of structures in each draw.
    if full:
        rng = np.random.default_rng(91210 + len(groups))
        wf = weights(len(groups), rng)
        ws, wa = weights(5, rng), weights(32, rng)

    def evaluate(values, axes, fields, targets, tag):
        mean = values.sum(-1).mean((0, 2)) / groups.sum()
        b = None
        if full:
            b = resample(values, groups, wf, ws, axes)
        for j, f in enumerate(fields):
            compare(db, k, tag + "_" + f, mean[j], None if b is None else b[:, j], targets[j])

    def contrast(n, epochs, endpoint, term="axis"):
        item = lookup(
            saved, dataset=db, model=k, n_axes=n, epochs=epochs, outcome=endpoint, term=term
        )
        return interval(item)

    endpoints = ("curve", "final")
    evaluate(gap, wa if full else None, endpoints, [contrast(32, 24, m) for m in endpoints], "D")
    evaluate(
        residual,
        np.ones((5000, 1)),
        endpoints,
        [[published[m + "_" + f] for f in ("delta", "low", "high")] for m in endpoints],
        "S8_residual",
    )
    if k != "original":
        return
    index = z["selected"] - 17
    short = gap[index]
    long = z["long"] - z["long_ref"].mean(0)
    if full:
        del wf
        rng = np.random.default_rng(98202)
        wf = weights(len(groups), rng)
        wa, ws = weights(8, rng), weights(5, rng)
    for n, v in [(24, short[:, 1:]), (96, long), ("96_minus_24", long - short[:, 1:])]:
        evaluate(v, wa if full else None, ["final"], [contrast(8, n, "final")], "S1_" + str(n))
    nonorth = z["nonorthogonal"] - (ref + mirror) / 2
    changed = nonorth - short
    items = read(SRC / "nonorthogonal/comparison.csv")
    if full:
        del wf
        rng = np.random.default_rng(621214 if db == "jarvis" else 621215)
        wa, ws = weights(8, rng), weights(5, rng)
        wf = weights(len(groups), rng)
    for term, array in [
        ("orthogonal", short),
        ("nonorthogonal", nonorth),
        ("nonorthogonal_minus_orthogonal", changed),
    ]:
        checks = [interval(lookup(items, dataset=db, metric=m, contrast=term)) for m in endpoints]
        evaluate(array, wa if full else None, endpoints, checks, "S6_" + term)


def resample(tensor, counts, wf, ws, wa):
    """tensor axes: replacement, outcome, seed, formula. Entries are sums."""
    a, m, s, g = tensor.shape
    draws = np.empty((len(wf), m))
    for i in range(0, len(wf), 250):
        r = slice(i, i + 250)
        values = wf[r] @ tensor.reshape(-1, g).T
        reduced = values.reshape(-1, a, m, s) / (wf[r] @ counts)[:, None, None, None]
        draws[r] = np.einsum("bams,ba,bs->bm", reduced, wa[r], ws[r], optimize=True)
    return draws


def placement(db, full):
    data = read(SRC / f"representation/endpool/{db}_epochs.csv")
    saved = json.loads((SRC / f"representation/endpool/{db}.json").read_text(encoding="utf8"))
    groups = ["end_pre", "end_post", "frozen_pre", "frozen_post"]
    # Keep the same axes and seeds in the four cells of the design.
    order = ["base", "mirror"] + [n[:-1] + sign for n in saved["axes"] for sign in "pm"]
    assert [(int(r["seed"]), r["group"], r["target"]) for r in data] == [
        (seed, group, name) for seed in SEEDS for group in groups for name in order
    ]
    x = np.array([[r[str(e)] for e in range(1, 25)] for r in data], float)
    y = x.reshape(5, 4, 9, 2, 24).mean(3)
    rng = np.random.default_rng(31495)
    ws, wa = weights(5, rng, 10000), weights(8, rng, 10000)
    for tag, v in [("curve", y.mean(-1)), ("final", y[..., -1])]:
        gap = v[:, :, 1:] - v[:, :, :1]
        boot = np.einsum("bs,ska,ba->bk", ws, gap, wa)
        for name, c in [
            ("frozen", [0, 0, -1, 1]),
            ("end", [-1, 1, 0, 0]),
            ("interaction", [-1, 1, 1, -1]),
        ]:
            a = saved[tag][name]
            compare(
                db,
                "original",
                "placement_" + tag + "_" + name,
                gap.mean((0, 2)) @ c,
                boot @ c if full else None,
                [a["delta"], *a["ci"]],
            )


def time_to_threshold(db, z, full):
    rows = [r for r in read(DATA / "criterion.csv") if r["dataset"] == db]
    assert len(rows) == 85

    def one(tag):
        y = np.array(
            [
                [lookup(rows, target=tag, seed=s)[f"epoch_{j}"] for j in range(2, 97, 2)]
                for s in SEEDS
            ],
            float,
        )
        hit = y <= 80
        consecutive = hit[:, 1:] & hit[:, :-1]
        assert consecutive.any(1).all()
        return (np.argmax(consecutive, axis=1) + 2) * 260

    x1 = np.array([np.mean([one(f"a{a}{side}") for side in "pm"], axis=0) for a in z["selected"]])
    x0 = one("base")
    d = x1 - x0
    target = lookup(
        read(SRC / "direction/robust/budget_effects.csv"),
        dataset=db,
        model="original",
        mode="std",
        target="random",
        reference="base",
        epochs=96,
        metric="steps",
    )
    np.testing.assert_allclose(
        [x1.mean(), x0.mean()], [float(target["target_mean"]), float(target["ref_mean"])]
    )
    rng = np.random.default_rng(98013)
    axes, seeds = rng.integers(8, size=(10000, 8)), rng.integers(5, size=(10000, 5))
    samples = d[axes[:, :, None], seeds[:, None, :]].mean((1, 2))
    compare(
        db,
        "original",
        "extra_updates",
        d.mean(),
        samples if full else None,
        interval(target, "delta"),
    )


def decisions(db, k, z, full):
    """Ordinal choice indexes preserve all equalities within a formula."""
    y, ptr = z["gaps_eV"], z["group_ptr"]
    b, x = z[k + "_base_choice"], z[k + "_choice"]
    g = len(ptr) - 1
    assert x.shape == (32, 2, 5, g) and b.shape == (5, g)
    assert (x < np.diff(ptr)).all() and (b < np.diff(ptr)).all()
    truth = y[ptr[:-1] + b.astype(int)]
    alt = y[ptr[:-1] + x.astype(int)]
    saved = read(
        SRC
        / ("direction/ranking_joint.csv" if db == "jarvis" else "direction/mp/ranking_joint.csv")
    )
    # Different seed labels are required even when an initialization occurs
    # multiple times in one bootstrap draw.
    offdiag = ~np.eye(5, dtype=bool)
    if full:
        rng = np.random.default_rng(66173 + g)
        wf = np.empty((5000, g))
        for i in range(0, 5000, 100):
            draw = rng.integers(g, size=(100, g)) + g * np.arange(100)[:, None]
            wf[i : i + 100] = np.bincount(draw.ravel(), minlength=100 * g).reshape(100, g) / g
        m = rng.multinomial(5, np.full(5, 0.2), size=5000)
        bad = m.max(1) == 5
        while bad.any():
            m[bad] = rng.multinomial(5, np.full(5, 0.2), int(bad.sum()))
            bad = m.max(1) == 5
        pairs = (m[:, :, None] * m[:, None, :])[:, offdiag].astype(float)
        pairs /= pairs.sum(1, keepdims=True)
        wa = weights(32, np.random.default_rng(812011 + g))

    def evaluate(tag, values, paired=False):
        v = values.mean(1)
        if paired:
            v = v[:, offdiag]
        draws = None
        if full:
            ws = pairs if paired else m / 5
            vals = wf @ v.reshape(-1, g).T
            draws = np.einsum("bas,ba,bs->b", vals.reshape(len(wa), 32, -1), wa, ws, optimize=True)
        target = lookup(saved, model=k, metric=tag)
        compare(db, k, "choice_" + tag, v.mean(), draws, interval(target))

    evaluate("B", 100.0 * (x != b))
    evaluate("hit_change", 100.0 * (alt <= 0.005) - 100.0 * (truth <= 0.005))
    evaluate("regret_change", 1000.0 * (alt - truth))
    c0 = np.broadcast_to((b[:, None] != b[None, :]), (32, 2, 5, 5, g))
    c1 = x[:, :, :, None] != x[:, :, None, :]
    q = b[:, None, :] != x[:, :, None, :, :]
    evaluate("C0", 100.0 * c0, True)
    evaluate("C1", 100.0 * c1, True)
    evaluate("D", 100.0 * q, True)  # Q in the paper, legacy D in ranking files
    evaluate("symmetric", 100.0 * q - 50.0 * c0 - 50.0 * c1, True)


def provenance():
    index = read(RESULTS / "statistics.csv")
    assert len(index) == 816
    for i, r in enumerate(index, 1):
        assert int(r["record"]) == i and (RESULTS / r["file"]).is_file()
        if r["low95"]:
            assert float(r["low95"]) <= float(r["estimate"]) <= float(r["high95"])
    for db in ["jarvis", "mp"]:
        split = read(ROOT / "data" / f"{db}_split.csv")
        seen = {}
        for row in split:
            g, part = row["formula_id"], row["partition"]
            assert seen.setdefault(g, part) == part
        assert len(split) == 33881 and sum(r["partition"] == "train" for r in split) == 25443
    manifest = ROOT / "provenance/checksums.sha256"
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf8").splitlines():
            h, rel = line.split("  ", 1)
            assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == h, rel


def main():
    if not __debug__:
        raise SystemExit("Please run without -O. Assertions are part of the audit.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--intervals", action="store_true", help="also recompute paired 95%% bootstrap intervals"
    )
    parser.add_argument("--out", type=Path, help="optional new CSV path")
    global DATA
    parser.add_argument(
        "--compact",
        type=Path,
        default=DATA,
        help="alternative compact arrays to compare with the paper",
    )
    args = parser.parse_args()
    DATA = args.compact
    full = args.intervals
    provenance()
    for db in ["jarvis", "mp"]:
        with np.load(DATA / (db + ".npz"), allow_pickle=False) as file:
            z = dict(file)
        assert z["seed_ids"].tolist() == SEEDS
        for k in (MODEL if db == "jarvis" else ["original"]):
            regression(db, k, z, full)
            decisions(db, k, z, full)
            print(f"{db} {MODEL[k]}: regression and screening verified", flush=True)
        time_to_threshold(db, z, full)
        placement(db, full)
    print("Matched", len(ROWS), "estimates" + (" with paired intervals." if full else "."))
    for row in ROWS:
        if row[2] in (
            "D_curve",
            "extra_updates",
            "S6_nonorthogonal_curve",
            "placement_curve_interaction",
            "choice_symmetric",
        ):
            print(*row[:3], *[f"{v:.4f}" for v in row[3:] if v != ""])
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8", newline="") as stream:
            w = csv.writer(stream, lineterminator="\n")
            w.writerow(["dataset", "model", "measure", "estimate", "low95", "high95"])
            w.writerows(ROWS)


if __name__ == "__main__":
    main()
