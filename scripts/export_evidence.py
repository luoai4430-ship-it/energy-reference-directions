"""Aggregate grid outputs into a new compact dataset. Never overwrite the release.

The optional --archive-layout switch reads the older authors' directory layout.
No structures, absolute energy labels, weights or graph caches are exported.
"""

from pathlib import Path
import argparse, hashlib, csv, json
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [80931, 42, 7, 1234, 617]


def read(p):
    with np.load(p, allow_pickle=False) as d:
        return dict(d)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(db):
    return sorted(
        sorted(
            range(17, 49), key=lambda i: hashlib.sha256(f"budget-v1:{db}:{i}".encode()).hexdigest()
        )[:8]
    )


def csv_out(path, header, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(header)
        wr.writerows(rows)


def run(db, inputs, outdir, archive_layout, criterion):
    DIR = inputs / "reference_direction_experiment"
    NON = inputs / "reference_nonorthogonal_20261214"
    OUT = outdir
    ARCHIVE = inputs
    p = DIR if db == "jarvis" else DIR / "mp"
    src = ARCHIVE / "reference_seed_experiment" if db == "jarvis" else p
    crit = ARCHIVE / "reference_learning_efficiency" if db == "jarvis" else p
    d = read((src if archive_layout else inputs / db) / "data.npz")
    t, i = d["train"], d["test"]
    g, y = d["gid"][i], d["y"][i]
    group = defaultdict(list)
    for j, v in enumerate(g):
        group[int(v)].append(j)
    multi = [np.array(r) for r in group.values() if len(r) > 1]
    assert len(multi) == (1192 if db == "jarvis" else 923)
    mask = ~(np.load(crit / "criterion.npy") if archive_layout else d["criterion"])
    assert len(set(g[mask]) & set(g[~mask])) == 0
    ids = d["ids"]
    offsets = np.r_[0, np.cumsum([len(a) for a in multi])]
    gap = np.concatenate([y[a] - min(y[a]) for a in multi])
    _, counts = np.unique(g[mask], return_counts=True)
    splits = np.full(len(ids), "train", dtype="<U10")
    splits[i[mask]] = "holdout"
    splits[i[~mask]] = "criterion"
    csv_out(
        OUT / f"{db}_split.csv",
        ["row", "material_id", "formula_id", "partition"],
        zip(range(len(ids)), ids, d["gid"], splits),
    )
    assert np.array_equal(np.flatnonzero(splits == "train"), t)
    assert np.array_equal(np.flatnonzero(splits != "train"), i)
    # Inputs to the formula-level paired bootstrap. Store per-formula error sums,
    # so a formula with several structures is still weighted by its size.
    at = np.r_[0, np.cumsum(counts)[:-1]]
    order = np.argsort(g[mask])
    out = {
        "group_size": counts,
        "gaps_eV": gap,
        "group_ptr": offsets,
        "seed_ids": SEEDS,
        "selected": select(db),
    }
    if archive_layout:
        spec = read(p / "design.npz")
        mu = d["y"][t].mean()
        u = d["c"] @ spec["beta"] - mu
        unsigned = {}
        for key in (
            ["dev", "blind", "mirror", "cgcnn", "schnet"] if db == "jarvis" else ["mp", "mirror"]
        ):
            unsigned.update(json.loads((p / (key + "_hashes.json")).read_text())["hashes"])
        new = json.loads((NON / "complete.json").read_text())["hashes"]
    audit = []

    def read_method(name, model="original", n=24):
        non = name.startswith("n")
        if archive_layout:
            if name == "mirror":
                z = dict(sd=d["y"][t].std(), mu=mu, linear=2 * u[i])
            else:
                z = read((NON / db if non else p) / "targets" / (name + ".npz"))
        vals = []
        choices = []
        for seed in SEEDS:
            if archive_layout:
                f = ("mirror" if name == "mirror" else "runs") + f"/{model}_{name}_{seed}.npz"
                path = (NON / db if non else p) / f
                if n == 96:
                    if db == "jarvis" and name == "base":
                        path = crit / "runs" / f"{seed}_{model}_base.npz"
                        expected = json.loads((crit / "hashes.json").read_text())[
                            f"runs/{path.name}"
                        ]
                    else:
                        path = DIR / "robust" / db / "runs" / f"96_std_{model}_{name}_{seed}.npz"
                        expected = json.loads(
                            (path.parent.parent / "budget_hashes.json").read_text()
                        )["hashes"][f"runs/{path.name}"]
                else:
                    expected = new[db + "/" + f] if non else unsigned[f]
                assert digest(path) == expected, path
                r = read(path)
            else:
                path = inputs / "runs" / f"{db}_{model}_{name}_{n}_{seed}.npz"
                expected = digest(path)
                r = read(path)
                assert (
                    str(r["dataset"]) == db
                    and str(r["model"]) == model
                    and str(r["method"]) == name
                )
                assert str(r["placement"]) == "pre" and str(r["freeze"]) == "none"
                assert float(r["gap_weight"]) < 0 and not bool(r["affine"])
                z = dict(sd=float(r["sd"]), mu=float(r["mean"]), linear=r["correction"])
            if n == 96 and name != "mirror":
                np.testing.assert_array_equal(r["curve"][:, 0], np.arange(2, 97, 2))
                criterion.append([db, name, seed, *r["curve"][:, 2]])
            assert int(r["seed"]) == seed and int(r["checkpoints"][-1]) == n
            native = r["pred"][-1].astype(float)
            restored = native * z["sd"] + z["mu"] + z["linear"]
            final = np.abs(restored[mask] - y[mask]) * 1000
            np.testing.assert_allclose(final.mean(), r["curve"][-1, 3], atol=1e-7, rtol=0)
            if n == 24:
                integ = r["integrated"][mask].astype(float)
                np.testing.assert_allclose(integ.mean(), r["curve"][:, 3].mean(), rtol=2e-7)
                pair = np.stack([integ, final])
            else:
                pair = final[None, :]
            vals.append(np.add.reduceat(pair[:, order], at, axis=-1))
            if n == 24 and not non and name not in ("mirror", "proj"):
                choices.append(
                    np.array([np.argmin(native[refs]) for refs in multi], dtype=np.uint16)
                )
            audit.append(
                [
                    db,
                    model,
                    name,
                    n,
                    seed,
                    expected,
                    str(r["init"]),
                    str(r["end"]),
                    float(r["curve"][:, 3].mean()),
                    float(r["curve"][-1, 3]),
                ]
            )
        return np.stack(vals, axis=1), np.array(choices)

    for model in (["original", "cgcnn", "schnet"] if db == "jarvis" else ["original"]):
        print(db, model, flush=True)
        base, pick = read_method("base", model)
        mirror, _ = read_method("mirror", model)
        proj, _ = read_method("proj", model)
        alts = []
        top = []
        for a in range(17, 49):
            gp = [read_method(f"a{a}{s}", model) for s in "pm"]
            alts.append(np.mean([v[0] for v in gp], axis=0))
            top.append([v[1] for v in gp])
        out[model + "_axes"] = np.stack(alts)
        out[model + "_ref"] = np.stack([base, mirror, proj])
        out[model + "_base_choice"] = pick
        out[model + "_choice"] = np.array(top)
    for name, n in [("a", 96), ("n", 24)]:
        vals = []
        for a in select(db):
            vals.append(np.mean([read_method(f"{name}{a}{s}", n=n)[0] for s in "pm"], axis=0))
        out["long" if n == 96 else "nonorthogonal"] = np.stack(vals)
    out["long_ref"] = np.stack([read_method(m, n=96)[0] for m in ("base", "mirror")])
    np.savez_compressed(OUT / (db + ".npz"), **out)
    csv_out(
        OUT / (db + "_trials.csv"),
        [
            "dataset",
            "model",
            "target",
            "epochs",
            "seed",
            "sha256",
            "init",
            "end",
            "trajectory_mae",
            "final_mae",
        ],
        audit,
    )
    print(db, len(audit), "fits,", len(counts), "held-out formulas")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, help="work directory containing jarvis, mp and runs")
    p.add_argument("output", type=Path, help="new destination directory")
    p.add_argument(
        "--archive-layout", action="store_true", help="read the authors' original archive"
    )
    args = p.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    criterion = []
    for problem in ["jarvis", "mp"]:
        run(problem, args.inputs, args.output, args.archive_layout, criterion)
    assert len(criterion) == 170
    csv_out(
        args.output / "criterion.csv",
        ["dataset", "target", "seed"] + [f"epoch_{n}" for n in range(2, 97, 2)],
        criterion,
    )
