"""Rebuild the frozen readout control in Table S7 on CPU, including intervals."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .models import CrystalEnergy, pack
from .targets import axis_design
from .train import graphs

ROOT = Path(__file__).resolve().parents[1]


def representations(folder, t, h):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tree = graphs(folder)

    def chunks(index):
        return [
            pack(tree, index[j : j + 196], torch.device("cpu")) for j in range(0, len(index), 196)
        ]

    train, holdout = chunks(t), chunks(h)
    del tree
    for seed in range(50121, 50126):
        torch.manual_seed(seed)
        net = CrystalEnergy().eval()
        outputs = []

        def collect(layer, args):
            outputs.append(args[0].detach().numpy().copy())

        hook = net.output.register_forward_pre_hook(collect)
        with torch.no_grad():
            for b in train:
                net(b)
            left = np.vstack(outputs).astype(float)
            outputs.clear()
            for b in holdout:
                net(b)
            right = np.vstack(outputs).astype(float)
        hook.remove()
        assert left.shape == (len(t), 65) and right.shape == (len(h), 65)
        print("Features extracted for seed", seed, flush=True)
        yield seed, left, right


def bootstrap(tensor, groups, rseed, boots=5000, verify=True):
    # shape axes, outcomes, seeds, structures. Paired differences precede the resampling.
    n, m, s, l = tensor.shape
    assert l == len(groups)
    codes, iv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    G = len(cnt)
    order = np.argsort(groups)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    sums = np.add.reduceat(tensor[..., order], start, axis=-1)
    np.testing.assert_allclose(sums.sum(-1), tensor.sum(-1), rtol=1e-10, atol=1e-8)
    rng = np.random.default_rng(rseed)
    aw = rng.multinomial(n, np.ones(n) / n, size=boots) / n
    sw = rng.multinomial(s, np.ones(s) / s, size=boots) / s
    boot = []
    for k in range(0, boots, 100):
        sel = slice(k, min(boots, k + 100))
        weights = rng.multinomial(G, np.ones(G) / G, size=len(aw[sel]))
        den = weights @ cnt
        gathered = (weights @ sums.reshape(-1, G).T).reshape(len(den), n, m, s) / den[
            :, None, None, None
        ]
        avg = np.einsum("bams,ba,bs->bm", gathered, aw[sel], sw[sel], optimize=True)
        if verify and k == 0:
            for j in range(2):
                xx = weights[j][iv]
                manual = np.einsum(
                    "amsl,a,s,l->m", tensor, aw[j], sw[j], xx / xx.sum(), optimize=True
                )
                np.testing.assert_allclose(avg[j], manual, rtol=1e-10, atol=1e-9)
        boot.append(avg)
    return np.concatenate(boot)


def features(db, folder):
    ds = db.upper()
    with np.load(folder / "data.npz", allow_pickle=False) as d:
        x, y, t, test = [d[key] for key in ("c", "y", "train", "test")]
        h = test[~d["criterion"]]
        groups = d["gid"][h]
    u, design = axis_design(x, y, t, db)
    orth = np.column_stack([design[f"a{j}"] for j in range(17, 49)])
    mu = x[t].mean(0)
    Z, Zh = x[t] - mu, x[h] - mu
    base = 730000 if ds == "JARVIS" else 840000
    b = np.column_stack(
        [np.random.default_rng(base + i).standard_normal(x.shape[1]) for i in range(17, 49)]
    )
    b *= (Z @ u).std() / (Z @ b).std(0)
    B = np.column_stack([u, orth, b])
    A = Z @ B
    T = Zh @ B
    np.testing.assert_allclose(A.mean(0), 0.0, atol=1e-10)
    np.testing.assert_allclose(A.std(0), A[:, 0].std(), atol=1e-10)
    r = y[t] - x[t] @ u
    rh = y[h] - x[h] @ u
    # Fit target differences and the residual with the same coefficient map. The common intercept is implicit.
    Y = np.column_stack([r, A])
    Yh = np.column_stack([rh, T])
    draws = {}
    for seed, H, Hh in representations(folder, t, h):
        for mode in ("graph", "graph_and_composition"):
            tf = H if mode == "graph" else np.column_stack([H, Z])
            hf = Hh if mode == "graph" else np.column_stack([Hh, Zh])
            scale = tf.std(0)
            scale = np.where(scale > 0, scale, 1.0)
            xh = (hf - tf.mean(0)) / scale
            xt = (tf - tf.mean(0)) / scale
            sol, _, rank, sv = np.linalg.lstsq(xt, Y - Y.mean(0), rcond=1e-10)
            err = xh @ sol + Y.mean(0) - Yh
            train_err = xt @ sol + Y.mean(0) - Y
            grad = np.max(np.abs(xt.T @ train_err)) / len(xt)
            # Sign-averaged MAE computed after back transformation to conventional formation energies.
            pp = np.abs(err[:, [0]] + err[:, 1:])
            pm = np.abs(err[:, [0]] - err[:, 1:])
            errs = (pp + pm) * 500
            curve = errs.mean(0)
            draws.setdefault(mode, []).append(errs)
            etrain = np.sqrt(np.mean(train_err[:, 1:] ** 2, axis=0)) * 1000
            # Independent cross-check. Fit both signed targets directly on a subset,
            # with an explicit intercept and unstandardized columns.
            if seed == 50121:
                take = np.array([0, 1, 16, 32, 33, 48, 64])
                trlabels = r[:, None] + np.column_stack([A[:, take], -A[:, take]]) + y[t].mean()
                teshift = T[:, [0]] - np.column_stack([T[:, take], -T[:, take]])
                designs = np.column_stack([tf, np.ones(len(t))])
                pred = (
                    np.column_stack([hf, np.ones(len(h))])
                    @ np.linalg.lstsq(designs, trlabels, rcond=1.0e-10)[0]
                    + teshift
                )
                v = np.mean(np.abs(pred - y[h, None]), axis=0) * 1000
                np.testing.assert_allclose(
                    curve[take], v.reshape(2, -1).mean(0), rtol=1.0e-10, atol=1.0e-7
                )
            if mode != "graph":
                assert max(etrain) < 1e-6 and np.ptp(curve) < 1e-6
            assert grad < 1e-7

    for mode in ("graph", "graph_and_composition"):
        one = np.array(draws[mode])  # seed, structure, original and 64 replacements
        contrast = one[:, :, 1:] - one[:, :, [0]]
        tensor = contrast.transpose(2, 0, 1)
        T = np.stack([tensor[:32], tensor[32:], tensor[32:] - tensor[:32]], axis=1)
        if mode == "graph":
            seed = 221214 if ds == "JARVIS" else 221215
            bs = bootstrap(T, groups, seed, boots=5000)
            for col, term in enumerate(["orthogonal", "nonorthogonal", "change"]):
                low, high = np.quantile(bs[:, col], [0.025, 0.975])
                result = np.array([T[:, col].mean(), low, high])
                print(ds, term, "paired 95%", np.round(result, 4))
                with (ROOT / "results/source/nonorthogonal/readout_intervals.csv").open() as f:
                    row = next(
                        r
                        for r in csv.DictReader(f)
                        if r["dataset"] == ds and r["condition"] == term
                    )
                np.testing.assert_allclose(
                    result,
                    [float(row[k]) for k in ("estimate", "low", "high")],
                    rtol=0,
                    atol=1.0e-5,
                )
        else:
            err = np.abs(tensor).max()
            print(ds, "graph + composition, maximum absolute shift", err)
            assert err < 1.0e-6


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["jarvis", "mp"])
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    features(args.dataset, args.inputs)
