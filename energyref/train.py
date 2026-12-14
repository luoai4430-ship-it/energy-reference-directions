"""Train a signed target from scratch using the published split and optimizer."""

import argparse
import hashlib
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn import functional as F
from .models import Crystal, CrystalEnergy, pack
from .targets import target, axis_design, SEEDS


def fingerprint(net):
    return hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters())
    ).hexdigest()


def graphs(folder):
    with np.load(folder / "graphs.npz", allow_pickle=False) as f:
        values = dict(f)
    a, b = values["node_ptr"], values["edge_ptr"]
    return [
        (
            values["z"][l:r],
            values["center"][i:j],
            values["source"][i:j],
            values["distance"][i:j],
            values["volume"][q],
        )
        for q, (l, r, i, j) in enumerate(zip(a, a[1:], b, b[1:]))
    ]


def gap_batches(t, g):
    """Pilot schedule used by both the auxiliary and loss-free controls."""
    rng = np.random.default_rng(1312)
    ids = rng.permutation(t)
    group = g[ids]
    slices = np.split(
        ids[np.argsort(group, kind="stable")],
        np.cumsum(np.unique(group, return_counts=True)[1])[:-1],
    )
    pairs = rng.permutation(np.concatenate([v[: 2 * (len(v) // 2)].reshape(-1, 2) for v in slices]))
    single = rng.permutation([v[-1] for v in slices if len(v) % 2])
    batches = []
    pos = 0
    for j, v in enumerate(np.array_split(pairs, 130)):
        n = min(196, len(t) - 196 * j) - 2 * len(v)
        assert n >= 0 and len(v) > 0
        batches.append((np.r_[v.ravel(), single[pos : pos + n]], len(v)))
        pos += n
    assert np.array_equal(np.sort(np.concatenate([a for a, _ in batches])), np.sort(t))
    assert np.all(g[pairs[:, 0]] == g[pairs[:, 1]]) and len(pairs) == 4833
    return batches, [rng.permutation(130) for _ in range(24)]


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    db = args.dataset
    pilot = args.gap_weight is not None
    if pilot and (
        db != "jarvis"
        or args.model != "original"
        or args.epochs != 24
        or args.target not in ("base", "mirror", "a17p", "a17m")
        or args.placement != "pre"
        or args.freeze != "none"
        or args.affine
    ):
        raise ValueError(
            "Gap pilot uses JARVIS CrystalEnergy, 24 epochs, original axis and axis 17."
        )
    if args.model != "original" and (
        args.placement != "pre" or args.freeze != "none" or args.affine
    ):
        raise ValueError("Placement and module controls use CrystalEnergy only.")
    with np.load(args.inputs / "data.npz", allow_pickle=False) as f:
        d = dict(f)
    t, i, cal = d["train"], d["test"], d["criterion"]
    tree = graphs(args.inputs)
    if len(tree) != len(d["y"]):
        raise ValueError("Mismatched graph order")
    fit = axis_design(d["c"], d["y"], t, db)
    z = target(d, db, args.target, fit)
    if pilot:  # Original pilot applied the centered transformation directly.
        c, B = fit
        raw = d["y"] - d["c"] @ c
        v = d["c"] @ B["a17"]
        u = d["c"] @ c - z.mean
        a = {"base": d["y"] - z.mean, "mirror": raw - u, "a17p": raw + v, "a17m": raw - v}[
            args.target
        ]
        z.labels = (a / z.sd).astype("f")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False

    def make(idx):
        vals = pack(tree, idx, device)
        if args.model == "original":
            return vals
        dist = torch.as_tensor(np.concatenate([tree[j][3] for j in idx]), device=device)
        return vals + ((0.5 + 0.5 * torch.cos(dist * torch.pi / 5))[:, None],)

    if pilot:
        rows, order = gap_batches(t, d["gid"])
    else:
        rng = np.random.default_rng(339)
        ids = rng.permutation(t)
        rows = [(ids[a : a + 196], 0) for a in range(0, len(ids), 196)]
        order = [rng.permutation(len(rows)) for _ in range(args.epochs)]
    tr = []
    for indices, n in rows:
        dif = np.diff(d["y"][indices[: 2 * n]].reshape(-1, 2), axis=1).ravel() / z.sd
        tr.append((make(indices), n, torch.tensor(dif, dtype=torch.float32, device=device)))
    te = [make(i[j : j + 196]) for j in range(0, len(i), 196)]
    del tree
    torch.manual_seed(args.seed)
    net = (
        CrystalEnergy(args.placement, args.affine)
        if args.model == "original"
        else Crystal(args.model)
    ).to(device)
    if args.freeze == "wide":
        # Preserve the initial function by zeroing the new outgoing weights.
        old = net.output
        head = torch.nn.Sequential(
            torch.nn.Linear(65, 252), torch.nn.SiLU(), torch.nn.Linear(252, 1)
        ).to(device)
        with torch.no_grad():
            head[0].weight[:64].copy_(old[0].weight)
            head[0].bias[:64].copy_(old[0].bias)
            head[2].weight.zero_()
            head[2].weight[:, :64].copy_(old[2].weight)
            head[2].bias.copy_(old[2].bias)
        net.output = head
    if args.freeze != "none":
        keys = {
            "backbone": ("output.", "atom_projection."),
            "head": ("output.",),
            "wide": ("output.",),
            "norm": ("output.", "steps.2.norm."),
            "update": ("output.", "steps.2.update."),
            "partial": ("output.", "atom_projection.", "steps.2.norm.", "steps.2.update."),
        }[args.freeze]
        for name, p in net.named_parameters():
            p.requires_grad_(name.startswith(keys))
    init = fingerprint(net)
    opt = torch.optim.AdamW(
        (p for p in net.parameters() if p.requires_grad), lr=0.002, weight_decay=0.0003
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00025)
    labels = torch.as_tensor(z.labels, dtype=torch.float32, device=device)
    curve = []
    losses = []
    pred = []
    epochs = []
    total = np.zeros(len(i))
    keep = (1, 6, 12, 24) if args.epochs == 24 else (24, 48, 96)
    for e, sequence in enumerate(order, 1):
        net.train()
        running = torch.zeros((), device=device)
        for j in sequence:
            batch, n, dy = tr[j]
            opt.zero_grad(set_to_none=True)
            yhat = net(batch)
            loss = F.smooth_l1_loss(yhat, labels[batch[0]], beta=0.1)
            if pilot:
                loss = (
                    loss
                    + args.gap_weight * (yhat[1 : 2 * n : 2] - yhat[: 2 * n : 2] - dy).abs().mean()
                )
            loss.backward()
            opt.step()
            running += loss.detach()
        sched.step()
        losses.append(float(running / len(tr)))
        if args.epochs == 96 and e % 2:
            continue
        net.eval()
        with torch.no_grad():
            raw = torch.cat([net(b) for b in te]).cpu().numpy()
        error = np.abs(z.restore(raw) - d["y"][i]) * 1000
        total += error
        curve.append([e, e * len(tr), error[cal].mean(), error[~cal].mean(), error.mean()])
        if e in keep:
            epochs.append(e)
            pred.append(raw)
            print("Epoch", e, "holdout MAE (meV/atom)", curve[-1][3], flush=True)
    assert np.isfinite(curve).all() and np.isfinite(losses).all()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as f:
        np.savez_compressed(
            f,
            seed=args.seed,
            model=args.model,
            method=args.target,
            init=init,
            end=fingerprint(net),
            loss=losses,
            curve=curve,
            pred=pred,
            checkpoints=epochs,
            integrated=(total / len(curve)).astype("f"),
            labels=hashlib.sha256(z.labels.tobytes()).hexdigest(),
            mean=z.mean,
            sd=z.sd,
            correction=z.correction,
            placement=args.placement,
            freeze=args.freeze,
            affine=args.affine,
            dataset=db,
            gap_weight=args.gap_weight if pilot else -1.0,
        )
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["jarvis", "mp"])
    parser.add_argument("inputs", type=Path, help="directory created by energyref.prepare")
    parser.add_argument("output", type=Path, help="new .npz file")
    parser.add_argument("--model", choices=["original", "cgcnn", "schnet"], default="original")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument(
        "--target",
        default="base",
        help="base, mirror, physical, proj, proj-physical, a17p, a17m, n19p, ...",
    )
    parser.add_argument("--epochs", type=int, default=24, choices=[24, 96])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--placement", choices=["pre", "post"], default="pre")
    parser.add_argument("--affine", action="store_true")
    parser.add_argument(
        "--freeze",
        choices=["none", "backbone", "head", "wide", "norm", "update", "partial"],
        default="none",
        help="backbone trains projection and head. head trains only the head.",
    )
    parser.add_argument(
        "--gap-weight", type=float, choices=[0.0, 0.5], help="enables paired batches, even at zero"
    )
    run(parser.parse_args())
