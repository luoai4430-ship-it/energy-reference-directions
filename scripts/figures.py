"""Regenerate the four article figures as vector PDFs from the archived data."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np

from replay import ROOT, RESULTS, SRC, DATA, MODEL, read, lookup

NAVY, TEAL, OCHRE, PALE, GRID = "#193450", "#00796D", "#AC4918", "#779BAC", "#DDE5E8"
comparisons = [("jarvis", k) for k in MODEL] + [("mp", "original")]
names = [d.upper() + "  " + MODEL[k] for d, k in comparisons]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "mathtext.fontset": "dejavusans",
        "text.color": NAVY,
        "axes.edgecolor": "#92A2A9",
        "axes.labelcolor": NAVY,
        "axes.labelsize": 9.5,
        "axes.linewidth": 0.7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.compression": 9,
    }
)


def title(ax, letter, wording, x=0, y=1.055):
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=12,
        weight="bold",
        va="baseline",
        clip_on=False,
    )
    ax.text(
        x + 0.097,
        y,
        wording,
        transform=ax.transAxes,
        fontsize=10.2,
        weight="bold",
        va="baseline",
        clip_on=False,
    )


def key(color, mark, label, style="None"):
    return Line2D(
        [], [], marker=mark, markersize=6, lw=1.7, color=color, label=label, linestyle=style
    )


def save(fig, n, args):
    stem = args.out / f"fig{n}"
    fig.savefig(
        stem.with_suffix(".pdf"),
        metadata={"CreationDate": None, "Creator": "energy-reference-directions"},
    )
    if args.png:
        args.png.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.png / f"fig{n}.png", dpi=148)
    plt.close(fig)


def strip(ax):
    summary = read(SRC / "contrasts/axis_contrasts.csv")
    for i, (db, k) in enumerate(comparisons):
        y = 3 - i
        with np.load(DATA / f"{db}.npz", allow_pickle=False) as z:
            data = (z[k + "_axes"][:, 0] - z[k + "_ref"][:2, 0].mean(0)).sum(-1).mean(-1) / z[
                "group_size"
            ].sum()
        rec = lookup(
            summary, dataset=db, model=k, n_axes=32, epochs=24, outcome="curve", term="axis"
        )
        est, lo, hi = [float(rec[s]) for s in ["estimate", "low", "high"]]
        np.testing.assert_allclose(data.mean(), est, atol=1.0e-7)
        # Horizontal positions are observed values. Vertical offsets separate nearby points.
        stack = []
        for x in np.sort(data):
            level = next(j for j in range(32) if all(abs(x - u) > 0.23 for u, h in stack if h == j))
            stack.append((x, level))
        span = max(h for _, h in stack)
        ax.scatter(
            *zip(
                *[
                    (x, y + 0.112 + (h - span / 2) * min(0.082, 0.38 / max(1, span)))
                    for x, h in stack
                ]
            ),
            s=12,
            color=TEAL,
            edgecolor="white",
            lw=0.3,
            zorder=3,
        )
        ax.plot([lo, hi], [y - 0.22] * 2, lw=1.6, color=NAVY, solid_capstyle="round")
        ax.plot(est, y - 0.22, "D", ms=5.6, color=NAVY)
    ax.set(
        yticks=range(4),
        yticklabels=names[::-1],
        ylim=(-0.58, 3.57),
        xlim=(0, 16),
        xticks=[0, 4, 8, 12, 16],
    )
    ax.set_xlabel("Increase in mean MAE (meV/atom)")
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0, pad=5, labelsize=8.4)
    ax.legend(
        handles=[key(TEAL, "o", "One axis"), key(NAVY, "D", "Mean and 95% CI", "-")],
        loc="lower center",
        bbox_to_anchor=(0.49, 1.001),
        ncol=2,
        handlelength=1.65,
        fontsize=8.3,
        columnspacing=1.25,
    )


def budget(ax, db, letter):
    rows = [r for r in read(DATA / "criterion.csv") if r["dataset"] == db]
    trials = []
    for alt, col, style in [(False, TEAL, "-"), (True, OCHRE, "--")]:
        values = np.array(
            [
                [r[f"epoch_{j}"] for j in range(2, 97, 2)]
                for r in rows
                if r["target"].startswith("a") == alt
            ],
            float,
        )
        hit = values <= 80.0
        consecutive = hit[:, 1:] & hit[:, :-1]
        assert consecutive.any(1).all()
        times = np.sort((consecutive.argmax(1) + 2) * 260)
        trials.append(times.mean())
        x, c = np.unique(times, return_counts=True)
        ax.step(
            np.r_[2000, x, 8200],
            np.r_[0, np.cumsum(c) / c.sum(), 1],
            where="post",
            color=col,
            lw=1.85,
            ls=style,
            zorder=4,
        )
    title(ax, letter, db.upper())
    ax.text(
        0.985,
        1.055,
        f"+{100*(trials[1]/trials[0]-1):.1f}% updates",
        ha="right",
        transform=ax.transAxes,
        color=OCHRE,
        weight="bold",
        fontsize=9.1,
    )
    ax.set(
        xlim=(2000, 8200),
        ylim=(-0.025, 1.045),
        xticks=[2000, 4000, 6000, 8000],
        yticks=np.arange(0, 1.01, 0.25),
        xlabel="Parameter updates",
    )
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y")
    if db == "jarvis":
        ax.set_ylabel("Runs reaching target")


def fig1(args):
    f = plt.figure(figsize=(7.4, 5.75))
    a = f.add_axes([0.052, 0.598, 0.293, 0.31])
    title(a, "a", "Matched targets", x=-0.045, y=1.155)
    a.set(xlim=(-1.49, 1.49), ylim=(-1.35, 1.35), aspect="equal")
    a.axis("off")
    a.add_patch(Circle((0, 0), 1, ls=(0, (3, 2)), ec=PALE, lw=1.25, fill=False))
    a.plot([0, 0.17, 0.17], [0.17, 0.17, 0], color=PALE, lw=1)
    for x, y, tag in [(1, 0, "+u"), (-1, 0, "-u"), (0, 1, "+v"), (0, -1, "-v")]:
        c = TEAL if x else OCHRE
        a.annotate(
            "",
            (x, y),
            (0, 0),
            arrowprops={"arrowstyle": "-|>", "lw": 1.9, "color": c, "shrinkA": 0, "shrinkB": 0},
        )
        a.text(1.255 * x, 1.21 * y, "$" + tag + "$", va="center", ha="center", fontsize=11, color=c)
    a.scatter(0, 0, s=13, c=NAVY, zorder=5)
    a.text(0.5, -0.15, r"Fixed mean and residual", ha="center", transform=a.transAxes, fontsize=8.7)
    b = f.add_axes([0.623, 0.59, 0.345, 0.30])
    title(b, "b", "Cost by reference axis", x=-0.60, y=1.22)
    strip(b)
    budget(f.add_axes([0.106, 0.136, 0.36, 0.292]), "jarvis", "c")
    budget(f.add_axes([0.600, 0.136, 0.36, 0.292]), "mp", "d")
    f.legend(
        handles=[
            key(TEAL, "", "Formation energy (5 runs)", "-"),
            key(OCHRE, "", "Replacement targets (80 runs)", "--"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.002),
        ncol=2,
        handlelength=3.1,
    )
    save(f, 1, args)


def fig2(args):
    f, axs = plt.subplots(1, 2, figsize=(7.4, 3.42), sharey=True)
    f.subplots_adjust(left=0.107, right=0.973, top=0.865, bottom=0.24, wspace=0.18)
    for m, (a, db) in enumerate(zip(axs, ["jarvis", "mp"])):
        d = json.loads((SRC / f"representation/endpool/{db}.json").read_text())["curve"]
        title(a, "ab"[m], db.upper())
        for key_, marker, col, ls in [("frozen", "s", OCHRE, "--"), ("end", "o", TEAL, "-")]:
            pairs = [d[f"{key_}_{v}"] for v in ("pre", "post")]
            y = np.array([r["D"] for r in pairs])
            ci = np.array([r["ci"] for r in pairs]).T
            x = np.array([0.0, 1.0]) + (-0.035 if key_ == "frozen" else 0.035)
            a.errorbar(
                x,
                y,
                yerr=abs(ci - y),
                fmt=marker,
                ls=ls,
                color=col,
                lw=1.6,
                markersize=5.7,
                elinewidth=1.2,
                capthick=1.1,
                capsize=3,
                zorder=4,
            )
            for j in range(2):
                a.text(
                    x[j],
                    ci[1, j] + 1.5 if key_ == "frozen" else ci[0, j] - 1.3,
                    f"{y[j]:.2f}",
                    va="bottom" if key_ == "frozen" else "top",
                    ha="center",
                    color=col,
                    fontsize=8.5,
                )
        a.set(
            xticks=[0, 1],
            xticklabels=["Before pooling", "After pooling"],
            xlim=(-0.27, 1.27),
            yticks=[0, 10, 20, 30, 40],
            ylim=(0, 47),
        )
        a.grid(axis="y")
    axs[0].set_ylabel(r"Directional gap $D$ (meV/atom)")
    f.legend(
        handles=[
            key(OCHRE, "s", "Frozen backbone", "--"),
            key(TEAL, "o", "End-to-end training", "-"),
        ],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        handlelength=2.9,
    )
    save(f, 2, args)


def fig3(args):
    f, axs = plt.subplots(1, 3, figsize=(7.45, 2.90))
    f.subplots_adjust(left=0.218, right=0.97, top=0.78, bottom=0.21, wspace=0.27)
    index = read(RESULTS / "statistics.csv")
    for i, (db, k) in enumerate(comparisons):
        y = 3 - i
        ranks = read(SRC / "direction" / ("mp" if db == "mp" else "") / "ranking_joint.csv")
        total = float(lookup(ranks, model=k, metric="B")["estimate"])
        gap = float(
            lookup(
                index, dataset=db.upper(), model=MODEL[k], metric="large-gap same-seed flip rate B"
            )["estimate"]
        )
        axs[0].plot([gap, total], [y, y], color=PALE, lw=1.7)
        axs[0].plot(gap, y, "^", ms=6.1, color=OCHRE)
        axs[0].plot(total, y, "o", ms=5.8, color=TEAL)
        for a, metric, col in [(axs[1], "symmetric", TEAL), (axs[2], "hit_change", NAVY)]:
            r = lookup(ranks, model=k, metric=metric)
            val, lo, hi = [float(r[p]) for p in ["estimate", "low", "high"]]
            a.plot([lo, hi], [y, y], lw=1.7, color=col)
            a.plot(val, y, "D", ms=5.4, color=col)
    for i, a in enumerate(axs):
        a.set(yticks=range(4), yticklabels=names[::-1] if not i else [""] * 4, ylim=(-0.6, 3.6))
        a.tick_params(axis="y", length=0, pad=6, labelsize=8.25)
        a.grid(axis="y")
        if i:
            a.axvline(0, c=PALE, lw=1, ls="--")
        title(
            a,
            "abc"[i],
            ["Top-choice flips", "Excess disagreement", "Hit-rate change"][i],
            x=-0.08 if i else -0.03,
            y=1.087,
        )
    axs[0].set(xticks=[15, 20, 25, 30, 35], xlim=(13, 36), xlabel=r"$B$ (%)")
    axs[1].set(xticks=[0, 1, 2, 3, 4], xlim=(-0.3, 4.4), xlabel=r"$S$ (percentage points)")
    axs[2].set(
        xticks=[-2, -1, 0, 1, 2], xlim=(-2.55, 2.25), xlabel=r"$\Delta H$ (percentage points)"
    )
    f.legend(
        handles=[key(TEAL, "o", "All formulas"), key(OCHRE, "^", "True gap > 50 meV/atom")],
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.012, 1.009),
        handlelength=1,
        columnspacing=1.4,
        fontsize=8.5,
    )
    save(f, 3, args)


def figs(args):
    f, axs = plt.subplots(1, 2, figsize=(7.45, 4.07))
    f.subplots_adjust(left=0.122, right=0.904, bottom=0.233, top=0.795, wspace=0.68)
    rows = read(SRC / "nonorthogonal/paired_axes.csv")
    for j, (db, a) in enumerate(zip(["jarvis", "mp"], axs)):
        entries = sorted(
            (r for r in rows if r["dataset"] == db and r["metric"] == "curve"),
            key=lambda r: float(r["abs_cos"]),
        )
        assert len(entries) == 8
        title(a, "ab"[j], db.upper(), x=-0.34, y=1.161)
        a.set(
            yticks=range(8),
            yticklabels=[""] * 8,
            ylim=(-0.6, 7.6),
            xlim=(2, 14),
            xticks=[2, 5, 8, 11, 14],
            xlabel=r"Directional gap $D$ (meV/atom)",
        )
        a.tick_params(axis="y", length=0)
        a.grid(axis="x")
        for x, lab in [(-0.304, "Axis"), (-0.121, r"$|\cos\theta|$"), (1.132, "Change")]:
            a.text(x, 1.039, lab, transform=a.transAxes, ha="center", fontsize=8.6, weight="bold")
        for i, r in enumerate(entries):
            y = 7 - i
            x1, x2 = [float(r["D_" + c]) for c in ("orthogonal", "nonorthogonal")]
            a.plot([x1, x2], [y, y], c=PALE, lw=1.45)
            a.plot(x1, y, "o", mec=TEAL, mew=1.4, mfc="white", ms=6.5)
            a.plot(x2, y, "D", mec="white", mew=0.5, mfc=OCHRE, ms=5.9)
            for x, v in [
                (-0.304, r["axis"]),
                (-0.121, f"{float(r['abs_cos']):.3f}"),
                (1.132, f"{float(r['paired_change']):+.2f}"),
            ]:
                a.text(
                    x,
                    y,
                    v.replace("-", "−"),
                    va="center",
                    ha="center",
                    transform=a.get_yaxis_transform(),
                    fontsize=8.8,
                )
    f.legend(
        handles=[
            Line2D([], [], marker="o", color=TEAL, mfc="white", ls="None", label="Orthogonal"),
            key(OCHRE, "D", "Without orthogonalization"),
        ],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
    )
    save(f, "S1", args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--png", type=Path, help="optional directory for raster previews")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for make in (fig1, fig2, fig3, figs):
        make(args)
