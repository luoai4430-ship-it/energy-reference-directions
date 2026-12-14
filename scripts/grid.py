"""List the archived training matrix, or run a selected subset locally."""

import argparse
import csv
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def trials(db):
    with (ROOT / "results/compact" / f"{db}_trials.csv").open(newline="") as stream:
        yield from csv.DictReader(stream)


def commands(where, work, device=None):
    for db in ("jarvis", "mp"):
        for row in trials(db):
            if any(v is not None and str(v) != row[key] for key, v in where.items()):
                continue
            name = (
                "_".join(row[key] for key in ("dataset", "model", "target", "epochs", "seed"))
                + ".npz"
            )
            out = work / "runs" / name
            args = ["-m", "energyref.train", db, str(work / db), str(out)]
            for key in ("model", "target", "epochs", "seed"):
                args.extend(["--" + key, row[key]])
            if device:
                args.extend(["--device", device])
            yield out, args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("work"))
    for key in ("dataset", "model", "target", "epochs", "seed"):
        p.add_argument("--" + key)
    p.add_argument("--device")
    p.add_argument(
        "--run",
        action="store_true",
        help="execute selected fits in sequence, skipping existing files",
    )
    a = p.parse_args()
    rows = list(
        commands(
            {key: getattr(a, key) for key in ("dataset", "model", "target", "epochs", "seed")},
            a.work,
            a.device,
        )
    )
    if not rows:
        p.error("No archived run matches this selector")
    for file, args in rows:
        if a.run:
            if file.exists():
                print("Skipping existing output", file)
                continue
            subprocess.run([sys.executable] + args, check=True)
        else:
            print(shlex.join(["python"] + args))
    print(f"{len(rows)} matching runs", file=sys.stderr)


if __name__ == "__main__":
    main()
