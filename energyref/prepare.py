"""Recover the study splits and build periodic graphs from original, user-supplied archives."""

from collections import defaultdict, Counter
from pathlib import Path
import argparse
import csv
import hashlib
import json
import zipfile

import numpy as np
import spglib
from jarvis.analysis.thermodynamics.energetics import get_optb88vdw_energy
from pymatgen.core import Composition, Element, Lattice, Structure
from pymatgen.io.cif import CifFile
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
MAX_NEIGHBORS = 14
ENERGY_TOL = 0.001
SHA = "d4c64660e9e1fa45c82bd8868a96ec10162195eed69636445972c05550d8d0d6"


def jarvis_records(archive):
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == SHA
    with zipfile.ZipFile(archive) as archive:
        all_rows = json.loads(archive.read(archive.namelist()[0]))
    refs = get_optb88vdw_energy()
    mu = np.zeros(119)
    z = {e: Element(e).Z for e in refs if Element.is_valid_symbol(e)}
    for e, number in z.items():
        mu[number] = float(refs[e]["energy"])
    partition = Counter()
    errors = []
    records = []
    groups = defaultdict(list)
    seen = set()
    for row in sorted(all_rows, key=lambda r: r["jid"]):
        if row.get("dimensionality") != "3D-bulk" or row.get("func") != "OptB88vdW":
            continue
        a = row["atoms"]
        elements = Counter(a["elements"])
        y, total = row["formation_energy_peratom"], row["optb88vdw_total_energy"]
        if not isinstance(y, (int, float)) or not isinstance(total, (int, float)) or abs(y) > 5:
            partition["missing_or_outliers"] += 1
            continue
        if not elements or any(e not in z for e in elements) or not len(a["elements"]) <= 64:
            partition["unsupported_element_or_atoms"] += 1
            continue
        c = np.bincount([z[e] for e in a["elements"]], minlength=119) / len(a["elements"])
        reference = c @ mu
        error = abs(total - (y + reference))
        errors.append(error)
        if error > ENERGY_TOL:
            partition["outside_reference_tolerance"] += 1
            continue
        d = int(np.gcd.reduce(list(elements.values())))
        tag = tuple(sorted((z[e], n // d) for e, n in elements.items()))
        try:
            spg = int(row["spg"])
        except (ValueError, TypeError, KeyError):
            partition["missing_spg"] += 1
            continue
        if not 1 <= spg <= 230:
            partition["missing_spg"] += 1
            continue
        if row["jid"] in seen:
            partition["duplicate_id"] += 1
            continue
        seen.add(row["jid"])
        groups[tag].append(len(records))
        records.append((row, c, tag, y, total, reference, spg))
    return records, groups


def mp_records(folder, indexed=False):
    raw = folder / "cif"
    refs = get_optb88vdw_energy()
    atomic_number = {e: Element(e).Z for e in refs if Element.is_valid_symbol(e)}
    mu = np.zeros(119)
    for e, z in atomic_number.items():
        mu[z] = float(refs[e]["energy"])
    with (raw / "id_prop.csv").open(encoding="utf8", newline="") as f:
        labels = dict(csv.reader(f))
    groups = defaultdict(list)
    bad = Counter()
    if indexed:
        with (ROOT / "data/mp_split.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            mid = row["material_id"]
            groups[int(row["formula_id"])].append((mid, float(labels[mid])))
        order = list(groups)
    else:
        with (folder / "description.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                identifier = row["id"]
                if identifier not in labels or not identifier.isdecimal():
                    continue
                energy = float(labels[identifier])
                if (
                    not np.isfinite(energy)
                    or abs(energy) > 5.0
                    or abs(energy - float(row["prop"])) > 1e-6
                ):
                    continue
                try:
                    stoich = Composition(row["composition"]).get_el_amt_dict()
                except ValueError:
                    bad["unparseable manifest formula"] += 1
                    continue
                if any(e not in atomic_number or cnt != int(cnt) for e, cnt in stoich.items()):
                    continue
                g = int(np.gcd.reduce([int(n) for n in stoich.values()]))
                formula = tuple(
                    sorted((atomic_number[symbol], int(n) // g) for symbol, n in stoich.items())
                )
                groups[formula].append((identifier, energy))
        rng = np.random.default_rng(380573)
        order = sorted(groups)
        order = [order[i] for i in rng.permutation(len(order))]
    records, grouped = [], defaultdict(list)
    file_hasher = hashlib.sha256()
    for formula in order:
        accepted = []
        for mid, energy in groups[formula]:
            path = raw / f"{mid}.cif"
            if not path.exists():
                bad["missing CIF"] += 1
                continue
            content = path.read_bytes()
            entry = next(iter(CifFile.from_str(content.decode("utf-8")).data.values())).data
            elements = list(entry["_atom_site_type_symbol"])
            if (
                not 1 <= len(elements) <= 64
                or str(entry["_symmetry_Int_Tables_number"]) != "1"
                or any(float(a) != 1.0 for a in entry["_atom_site_occupancy"])
                or any(e not in atomic_number for e in elements)
            ):
                bad["unsupported CIF occupancy, symmetry or size"] += 1
                continue
            numbers = [atomic_number[e] for e in elements]
            count = Counter(numbers)
            d = int(np.gcd.reduce(list(count.values())))
            got = tuple(sorted((z, n // d) for z, n in count.items()))
            if not indexed and got != formula:
                bad["CIF formula differs from manifest"] += 1
                continue
            lattice = Lattice.from_parameters(
                *[
                    float(entry["_cell_" + key])
                    for key in (
                        "length_a",
                        "length_b",
                        "length_c",
                        "angle_alpha",
                        "angle_beta",
                        "angle_gamma",
                    )
                ]
            ).matrix
            frac = np.column_stack(
                [np.array(entry["_atom_site_fract_" + coord], dtype=float) for coord in "xyz"]
            )
            sym = spglib.get_symmetry_dataset((lattice, frac, numbers), symprec=0.03)
            if sym is None:
                bad["unresolved space group"] += 1
                continue
            data = {
                "jid": mid,
                "atoms": {
                    "lattice_mat": lattice,
                    "elements": elements,
                    "coords": frac,
                    "cartesian": False,
                },
            }
            c = np.bincount(numbers, minlength=119) / len(elements)
            ref = float(c @ mu)
            accepted.append((data, c, formula, energy, energy + ref, ref, sym.number))
            file_hasher.update(mid.encode() + b"\x00" + hashlib.sha256(content).digest())
        for rec in accepted:
            grouped[formula].append(len(records))
            records.append(rec)
        if len(records) >= 40_000:
            break
    if indexed:
        assert len(records) == len(rows)
        gid = np.array([int(row["formula_id"]) for row in rows], dtype=np.int64)
        train_mask = np.array([row["partition"] == "train" for row in rows])
        return records, gid, np.flatnonzero(train_mask), np.flatnonzero(~train_mask)
    assert (
        file_hasher.hexdigest()
        == "a7e7841d970f99c7d1941ad483f9112ce42fab076f624f81acd2e42fb17e5255"
    )
    assert len(records) >= 40_000 and len({v[0]["jid"] for v in records}) == len(records)
    return records, grouped


def choose(records, groups):
    pool = list(groups.values())
    seen = set()
    anchors = []
    for j, idx in enumerate(pool):
        elements = set(np.flatnonzero(records[idx[0]][1]))
        if not elements.issubset(seen):
            anchors.append(j)
        seen.update(elements)
    spare = [j for j in range(len(pool)) if j not in set(anchors)]

    def fill(start, order, size):
        chosen = list(start)
        n = sum(len(pool[j]) for j in chosen)
        later = []
        for j in order:
            if n + len(pool[j]) <= size:
                chosen.append(j)
                n += len(pool[j])
            else:
                later.append(j)
        if n != size:
            raise ValueError((n, size, "insufficient complete groups"))
        return chosen, later

    train, rest = fill(anchors, spare, 25443)
    test, _ = fill([], rest, 8438)
    assert not set(train) & set(test)
    in_train = set(train)
    selected = set(train) | set(test)
    ordered = []
    gid = []
    mask = []
    for j in sorted(selected):
        for idx in sorted(pool[j], key=lambda q: int(records[q][0]["jid"])):
            ordered.append(records[idx])
            gid.append(j)
            mask.append(j in in_train)
    mask = np.array(mask, dtype=bool)
    return ordered, np.asarray(gid), np.flatnonzero(mask), np.flatnonzero(~mask), len(anchors)


def graphs_for(records):
    graphs = []
    for j, (row, _, _, _, _, _, _) in enumerate(records):
        a = row["atoms"]
        s = Structure(
            a["lattice_mat"], a["elements"], a["coords"], coords_are_cartesian=a["cartesian"]
        )
        z = np.array([site.specie.Z for site in s], dtype=np.int64)
        centers, source, _, distance = s.get_neighbor_list(5.0)
        order = np.lexsort((distance, centers))
        degree = np.bincount(centers, minlength=len(s))
        start = np.repeat(np.cumsum(degree) - degree, degree)
        keep = order[np.arange(len(order)) - start < MAX_NEIGHBORS]
        volume = np.log(s.volume / len(s))
        graphs.append((z, centers[keep], source[keep], distance[keep].astype(np.float32), volume))
        if (j + 1) % 8000 == 0:
            print("Graphs built:", j + 1, flush=True)
    return graphs


def pack_graphs(graphs):
    """Use a flat array per property. Loading never requires arbitrary pickle code."""
    keys = ["z", "center", "source", "distance"]
    arrays = {key: np.concatenate([g[i] for g in graphs]) for i, key in enumerate(keys)}
    arrays["node_ptr"] = np.r_[0, np.cumsum([len(g[0]) for g in graphs])]
    arrays["edge_ptr"] = np.r_[0, np.cumsum([len(g[1]) for g in graphs])]
    arrays["volume"] = np.asarray([g[4] for g in graphs])
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["jarvis", "mp"])
    parser.add_argument("source", type=Path, help="JARVIS zip or MP-formation directory")
    parser.add_argument("output", type=Path, help="new directory for input tensors")
    parser.add_argument(
        "--from-index",
        action="store_true",
        help="MP only: rebuild from the supplied ID list, CIFs and id_prop.csv",
    )
    args = parser.parse_args()
    if args.from_index and args.dataset != "mp":
        parser.error("--from-index is specific to the MP archive")
    if not __debug__:
        raise SystemExit("Run without -O to validate input hashes.")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.dataset == "jarvis":
        records, groups = jarvis_records(args.source)
        gid = np.empty(len(records), dtype=np.int64)
        for j, index in enumerate(groups.values()):
            gid[index] = j
        train, test = next(
            GroupShuffleSplit(1, test_size=0.25, random_state=1973).split(gid, groups=gid)
        )
    elif args.from_index:
        records, gid, train, test = mp_records(args.source, indexed=True)
    else:
        raw, groups = mp_records(args.source)
        records, gid, train, test, _ = choose(raw, groups)
    perm = np.random.default_rng(65291).permutation(np.unique(gid[test]))
    cal = np.isin(gid[test], perm[: len(perm) // 2])
    arrays = dict(
        train=train,
        test=test,
        gid=gid,
        criterion=cal,
        ids=np.asarray([r[0]["jid"] for r in records]),
        c=np.stack([r[1] for r in records]),
        y=np.asarray([r[3] for r in records]),
        offset=np.asarray([r[5] for r in records]),
    )
    with (ROOT / "data" / (args.dataset + "_split.csv")).open(encoding="utf8") as stream:
        index = list(csv.DictReader(stream))
    assert [r["material_id"] for r in index] == arrays["ids"].tolist()
    parts = np.full(len(gid), "train", dtype="<U10")
    parts[test[cal]] = "criterion"
    parts[test[~cal]] = "holdout"
    assert [r["partition"] for r in index] == parts.tolist()
    expected = json.loads((ROOT / "provenance/inputs.json").read_text(encoding="utf8"))[
        args.dataset
    ]
    for name, ref in expected.items():
        assert hashlib.sha256(arrays[name].tobytes()).hexdigest() == ref, name
    print("Material order, partitions, labels and compositions match the study.", flush=True)
    graphs = pack_graphs(graphs_for(records))
    hashes = json.loads((ROOT / "provenance/graphs.json").read_text(encoding="utf8"))[args.dataset]
    for key, h in hashes.items():
        assert hashlib.sha256(graphs[key].tobytes()).hexdigest() == h, key
    print("Graph arrays match the archived preprocessing.", flush=True)
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "data.npz", **arrays)
    np.savez(args.output / "graphs.npz", **graphs)
    print("Completed", args.dataset, len(records), flush=True)


if __name__ == "__main__":
    main()
