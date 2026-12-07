#!/usr/bin/env python3
"""Does any particle of an MRA iteration sit in more than one class, by tag or by place?

    python scripts/check_class_repeats.py outputs/ryr1-tutorial/mra/bin8-ssn
    python scripts/check_class_repeats.py <Dynamo project> --iteration 3
    python scripts/check_class_repeats.py <folder of refined_table_ref_K_ite_N.tbl>

RUN is a run of the run-record layout (plan.json), a Dynamo project (or a run of the
port in Dynamo's layout), or a bare folder holding one iteration's refined tables. The
iteration is the last finished one unless --iteration names another. It prints:

1. tags in more than one class, and in none. The port gives every particle the one
   channel of its highest CC (`dynamo_mra.assign`), so both must be 0; a run of the
   run-record layout is read through `read_classification`, which also lists them
   among its problems.
2. one particle under two tags: the same stack and slice (run-record layout), or the
   same pick in the same tomogram. Extraction gives every pick its own slice, so 0.
3. symmetry copies (an expanded run): particles whose copies (tag t + k * stride) went
   to different classes. Expected, not an error: copies of one particle are separate
   subunits by design (docs/symmetry_expansion.md).
4. picks of one tomogram closer than --near px, by the pick and by the refined centre
   (pick + shift in the particle's own class; in the run-record layout within a voxel,
   since the shift also carries the pick's rounding), and how many of those pairs are in
   different classes. Two picks of one particle are two tags, each with its own class;
   pytom keeps picks only a particle radius apart, so they can happen. MRA does not
   remove them; scripts/export_relion.py does, within the class it exports.

Reading changes nothing. Disposable, like the rest of scripts/.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cryoet_pipeline.mra_runs import PARTICLES, PLAN, node_folder
from cryoet_pipeline.particle_tables import read_particle_table
from cryoet_pipeline.reports.classification_reader import read_classification
from cryoet_pipeline.reports.dynamo_project import read_table
from cryoet_pipeline.symmetry_expansion import stride_of_copies

TAG, SHIFTS, TOMOGRAM, POSITION, CLASS = 0, slice(3, 6), 19, slice(23, 26), 33


def _from_run_record(run: Path, iteration: int | None) -> dict:
    result = read_classification(run, compute_initial_average=False)
    finished = {one.number: one for one in result.iterations}
    if not finished:
        raise SystemExit(f"{run}: no finished iteration")
    number = max(finished) if iteration is None else iteration
    if number not in finished:
        raise SystemExit(f"{run}: iteration {number} has not finished")
    setup, _ = read_particle_table(node_folder(run, 0) / PARTICLES)
    last, _ = read_particle_table(node_folder(run, number) / PARTICLES)
    assigned = last["assigned"].astype(bool)
    shift = {int(tag): row for tag, row in zip(
        last["particle_id"][assigned],
        np.column_stack([last[f"shift_{axis}_px"] for axis in "xyz"])[assigned], strict=True)}
    tags = setup["particle_id"].astype(int)
    pick = np.column_stack([setup[f"position_{axis}_px"] for axis in "xyz"]).astype(float)
    variables = (json.loads((run / PLAN).read_text()).get("setup") or {}).get("variables") or {}
    expansion = variables.get("symmetry_expansion")
    series = np.asarray(setup["tilt_series_id"]).astype(str)
    # A run of an export folder has no stack: the same pick in the same series instead.
    where = [f"{stack}:{index}" if stack else f"{name}:{x:g},{y:g},{z:g}"
             for stack, index, name, (x, y, z) in zip(setup["stack_id"], setup["stack_index"],
                                                      series, pick, strict=True)]
    return {
        "number": number,
        "classes": {channel: one.members for channel, one in finished[number].classes.items()},
        "tags": tags,
        "starting": tags,
        "tomogram": series,
        "slice": where,
        "pick": pick,
        "centre": pick + np.array([shift.get(int(tag), np.full(3, np.nan)) for tag in tags]),
        "order": int(expansion["order"]) if expansion else None,
        "problems": [line for line in result.problems if "class" in line],
    }


def _iteration_tables(folder: Path, iteration: int | None) -> tuple[int, dict[int, np.ndarray]]:
    paths = list(folder.glob("refined_table_ref_*_ite_*.tbl"))
    if not paths:
        paths = list(folder.glob("results/ite_*/averages/refined_table_ref_*_ite_*.tbl"))
    numbers = sorted({int(path.stem.split("_")[-1]) for path in paths})
    if not numbers:
        raise SystemExit(f"{folder}: no refined tables")
    number = numbers[-1] if iteration is None else iteration
    return number, {int(path.stem.split("_")[3]): read_table(path) for path in paths
                    if int(path.stem.split("_")[-1]) == number}


def _from_tables(folder: Path, iteration: int | None) -> dict:
    """A Dynamo project through `read_classification` (it knows which channels' tables
    are stale); a bare folder of tables by column 34, which every live table repeats."""

    number, tables = _iteration_tables(folder, iteration)
    problems: list[str] = []
    starting = None
    if (folder / "results").is_dir():
        result = read_classification(folder, compute_initial_average=False)
        starting = np.asarray(result.tags, dtype=int)
        finished = {one.number: one for one in result.iterations}
        if number not in finished:
            raise SystemExit(f"{folder}: iteration {number} has not finished")
        classes = {channel: one.members for channel, one in finished[number].classes.items()}
        problems = [line for line in result.problems if "class" in line]
    else:
        columns = {channel: dict(zip(table[:, TAG].astype(int),
                                     np.rint(table[:, CLASS]).astype(int), strict=True))
                   for channel, table in tables.items()}
        # A channel left with no particle keeps a stale table claiming every particle.
        stale = [channel for channel, column in columns.items()
                 if set(column.values()) == {channel} and len(columns) > 1]
        live = [channel for channel in columns if channel not in stale]
        if stale:
            problems.append(f"channel(s) {stale}: stale tables (column 34 all their own); "
                            "read from the others")
        votes = columns[live[0]]
        for channel in live[1:]:
            if columns[channel] != votes:
                problems.append(f"channels {live[0]} and {channel} disagree on column 34")
        classes = {channel: np.array(sorted(tag for tag, value in votes.items()
                                            if value == channel)) for channel in live}
        classes = {channel: tags for channel, tags in classes.items() if len(tags)}
    first = next(iter(tables.values()))
    first = first[np.argsort(first[:, TAG])]
    tags = first[:, TAG].astype(int)
    own = {int(tag): channel for channel, members in classes.items() for tag in members}
    centre = np.full((len(tags), 3), np.nan)
    for channel, table in tables.items():
        index = {int(tag): row for row, tag in enumerate(table[:, TAG].astype(int))}
        for i, tag in enumerate(tags):
            if own.get(int(tag)) == channel:
                row = table[index[int(tag)]]
                centre[i] = row[POSITION] + row[SHIFTS]
    pick = first[:, POSITION]
    return {
        "number": number, "classes": classes, "tags": tags,
        # A project's particles are its starting table's: a refined table may hold fewer
        # (Dynamo on a GPU with more than one core computes one core's share). A bare
        # folder has no starting table, so its refined table stands in.
        "starting": tags if starting is None else starting,
        "tomogram": first[:, TOMOGRAM].astype(int).astype(str),
        "slice": [f"{t}:{x:g},{y:g},{z:g}" for t, (x, y, z) in zip(first[:, TOMOGRAM], pick,
                                                                    strict=True)],
        "pick": pick, "centre": centre, "order": None, "problems": problems,
    }


def report(run: dict, near: list[float]) -> None:
    tags, classes = run["tags"], run["classes"]
    claimed = Counter(int(tag) for members in classes.values() for tag in members)
    starting = run["starting"]
    print(f"iteration {run['number']}: {len(starting):,} particles at the start, "
          f"{len(tags):,} in its table, classes "
          + ", ".join(f"{channel} ({len(members):,})" for channel, members in
                      sorted(classes.items())))
    for line in run["problems"]:
        print(f"  reader: {line}")
    twice = sorted(tag for tag, count in claimed.items() if count > 1)
    print(f"1. tags in more than one class: {len(twice):,}"
          + (f" (e.g. {twice[:5]})" if twice else "")
          + f"; in none: {len(set(starting.tolist()) - set(claimed)):,}"
          + f"; in a class but not at the start: {len(set(claimed) - set(starting.tolist())):,}")
    own = {int(tag): channel for channel, members in classes.items() for tag in members}
    by_slice: dict[str, list[int]] = {}
    for tag, where in zip(tags, run["slice"], strict=True):
        by_slice.setdefault(where, []).append(int(tag))
    if run["order"]:
        stride = stride_of_copies(tags, run["order"])
        groups: dict[int, set[int]] = {}
        for tag in tags:
            groups.setdefault(int(tag) % stride, set()).add(own.get(int(tag), 0))
        spread = sum(1 for seen in groups.values() if len(seen) > 1)
        print(f"2. (expanded run: copies share a slice by design, not counted)")
        print(f"3. symmetry copies, order {run['order']}, stride {stride:,}: {len(groups):,} "
              f"particles, {spread:,} with copies in more than one class (by design)")
    else:
        shared = [group for group in by_slice.values() if len(group) > 1]
        split = sum(1 for group in shared if len({own.get(tag) for tag in group}) > 1)
        print(f"2. one particle under two or more tags: {len(shared):,} slices, "
              f"{split:,} of them in different classes")
    copy0 = (np.ones(len(tags), bool) if not run["order"]
             else tags < stride_of_copies(tags, run["order"]))
    print(f"4. close pairs within a tomogram{' (copy 0 only)' if run['order'] else ''}:")
    for name in ("pick", "centre"):
        where = run[name]
        pairs = []
        nearest = []
        for tomogram in np.unique(run["tomogram"]):
            index = np.flatnonzero((run["tomogram"] == tomogram) & copy0
                                   & np.isfinite(where).all(axis=1))
            if len(index) < 2:
                continue
            tree = cKDTree(where[index])
            nearest.extend(tree.query(where[index], k=2)[0][:, 1].tolist())
            pairs += [(index[a], index[b], float(np.linalg.norm(where[index[a]] - where[index[b]])))
                      for a, b in tree.query_pairs(max(near))]
        if nearest:
            print(f"   by {name}: nearest neighbour min {min(nearest):.2f} px, "
                  f"median {np.median(nearest):.2f} px")
        for limit in near:
            close = [(a, b) for a, b, distance in pairs if distance < limit]
            apart = sum(1 for a, b in close if own.get(int(tags[a])) != own.get(int(tags[b])))
            print(f"     closer than {limit:g} px: {len(close):,} pairs, {apart:,} in different "
                  "classes")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--iteration", type=int)
    parser.add_argument("--near", type=float, nargs="+", default=[2, 5, 10, 13, 16],
                        help="px of the particles' box (default: 2 5 10 13 16)")
    args = parser.parse_args()
    run = args.run.resolve()
    data = (_from_run_record(run, args.iteration) if (run / PLAN).is_file()
            else _from_tables(run, args.iteration))
    report(data, sorted(args.near))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
