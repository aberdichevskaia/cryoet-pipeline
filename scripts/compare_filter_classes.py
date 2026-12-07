#!/usr/bin/env python3
"""Which MRA classes do the picks the membrane filter keeps, and the ones it drops, go to?

    python scripts/compare_filter_classes.py <run> --project outputs/ryr1 \\
        --filter-label bin8-2x-mftest
    python scripts/compare_filter_classes.py <Dynamo project> --project outputs/ryr1 \\
        --filter-label bin8-2x-mftest --iteration 5

RUN is an MRA run of the run-record layout (plan.json), or a Dynamo project (or a run of
the port in Dynamo's layout) made from an export of scripts/export_dynamo.py: its
export_manifest.json beside the project unless --export names the export folder. The
iteration is the last finished one unless --iteration names another.

The filter's decisions are the per-pick tables `cryoet filter-picks` wrote under
--filter-label, a dry run's included: <project>/qc/<series>/picking/
<series>_*_<label>_membrane_filter.tsv. Each particle of the run is matched to the pick
of its series at its position, within --match-px (1 px; pytom keeps picks a particle
radius apart, so a match is one pick). Decoys are left out, since they sit in another
tomogram (the phase-randomised copy), and a symmetry-expanded run is refused, since its
copies share one pick.

It prints, per class and for all: the particles matched, how many the filter keeps,
how many it drops with a membrane normal (by the rule) and with none, the share kept,
the share within --near-angstrom of the membrane, the median distance, the median angle
of the template axis to the normal, and the median pick score; then which class the kept
and the dropped picks went to, and a chi-square test of kept against class. The series
of the run without a table are named with their particle counts.

A second table splits each class by the filter's decision and says how the particles
were oriented to the beam, at their picks' poses (the run's starting table) and at the
iteration's refined ones: the share whose template axis the series measured
(scripts/class_orientations.py's wedge rule over the series' tilt range, read from the
table's columns 14-15, Dynamo's range negated), the share whose axis lies within 30 deg
of the beam, and the median turn from the pick's axis to the refined one. For a particle
whose axis is its membrane's normal, as RyR1's fourfold axis is, a membrane whose
normal the series did not measure is flat in the lamella and lost to the missing wedge,
so its segmentation has nothing there to measure the pick against. The kept picks lie
along a segmented membrane's normal, which a segmentation can only have where the
series measured it: they should be measured nearly all, or the axes here are not the
filter's.

What it can tell: whether the picks the filter would drop are the ones the MRA put in
a class of noise or bare membrane, and whether it would lose particles of the class
that looks like the target. The classes are the run's channels; which channel looks
like what is read from its report, not here. Reading changes nothing. Disposable, like
the rest of scripts/.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from class_orientations import axis_of, measured
from scipy.spatial import cKDTree
from scipy.stats import chi2_contingency

from cryoet_pipeline.mra_runs import PARTICLES, PLAN, node_folder
from cryoet_pipeline.particle_tables import read_particle_table
from cryoet_pipeline.reports.classification_reader import read_classification
from cryoet_pipeline.reports.dynamo_project import _starting_table, read_table

TAG, ANGLES, YTILT, POSITION = 0, slice(6, 9), slice(13, 15), slice(23, 26)
ANGLE_COLUMNS = ("tdrot_deg", "tilt_deg", "narot_deg")
NEAR_BEAM_DEG = 30.0
# Columns 24-26 of an export's table hold the native pick position plus 0.5.
POSITION_OFFSET = 0.5
KEPT, DROPPED, NO_NORMAL = "kept", "dropped, with a normal", "dropped, no normal"


@dataclass
class Particles:
    """The run's real particles at one iteration: tag, series, pick position, class;
    their template axis at the starting (pick) and refined pose, in the tomogram's frame
    (NaN where the iteration did not refine one), and their series' tilt range."""

    number: int
    tags: np.ndarray
    series: np.ndarray
    positions: np.ndarray
    classes: np.ndarray
    decoys: int
    problems: list[str]
    starting_axes: np.ndarray
    refined_axes: np.ndarray
    tilt_ranges: np.ndarray


def _finished(run: Path, iteration: int | None, manifest: Path | None):  # noqa: ANN202
    result = read_classification(run, manifest=manifest, compute_initial_average=False)
    finished = {one.number: one for one in result.iterations}
    if not finished:
        raise SystemExit(f"{run}: no finished iteration")
    number = max(finished) if iteration is None else iteration
    if number not in finished:
        raise SystemExit(f"{run}: iteration {number} has not finished")
    own = {int(tag): channel for channel, one in finished[number].classes.items()
           for tag in one.members}
    problems = [line for line in result.problems if "class" in line]
    return result, number, own, problems


def _axes(angles: dict[int, np.ndarray], tags: np.ndarray) -> np.ndarray:
    """The template's z axis at Dynamo's angles (tdrot, tilt, narot), by tag; NaN without."""

    return np.array([axis_of(np.asarray(angles[int(tag)], dtype=float), 2)
                     if int(tag) in angles else np.full(3, np.nan) for tag in tags])


def _series_range(ymin: float, ymax: float) -> tuple[float, float]:
    """The series' tilt range from Dynamo's ytilt columns, which hold it negated
    (`dynamo_search.dynamo_ytilt`)."""

    return -float(ymax), -float(ymin)


def read_run(run: Path, iteration: int | None, export: Path | None) -> Particles:
    if (run / PLAN).is_file():
        variables = (json.loads((run / PLAN).read_text()).get("setup") or {}).get(
            "variables") or {}
        if variables.get("symmetry_expansion"):
            raise SystemExit(f"{run}: a symmetry-expanded run; its copies share one pick")
        _, number, own, problems = _finished(run, iteration, None)
        setup, _ = read_particle_table(node_folder(run, 0) / PARTICLES)
        tags = setup["particle_id"].astype(int)
        series = np.asarray(setup["tilt_series_id"]).astype(str)
        positions = np.column_stack([setup[f"position_{axis}_px"] for axis in "xyz"]).astype(float)
        decoy = np.asarray(setup["decoy"]).astype(bool)
        starting_angles = {int(tag): row for tag, row in zip(
            tags, np.column_stack([setup[name] for name in ANGLE_COLUMNS]), strict=True)}
        last, _ = read_particle_table(node_folder(run, number) / PARTICLES)
        assigned = np.asarray(last["assigned"]).astype(bool)
        refined_angles = {int(tag): row for tag, row in zip(
            last["particle_id"][assigned],
            np.column_stack([last[name] for name in ANGLE_COLUMNS])[assigned], strict=True)}
        ranges = np.array([_series_range(low, high) for low, high in
                           zip(setup["tilt_min_deg"], setup["tilt_max_deg"], strict=True)])
        manifest_ranges = {}
    else:
        path = (export if export is not None else run.parent) / "export_manifest.json"
        if not path.is_file():
            raise SystemExit(f"{path}: no export manifest, so the series of each tag are "
                             "unknown; pass --export <the export folder the project was made "
                             "from>")
        result, number, own, problems = _finished(run, iteration, path)
        entries = {int(entry["tag"]): entry
                   for entry in json.loads(path.read_text()).get("particles", [])}
        table = {int(row[TAG]): row for row in _starting_table(run, problems)}
        starting = {tag: row[POSITION] - POSITION_OFFSET for tag, row in table.items()}
        tags = np.asarray(result.tags, dtype=int)
        missing = [int(tag) for tag in tags if int(tag) not in entries]
        if missing:
            raise SystemExit(f"{path}: no entry for {len(missing):,} of the project's tags "
                             f"(e.g. {missing[:5]}); is it the export this project was made "
                             "from?")
        series = np.array([str(entries[int(tag)].get("run", "")) for tag in tags])
        positions = np.empty((len(tags), 3))
        for i, tag in enumerate(tags):
            record = entries[int(tag)].get("native_record") or {}
            try:
                positions[i] = [float(record[name]) for name in ("x_px", "y_px", "z_px")]
            except (KeyError, TypeError, ValueError):
                positions[i] = starting[int(tag)]
        decoy = np.array([entries[int(tag)].get("decoy") is True for tag in tags])
        starting_angles = {tag: row[ANGLES] for tag, row in table.items()}
        refined_angles = {}
        for channel in sorted(set(own.values())):
            path_refined = (run / "results" / f"ite_{number:04d}" / "averages"
                            / f"refined_table_ref_{channel:03d}_ite_{number:04d}.tbl")
            if not path_refined.is_file():
                problems.append(f"no {path_refined.name}: class {channel} has no refined poses")
                continue
            refined_angles.update({int(row[TAG]): row[ANGLES] for row in read_table(path_refined)
                                   if own.get(int(row[TAG])) == channel})
        ranges = np.array([_series_range(*table[int(tag)][YTILT]) for tag in tags])
        manifest_ranges = (json.loads(path.read_text()).get("wedge") or {}).get("ranges") or {}
    for name, pair in manifest_ranges.items():
        rows = series == name
        if rows.any() and not np.allclose(ranges[rows], [float(value) for value in pair]):
            table_range = tuple(float(value) for value in ranges[rows][0])
            problems.append(f"{name}: the table's tilt range {table_range} is not "
                            f"the export manifest's {tuple(float(value) for value in pair)}")
    classes = np.array([own.get(int(tag), 0) for tag in tags])
    real = ~decoy
    return Particles(number, tags[real], series[real], positions[real], classes[real],
                     int(decoy.sum()), problems, _axes(starting_angles, tags[real]),
                     _axes(refined_angles, tags[real]), ranges[real])


def filter_table(project: Path, series: str, label: str) -> Path | None:
    found = sorted((project / "qc" / series / "picking").glob(
        f"{series}_*_{label}_membrane_filter.tsv"))
    if len(found) > 1:
        raise SystemExit(f"more than one filter table for {series} under {label}: "
                         + ", ".join(str(path) for path in found))
    return found[0] if found else None


def read_filter_table(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise SystemExit(f"{path}: no picks")
    number = lambda key: np.array([float(row[key]) for row in rows])  # noqa: E731
    kept = number("kept").astype(bool)
    angle = number("normal_angle_deg")
    return {
        "positions": np.column_stack([number(f"{axis}_px") for axis in "xyz"]),
        "status": np.where(kept, KEPT, np.where(np.isnan(angle), NO_NORMAL, DROPPED)),
        "distance": number("distance_angstrom"),
        "angle": angle,
        "score": number("score"),
    }


def _median(values: np.ndarray) -> str:
    values = values[np.isfinite(values)]
    return f"{np.median(values):.3g}" if len(values) else "-"


def match(particles: Particles, project: Path, label: str,
          match_px: float) -> tuple[dict[str, np.ndarray], list[str]]:
    """Each classed particle with a filter table: its index in `particles`, its class and
    its pick's row of the table (status, distance, angle, score); and a line per series on
    how they matched."""

    matched: dict[str, list[np.ndarray]] = {key: [] for key in ("index", "class", "status",
                                                                "distance", "angle", "score")}
    notes: list[str] = []
    without: list[str] = []
    for series in sorted(set(particles.series.tolist())):
        here = np.flatnonzero((particles.series == series) & (particles.classes > 0))
        path = filter_table(project, series, label)
        if path is None:
            without.append(f"{series} ({len(here):,})")
            continue
        table = read_filter_table(path)
        distance, row = cKDTree(table["positions"]).query(particles.positions[here])
        found = distance <= match_px
        rows = row[found]
        twice = len(rows) - len(set(rows.tolist()))
        notes.append(
            f"  {series}: {len(table['status']):,} picks in {path.name}; {int(found.sum()):,} "
            f"of {len(here):,} particles matched"
            + (f" (max offset {distance[found].max():.2f} px)" if found.any() else "")
            + (f", {int((~found).sum()):,} not within {match_px:g} px" if (~found).any() else "")
            + (f", {twice:,} picks matched twice" if twice else ""))
        matched["index"].append(here[found])
        matched["class"].append(particles.classes[here][found])
        for key in ("status", "distance", "angle", "score"):
            matched[key].append(table[key][rows])
    if without:
        notes.append("  no filter table under " + label + ": " + ", ".join(without))
    if not sum(len(one) for one in matched["class"]):
        raise SystemExit("\n".join([*notes, "no particle was matched to a filter table"]))
    return {key: np.concatenate(values) for key, values in matched.items()}, notes


def report(particles: Particles, project: Path, label: str, match_px: float,
           near_angstrom: float) -> None:
    channels = sorted({int(channel) for channel in particles.classes if channel})
    print(f"iteration {particles.number}: {len(particles.tags):,} particles, classes "
          + ", ".join(f"{channel} ({int((particles.classes == channel).sum()):,})"
                      for channel in channels)
          + (f"; {particles.decoys:,} decoys left out" if particles.decoys else ""))
    for line in particles.problems:
        print(f"  reader: {line}")
    unassigned = int((particles.classes == 0).sum())
    if unassigned:
        print(f"  {unassigned:,} particles in no class, left out")
    data, notes = match(particles, project, label, match_px)
    for note in notes:
        print(note)

    columns = [(f"class {channel}", data["class"] == channel) for channel in channels]
    columns.append(("all", np.ones(len(data["class"]), bool)))
    width = max(12, *(len(name) + 2 for name, _ in columns))
    print()
    print(f"{'':32s}" + "".join(f"{name:>{width}s}" for name, _ in columns))

    def line(name: str, cells: list[str]) -> None:
        print(f"{name:32s}" + "".join(f"{cell:>{width}s}" for cell in cells))

    line("particles matched", [f"{int(rows.sum()):,}" for _, rows in columns])
    for status in (KEPT, DROPPED, NO_NORMAL):
        line(status, [f"{int((rows & (data['status'] == status)).sum()):,}"
                      for _, rows in columns])
    line("share kept", [f"{(rows & (data['status'] == KEPT)).sum() / rows.sum():.0%}"
                        if rows.any() else "-" for _, rows in columns])
    line(f"within {near_angstrom:g} A of the membrane",
         [f"{(rows & (data['distance'] <= near_angstrom)).sum() / rows.sum():.0%}"
          if rows.any() else "-" for _, rows in columns])
    line("median distance (A)", [_median(data["distance"][rows]) for _, rows in columns])
    line("median axis to normal (deg)", [_median(data["angle"][rows]) for _, rows in columns])
    line("median pick score", [_median(data["score"][rows]) for _, rows in columns])

    print()
    for status in (KEPT, DROPPED, NO_NORMAL):
        chosen = data["status"] == status
        if chosen.any():
            print(f"{status} ({int(chosen.sum()):,}) by class: " + ", ".join(
                f"{channel} {(chosen & (data['class'] == channel)).sum() / chosen.sum():.0%}"
                for channel in channels))
    kept = data["status"] == KEPT
    counts = np.array([[int((kept & rows).sum()), int((~kept & rows).sum())]
                       for _, rows in columns[:-1]])
    counts = counts[counts.sum(axis=1) > 0]
    if len(counts) > 1 and (counts.sum(axis=0) > 0).all():
        statistic, p_value, freedom, _ = chi2_contingency(counts)
        print(f"kept against class: chi-square {statistic:.1f}, {freedom} df, p {p_value:.2g}")

    print()
    print(f"{'by class and decision':32s}{'':>10s}{'axis measured':>20s}"
          f"{f'axis within {NEAR_BEAM_DEG:g} deg':>20s}{'turn pick':>12s}")
    print(f"{'':32s}{'particles':>10s}{'pick':>10s}{'refined':>10s}{'pick':>10s}"
          f"{'refined':>10s}{'to refined':>12s}")
    share = lambda value: "-" if np.isnan(value) else f"{value:.0%}"  # noqa: E731
    for (channel, status), row in orientation_rows(particles, data).items():
        name = ("all" if channel == 0 else f"class {channel}") + f", {status}"
        print(f"{name:32s}{row['particles']:>10,d}{share(row['measured_pick']):>10s}"
              f"{share(row['measured_refined']):>10s}{share(row['near_beam_pick']):>10s}"
              f"{share(row['near_beam_refined']):>10s}"
              + ("-" if np.isnan(row["turn_deg"]) else f"{row['turn_deg']:.1f}").rjust(12))
    chance = 1 - np.cos(np.radians(NEAR_BEAM_DEG))
    print(f"(axis measured: the series' tilt range saw that direction; within "
          f"{NEAR_BEAM_DEG:g} deg of the beam: a top view, as {chance:.0%} of random axes are)")


def _line_angle(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Degrees between two sets of axes, each taken as a line."""

    cosine = np.abs(np.einsum("ij,ij->i", first, second))
    return np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0)))


def orientation_rows(particles: Particles,
                     data: dict[str, np.ndarray]) -> dict[tuple[int, str], dict]:
    """Per class (0 for all) and decision: how many, the shares whose axis the series
    measured and that lie near the beam, at the pick's pose and the refined one, and the
    median turn between them. Shares are of the particles that have that pose."""

    index = data["index"]
    beam = np.array([0.0, 0.0, 1.0])
    poses = {"pick": particles.starting_axes[index], "refined": particles.refined_axes[index]}
    ranges = particles.tilt_ranges[index]
    columns: dict[str, np.ndarray] = {}
    for name, axes in poses.items():
        known = np.isfinite(axes).all(axis=1)
        seen = np.full(len(index), np.nan)
        seen[known] = [measured(axis, tuple(pair))
                       for axis, pair in zip(axes[known], ranges[known], strict=True)]
        near = np.full(len(index), np.nan)
        near[known] = _line_angle(axes[known], np.tile(beam, (int(known.sum()), 1))) \
            <= NEAR_BEAM_DEG
        columns[f"measured_{name}"], columns[f"near_beam_{name}"] = seen, near
    both = np.isfinite(poses["pick"]).all(axis=1) & np.isfinite(poses["refined"]).all(axis=1)
    turn = np.full(len(index), np.nan)
    turn[both] = _line_angle(poses["pick"][both], poses["refined"][both])

    rows: dict[tuple[int, str], dict] = {}
    channels = sorted({int(channel) for channel in data["class"]})
    for channel in [*channels, 0]:
        for status in (KEPT, DROPPED, NO_NORMAL):
            chosen = (data["status"] == status) & ((data["class"] == channel) | (channel == 0))
            if not chosen.any():
                continue
            row: dict = {"particles": int(chosen.sum())}
            for key, values in columns.items():
                picked = values[chosen]
                picked = picked[np.isfinite(picked)]
                row[key] = float(picked.mean()) if len(picked) else float("nan")
            turns = turn[chosen]
            turns = turns[np.isfinite(turns)]
            row["turn_deg"] = float(np.median(turns)) if len(turns) else float("nan")
            rows[(channel, status)] = row
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--project", type=Path, required=True,
                        help="the project the filter tables are in (qc/<series>/picking/)")
    parser.add_argument("--filter-label", required=True,
                        help="the --output-variant filter-picks wrote its tables under")
    parser.add_argument("--iteration", type=int)
    parser.add_argument("--export", type=Path,
                        help="a Dynamo project's export folder, if not the one it sits in")
    parser.add_argument("--match-px", type=float, default=1.0,
                        help="how far a particle's pick may be from the filter's (default 1)")
    parser.add_argument("--near-angstrom", type=float, default=60.0,
                        help="the distance to the membrane counted as near (default 60 A, "
                             "where RyR1 039's picks along the normal ended, 2026-12-07)")
    args = parser.parse_args()
    run = args.run.resolve()
    particles = read_run(run, args.iteration, args.export)
    report(particles, args.project, args.filter_label, args.match_px, args.near_angstrom)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
