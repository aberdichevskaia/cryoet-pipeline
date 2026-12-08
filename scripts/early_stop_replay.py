#!/usr/bin/env python3
"""What early stop would decide on a finished MRA run: each class's even/odd FSC after
every iteration the run computed, measured again from its records, beside how many
particles changed class, and where each patience would have ended each round.

    python3 scripts/early_stop_replay.py <project>/mra/<run> [--patience 1 2 3]
        [--workers N] [--json <file outside the run>]

It writes nothing into the run. It reads plan.json (the rounds), stops.json (a run that
early stop shortened), the setup's particle table, mask and particle stacks, and each
iteration's particle table. CPU only: each iteration averages every class's members once,
in two halves, as long as averaging every particle once (12 ms a particle on the Mac at
box 48, against 3.6 s a particle and channel for the search).

The measure is the runner's (`mra_stop.class_shells`): the members of each class in the
plan's particle order, split odd and even, each half averaged at that iteration's poses
under the setup's mask, and the shells their FSC holds at 0.5. On a run made with early
stop it gives the numbers each iteration's run.json keeps, and says so; any difference is
printed. On a run made without it, the iterations' run.json have none, and this is the
only way to see the measure.

The verdicts feed the measures to the runner's rule (`mra_stop.Watch`) in the order the
run computed them. A patience's verdicts are exact up to its first stop. After it, the
run went on from a later iteration than a shortened run would have (the next round
started from the end of the round, not from the stop), so its later verdicts are read
from the full run and marked so. On a run early stop shortened, a patience longer than
the run's cannot see past the iterations it left out, and says that instead.

The point is the testing plan of 8 December 2026: an MRA run without early stop, with
more than one iteration in a round, and this replay over it, say whether the measure
settles where Changed class falls towards zero, and what each patience would have saved;
an early-stop run of the same lane beside it checks the runner against the replay.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cryoet_pipeline.mra_runs import PARTICLES, PLAN, node_folder, run_path  # noqa: E402
from cryoet_pipeline.mra_stop import (  # noqa: E402
    FSC_THRESHOLD,
    EarlyStop,
    Stop,
    Watch,
    fsc_shells,
    round_spans,
    shells_of,
)
from cryoet_pipeline.particle_tables import read_particle_table  # noqa: E402
from cryoet_pipeline.reports.classification import class_changes  # noqa: E402
from cryoet_pipeline.reports.classification_reader import (  # noqa: E402
    read_classification,
    run_particles,
)
from cryoet_pipeline.reports.dynamo_project import read_map  # noqa: E402
from cryoet_pipeline.runs import completed  # noqa: E402

ANGLES = ("tdrot_deg", "tilt_deg", "narot_deg")
SHIFTS = ("shift_x_px", "shift_y_px", "shift_z_px")


@dataclass(frozen=True)
class Measured:
    """One iteration the run computed, measured again."""

    number: int
    round: int
    changed: int | None
    shells: dict[int, int]
    angstrom: dict[int, float]
    recorded: dict[int, int] | None
    """The shells its run.json keeps, on a run made with early stop; else None."""


@dataclass(frozen=True)
class Verdict:
    """Where one patience ends a round."""

    patience: int
    stop: Stop | None
    round: int
    exact: bool
    unseen: bool = False
    """The run itself left out iterations this patience would have needed."""


@dataclass(frozen=True)
class Replay:
    run: Path
    planned: int
    rounds: list[range]
    stops: tuple[Stop, ...]
    spacing: float | None
    measured: list[Measured]
    verdicts: list[Verdict]


def measure(run: Path, *, workers: int = 1) -> tuple[list[Measured], list[range], float | None]:
    """Every computed iteration of `run`, measured again as the runner measures it."""
    from cryoet_pipeline.backends.dynamo_search import average_class

    plan = json.loads((run / PLAN).read_text())
    rounds = ((plan.get("setup") or {}).get("derived") or {}).get("rounds")
    if not rounds:
        raise SystemExit(f"{run}: its plan.json has no rounds (setup.derived.rounds): a plan "
                         "read from a Dynamo project has none, and early stop needs them")
    path = run_path(run)
    spans = round_spans(rounds, path.planned)
    try:
        load, starting, metadata = run_particles(run)
    except FileNotFoundError as error:
        raise SystemExit(f"{error}\nThe registry names its stacks from the folder the lane "
                         "ran in, the repository's root for a lane's project: run this "
                         "script from there.") from None
    tags = starting["particle_id"].astype(int)
    tilts = {int(tag): (float(low), float(high)) for tag, low, high in
             zip(tags, starting["tilt_min_deg"], starting["tilt_max_deg"], strict=True)}
    particles = {int(tag): load(int(tag)) for tag in tags}
    mask = read_map(node_folder(run, 0) / "mask.mrc")
    spacing = metadata.get("pixel_size_angstrom")
    spacing = float(spacing) if spacing else None

    # Changed class as the report counts it, over the iterations the run computed.
    iterations = read_classification(run, compute_initial_average=False).iterations
    changed = dict(zip((one.number for one in iterations), class_changes(iterations),
                       strict=True))
    found = []
    for number in path.done:
        columns, _ = read_particle_table(node_folder(run, number) / PARTICLES)
        shells: dict[int, int] = {}
        angstrom: dict[int, float] = {}
        for channel in sorted({int(value) for value in columns["channel"]}):
            # The channel's block holds every particle in the plan's order, as the runner
            # wrote it; its members are the ones assigned to it there.
            rows = np.flatnonzero((columns["channel"] == channel) & columns["assigned"])
            if len(rows) < 2:
                continue
            halves = []
            for half in (rows[0::2], rows[1::2]):
                members = [int(tag) for tag in columns["particle_id"][half]]
                average = average_class(
                    [particles[tag] for tag in members],
                    np.column_stack([columns[name][half] for name in ANGLES]),
                    np.column_stack([columns[name][half] for name in SHIFTS]),
                    [tilts[tag] for tag in members], mask, fmin=1, workers=workers)
                halves.append(average.average)
            count, crossing = fsc_shells(halves[0], halves[1], mask, spacing)
            shells[channel] = count
            if crossing is not None:
                angstrom[channel] = float(crossing)
        record = completed(node_folder(run, number))
        kept = shells_of(record.metrics) if record is not None else {}
        found.append(Measured(number=number, round=_round_of(spans, number),
                              changed=changed.get(number), shells=shells, angstrom=angstrom,
                              recorded=kept or None))
    return found, spans, spacing


def _round_of(spans: Sequence[range], number: int) -> int:
    return next(index for index, span in enumerate(spans, 1) if number in span)


def verdicts(measured: Sequence[Measured], spans: list[range], stops: Sequence[Stop],
             patience: int) -> list[Verdict]:
    """Where `patience` ends each round, fed the run's measures in the order it computed
    them; an iteration of a round already ended is one a shortened run would not have."""
    watch = Watch(spans, EarlyStop(patience=patience))
    ended: dict[int, Verdict] = {}
    first: Stop | None = None
    for one in measured:
        if one.round in ended:
            continue
        stop = watch.after(one.number, one.shells)
        if stop is not None:
            ended[one.round] = Verdict(patience, stop, one.round, exact=first is None)
            first = first or stop
    found = []
    cut = {stop.round: stop for stop in stops}
    for index in range(1, len(spans) + 1):
        if index in ended:
            found.append(ended[index])
        elif index in cut:
            # The run ended this round itself, before this patience had decided.
            found.append(Verdict(patience, None, index, exact=first is None, unseen=True))
    return found


def replay(run: Path, patiences: Sequence[int] = (1, 2, 3), *, workers: int = 1) -> Replay:
    run = Path(run).resolve()
    if not (run / PLAN).is_file():
        raise SystemExit(f"{run}: no {PLAN}, so not a run of the run-record layout")
    measured, spans, spacing = measure(run, workers=workers)
    path = run_path(run)
    found = [verdict for patience in patiences
             for verdict in verdicts(measured, spans, path.stops, patience)]
    return Replay(run=run, planned=path.planned, rounds=spans, stops=path.stops,
                  spacing=spacing, measured=measured, verdicts=found)


def describe(result: Replay, patiences: Sequence[int]) -> list[str]:
    measured = result.measured
    lines = [f"{result.run.name}: {len(measured)} of {result.planned} planned iterations "
             f"computed, rounds of " + ", ".join(str(len(span)) for span in result.rounds)
             + f"; each class's even/odd FSC at {FSC_THRESHOLD:g}, measured again from the "
             "run's records"]
    for stop in result.stops:
        lines.append(f"the run itself: {stop.describe()}")
    channels = sorted({channel for one in measured for channel in one.shells})
    head = ["iteration", "round", "changed class", *(f"class {k}" for k in channels)]
    rows = [head]
    for one in measured:
        cells = [str(one.number), str(one.round), "–" if one.changed is None else
                 str(one.changed)]
        for channel in channels:
            if channel not in one.shells:
                cells.append("–")
                continue
            angstrom = one.angstrom.get(channel)
            cells.append(f"{one.shells[channel]}" + (f" ({angstrom:.0f} Å)" if angstrom else ""))
        rows.append(cells)
    widths = [max(len(row[index]) for row in rows) for index in range(len(head))]
    lines += ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True))
              .rstrip() for row in rows]
    differ = [f"iteration {one.number}: {one.shells} here, {one.recorded} in its run.json"
              for one in measured if one.recorded is not None and one.recorded != one.shells]
    if any(one.recorded is not None for one in measured):
        lines.append("the run kept its own measures: " + ("; ".join(differ) if differ else
                                                          "the same as here"))
    for patience in patiences:
        mine = [verdict for verdict in result.verdicts if verdict.patience == patience]
        said = []
        for verdict in mine:
            if verdict.unseen:
                said.append(f"round {verdict.round}: cannot tell, the run itself left out the "
                            "iterations it would need")
            elif verdict.stop is not None:
                said.append(verdict.stop.describe().replace(" ended ", " would end ", 1)
                            + ("" if verdict.exact else " (read from the full run, after an "
                               "earlier stop)"))
        lines.append(f"patience {patience}: " + ("; ".join(said) if said
                                                 else "no round would end early"))
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="the run, <project>/mra/<name>")
    parser.add_argument("--patience", type=int, nargs="+", default=[1, 2, 3],
                        help="the patiences to try (default 1 2 3)")
    parser.add_argument("--workers", type=int, default=1,
                        help="threads for the averages; the maps do not depend on them")
    parser.add_argument("--json", type=Path, default=None,
                        help="also write the numbers to this file, outside the run")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error(f"--workers {args.workers}: give at least 1")
    if any(patience < 1 for patience in args.patience):
        parser.error("--patience takes whole numbers of iterations, at least 1")
    run = args.run.resolve()
    if args.json is not None and args.json.resolve().is_relative_to(run):
        parser.error(f"--json {args.json}: inside the run; this script writes nothing there")
    result = replay(run, args.patience, workers=args.workers)
    print("\n".join(describe(result, args.patience)))
    if args.json is not None:
        document = {
            "run": str(result.run), "planned": result.planned,
            "rounds": [[span.start, span.stop - 1] for span in result.rounds],
            "stops": [asdict(stop) for stop in result.stops], "spacing": result.spacing,
            "threshold": FSC_THRESHOLD,
            "iterations": [asdict(one) for one in result.measured],
            "verdicts": [{"patience": verdict.patience, "round": verdict.round,
                          "stop": None if verdict.stop is None else asdict(verdict.stop),
                          "exact": verdict.exact, "unseen": verdict.unseen}
                         for verdict in result.verdicts],
        }
        args.json.write_text(json.dumps(document, indent=1) + "\n")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
