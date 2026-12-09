#!/usr/bin/env python3
"""Where an MRA run stands: its rounds and iterations, which are done, running or still
to come, what each finished iteration gave, a few checks per round, and about how long
the rest will take.

    python3 scripts/show_mra.py outputs/ryr1/mra/bin8-ssn-i5        # one run
    python3 scripts/show_mra.py configs/lanes/ryr1-bin8.toml         # the lane's [mra] run
    python3 scripts/show_mra.py outputs/ryr1                         # every run in its mra/
    python3 scripts/show_mra.py <any of these> --json

Read-only and cheap: it reads plan.json, stops.json, each node's run.json, the finished
iterations' particle tables (pyarrow: run it in the pipeline's environment) and the lock
file beside the run, which names the last job that held it, and asks squeue, else
sacct, about that job. It averages nothing and writes nothing. Runs of the run-record
layout only (docs/run_records.md); a run carried on in Dynamo's layout is not read.

Rounds, iterations and refinement levels are three things (playbook V-13, averaging.md):
a round is a run of iterations that search alike; an iteration searches every particle
against every class's reference once and averages each class once; refinement levels
are passes over the angles inside one particle's search, each with half the step of the
pass before, all against the same reference. A pass leaves no record, so passes are
shown per round, never as done or to come.

What each finished iteration gave, beside its class sizes:

* changed: particles in another class than after the iteration before it on the run's
  path (the report's Changed class); near zero, the classes have settled;
* CC: the median correlation of the particles with their class. Compare it within a
  round only: a round's low-pass changes what the correlation compares;
* moved: the median turn of a particle's pose in its class, and the median move of its
  shift, since the iteration before. Each search tries the pose it starts from, so a pose
  moves only where the class's new average fits another better; read the turn beside the
  round's finest step, and across rounds as the search's grid changes;
* e/o FSC: the shells each class's even/odd FSC holds at 0.5, when early stop measured
  it (V-15). Both halves were aligned to one reference: never a resolution.

The checks are what the record shows and the code already treats so: a class dropped
(V-9); a round early stop ended (V-15); an attempt that failed, with its error; more
than 10 % of the particles changing class in the run's last iteration, the averaging
QC's threshold for a classification that has not converged (backends/subtomogram.py),
whose fix is more iterations in the last round (V-13); a job whose time limit ends
before the run would; a job that ended while an iteration was half done.

The estimate. A search costs about the same per orientation tried, per particle and
class, at one box: on max, run g2full's two global rounds searched 177.9 and 268.4 min
for 21,561 and 32,583 orientations a search, 0.277 ms each on each of 4 A40s. So each
iteration still to come is this run's own measured rate per card times the orientations
its search tries (every pass of its grid, counted as the search counts them), the
particles and the classes still alive, plus the median time this run spent outside the
search. A rate comes from iterations searched at the same box; for a box no finished
iteration searched at, the nearest box's rate is scaled by the voxels, and the estimate
says so. It assumes the cards of the last finished iteration. Two estimates are given:
the iteration a job is on, its estimate less the time it has run, or the one a job
will go on with, from its start, since a half-done attempt is not kept; and the whole
MRA, every iteration to come. Early stop may leave iterations out, which the whole
MRA's estimate does not foresee: with early stop on, it says so. While a job is on the
run, each comes with the time it ends near. There is no estimate before the first
iteration has finished. A job still waiting in the queue holds no lock and is not seen
here: `squeue --me`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cryoet_pipeline.backends.dynamo_search import angle_list  # noqa: E402
from cryoet_pipeline.mra_runs import PARTICLES, PLAN, RunPath, node_folder, run_path  # noqa: E402
from cryoet_pipeline.mra_stop import FSC_THRESHOLD, round_spans, shells_of  # noqa: E402
from cryoet_pipeline.particle_tables import read_particle_table  # noqa: E402
from cryoet_pipeline.runs import ATTEMPTS, RunRecord, completed, read_record  # noqa: E402

CHANGED_WARNING = 0.10
"""The averaging QC's share of particles changing class above which a classification has
not converged (backends/subtomogram.py)."""
LONGER = 1.5
"""How many times its estimate an iteration may run before the status says so."""
RUNNING = ("RUNNING", "COMPLETING")


@dataclass
class Check:
    """One finding: `W` wants a look or an action, `i` is to know."""

    level: str
    text: str


@dataclass
class Result:
    """What a finished iteration gave."""

    classes: dict[int, int]
    """Class: its particles. A class no particle chose is in `dropped` instead."""
    dropped: list[int]
    changed: int | None
    cc: float | None
    rotation_deg: float | None
    shift_px: float | None
    fsc: dict[int, tuple[int, float | None]] = field(default_factory=dict)
    """Class: the shells its even/odd FSC holds at 0.5, and the crossing in A."""


@dataclass
class Iteration:
    number: int
    round: int
    state: str
    """done; running; begun (an attempt folder, and no Slurm to say whether a job is on
    it); attempt left (the job that began it has ended); left out (early stop); to come."""
    search: str
    candidates: int
    """Orientations one particle tries in one class: every pass of its search."""
    dim: int
    channels: int | None = None
    """Classes searched (done), or alive to search (to come)."""
    minutes: float | None = None
    """Done: the node's time. Running: so far."""
    search_minutes: float | None = None
    estimate_minutes: float | None = None
    """Running or to come: the whole iteration's."""
    basis: str | None = None
    started: str | None = None
    ended: str | None = None
    job: str | None = None
    result: Result | None = None
    failures: list[str] = field(default_factory=list)


@dataclass
class Round:
    number: int
    iterations: list[int]
    search: str
    passes: int
    finest_deg: float
    dim: int
    checks: list[Check] = field(default_factory=list)


@dataclass
class Status:
    run: str
    state: str
    """finished; running; stopped; not known (an iteration begun, or a job named, and no
    Slurm to ask); not set up."""
    current: int | None
    """The iteration a job is on or will go on with, 0 for the setup; None when finished."""
    particles: int | None
    box: int | None
    pixel_angstrom: float | None
    channels: list[int]
    early_stop: dict[str, Any] | None
    planned: int
    done: list[int]
    left_out: list[int]
    to_come: list[int]
    rounds: list[Round]
    iterations: list[Iteration]
    remaining_minutes: float | None
    """About how long the whole MRA has left: every iteration to come, early stop or not."""
    finish_at: str | None
    """When the whole MRA ends at that, while a job is on it."""
    current_minutes: float | None
    """About how long the iteration a job is on, or will go on with, has left; a half-done
    attempt a stopped job left counts from its start."""
    current_finish_at: str | None
    """When that iteration ends, while a job is on it."""
    eta_basis: str | None
    job: dict[str, Any] | None
    checks: list[Check]
    report: str | None


# --- the orientations a search tries ---------------------------------------------------


@cache
def _grid(aperture: float, sampling: float, inplane_range: float,
          inplane_sampling: float) -> int:
    grid = angle_list((0.0, 0.0, 0.0), aperture, sampling,  # type: ignore[no-untyped-call]
                      inplane_range, inplane_sampling)
    return len(grid)


def candidates(search: dict[str, Any]) -> int:
    """How many orientations one particle tries against one reference in an iteration
    of this search: each pass's grid, as `dynamo_search.refine_particle` makes it around
    the best angle of the pass before, with half its step."""
    cone, step = float(search["cone_aperture"]), float(search["cone_sampling"])
    inplane, inplane_step = float(search["inplane_range"]), float(search["inplane_sampling"])
    factor = float(search.get("refine_factor") or 2.0)
    total = 0
    for _ in range(int(search["refine"]) + 1):
        total += _grid(cone, step, inplane, inplane_step)
        cone, inplane = factor * step, factor * inplane_step
        step, inplane_step = step / factor, inplane_step / factor
    return total


def finest_deg(search: dict[str, Any]) -> float:
    """The step of a search's last pass."""
    factor = float(search.get("refine_factor") or 2.0)
    return float(search["cone_sampling"]) / factor ** int(search["refine"])


def describe_search(search: dict[str, Any], box: int | None, pixel: float | None) -> str:
    """A search in a few words: low-pass, range, first step to the last pass's, box."""
    low = float(search["low"])
    band = f"{box * pixel / low:.0f} Å" if box and pixel and low else f"low-pass {low:g} px"
    cone = float(search["cone_aperture"])
    steps = f"{float(search['cone_sampling']):.1f}°"
    if int(search["refine"]):
        steps += f"→{finest_deg(search):.1f}°"
    reach = f"global {steps}" if cone >= 360 else f"cone {cone:g}°, {steps}"
    dim = int(search.get("dim") or 0)
    return f"{band}, {reach}" + (f", at {dim} px" if dim and dim != box else "")


# --- what a finished iteration gave ----------------------------------------------------


def _matrices(angles: np.ndarray) -> np.ndarray:
    """`dynamo_search.euler_matrix` for rows of tdrot, tilt, narot in degrees."""
    td, ti, na = np.deg2rad(np.asarray(angles, dtype=float)).T
    a, b, c, d, e, f = np.cos(td), np.sin(td), np.cos(ti), np.sin(ti), np.cos(na), np.sin(na)
    return np.stack([
        np.stack([a * e - b * c * f, -e * b - a * c * f, d * f], axis=-1),
        np.stack([a * f + b * c * e, -b * f + a * c * e, -d * e], axis=-1),
        np.stack([b * d, a * d, c], axis=-1),
    ], axis=-2)


def turn_deg(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The angle of the rotation from one pose to another, row by row."""
    trace = np.einsum("nij,nij->n", _matrices(first), _matrices(second))
    turns: np.ndarray = np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
    return turns


_ANGLES = ("tdrot_deg", "tilt_deg", "narot_deg")
_SHIFTS = ("shift_x_px", "shift_y_px", "shift_z_px")


def _keys(columns: dict[str, np.ndarray]) -> np.ndarray:
    """One number per row for (particle, class)."""
    return columns["particle_id"].astype(np.int64) * 65536 + columns["channel"].astype(np.int64)


def result_of(columns: dict[str, np.ndarray], before: dict[str, np.ndarray] | None,
              metrics: dict[str, float]) -> Result:
    """An iteration's particle table read as its classes, set beside the table of the
    iteration before it on the run's path."""
    assigned = np.asarray(columns["assigned"], dtype=bool)
    channel = columns["channel"].astype(int)
    sizes = {k: int(np.sum(assigned & (channel == k))) for k in sorted(set(channel.tolist()))}
    changed = rotation = shift = None
    if before is not None:
        was = np.asarray(before["assigned"], dtype=bool)
        previous = dict(zip(before["particle_id"][was].astype(int).tolist(),
                            before["channel"][was].astype(int).tolist(), strict=True))
        changed = sum(previous.get(tag) != k for tag, k in zip(
            columns["particle_id"][assigned].astype(int).tolist(), channel[assigned].tolist(),
            strict=True))
        # A particle's pose in the class it is in now, against its pose in that class the
        # iteration before: every live class searches every particle.
        keys, old = _keys(columns)[assigned], _keys(before)
        order = np.argsort(old)
        where = np.minimum(np.searchsorted(old[order], keys), len(old) - 1)
        found = old[order][where] == keys
        if found.any():
            now, then = np.flatnonzero(assigned)[found], order[where[found]]
            rotation = float(np.median(turn_deg(
                np.column_stack([columns[name][now] for name in _ANGLES]),
                np.column_stack([before[name][then] for name in _ANGLES]))))
            moves = (np.column_stack([columns[name][now] for name in _SHIFTS])
                     - np.column_stack([before[name][then] for name in _SHIFTS]))
            shift = float(np.median(np.linalg.norm(moves, axis=1)))
    return Result(
        classes={k: count for k, count in sizes.items() if count},
        dropped=[k for k, count in sizes.items() if not count],
        changed=int(changed) if changed is not None else None,
        cc=float(np.median(columns["cc"][assigned])) if assigned.any() else None,
        rotation_deg=rotation, shift_px=shift,
        fsc={k: (shells, metrics.get(f"class_{k}_fsc_angstrom"))
             for k, shells in shells_of(metrics).items()},
    )


# --- the job on the run ----------------------------------------------------------------


def _slurm(command: list[str]) -> list[list[str]]:
    if shutil.which(command[0]) is None:
        return []
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return [line.split("|") for line in result.stdout.splitlines() if line]


def slurm_seconds(text: str | None) -> float | None:
    """Slurm's minutes, minutes:seconds, hours:minutes:seconds, or days-hours,
    days-hours:minutes, days-hours:minutes:seconds; None for UNLIMITED and the like."""
    if not text:
        return None
    text, days = text.strip(), 0
    if "-" in text:
        head, text = text.split("-", 1)
        if not head.isdigit():
            return None
        days = int(head)
    parts = text.split(":")
    if not 1 <= len(parts) <= 3 or not all(part.isdigit() for part in parts):
        return None
    numbers = [int(part) for part in parts]
    if days or len(parts) == 3:
        hours, minutes, seconds = (numbers + [0, 0])[:3]
    elif len(parts) == 2:
        hours, (minutes, seconds) = 0, numbers
    else:
        hours, minutes, seconds = 0, numbers[0], 0
    return float(((days * 24 + hours) * 60 + minutes) * 60 + seconds)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_job(run: Path, slurm: bool = True) -> dict[str, Any] | None:
    """The job the run's lock file names (cryoet_pipeline.run_lock.holder), and what
    Slurm says of it: on the run still, or how it ended. None for a run no job locked."""
    import re

    try:
        line = (run.parent / f"{run.name}.lock").read_text().strip().splitlines()[0]
    except (OSError, IndexError):
        return None
    match = re.match(
        r"^(?:job (?P<id>\d+)(?: \((?P<name>[^)]*)\))?|a process outside SLURM) on "
        r"(?P<host>\S+), pid (?P<pid>\d+), since (?P<since>\S+)", line)
    job: dict[str, Any] = {"holder": line, "state": None}
    if match is None:
        return job
    job.update({key: value for key, value in match.groupdict().items() if value is not None})
    if "id" not in job:
        if job["host"] == socket.gethostname():
            job["state"] = "RUNNING" if _pid_alive(int(job["pid"])) else "ENDED"
        return job
    if not slurm:
        return job
    rows = _slurm(["squeue", "-h", "-j", job["id"], "-o", "%T|%M|%L|%l|%N"])
    if rows and len(rows[0]) == 5:
        job.update(zip(("state", "elapsed", "left", "limit", "node"), rows[0], strict=True))
        job["source"] = "squeue"
        return job
    rows = _slurm(["sacct", "-n", "-P", "-X", "-j", job["id"],
                   "-o", "State,Elapsed,Timelimit,End,NodeList"])
    if rows and len(rows[0]) == 5:
        job.update(zip(("state", "elapsed", "limit", "end", "node"), rows[0], strict=True))
        job["state"] = str(job["state"]).split()[0]  # "CANCELLED by 123"
        job["source"] = "sacct"
    return job


# --- reading the run -------------------------------------------------------------------


def _time(text: Any) -> datetime | None:
    try:
        value = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return value if value.tzinfo else value.astimezone()


def _minutes(record: RunRecord) -> float | None:
    start, end = _time(record.started_at), _time(record.ended_at)
    return (end - start).total_seconds() / 60 if start and end else None


def _units(record: RunRecord) -> int:
    """What the search was shared over: the GPUs for the torch kernel, the workers for
    numpy's."""
    execution = record.execution_params
    value = execution.get("devices" if execution.get("kernel") == "torch" else "workers")
    try:
        return max(1, int(value or 1))
    except (TypeError, ValueError):
        return 1


def _failures(run: Path) -> dict[int, list[str]]:
    """Failed attempts, by the node they were for (0 for the setup), oldest first."""
    found: dict[int, list[tuple[str, str]]] = {}
    for path in (run / ATTEMPTS).glob("*/run.json"):
        try:
            record = read_record(path.parent)
        except ValueError:
            continue
        if record is None or record.status != "failed":
            continue
        number = int(record.content_params.get("iteration") or 0)
        found.setdefault(number, []).append((record.ended_at, (
            f"an attempt failed ({record.ended_at}, job {record.slurm_job_id or '?'} on "
            f"{record.host or '?'}): {record.error}")))
    return {number: [text for _, text in sorted(items)] for number, items in found.items()}


def _rounds_of(plan: dict[str, Any], planned: int) -> list[range]:
    """Each round's iterations: the setup's rounds, else runs of equal searches (a plan
    read from a Dynamo project)."""
    rounds = ((plan.get("setup") or {}).get("derived") or {}).get("rounds")
    if rounds:
        try:
            return round_spans(rounds, planned)
        except ValueError:
            pass
    searches = [item["search"] for item in plan["iterations"]]
    spans: list[range] = []
    start = 1
    for number in range(2, planned + 2):
        if number > planned or searches[number - 1] != searches[start - 1]:
            spans.append(range(start, number))
            start = number
    return spans


def _particles(run: Path, plan: dict[str, Any]) -> tuple[int | None, int | None, float | None]:
    """Particles, box and pixel size, from the setup's record, else from its table."""
    derived = (plan.get("setup") or {}).get("derived") or {}
    count, box, pixel = (derived.get("particles"), derived.get("box_px"),
                         derived.get("pixel_size_angstrom"))
    table = node_folder(run, 0) / PARTICLES
    if (count is None or not box or not pixel) and table.is_file():
        columns, metadata = read_particle_table(table)
        count = count if count is not None else len(columns["particle_id"])
        box = box or metadata.get("box_px")
        pixel = pixel or metadata.get("pixel_size_angstrom")
    return (int(count) if count is not None else None, int(box) if box else None,
            float(pixel) if pixel else None)


def _next(path: RunPath) -> int:
    """The iteration the run goes on with: after a stop, the next round's first."""
    if not path.done:
        return 1
    stop = next((one for one in path.stops if one.after == path.last), None)
    return stop.next if stop is not None else path.done[-1] + 1


def read_status(run: Path, *, slurm: bool = True, now: datetime | None = None,
                results: str = "all") -> Status:
    """Where the run in `run` stands. `results` "all" reads every finished iteration's
    particle table, "last" only the last two: what the last iteration gave."""
    run = Path(run)
    if not (run / PLAN).is_file():
        raise ValueError(f"{run}: no {PLAN}, so no MRA run of the run-record layout")
    now = now or datetime.now().astimezone()
    plan = json.loads((run / PLAN).read_text())
    planned = len(plan.get("iterations") or [])
    path = run_path(run)
    count, box, pixel = _particles(run, plan)
    channels = [int(k) for k in plan.get("channels") or []]
    spans = _rounds_of(plan, planned)
    round_of = {number: index for index, span in enumerate(spans, 1) for number in span}
    failures = _failures(run)
    setup = completed(node_folder(run, 0))
    records = {number: record for number in path.done
               if (record := completed(node_folder(run, number))) is not None}
    current = None if path.finished else (_next(path) if setup is not None else 0)

    iterations: dict[int, Iteration] = {}
    for number in range(1, planned + 1):
        search = plan["iterations"][number - 1]["search"]
        iterations[number] = Iteration(
            number=number, round=round_of.get(number, 0),
            state=("done" if number in records else
                   "left out" if number in path.left_out else "to come"),
            search=describe_search(search, box, pixel), candidates=candidates(search),
            dim=int(search.get("dim") or 0) or (box or 0),
            failures=failures.get(number, []),
        )

    # The finished iterations, along the run's path: the classes searched are those the
    # node before left alive (each surviving class is one of its selections).
    alive = len(channels)
    reading = list(path.done) if results == "all" else list(path.done[-2:])
    before: dict[str, np.ndarray] | None = None
    for number in path.done:
        record, one = records[number], iterations[number]
        one.channels = alive
        alive = len(record.selections)
        one.minutes = _minutes(record)
        searching = record.metrics.get("search_seconds")
        one.search_minutes = searching / 60 if searching is not None else None
        one.started, one.ended, one.job = record.started_at, record.ended_at, record.slurm_job_id
        if number in reading:
            columns, _ = read_particle_table(node_folder(run, number) / PARTICLES)
            one.result = result_of(columns, before, record.metrics)
            before = columns

    job = lock_job(run, slurm)
    known = job is not None and job.get("state") is not None
    running = known and job is not None and job["state"] in RUNNING
    attempt = None
    if current is not None:
        folder = node_folder(run, current)
        begun = sorted(run.glob(f"{folder.name}.tmp-*"), key=lambda item: item.stat().st_mtime)
        attempt = begun[-1] if begun else None
    if current and attempt is not None:
        one = iterations[current]
        one.state = "running" if running else "attempt left" if known else "begun"
        last = records[path.done[-1]] if path.done else setup
        if running and last is not None and job is not None and last.slurm_job_id == job.get("id"):
            started = _time(last.ended_at)  # the same job went straight on
        else:
            started = datetime.fromtimestamp(attempt.stat().st_mtime).astimezone()
        if started is not None:
            one.started = started.isoformat(timespec="seconds")
            if running:
                one.minutes = (now - started).total_seconds() / 60

    to_come = list(range(current, planned + 1)) if current else []
    for number in to_come:
        iterations[number].channels = alive
    remaining, basis = _estimate([iterations[n] for n in path.done], records,
                                 [iterations[n] for n in to_come], count)
    current_left = None
    if current and current in to_come and (item := iterations[current]).estimate_minutes:
        spent = item.minutes if item.state == "running" and item.minutes is not None else 0.0
        current_left = max(item.estimate_minutes - spent, 0.0)

    if path.finished:
        state = "finished"
    elif running:
        state = "running"
    elif job is not None and not known:
        state = "not known"
    elif job is None and attempt is not None:
        state = "not known"
    elif setup is None and job is None:
        state = "not set up"
    else:
        state = "stopped"

    status = Status(
        run=str(run), state=state, current=current, particles=count, box=box,
        pixel_angstrom=pixel, channels=channels, early_stop=plan.get("early_stop"),
        planned=planned, done=list(path.done), left_out=list(path.left_out), to_come=to_come,
        rounds=_rounds(spans, plan, iterations, box, pixel, path),
        iterations=list(iterations.values()), remaining_minutes=remaining, finish_at=None,
        current_minutes=current_left, current_finish_at=None, eta_basis=basis, job=job,
        checks=[], report=_report(run, records),
    )
    if remaining is not None and to_come and state == "running":
        status.finish_at = (now + timedelta(minutes=remaining)).isoformat(timespec="minutes")
    if current_left is not None and state == "running":
        status.current_finish_at = (now + timedelta(minutes=current_left)).isoformat(
            timespec="minutes")
    status.checks = _run_checks(status, iterations, failures, setup is not None)
    return status


def _estimate(done: list[Iteration], records: dict[int, RunRecord], to_come: list[Iteration],
              particles: int | None) -> tuple[float | None, str | None]:
    """Each iteration still to come, in minutes, into its `estimate_minutes`; returns
    their total less what the running one has done, and what that rests on."""
    if not to_come:
        return None, None
    rates: dict[int, list[float]] = {}
    outside: list[float] = []
    units = 1
    for one in done:
        record = records[one.number]
        searching = record.metrics.get("search_seconds")
        if searching is None or one.minutes is None or not one.channels or not particles:
            continue
        units = _units(record)
        rates.setdefault(one.dim, []).append(
            searching * units / (one.candidates * particles * one.channels))
        outside.append(max(one.minutes * 60 - searching, 0.0))
    if not rates or not particles:
        return None, None
    rest = median(outside)
    scaled: set[int] = set()
    total = 0.0
    for one in to_come:
        if one.dim in rates:
            rate = median(rates[one.dim])
            one.basis = "measured at this box"
        else:
            nearest = min(rates, key=lambda dim: (abs(dim - one.dim), dim))
            rate = median(rates[nearest]) * (one.dim / nearest) ** 3
            one.basis = f"scaled from {nearest} px"
            scaled.add(nearest)
        seconds = rate * one.candidates * particles * (one.channels or 1) / units + rest
        one.estimate_minutes = seconds / 60
        spent = one.minutes if one.state == "running" and one.minutes is not None else 0.0
        total += max(one.estimate_minutes - spent, 0.0)
    basis = (f"this run's own search rate, on {units} " + ("card" if units == 1 else "cards")
             + " as its last finished iteration")
    if scaled:
        basis += ("; scaled by the voxels from " + ", ".join(f"{dim} px" for dim in sorted(scaled))
                  + " for a box no finished iteration searched at: rough")
    return total, basis


def _rounds(spans: list[range], plan: dict[str, Any], iterations: dict[int, Iteration],
            box: int | None, pixel: float | None, path: RunPath) -> list[Round]:
    stops = {stop.round: stop for stop in path.stops}
    rounds = []
    for index, span in enumerate(spans, 1):
        search = plan["iterations"][span[0] - 1]["search"]
        one = Round(number=index, iterations=list(span),
                    search=describe_search(search, box, pixel),
                    passes=int(search["refine"]) + 1, finest_deg=finest_deg(search),
                    dim=int(search.get("dim") or 0) or (box or 0))
        for number in span:
            item = iterations[number]
            if item.result is not None:
                one.checks += [Check("i", f"class {k} dropped in iteration {number}: no particle "
                                          "chose it, so it searches no more (playbook V-9)")
                               for k in item.result.dropped]
            if item.state == "done":
                one.checks += [Check("i", f"iteration {number}: {text}; computed again since")
                               for text in item.failures]
        if index in stops:
            one.checks.append(Check("i", f"{stops[index].describe()} (playbook V-15)"))
        last = path.last
        if (path.finished and last is not None and last in span
                and (result := iterations[last].result) is not None):
            total = sum(result.classes.values())
            if result.changed is not None and total and result.changed > CHANGED_WARNING * total:
                one.checks.append(Check(
                    "W", f"{result.changed:,} particles ({result.changed / total:.0%}) changed "
                         f"class in iteration {last}, the run's last: the classes had not "
                         f"settled (over {CHANGED_WARNING:.0%}, the averaging QC's threshold); "
                         "more iterations in the last round (playbook V-13, item 1)"))
        rounds.append(one)
    return rounds


def _run_checks(status: Status, iterations: dict[int, Iteration], failures: dict[int, list[str]],
                set_up: bool) -> list[Check]:
    checks: list[Check] = []
    number, job = status.current, status.job
    current = iterations.get(number) if number else None
    what = "the setup" if number == 0 else f"iteration {number}"
    if number is not None and failures.get(number):
        more = len(failures[number]) - 1
        checks.append(Check("W", f"{what}: {failures[number][-1]}"
                                 + (f" ({more} earlier attempt{'s' if more > 1 else ''} failed "
                                    "too)" if more else "")))
    if status.state == "stopped" and number is not None:
        if job is not None:
            half = current is not None and current.state == "attempt left"
            checks.append(Check("W", f"job {job.get('id') or job['holder']} ended "
                                     f"{job.get('state')}"
                                     + (f" while {what} was half done" if half else "")
                                     + f"; submitted again, the run carries on with {what}"))
        else:
            checks.append(Check("W", f"no lock names a job on the run, and nothing is begun: "
                                     f"submitted again, the run carries on with {what}"))
    if status.state == "not known" and current is not None and current.state == "begun":
        checks.append(Check("i", f"{what} was begun at {_clock(current.started)}; whether a job "
                                 "is still on it Slurm was not asked"))
    if (status.state == "running" and current is not None and current.estimate_minutes
            and current.minutes is not None
            and current.minutes > LONGER * current.estimate_minutes):
        checks.append(Check("i", f"{what} has run {_duration(current.minutes)}, more than "
                                 f"{LONGER:g} times its estimate "
                                 f"({_duration(current.estimate_minutes)})"))
    left = slurm_seconds(job.get("left")) if job is not None and status.state == "running" \
        else None
    if left is not None and status.remaining_minutes is not None and job is not None \
            and status.remaining_minutes * 60 > left:
        reached, total = None, 0.0
        for one in status.to_come:
            item = iterations[one]
            spent = item.minutes if item.state == "running" and item.minutes else 0.0
            total += max((item.estimate_minutes or 0.0) - spent, 0.0)
            if total * 60 > left:
                reached = one
                break
        checks.append(Check(
            "W", f"about {_duration(status.remaining_minutes)} of iterations left, and job "
                 f"{job['id']} has {_duration(left / 60)} left of its time limit"
                 + (f": it reaches the limit in iteration {reached}" if reached else "")
                 + "; submitted again after it ends, the run carries on from its last "
                   "finished iteration"))
    return checks


def _report(run: Path, records: dict[int, RunRecord]) -> str | None:
    """The classification report beside the run, and whether it is older than the last
    finished iteration."""
    report = run.parent / f"{run.name}_classification_report.pdf"
    if not report.is_file():
        return None
    if not records:
        return str(report)
    last = max(records, key=lambda number: records[number].ended_at)
    ended = _time(records[last].ended_at)
    written = datetime.fromtimestamp(report.stat().st_mtime).astimezone()
    if ended is not None and written < ended:
        return f"{report} (written before iteration {last} ended: write it again)"
    return f"{report} (written after iteration {last})"


# --- for a terminal --------------------------------------------------------------------


def _duration(minutes: float) -> str:
    minutes = max(minutes, 0.0)
    if minutes < 1:
        return "under 1 min"
    if minutes < 60:
        return f"{minutes:.0f} min"
    hours, rest = divmod(round(minutes), 60)
    if hours < 24:
        return f"{hours} h {rest:02d} min"
    days, hours = divmod(hours, 24)
    return f"{days} d {hours} h"


def _short(minutes: float | None) -> str:
    if minutes is None:
        return ""
    return f"{minutes:.1f} min" if minutes < 10 else _duration(minutes)


def _clock(text: Any) -> str:
    value = _time(text)
    if value is None:
        return "?"
    today = datetime.now().astimezone().date()
    return value.strftime("%H:%M" if value.date() == today else "%d %b %H:%M")


def headline(status: Status) -> str:
    if status.state == "finished":
        return (f"finished, {len(status.done)} of {status.planned} iterations"
                + (f", {len(status.left_out)} left out by early stop" if status.left_out else ""))
    if status.current is None:
        return status.state
    if status.current == 0:
        where = "the setup"
    else:
        where = (f"iteration {status.current} of {status.planned} (round "
                 f"{status.iterations[status.current - 1].round} of {len(status.rounds)})")
    if status.state == "running":
        return f"running {where}"
    if status.state == "stopped":
        return f"stopped; next {where}"
    return f"{status.state}; next {where}"


def _job_line(job: dict[str, Any] | None) -> str | None:
    if job is None:
        return None
    if "id" not in job:
        return f"lock: {job['holder']} ({job.get('state') or 'state not known'})"
    text = f"job {job['id']}" + (f" ({job['name']})" if job.get("name") else "")
    if job.get("state") is None:
        return f"{text}, on the run since {_clock(job.get('since'))}; Slurm not asked"
    text += f" {job['state']}" + (f" on {job['node']}" if job.get("node") else "")
    if job.get("source") == "squeue":
        return text + f", {job.get('elapsed')} of {job.get('limit')}, {job.get('left')} left"
    return (text + f", ran {job.get('elapsed')} of {job.get('limit')}, ended "
            f"{_clock(job.get('end'))}")


def render(status: Status) -> list[str]:
    lines = [f"{status.run}: {headline(status)}"]
    about = [f"{status.particles:,} particles"] if status.particles is not None else []
    about.append("classes " + " ".join(map(str, status.channels)))
    if status.box:
        about.append(f"box {status.box} px" + (f" at {status.pixel_angstrom:g} Å/px"
                                               if status.pixel_angstrom else ""))
    if status.early_stop:
        about.append(f"early stop {status.early_stop.get('criterion')}, patience "
                     f"{status.early_stop.get('patience')}")
    lines.append(", ".join(about))
    if (job := _job_line(status.job)) is not None:
        lines.append(job)
    progress = f"done {len(status.done)} of {status.planned} iterations"
    if status.left_out:
        progress += f", {len(status.left_out)} left out by early stop"
    if status.to_come:
        progress += f", to come {len(status.to_come)}"
    lines.append(progress)
    lines += _time_left(status)
    if status.eta_basis:
        lines.append(f"  estimate: {status.eta_basis}")

    lines += ["", "rounds"]
    rows = [["round", "iterations", "search", "passes", "finest"]]
    for one in status.rounds:
        first, last = one.iterations[0], one.iterations[-1]
        rows.append([str(one.number), str(first) if first == last else f"{first}–{last}",
                     one.search, str(one.passes), f"{one.finest_deg:.1f}°"])
    lines += _table(rows)

    channels = status.channels
    measured = any(item.result is not None and item.result.fsc for item in status.iterations)
    rows = [["it", "round", "state", "time", *(f"class {k}" for k in channels), "changed",
             "CC", "moved"] + ([f"e/o FSC {FSC_THRESHOLD:g}"] if measured else [])]
    for item in status.iterations:
        rows.append(_iteration_row(item, channels, measured))
    lines += ["", "iterations"] + _table(rows)
    lines.append("  changed: since the iteration before; CC: compare within a round; moved: "
                 "median turn and shift of a pose in its class")
    if measured:
        lines.append("  e/o FSC: class:shells; both halves aligned to one reference, never a "
                     "resolution (playbook V-15)")

    checks = [(f"round {one.number}", check) for one in status.rounds for check in one.checks]
    checks += [("run", check) for check in status.checks]
    lines += ["", "checks"]
    lines += [f"  {where}  {check.level}  {check.text}" for where, check in checks] \
        or ["  nothing to flag"]
    if status.report:
        lines += ["", f"report  {status.report}"]
    return lines


def _time_left(status: Status) -> list[str]:
    """About how long the iteration a job is on, or will go on with, has left, and the
    whole MRA; while a job is on them, when each ends."""
    if not status.to_come:
        return []
    if status.remaining_minutes is None:
        return ["  time left: no estimate before an iteration has finished"]
    running = status.state == "running"
    lines = []
    number = status.current
    item = status.iterations[number - 1] if number else None
    if item is not None and item.estimate_minutes and status.current_minutes is not None:
        text = f"  iteration {number}: "
        if running and item.minutes is not None and item.minutes >= item.estimate_minutes:
            text += (f"past its estimate of about {_duration(item.estimate_minutes)}, running "
                     f"for {_duration(item.minutes)}")
        elif running:
            text += (f"about {_duration(status.current_minutes)} left, done near "
                     f"{_clock(status.current_finish_at)}")
        else:
            text += (f"about {_duration(status.current_minutes)}"
                     + (", from its start" if item.state == "attempt left" else "")
                     + ", once a job is on it")
        lines.append(text)
    text = f"  whole MRA: about {_duration(status.remaining_minutes)}"
    text += (f" left, done near {_clock(status.finish_at)}" if running and status.finish_at
             else " of computing, once a job is on it")
    if status.early_stop:
        text += ("; it counts every iteration to come, and early stop, which is on, may "
                 "leave some out")
    lines.append(text)
    return lines


def _iteration_row(item: Iteration, channels: Sequence[int], measured: bool) -> list[str]:
    result = item.result
    if item.state == "done":
        time = _short(item.minutes)
    elif item.state == "running":
        time = (f"{_short(item.minutes)} of ~{_short(item.estimate_minutes)}"
                if item.estimate_minutes else f"{_short(item.minutes)} so far")
    elif item.state in ("begun", "attempt left"):
        time = f"began {_clock(item.started)}"
    elif item.estimate_minutes is not None:
        time = f"~{_short(item.estimate_minutes)}"
    else:
        time = ""
    sizes = [""] * len(channels)
    changed = cc = moved = ""
    if result is not None:
        sizes = [f"{result.classes[k]:,}" if k in result.classes else
                 "0" if k in result.dropped else "–" for k in channels]
        total = sum(result.classes.values())
        changed = ("–" if result.changed is None else
                   f"{result.changed:,} ({100 * result.changed / total:.1f}%)" if total else "")
        cc = f"{result.cc:.3f}" if result.cc is not None else ""
        if result.rotation_deg is not None:
            moved = f"{result.rotation_deg:.1f}° {result.shift_px or 0.0:.1f} px"
    elif item.state == "done":
        changed = "(not read)"
    row = [str(item.number), str(item.round), item.state, time, *sizes, changed, cc, moved]
    if measured:
        row.append(" ".join(f"{k}:{shells}" for k, (shells, _) in sorted(result.fsc.items()))
                   if result is not None else "")
    return row


def _table(rows: list[list[str]], indent: int = 2) -> list[str]:
    widths = [max(len(row[index]) for row in rows) for index in range(len(rows[0]))]
    return [(" " * indent + "  ".join(text.ljust(width) for text, width in
                                      zip(row, widths, strict=True))).rstrip()
            for row in rows]


def overview_line(status: Status) -> str:
    text = f"{Path(status.run).name}  {headline(status)}"
    last = status.iterations[status.done[-1] - 1].result if status.done else None
    if last is not None and last.changed is not None and last.classes:
        text += f"; changed {100 * last.changed / sum(last.classes.values()):.1f}% in the last"
    if status.to_come and status.remaining_minutes is not None:
        parts = [f"about {_duration(status.remaining_minutes)} of the whole MRA"]
        if status.current and status.current_minutes is not None:
            parts.insert(0, f"about {_duration(status.current_minutes)} of iteration "
                            f"{status.current}")
        text += ("; left: " + ", ".join(parts)
                 + (" (early stop not counted)" if status.early_stop else ""))
    warnings = sum(check.level == "W" for one in status.rounds for check in one.checks)
    warnings += sum(check.level == "W" for check in status.checks)
    if warnings:
        text += f"; {warnings} warning" + ("s" if warnings > 1 else "")
    return text


def runs_in(folder: Path) -> list[Path]:
    """The MRA runs in a project's mra/, or in an mra/ folder itself."""
    mra = folder / "mra" if (folder / "mra").is_dir() else folder
    return sorted(path.parent for path in mra.glob("*/plan.json"))


def _lane_run(config: Path) -> Path:
    """The run a lane's [mra] names, in its project's mra/."""
    import run_series

    from cryoet_pipeline.mra_lane import LaneMraError, lane_mra

    _, cfg = run_series.read_config(config)
    try:
        run = lane_mra(cfg).run(ROOT)
    except LaneMraError as error:
        raise SystemExit(f"{config}: {error}") from None
    try:
        return run.relative_to(Path.cwd().resolve())
    except ValueError:
        return run


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(asdict(value), default=str))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", type=Path,
                        help="a run (<project>/mra/<name>), a lane config, or a project")
    parser.add_argument("--json", action="store_true", help="print the status as JSON")
    parser.add_argument("--no-slurm", action="store_true",
                        help="do not ask squeue and sacct about the job the lock names")
    args = parser.parse_args(argv)
    target, slurm = args.target, not args.no_slurm

    if target.suffix == ".toml":
        run = _lane_run(target)
        if not (run / PLAN).is_file():
            print(f"{run}: no such run yet; {target}'s [mra] gives it this name")
            others = runs_in(run.parent)
            if others:
                print(f"the runs in {run.parent}:")
                for other in others:
                    print(f"  {overview_line(read_status(other, slurm=slurm, results='last'))}")
            return 1
        target = run
    if (target / PLAN).is_file():
        status = read_status(target, slurm=slurm)
        print(json.dumps(_jsonable(status), indent=1) if args.json else "\n".join(render(status)))
        return 0
    runs = runs_in(target) if target.is_dir() else []
    if not runs:
        raise SystemExit(f"{target}: no MRA run (no {PLAN}), lane config, or folder with runs "
                         "in mra/")
    statuses = [read_status(one, slurm=slurm, results="last") for one in runs]
    if args.json:
        print(json.dumps([_jsonable(one) for one in statuses], indent=1))
        return 0
    print(f"{len(runs)} MRA run{'s' if len(runs) > 1 else ''} in {runs[0].parent}")
    for one in statuses:
        print(f"  {overview_line(one)}")
    print(f"one in detail: python3 scripts/show_mra.py {runs[0].parent}/<name>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
