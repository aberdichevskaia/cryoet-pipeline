"""An MRA run in the run-record layout (docs/run_records.md): a plan of nodes.

    <run>/plan.json          what the run was asked for: the setup's record, every
                             iteration's search
    <run>/setup/             node mra-setup: particles.parquet (one row per particle:
                             its series, stack and index, pick position, wedge, score,
                             decoy mark, starting pose), reference_<k>.mrc (each
                             channel's seed), mask.mrc
    <run>/ite_0001/          node mra-iteration: particles.parquet (one row per particle
                             and channel searched), average_<k>.mrc (each surviving class)
    <run>/ite_0002/ ...
    <run>/stops.json         the rounds early stop ended before their last iteration, when
                             one did (`mra_stop`): those iterations have no folder

Each node is a run with its own run.json (`tomobear.runs`), and starts from what
the node before it wrote: the setup's seeds and starting poses, then each iteration's
averages and poses, the maps as float32 and the poses as float64, as written. So a run
carried on after a stop ends as the unstopped one does. A node whose record is there,
succeeded, with the fingerprint this plan gives it, is not computed again; one there with
another fingerprint is refused: a job submitted again carries its own plan on and no
other. Each iteration starts from the node before it in the run's path: the one before
it in the plan, or, after a round early stop ended, that round's last computed iteration
(`run_path`).

The computation is `dynamo_mra.mra_iteration`'s, as `dynamo_mra_project.run_mra_project`
runs it into Dynamo's layout; only what is written, and where, differs.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mrcfile  # type: ignore[import-untyped]
import numpy as np

from tomobear.backends.dynamo_search import NO_SYMMETRY, search_particles
from tomobear.dynamo_mra import mra_iteration
from tomobear.dynamo_mra_project import MraPlan, load_particle
from tomobear.models import ArtifactKind
from tomobear.mra_stop import (
    EarlyStop,
    Stop,
    Watch,
    class_shells,
    describe_shells,
    metrics_of,
    read_stops,
    round_spans,
    shells_of,
    write_stops,
)
from tomobear.particle_sources import RegistryParticles
from tomobear.particle_tables import DYNAMO_POSES, read_particle_table, write_particle_table
from tomobear.runs import (
    RunInput,
    RunRecord,
    Selection,
    canonical_json,
    clear_abandoned,
    code_record,
    completed,
    files_fingerprint,
    fingerprint,
    writing,
)

STEP_SETUP, STEP_ITERATION = "mra-setup", "mra-iteration"
BACKEND = "dynamo-port"
SETUP_VERSION = 2
"""Declared: raised by hand when a change moves what the step computes. 2 (2026-11-05):
the setup's table holds the pick position zero-based, as extraction's STAR has it,
where 1 copied the export table's position plus 0.5, and each particle's stack and
index."""
ITERATION_VERSION = BACKEND_VERSION = 1
PLAN = "plan.json"
PARTICLES = "particles.parquet"
STEP_SPLIT = "consensus-split"
"""A split of two runs' agreed class into consensus halves (docs/halves_from_runs.md),
written by scripts/consensus_halves.py: its folder holds HALVES and START."""
HALVES = "halves.parquet"
START = "start_reference.mrc"
TAG, SHIFTS, ANGLES, TILTS, TOMOGRAM, POSITION, PIXEL = (
    0, slice(3, 6), slice(6, 9), slice(13, 15), 19, slice(23, 26), 35)
"""The columns of the plan's starting table (a Dynamo table) the setup names."""
POSITION_OFFSET = 0.5
"""What the export adds to a pick's position in columns 24-26 of its table."""


class Refused(ValueError):
    """A run not written where it was asked to be: that folder holds another plan's
    nodes, or files of another kind."""


def node_folder(run: Path, number: int) -> Path:
    """The setup for 0, iteration `number` otherwise."""

    return run / ("setup" if number == 0 else f"ite_{number:04d}")


def _export(plan: MraPlan) -> Path:
    """The export folder of a plan whose particles are files in it."""

    if not isinstance(plan.particles, Path):
        raise TypeError("a plan from a registry has no export folder")
    return plan.particles.parent


def _particles_input(plan: MraPlan) -> tuple[list[RunInput], str]:
    """The setup's inputs that hold the particles, and the fingerprint the iterations
    know the particles by: the export, or each particle stack of the registry."""

    if isinstance(plan.particles, RegistryParticles):
        return plan.particles.inputs(), plan.particles.fingerprint()
    export = _export(plan)
    known = export_fingerprint(export, plan.particles)
    return [RunInput(slot="export", path=str(export), fingerprint=known)], known


def export_fingerprint(export: Path, particles: Path) -> str:
    """What an export says it is: its table and its manifest, or as much of them as it
    has; with neither, as a Dynamo project's particles folder may sit, the names and
    sizes of its particle files."""

    files = [path for path in (export / "initial.tbl", export / "export_manifest.json")
             if path.exists()]
    if files:
        return files_fingerprint(files)
    listing = sorted((path.name, path.stat().st_size) for path in particles.glob("particle_*"))
    if not listing:
        raise ValueError(f"{export}: no initial.tbl, export_manifest.json or particle files "
                         "to know the export by")
    return hashlib.sha256(canonical_json(listing).encode()).hexdigest()


def _setup_identity(plan: MraPlan) -> tuple[dict[str, Any], list[RunInput]]:
    """The setup node's content parameters and inputs.

    A plan the pipeline's setup made is its variables and the files it read; one read
    from a Dynamo project is that project's starting state (seeds, mask, starting
    tables), which Dynamo's setup made from variables the plan does not hold.
    """

    inputs, _ = _particles_input(plan)
    if plan.setup is not None:
        files = plan.setup["files"]
        for slot in ("reference_file", "mask_file", "classification_mask_file"):
            if files.get(slot):
                inputs.append(RunInput(slot=slot, path=files[slot],
                                       fingerprint=files_fingerprint([Path(files[slot])])))
        return dict(plan.setup["variables"]), inputs
    project = plan.source
    state = sorted((project / "settings").glob("template_initial_ref_*.em"))
    state += [project / "settings" / "mask.em"]
    if plan.classification_mask is not None:
        # Only then: the runs of projects classified under their alignment mask keep
        # their fingerprints.
        state += [project / "settings" / "mask_classification.em"]
    state += sorted((project / "results" / "ite_0001" / "starting_values")
                    .glob("starting_table_ref_*_ite_0001.tbl"))
    inputs.append(RunInput(slot="dynamo_project", path=str(project),
                           fingerprint=files_fingerprint(state)))
    return {"from": "the starting state of a Dynamo project"}, inputs


def _iteration_content(plan: MraPlan, number: int) -> dict[str, Any]:
    search = asdict(plan.settings[number - 1])
    # Named only when on, as no search before 2026-11-07 had it: their records keep
    # their fingerprints.
    if not search["antialias"]:
        del search["antialias"]
    content = {"iteration": number, "search": search, "mra": plan.mra[number - 1], "fmin": 1}
    # Likewise only in a plan that symmetrizes (2026-12-16): the iteration's symmetry,
    # and in every iteration of it, that the node keeps its classes' Fourier coverages,
    # which a symmetrized iteration after it reads.
    if plan.symmetry is not None:
        if plan.symmetry_at(number) != NO_SYMMETRY:
            content["symmetry"] = plan.symmetry_at(number)
        content["fourier_masks"] = True
    return content


def _identity(
    plan: MraPlan, run: Path, number: int, previous: RunRecord | None,
    previous_number: int | None = None,
) -> tuple[str, int, dict[str, Any], list[RunInput], str | None]:
    """Step, its version, content parameters, inputs and selection of node `number`: the
    setup of part of an earlier run's set (a consensus half) names that selection.
    `previous` is the node it starts from, `previous_number` that node's number: the one
    before it unless early stop ended a round."""

    if number == 0:
        content, inputs = _setup_identity(plan)
        chosen = (plan.particles.selection.name
                  if isinstance(plan.particles, RegistryParticles)
                  and plan.particles.selection is not None else None)
        return STEP_SETUP, SETUP_VERSION, content, inputs, chosen
    assert previous is not None
    _, particles = _particles_input(plan)
    before = number - 1 if previous_number is None else previous_number
    inputs = [
        RunInput(slot="previous", path=node_folder(run, before).name,
                 fingerprint=previous.fingerprint),
        RunInput(slot="particles", path=str(plan.particles), fingerprint=particles),
    ]
    return STEP_ITERATION, ITERATION_VERSION, _iteration_content(plan, number), inputs, None


def plan_record(plan: MraPlan, early_stop: EarlyStop | None = None) -> dict[str, Any]:
    """plan.json: what the run was asked for, for people and tools to read. Early stop is
    named only when on, as no run before 2026-12-08 had it."""

    if isinstance(plan.particles, RegistryParticles):
        particles: Any = {"project": str(plan.particles.project), "label": plan.particles.label,
                          "series": list(plan.particles.series),
                          "decoy_label": plan.particles.decoy_label}
        if plan.particles.selection is not None:
            particles["selection"] = {"name": plan.particles.selection.name,
                                      "run": str(plan.particles.selection.run)}
    else:
        particles = str(plan.particles)
    record = {
        "made_by": "tomobear.mra_runs", "source": str(plan.source),
        "particles": particles, "setup": plan.setup,
        "channels": sorted(plan.references), "reference_notes": plan.reference_notes,
        "iterations": [_iteration_content(plan, number)
                       for number in range(1, len(plan.settings) + 1)],
    }
    if early_stop is not None:
        record["early_stop"] = early_stop.record()
    return record


def _write_plan(path: Path, plan: MraPlan, early_stop: EarlyStop | None = None) -> None:
    """plan.json, unless the one there asks for the same and more: a run carried on with
    fewer iterations than it was once asked for keeps the longer request."""

    record = json.loads(canonical_json(plan_record(plan, early_stop)))
    if path.exists():
        before = json.loads(path.read_text())
        asked = record["iterations"]
        if ({key: value for key, value in before.items() if key != "iterations"}
                == {key: value for key, value in record.items() if key != "iterations"}
                and before.get("iterations", [])[:len(asked)] == asked):
            return
    _write_json(path, record)


def _rounds(plan: MraPlan) -> list[range]:
    """Each round's iteration numbers, from the setup's record of its rounds."""

    if _half_of_split(plan):
        raise Refused("early stop is not for a consensus half: the two halves of a split are "
                      "compared as refined alike, and each could stop at another iteration; "
                      "a half computes every iteration of its plan")
    rounds = ((plan.setup or {}).get("derived") or {}).get("rounds")
    if not rounds:
        raise Refused("early stop needs the rounds of a plan the pipeline's setup made; a "
                      "plan read from a Dynamo project has none")
    return round_spans(rounds, len(plan.settings))


def _half_of_split(plan: MraPlan) -> bool:
    """Whether `plan` is a consensus half's: its particles are a half of a split
    (scripts/consensus_halves.py), not the classes of an earlier run's iteration."""

    selection = (plan.particles.selection if isinstance(plan.particles, RegistryParticles)
                 else None)
    if selection is None:
        return False
    record = completed(Path(selection.run))
    return record is not None and record.step == STEP_SPLIT


def _watch(plan: MraPlan, early_stop: EarlyStop | None) -> Watch | None:
    return Watch(_rounds(plan), early_stop) if early_stop is not None else None


def _next(run: Path, number: int, record: RunRecord, watch: Watch | None,
          recorded: Mapping[int, Stop], early_stop: EarlyStop | None) -> tuple[int, Stop | None]:
    """The iteration the run goes on with after iteration `number`, and the stop it makes
    there when the request ends the round and none is recorded yet. Refused when the
    request would take the run another way than the one it went."""

    decided = watch.after(number, shells_of(record.metrics)) if watch is not None else None
    was = recorded.get(number)
    asked = ("without early stop" if early_stop is None
             else f"with stop_patience {early_stop.patience}")
    if was is not None:
        if decided is None or decided.next != was.next:
            raise Refused(f"{run.name}: {was.describe()} (stop_patience {was.patience}); asked "
                          f"again {asked}, it would go on otherwise: give the run a new name")
        return was.next, None
    if decided is None:
        return number + 1, None
    if completed(node_folder(run, number + 1)) is not None:
        raise Refused(f"{run.name} went on from iteration {number} to {number + 1}; asked again "
                      f"{asked}, round {decided.round} would end after iteration {number}: "
                      "give the run a new name")
    return decided.next, decided


def _finished(plan: MraPlan, run: Path, early_stop: EarlyStop | None = None) -> None:
    """Refuse, before anything is written, a node there of another plan, and a run the
    request would take another way than the one it went: walks the nodes finished before,
    from the setup on, along the run's path."""

    watch, recorded = _watch(plan, early_stop), read_stops(run)
    number, previous, before = 0, None, None
    while number <= len(plan.settings):
        record = completed(node_folder(run, number))
        if record is None:
            return
        step, step_version, content, inputs, chosen = _identity(plan, run, number, previous,
                                                                before)
        if record.fingerprint != fingerprint(step, step_version, BACKEND, BACKEND_VERSION,
                                             content, inputs, chosen):
            raise Refused(f"{node_folder(run, number)} holds a node of another plan; give "
                          "the run a new name")
        following = (_next(run, number, record, watch, recorded, early_stop)[0] if number
                     else 1)
        previous, before, number = record, number, following


@dataclass(frozen=True)
class RunPath:
    """The iterations a run computed, in order, as its plan.json, its stops.json and its
    nodes say."""

    planned: int
    done: tuple[int, ...]
    stops: tuple[Stop, ...]
    """The rounds early stop ended, along the path so far."""
    finished: bool
    """Every iteration the run will compute is computed."""

    @property
    def left_out(self) -> tuple[int, ...]:
        return tuple(number for stop in self.stops for number in stop.left_out)

    @property
    def last(self) -> int | None:
        return self.done[-1] if self.done else None

    @property
    def computing(self) -> int:
        """How many iterations the run computes, as far as its stops so far say."""
        return self.planned - len(self.left_out)


def run_path(run: Path) -> RunPath:
    """Which iterations of the run in `run` are done, in the order it computed them."""

    if not (run / PLAN).is_file():
        raise ValueError(f"{run}: no such run (no {PLAN})")
    planned = len(json.loads((run / PLAN).read_text()).get("iterations") or [])
    recorded = read_stops(run)
    done: list[int] = []
    stops: list[Stop] = []
    number = 1
    while number <= planned and completed(node_folder(run, number)) is not None:
        done.append(number)
        stop = recorded.get(number)
        if stop is not None:
            stops.append(stop)
        number = stop.next if stop is not None else number + 1
    return RunPath(planned, tuple(done), tuple(stops), number > planned)


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(json.loads(canonical_json(value)), indent=1) + "\n")
    os.replace(temporary, path)


def _write_mrc(path: Path, volume: np.ndarray, spacing: float) -> None:
    with mrcfile.new(path, overwrite=True) as handle:
        handle.set_data(np.ascontiguousarray(volume, dtype=np.float32))
        handle.voxel_size = spacing


def _read_mrc(path: Path) -> np.ndarray:
    with mrcfile.open(path, permissive=True) as handle:
        return np.asarray(handle.data, dtype=np.float32).astype(float)


def _particle_columns(plan: MraPlan, tags: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    """Each particle's series, stack and index in it, pick position (zero-based, in its
    tomogram's voxels), score and decoy mark, by `tags`; and what the setup table's
    metadata says of them: the project and the decoys' kind, and each stack's path.

    From the registry's stacks; for an export, from its manifest, or without one from
    the table, whose columns 24-26 hold the position plus 0.5."""

    count = len(tags)
    if isinstance(plan.particles, RegistryParticles):
        source = plan.particles
        by_tag = {particle.tag: particle for particle in source.particles}
        found = [by_tag[int(tag)] for tag in tags]
        positions = np.array([[particle.record.x_px, particle.record.y_px, particle.record.z_px]
                              for particle in found], dtype=float).reshape(count, 3)
        columns: dict[str, Any] = {
            "tilt_series_id": [particle.series for particle in found],
            "stack_id": [particle.stack_id for particle in found],
            "stack_index": np.array([particle.index for particle in found], dtype=np.int64),
            "positions": positions,
            "score": np.array([float("nan") if particle.record.score is None
                               else particle.record.score for particle in found]),
            "decoy": np.array([particle.decoy for particle in found]),
        }
        return columns, {"project": str(source.project),
                         "decoy_kind": "; ".join(source.decoy_kinds) or None,
                         "stacks": {stack_id: str(stack.path)
                                    for stack_id, stack in source.stacks.items()}}
    path = _export(plan) / "export_manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    entries = {int(entry["tag"]): entry for entry in manifest.get("particles", [])}
    rows = {int(row[TAG]): row for row in plan.table}
    picks: list[list[float]] = []
    for tag in tags:
        record = entries.get(int(tag), {}).get("native_record") or {}
        try:
            picks.append([float(record[name]) for name in ("x_px", "y_px", "z_px")])
        except (KeyError, TypeError, ValueError):
            picks.append([float(value) - POSITION_OFFSET
                          for value in rows[int(tag)][POSITION]])

    def score(tag: int) -> float:
        value = (entries.get(tag, {}).get("native_record") or {}).get("score")
        return float(value) if value is not None else float("nan")

    columns = {
        "tilt_series_id": [str(entries.get(int(tag), {}).get("run", "")) for tag in tags],
        "stack_id": [str(entries.get(int(tag), {}).get("source_stack_id") or "")
                     for tag in tags],
        "stack_index": np.array([int(entries.get(int(tag), {}).get("source_index_zero_based",
                                                                   -1)) for tag in tags],
                                dtype=np.int64),
        "positions": np.array(picks, dtype=float).reshape(count, 3),
        "score": np.array([score(int(tag)) for tag in tags]),
        "decoy": np.array([entries.get(int(tag), {}).get("decoy") is True for tag in tags]),
    }
    stacks = {str(entry["source_stack_id"]): str(entry["source_stack"])
              for entry in entries.values()
              if entry.get("source_stack_id") and entry.get("source_stack")}
    return columns, {"project": manifest.get("source_project"),
                     "decoy_kind": manifest.get("decoy_kind"), "stacks": stacks}


def pixel_size(plan: MraPlan) -> float | None:
    """The table's column 36, else the export manifest's, else unknown: a Dynamo table
    may stop at column 35."""

    if plan.table.shape[1] > PIXEL and plan.table[0, PIXEL] > 0:
        return float(plan.table[0, PIXEL])
    if not isinstance(plan.particles, Path):
        return None
    manifest = _export(plan) / "export_manifest.json"
    value = json.loads(manifest.read_text()).get("pixel_spacing_angstrom") \
        if manifest.exists() else None
    return float(value) if value else None


def _table_metadata(plan: MraPlan, what: str) -> dict[str, Any]:
    return {"set": what, **DYNAMO_POSES, "pixel_size_angstrom": pixel_size(plan),
            "box_px": int(plan.soft_mask.shape[0]), "source": str(plan.particles)}


def _write_setup(plan: MraPlan, add: Callable[..., Path]) -> None:
    """The seeds, the mask and every particle's row at its starting pose."""

    table, spacing = plan.table, pixel_size(plan) or 0.0
    tags = table[:, TAG].astype(np.int64)
    known, about = _particle_columns(plan, tags)
    groups = ({int(tag): int(channel) for tag, channel in plan.seed_groups}
              if plan.seed_groups is not None else {})
    positions = known.pop("positions")
    columns: dict[str, Any] = {
        "particle_id": tags,
        "tilt_series_id": known["tilt_series_id"],
        "stack_id": known["stack_id"], "stack_index": known["stack_index"],
        "tomogram": table[:, TOMOGRAM].astype(np.int64),
        "position_x_px": positions[:, 0], "position_y_px": positions[:, 1],
        "position_z_px": positions[:, 2],
        "tilt_min_deg": table[:, TILTS][:, 0], "tilt_max_deg": table[:, TILTS][:, 1],
        "decoy": known["decoy"],
        "score": known["score"],
        "tdrot_deg": table[:, ANGLES][:, 0], "tilt_deg": table[:, ANGLES][:, 1],
        "narot_deg": table[:, ANGLES][:, 2],
        "shift_x_px": table[:, SHIFTS][:, 0], "shift_y_px": table[:, SHIFTS][:, 1],
        "shift_z_px": table[:, SHIFTS][:, 2],
        "seed_channel": np.array([groups.get(int(tag), 0) for tag in tags], dtype=np.int16),
    }
    write_particle_table(add(ArtifactKind.PARTICLE_TABLE, PARTICLES), columns, {
        **_table_metadata(plan, "the particles at their starting poses"), **about,
        "positions": "the pick in its tomogram's voxels, zero-based, as extraction's STAR "
                     "has it"})
    for channel, reference in sorted(plan.references.items()):
        _write_mrc(add(ArtifactKind.CLASS_REFERENCE, f"reference_{channel}.mrc"),
                   reference, spacing)
    _write_mrc(add(ArtifactKind.ALIGNMENT_MASK, "mask.mrc"), plan.soft_mask, spacing)
    if plan.classification_mask is not None:
        _write_mrc(add(ArtifactKind.CLASSIFICATION_MASK, "classification_mask.mrc"),
                   plan.classification_mask, spacing)


@dataclass(frozen=True)
class State:
    """What a node left the next one: each channel's reference and every particle's pose
    in it, in the plan's particle order."""

    references: dict[int, np.ndarray]
    poses: dict[int, tuple[np.ndarray, np.ndarray]]
    """Channel: (angles, shifts), each (particles, 3)."""
    fmasks: dict[int, np.ndarray] | None = None
    """Each reference's Fourier coverage, where the node kept it (a plan that
    symmetrizes); None: none kept, or the setup's seeds, whose coverage is full."""


def read_state(run: Path, number: int, tags: np.ndarray) -> State:
    """The state node `number` wrote, read back from its files."""

    folder = node_folder(run, number)
    columns, _ = read_particle_table(folder / PARTICLES)
    angles = np.column_stack([columns[name] for name in ("tdrot_deg", "tilt_deg", "narot_deg")])
    shifts = np.column_stack([columns[name] for name in ("shift_x_px", "shift_y_px", "shift_z_px")])
    ids = columns["particle_id"].astype(np.int64)
    if number == 0:
        channels = sorted(int(path.stem.split("_")[1]) for path in folder.glob("reference_*.mrc"))
        order = _order(ids, tags)
        references = {channel: _read_mrc(folder / f"reference_{channel}.mrc")
                      for channel in channels}
        return State(references, {channel: (angles[order], shifts[order])
                                  for channel in channels})
    surviving = sorted(int(path.stem.split("_")[1]) for path in folder.glob("average_*.mrc"))
    poses = {}
    for channel in surviving:
        rows = np.flatnonzero(columns["channel"] == channel)
        order = rows[_order(ids[rows], tags)]
        poses[channel] = (angles[order], shifts[order])
    kept = {channel: folder / f"fmask_{channel}.mrc" for channel in surviving}
    fmasks = ({channel: _read_mrc(path) for channel, path in kept.items()}
              if kept and all(path.exists() for path in kept.values()) else None)
    return State({channel: _read_mrc(folder / f"average_{channel}.mrc") for channel in surviving},
                 poses, fmasks)


def _order(ids: np.ndarray, tags: np.ndarray) -> np.ndarray:
    """The rows of `ids` in the order of `tags`, refusing a table of other particles."""

    position = {int(tag): row for row, tag in enumerate(ids)}
    if len(position) != len(ids) or sorted(position) != sorted(int(tag) for tag in tags):
        raise ValueError("a node's table holds other particles than the plan's")
    return np.array([position[int(tag)] for tag in tags])


def _write_iteration(plan: MraPlan, number: int, state: State, particles: Sequence[np.ndarray],
                     search: Callable[..., list[Any]], workers: int, add: Callable[..., Path],
                     selections: list[Selection], metrics: dict[str, float],
                     measure: bool = False) -> str:
    """One iteration from `state`; returns its line for the log. With `measure` (early
    stop on), each class's even/odd FSC too (`mra_stop.class_shells`), in the metrics."""

    tags = plan.table[:, TAG].astype(np.int64)
    tilt_ranges = [(float(row[TILTS][0]), float(row[TILTS][1])) for row in plan.table]
    searching = 0.0

    def timed_search(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal searching
        clock = time.perf_counter()
        try:
            return search(*args, **kwargs)
        finally:
            searching += time.perf_counter() - clock

    symmetry = plan.symmetry_at(number)
    if symmetry != NO_SYMMETRY and number > 1 and state.fmasks is None:
        raise Refused(f"iteration {number} symmetrizes ({symmetry}) with the Fourier coverage "
                      "of the averages before it, and the node it starts from kept none")
    clock = time.perf_counter()
    step = mra_iteration(particles, state.references, state.poses, tilt_ranges, plan.soft_mask,
                         plan.settings[number - 1], fmin=1, workers=workers, search=timed_search,
                         assembly="mra" if plan.mra[number - 1] else "project",
                         classification_mask=plan.classification_mask, symmetry=symmetry,
                         fmasks=state.fmasks)
    seconds = time.perf_counter() - clock
    rows = [(channel, step.searches[channel]) for channel in step.computed]
    columns = {
        "particle_id": np.concatenate([tags for _ in rows]),
        "channel": np.concatenate([np.full(len(tags), channel, dtype=np.int16)
                                   for channel, _ in rows]),
        **{name: np.concatenate([found.angles[:, axis] for _, found in rows])
           for axis, name in enumerate(("tdrot_deg", "tilt_deg", "narot_deg"))},
        **{name: np.concatenate([found.shifts[:, axis] for _, found in rows])
           for axis, name in enumerate(("shift_x_px", "shift_y_px", "shift_z_px"))},
        "cc": np.concatenate([found.correlations for _, found in rows]),
        "assigned": np.concatenate([step.assignment == channel for channel, _ in rows]),
    }
    if all(found.classification is not None for _, found in rows):
        # The CC each particle was classified by, Dynamo's column 11; only then, so a
        # run classified by the search's own CC keeps the table it had.
        columns["classification_cc"] = np.concatenate([found.classification
                                                       for _, found in rows])
    write_particle_table(add(ArtifactKind.PARTICLE_TABLE, PARTICLES), columns,
                         _table_metadata(plan, f"each particle's pose in each channel after "
                                               f"iteration {number}, and its class"))
    spacing = pixel_size(plan) or 0.0
    for channel in step.surviving:
        _write_mrc(add(ArtifactKind.CLASS_AVERAGE, f"average_{channel}.mrc"),
                   step.averages[channel].average, spacing)
        if plan.symmetry is not None:
            _write_mrc(add(ArtifactKind.FOURIER_MASK, f"fmask_{channel}.mrc"),
                       step.averages[channel].fmask, spacing)
        selections.append(Selection(
            name=f"class {channel}", kind="particles",
            definition={"column": "channel", "equals": channel, "where": "assigned"},
            snapshot=PARTICLES))
        metrics[f"class_{channel}_particles"] = float(np.sum(step.assignment == channel))
    metrics.update({"seconds": seconds, "search_seconds": searching})
    sizes = ", ".join(f"class {channel} {int(np.sum(step.assignment == channel)):,}"
                      for channel in step.surviving)
    line = f"{sizes}; {seconds / 60:.1f} min, {searching / 60:.1f} of it searching"
    if measure:
        clock = time.perf_counter()
        metrics.update(metrics_of(class_shells(particles, step, tilt_ranges, plan.soft_mask,
                                               pixel_size(plan), workers=workers)))
        metrics["fsc_seconds"] = time.perf_counter() - clock
        line += f"; {describe_shells(metrics) or 'no class with two members to measure'}"
    return line


def run_plan(
    plan: MraPlan,
    run: Path,
    *,
    search: Callable[..., list[Any]] = search_particles,
    execution: Mapping[str, Any] | None = None,
    workers: int = 1,
    log_path: str | None = None,
    log: Callable[[str], None] = print,
    early_stop: EarlyStop | None = None,
) -> None:
    """Every node of the plan not done before, into `run`, in order.

    `search` is the kernel, as `dynamo_mra.mra_iteration` takes it; `execution` the
    execution parameters each record keeps (device, dtype, GPUs, ...), which never
    change a fingerprint. With `early_stop`, each iteration measures its classes and a
    round whose classes stop changing ends early (`mra_stop`); without it, every
    iteration of the plan is computed, as before.
    """

    run = run.resolve()
    if run.is_dir() and not (run / PLAN).is_file() and any(run.iterdir()):
        raise Refused(f"{run} holds files but no {PLAN}, so it is not a run of this layout "
                      "(a Dynamo project, or a run of the port in Dynamo's layout); give the "
                      "run a new name")
    execution = dict(execution or {})
    commit = code_record().get("commit")
    tags = plan.table[:, TAG].astype(np.int64)
    planned = len(plan.settings)
    particles: list[np.ndarray] | None = None
    previous: RunRecord | None = None
    before: int | None = None
    computed = 0
    try:
        _finished(plan, run, early_stop)
        # Only once the request is known to fit the run: a refusal leaves no folder.
        run.mkdir(parents=True, exist_ok=True)
        _write_plan(run / PLAN, plan, early_stop)
        watch, recorded = _watch(plan, early_stop), read_stops(run)
        number = 0
        while number <= planned:
            folder = node_folder(run, number)
            step, step_version, content, inputs, chosen = _identity(plan, run, number, previous,
                                                                    before)
            expected = fingerprint(step, step_version, BACKEND, BACKEND_VERSION, content, inputs,
                                   chosen)
            record = completed(folder)
            if record is not None:
                if record.fingerprint != expected:
                    raise Refused(f"{folder} holds a node of another plan; give the run a "
                                  "new name")
                if record.code.get("commit") != commit:
                    log(f"{folder.name}: done before under commit "
                        f"{record.code.get('commit', '?')}, carrying on under {commit or '?'}")
            else:
                for moved in clear_abandoned(folder):
                    log(f"{folder.name}: what a stopped attempt left is now {moved}")
                state = read_state(run, before, tags) if before is not None else None
                if number and particles is None:
                    particles = [load_particle(plan.particles, int(tag)) for tag in tags]
                with writing(folder, step=step, step_version=step_version, backend=BACKEND,
                             backend_version=BACKEND_VERSION, content_params=content,
                             inputs=inputs, execution_params=execution, selection=chosen,
                             log_path=log_path) as attempt:
                    if number == 0:
                        _write_setup(plan, attempt.add)
                        line = (f"{len(tags):,} particles, channels {sorted(plan.references)}, "
                                f"{planned} iterations planned")
                    else:
                        assert state is not None and particles is not None
                        line = _write_iteration(plan, number, state, particles, search,
                                                workers, attempt.add, attempt.selections,
                                                attempt.metrics, measure=watch is not None)
                log(f"{folder.name}: {line}")
                record = completed(folder)
                assert record is not None
                computed += 1
            following = 1
            if number:
                following, stop = _next(run, number, record, watch, recorded, early_stop)
                if stop is not None:
                    recorded = {**recorded, number: stop}
                    write_stops(run, recorded)
                    log(f"{run.name}: {stop.describe()}")
            previous, before, number = record, number, following
        if not computed:
            left = run_path(run).left_out
            log(f"{run.name}: all {planned - len(left)} iterations finished before"
                + (f" ({len(left)} left out by early stop)" if left else "")
                + "; nothing to compute")
    finally:
        close = getattr(search, "close", None)
        if callable(close):
            close()


__all__ = ["Refused", "RunPath", "State", "export_fingerprint", "node_folder", "plan_record",
           "read_state", "run_path", "run_plan"]
