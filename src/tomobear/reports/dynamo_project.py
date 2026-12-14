"""Read a Dynamo project's multireference classification into a `ClassificationRun`.

What Dynamo 1.1.511's CPU project path leaves for every finished iteration N
(read from MRA projects run on the Mac on 2026-10-16):

- `results/ite_000N/currently_surviving_references_ite_000N.txt`: the channels
  that searched in iteration N.
- `results/ite_000N/averages/refined_table_ref_00K_ite_000N.tbl`: channel K's
  pose and CC (column 10) for every particle of its table.
- `results/ite_000N/averages/average_ref_00K_ite_000N.em`: channel K's class
  average, for every channel that kept particles.
- `cards/ite_000N/card_ite_ite_000N.card`: the iteration's parameters, and its
  times once it has finished.

With `mra = 1` the MRA plugin rewrites the tables of the channels that kept
particles: column 34 is each particle's class, column 3 marks the class's own
members. A channel left with no particle is dropped for good. Its table is not
rewritten and still claims every particle (column 34 its own number, column 3
all ones), and the next iteration's list of channels leaves it out. So classes
are read from a channel the next iteration still lists. An iteration counts as
finished once the project's log.txt says `iteration N ok`, which Dynamo prints
after the MRA plugin; the next iteration's list is written before that and holds
every channel until the plugin settles it. A project still running is read up to
its last finished iteration.

The parameters of every round are in `settings/virtual_project.mat`; without
scipy the first iteration's card stands in for round 1. Paths in them are
relative to the folder the project was made in, which holds the project folder.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from functools import cache, partial
from pathlib import Path
from typing import Any

import mrcfile  # type: ignore[import-untyped]
import numpy as np

from cryoet_pipeline.artifacts import ArtifactRegistry
from cryoet_pipeline.backends.dynamo_search import average_class, resample
from cryoet_pipeline.reports.classification import (
    DEFAULT_DECOY_KIND,
    ClassificationRun,
    ClassResult,
    IterationResult,
    Parameter,
    ParticleLocations,
    Pose,
    PoseTable,
    Volume,
    template_in_box,
)
from cryoet_pipeline.reports.collect import load_tomogram_info

TAG = 0
AVERAGED = 2
SHIFTS = slice(3, 6)
ANGLES = slice(6, 9)
CC = 9
FTYPE = 12
TILT_RANGE = slice(13, 15)
TOMOGRAM = 19
CLASS = 33

ROUNDS = range(1, 9)

AREA_SEARCH_MODES = {
    0: "unlimited",
    1: "from the box centre",
    2: "from the previous pose",
    3: "from the round's first pose",
    4: "from the project's first pose",
}
THRESHOLD_MODES = {
    0: "none",
    1: "absolute CC",
    2: "times the mean CC",
    3: "mean CC plus σ times the value",
    4: "the best N particles",
    5: "the best fraction",
}
SEED_KINDS = {
    "subset": "average of {} random particles at their starting poses",
    "blob": "average of {} random particles at random orientations",
    "noise": "white noise",
    "map": "the map {}",
}
DYNAMO_TIME = "%d-%b-%Y %H:%M:%S"


def read_em(path: Path) -> np.ndarray:
    """An EM-format map, Dynamo's own, as a (z, y, x) float32 array."""

    raw = path.read_bytes()
    if len(raw) < 512:
        raise ValueError(f"{path}: shorter than an EM header")
    machine, code = raw[0], raw[3]
    if machine == 6:
        order = "<"
    elif machine in (3, 5):
        order = ">"
    else:
        raise ValueError(f"{path}: unknown EM machine code {machine}")
    types = {1: "i1", 2: "i2", 4: "i4", 5: "f4", 9: "f8"}
    if code not in types:
        raise ValueError(f"{path}: EM data type {code} is not read here")
    nx, ny, nz = (int(value) for value in np.frombuffer(raw[4:16], dtype=f"{order}i4"))
    dtype = np.dtype(order + types[code])
    count = nx * ny * nz
    if len(raw) < 512 + count * dtype.itemsize:
        raise ValueError(f"{path}: holds less data than its header says")
    data = np.frombuffer(raw, dtype=dtype, count=count, offset=512)
    return data.reshape(nz, ny, nx).astype(np.float32)


def write_em(path: Path, volume: np.ndarray) -> None:
    """A (z, y, x) map as Dynamo writes EM: PC byte order, float32, x fastest."""

    data = np.ascontiguousarray(volume, dtype="<f4")
    if data.ndim != 3:
        raise ValueError(f"{path}: an EM map is a volume, got shape {data.shape}")
    nz, ny, nx = data.shape
    header = bytearray(512)
    header[0], header[3] = 6, 5
    header[4:16] = np.array([nx, ny, nz], dtype="<i4").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(header) + data.tobytes())


def read_map(path: Path) -> np.ndarray:
    """An EM or MRC map as (z, y, x) float32."""

    if path.suffix.lower() == ".em":
        return read_em(path)
    with mrcfile.open(path, permissive=True) as handle:
        return np.asarray(handle.data, dtype=np.float32)


def read_table(path: Path) -> np.ndarray:
    """A Dynamo table. MATLAB writes a complex entry as `0+1.2074e-06i`; its real part is kept."""

    rows = [[_number(token) for token in line.split()]
            for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path}: an empty table")
    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise ValueError(f"{path}: rows of {sorted(widths)} columns")
    return np.array(rows, dtype=float)


def _number(token: str) -> float:
    try:
        return float(token)
    except ValueError:
        if token.endswith("i"):
            return complex(token[:-1] + "j").real
        raise


def read_card(path: Path) -> dict[str, str]:
    """A Dynamo card: `name=value;` lines."""

    values = {}
    for line in path.read_text().splitlines():
        name, sign, value = line.strip().partition("=")
        if sign:
            values[name.strip()] = value.strip().rstrip(";").strip()
    return values


def _channel_list(path: Path) -> list[int] | None:
    if not path.exists():
        return None
    return [int(token) for token in path.read_text().split()]


def _read_vpr(path: Path, problems: list[str]) -> dict[str, Any]:
    if not path.exists():
        problems.append(f"{path} is missing; parameters come from the first iteration's card")
        return {}
    try:
        from scipy.io import loadmat  # type: ignore[import-untyped]

        card = loadmat(path, squeeze_me=True, struct_as_record=False)["card"]
        return {name: getattr(card, name) for name in card._fieldnames}
    except Exception as error:  # noqa: BLE001 - the card still gives round 1
        problems.append(f"{path.name} could not be read ({type(error).__name__}: {error}); "
                        "parameters come from the first iteration's card")
        return {}


def read_dynamo_classification(
    project: Path,
    *,
    manifest: Path | None = None,
    pixel_size_angstrom: float | None = None,
    initial_average: Path | None = None,
    compute_initial_average: bool = True,
    template: Path | None = None,
    workers: int = 1,
) -> ClassificationRun:
    """Everything the classification report shows about one Dynamo project folder.

    `manifest` is an export manifest of `scripts/export_dynamo.py` (pixel size,
    tilt-series and picking score of every tag); by default the one beside the
    project, if any. `initial_average` is a map to show as the average of all
    particles at their starting poses; without one it is computed when its page
    is drawn, as Dynamo's console `dynamo_average` would (fcompensate, fmin 1,
    normalised under the alignment mask), through the pipeline's port of it, its
    per-particle work on `workers` threads (the map does not depend on them).
    `template` is the map the picks were matched with (MRC or EM), drawn in the
    corner of the pages of particles and maps; one that cannot be read is listed
    with the other problems, and the pages go without it.
    """

    project = project.resolve()
    base = project.parent
    if not project.is_dir():
        raise ValueError(f"{project}: no such folder")
    if not (project / "results").is_dir():
        raise ValueError(f"{project} is not a Dynamo project with results: no results/ folder")
    problems: list[str] = []
    vpr = _read_vpr(project / "settings" / "virtual_project.mat", problems)
    card_path = project / "cards" / "ite_0001" / "card_ite_ite_0001.card"
    card = read_card(card_path) if card_path.exists() else {}

    def setting(name: str, round_: int = 1) -> Any:
        if vpr:
            return vpr.get(f"{name}_r{round_}", vpr.get(name))
        return card.get(name) if round_ == 1 else None

    starting = _starting_table(project, problems)
    tags = np.sort(starting[:, TAG].astype(int))
    nref = int(_as_float(setting("nref")) or len(_channels_in(project / "settings")))
    mra = bool(_as_float(setting("mra")))

    folder = vpr.get("folder_data") or card.get("folder_data") or "particles"
    particles = base / str(folder)
    extension = str(vpr.get("feature_extension_data") or card.get("feature_extension_data") or "")
    if not particles.is_dir():
        problems.append(f"particle folder {particles} is missing: no galleries and no "
                        "computed initial average")

    manifest_path = manifest or (base / "export_manifest.json")
    series: dict[int, str] = {}
    scores: dict[int, float] = {}
    decoys: frozenset[int] = frozenset()
    decoy_variant = None
    decoy_kind = DEFAULT_DECOY_KIND
    manifest_spacing = None
    manifest_wedges: dict[str, Any] = {}
    if manifest_path.exists():
        (series, scores, manifest_spacing, manifest_wedges, decoys,
         decoy_variant, decoy_kind) = _read_manifest(manifest_path)
    elif manifest is not None:
        problems.append(f"manifest {manifest} is missing")
    apix_setting = _as_float(vpr.get("apix") or card.get("apix"))
    if pixel_size_angstrom:
        spacing, spacing_source = float(pixel_size_angstrom), "given to the report"
    elif manifest_spacing:
        spacing, spacing_source = manifest_spacing, manifest_path.name
    elif apix_setting and apix_setting != 1:
        spacing, spacing_source = apix_setting, "the project's apix"
    else:
        spacing, spacing_source = None, ""

    references = {}
    for channel in range(1, nref + 1):
        path = project / "settings" / f"template_initial_ref_{channel:03d}.em"
        if not path.exists():
            path = (project / "results" / "ite_0001" / "starting_values"
                    / f"starting_reference_ref_{channel:03d}_ite_0001.em")
        if path.exists():
            references[channel] = Volume(_relative(path, base), partial(read_em, path))
        else:
            problems.append(f"channel {channel}: no starting reference found")
    seeds_folder = base / str(vpr.get("file_template_initial") or card.get("file_template_initial")
                              or "")
    if seeds_folder.is_file():
        # A project of one channel names its seed file rather than the seeds' folder.
        seeds_folder = seeds_folder.parent
    notes = _seed_notes(seeds_folder / "seed_kinds.txt")

    iterations, refined = _iterations(project, tags, mra, problems)
    box = int(_as_float(vpr.get("feature_data_sidelength") or card.get("feature_data_sidelength"))
              or 0)
    if not box and references:
        box = next(iter(references.values())).load().shape[0]
    iterations = [
        replace(iteration, summary=_iteration_summary(_iteration_card(project, iteration.number),
                                                      box, spacing))
        for iteration in iterations
    ]

    rows: dict[Pose, dict[int, np.ndarray]] = {}

    def pose_row(tag: int, pose: Pose) -> np.ndarray:
        if pose not in rows:
            table = starting if pose is None else refined[pose]
            rows[pose] = {int(row[TAG]): row for row in table}
        return rows[pose][tag]

    def aligned(tag: int, pose: Pose) -> np.ndarray:
        row = pose_row(tag, pose)
        return aligned_volume(read_map(_particle_path(particles, tag, extension)),
                              row[ANGLES], row[SHIFTS])

    def poses(pose: Pose) -> PoseTable:
        table = starting if pose is None else refined[pose]
        rows = table[np.argsort(table[:, TAG], kind="stable")]
        return PoseTable(rows[:, TAG].astype(int), rows[:, ANGLES].astype(float),
                         rows[:, SHIFTS].astype(float),
                         np.full(len(rows), np.nan) if pose is None else rows[:, CC].astype(float))

    template_volume, template_note = (_template(template, box, spacing, problems)
                                      if template is not None else (None, None))

    mask_path = project / "settings" / "mask.em"
    locations = (_particle_locations(manifest_path, mask_path, spacing, box, problems)
                 if manifest_path.exists() else None)
    if initial_average is not None:
        average: Volume | None = Volume(str(initial_average), partial(read_map, initial_average))
    elif compute_initial_average and particles.is_dir() and mask_path.exists():
        average = Volume(
            "computed for this report",
            _cached(partial(_initial_average, starting, particles, extension, mask_path,
                            workers=workers)),
        )
    else:
        average = None

    parameters = _parameters(
        setting=setting, vpr=vpr, card=card, project=project, base=base, tags=tags,
        starting=starting, box=box, spacing=spacing, spacing_source=spacing_source,
        series=series, wedges=manifest_wedges, nref=nref, mra=mra, notes=notes,
        references=references, particles=particles, iterations=iterations,
        decoys=decoys, decoy_variant=decoy_variant, decoy_kind=decoy_kind,
        template=template_note,
    )
    planned = sum(int(_as_float(vpr.get(f"ite_r{r}")) or 0) for r in ROUNDS) if vpr else None
    return ClassificationRun(
        name=project.name,
        source=project,
        software="Dynamo MRA project" if mra else "Dynamo project",
        box_px=box,
        pixel_size_angstrom=spacing,
        tags=tags,
        references=references,
        reference_notes=notes,
        parameters=parameters,
        iterations=iterations,
        aligned_particle=aligned,
        initial_average=average,
        planned_iterations=planned or None,
        series=series,
        scores=scores,
        score_label="picking score (LCCmax, from the export manifest)",
        decoys=decoys & frozenset(int(tag) for tag in tags),
        decoy_kind=decoy_kind,
        template=template_volume,
        problems=problems,
        locations=locations,
        poses=poses,
        mask=Volume(_relative(mask_path, base), partial(read_em, mask_path))
        if mask_path.exists() else None,
        identity=manifest_identity(manifest_path) if manifest_path.exists() else {},
    )


def manifest_identity(path: Path) -> dict[int, tuple[str, str, int]]:
    """Each tag's tilt-series, particle stack and index in it, from an export manifest."""

    return {int(entry["tag"]): (str(entry.get("run")), str(entry.get("source_stack_id")),
                                int(entry.get("source_index_zero_based", -1)))
            for entry in json.loads(path.read_text()).get("particles", [])}


def aligned_volume(particle: np.ndarray, angles: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """`particle` turned and shifted from its pose into the references' frame, as
    (z, y, x), NaN where no voxel of it reaches: as dynamo_average turns a particle,
    with the MEX's coordinates (docs/dynamo_search.md)."""

    volume, valid = resample(  # type: ignore[no-untyped-call]
        particle, -np.asarray(angles)[::-1], -np.asarray(shifts),
        coordinates_in_double=True,
    )
    result = np.asarray(volume, dtype=np.float32)
    result[~np.asarray(valid, dtype=bool)] = np.nan
    return result


def average_at_poses(particles: Iterable[np.ndarray], angles: np.ndarray, shifts: np.ndarray,
                     tilt_ranges: Sequence[tuple[float, float]], mask: np.ndarray, *,
                     workers: int = 1) -> np.ndarray:
    """`particles` averaged at their poses, as Dynamo's console `dynamo_average` would
    (fcompensate, fmin 1, normalised under `mask`), through the pipeline's port of it;
    `workers` threads, the map not depending on them (`average_class`)."""

    result = average_class(particles, angles, shifts, list(tilt_ranges), mask, fmin=1,
                           workers=workers)
    return np.asarray(result.average, dtype=np.float32)


def _iterations(
    project: Path, tags: np.ndarray, mra: bool, problems: list[str]
) -> tuple[list[IterationResult], dict[tuple[int, int], np.ndarray]]:
    results = project / "results"
    iterations: list[IterationResult] = []
    refined: dict[tuple[int, int], np.ndarray] = {}
    finished = _finished_iterations(project)
    number = 1
    while True:
        here = results / f"ite_{number:04d}"
        searched = _channel_list(here / f"currently_surviving_references_ite_{number:04d}.txt")
        if searched is None:
            break
        following = results / f"ite_{number + 1:04d}"
        kept = _channel_list(following / f"currently_surviving_references_ite_{number + 1:04d}.txt")
        averages = here / "averages"
        if finished is not None and number not in finished:
            if averages.exists():
                problems.append(f"iteration {number} has not finished (the project's log.txt has "
                                "no 'iteration ok' for it yet); the report stops before it")
            break
        if kept is None:
            if averages.exists():
                problems.append(f"iteration {number} has not finished (iteration {number + 1} "
                                "has no list of channels yet); the report stops before it")
            break
        tables = {}
        for channel in searched:
            path = averages / f"refined_table_ref_{channel:03d}_ite_{number:04d}.tbl"
            if path.exists():
                tables[channel] = read_table(path)
        missing = [channel for channel in searched if channel not in tables]
        if missing:
            problems.append(f"iteration {number}: no refined table for channel(s) {missing}; the "
                            "report stops before it")
            break
        if mra:
            members = _mra_members(tables, kept, number, problems)
        else:
            members = {channel: np.sort(table[table[:, AVERAGED] == 1, TAG].astype(int))
                       for channel, table in tables.items()}
            members = {channel: tags_ for channel, tags_ in members.items() if len(tags_)}
        classes = {}
        for channel, chosen in members.items():
            table = tables[channel]
            index = {int(tag): i for i, tag in enumerate(table[:, TAG].astype(int))}
            correlations = np.array([table[index[int(tag)], CC] for tag in chosen])
            path = averages / f"average_ref_{channel:03d}_ite_{number:04d}.em"
            classes[channel] = ClassResult(
                channel,
                chosen,
                Volume(_relative(path, project.parent), partial(read_em, path))
                if path.exists() else None,
                float(np.median(correlations)) if correlations.size else None,
            )
            if not path.exists():
                problems.append(f"iteration {number}: channel {channel} kept particles but wrote "
                                "no average")
        unclaimed = len(set(tags.tolist()) - {int(tag) for chosen in members.values()
                                              for tag in chosen})
        if unclaimed:
            problems.append(f"iteration {number}: {unclaimed} particles of the starting table are "
                            "in no class")
        card = _iteration_card(project, number)
        iterations.append(IterationResult(
            number,
            tuple(searched),
            classes,
            card.get("time_start_computation"),
            card.get("time_end_iteration"),
        ))
        for channel, table in tables.items():
            refined[(number, channel)] = table
        number += 1
    return iterations, refined


def _finished_iterations(project: Path) -> set[int] | None:
    """The iterations the project's log.txt says are done, or None without a log.

    Dynamo prints `iteration N ok` after the MRA plugin has rewritten the tables
    and averages and settled the next iteration's channels. The next iteration's
    list of channels alone is not enough: it is written earlier, while the plugin
    still works, and holds every channel until then.
    """

    log = project / "log.txt"
    if not log.exists():
        return None
    return {int(found) for found in re.findall(r"^iteration (\d+) ok", log.read_text(),
                                                 flags=re.MULTILINE)}


def _iteration_card(project: Path, number: int) -> dict[str, str]:
    path = project / "cards" / f"ite_{number:04d}" / f"card_ite_ite_{number:04d}.card"
    return read_card(path) if path.exists() else {}


def _mra_members(tables: Mapping[int, np.ndarray], kept: list[int], number: int,
                 problems: list[str]) -> dict[int, np.ndarray]:
    """Each kept channel's members, read from column 34 of a kept channel's table."""

    live = [channel for channel in kept if channel in tables]
    if not live:
        problems.append(f"iteration {number}: none of the channels kept for iteration "
                        f"{number + 1} searched in it")
        return {}
    first = tables[live[0]]
    tags = first[:, TAG].astype(int)
    classes = np.rint(first[:, CLASS]).astype(int)
    for channel in live[1:]:
        other = tables[channel]
        same = np.array_equal(other[:, TAG].astype(int), tags) and np.array_equal(
            np.rint(other[:, CLASS]).astype(int), classes)
        if not same:
            problems.append(f"iteration {number}: channels {live[0]} and {channel} disagree on "
                            f"the classes (column 34); the report reads channel {live[0]}'s")
    stray = sorted(set(classes.tolist()) - set(live))
    if stray:
        problems.append(f"iteration {number}: column 34 puts particles in channel(s) {stray}, "
                        f"which iteration {number + 1} does not list")
    members = {}
    for channel in live:
        chosen = np.sort(tags[classes == channel])
        if not len(chosen):
            problems.append(f"iteration {number}: channel {channel} goes on to iteration "
                            f"{number + 1} but column 34 gives it no particle")
            continue
        table = tables[channel]
        index = {int(tag): i for i, tag in enumerate(table[:, TAG].astype(int))}
        unmarked = sum(1 for tag in chosen if int(tag) not in index
                       or table[index[int(tag)], AVERAGED] != 1)
        if unmarked:
            problems.append(f"iteration {number}: {unmarked} of channel {channel}'s particles are "
                            "not marked as averaged in its table (column 3)")
        members[channel] = chosen
    return members


def _starting_table(project: Path, problems: list[str]) -> np.ndarray:
    folder = project / "results" / "ite_0001" / "starting_values"
    paths = sorted(folder.glob("starting_table_ref_*_ite_0001.tbl"))
    if not paths:
        paths = sorted((project / "settings").glob("table_initial_ref_*.tbl"))
    if not paths:
        raise ValueError(f"{project}: no starting table (results/ite_0001/starting_values or "
                         "settings/table_initial_ref_*.tbl)")
    first = read_table(paths[0])
    for path in paths[1:]:
        # Every channel's copy carries its own number in column 34; compare the rest.
        if not np.array_equal(_without_class(read_table(path)), _without_class(first)):
            problems.append(f"the channels start from different tables; the starting gallery and "
                            f"average use {paths[0].name}")
            break
    return first


def _without_class(table: np.ndarray) -> np.ndarray:
    return np.delete(table, CLASS, axis=1) if table.shape[1] > CLASS else table


def _channels_in(settings: Path) -> list[Path]:
    return sorted(settings.glob("template_initial_ref_*.em"))


def _particle_path(folder: Path, tag: int, extension: str) -> Path:
    names = [f"particle_{tag:05d}.{extension}"] if extension else []
    names += [f"particle_{tag:05d}.em", f"particle_{tag:05d}.mrc"]
    for name in names:
        path = folder / name
        if path.exists():
            return path
    raise FileNotFoundError(f"no file for particle {tag} in {folder}")


def _initial_average(starting: np.ndarray, particles: Path, extension: str,
                     mask_path: Path, *, workers: int = 1) -> np.ndarray:
    if not np.all(starting[:, FTYPE] == 1):
        raise ValueError("only single-axis wedges (ftype 1) are averaged here")
    rows = starting[np.argsort(starting[:, TAG])]
    return average_at_poses(
        (read_map(_particle_path(particles, int(tag), extension)) for tag in rows[:, TAG]),
        rows[:, ANGLES], rows[:, SHIFTS], [tuple(pair) for pair in rows[:, TILT_RANGE]],
        read_em(mask_path), workers=workers,
    )


def _template(path: Path, box: int, spacing: float | None,
              problems: list[str]) -> tuple[Volume | None, str | None]:
    """The template on the particles' grid, and a line for the parameters saying how."""

    try:
        if path.suffix.lower() == ".em":
            data, voxel = read_em(path), 0.0
        else:
            with mrcfile.open(path, permissive=True) as handle:
                data = np.asarray(handle.data, dtype=np.float32)
                voxel = float(handle.voxel_size.x)
        if data.ndim != 3:
            raise ValueError(f"not a volume: shape {data.shape}")
        if not box:
            raise ValueError("the particles' box is not known")
        scale = voxel / spacing if voxel > 0 and spacing else 1.0
        fitted = template_in_box(data, box=box, scale=scale)
    except (OSError, ValueError) as error:
        problems.append(f"template {path}: {error}")
        return None, None
    note = f"{path} · {'x'.join(str(size) for size in data.shape)} px"
    if voxel > 0:
        note += f" at {voxel:.3f} Å"
    if abs(scale - 1.0) > 0.01:
        note += f", resampled to the particles' {spacing:.3f} Å"
    elif voxel <= 0 or not spacing:
        note += ", pixel size not compared with the particles'"
    note += f" · drawn in their {box} px box"
    return Volume(str(path), lambda: fitted), note


def _cached(build: Callable[[], np.ndarray]) -> Callable[[], np.ndarray]:
    cache: dict[str, np.ndarray] = {}

    def load() -> np.ndarray:
        if "volume" not in cache:
            cache["volume"] = build()
        return cache["volume"]

    return load


def _read_manifest(
    path: Path,
) -> tuple[dict[int, str], dict[int, float], float | None, dict[str, Any], frozenset[int],
           str | None, str]:
    data = json.loads(path.read_text())
    series: dict[int, str] = {}
    scores: dict[int, float] = {}
    decoys = set()
    for entry in data.get("particles", []):
        tag = int(entry["tag"])
        if entry.get("run"):
            series[tag] = str(entry["run"])
        score = (entry.get("native_record") or {}).get("score")
        if score is not None and math.isfinite(float(score)):
            scores[tag] = float(score)
        if entry.get("decoy") is True:
            decoys.add(tag)
    spacing = data.get("pixel_spacing_angstrom")
    wedges = (data.get("wedge") or {}).get("ranges") or {}
    variant = data.get("decoy_variant")
    # Exports written before the manifest said which kind held random positions only.
    kind = data.get("decoy_kind") or DEFAULT_DECOY_KIND
    return (series, scores, float(spacing) if spacing else None, wedges, frozenset(decoys),
            str(variant) if variant else None, str(kind))


Pick = tuple[int, str, str, tuple[float, float, float]]
"""A real particle's tag, tilt-series, particle stack id and pick (x, y, z) in its
tomogram's voxels, zero-based."""


def _particle_locations(manifest: Path, mask: Path, spacing: float | None, box: int,
                        problems: list[str]) -> ParticleLocations | None:
    """Where each real particle was picked, from an export manifest: its picks and
    particle stacks, and the pipeline project it names (`particle_locations`)."""

    data = json.loads(manifest.read_text())
    picks: list[Pick] = []
    for entry in data.get("particles", []):
        record = entry.get("native_record")
        if entry.get("decoy") or not isinstance(record, dict):
            continue
        try:
            x, y, z = (float(record[name]) for name in ("x_px", "y_px", "z_px"))
        except (KeyError, TypeError, ValueError):
            continue
        picks.append((int(entry["tag"]), str(entry.get("run")),
                      str(entry.get("source_stack_id")), (x, y, z)))
    return particle_locations(data.get("source_project"), picks, mask, spacing, box, problems)


def particle_locations(source: Any, picks: Sequence[Pick], mask: Path, spacing: float | None,
                       box: int, problems: list[str]) -> ParticleLocations | None:
    """Where each real particle was picked, read through pipeline project `source`: each
    pick's particle stack names the tomogram it was cut from. None when no project is
    named; when one is named that is not at hand (a report written away from the
    cluster), None and a problem.
    """

    if not isinstance(source, str) or not source:
        return None
    registry_path = Path(source) / "artifacts.json"
    if not registry_path.is_file():
        problems.append("no pages of where each class's particles were picked: they need the "
                        f"pipeline project the export came from, {source}, which is not here")
        return None
    if not spacing or not box:
        problems.append("no pages of where each class's particles were picked: the particles' "
                        "pixel size or box is not known")
        return None
    registry = ArtifactRegistry.load(registry_path)
    positions: dict[int, tuple[float, float, float]] = {}
    stacks: dict[str, set[str]] = {}
    for tag, series, stack_id, position in picks:
        positions[tag] = position
        stacks.setdefault(series, set()).add(stack_id)
    tomograms: dict[str, Callable[[], Any]] = {}
    for series, stack_ids in sorted(stacks.items()):
        found = set()
        for stack_id in stack_ids:
            try:
                tomogram_id = registry.get(stack_id).parameters.get("input_tomogram_id")
            except KeyError:
                continue
            if isinstance(tomogram_id, str):
                found.add(tomogram_id)
        if len(found) != 1:
            problems.append(f"{series}: no page of where its particles were picked: its "
                            f"particle stacks name {len(found)} tomograms in {source}")
            continue
        try:
            tomogram = registry.get(found.pop())
        except KeyError as error:
            problems.append(f"{series}: no page of where its particles were picked: {error}")
            continue
        tomogram = tomogram.model_copy(update={"path": _anchored(tomogram.path, Path(source))})
        tomograms[series] = cache(partial(load_tomogram_info, tomogram))
    if mask.exists():
        radius_px = _sphere_radius(read_map(mask))
        note = "the volume of the classification's alignment mask"
    else:
        radius_px = box / 4.0
        note = "a quarter of the particle box (no alignment mask found)"
    return ParticleLocations(tomograms=tomograms, positions=positions,
                             radius_angstrom=radius_px * spacing, radius_note=note,
                             box_angstrom=box * spacing)


def _anchored(path: Path, project: Path) -> Path:
    """A registry path, which the pipeline records relative to where it ran (the repo
    root): as it is when it exists from here, else from the nearest folder above the
    project that holds it, so a report written from elsewhere still finds it."""

    if path.is_absolute() or path.exists():
        return path
    for folder in (project, *project.parents):
        if (folder / path).exists():
            return folder / path
    return path


def _seed_notes(path: Path) -> dict[int, str]:
    return seed_notes(path.read_text().splitlines()) if path.exists() else {}


def seed_notes(lines: Sequence[str]) -> dict[int, str]:
    """Each channel's seed in words, from the lines of a seed_kinds.txt ("2 blob 300")."""

    notes = {}
    for line in lines:
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit():
            kind = parts[1]
            # The particles a subset or blob seed averaged, or a map seed's file.
            detail = " ".join(parts[2:]) or "?"
            notes[int(parts[0])] = SEED_KINDS.get(kind, kind).format(detail)
    return notes


def _relative(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.size != 1:
            return None
        value = value.item()
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(value: Any) -> str:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        return " ".join(_text(item) for item in value.ravel())
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, np.generic):
        return _text(value.item())
    return str(value).strip()


def _sphere_radius(mask: np.ndarray) -> float:
    return float((3 * np.count_nonzero(mask > 0.5) / (4 * math.pi)) ** (1 / 3))


def _parameters(
    *, setting: Callable[..., Any], vpr: Mapping[str, Any], card: Mapping[str, str],
    project: Path, base: Path, tags: np.ndarray, starting: np.ndarray, box: int,
    spacing: float | None, spacing_source: str, series: Mapping[int, str],
    wedges: Mapping[str, Any], nref: int, mra: bool, notes: Mapping[int, str],
    references: Mapping[int, Volume], particles: Path, iterations: list[IterationResult],
    decoys: frozenset[int] = frozenset(), decoy_variant: str | None = None,
    decoy_kind: str = DEFAULT_DECOY_KIND, template: str | None = None,
) -> list[Parameter]:
    rows: list[Parameter] = []

    def add(group: str, name: str, value: str) -> None:
        rows.append(Parameter(group, name, value))

    def nm(px: float) -> str:
        return f" ({px * spacing / 10:.1f} nm)" if spacing else ""

    add("Data", "particles", f"{len(tags):,}")
    add("Data", "box", f"{box} px" + nm(box))
    add("Data", "pixel size",
        f"{spacing:.3f} Å, from {spacing_source}" if spacing else "not recorded")
    add("Data", "particle folder", _relative(particles, base))
    if template:
        add("Data", "template", template)
    if decoys:
        add("Data", "decoys", f"{len(decoys):,} {decoy_kind}"
            + (f" ({decoy_variant})" if decoy_variant else "") + ", counted with the series")
    # One row per tomogram: its particles and the tilt range of its wedge, by tilt-series name
    # when the manifest gives them, by the table's tomogram number otherwise.
    counts: dict[str, int] = {}
    tilts: dict[str, tuple[float, float]] = {}
    for row in starting:
        name = series.get(int(row[TAG])) or f"tomogram {int(row[TOMOGRAM])}"
        counts[name] = counts.get(name, 0) + 1
        tilts.setdefault(name, (float(row[TILT_RANGE][0]), float(row[TILT_RANGE][1])))
    for name in sorted(counts):
        lo, hi = (float(wedges[name][0]), float(wedges[name][1])) if name in wedges else tilts[name]
        add("Data", name, f"{counts[name]:,} particles, tilts {lo:+.0f}° to {hi:+.0f}°")

    add("References", "channels", str(nref))
    add("References", "particles swap between channels", "yes (mra 1)" if mra else "no")
    for channel in range(1, nref + 1):
        source = references[channel].source if channel in references else "missing"
        add("References", f"channel {channel}", notes.get(channel) or source)

    masks = {
        "alignment": (project / "settings" / "mask.em",
                      vpr.get("file_mask") or card.get("file_mask")),
        "classification": (project / "settings" / "mask_classification.em",
                           vpr.get("file_mask_classification")
                           or card.get("file_mask_classification")),
        "smoothing": (project / "settings" / "mask_smoothing.em",
                      vpr.get("file_mask_smoothing") or card.get("file_mask_smoothing")),
    }
    alignment = read_em(masks["alignment"][0]) if masks["alignment"][0].exists() else None
    for label, (path, file_name) in masks.items():
        if not path.exists():
            add("Masks", label, _text(file_name) or "none")
            continue
        mask = read_em(path)
        if label != "alignment" and alignment is not None and np.array_equal(mask, alignment):
            add("Masks", label, "the alignment mask")
            continue
        # The volume only: a cylinder that leaves a membrane out is not a sphere.
        radius = _sphere_radius(mask)
        add("Masks", label, f"{_text(file_name)}: its voxels above 0.5 fill as much as a "
            f"sphere of radius {radius:.1f} px{nm(radius)}")

    rounds = [r for r in ROUNDS if _as_float(setting("ite", r))] if vpr else [1]
    for round_ in rounds:
        count = _as_float(setting("ite", round_))
        name = f"round {round_}"
        if count:
            name += f", {_text(count)} iteration" + ("" if count == 1 else "s")
        add("Search", name, _round_search(setting, round_, box, spacing))
    # The rest once when every round agrees, round by round when not.
    common: list[tuple[str, Callable[[int], str]]] = [
        ("channels", lambda r: f"{_text(setting('nref', r))}, "
         + ("particles swap (mra 1)" if _as_float(setting("mra", r)) else "no swapping")),
        ("shifts", lambda r: f"up to {_text(setting('area_search', r))} px, "
         + _area_mode(setting("area_search_modus", r))),
        ("symmetry, search size", lambda r: f"{_text(setting('sym', r))}, "
         f"{_text(setting('dim', r))} px"),
        ("thresholding", lambda r: _threshold_mode(setting("threshold_modus", r))),
        ("CC", lambda r: f"use_CC {_text(setting('use_CC', r))}, "
         f"localnc {_text(setting('localnc', r))}"),
    ]
    for label, describe in common:
        values = [describe(r) for r in rounds]
        if len(set(values)) == 1:
            add("Search", label, values[0])
        else:
            add("Search", label, "; ".join(f"round {r}: {value}"
                                           for r, value in zip(rounds, values, strict=True)))

    add("Execution", "destination, cores",
        f"{_text(vpr.get('destination') or card.get('destination'))}, "
        f"{_text(vpr.get('how_many_processors') or card.get('how_many_processors'))}")
    for iteration in iterations:
        add("Execution", f"iteration {iteration.number}", _duration(iteration))
    return rows


def _round_search(setting: Callable[..., Any], round_: int, box: int,
                  spacing: float | None) -> str:
    """One round's search on one line: band, cone, in-plane, refinement."""

    high, low = _as_float(setting("high", round_)), _as_float(setting("low", round_))
    pixels = f"px {_text(setting('high', round_))}–{_text(setting('low', round_))}"
    band = (f"band {box * spacing / high:.0f}–{box * spacing / low:.0f} Å ({pixels})"
            if spacing and box and high and low else f"band {pixels}")
    return (f"{band} · cone {_text(setting('cone_range', round_))}°, step "
            f"{_text(setting('cone_sampling', round_))}° · in-plane "
            f"{_text(setting('inplane_range', round_))}°, step "
            f"{_text(setting('inplane_sampling', round_))}° · refine "
            f"{_text(setting('refine', round_))}×{_text(setting('refine_factor', round_))}"
            + _passes(setting("refine", round_)))


def _passes(refine: Any) -> str:
    """How often a particle's search goes over the angles in one iteration: the
    round's grid, then once per refinement level, all against one reference."""

    levels = _as_float(refine)
    return f" ({int(levels) + 1} passes over the angles per iteration)" \
        if levels is not None and levels >= 0 else ""


def _area_mode(value: Any) -> str:
    modus = _as_float(value)
    if modus is None:
        return "modus ?"
    return f"{AREA_SEARCH_MODES.get(int(modus), '?')} (modus {int(modus)})"


def _threshold_mode(value: Any) -> str:
    modus = _as_float(value)
    return THRESHOLD_MODES.get(int(modus), "?") if modus is not None else "?"


def _iteration_summary(card: Mapping[str, str], box: int, spacing: float | None) -> str | None:
    """What an iteration searched with, from its own card, and how long it took."""

    low = _as_float(card.get("low"))
    if low is None:
        return None
    band = (f"low-pass {box * spacing / low:.0f} Å" if spacing and box
            else f"low-pass px {_text(card.get('low'))}")
    summary = (f"{band}, cone {_text(card.get('cone_range'))}° in "
               f"{_text(card.get('cone_sampling'))}° steps")
    # Every round refines around its best orientation, cone rounds as well as global
    # ones: without this, a cone round read as coarser than the round before it.
    sampling, refine = _as_float(card.get("cone_sampling")), _as_float(card.get("refine"))
    factor = _as_float(card.get("refine_factor"))
    if sampling and refine and factor:
        summary += f", refined to {sampling / factor ** refine:.1f}°"
    try:
        start = datetime.strptime(card.get("time_start_computation", ""), DYNAMO_TIME)
        end = datetime.strptime(card.get("time_end_iteration", ""), DYNAMO_TIME)
    except ValueError:
        return summary
    return summary + f" · {(end - start).total_seconds() / 60:.0f} min"


def _duration(iteration: IterationResult) -> str:
    if not iteration.started or not iteration.finished:
        return "times not recorded"
    try:
        start = datetime.strptime(iteration.started, DYNAMO_TIME)
        end = datetime.strptime(iteration.finished, DYNAMO_TIME)
    except ValueError:
        return f"{iteration.started} to {iteration.finished}"
    minutes = (end - start).total_seconds() / 60
    return f"{iteration.started} to {iteration.finished} ({minutes:.0f} min)"
