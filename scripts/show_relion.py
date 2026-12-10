#!/usr/bin/env python3
"""What RELION made of an export: the particles Extract kept, how far each Refine3D went
and the resolution it reports, and how far it moved the poses from the export's, which
are the MRA's.

    python3 scripts/show_relion.py outputs/ryr1/relion/bin8-ssn-i5-fsc-class1
    python3 scripts/show_relion.py outputs/ryr1        # every export in relion/, a line each
    python3 scripts/show_relion.py <either> --json

Read-only: it reads the export's particles.star, Extract/job*/particles.star and, in each
Refine3D/job*/, the data, model, optimiser and sampling files RELION wrote, a job still
running included. It writes nothing and asks Slurm nothing.

The poses. A particle is matched by rlnTomoParticleName. Its pose in the tomogram is
RELION's own (ParticleSet::getMatrix3x3 and getPosition in RELION 5's source): the
rotation A_subtomogram A_particle, from rlnTomoSubtomogramRot/Tilt/Psi when Extract
wrote them and rlnAngleRot/Tilt/Psi; the position rlnCenteredCoordinate*Angst minus
A_subtomogram times rlnOrigin*Angst. Extract writes the shifts into the coordinates and
sets the origins to zero, so positions are compared, not origins. For each Refine3D,
against the export:

* iteration 0: the poses as RELION read them, before it searched. Anything but zero
  means RELION did not read the export's poses as written, a fault of the export;
* the last iteration (run_data.star once the job has finished): the turn between the
  two rotations and the distance between the two positions, median, 90th percentile and
  largest, and how many particles moved more than one pixel of the refinement;
* by tomogram: the particles and those medians, tomogram by tomogram;
* move against position: per axis, the slope of the move along it against the
  coordinate along it, in percent, and their correlation. A pixel size that differs
  between the export and RELION moves the particles in proportion to their distance
  from the tomogram's centre: a slope of 1 % with a correlation near 1 is a scale of
  1 %. Near 0, the moves do not depend on where the particle is.

The turn is taken over the job's symmetry when it is Cn (run_sampling.star's
rlnSymmetryGroup; the export's commands use C1); for another group it is not, and a
check says so.

The resolution is the one RELION gives as its final resolution without a mask: the
halves' FSC, read from each iteration's model (rlnCurrentResolution). It measures
nothing where the halves are still joined (rlnJoinHalvesUntilThisResolution, 40 A in
the export's commands) or where it reaches Nyquist, two pixels; the checks say when.

Whether RELION improved on what it was given cannot be read from that number: the MRA
has none to set beside it, its halves having been aligned to one shared reference, nor
does a pose RELION moved say whether it moved it the right way. The before-and-after
job measures it (scripts/export_relion.py --submit EXPORT --config LANE --before-after):
RELION reconstructs the same particles twice, the same way, at the poses Refine3D
started from (the export's, the MRA's) and at those it ended with, into
before_after/<job>/mra/ and relion/. This script reads the two pairs of half maps and
takes their FSC with the export's mask (reference/mask.mrc; without one, unmasked):

* better: Refine3D's poses reach 0.143 two shells or more finer. The export's halves
  share one reference, which raises their curve if anything, so the gain is not that;
* no clear change: within one shell, which a crossing can move by itself;
* coarser: two shells or more coarser. That shows no gain, not that RELION's poses are
  worse: how much of it is the shared reference this cannot tell.

Where RELION's halves are still joined (40 A), its curve is not independent either; a
check says so.

A round (scripts/export_relion.py --submit --binning, rounds/<job>/round.json) goes on
from an earlier Refine3D at another pixel. Its poses are held to that Refine3D's final
ones (iteration 0 must be them), its last iteration to the export's as well, and its
before and after to the poses it started from, with its own mask. Both ends are
RELION's gold-standard poses there, so the verdict holds both ways: better, no clear
change, or worse. Beside it, the FSC of Refine3D's own half maps (run_half*_unfil) and
what RELION reported, which should agree; and the export's own check from the same
job (scripts/relion_particle_check.py on one series): whether RELION sees test
particles where the pipeline puts them, which tells a pose RELION corrected because
the export misplaced it from one it moved in noise.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mrcfile  # type: ignore[import-untyped]
import numpy as np

from cryoet_pipeline.particles import read_star_blocks
from cryoet_pipeline.rotations import relion_euler_to_matrix

PARTICLES = "particles.star"
NAME = "rlnTomoParticleName"
TOMOGRAM = "rlnTomoName"
CENTRED = ("rlnCenteredCoordinateXAngst", "rlnCenteredCoordinateYAngst",
           "rlnCenteredCoordinateZAngst")
ORIGIN = ("rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst")
ANGLES = ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi")
SUBTOMOGRAM = ("rlnTomoSubtomogramRot", "rlnTomoSubtomogramTilt", "rlnTomoSubtomogramPsi")
_ITERATION = re.compile(r"^run_it(\d+)_data\.star$")
READ_AS_WRITTEN = (0.01, 0.01)
"""Degrees and A: iteration 0 differs from the export by more than STAR's rounding."""
BEFORE_AFTER = "before_after"
"""scripts/export_relion.py's BEFORE_AFTER: before_after/<Refine3D job>/ in an export."""
ROUNDS = "rounds"
"""scripts/export_relion.py's ROUNDS: rounds/<Extract job>/round.json says which Refine3D
a round went on from, and its mask."""
POSES = {"mra": "at the export's poses", "relion": "at Refine3D's poses"}
"""The two reconstructions, by folder: before (Refine3D's iteration 0) and after. For a
round, before is at the poses of the Refine3D it went on from."""
CLEAR_SHELLS = 2
"""Shells between the two 0.143 crossings for a change to count. One shell is taken as
what a crossing can move by itself (a shell's FSC wanders by about sqrt(2/N) of its N
voxels, fewer inside a mask); the margin is chosen, not measured on RELION's maps."""


# Reading ---------------------------------------------------------------------------


def star_values(path: Path, block: str) -> dict[str, str]:
    """The `_rlnName value` pairs of a STAR block without a loop."""

    values: dict[str, str] = {}
    inside = False
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line.startswith("data_"):
            if inside:
                break
            inside = line == f"data_{block}"
            continue
        if inside and line.startswith("_"):
            parts = line.split(None, 1)
            values[parts[0].lstrip("_")] = parts[1].strip() if len(parts) > 1 else ""
    return values


def read_poses(path: Path) -> dict[str, dict[str, Any]]:
    """Each particle of a STAR file's particles table, by name: its tomogram, its
    rotation in the tomogram and its position there in A, as RELION places it."""

    blocks = read_star_blocks(path)
    if "particles" not in blocks:
        raise SystemExit(f"{path}: no data_particles table")
    columns, rows = blocks["particles"]
    index = {name: i for i, name in enumerate(columns)}
    missing = [name for name in (NAME, TOMOGRAM, *CENTRED) if name not in index]
    if missing:
        raise SystemExit(f"{path}: no column {', '.join(missing)}; a particles table of "
                         "RELION 5 tomography has them")

    def numbers(row: list[str], names: Sequence[str]) -> np.ndarray:
        return np.array([float(row[index[name]]) if name in index else 0.0 for name in names])

    poses = {}
    for row in rows:
        particle = relion_euler_to_matrix(*numbers(row, ANGLES))
        subtomogram = relion_euler_to_matrix(*numbers(row, SUBTOMOGRAM))
        poses[row[index[NAME]]] = {
            "tomogram": row[index[TOMOGRAM]],
            "rotation": subtomogram @ particle,
            "position": numbers(row, CENTRED) - subtomogram @ numbers(row, ORIGIN),
        }
    return poses


def symmetry_turns(group: str) -> list[np.ndarray] | None:
    """The rotations of a Cn group about z, or None for any other group."""

    match = re.fullmatch(r"[Cc](\d+)", group.strip())
    if not match or int(match.group(1)) < 1:
        return None
    n = int(match.group(1))
    return [relion_euler_to_matrix(0.0, 0.0, 360.0 * k / n) for k in range(n)]


def turn_deg(a: np.ndarray, b: np.ndarray, group: list[np.ndarray]) -> float:
    """The smallest angle that turns rotation a into b, or into a symmetry mate of b."""

    best = -1.0
    for mate in group:
        best = max(best, (float(np.trace(a.T @ b @ mate)) - 1.0) / 2.0)
    return math.degrees(math.acos(max(-1.0, min(1.0, best))))


def compare(export: dict[str, dict[str, Any]], relion: dict[str, dict[str, Any]],
            group: list[np.ndarray], pixel: float | None) -> dict[str, Any]:
    """How far RELION's poses are from the export's, particle by particle."""

    names = [name for name in relion if name in export]
    unknown = len(relion) - len(names)
    turns = np.array([turn_deg(export[n]["rotation"], relion[n]["rotation"], group)
                      for n in names])
    moves = np.array([relion[n]["position"] - export[n]["position"] for n in names])
    where = np.array([export[n]["position"] for n in names])
    shifts = np.linalg.norm(moves, axis=1) if names else np.zeros(0)
    result: dict[str, Any] = {
        "particles": len(names),
        "not_in_export": unknown,
        "turn_deg": spread(turns),
        "shift_angstrom": spread(shifts),
        "shifted_over_one_pixel": int((shifts > pixel).sum()) if pixel else None,
        "by_tomogram": {},
        "move_against_position": [],
    }
    tomograms = sorted({export[n]["tomogram"] for n in names})
    for tomogram in tomograms:
        keep = np.array([export[n]["tomogram"] == tomogram for n in names])
        result["by_tomogram"][tomogram] = {
            "particles": int(keep.sum()),
            "turn_deg_median": float(np.median(turns[keep])),
            "shift_angstrom_median": float(np.median(shifts[keep])),
        }
    for axis in range(3):
        result["move_against_position"].append(slope(where[:, axis], moves[:, axis])
                                               if len(names) > 2 else None)
    return result


def spread(values: np.ndarray) -> dict[str, float] | None:
    if not len(values):
        return None
    return {"median": float(np.median(values)), "p90": float(np.percentile(values, 90)),
            "max": float(values.max())}


def slope(position: np.ndarray, move: np.ndarray) -> dict[str, float] | None:
    """The least-squares slope of the move against the position, in percent, and r.
    Positions are centred per tomogram by RELION (rlnCenteredCoordinate), so a
    scale moves each particle by the scale times its centred coordinate."""

    spread_x, spread_y = position.std(), move.std()
    if spread_x == 0:
        return None
    covariance = float(((position - position.mean()) * (move - move.mean())).mean())
    r = covariance / (spread_x * spread_y) if spread_y > 0 else 0.0
    return {"percent": 100.0 * covariance / float(spread_x) ** 2, "r": r}


def read_map(path: Path) -> tuple[np.ndarray, float | None]:
    with mrcfile.open(path, permissive=True) as handle:
        size = float(handle.voxel_size.x)
        return np.asarray(handle.data, dtype=np.float32), (size if size > 0 else None)


def fsc(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None,
        pixel: float) -> dict[str, Any]:
    """The FSC of two half maps (the pipeline's, cryoet_pipeline.fsc), with the mask
    when there is one: the curve, and for 0.5 and 0.143 the shells it holds before its
    final descent and the resolution where it falls through, None at Nyquist."""

    import torch

    from cryoet_pipeline.fsc import compute_fsc_curve

    if mask is not None:
        a, b = a * mask, b * mask
    curve = compute_fsc_curve(torch.from_numpy(np.array(a, dtype=np.float32)),
                              torch.from_numpy(np.array(b, dtype=np.float32)),
                              pixel_spacing_angstrom=pixel, threshold=0.143)
    result: dict[str, Any] = {"resolution_angstrom": curve.resolution_angstrom,
                              "correlation": curve.correlation}
    for threshold in (0.5, 0.143):
        shells = max((index + 1 for index, value in enumerate(curve.correlation)
                      if value >= threshold), default=0)
        result[str(threshold)] = {
            "shells": shells,
            "angstrom": (curve.resolution_angstrom[shells]
                         if 0 < shells < len(curve.correlation) else None),
        }
    return result


def crossing_text(one: dict[str, Any], threshold: str, nyquist: float) -> str:
    found = one[threshold]
    if found["shells"] == 0:
        return "never"
    if found["angstrom"] is None:
        return f"Nyquist ({nyquist:.1f} A) or finer"
    return f"{found['angstrom']:.1f} A"


def judge(before: dict[str, Any], after: dict[str, Any], nyquist: float,
          start: str | None = None) -> dict[str, Any]:
    """Whether Refine3D's poses give a finer map than those it started from, by the
    0.143 crossings of the same reconstruction: better, same, coarser (worse, for a
    round, whose start is RELION's own), or not to be told. `start` names the Refine3D
    a round went on from; None for the export's poses."""

    shells = len(before["correlation"])
    first, last = before["0.143"]["shells"], after["0.143"]["shells"]
    whose = "the export's" if start is None else f"{start}'s"
    told = (f"at Refine3D's poses {crossing_text(after, '0.143', nyquist)}, at "
            f"{whose} {crossing_text(before, '0.143', nyquist)}")
    if first == 0 and last == 0:
        return {"verdict": "unknown", "shells": 0, "text": (
            "Not to be told: neither pair of halves reaches FSC 0.143 at any shell.")}
    if first == shells and last == shells:
        return {"verdict": "unknown", "shells": 0, "text": (
            f"Not to be told at this pixel: both pairs of halves hold FSC 0.143 to Nyquist "
            f"({nyquist:.1f} A), so the pixel limits both. Refine at a smaller pixel to see "
            "a difference.")}
    difference = last - first
    count = f"{abs(difference)} shell{'s' if abs(difference) != 1 else ''}"
    if start is not None and abs(difference) >= CLEAR_SHELLS:
        # Both ends are RELION's gold-standard poses, its halves apart beyond 40 A: the
        # measure is fair either way.
        if difference > 0:
            return {"verdict": "better", "shells": difference, "text": (
                f"This round improved the map: the same reconstruction reaches FSC 0.143 "
                f"{told} ({count} finer).")}
        return {"verdict": "worse", "shells": difference, "text": (
            f"This round made the map worse: the same reconstruction reaches FSC 0.143 "
            f"{told} ({count} coarser). Both are RELION's gold-standard poses, so the "
            "measure holds either way.")}
    if difference >= CLEAR_SHELLS:
        return {"verdict": "better", "shells": difference, "text": (
            f"RELION improved the map: the same reconstruction reaches FSC 0.143 {told} "
            f"({count} finer). The export's halves were aligned to one shared reference "
            "in the MRA, which raises their curve if anything, so the gain is not that.")}
    if difference <= -CLEAR_SHELLS:
        return {"verdict": "coarser", "shells": difference, "text": (
            f"No gain from RELION: the same reconstruction reaches FSC 0.143 {told} "
            f"({count} coarser). The export's halves were aligned to one shared reference "
            "in the MRA, which can raise their curve by itself, so this shows that RELION "
            "brought no gain, not how much worse its poses are.")}
    return {"verdict": "same", "shells": difference, "text": (
        f"No clear change: the same reconstruction reaches FSC 0.143 {told}, "
        f"{'the same shell' if difference == 0 else 'within one shell'}, which a "
        "crossing can move by itself. RELION moved the poses, but the map got no sharper "
        "this measure can see.")}


def read_before_after(export: Path, folder: Path, job: dict[str, Any],
                      begun: dict[str, Any] | None = None) -> dict[str, Any]:
    """The before-and-after job of a Refine3D job (scripts/export_relion.py --submit
    --before-after), measured: what it reconstructed, the two FSCs, the verdict, the
    FSC of Refine3D's own halves and the export's check. `begun` is the round the
    Refine3D belongs to, or None for RELION's first."""

    out = export / BEFORE_AFTER / folder.name
    start = begun.get("from") if begun else None
    found: dict[str, Any] = {"folder": str(out.relative_to(export)), "checks": [],
                             "started_from": start,
                             "labels": {"mra": f"at {start}'s poses" if start else POSES["mra"],
                                        "relion": POSES["relion"]}}
    if not out.is_dir():
        found["state"] = "not made"
        return found
    codes = {}
    if (out / "exit_codes.txt").is_file():
        for line in (out / "exit_codes.txt").read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                codes[parts[0]] = int(parts[1]) if parts[1].lstrip("-").isdigit() else None
    found["exit_codes"] = codes
    halves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pixel = job.get("pixel_angstrom")
    for poses in POSES:
        files = [out / poses / f"half{half}.mrc" for half in (1, 2)]
        if all(file.is_file() for file in files) and codes.get(poses) == 0:
            (a, size), (b, _) = read_map(files[0]), read_map(files[1])
            halves[poses] = (a, b)
            pixel = pixel or size
        elif poses in codes:
            found["checks"].append(
                f"RELION did not reconstruct {found['labels'][poses]} (exit {codes[poses]}): see "
                f"{found['folder']}/{poses}.log")
    if len(halves) < len(POSES):
        found["state"] = "not finished" if not codes or len(codes) < len(POSES) else "failed"
        if not codes:
            found["checks"].append(
                "nothing reconstructed yet: the job has not run, or stopped before RELION "
                f"(its log is slurm-<job>.out in {export})")
        return found
    if pixel is None:
        found["state"] = "failed"
        found["checks"].append("no pixel size in the half maps or in Refine3D's model")
        return found
    box = halves["mra"][0].shape
    mask = None
    named = (begun or {}).get("mask") or "reference/mask.mrc"
    mask_file = export / named
    if mask_file.is_file():
        mask = read_map(mask_file)[0]
        if mask.shape != box:
            found["checks"].append(
                f"{named} is {mask.shape}, the half maps {box}: measured without it")
            mask = None
    found["mask"] = named if mask is not None else None
    found["pixel_angstrom"] = pixel
    found["box"] = int(box[0])
    found["state"] = "measured"
    nyquist = 2.0 * pixel
    found["fsc"] = {poses: fsc(*halves[poses], mask, pixel) for poses in POSES}
    found["judgement"] = judge(found["fsc"]["mra"], found["fsc"]["relion"], nyquist, start)
    join = job.get("halves_joined_to_angstrom")
    after = found["fsc"]["relion"]["0.143"]["angstrom"]
    if join and after is not None and after >= join:
        found["checks"].append(
            f"at Refine3D's poses the map reaches only {after:.1f} A, where RELION's halves "
            f"are still joined (up to {join:g} A): its curve is not independent there either")
    own = [folder / f"run_half{half}_class001_unfil.mrc" for half in (1, 2)]
    if all(file.is_file() for file in own):
        a, b = read_map(own[0])[0], read_map(own[1])[0]
        if a.shape == b.shape:
            found["refine_halves"] = fsc(a, b, None, pixel)["0.143"]
    report = out / "export_check" / "particle_check.json"
    if report.is_file():
        checked = json.loads(report.read_text())
        results = checked.get("results", {})
        offsets = [max(abs(v) for v in one.get("shift_zyx_voxel", [0.0]))
                   for one in results.values()]
        found["export_check"] = {
            "series": checked.get("series"),
            "passed": bool(checked.get("passed")),
            "comparisons": len(results),
            "largest_offset_voxel": max(offsets) if offsets else None,
            "failed": {tag: one.get("reasons", []) for tag, one in results.items()
                       if not one.get("passed")},
        }
    elif "export_check" in codes:
        found["checks"].append(
            f"the export's check stopped (exit {codes['export_check']}) before its report: "
            f"see {found['folder']}/export_check.log")
    return found


def rounds_of(export: Path) -> dict[str, dict[str, Any]]:
    """The rounds scripts/export_relion.py --submit --binning made, by their Refine3D
    (Refine3D/job004): where each went on from, its binning and its mask."""

    found = {}
    for path in sorted((export / ROUNDS).glob("job*/round.json")):
        try:
            one = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(one, dict) and one.get("refine"):
            found[str(one["refine"])] = one
    return found


def refine_job(folder: Path, export: dict[str, dict[str, Any]],
               begun: dict[str, Any] | None = None) -> dict[str, Any]:
    """One Refine3D job: its iterations, resolution, convergence and the poses. For a
    round (`begun`, its round.json), the poses are held to those of the Refine3D it went
    on from, and the last also to the export's."""

    iterations = sorted(
        (int(match.group(1)), path) for path in folder.glob("run_it*_data.star")
        if (match := _ITERATION.match(path.name))
    )
    final = folder / "run_data.star"
    finished = final.is_file() and (folder / "run_model.star").is_file()
    job: dict[str, Any] = {
        "job": str(folder),
        "finished": finished,
        "iterations": iterations[-1][0] if iterations else None,
        "resolution_angstrom": [],
        "checks": [],
    }
    for number, _ in iterations:
        model = next((folder / f"run_it{number:03d}{part}_model.star"
                      for part in ("_half1", "") if
                      (folder / f"run_it{number:03d}{part}_model.star").is_file()), None)
        if model is not None:
            value = star_values(model, "model_general").get("rlnCurrentResolution")
            if value:
                job["resolution_angstrom"].append([number, float(value)])
    general = {}
    model_file = folder / "run_model.star" if finished else (
        folder / f"run_it{iterations[-1][0]:03d}_half1_model.star" if iterations else None)
    if model_file is not None and model_file.is_file():
        general = star_values(model_file, "model_general")
    if finished and general.get("rlnCurrentResolution"):
        job["final_resolution_angstrom"] = float(general["rlnCurrentResolution"])
    pixel = float(general["rlnPixelSize"]) if general.get("rlnPixelSize") else None
    job["pixel_angstrom"] = pixel
    stem = "run" if finished else (f"run_it{iterations[-1][0]:03d}" if iterations else None)
    optimiser = star_values(folder / f"{stem}_optimiser.star", "optimiser_general") if (
        stem and (folder / f"{stem}_optimiser.star").is_file()) else {}
    sampling = star_values(folder / f"{stem}_sampling.star", "sampling_general") if (
        stem and (folder / f"{stem}_sampling.star").is_file()) else {}
    job["converged"] = optimiser.get("rlnHasConverged") in ("1", "true")
    join = optimiser.get("rlnJoinHalvesUntilThisResolution")
    job["halves_joined_to_angstrom"] = float(join) if join else None
    job["symmetry"] = sampling.get("rlnSymmetryGroup", "C1")
    group = symmetry_turns(job["symmetry"])
    if group is None:
        job["checks"].append(f"symmetry {job['symmetry']}: the turns are not taken over it")
        group = [np.eye(3)]

    job["poses"] = {}
    against, against_name = export, "the export"
    job["started_from"] = None
    if begun is not None:
        source = folder.parent.parent / str(begun.get("from")) / "run_data.star"
        job["started_from"] = str(begun.get("from"))
        job["round"] = {key: begun.get(key) for key in ("binning", "box", "pixel_angstrom")}
        if source.is_file():
            against, against_name = read_poses(source), f"{begun['from']}'s final poses"
        else:
            job["checks"].append(f"{begun['from']}/run_data.star, where this round started, "
                                 "is not there: its poses are held to the export's")
    job["poses_against"] = against_name
    if iterations and iterations[0][0] == 0:
        job["poses"]["iteration 0"] = compare(against, read_poses(iterations[0][1]),
                                               group, pixel)
    last = final if finished else (iterations[-1][1] if iterations and iterations[-1][0]
                                   else None)
    if last is not None:
        label = "final" if finished else f"iteration {iterations[-1][0]} (running)"
        poses_last = read_poses(last)
        job["poses"][label] = compare(against, poses_last, group, pixel)
        if against is not export:
            job["poses"][f"{label}, against the export"] = compare(export, poses_last, group,
                                                                   pixel)

    start = job["poses"].get("iteration 0")
    if start and start["particles"]:
        turn, shift = start["turn_deg"]["max"], start["shift_angstrom"]["max"]
        if turn > READ_AS_WRITTEN[0] or shift > READ_AS_WRITTEN[1]:
            job["checks"].append(
                f"iteration 0 differs from {against_name} (turn up to {turn:.2f} deg, shift "
                f"up to {shift:.2f} A): RELION did not read the poses as they were written")
    for label, poses in job["poses"].items():
        if poses["not_in_export"]:
            job["checks"].append(f"{label}: {poses['not_in_export']} particle(s) whose names "
                                 "the export does not have")
    resolution = job.get("final_resolution_angstrom")
    if resolution is not None:
        if job["halves_joined_to_angstrom"] and resolution >= job["halves_joined_to_angstrom"]:
            job["checks"].append(
                f"the resolution, {resolution:.1f} A, is where the halves are joined (up to "
                f"{job['halves_joined_to_angstrom']:g} A): they are not independent there")
        if pixel and resolution <= 2.0 * pixel * 1.05:
            job["checks"].append(
                f"the resolution, {resolution:.1f} A, is at Nyquist ({2 * pixel:.1f} A): the "
                "pixel limits it, not the particles")
    if not finished:
        job["checks"].append("not finished: run_data.star and run_model.star are not there yet")
    job["before_after"] = read_before_after(folder.parent.parent, folder, job, begun)
    return job


def read_export(folder: Path) -> dict[str, Any]:
    particles = folder / PARTICLES
    if not particles.is_file():
        raise SystemExit(f"{folder}: no {PARTICLES}; give an export of scripts/export_relion.py")
    export = read_poses(particles)
    columns, rows = read_star_blocks(particles)["particles"]
    halves: dict[str, int] = {}
    if "rlnRandomSubset" in columns:
        at = columns.index("rlnRandomSubset")
        for row in rows:
            halves[row[at]] = halves.get(row[at], 0) + 1
    status: dict[str, Any] = {
        "export": str(folder),
        "particles": len(export),
        "halves": dict(sorted(halves.items())),
        "tomograms": len({one["tomogram"] for one in export.values()}),
        "extract": [],
        "refine": [],
    }
    for job in sorted((folder / "Extract").glob("job*/")):
        star = job / PARTICLES
        kept = len(read_star_blocks(star)["particles"][1]) if star.is_file() else None
        status["extract"].append({"job": str(job), "particles": kept})
    rounds = rounds_of(folder)
    for job in sorted((folder / "Refine3D").glob("job*/")):
        status["refine"].append(refine_job(job, export, rounds.get(f"Refine3D/{job.name}")))
    return status


# Writing ---------------------------------------------------------------------------


def _three(values: dict[str, float] | None, digits: int) -> str:
    if values is None:
        return "-"
    return " / ".join(f"{values[key]:.{digits}f}" for key in ("median", "p90", "max"))


def _job(job: dict[str, Any], status: dict[str, Any]) -> str:
    """A job's folder as the export names it: Refine3D/job002."""
    return str(Path(job["job"]).relative_to(status["export"]))


def render(status: dict[str, Any]) -> list[str]:
    halves = " + ".join(str(count) for count in status["halves"].values())
    lines = [f"{status['export']}: {status['particles']} particles"
             + (f" (halves {halves})" if halves else "") + f", {status['tomograms']} tomograms"]
    for job in status["extract"]:
        if job["particles"] is None:
            lines.append(f"  {_job(job, status)}: no particles.star yet")
        else:
            lines.append(f"  {_job(job, status)}: {job['particles']} particles kept, "
                         f"{status['particles'] - job['particles']} left out")
    if not status["refine"]:
        lines.append("  no Refine3D job yet")
    for job in status["refine"]:
        state = "finished" if job["finished"] else "running or stopped"
        if job["finished"]:
            state += ", converged" if job["converged"] else ", not marked converged"
        lines.append("")
        lines.append(f"{_job(job, status)}: {state}, {job['iterations']} iterations, "
                     f"symmetry {job['symmetry']}")
        if job.get("started_from"):
            one = job.get("round") or {}
            lines.append(f"  a round from {job['started_from']}: extracted again at bin "
                         f"{one.get('binning')} ({one.get('pixel_angstrom')} A, box "
                         f"{one.get('box')})")
        if job.get("final_resolution_angstrom") is not None:
            lines.append(f"  resolution {job['final_resolution_angstrom']:.1f} A without a mask"
                         f" (Nyquist {2 * job['pixel_angstrom']:.1f} A"
                         + (f", halves joined up to {job['halves_joined_to_angstrom']:g} A"
                            if job["halves_joined_to_angstrom"] else "") + ")")
        if job["resolution_angstrom"]:
            lines.append("  by iteration: " + "  ".join(
                f"{number}: {value:.1f}" for number, value in job["resolution_angstrom"]))
        if job["poses"]:
            lines.append(f"  poses against {job.get('poses_against', 'the export')}   "
                         "particles   turn deg median/90%/max   shift A median/90%/max   > 1 px")
        for label, poses in job["poses"].items():
            over = poses["shifted_over_one_pixel"]
            turn, shift = _three(poses["turn_deg"], 2), _three(poses["shift_angstrom"], 1)
            lines.append(f"    {label:<24}{poses['particles']:>9}   {turn:<26}{shift:<25}"
                         f"{'-' if over is None else over}")
        last = [poses for label, poses in job["poses"].items() if label != "iteration 0"]
        if last:
            poses = last[0]
            lines.append("    by tomogram: " + "; ".join(
                f"{name} {one['particles']}: {one['turn_deg_median']:.2f} deg, "
                f"{one['shift_angstrom_median']:.1f} A"
                for name, one in poses["by_tomogram"].items()))
            fits = poses["move_against_position"]
            if any(fits):
                lines.append("    move against position: " + ", ".join(
                    f"{axis} {fit['percent']:+.2f} % (r {fit['r']:.2f})" if fit else f"{axis} -"
                    for axis, fit in zip("xyz", fits, strict=True)))
        if job.get("before_after"):
            lines += render_before_after(job["before_after"], job, status)
        for check in job["checks"] + job.get("before_after", {}).get("checks", []):
            lines.append(f"  ! {check}")
    return lines


VERDICT = {"better": "better", "same": "no clear change", "coarser": "no gain",
           "worse": "worse", "unknown": "not to be told"}


def render_before_after(found: dict[str, Any], job: dict[str, Any],
                        status: dict[str, Any]) -> list[str]:
    """Whether RELION improved on the export: the before-and-after job's measures."""

    where = found["folder"]
    if found["state"] == "not made":
        if not job["finished"]:
            return []
        what = (f"this round improve on {found['started_from']}" if found.get("started_from")
                else "RELION improve on the export")
        return [f"  did {what}? Not measured yet: a short job does it, "
                f"scripts/export_relion.py --dry-run --submit {status['export']} --config "
                "<a lane config of the project> --before-after"]
    if found["state"] != "measured":
        return [f"  before and after ({where}): {found['state']}"]
    nyquist = 2.0 * found["pixel_angstrom"]
    masked = f"with {found['mask']}" if found["mask"] else "without a mask"
    lines = [f"  before and after ({where}): RELION reconstructed the particles twice, the "
             f"same way; FSC {masked}",
             f"    {'':<36}{'0.5':<22}0.143"]
    for poses, label in found.get("labels", POSES).items():
        one = found["fsc"][poses]
        lines.append(f"    {label:<36}{crossing_text(one, '0.5', nyquist):<22}"
                     f"{crossing_text(one, '0.143', nyquist)}")
    own = found.get("refine_halves")
    if own is not None:
        reported = job.get("final_resolution_angstrom")
        said = crossing_text({"0.143": own}, "0.143", nyquist)
        lines.append(f"    {'Refine3D own halves, unmasked':<36}{'':<22}{said}"
                     + (f" (RELION reported {reported:.1f} A)" if reported else ""))
    lines.append(f"  = {found['judgement']['text']}")
    check = found.get("export_check")
    if check is not None:
        if check["passed"]:
            largest = check["largest_offset_voxel"]
            lines.append(
                f"  export check on series {check['series']}: passed, RELION sees the test "
                f"particles where the pipeline puts them ({check['comparisons']} comparisons"
                + (f", offsets up to {largest:.2f} voxel" if largest is not None else "") + ")")
        else:
            failed = "; ".join(f"{tag}: {', '.join(reasons)}"
                               for tag, reasons in check["failed"].items())
            lines.append(
                f"  export check on series {check['series']}: FAILED, RELION does not see "
                f"the test particles where the pipeline puts them ({failed}): a fault of the "
                "export, which RELION's moves may be making up for")
    return lines


def overview_line(status: dict[str, Any]) -> str:
    name = Path(status["export"]).name
    if not status["refine"]:
        return f"{name}: {status['particles']} particles, no Refine3D yet"
    job = status["refine"][-1]
    if job.get("final_resolution_angstrom") is not None:
        found = job.get("before_after") or {}
        after = (f"; before and after: {VERDICT[found['judgement']['verdict']]}"
                 if found.get("state") == "measured"
                 else "; before and after: not measured" if found.get("state") == "not made"
                 else f"; before and after: {found['state']}" if found.get("state") else "")
        return (f"{name}: {status['particles']} particles, Refine3D finished at "
                f"{job['final_resolution_angstrom']:.1f} A{after}")
    return f"{name}: {status['particles']} particles, Refine3D at iteration {job['iterations']}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", type=Path,
                        help="an export (<project>/relion/<name>) or a project")
    parser.add_argument("--json", action="store_true", help="print it as JSON")
    args = parser.parse_args(argv)
    target = args.target
    if (target / PARTICLES).is_file():
        status = read_export(target)
        print(json.dumps(status, indent=1) if args.json else "\n".join(render(status)))
        return 0
    exports = sorted(one.parent for one in (target / "relion").glob(f"*/{PARTICLES}"))
    if not exports:
        raise SystemExit(f"{target}: no export ({PARTICLES}) and no relion/ with exports")
    statuses = [read_export(one) for one in exports]
    if args.json:
        print(json.dumps(statuses, indent=1))
    else:
        print("\n".join(overview_line(one) for one in statuses))
    return 0


if __name__ == "__main__":
    sys.exit(main())
