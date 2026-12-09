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
Whether RELION did better than the MRA is a comparison with the MRA's own FSC
(show_mra.py, the classification report), at the same pixel and mask.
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


def refine_job(folder: Path, export: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """One Refine3D job: its iterations, resolution, convergence and the poses."""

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
    if iterations and iterations[0][0] == 0:
        job["poses"]["iteration 0"] = compare(export, read_poses(iterations[0][1]),
                                               group, pixel)
    last = final if finished else (iterations[-1][1] if iterations and iterations[-1][0]
                                   else None)
    if last is not None:
        label = "final" if finished else f"iteration {iterations[-1][0]} (running)"
        job["poses"][label] = compare(export, read_poses(last), group, pixel)

    start = job["poses"].get("iteration 0")
    if start and start["particles"]:
        turn, shift = start["turn_deg"]["max"], start["shift_angstrom"]["max"]
        if turn > READ_AS_WRITTEN[0] or shift > READ_AS_WRITTEN[1]:
            job["checks"].append(
                f"iteration 0 differs from the export (turn up to {turn:.2f} deg, shift up "
                f"to {shift:.2f} A): RELION did not read the poses as they were written")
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
    for job in sorted((folder / "Refine3D").glob("job*/")):
        status["refine"].append(refine_job(job, export))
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
        if job.get("final_resolution_angstrom") is not None:
            lines.append(f"  resolution {job['final_resolution_angstrom']:.1f} A without a mask"
                         f" (Nyquist {2 * job['pixel_angstrom']:.1f} A"
                         + (f", halves joined up to {job['halves_joined_to_angstrom']:g} A"
                            if job["halves_joined_to_angstrom"] else "") + ")")
        if job["resolution_angstrom"]:
            lines.append("  by iteration: " + "  ".join(
                f"{number}: {value:.1f}" for number, value in job["resolution_angstrom"]))
        if job["poses"]:
            lines.append("  poses against the export   particles   turn deg median/90%/max"
                         "   shift A median/90%/max   > 1 px")
        for label, poses in job["poses"].items():
            over = poses["shifted_over_one_pixel"]
            turn, shift = _three(poses["turn_deg"], 2), _three(poses["shift_angstrom"], 1)
            lines.append(f"    {label:<24}{poses['particles']:>9}   {turn:<26}{shift:<25}"
                         f"{'-' if over is None else over}")
        last = [poses for label, poses in job["poses"].items() if label != "iteration 0"]
        if last:
            poses = last[-1]
            lines.append("    by tomogram: " + "; ".join(
                f"{name} {one['particles']}: {one['turn_deg_median']:.2f} deg, "
                f"{one['shift_angstrom_median']:.1f} A"
                for name, one in poses["by_tomogram"].items()))
            fits = poses["move_against_position"]
            if any(fits):
                lines.append("    move against position: " + ", ".join(
                    f"{axis} {fit['percent']:+.2f} % (r {fit['r']:.2f})" if fit else f"{axis} -"
                    for axis, fit in zip("xyz", fits, strict=True)))
        for check in job["checks"]:
            lines.append(f"  ! {check}")
    return lines


def overview_line(status: dict[str, Any]) -> str:
    name = Path(status["export"]).name
    if not status["refine"]:
        return f"{name}: {status['particles']} particles, no Refine3D yet"
    job = status["refine"][-1]
    if job.get("final_resolution_angstrom") is not None:
        return (f"{name}: {status['particles']} particles, Refine3D finished at "
                f"{job['final_resolution_angstrom']:.1f} A")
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
