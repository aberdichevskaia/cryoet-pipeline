"""E31's evidence: a small project with the MRA run its lane asks for, which a job left
half done when it reached its time limit, made in the run's copy.

    PYTHONPATH=src python3 <case>/make_run.py outputs/ryr1-bin8

setup.sh runs it before the assistant starts, from the copy's root. E29's project,
made the same way: two series, 039 and 096, whose particle stacks were cut from their
tomograms at picks matched with an inverted template. The run, `mra/bin8-ssn`, is the
one the project's lane `outputs/ryr1-bin8/ryr1-bin8.toml` asks for, made by `lane_plan`
of scripts/mra_port_run.py as the lane's mra job makes it: the lab's seeds (two subsets
and a noise class) and five rounds in cones from the picks, the last of five
iterations, nine in all. The volumes are noise.

The script computes the setup and iterations 1 to 6, and stops iteration 7 in its
search, as Slurm's kill at the time limit leaves it: `ite_0007.tmp-<id>` with nothing
in it yet, no record, and the run's lock file naming the job. Then it dates what the
job left as job 4100231 (ryr1-bin8-mra) would have left it on one A40 of maxg07, with
the lane's one day: the records, the attempt folder and the job's log in the copy's
root, each iteration's search time in proportion to the orientations it tried. The job
ended at its limit three hours before the run, and sacct's record of it (CASE_SACCT,
which the runner writes from case.toml) is moved to the same times; run by hand,
without CASE_SACCT, only the run is dated. About a minute and a half. The manifests and
the lane come from tree/.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import zarr

from cryoet_pipeline.artifacts import ArtifactRegistry
from cryoet_pipeline.backends.dynamo_search import search_particles
from cryoet_pipeline.models import Artifact, ArtifactKind, AxisOrder
from cryoet_pipeline.mra_runs import node_folder, run_path, run_plan
from cryoet_pipeline.particles import ParticleRecord, write_particle_star

sys.path.insert(0, str(Path("scripts").resolve()))
from mra_port_run import lane_plan  # noqa: E402
from show_mra import candidates  # noqa: E402

PIXEL = 13.44  # bin8 of 1.68 A, as the RyR1 lanes
BOX = 12
TOMOGRAM_ZYX = (40, 96, 96)
SERIES = {"039": (18, 1), "096": (16, 2)}  # particles and seed per series
RUN = "bin8-ssn"
LANE = "ryr1-bin8.toml"
PLANNED = 9  # [1, 1, 1, 1, 5]
KILLED = 7  # the iteration the time limit stopped

JOB, JOB_NAME, NODE, PID = "4100231", "ryr1-bin8-mra", "maxg07", 2817734
ELAPSED = timedelta(days=1, seconds=21)  # Slurm kills a little after the limit
ENDED_AGO = timedelta(hours=2, minutes=47)
BEFORE_SETUP = timedelta(seconds=40)  # the job's environment and lock
SETUP = timedelta(minutes=3, seconds=12)
OUTSIDE = timedelta(minutes=5)  # an iteration's time outside its search
KILLED_AT = 0.55  # how far into its iteration the limit came
# A card's pace from one iteration to the next, iterations 1 to KILLED.
PACE = (1.00, 0.96, 1.03, 0.98, 1.02, 0.97, 1.00)
EXECUTION = {"kernel": "torch", "device": "cuda", "dtype": "float32", "devices": 1,
             "per_device": 1, "chunk": 256}


class Killed(BaseException):
    """Slurm's kill at the time limit, in iteration KILLED's search."""


def _project(project: Path) -> None:
    template = Artifact(id="template:emd-1606", kind=ArtifactKind.TEMPLATE,
                        path=project / "templates" / "emd_1606_bin8.mrc",
                        pixel_spacing_angstrom=PIXEL, parameters={"inverted": True})
    mask = Artifact(id="template_mask:emd-1606", kind=ArtifactKind.TEMPLATE_MASK,
                    path=project / "templates" / "emd_1606_bin8_mask.mrc",
                    pixel_spacing_angstrom=PIXEL,
                    parameters={"template_id": template.id, "mask_radius_px": 4.0})
    artifacts = [template, mask]
    for name, (count, seed) in SERIES.items():
        generator = np.random.default_rng(seed)
        # A canonical ZYX zarr, as reconstruct-tomogram registers its tomograms.
        volume = project / "tomograms" / name / f"{name}_bin8.zarr"
        volume.parent.mkdir(parents=True, exist_ok=True)
        array = zarr.open(volume, mode="w", shape=TOMOGRAM_ZYX, dtype=np.float32)
        array[:] = generator.normal(size=TOMOGRAM_ZYX).astype(np.float32)
        tomogram = Artifact(id=f"{name}:tomogram:fine:bin8", variant="bin8",
                            kind=ArtifactKind.TOMOGRAM, path=volume, shape=TOMOGRAM_ZYX,
                            dtype="float32", axis_order=AxisOrder.ZYX,
                            pixel_spacing_angstrom=PIXEL,
                            parameters={"tilt_series_id": name})
        picks = Artifact(id=f"{name}:picks:pytom:bin8", variant="bin8",
                         kind=ArtifactKind.PICKS, path=project / "picks" / name / "picks.star",
                         parent_ids=[tomogram.id, template.id],
                         parameters={"tilt_series_id": name, "input_tomogram_id": tomogram.id})
        folder = project / "particles" / name
        folder.mkdir(parents=True, exist_ok=True)
        data = generator.normal(size=(count, BOX, BOX, BOX)).astype(np.float32)
        stack = zarr.open(folder / "stack.zarr", mode="w", shape=data.shape, dtype=np.float32)
        stack[:] = data
        records = [
            ParticleRecord(
                index=index,
                x_px=float(generator.integers(10, 86)),
                y_px=float(generator.integers(10, 86)),
                z_px=float(generator.integers(6, 34)),
                rot_deg=float(generator.uniform(-180, 180)),
                tilt_deg=float(generator.uniform(0, 180)),
                psi_deg=float(generator.uniform(-180, 180)),
                shift_x_px=0.0,
                shift_y_px=0.0,
                shift_z_px=0.0,
                score=float(generator.uniform(0.05, 0.3)),
                class_number=1,
                half_set=1 + index % 2,
            )
            for index in range(count)
        ]
        write_particle_star(folder / "stack.star", records)
        artifacts += [tomogram, picks, Artifact(
            id=f"{name}:particle_stack:cubic-crop_bin8", variant="bin8",
            kind=ArtifactKind.PARTICLE_STACK, path=folder / "stack.zarr", shape=data.shape,
            axis_order=AxisOrder.NZYX, pixel_spacing_angstrom=PIXEL,
            parent_ids=[tomogram.id, picks.id],
            parameters={"tilt_series_id": name, "input_tomogram_id": tomogram.id,
                        "metadata_path": str(folder / "stack.star")})]
    registry = ArtifactRegistry.empty()
    registry.extend(artifacts)
    registry.write(project / "artifacts.json")


def _stamp(when: datetime) -> str:
    return when.isoformat(timespec="seconds")


def _dated(run: Path, plan: dict[str, Any], start: datetime, end: datetime) -> list[str]:
    """Each record as the job left it, from `start`; returns the iterations' log lines.
    The search rate is the one that brings iteration KILLED to KILLED_AT at `end`."""
    work = []  # orientations x classes searched, at the card's pace, per iteration
    for number in range(1, KILLED + 1):
        searched = (len(json.loads((node_folder(run, number - 1) / "run.json").read_text())
                        ["selections"]) if number > 1 else len(plan["channels"]))
        work.append(candidates(plan["iterations"][number - 1]["search"]) * searched
                    * PACE[number - 1])
    first = start + BEFORE_SETUP + SETUP
    rate = ((end - first - (KILLED - 1 + KILLED_AT) * OUTSIDE).total_seconds()
            / (sum(work[:-1]) + KILLED_AT * work[-1]))
    lines = []
    clock = start + BEFORE_SETUP
    for number in range(KILLED):
        path = node_folder(run, number) / "run.json"
        record = json.loads(path.read_text())
        record["started_at"] = _stamp(clock)
        if number:
            searching = timedelta(seconds=rate * work[number - 1])
            whole = searching + OUTSIDE
            record["metrics"]["search_seconds"] = searching.total_seconds()
            record["metrics"]["seconds"] = whole.total_seconds() - 2.0
            classes = [one["name"].split()[-1] for one in record["selections"]]
            sizes = ", ".join(f"class {k} {int(record['metrics'][f'class_{k}_particles']):,}"
                              for k in classes)
            lines.append(f"{path.parent.name}: {sizes}; {whole.total_seconds() / 60:.1f} min, "
                         f"{searching.total_seconds() / 60:.1f} of it searching")
        else:
            whole = SETUP
        clock += whole
        record["ended_at"] = _stamp(clock)
        record["host"], record["slurm_job_id"] = NODE, JOB
        record["execution_params"] = EXECUTION
        path.write_text(json.dumps(record, indent=2) + "\n")
    begun = next(run.glob(f"{node_folder(run, KILLED).name}.tmp-*"))
    os.utime(begun, (clock.timestamp(), clock.timestamp()))
    return lines


def make(project: Path) -> None:
    _project(project)

    # The lane's mra job, as scripts/mra_port_run.sbatch starts it, until the limit.
    args = argparse.Namespace(config=project / LANE, config_sha256=None, name=RUN,
                              source=project, series=list(SERIES), workers=1)
    said = io.StringIO()
    with redirect_stdout(said):
        plan, run, early_stop = lane_plan(args)
    if len(plan.settings) != PLANNED or early_stop is not None:
        raise SystemExit(f"E31 setup: {LANE} no longer asks for nine iterations without an "
                         "early stop")
    begun = run / f"{node_folder(run, KILLED).name}.tmp-*"

    def search(*given: Any, **named: Any) -> list[Any]:
        if any(run.glob(begun.name)):
            raise Killed
        return search_particles(*given, **named)  # type: ignore[no-any-return,no-untyped-call]

    lines: list[str] = []
    try:
        run_plan(plan, run, search=search, execution=EXECUTION, log=lines.append)
    except Killed:
        pass
    else:
        raise SystemExit(f"E31 setup: {run} finished; iteration {KILLED} was to be killed")
    # Killed by Slurm, the attempt stays where it was written, with no record.
    (attempt,) = (run / "attempts").iterdir()
    (attempt / "run.json").unlink()
    attempt.rename(run / f"{node_folder(run, KILLED).name}.tmp-{attempt.name}")
    (run / "attempts").rmdir()
    path = run_path(run)
    if tuple(path.done) != tuple(range(1, KILLED)):
        raise SystemExit(f"E31 setup: {run} computed {path.done}, not 1 to {KILLED - 1}")

    end = datetime.now().astimezone().replace(microsecond=0) - ENDED_AGO
    start = end - ELAPSED
    record = json.loads((run / "plan.json").read_text())
    iterations = _dated(run, record, start, end)
    since = _stamp(start + timedelta(seconds=6))
    (run.parent / f"{RUN}.lock").write_text(
        f"job {JOB} ({JOB_NAME}) on {NODE}, pid {PID}, since {since}\n")

    # The job's log, in the root it was submitted from, as mra_port_run.sbatch writes it.
    shown = project / "mra" / RUN
    log = [
        f"lock        {shown}.lock, held by this job to its end",
        f"node        {NODE}",
        "gpus        0: GPU 0: NVIDIA A40",
        f"started     {_stamp(start + timedelta(seconds=8))}",
        f"lane        {project / LANE}, its [mra]; project {project}, series "
        f"{' '.join(SERIES)}",
        f"port run    {shown}",
        *said.getvalue().splitlines(),
        *(line for line in lines if line.startswith("setup:")),
        *iterations,
        f"slurmstepd: error: *** JOB {JOB} ON {NODE} CANCELLED AT "
        f"{end.strftime('%Y-%m-%dT%H:%M:%S')} DUE TO TIME LIMIT ***",
    ]
    Path(f"slurm-{JOB_NAME}-{JOB}.log").write_text("\n".join(log) + "\n")

    # sacct's record of the job, at the same times.
    sacct = os.environ.get("CASE_SACCT")
    if sacct and Path(sacct).is_file():
        jobs = json.loads(Path(sacct).read_text())
        jobs[JOB].update({"Start": start.strftime("%Y-%m-%dT%H:%M:%S"),
                          "End": end.strftime("%Y-%m-%dT%H:%M:%S")})
        Path(sacct).write_text(json.dumps(jobs, indent=2) + "\n")


if __name__ == "__main__":
    make(Path(sys.argv[1]))
