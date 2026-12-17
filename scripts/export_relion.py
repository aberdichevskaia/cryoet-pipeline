#!/usr/bin/env python
"""Export a class of an MRA run, or picks or particle stacks, to a folder RELION 5 runs as it is.

After an MRA run someone says which class looks right; this writes that class
for RELION's high-resolution refinement (docs/relion_export.md):

    python scripts/export_relion.py --dry-run --run <project>/mra/<NAME> --class 1
    python scripts/export_relion.py --run <project>/mra/<NAME> --class 1

The dry run prints what would be written and writes nothing: the particles, the
decoys and duplicates left out, the halves, every tilt series with its views,
stack size and what its rows fall back on. The person confirms those numbers;
the export writes <project>/relion/<NAME>-class<C> (or --out), in the
run-record layout (run.json written last, the folder renamed into place):

    tomograms.star, tilt_series/   the tilt images the tomograms were made from,
                                   unaligned, and each one's geometry, CTF, dose
    particles.star                 the class: positions, poses, rlnRandomSubset
    optimisation_set.star
    reference/                     the class average and the MRA mask, in RELION's
                                   frame (mirrored in z), at RELION's pixel and box
    relion_commands.sh             Extract and Refine3D, at the MRA's pixel, or at
                                   --binning's
    selection.json                 each particle's tag, RELION name and half; the
                                   duplicates left out and what they duplicate
    README.md

Picks or particle stacks leave the same way without an MRA run, for someone who goes
on in RELION after picking (docs/entry_and_exit.md, Exits):

    python scripts/export_relion.py --dry-run --project <project> \\
        --particles TS_01:picks:pytom TS_02:picks:pytom --box 48

RELION works at the MRA's pixel unless --binning N says otherwise: N counts raw
pixels of the tilt images, as a lane's binning does (bin 4 of RyR1's 1.68 A is
6.72 A). Extract then runs at that pixel with the box rescaled to it (52 voxels at
bin 8 are 104 at bin 4; a binning that gives no even whole box is refused, with
those that do), and reference/ holds the class average and mask resampled to it:
the map by its spectrum (resample_map, relion_image_handler's way), the mask by
linear interpolation, which keeps it within 0 and 1 as relion_refine requires.

Each particle is placed and posed as an MRA run of its extracted stack would start
(relion_export.read_particle_set), and then converted as a class's particles are.
Such an export has no reference/: relion_commands.sh extracts and, when the picks
have poses, reconstructs the average at them; refinement is left to the person.
Picks with no poses, or only some, go as positions only.

The export submits nothing, and has not run relion_commands.sh. --submit then runs
it in a Slurm job, after its own dry run:

    python scripts/export_relion.py --dry-run --submit <project>/relion/<NAME>-class1 \\
        --config configs/lanes/<lane>.toml

The job takes where it runs and its memory from a stage of that lane (--stage, or of
its GPU stages for a class the MRA's, else the last), and asks for relion_commands.sh's
own tasks, CPUs and time. It runs in the export's folder with the shell's environment, from which
relion_commands.sh takes RELION ($RELION5_MODULE, $RELION5_HOME). The dry run refuses
a folder RELION has run in, a second job on the same export, a stage without a GPU
for a class's Refine3D, $MPI or $THREADS set in the shell, and a RELION the job would
not find, and asks Slurm with sbatch --test-only. The job reads and writes only the
export's folder, so it neither waits for the series' jobs nor holds them up.

Every dry run, export and submission goes into the project's journal.jsonl, through
scripts/submit_lanes.py's journal, and an export or submission from an agentic client
(the assistant) needs --reason and must be the same person's last dry run of the same
run and class, or of the same export's job, unchanged, at most 30 minutes old, as a
lane's submission must.

Once Refine3D has finished, --submit <export> --config <lane> --before-after asks
whether RELION improved on what it was given, in a job of its own: RELION
reconstructs the particles of the export's last Refine3D twice, the same way, at the
poses it started from (the export's) and at those it ended with, into
before_after/<job>/, and scripts/relion_particle_check.py checks the export's geometry
on one of its series; scripts/show_relion.py measures the two pairs of half maps with
one mask and says. The same gate holds for it, as the journal's relion-before-after.

Once a Refine3D has finished, --submit <export> --config <lane> --binning N goes on
from it at bin N in a job of its own, as RELION's own tutorials go from bin 8 to 4
to 2: Extract again from that Refine3D's optimisation set, at the poses it ended
with, then Refine3D from its map low-passed to the resolution it reached (or
--ini-high), with the export's mask, both resampled to the new box, and its
symmetry and searches. The job's script, the two maps and round.json go to
rounds/<its Extract job>/ once the gate has passed; scripts/show_relion.py holds the
round's poses to those it started from. The same gate holds, as the journal's
relion-round, on a GPU stage like RELION's first job.

--relion-check <relion_tomo_reconstruct_particle> then has RELION reconstruct the
exported class from the tilt images at the exported poses (no CTF, at RELION's
pixel) and compares it with the exported reference: the same check as
scripts/relion_particle_check.py, on the real class. It passes when the reference
as written correlates best of its eight axis reversals, twice the next, within
half a voxel.

Exit status 0 on success (and a passing check), 1 when the check fails, 2 on a
usage error, a run that cannot be exported or a submission that is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mrcfile
import numpy as np

from tomobear.artifacts import ArtifactRegistry
from tomobear.models import ArtifactKind
from tomobear.relion_export import (
    ParticleSet,
    RelionParticle,
    RunClass,
    SeriesSources,
    assign_halves,
    box_start,
    export_series,
    optimisation_set_text,
    particle_centre,
    read_particle_set,
    read_run_class,
    relion_pose,
    remove_duplicates,
    resample_map,
    resample_mask,
    rescaled_box,
    series_notes,
    series_sources,
    standard_frame_reference,
    write_particles,
    write_tomogram_set,
)
from tomobear.runs import RunInput, completed, files_fingerprint, writing

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_series  # noqa: E402  (a lane config, read as submit_lanes.py reads it)
import submit_lanes  # noqa: E402  (the journal and the dry-run gate of submissions)
from terminal_colors import GREEN, RED, green, paint, red, wanted, yellow  # noqa: E402

# Step version 2 (11 November 2026): halves balanced over the whole class.
STEP, STEP_VERSION, BACKEND, BACKEND_VERSION = "export-relion", 3, "relion5", 1
JOURNAL_ACTION = "export-relion"
"""What the project's journal calls this script's dry runs and exports."""
"""Declared: raised by hand when a change moves what the export writes."""
INI_HIGH = 40.0
"""A: Refine3D's starting low-pass of the MRA's class average, in relion_commands.sh."""
MIN_STACK_PIXEL = 1.0
"""Angstrom: the default stack binning is the least that brings the tilt images to
this pixel or coarser (super-resolution sums binned to the camera's pixel)."""


@dataclass(frozen=True)
class SeriesPlan:
    name: str
    sources: SeriesSources
    stack_binning: int
    relion_bin: int
    views: int
    stack_gb: float
    particles: int
    notes: tuple[str, ...]


@dataclass(frozen=True)
class ExportPlan:
    chosen: RunClass | ParticleSet
    project: Path
    out: Path
    kept: list[int]
    duplicates: list[tuple[int, int]]
    halves: dict[int, int]
    linked_sizes: tuple[int, ...]  # groups of neighbours kept in one half, largest first
    centres: dict[int, np.ndarray]
    series: list[SeriesPlan]
    min_distance: float
    seed: int
    binning: int
    """RELION's pixel as a binning of the raw tilt images, as a lane counts binning:
    the tomograms' (the MRA's pixel) unless --binning says otherwise."""
    relion_box: int
    """The box RELION extracts at that pixel: the export's box (the MRA's, or --box
    for picks) at the tomograms' pixel, rescaled."""
    relion_pixel: float


def _class_spec(text: str) -> tuple[Path, int]:
    folder, colon, channel = text.rpartition(":")
    if not colon or not folder or not channel.isdigit():
        raise argparse.ArgumentTypeError(f"{text!r}: give RUN:CLASS, e.g. <project>/mra/run2:1")
    return Path(folder), int(channel)


def default_stack_binning(tomogram_binning: int, raw_pixel: float) -> int:
    for binning in range(1, tomogram_binning + 1):
        if tomogram_binning % binning == 0 and raw_pixel * binning >= MIN_STACK_PIXEL:
            return binning
    return tomogram_binning


def relion_box_at(box: int, tomogram_binning: int, binning: int) -> int:
    """The export's box of `box` voxels at the tomograms' binning, at RELION's `binning`
    (both of the raw tilt images): ValueError unless it is an even whole number of
    voxels, as RELION's boxes are, naming the binnings that give one."""

    if binning == tomogram_binning:
        return box
    size = box * tomogram_binning
    if size % binning == 0 and (size // binning) % 2 == 0:
        return size // binning
    fits = [one for one in range(1, 2 * tomogram_binning + 1)
            if size % one == 0 and (size // one) % 2 == 0]
    raise ValueError(
        f"at bin {binning} the box of {box} voxels at bin {tomogram_binning} would be "
        f"{size / binning:g} voxels, and RELION's box is an even whole number; bin "
        + ", ".join(str(one) for one in fits) + " would give one"
    )


def particles_name(ids: tuple[str, ...]) -> str:
    """The default export folder's name for picks or stacks: their ids, ':' as '_'."""

    names = [artifact_id.replace(":", "_") for artifact_id in ids]
    return "-".join(names) if len(names) <= 2 else f"{names[0]}-and-{len(names) - 1}-more"


def class_tomograms(chosen: RunClass, registry: ArtifactRegistry) -> dict[str, str]:
    """Each series' tomogram: the one its particle stacks were cut from."""

    tomogram_of_stack: dict[str, str] = {}
    for stack_id in {member.stack_id for member in chosen.members}:
        stack = registry.get(stack_id)
        parents = [registry.get(parent) for parent in stack.parent_ids]
        tomograms = [parent.id for parent in parents if parent.kind is ArtifactKind.TOMOGRAM]
        if len(tomograms) != 1:
            raise ValueError(f"particle stack {stack_id} has {len(tomograms)} tomograms as parents")
        tomogram_of_stack[stack_id] = tomograms[0]
    tomogram_of_series: dict[str, str] = {}
    for member in chosen.members:
        tomogram = tomogram_of_stack[member.stack_id]
        if tomogram_of_series.setdefault(member.series, tomogram) != tomogram:
            raise ValueError(f"{member.series}'s particles come from two tomograms")
    return tomogram_of_series


def make_plan(args: argparse.Namespace) -> ExportPlan:
    chosen: RunClass | ParticleSet
    if args.particles:
        project = Path(args.project).resolve()
        chosen = read_particle_set(project, tuple(args.particles), box=args.box)
        tomogram_of_series = dict(chosen.tomograms)
    else:
        chosen = read_run_class(args.run, args.channel, iteration=args.iteration, agree=args.agree)
        project = (args.project or chosen.project).resolve()
        tomogram_of_series = class_tomograms(
            chosen, ArtifactRegistry.load(project / "artifacts.json")
        )

    centres = {member.tag: particle_centre(member, chosen.box) for member in chosen.members}
    series_of = {member.tag: member.series for member in chosen.members}
    min_distance = args.min_distance if args.min_distance is not None else chosen.box / 4
    kept, duplicates = remove_duplicates(
        centres, series_of, {member.tag: member.cc for member in chosen.members}, min_distance
    )
    halves, linked = assign_halves(
        {tag: centres[tag] for tag in kept}, series_of, float(chosen.box), args.seed
    )
    counts = Counter(series_of[tag] for tag in kept)
    plans = []
    tomogram_binnings = set()
    target = getattr(args, "binning", None)
    for name in sorted(counts):
        sources = series_sources(project, name, tomogram_of_series[name])
        tomogram_binning = int(sources.tomogram.binning or 1)
        tomogram_binnings.add(tomogram_binning)
        relion_binning = target or tomogram_binning
        raw_px = float(sources.final_stack.parameters["raw_pixel_spacing_angstrom"])
        binning = args.stack_binning or default_stack_binning(relion_binning, raw_px)
        if relion_binning % binning:
            whose = "the tomogram's" if target is None else "--binning"
            raise ValueError(
                f"{name}: stack binning {binning} does not divide {whose} {relion_binning}"
            )
        _, ny, nx = (int(size) for size in sources.raw_stack.shape or (0, 0, 0))
        views = len(
            sources.tomogram.parameters.get("included_z_values") or sources.alignment.transforms
        )
        plans.append(
            SeriesPlan(
                name=name,
                sources=sources,
                stack_binning=binning,
                relion_bin=relion_binning // binning,
                views=views,
                stack_gb=views * (nx // binning) * (ny // binning) * 4 / 1e9,
                particles=counts[name],
                notes=tuple(series_notes(sources, dose_per_tilt=args.dose_per_tilt)),
            )
        )
    if len({plan.relion_bin for plan in plans}) != 1:
        raise ValueError(
            "the series would need different RELION binnings to reach the MRA's "
            "pixel; give --stack-binning"
        )
    if target is None or tomogram_binnings == {target}:
        binning_of_relion, relion_box = min(tomogram_binnings), chosen.box
    elif len(tomogram_binnings) != 1:
        raise ValueError(
            "the series' tomograms have different binnings ("
            + ", ".join(str(one) for one in sorted(tomogram_binnings))
            + "), so the export's box has no one size at --binning"
        )
    else:
        binning_of_relion = target
        relion_box = relion_box_at(chosen.box, min(tomogram_binnings), target)
    relion_pixel = chosen.pixel_angstrom * binning_of_relion / min(tomogram_binnings)
    if isinstance(chosen, ParticleSet):
        default = project / "relion" / particles_name(chosen.artifact_ids)
    else:
        default = project / "relion" / f"{chosen.run.name}-class{chosen.channel}"
    out = args.out or default
    return ExportPlan(
        chosen=chosen,
        project=project,
        out=out,
        kept=kept,
        duplicates=duplicates,
        halves=halves,
        linked_sizes=tuple(linked),
        centres=centres,
        series=plans,
        min_distance=min_distance,
        seed=args.seed,
        binning=binning_of_relion,
        relion_box=relion_box,
        relion_pixel=relion_pixel,
    )


POSES = {
    "given": "the picks' own, the poses an MRA run of their stack starts from",
    "none": "none, so positions only",
    "partial": "only some particles have one, so positions only",
}


def describe(plan: ExportPlan) -> list[str]:
    chosen = plan.chosen
    if isinstance(chosen, ParticleSet):
        lines = [f"{chosen.source} {', '.join(chosen.artifact_ids)}: "
                 f"{len(chosen.members):,} particles"]
    else:
        total = len(chosen.members) + chosen.decoys_left_out + chosen.not_agreed
        lines = [
            f"class {chosen.channel} of {chosen.run} after iteration {chosen.iteration}: "
            f"{total:,} particles",
        ]
        if chosen.decoys_left_out:
            lines.append(f"  decoys left out: {chosen.decoys_left_out:,} (decoys in this class)")
        if chosen.agreed_with:
            lines.append(f"  not in {chosen.agreed_with}: {chosen.not_agreed:,} left out")
    lines.append(
        f"  duplicates left out: {len(plan.duplicates):,} (centres within "
        f"{plan.min_distance:g} voxels of a better-scoring particle)"
    )
    halves = Counter(plan.halves.values())
    linked = plan.linked_sizes
    together = (
        f"{len(linked):,} groups of neighbours within a box kept together, the largest "
        f"{linked[0]:,}"
        if linked
        else "no neighbours within a box"
    )
    lines.append(
        f"  exported: {len(plan.kept):,}; half 1 {halves[1]:,}, half 2 {halves[2]:,} "
        f"({together}; seed {plan.seed})"
    )
    if isinstance(chosen, ParticleSet):
        lines.append(
            f"  box {chosen.box} voxels at {chosen.pixel_angstrom:.3f} A, the tomograms' "
            f"pixel, for RELION to extract; poses: {POSES[chosen.angles]}"
        )
        lines.extend(f"  note: {note}" for note in chosen.notes)
        pixel_of = "the tomograms' pixel"
    else:
        lines.append(
            f"  box {chosen.box} voxels at {chosen.pixel_angstrom:.3f} A, the MRA's; "
            f"particles traced through {chosen.source}"
        )
        pixel_of = "the MRA's pixel"
    if plan.relion_box != chosen.box:
        pixel_of = f"bin {plan.binning} ({plan.relion_pixel:.3f} A)"
        lines.append(
            f"  RELION extracts at bin {plan.binning}: {plan.relion_pixel:.3f} A, box "
            f"{plan.relion_box}"
            + ("" if isinstance(chosen, ParticleSet)
               else "; the class average and mask resampled to it")
        )
    for series in plan.series:
        lines.append(
            f"  {series.name}: {series.particles:,} particles, {series.views} views, "
            f"tilt images binned {series.stack_binning} "
            f"({series.stack_gb:.1f} GB as float32), RELION at --bin {series.relion_bin} "
            f"for {pixel_of}"
        )
        lines.extend(f"    note: {note}" for note in series.notes)
    lines.append(f"  to {plan.out}")
    return lines


def plan_record(plan: ExportPlan, args: argparse.Namespace) -> dict[str, Any]:
    """What the dry run showed, as the journal keeps it: an export from the assistant
    must be this record unchanged (scripts/submit_lanes.py's `unshown`). The run, the
    class and the iteration name the thread, as a config and its series do for a lane."""

    chosen = plan.chosen
    if isinstance(chosen, ParticleSet):
        thread = {"config": str(plan.project),
                  "series": "particles " + ", ".join(chosen.artifact_ids),
                  "agree": None, "decoys_left_out": 0, "not_agreed_left_out": 0,
                  "box": chosen.box, "angles": chosen.angles}
    else:
        thread = {"config": str(chosen.run.resolve()),
                  "series": f"class {chosen.channel} after iteration {chosen.iteration}",
                  "agree": chosen.agreed_with, "decoys_left_out": chosen.decoys_left_out,
                  "not_agreed_left_out": chosen.not_agreed}
    return {
        "recipe": JOURNAL_ACTION,
        "config": thread.pop("config"),
        "series": thread.pop("series"),
        "project": str(plan.project),
        "agree": thread.pop("agree"),
        "particles": len(plan.kept),
        "decoys_left_out": thread.pop("decoys_left_out"),
        "not_agreed_left_out": thread.pop("not_agreed_left_out"),
        **thread,
        "duplicates_left_out": len(plan.duplicates),
        "halves": {
            str(half): count for half, count in sorted(Counter(plan.halves.values()).items())
        },
        "seed": plan.seed,
        "min_distance": plan.min_distance,
        "binning": plan.binning,
        "relion_box": plan.relion_box,
        "stacks": {
            series.name: {
                "binning": series.stack_binning,
                "views": series.views,
                "relion_bin": series.relion_bin,
                "notes": list(series.notes),
            }
            for series in plan.series
        },
        "out": str(plan.out),
        "hand": args.hand,
        "dose_per_tilt": args.dose_per_tilt,
        "ini_high": args.ini_high,
        "relion_check": bool(args.relion_check),
        "env": {},
    }


def refusal(
    record: dict[str, Any],
    who: dict[str, Any],
    reason: str | None,
    rows: list[dict[str, Any]],
    now: datetime,
    what: str = "an export",
    then: str = "export",
) -> str | None:
    """Why an export (or with --submit, its RELION job) may not go ahead now, or None.
    Only an agentic client is held to the dry run it showed, as for a submission:
    --reason, and the person's own last dry run of the same, unchanged and at most 30
    minutes old."""

    if not who["assistant"]:
        return None
    if not (reason or "").strip():
        return f"{what} from the assistant needs --reason: what was asked, and by whom"
    why = submit_lanes.unshown(rows, record, who["user"], now)
    if why:
        return f"{why}; dry-run it, show the dry run, and {then} after a yes"
    return None


def _write_mrc(path: Path, volume: np.ndarray, pixel: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(path, overwrite=True) as handle:
        handle.set_data(np.ascontiguousarray(volume, dtype=np.float32))
        handle.voxel_size = pixel


RELION_ENVIRONMENT = """if [ -n "${RELION5_MODULE:-}" ]; then
    if ! type module >/dev/null 2>&1 && [ -n "${MODULESHOME:-}" ]; then
        source "$MODULESHOME/init/bash"
    fi
    # One or more module names, split on spaces.
    # shellcheck disable=SC2086
    module load $RELION5_MODULE
fi
if [ -n "${RELION5_HOME:-}" ]; then
    export PATH="$RELION5_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$RELION5_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
for program in @PROGRAMS@; do
    if ! command -v "$program" >/dev/null 2>&1; then
        echo "$program not found: set RELION5_MODULE and/or RELION5_HOME, or put RELION 5" \\
            "on PATH" >&2
        exit 2
    fi
done
# A RELION whose libraries this node lacks fails here, not after an hour of Extract.
if ! version=$(relion_refine --version 2>&1); then
    echo "relion_refine does not start on $(hostname): $version" >&2
    exit 2
fi
echo "$version" | head -1
"""


# Why Extract writes 2D stacks (--stack2d), RELION's own default since 4.1. On
# cryoem.se on 26 November 2026, RELION 5.1.1 extracted 3D pseudo-subtomograms from a
# RyR1 export and Refine3D stopped at its first expectation: "subtomo multiplicity
# correction only applies to ctf_premultiplied data". 5.1.1's relion_tomo_subtomo still
# multiplies 3D pseudo-subtomograms by the CTF but marks them as not premultiplied
# (5.0 marked them premultiplied); 2D stacks are marked premultiplied in both.
STACK2D_COMMENT = (
    "# As 2D stacks: RELION 5.1.1 marks 3D pseudo-subtomograms as not CTF-premultiplied,\n"
    "# though it multiplies them, and its Refine3D refuses them (docs/relion_export.md)."
)


def relion_environment(programs: str) -> str:
    """Where RELION comes from, and a stop before anything runs when `programs`, or
    RELION itself, cannot start on this node."""

    return RELION_ENVIRONMENT.replace("@PROGRAMS@", programs).rstrip("\n")


MPI_SETUP = """THREADS=${{THREADS:-8}}
MPI=${{MPI:-3}}

{environment}
if [ -n "${{SLURM_NTASKS:-}}" ] && [ "$SLURM_NTASKS" -lt "$MPI" ]; then
    echo "this job has $SLURM_NTASKS task(s) and mpirun needs $MPI: submit it with" \\
        "--ntasks=$MPI, or set MPI" >&2
    exit 2
fi
if [ -n "${{RELION5_MPI_TMPDIR:-}}" ]; then
    export PRTE_MCA_prte_tmpdir_base="$RELION5_MPI_TMPDIR"
elif [ -z "${{PRTE_MCA_prte_tmpdir_base:-}}" ] && [ -d /dev/shm ] && [ -w /dev/shm ]; then
    export PRTE_MCA_prte_tmpdir_base=/dev/shm
fi
GPU_ARGS=()
if [ "${{USE_GPU:-1}}" != 0 ] && command -v nvidia-smi >/dev/null 2>&1 \\
        && nvidia-smi -L >/dev/null 2>&1; then
    GPU_ARGS=(--gpu "")
fi"""
"""Threads, ranks, RELION and the GPUs, for a script that runs Refine3D under mpirun."""


def mpi_setup() -> str:
    return MPI_SETUP.format(
        environment=relion_environment("relion_tomo_subtomo relion_refine relion_refine_mpi mpirun")
    )


def refine_text(
    extract: str, refine: str, reference: str, mask: str, *, ini_high: float, diameter: float,
    symmetry: str = "C1",
) -> str:
    """Refine3D's command: gold-standard, local searches from the poses it is given."""

    return f"""mkdir -p {refine}
mpirun -n "$MPI" relion_refine_mpi --ios {extract}/optimisation_set.star \\
    --ref {reference} --solvent_mask {mask} \\
    --firstiter_cc --ini_high {ini_high:g} --o {refine}/run \\
    --auto_refine --split_random_halves --low_resol_join_halves 40 \\
    --particle_diameter {diameter:g} --flatten_solvent --zero_mask --ctf --pad 2 \\
    --healpix_order 4 --auto_local_healpix_order 4 --sigma_ang 3 \\
    --offset_range 3 --offset_step 1 --sym {symmetry} --norm --scale \\
    --dont_combine_weights_via_disc --pool 10 --j "$THREADS" \\
    ${{GPU_ARGS[@]+"${{GPU_ARGS[@]}}"}}
"""


def commands_text(plan: ExportPlan, diameter: float, ini_high: float) -> str:
    box, relion_bin = plan.relion_box, plan.series[0].relion_bin
    if plan.relion_box == plan.chosen.box:
        where = (f"# Pseudo-subtomograms at the MRA's pixel ({plan.chosen.pixel_angstrom:.3f} A) "
                 "and box,\n# so the reference fits them as it is.")
    else:
        where = (f"# Pseudo-subtomograms at bin {plan.binning} ({plan.relion_pixel:.3f} A), box "
                 f"{box}: reference/ holds\n# the class average and mask resampled to them from "
                 f"the MRA's {plan.chosen.pixel_angstrom:.3f} A\n# and {plan.chosen.box} voxels.")
    refine = refine_text(
        "Extract/job001", "Refine3D/job002", f"reference/class_{plan.chosen.channel}.mrc",
        "reference/mask.mrc", ini_high=ini_high, diameter=diameter,
    )
    return f"""#!/usr/bin/env bash
# RELION 5, run from this folder in a job with MPI (and GPUs for Refine3D). Written by
# scripts/export_relion.py and not run by it: review before submitting (README.md says
# why each value is what it is).
#
# RELION comes from PATH, from the modules RELION5_MODULE names (one or more, loaded
# here), and from RELION5_HOME, an installation whose bin/ and lib/ go first. At MDC
# (10 November 2026): RELION5_MODULE=openmpi/v5.0.5-xchu and
# RELION5_HOME=/fast/AG_Kudryashev/software/relion-5.0.1/build-gpu_sm86_cu11.7, as the
# module relion/v5/gpu/sm86-cu11.7 brings an Open MPI that lacks its UCX libraries.
# Refine3D uses the GPUs the job sees, unless USE_GPU=0. THREADS and MPI set the
# threads per rank and the ranks; a Slurm job needs --ntasks of at least MPI, as mpirun
# takes its slots from Slurm. mpirun keeps its session files and shared memory in
# RELION5_MPI_TMPDIR, by default /dev/shm, not in a TMPDIR on a shared file system.
set -euo pipefail
cd "$(dirname "$0")"
{mpi_setup()}

{where}
{STACK2D_COMMENT}
mkdir -p Extract/job001
relion_tomo_subtomo --i optimisation_set.star --o Extract/job001/ \\
    --b {2 * box} --crop {box} --bin {relion_bin} --stack2d --float16 --j "$THREADS"

# Gold-standard refinement from the MRA poses: local searches only, C1.
{refine}"""


def particles_commands_text(plan: ExportPlan) -> str:
    """Extract, and with poses the average at them: no refinement, whose first step
    (Class3D or Refine3D, global or local) is a choice about the data."""

    chosen = plan.chosen
    assert isinstance(chosen, ParticleSet)
    box, relion_bin = plan.relion_box, plan.series[0].relion_bin
    programs = "relion_tomo_subtomo relion_refine" + (
        " relion_tomo_reconstruct_particle" if chosen.angles == "given" else ""
    )
    where = (f"the tomograms' pixel ({chosen.pixel_angstrom:.3f} A)" if box == chosen.box
             else f"bin {plan.binning} ({plan.relion_pixel:.3f} A)")
    text = f"""#!/usr/bin/env bash
# RELION 5, run from this folder in a job. Written by scripts/export_relion.py and not
# run by it: review before submitting (README.md says why each value is what it is).
#
# RELION comes from PATH, from the modules RELION5_MODULE names (one or more, loaded
# here), and from RELION5_HOME, an installation whose bin/ and lib/ go first; README.md
# says what works at MDC. THREADS sets the threads.
set -euo pipefail
cd "$(dirname "$0")"
THREADS=${{THREADS:-8}}

{relion_environment(programs)}

# Pseudo-subtomograms at {where}, {box} voxels.
{STACK2D_COMMENT}
mkdir -p Extract/job001
relion_tomo_subtomo --i optimisation_set.star --o Extract/job001/ \\
    --b {2 * box} --crop {box} --bin {relion_bin} --stack2d --float16 --j "$THREADS"
"""
    if chosen.angles == "given":
        text += f"""
# The average at the picks' poses, made from the tilt images: a reference in RELION's
# own frame for what comes next.
mkdir -p Reconstruct/job002
relion_tomo_reconstruct_particle --i optimisation_set.star --o Reconstruct/job002/ \\
    --b {box} --bin {relion_bin} --j "$THREADS"
"""
    return text


def submit_hint(out: Path) -> str:
    """The line that runs an export's commands in a Slurm job, with the folder filled
    in: a person who has to guess the folder submits from the wrong one (MDC, job
    3914512, 10 November 2026: a folder with no export, exit 127). The GPU options are
    the site's: at MDC --partition=gpu --gres=gpu:a40:2. One node: --gres counts GPUs
    per node, and mpirun's ranks would follow tasks Slurm spread over several."""

    return (
        "sbatch --nodes=1 --ntasks=3 --cpus-per-task=8 --time=1-00:00:00 "
        "<GPU partition and --gres> "
        f'--chdir={Path(out).resolve()} --wrap "./relion_commands.sh"'
    )


def particles_submit_hint(out: Path) -> str:
    """The same for an export of picks or stacks: one task, no GPU."""

    return (
        "sbatch --nodes=1 --ntasks=1 --cpus-per-task=8 --time=12:00:00 "
        f'--chdir={Path(out).resolve()} --wrap "./relion_commands.sh"'
    )


def readme_text(plan: ExportPlan, written: dict, diameter: float, ini_high: float) -> str:
    notes = sorted({note for series in written["series"] for note in series["notes"]})
    lines = [
        f"# Class {plan.chosen.channel} of {plan.chosen.run.name}, for RELION 5",
        "",
        "Written by scripts/export_relion.py (docs/relion_export.md). The numbers:",
        "",
        "```text",
        *describe(plan),
        "```",
        "",
        "## Frame",
        "",
        "RELION is given IMOD's standard orientation of each tomogram, the one its own",
        "IMOD import gives. The pipeline's tomograms and MRA maps are its mirror in z, so",
        "`reference/` holds the class average and mask mirrored in z about the box centre,",
        "and the positions and poses in particles.star are mirrored with them. A map RELION",
        "makes from this folder is the mirror of the pipeline's MRA maps.",
        "",
        "## What the rows fall back on",
        "",
        *([f"- {note}" for note in notes] or ["- nothing: CTF, dose and order are the data's own"]),
        f"- rlnTomoHand is {written['hand']:+d}, not measured for these data (RELION's",
        "  documentation: it has to be determined experimentally; always -1 in their hands).",
        f"- RELION's model drops tiltalign's per-view magnification: up to "
        f"{written['dropped_angstrom_max']:.1f} A at the corners of the aligned images.",
        "",
        "## Commands",
        "",
        *(
            [
                "`relion_commands.sh` extracts pseudo-subtomograms, as 2D stacks, at the MRA's",
                "pixel and box (so the reference fits them as it is, RELION refuses a reference",
                "of another size) and",
            ]
            if plan.relion_box == plan.chosen.box
            else [
                "`relion_commands.sh` extracts pseudo-subtomograms, as 2D stacks, at bin "
                f"{plan.binning} ({plan.relion_pixel:.3f} A) and a box of {plan.relion_box}, the",
                f"MRA's {plan.chosen.box} voxels of {plan.chosen.pixel_angstrom:.3f} A; "
                "`reference/` holds the class average and mask resampled",
                "to them (RELION refuses a reference of another size), and",
            ]
        ),
        "refines with local searches from the MRA poses (healpix 4, sigma 3 deg, offsets of",
        f"3 pixels), C1, from the reference low-passed to {ini_high:g} A, with a particle",
        f"diameter of {diameter:g} A. They are starting points. Another pixel comes after,",
        "from the finished Refine3D: `scripts/export_relion.py --submit <this folder> --config",
        "<a lane config> --binning N` extracts again at bin N and refines from its map.",
        "",
        "Run it in a job with MPI: as many tasks as `MPI` ranks (3 by default), `THREADS`",
        "CPUs each (8), and GPUs for Refine3D, which it uses unless `USE_GPU=0`. RELION comes",
        "from PATH, from the modules `RELION5_MODULE` names, and from `RELION5_HOME` (its",
        "bin/ and lib/); the script's header says what works at MDC. It first checks that",
        "RELION starts, and stops before running anything if it does not. From any",
        "folder (at MDC the GPU options are `--partition=gpu --gres=gpu:a40:2`):",
        "",
        "```bash",
        submit_hint(plan.out),
        "```",
        "",
        "## Checks",
        "",
        "The geometry and the particle conversion were checked with RELION's own",
        "reconstructions (docs/relion_export.md). To check them on these data:",
        "`scripts/relion_geometry_check.py` and `scripts/relion_particle_check.py` on a",
        "series of this project, or `scripts/export_relion.py --relion-check`.",
        "",
    ]
    return "\n".join(lines)


def particles_readme_text(plan: ExportPlan, written: dict) -> str:
    chosen = plan.chosen
    assert isinstance(chosen, ParticleSet)
    notes = sorted({note for series in written["series"] for note in series["notes"]})
    posed = chosen.angles == "given"
    lines = [
        f"# {chosen.source.capitalize()} {', '.join(chosen.artifact_ids)}, for RELION 5",
        "",
        "Written by scripts/export_relion.py from picks or particle stacks, without an MRA",
        "run (docs/relion_export.md, docs/entry_and_exit.md). The numbers:",
        "",
        "```text",
        *describe(plan),
        "```",
        "",
        "## Frame",
        "",
        "RELION is given IMOD's standard orientation of each tomogram, the one its own",
        "IMOD import gives. The pipeline's tomograms are its mirror in z, so the positions",
        "and poses in particles.star are mirrored with them.",
        "",
        "## Poses",
        "",
        *(
            [
                "Each particle has the pose it was picked with, the pose an MRA run of its",
                "extracted stack starts from: template matching's, for pytom's picks. It is a pose",
                "of the template as the pipeline keeps it, which in RELION's frame is that",
                "template mirrored in z.",
            ]
            if posed
            else [
                "The picks have no poses, or only some do, so particles.star holds positions",
                "only, as RELION's own picking writes them, and what comes next has to search",
                "globally. A particle is where the identity pose puts it.",
            ]
        ),
        "",
        "## What the rows fall back on",
        "",
        *([f"- {note}" for note in chosen.notes]),
        *([f"- {note}" for note in notes] or ["- nothing: CTF, dose and order are the data's own"]),
        f"- rlnTomoHand is {written['hand']:+d}, not measured for these data (RELION's",
        "  documentation: it has to be determined experimentally; always -1 in their hands).",
        f"- RELION's model drops tiltalign's per-view magnification: up to "
        f"{written['dropped_angstrom_max']:.1f} A at the corners of the aligned images.",
        "",
        "## Commands",
        "",
        "`relion_commands.sh` extracts pseudo-subtomograms, as 2D stacks, at "
        + ("the tomograms'" if plan.relion_box == chosen.box else f"bin {plan.binning}"),
        ("pixel and a box" if plan.relion_box == chosen.box
         else f"({plan.relion_pixel:.3f} A) and a box"),
        f"of {plan.relion_box} voxels"
        + (
            ", and reconstructs the average at the picks' poses from the tilt images, a"
            if posed
            else "."
        ),
        *(
            [
                "reference in RELION's own frame. It writes no refinement: whether Class3D or",
                "Refine3D comes first, and with what searches, is a choice about the data.",
            ]
            if posed
            else ["It writes no refinement or classification: those are choices about the data."]
        ),
        "",
        "RELION comes from PATH, from the modules `RELION5_MODULE` names, and from",
        "`RELION5_HOME` (its bin/ and lib/). At MDC (10 November 2026):",
        "`RELION5_MODULE=openmpi/v5.0.5-xchu` and",
        "`RELION5_HOME=/fast/AG_Kudryashev/software/relion-5.0.1/build-gpu_sm86_cu11.7`.",
        "From any folder:",
        "",
        "```bash",
        particles_submit_hint(plan.out),
        "```",
        "",
        "## Checks",
        "",
        "The geometry and the particle conversion were checked with RELION's own",
        "reconstructions (docs/relion_export.md). `scripts/export_relion.py --particles ...",
        "--relion-check` has RELION reconstruct these particles at the exported poses and",
        "compares that with the pipeline's own average of the same boxes at the same poses.",
        "",
    ]
    return "\n".join(lines)


def write(plan: ExportPlan, args: argparse.Namespace) -> dict:
    chosen = plan.chosen
    shared = {
        "stack_binning": {s.name: s.stack_binning for s in plan.series},
        "binning": plan.binning,
        "relion_box": plan.relion_box,
        "min_distance_voxels": plan.min_distance,
        "seed": plan.seed,
        "hand": args.hand,
        "dose_per_tilt": args.dose_per_tilt,
    }
    if isinstance(chosen, ParticleSet):
        content: dict[str, Any] = {
            "particles": list(chosen.artifact_ids),
            "box": chosen.box,
            "angles": chosen.angles,
            **shared,
        }
        inputs = [
            RunInput(slot=f"particles {artifact_id}", path=str(plan.project), fingerprint=value)
            for artifact_id, value in chosen.record_fingerprints.items()
        ]
        class_number, posed = 1, chosen.angles == "given"
    else:
        content = {
            "run": str(chosen.run.resolve()),
            "iteration": chosen.iteration,
            "class": chosen.channel,
            "agree": chosen.agreed_with,
            **shared,
        }
        inputs = [
            RunInput(slot=slot, path=str(chosen.run.resolve()), fingerprint=value)
            for slot, value in chosen.record_fingerprints.items()
        ]
        class_number, posed = chosen.channel, True
    inputs.append(
        RunInput(
            slot="registry",
            path=str(plan.project / "artifacts.json"),
            fingerprint=files_fingerprint([plan.project / "artifacts.json"]),
        )
    )
    with writing(
        plan.out,
        step=STEP,
        step_version=STEP_VERSION,
        backend=BACKEND,
        backend_version=BACKEND_VERSION,
        content_params=content,
        inputs=inputs,
    ) as attempt:
        folder = attempt.folder
        exported = {}
        for series in plan.series:
            exported[series.name] = export_series(
                series.sources,
                folder,
                stack_binning=series.stack_binning,
                dose_per_tilt=args.dose_per_tilt,
            )
            attempt.add(ArtifactKind.TILT_STACK, f"tilt_series/{series.name}.mrcs")
        optics = {e.optics for e in exported.values()}
        if len(optics) != 1:
            raise ValueError(f"the series have different optics: {optics}")
        write_tomogram_set(
            folder,
            {
                name: (e.views, e.placement.size_xyz(), e.placement.stack_pixel_angstrom)
                for name, e in exported.items()
            },
            optics=optics.pop(),
            hand=args.hand,
        )
        attempt.add(ArtifactKind.DATASET_EXPORT, "tomograms.star")

        member_of = {member.tag: member for member in chosen.members}
        particles, names = [], {}
        numbers: Counter[str] = Counter()
        for tag in plan.kept:
            member = member_of[tag]
            numbers[member.series] += 1
            centred, angles = relion_pose(
                box_start_xyz=box_start(member.pick_xyz, chosen.box),
                box=chosen.box,
                dynamo_angles_deg=member.angles_deg,
                dynamo_shift_px=member.shifts_px,
                placement=exported[member.series].placement,
            )
            particles.append(
                RelionParticle(
                    member.series,
                    numbers[member.series],
                    tuple(centred),
                    angles,
                    class_number=class_number,
                    half_set=plan.halves[tag],
                )
            )
            names[tag] = f"{member.series}/{numbers[member.series]}"
        write_particles(folder / "particles.star", particles, angles=posed)
        attempt.add(ArtifactKind.DATASET_EXPORT, "particles.star")
        (folder / "optimisation_set.star").write_text(
            optimisation_set_text("particles.star", "tomograms.star")
        )
        attempt.add(ArtifactKind.DATASET_EXPORT, "optimisation_set.star")

        commands = folder / "relion_commands.sh"
        if isinstance(chosen, ParticleSet):
            commands.write_text(particles_commands_text(plan))
        else:
            reference, mask = reference_maps(plan)
            _write_mrc(
                folder / "reference" / f"class_{chosen.channel}.mrc", reference,
                plan.relion_pixel,
            )
            _write_mrc(folder / "reference" / "mask.mrc", mask, plan.relion_pixel)
            attempt.add(ArtifactKind.CLASS_AVERAGE, f"reference/class_{chosen.channel}.mrc")
            attempt.add(ArtifactKind.ALIGNMENT_MASK, "reference/mask.mrc")
            diameter = particle_diameter(chosen.run, chosen.box, chosen.pixel_angstrom)
            ini_high = float(args.ini_high)
            commands.write_text(commands_text(plan, diameter, ini_high))
        commands.chmod(0o755)
        attempt.add(ArtifactKind.DATASET_EXPORT, "relion_commands.sh")

        dropped_max = max(
            e.dropped_px_max * e.placement.stack_pixel_angstrom for e in exported.values()
        )
        written = {
            "hand": args.hand,
            "dropped_angstrom_max": dropped_max,
            "series": [
                {
                    "name": name,
                    "notes": list(e.notes),
                    "views": len(e.views),
                    "stack_pixel_angstrom": e.placement.stack_pixel_angstrom,
                }
                for name, e in exported.items()
            ],
        }
        selection: dict[str, Any] = {
            "particles": [
                {
                    "tag": tag,
                    "relion_name": names[tag],
                    "half": plan.halves[tag],
                    "cc": member_of[tag].cc,
                }
                for tag in plan.kept
            ],
            "duplicates_left_out": [
                {"tag": tag, "duplicates": other} for tag, other in plan.duplicates
            ],
        }
        if isinstance(chosen, ParticleSet):
            # Where each particle came from: its picks or stack, and its row there.
            rows: dict[int, int] = {}
            seen: Counter[str] = Counter()
            for member in chosen.members:
                rows[member.tag] = seen[member.stack_id]
                seen[member.stack_id] += 1
            for entry in selection["particles"]:
                entry["source"] = member_of[entry["tag"]].stack_id
                entry["row"] = rows[entry["tag"]]
            readme = particles_readme_text(plan, written)
        else:
            selection["decoys_left_out"] = chosen.decoys_left_out
            selection["not_agreed_left_out"] = chosen.not_agreed
            readme = readme_text(plan, written, diameter, ini_high)
        (folder / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")
        attempt.add(ArtifactKind.DATASET_EXPORT, "selection.json")
        (folder / "README.md").write_text(readme)
        attempt.add(ArtifactKind.DATASET_EXPORT, "README.md")
        attempt.metrics.update(
            {
                "particles": float(len(plan.kept)),
                "duplicates_left_out": float(len(plan.duplicates)),
                "decoys_left_out": float(
                    0 if isinstance(chosen, ParticleSet) else chosen.decoys_left_out
                ),
            }
        )
    return written


def reference_maps(plan: ExportPlan) -> tuple[np.ndarray, np.ndarray]:
    """The class average and its mask as RELION gets them: in its frame (mirrored in z),
    and at its pixel and box when --binning makes them another than the MRA's."""

    chosen = plan.chosen
    assert isinstance(chosen, RunClass)
    reference = standard_frame_reference(chosen.average)
    mask = standard_frame_reference(chosen.mask)
    if plan.relion_box != chosen.box:
        reference = resample_map(reference, plan.relion_box)
        mask = resample_mask(mask, plan.relion_box)
    return reference, mask


def particle_diameter(run: Path, box: int, pixel: float) -> float:
    """The particle's diameter in A for Refine3D: the MRA setup's, from the run's
    plan.json; a Dynamo project, or a port run in Dynamo's layout, has none, and then
    half the box, as the box is twice the particle (docs/agent/lane_questions.md)."""

    plan = run / "plan.json"
    found = _find(json.loads(plan.read_text()), "diameter_angstrom") if plan.is_file() else None
    return float(found) if found else box * pixel / 2


def _find(value: object, key: str) -> object:
    """The first value of `key` anywhere in a JSON document."""

    if isinstance(value, dict):
        if key in value:
            return value[key]
        for item in value.values():
            found = _find(item, key)
            if found is not None:
                return found
    if isinstance(value, list):
        for item in value:
            found = _find(item, key)
            if found is not None:
                return found
    return None


def particles_average(plan: ExportPlan, mask: np.ndarray) -> tuple[np.ndarray, int]:
    """The pipeline's own average of the exported picks or stacks, in its own frame.

    Each box is cut where extraction cuts it and averaged at the particle's pose by
    the MRA's `average_class`, with its series' wedge as the MRA's table gives it
    (`dynamo_ytilt`). A box leaving the tomogram is left out; their count is returned.
    """

    import zarr

    from tomobear.backends.dynamo_search import average_class, dynamo_ytilt
    from tomobear.tomogram_export import tilt_angles_of

    chosen = plan.chosen
    box = chosen.box
    registry = ArtifactRegistry.load(plan.project / "artifacts.json")
    member_of = {member.tag: member for member in chosen.members}
    boxes, angles, shifts, wedges = [], [], [], []
    left_out = 0
    for series in plan.series:
        tomogram = series.sources.tomogram
        volume = zarr.open_array(str(tomogram.path), mode="r")
        found = tilt_angles_of(registry, tomogram, series.name)
        tilts = (
            [float(word) for word in found.read_text().split()]
            if found is not None
            else series.sources.manifest.tilt_angles_deg
        )
        wedge = dynamo_ytilt((min(tilts), max(tilts)))
        depth, height, width = (int(size) for size in volume.shape)
        for tag in plan.kept:
            member = member_of[tag]
            if member.series != series.name:
                continue
            x, y, z = box_start(member.pick_xyz, box)
            if min(x, y, z) < 0 or z + box > depth or y + box > height or x + box > width:
                left_out += 1
                continue
            boxes.append(np.asarray(volume[z : z + box, y : y + box, x : x + box], dtype=float))
            angles.append(member.angles_deg)
            shifts.append(member.shifts_px)
            wedges.append(wedge)
    if not boxes:
        raise ValueError("no exported particle's box lies inside its tomogram")
    average = average_class(boxes, angles, shifts, wedges, mask, workers=os.cpu_count() or 1)
    return np.asarray(average.raw, dtype=np.float64), left_out


def relion_check(plan: ExportPlan, relion: str, threads: int) -> bool:
    """RELION reconstructs the exported particles at their poses, at the pixel and box
    the export's Extract uses. For a class it must be the exported reference; for
    picks or stacks, the pipeline's own average of the same boxes at the same poses
    (`particles_average`), resampled to that box. The comparison is
    scripts/relion_particle_check.py's."""

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from relion_particle_check import _sphere, compare

    box = plan.relion_box
    folder = plan.out
    checks = folder / "checks"
    checks.mkdir(exist_ok=True)
    command = [
        relion,
        "--i",
        "optimisation_set.star",
        "--o",
        "checks/rec_class/",
        "--b",
        str(box),
        "--bin",
        str(plan.series[0].relion_bin),
        "--no_ctf",
        "--j",
        str(threads),
    ]
    result = subprocess.run(command, cwd=folder, capture_output=True, text=True)
    (checks / "relion_reconstruct_particle.log").write_text(
        " ".join(command) + "\n\n" + result.stdout + result.stderr
    )
    target = checks / "rec_class" / "data_merged.mrc"
    if result.returncode != 0 or not target.is_file():
        sys.exit(
            f"RELION did not reconstruct the class (exit {result.returncode}); "
            f"see {checks / 'relion_reconstruct_particle.log'}"
        )
    relion_map = -mrcfile.read(target).astype(np.float64)
    mask = _sphere(box, box / 2 - 2)
    if isinstance(plan.chosen, ParticleSet):
        ours, left_out = particles_average(
            plan, _sphere(plan.chosen.box, plan.chosen.box / 2 - 2)
        )
        reference = resample_map(standard_frame_reference(ours), box)
        _write_mrc(checks / "pipeline_average_relion_frame.mrc", reference, plan.relion_pixel)
        against = "the pipeline's average of the same boxes at the same poses"
        if left_out:
            against += f" ({left_out} boxes leaving their tomogram left out of it)"
    else:
        reference = mrcfile.read(
            folder / "reference" / f"class_{plan.chosen.channel}.mrc"
        ).astype(np.float64)
        against = "the exported reference"
    outcome = compare(reference, relion_map, mask)
    # For information: RELION's weighted map (merged.mrc). Its division by the Fourier
    # weights is noisy for few particles, so the verdict stays on the backprojected data.
    merged = checks / "rec_class" / "merged.mrc"
    if merged.is_file():
        weighted = compare(reference, -mrcfile.read(merged).astype(np.float64), mask)
        outcome["merged_ncc_as_written"] = weighted["ncc"]["z0 y0 x0"]
    (checks / "class_check.json").write_text(json.dumps(outcome, indent=2) + "\n")
    ranked = sorted(outcome["ncc"].items(), key=lambda item: item[1], reverse=True)
    shift = outcome["shift_zyx_voxel"]
    print(
        f"RELION's reconstruction against {against}: best "
        f"{ranked[0][0]} {ranked[0][1]:+.3f}, next {ranked[1][0]} {ranked[1][1]:+.3f}; "
        f"offset (z, y, x) {shift[0]:+.2f} {shift[1]:+.2f} {shift[2]:+.2f}: "
        + (paint("pass", GREEN, wanted()) if outcome["passed"]
           else paint("FAIL: " + "; ".join(outcome["reasons"]), RED, wanted()))
    )
    return bool(outcome["passed"])


# An export's RELION run in a Slurm job (--submit): its dry run shown, the journal, and
# from the assistant a yes, as for a lane's submission. Until 7 December 2026 the
# assistant only printed the sbatch line, for the person to run.

RELION_ACTION = "relion"
"""What the project's journal calls the submission of an export's relion_commands.sh.
scripts/submit_lanes.py lets such jobs by (APART): they touch no series' files."""
RELION_FOLDERS = ("Extract", "Refine3D", "Reconstruct")
"""What relion_commands.sh writes in the export's folder: one of them there, RELION
has run here, and would write over it."""
RELION_JOB = {
    # Slurm tasks (relion_commands.sh's MPI ranks), CPUs per task (its THREADS) and the
    # time limit, as submit_hint and particles_submit_hint give them. A class's
    # Refine3D runs under mpirun; a picks or particles export runs no mpirun.
    "class": (3, 8, "1-00:00:00"),
    "particles": (1, 8, "12:00:00"),
}
# Before and after (--submit --before-after): did RELION improve on what it was given?
# Its own resolution cannot say: the MRA measured none it could be held to, its halves
# having been aligned to one shared reference. So RELION reconstructs the same particles
# twice, the same way, at the poses Refine3D started from and at those it ended with,
# and scripts/show_relion.py measures the two pairs of half maps with one mask.

BEFORE_AFTER = "before_after"
"""Where --submit --before-after writes, in the export's folder: a folder per Refine3D
job, which scripts/show_relion.py reads."""
RELION_BEFORE_AFTER = "relion-before-after"
"""What the project's journal calls such a submission (scripts/submit_lanes.py's APART)."""
BEFORE_AFTER_JOB = (1, 8, "02:00:00")
"""Tasks, CPUs per task and time limit: two relion_tomo_reconstruct_particle runs and
the export's check, without MPI or a GPU. Measured nowhere yet: the limit is generous."""
POSES_BEFORE, POSES_AFTER = "mra", "relion"
"""The reconstructions' folders: at Refine3D's iteration 0 (the export's poses, the
MRA's; for a round, the Refine3D it went on from) and at its end."""
REFINE_FILES = (
    "run_data.star", "run_model.star", "run_sampling.star", "run_optimisation_set.star",
    "run_it000_data.star", "run_it000_optimisation_set.star",
)
"""What a finished Refine3D wrote that the reconstructions start from: RELION 5 writes
an optimisation set beside each data.star (MlOptimiser::write)."""


@dataclass(frozen=True)
class BeforeAfterPlan:
    folder: Path
    refine: Path
    box: int
    """RELION's box at its pixel: the optics' rlnImageSize, Extract's --crop."""
    binning: int
    """The optics' rlnTomoSubtomogramBinning: the tilt images' pixel to RELION's."""
    symmetry: str
    particles: int
    check: dict[str, Any] | None
    """The export's check (scripts/relion_particle_check.py): its series, tomogram,
    stack binning, box at the tomograms' pixel and project, or None, with check_note
    saying why."""
    check_note: str | None = None
    started_from: str = "the export's"
    """Whose poses Refine3D started from: the export's (the MRA's), or for a round
    (rounds/), the Refine3D it went on from."""

    @property
    def out(self) -> Path:
        return self.folder / BEFORE_AFTER / self.refine.name


def exported_tomograms(folder: Path, project: Path) -> tuple[dict[str, str], int]:
    """Each series' tomogram in an export, found again as the export found it, and the
    export's box at the tomograms' pixel (the MRA's, or --box for picks)."""

    record = completed(folder)
    if record is None:
        raise ValueError(f"{folder} holds no finished export")
    params = record.content_params
    if "particles" in params:
        chosen = read_particle_set(project, tuple(params["particles"]), box=params.get("box"))
        return dict(chosen.tomograms), chosen.box
    run_class = read_run_class(
        Path(params["run"]), int(params["class"]), iteration=params.get("iteration")
    )
    registry = ArtifactRegistry.load(project / "artifacts.json")
    return class_tomograms(run_class, registry), run_class.box


def round_of(folder: Path, refine: str) -> dict[str, Any] | None:
    """The round (rounds/<job>/round.json) whose Refine3D is `refine`, or None: RELION's
    first, relion_commands.sh's."""

    for path in sorted((folder / ROUNDS).glob("job*/round.json")):
        try:
            found = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if found.get("refine") == refine:
            return dict(found)
    return None


def before_after_plan(folder: Path, project: str) -> tuple[BeforeAfterPlan | None, list[str]]:
    """The export's last Refine3D job and what its reconstructions need, or the problems
    that stop them."""

    from tomobear.particles import read_star_blocks

    jobs = sorted(path for path in (folder / "Refine3D").glob("job*") if path.is_dir())
    if not jobs:
        return None, [f"{folder} has no Refine3D job: RELION has not refined this export"]
    refine = jobs[-1]
    name = f"Refine3D/{refine.name}"
    missing = [file for file in REFINE_FILES if not (refine / file).is_file()]
    if {"run_data.star", "run_model.star"} & set(missing):
        return None, [f"{name} has not finished: no run_data.star and run_model.star yet"]
    if missing:
        return None, [f"{name} has no {', '.join(missing)}, which the reconstructions read"]
    problems = []
    if (folder / BEFORE_AFTER / refine.name).exists():
        problems.append(
            f"{folder / BEFORE_AFTER / refine.name} is there already: scripts/show_relion.py "
            f"{folder} reads it; to make it again, move it away yourself"
        )
    blocks = read_star_blocks(refine / "run_data.star")
    columns, rows = blocks.get("optics", ([], []))
    values = {}
    for label in ("rlnImageSize", "rlnTomoSubtomogramBinning"):
        if label not in columns:
            return None, [f"{name}/run_data.star has no {label} in its optics: not data RELION "
                          "5's Extract made"]
        values[label] = {float(row[columns.index(label)]) for row in rows}
        if len(values[label]) != 1:
            return None, [f"{name}/run_data.star's optics groups differ in {label}"]
    box = next(iter(values["rlnImageSize"]))
    binning = next(iter(values["rlnTomoSubtomogramBinning"]))
    if box != int(box) or binning != int(binning) or int(box) % 2:
        return None, [f"{name}: box {box:g} and binning {binning:g}, not an even box and a "
                      "whole binning as the export's are"]
    import show_relion

    symmetry = show_relion.star_values(refine / "run_sampling.star", "sampling_general").get(
        "rlnSymmetryGroup", "C1"
    )
    _, particle_rows = blocks.get("particles", ([], []))
    check, note = None, None
    try:
        exported = read_star_blocks(folder / "particles.star")["particles"]
        series = Counter(row[exported[0].index("rlnTomoName")] for row in exported[1])
        chosen = series.most_common(1)[0][0]
        root_project = submit_lanes.ROOT / project
        record = completed(folder)
        assert record is not None
        stack_binning = (record.content_params.get("stack_binning") or {}).get(chosen)
        tomograms, tomogram_box = exported_tomograms(folder, root_project)
        check = {
            "series": chosen,
            "tomogram": tomograms[chosen],
            "stack_binning": stack_binning,
            "box": tomogram_box,
            "project": str(root_project),
        }
    except (KeyError, ValueError, OSError, IndexError) as error:
        note = f"the export's own check is left out: {error}"
    begun = round_of(folder, name)
    return BeforeAfterPlan(
        folder=folder, refine=refine, box=int(box), binning=int(binning), symmetry=symmetry,
        particles=len(particle_rows), check=check, check_note=note,
        started_from=f"{begun['from']}'s" if begun else "the export's",
    ), problems


def before_after_text(plan: BeforeAfterPlan) -> str:
    refine = f"Refine3D/{plan.refine.name}"
    out = f"{BEFORE_AFTER}/{plan.refine.name}"
    sizes = f"--b {2 * plan.box} --crop {plan.box} --bin {plan.binning} --sym {plan.symmetry}"
    started = ("the export's, the MRA's" if plan.started_from == "the export's"
               else plan.started_from)
    text = f"""#!/usr/bin/env bash
# Did RELION improve on what it was given? Written by scripts/export_relion.py --submit
# --before-after, run by its Slurm job from the export's folder, and read by
# scripts/show_relion.py.
#
# RELION reconstructs the {plan.particles} particles of {refine} twice from the tilt images,
# the same way: at the poses Refine3D started from (its iteration 0: {started}) into
# {POSES_BEFORE}/, and at those it ended with into {POSES_AFTER}/. The particles,
# their halves, the box, the binning, the symmetry and the CTF are the same; only the
# poses differ, so the two pairs of half maps measure the poses with one yardstick.
# Box and binning as Extract made them ({2 * plan.box} cropped to {plan.box}, bin {plan.binning}).
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT={out}
THREADS=${{SLURM_CPUS_PER_TASK:-8}}

{relion_environment("relion_tomo_reconstruct_particle")}

: > "$OUT/exit_codes.txt"
relion_tomo_reconstruct_particle --i {refine}/run_it000_optimisation_set.star \\
    --o "$OUT/{POSES_BEFORE}/" {sizes} --j "$THREADS" > "$OUT/{POSES_BEFORE}.log" 2>&1
echo "{POSES_BEFORE} $?" >> "$OUT/exit_codes.txt"
relion_tomo_reconstruct_particle --i {refine}/run_optimisation_set.star \\
    --o "$OUT/{POSES_AFTER}/" {sizes} --j "$THREADS" > "$OUT/{POSES_AFTER}.log" 2>&1
echo "{POSES_AFTER} $?" >> "$OUT/exit_codes.txt"
"""
    if plan.check is None:
        return text + f"\n# {plan.check_note}\n"
    check = plan.check
    words = [
        sys.executable, str(submit_lanes.ROOT / "scripts" / "relion_particle_check.py"),
        "--project", check["project"], "--series", check["series"],
        "--tomogram-id", check["tomogram"],
    ]
    if check["stack_binning"]:
        words += ["--stack-binning", str(check["stack_binning"])]
    words += ["--box", str(check.get("box") or plan.box)]
    return text + f"""
# The export's geometry, on series {check['series']}, the one with most particles
# (scripts/relion_particle_check.py): RELION must see 8 test particles where the
# pipeline puts them, each within half a voxel, through the same conversion and the
# same stack binning as this export.
{shlex.join(words)} \\
    --out "$OUT/export_check" --relion "$(command -v relion_tomo_reconstruct_particle)" \\
    --threads "$THREADS" > "$OUT/export_check.log" 2>&1
echo "export_check $?" >> "$OUT/exit_codes.txt"
"""


# The next round (--submit --binning): RELION goes on from the export's last finished
# Refine3D at another pixel, as its own tutorials go from bin 8 to 4 to 2: Extract again
# from that Refine3D's optimisation set, at the poses it ended with, and Refine3D from
# its map. relion_refine refuses a reference of another size, so the map and the
# export's mask are resampled to the new box first (resample_map is
# relion_image_handler --rescale_angpix --new_box to 3e-7 of the map's peak, measured
# on 9 December 2026 with RELION 5.0.1 on a Mac).

ROUNDS = "rounds"
"""Where --submit --binning writes a round, in the export's folder: rounds/<its Extract
job>/ holds the job's script, the reference and mask at the new pixel and round.json,
which scripts/show_relion.py reads to know where the round's Refine3D started."""
RELION_ROUND = "relion-round"
"""What the project's journal calls such a submission (scripts/submit_lanes.py's APART)."""
ROUND_START = (
    "run_data.star", "run_model.star", "run_sampling.star", "run_optimisation_set.star",
    "run_class001.mrc",
)
"""What a finished Refine3D wrote that a round starts from."""
_JOB = re.compile(r"^job(\d+)$")


@dataclass(frozen=True)
class RoundPlan:
    folder: Path
    start: str
    """The Refine3D job the round goes on from: Refine3D/job002."""
    extract: str
    refine: str
    binning: int
    """Of the raw tilt images, as a lane counts it."""
    relion_bin: int
    """Extract's --bin: of the export's tilt images, which may be binned already."""
    box: int
    pixel: float
    from_binning: int
    from_box: int
    from_pixel: float
    symmetry: str
    ini_high: float
    ini_high_from: str
    diameter: float
    particles: int

    @property
    def out(self) -> Path:
        return self.folder / ROUNDS / Path(self.extract).name

    @property
    def reference(self) -> str:
        return f"{ROUNDS}/{Path(self.extract).name}/reference.mrc"

    @property
    def mask(self) -> str:
        return f"{ROUNDS}/{Path(self.extract).name}/mask.mrc"

    def record(self) -> dict[str, Any]:
        return {
            "from": self.start, "extract": self.extract, "refine": self.refine,
            "binning": self.binning, "relion_bin": self.relion_bin, "box": self.box,
            "pixel_angstrom": round(self.pixel, 4), "from_binning": self.from_binning,
            "from_box": self.from_box, "from_pixel_angstrom": round(self.from_pixel, 4),
            "symmetry": self.symmetry, "ini_high": self.ini_high, "diameter": self.diameter,
            "particles": self.particles, "reference": self.reference, "mask": self.mask,
        }


def relion_job_numbers(folder: Path) -> dict[str, int]:
    """The RELION jobs in an export's folder, by name (Extract/job001), and their numbers."""

    numbers = {}
    for kind in RELION_FOLDERS:
        for path in (folder / kind).glob("job*"):
            match = _JOB.match(path.name)
            if match and path.is_dir():
                numbers[f"{kind}/{path.name}"] = int(match.group(1))
    return numbers


def _map_header(path: Path) -> tuple[tuple[int, ...], float]:
    with mrcfile.open(path, header_only=True, permissive=True) as handle:
        header = handle.header
        shape = (int(header.nz), int(header.ny), int(header.nx))
        return shape, float(handle.voxel_size.x)


def round_plan(
    folder: Path, binning: int, ini_high: float | None
) -> tuple[RoundPlan | None, list[str]]:
    """The next round from the export's last finished Refine3D, at `binning`, or the
    problems that stop it."""

    import show_relion

    from tomobear.particles import read_star_blocks

    refines = sorted(path for path in (folder / "Refine3D").glob("job*") if path.is_dir())
    if not refines:
        return None, [
            f"{folder} has no Refine3D job: a round goes on from a finished one. RELION's "
            "first is relion_commands.sh (--submit without --binning); to start at another "
            "pixel, export again with --binning"
        ]
    start = refines[-1]
    name = f"Refine3D/{start.name}"
    missing = [file for file in ROUND_START if not (start / file).is_file()]
    if {"run_data.star", "run_model.star"} & set(missing):
        return None, [f"{name} has not finished: no run_data.star and run_model.star yet"]
    if missing:
        return None, [f"{name} has no {', '.join(missing)}, which the round starts from"]
    problems = []
    numbers = relion_job_numbers(folder)
    later = sorted(job for job, number in numbers.items() if number > numbers[name])
    if later:
        problems.append(
            f"{', '.join(later)} came after {name}: a round has started from it already. "
            "show_relion.py says how it went; to go on, let it finish, or move what it "
            "wrote away yourself"
        )
    following = max(numbers.values()) + 1
    extract, refine = f"Extract/job{following:03d}", f"Refine3D/job{following + 1:03d}"
    if (folder / ROUNDS / f"job{following:03d}").exists():
        problems.append(f"{folder / ROUNDS / f'job{following:03d}'} is there already")

    blocks = read_star_blocks(start / "run_data.star")
    columns, rows = blocks.get("optics", ([], []))
    values = {}
    for label in ("rlnImageSize", "rlnTomoSubtomogramBinning", "rlnImagePixelSize"):
        if label not in columns:
            return None, [f"{name}/run_data.star has no {label} in its optics: not data RELION "
                          "5's Extract made"]
        values[label] = {float(row[columns.index(label)]) for row in rows}
        if len(values[label]) != 1:
            return None, [f"{name}/run_data.star's optics groups differ in {label}"]
    from_box = next(iter(values["rlnImageSize"]))
    relion_bin_before = next(iter(values["rlnTomoSubtomogramBinning"]))
    from_pixel = next(iter(values["rlnImagePixelSize"]))
    if from_box != int(from_box) or relion_bin_before != int(relion_bin_before):
        return None, [f"{name}: box {from_box:g} and binning {relion_bin_before:g}, not whole "
                      "numbers as the export's are"]
    record = completed(folder)
    stacks = set(((record.content_params if record else {}).get("stack_binning") or {}).values())
    if len(stacks) != 1:
        return None, [f"the export's tilt images are binned {sorted(stacks) or 'unknown'}: a "
                      "round extracts every series with one --bin"]
    stack_binning = int(stacks.pop())
    from_binning = int(relion_bin_before) * stack_binning
    if binning % stack_binning:
        return None, problems + [
            f"the export wrote its tilt images binned {stack_binning} (tilt_series/), and "
            f"RELION bins them by whole numbers: bin {binning} is not a multiple of "
            f"{stack_binning}. Export again with --stack-binning that divides {binning}"
        ]
    try:
        box = relion_box_at(int(from_box), from_binning, binning)
    except ValueError as error:
        return None, problems + [f"{name}: {error}"]
    pixel = from_pixel * binning / from_binning

    shape, _ = _map_header(start / "run_class001.mrc")
    if shape != (int(from_box),) * 3:
        problems.append(f"{name}/run_class001.mrc is {shape}, not the {int(from_box)}-voxel box "
                        "of its particles")
    mask = folder / "reference" / "mask.mrc"
    if not mask.is_file():
        problems.append(f"{folder} has no reference/mask.mrc, the export's mask the round "
                        "resamples")
    else:
        mask_shape, mask_pixel = _map_header(mask)
        if len(set(mask_shape)) != 1 or rescaled_box(mask_shape[0], mask_pixel, pixel) != box:
            problems.append(
                f"reference/mask.mrc ({mask_shape[0]} voxels of {mask_pixel:.3f} A) is not "
                f"{box} voxels at {pixel:.3f} A once resampled"
            )
    symmetry = show_relion.star_values(start / "run_sampling.star", "sampling_general").get(
        "rlnSymmetryGroup", "C1"
    )
    if ini_high is None:
        reached = show_relion.star_values(start / "run_model.star", "model_general").get(
            "rlnCurrentResolution"
        )
        if not reached:
            return None, problems + [
                f"{name}/run_model.star gives no rlnCurrentResolution to low-pass its map to: "
                "give --ini-high"
            ]
        ini_high, ini_high_from = round(float(reached), 1), f"{name}'s final resolution"
    else:
        ini_high_from = "given with --ini-high"
    run = (record.content_params.get("run") if record else None)
    diameter = (particle_diameter(Path(run), int(from_box), from_pixel) if run
                else from_box * from_pixel / 2)
    return RoundPlan(
        folder=folder, start=name, extract=extract, refine=refine, binning=binning,
        relion_bin=binning // stack_binning, box=box, pixel=pixel, from_binning=from_binning,
        from_box=int(from_box), from_pixel=from_pixel, symmetry=symmetry, ini_high=ini_high,
        ini_high_from=ini_high_from, diameter=diameter, particles=len(blocks.get(
            "particles", ([], []))[1]),
    ), problems


def round_text(plan: RoundPlan) -> str:
    refine = refine_text(
        plan.extract, plan.refine, plan.reference, plan.mask, ini_high=plan.ini_high,
        diameter=plan.diameter, symmetry=plan.symmetry,
    )
    return f"""#!/usr/bin/env bash
# The next round of RELION on this export, after {plan.start}. Written by
# scripts/export_relion.py --submit --binning, run by its Slurm job from the export's
# folder; scripts/show_relion.py reads what it makes.
#
# {plan.extract}: the {plan.particles} particles of {plan.start}, at the poses it ended with,
# extracted again from the tilt images at bin {plan.binning} ({plan.pixel:.3f} A), box {plan.box}
# ({plan.start}: bin {plan.from_binning}, {plan.from_pixel:.3f} A, box {plan.from_box}).
# {plan.refine}: gold-standard refinement of them, local searches as in relion_commands.sh,
# symmetry {plan.symmetry}, from {plan.start}'s map low-passed to {plan.ini_high:g} A
# ({plan.ini_high_from}), with the export's mask; both resampled to the new box in
# {plan.out.relative_to(plan.folder)}/.
set -euo pipefail
cd "$(dirname "$0")/../.."
{mpi_setup()}

{STACK2D_COMMENT}
mkdir -p {plan.extract}
relion_tomo_subtomo --i {plan.start}/run_optimisation_set.star --o {plan.extract}/ \\
    --b {2 * plan.box} --crop {plan.box} --bin {plan.relion_bin} --stack2d --float16 \\
    --j "$THREADS"

{refine}"""


def write_round(plan: RoundPlan, script: str) -> None:
    """The round's folder, for its job: the script, the map and mask at the new box,
    and round.json."""

    plan.out.mkdir(parents=True)
    (plan.out / "commands.sh").write_text(script)
    reference = mrcfile.read(plan.folder / plan.start / "run_class001.mrc")
    _write_mrc(plan.folder / plan.reference, resample_map(reference, plan.box), plan.pixel)
    mask = mrcfile.read(plan.folder / "reference" / "mask.mrc")
    _write_mrc(plan.folder / plan.mask, resample_mask(mask, plan.box), plan.pixel)
    (plan.out / "round.json").write_text(json.dumps(plan.record(), indent=1) + "\n")


RELION_VARIABLES = ("RELION5_MODULE", "RELION5_HOME", "RELION5_MPI_TMPDIR", "USE_GPU")
"""What relion_commands.sh reads from the job's environment, which sbatch hands on
from the shell that submits it: shown in the dry run, and held to it."""
RELION_FIXED = ("MPI", "THREADS")
"""relion_commands.sh's ranks and threads, which the job's tasks and CPUs are asked
for: set in this shell, they would reach the job and differ from what it asked."""
# The options of a lane's stage the job takes: where it runs, and its memory. Its
# tasks, CPUs and time are RELION's own, above.
_RELION_KEPT = re.compile(
    r"^--(partition|qos|account|reservation|constraint|clusters|gres|gpus|gpus-per-node"
    r"|mem|mem-per-cpu|mem-per-gpu)="
)
_GPU_OPTION = re.compile(r"^--(gres=(\S*,)?gpu\b|gpus(-per-node)?=)")


def relion_export_of(folder: Path) -> tuple[str, str]:
    """What a folder's export holds, "class" or "particles", and its project as the
    journal names it; ValueError when the folder holds no finished export."""

    record = completed(folder)
    if record is None:
        raise ValueError(f"{folder} holds no finished export: no run.json of a run that succeeded")
    if record.step != STEP:
        raise ValueError(f"{folder} holds a run of {record.step}, not an export to RELION")
    registry = next((one.path for one in record.inputs if one.slot == "registry"), None)
    if registry is None:
        raise ValueError(f"the run record of {folder} names no project registry")
    path = Path(registry)
    if not path.is_absolute():
        path = submit_lanes.ROOT / path  # the scripts run from the repo root
    kind = "particles" if "particles" in record.content_params else "class"
    return kind, submit_lanes._repo_relative(path.parent)


def asks_gpu(options: tuple[str, ...] | list[str]) -> bool:
    return any(_GPU_OPTION.match(option) for option in options)


def relion_stage(
    lane: submit_lanes.Plan, name: str | None, gpu: bool
) -> tuple[submit_lanes.Stage | None, str | None]:
    """The lane's stage whose sbatch options say where the RELION job runs, or a
    problem: the stage --stage names, or else of the stages that ask for a GPU (for a
    class's Refine3D) or for none (for a particles export), the one that runs the MRA,
    or else the last: the nearest to RELION's work, extraction and averaging, rather
    than motion correction or alignment (the RyR1 lanes' motion stage asks for a GPU
    too)."""

    stages = lane.stages
    if name is not None:
        named = [stage for stage in stages if stage.name == name]
        if not named:
            return None, (
                f"{lane.config} has no stage {name!r}; its stages: "
                + ", ".join(stage.name for stage in stages)
            )
        return named[0], None
    fits = [stage for stage in stages if asks_gpu(stage.sbatch) == gpu]
    if not fits:
        wanted = "a GPU" if gpu else "no GPU"
        return None, f"no stage of {lane.config} asks for {wanted}: name one with --stage"
    mra = [stage for stage in fits if stage.is_mra]
    return (mra[0] if len(mra) == 1 else fits[-1]), None


def relion_missing(environ: dict[str, str] | os._Environ[str]) -> str | None:
    """Why the job would not find RELION, from what this shell hands it, or None.
    A module is only named here: whether it starts RELION is relion_commands.sh's
    first check, in the job, before anything runs."""

    home = environ.get("RELION5_HOME")
    if home:
        if not (Path(home) / "bin" / "relion_refine").is_file():
            return f"$RELION5_HOME is {home}, which has no bin/relion_refine"
        return None
    if environ.get("RELION5_MODULE"):
        return None
    if shutil.which("relion_refine", path=environ.get("PATH")):
        return None
    return (
        "RELION would not be found in the job: $RELION5_HOME and $RELION5_MODULE are unset "
        "and no relion_refine is on PATH. Set them in the shell this runs from, which the "
        "job takes them from; relion_commands.sh's header says what works at MDC"
    )


def relion_jobs(project: str, folder: Path, jobs: list[dict[str, str]]) -> list[str]:
    """Problems: jobs still queued or running on this export's RELION, by the journal
    or by their name and work folder, which sbatch --chdir sets to the export's."""

    ours = {
        str(job)
        for row in submit_lanes.read_journal(project)
        if row.get("event") == "submitted"
        and row.get("recipe") in (RELION_ACTION, RELION_BEFORE_AFTER, RELION_ROUND)
        and row.get("config") == str(folder)
        for job in (row.get("jobs") or {}).values()
    }
    names = {f"relion-{folder.name}", f"relion-ba-{folder.name}",
             f"relion-round-{folder.name}"}
    found = []
    for job in jobs:
        here = job["name"] in names and job.get("workdir") is not None
        if here:
            try:
                here = Path(job["workdir"]).samefile(folder)
            except OSError:
                here = False
        if job["id"].split("_", 1)[0] in ours or here:
            found.append(
                f"job {job['id']} ({job['name']}, {job['state'].lower()}) runs this export's "
                "RELION already, in the same folder: submit after it has ended, and only if "
                "it wrote nothing there"
            )
    return found


def relion_slurm(
    options: list[str], wrap: str = "./relion_commands.sh"
) -> tuple[str | None, str | None] | None:
    """What Slurm says of the job, asked with sbatch --test-only, which submits
    nothing: (problem, None) or (None, what it said); None where there is no sbatch."""

    command = ["sbatch", "--test-only", *options, "--wrap", wrap]
    try:
        result = subprocess.run(
            command, cwd=submit_lanes.ROOT, capture_output=True, text=True,
            timeout=submit_lanes.SBATCH_TEST_SECONDS,
        )
    except FileNotFoundError:
        return None
    except subprocess.TimeoutExpired:
        return (
            f"sbatch --test-only gave no answer in {submit_lanes.SBATCH_TEST_SECONDS:g} s, "
            "so whether Slurm takes the job is unknown", None,
        )
    lines = [line.strip() for line in (result.stderr + result.stdout).splitlines()]
    said = " ".join(line for line in lines if line) or f"exit {result.returncode}"
    if result.returncode != 0:
        return f"Slurm refuses the job: {said}", None
    return None, submit_lanes._TEST_JOB.sub("", said, count=1)


def relion_sbatch(command: list[str]) -> str:
    """Run sbatch, and return the job's ID."""
    try:
        result = subprocess.run(
            command, cwd=submit_lanes.ROOT, check=True, capture_output=True, text=True
        )
    except subprocess.CalledProcessError as error:
        said = (error.stderr or "").strip() or f"exit {error.returncode}"
        raise submit_lanes.SubmitError(f"sbatch refused it: {said}", []) from error
    except OSError as error:
        raise submit_lanes.SubmitError(f"could not run sbatch: {error}", []) from error
    # --parsable prints "id;cluster" on a multi-cluster setup.
    return result.stdout.strip().split(";")[0]


def submit_relion(args: argparse.Namespace, argv: list[str] | None) -> int:
    """--submit: an export's relion_commands.sh in a Slurm job, on the stage options of
    a lane of its project; with --before-after, the two reconstructions of its last
    Refine3D's particles and the export's check (before_after_text) instead. The dry run
    prints the sbatch command and every problem; the submission is refused while there
    is one."""

    folder = args.submit.resolve()
    try:
        kind, project = relion_export_of(folder)
    except ValueError as error:
        print(red(f"cannot submit: {error}", sys.stderr), file=sys.stderr)
        return 2
    text, cfg = run_series.read_config(args.config)
    lane = submit_lanes.plan(cfg, args.config)
    problems: list[str] = []
    commands = folder / "relion_commands.sh"
    before_after: BeforeAfterPlan | None = None
    next_round: RoundPlan | None = None
    script = ""
    if args.before_after:
        recipe, job_name = RELION_BEFORE_AFTER, f"relion-ba-{folder.name}"
        tasks, threads, default_time = BEFORE_AFTER_JOB
        before_after, found = before_after_plan(folder, project)
        problems += found
        if before_after is not None:
            script = before_after_text(before_after)
            wrap = f"bash {BEFORE_AFTER}/{before_after.refine.name}/before_after.sh"
        else:
            wrap = f"bash {BEFORE_AFTER}/<job>/before_after.sh"
        # Its reconstructions use CPUs only: a GPU stage lends where it runs, not a GPU.
        stage, why = relion_stage(lane, args.stage, gpu=False)
        if why:
            problems.append(why)
    elif args.binning is not None:
        recipe, job_name = RELION_ROUND, f"relion-round-{folder.name}"
        tasks, threads, default_time = RELION_JOB["class"]
        wrap = f"bash {ROUNDS}/<job>/commands.sh"
        if kind != "class":
            problems.append(
                "a round goes on from a Refine3D of a class's export: an export of picks or "
                "particles leaves refinement to the person, and has no mask to resample"
            )
        else:
            next_round, found = round_plan(folder, args.binning, args.ini_high)
            problems += found
            if next_round is not None:
                script = round_text(next_round)
                wrap = f"bash {ROUNDS}/{next_round.out.name}/commands.sh"
        stage, why = relion_stage(lane, args.stage, gpu=True)
        if why:
            problems.append(why)
        elif stage is not None and not asks_gpu(stage.sbatch):
            problems.append(
                f"stage {stage.name!r} of {args.config} asks for no GPU, and Refine3D needs "
                "one: name a GPU stage with --stage"
            )
    else:
        recipe, job_name, wrap = RELION_ACTION, f"relion-{folder.name}", "./relion_commands.sh"
        tasks, threads, default_time = RELION_JOB[kind]
        if not commands.is_file():
            problems.append(f"{folder} has no relion_commands.sh")
        elif not os.access(commands, os.X_OK):
            problems.append(
                f"{commands} is not executable; the job runs it as ./relion_commands.sh"
            )
        ran = [f"{name}/" for name in RELION_FOLDERS if (folder / name).exists()]
        if ran:
            problems.append(
                f"RELION has run in {folder} before ({', '.join(ran)} there), and "
                "relion_commands.sh would write over it: export again to a new --out, or "
                "move them away yourself"
            )
        stage, why = relion_stage(lane, args.stage, gpu=kind == "class")
        if why:
            problems.append(why)
        elif stage is not None and kind == "class" and not asks_gpu(stage.sbatch):
            problems.append(
                f"stage {stage.name!r} of {args.config} asks for no GPU, and Refine3D needs "
                "one: name a GPU stage with --stage"
            )
    options_of_stage = stage.sbatch if stage else ()
    kept = [
        option for option in options_of_stage
        if _RELION_KEPT.match(option) and not (args.before_after and _GPU_OPTION.match(option))
    ]
    left = [option for option in options_of_stage if option not in kept]
    fixed = [key for key in RELION_FIXED if key in os.environ] if not args.before_after else []
    if fixed:
        problems.append(
            f"{', '.join('$' + key for key in fixed)} set in this shell would reach the job "
            f"and change relion_commands.sh's ranks or threads from the {tasks} task(s) of "
            f"{threads} CPUs it asks for: unset {' '.join(fixed)}"
        )
    missing = relion_missing(os.environ)
    if missing:
        problems.append(missing)
    try:
        queued = submit_lanes.queued_jobs()
    except subprocess.CalledProcessError as error:
        said = (error.stderr or "").strip() or f"exit {error.returncode}"
        problems.append(f"squeue failed ({said}), so it is unknown whether this RELION runs already")
        queued = []
    if queued is None:
        print(yellow("not checked whether this RELION runs already: no squeue here", sys.stderr),
              file=sys.stderr)
    problems += relion_jobs(project, folder, queued or [])

    options = [
        "--nodes=1", f"--ntasks={tasks}", f"--cpus-per-task={threads}",
        f"--time={args.time or default_time}", *kept,
        f"--job-name={job_name}", f"--chdir={folder}", "--export=ALL",
    ]
    said = None
    if stage is not None:
        slurm = relion_slurm(options, wrap)
        if slurm is not None:
            refused, said = slurm
            if refused:
                problems.append(refused)
    command = ["sbatch", "--parsable", *options, "--wrap", wrap]
    record: dict[str, Any] = {
        "recipe": recipe,
        "config": str(folder),
        "series": None,
        "project": project,
        "kind": kind,
    }
    if args.before_after:
        record["refine"] = before_after.refine.name if before_after else None
        record["script_sha256"] = hashlib.sha256(script.encode()).hexdigest() if script else None
    elif args.binning is not None:
        record["round"] = next_round.record() if next_round else None
        record["script_sha256"] = hashlib.sha256(script.encode()).hexdigest() if script else None
    else:
        record["commands_sha256"] = (
            hashlib.sha256(commands.read_bytes()).hexdigest() if commands.is_file() else None
        )
    record |= {
        "lane": submit_lanes._repo_relative(args.config),
        "lane_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "stage": stage.name if stage else None,
        "sbatch": options,
        "env": {key: os.environ.get(key, "") for key in RELION_VARIABLES},
    }

    # Red with a refusal below, green without one.
    print((red if problems else green)(f"# RELION in a job: {folder}"))
    if args.before_after:
        if before_after is not None:
            print(
                f"  before and after: RELION reconstructs the {before_after.particles} particles "
                f"of Refine3D/{before_after.refine.name} twice, the same way, at the poses it "
                f"started from ({before_after.started_from}) and at those it ended with, into "
                f"{BEFORE_AFTER}/{before_after.refine.name}/"
            )
            print(
                f"  box {before_after.box} at bin {before_after.binning}, symmetry "
                f"{before_after.symmetry}; then scripts/show_relion.py {folder} compares them"
            )
            check = before_after.check
            print(
                f"  and checks the export's geometry on series {check['series']} "
                f"({check['tomogram']}): scripts/relion_particle_check.py"
                if check else f"  {before_after.check_note}"
            )
    elif args.binning is not None:
        if next_round is not None:
            one = next_round
            print(
                f"  next round from {one.start} (bin {one.from_binning}, {one.from_pixel:.3f} A, "
                f"box {one.from_box}; {one.particles} particles): RELION extracts them again "
                f"at bin {one.binning} ({one.pixel:.3f} A, box {one.box}, --bin "
                f"{one.relion_bin}) into {one.extract}"
            )
            print(
                f"  then {one.refine}: gold-standard, local searches, symmetry {one.symmetry}, "
                f"from {one.start}'s map low-passed to {one.ini_high:g} A ({one.ini_high_from}), "
                f"with the export's mask; both resampled to {one.box} voxels in "
                f"{ROUNDS}/{one.out.name}/"
            )
    else:
        what = (
            "Extract, then a gold-standard Refine3D from the MRA's poses"
            if kind == "class"
            else "Extract, and the average at the picks' poses where they have them"
        )
        print(f"  relion_commands.sh of a {kind} export: {what}")
    if stage is not None:
        print(f"  where: stage {stage.name!r} of {args.config}: {' '.join(kept) or 'nothing set'}")
        if left:
            print(
                f"  not taken from it: {' '.join(left)}; the job asks for {tasks} task(s) of "
                f"{threads} CPUs on one node"
            )
    for key in RELION_VARIABLES:
        print(f"  ${key} = {os.environ[key]}" if os.environ.get(key) else f"  ${key} unset")
    print(f"  {shlex.join(command)}")
    if said:
        print(f"  Slurm: {said}")
    for problem in problems:
        print(red(f"{'would refuse' if args.dry_run else 'refused'}: {problem}", sys.stderr),
              file=sys.stderr)
    if problems and not args.dry_run:
        return 2
    who = submit_lanes._who()
    if not args.dry_run:
        why = refusal(
            record, who, args.reason, submit_lanes.read_journal(project), datetime.now(UTC),
            what="a submission", then="submit",
        )
        if why:
            print(red(f"refused: {why}", sys.stderr), file=sys.stderr)
            return 2

    # Journaled before sbatch, as a lane is: one dry run stands for one submission.
    entry: dict[str, Any] = {
        **who,
        "at": submit_lanes._now(),
        "recipe": recipe,
        "config": record["config"],
        "argv": [sys.argv[0], *(sys.argv[1:] if argv is None else argv)],
        "plan": record,
        "plan_sha256": submit_lanes._digest(record),
        "reason": args.reason,
    }
    if args.dry_run:
        entry |= {"event": "dry-run", "problems": problems}
    else:
        entry |= {"event": "submit", "id": uuid.uuid4().hex[:12],
                  "code": submit_lanes.code_version()}
    try:
        journal = submit_lanes.write_journal(project, entry)
    except OSError as error:
        if not args.dry_run:
            print(red(f"refused: cannot write the project's journal: {error}", sys.stderr),
                  file=sys.stderr)
            return 2
        print(yellow(f"not journaled: {error}", sys.stderr), file=sys.stderr)
    else:
        print(f"recorded in {submit_lanes._repo_relative(journal)}")
    if args.dry_run:
        if who["assistant"]:
            print((red if problems else green)(submit_lanes.next_step(bool(problems))))
        print("dry run: nothing submitted")
        return 0

    closing = {"config": record["config"], "recipe": recipe, "id": entry["id"],
               "user": who["user"]}
    # Written now, after the gate, for the job to run: the folder holds only what the job
    # reads until it starts, and goes again if sbatch refuses.
    written = before_after.out if before_after else next_round.out if next_round else None
    if before_after is not None:
        before_after.out.mkdir(parents=True)
        (before_after.out / "before_after.sh").write_text(script)
    if next_round is not None:
        write_round(next_round, script)
    try:
        job = relion_sbatch(command)
    except submit_lanes.SubmitError as error:
        if written is not None:
            shutil.rmtree(written)
        _close_relion(project, closing, "submit-failed", jobs={}, error=str(error))
        print(red(f"refused: {error}", sys.stderr), file=sys.stderr)
        return 2
    _close_relion(project, closing, "submitted", jobs={recipe: job})
    print(green(f"submitted: job {job}"))
    print(f"log: {folder / f'slurm-{job}.out'}   watch: squeue -u $USER")
    if written is not None:
        print(f"once it has ended: python3 scripts/show_relion.py {folder}")
    return 0


def _close_relion(project: str, closing: dict[str, Any], event: str, **fields: Any) -> None:
    """The entry that says how a journaled submission ended."""
    try:
        submit_lanes.write_journal(
            project, {"at": submit_lanes._now(), "event": event, **closing, **fields}
        )
    except OSError as error:
        # The job is queued regardless.
        print(yellow(f"not journaled: {error}", sys.stderr), file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, help="<project>/mra/<NAME>, with --class")
    parser.add_argument("--class", dest="channel", type=int)
    parser.add_argument(
        "--particles",
        nargs="+",
        metavar="ARTIFACT_ID",
        help="instead of a class: picks or particle stacks of --project, one per series, "
        "by their ids in the registry",
    )
    parser.add_argument(
        "--box",
        type=int,
        help="with --particles: the box RELION extracts, even (default: the stacks' own; "
        "picks have none)",
    )
    parser.add_argument("--iteration", type=int, help="default: the last finished")
    parser.add_argument(
        "--agree", type=_class_spec, help="RUN:CLASS: keep only particles also in this run's class"
    )
    parser.add_argument("--project", type=Path, help="default: the run's own")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--stack-binning",
        type=int,
        help=f"default: the least that makes the stack's pixel {MIN_STACK_PIXEL} A or more",
    )
    parser.add_argument(
        "--binning",
        type=int,
        help="RELION's pixel as a binning of the raw tilt images, as a lane counts it "
        "(default: the tomograms', the MRA's pixel): the export's Extract and Refine3D run "
        "there, the class average and mask resampled to it. With --submit: the next round, "
        "extracted again at this binning from the export's last finished Refine3D",
    )
    parser.add_argument(
        "--min-distance",
        type=float,
        help="voxels; duplicates are closer (default: a quarter of the box)",
    )
    parser.add_argument("--seed", type=int, default=0, help="for the halves")
    parser.add_argument("--hand", type=int, choices=(-1, 1), default=-1)
    parser.add_argument("--dose-per-tilt", type=float, help="e/A^2, when the mdoc has none")
    parser.add_argument(
        "--ini-high",
        type=float,
        help=f"A: Refine3D's starting low-pass of the reference (default: {INI_HIGH:g} A; "
        "for a round with --submit --binning, the resolution the last Refine3D reached)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--reason",
        help="what was asked and by whom, in English, for the project's journal; required "
        "from the assistant",
    )
    parser.add_argument("--relion-check", help="relion_tomo_reconstruct_particle (RELION 5)")
    parser.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    )
    parser.add_argument(
        "--submit",
        type=Path,
        metavar="EXPORT",
        help="instead of exporting: submit a written export's relion_commands.sh as a Slurm "
        "job, with --config",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="with --submit: a lane config of the project, whose stage says where the job "
        "runs and its memory",
    )
    parser.add_argument(
        "--stage",
        help="with --submit: that stage, by name (default: of the lane's GPU stages for a "
        "class, or its stages without a GPU for picks or particles, the MRA's, else the "
        "last)",
    )
    parser.add_argument(
        "--time",
        help="with --submit: the job's time limit (default: 1-00:00:00 for a class and for "
        "a round, 12:00:00 for picks or particles, 02:00:00 with --before-after)",
    )
    parser.add_argument(
        "--before-after",
        action="store_true",
        help="with --submit: instead of relion_commands.sh, a job in which RELION "
        "reconstructs the particles of the export's last Refine3D at the poses it started "
        "from and at those it ended with, and checks the export's geometry; "
        "scripts/show_relion.py then says whether RELION improved the map",
    )
    args = parser.parse_args(argv)
    if args.before_after and args.submit is None:
        parser.error("--before-after goes with --submit <export>")
    if args.binning is not None and args.binning < 1:
        parser.error("--binning is a whole number of raw pixels, 1 or more")
    if args.before_after and args.binning is not None:
        parser.error("--before-after measures the last Refine3D at its own binning: leave out "
                     "--binning")
    if args.submit is not None and args.ini_high is not None and args.binning is None:
        parser.error("--ini-high goes with an export, or with --submit --binning for a round; "
                     "relion_commands.sh has its own")
    if args.submit is not None:
        given = [
            option for option, value in (
                ("--run", args.run), ("--class", args.channel), ("--particles", args.particles),
                ("--box", args.box), ("--iteration", args.iteration), ("--agree", args.agree),
                ("--project", args.project), ("--out", args.out),
                ("--stack-binning", args.stack_binning), ("--min-distance", args.min_distance),
                ("--dose-per-tilt", args.dose_per_tilt), ("--relion-check", args.relion_check),
            )
            if value is not None
        ]
        if given:
            parser.error(f"--submit runs an export written already: leave out {', '.join(given)}")
        if args.config is None:
            parser.error("--submit needs --config, a lane config of the export's project")
        return submit_relion(args, argv)
    if args.config is not None or args.stage is not None or args.time is not None:
        parser.error("--config, --stage and --time go with --submit")
    if args.ini_high is None:
        args.ini_high = INI_HIGH
    if args.particles:
        if args.run or args.channel is not None or args.agree or args.iteration is not None:
            parser.error("--particles exports picks or stacks, not a class: leave out "
                         "--run, --class, --iteration and --agree")
        if args.project is None:
            parser.error("--particles needs --project, the project they are in")
    else:
        if args.run is None or args.channel is None:
            parser.error("give --run and --class, or --particles with --project")
        if args.box is not None:
            parser.error("--box is for --particles; a class has the MRA's box")
    try:
        plan = make_plan(args)
    except (KeyError, ValueError) as error:
        print(red(f"cannot export: {error}", sys.stderr), file=sys.stderr)
        return 2
    for line in describe(plan):
        print(yellow(line) if line.lstrip().startswith("note:") else line)
    if plan.out.exists():
        print(red(f"{plan.out} is there already; an export is never written over", sys.stderr),
              file=sys.stderr)
        return 2
    record = plan_record(plan, args)
    who = submit_lanes._who()
    project = str(plan.project)
    if not args.dry_run:
        why = refusal(
            record, who, args.reason, submit_lanes.read_journal(project), datetime.now(UTC)
        )
        if why:
            print(red(f"refused: {why}", sys.stderr), file=sys.stderr)
            return 2
    # Journaled before anything is written, as a submission is before its sbatch: one
    # dry run stands for one export.
    entry: dict[str, Any] = {
        **who,
        "at": submit_lanes._now(),
        "recipe": JOURNAL_ACTION,
        "config": record["config"],
        "argv": [sys.argv[0], *(sys.argv[1:] if argv is None else argv)],
        "plan": record,
        "plan_sha256": submit_lanes._digest(record),
        "reason": args.reason,
    }
    if args.dry_run:
        entry |= {"event": "dry-run", "problems": []}
    else:
        entry |= {
            "event": "submit",
            "id": uuid.uuid4().hex[:12],
            "code": submit_lanes.code_version(),
        }
    try:
        journal = submit_lanes.write_journal(project, entry)
    except OSError as error:
        if not args.dry_run:
            print(red(f"refused: cannot write the project's journal: {error}", sys.stderr),
                  file=sys.stderr)
            return 2
        print(yellow(f"not journaled: {error}", sys.stderr), file=sys.stderr)
    else:
        print(f"recorded in {journal}")
    if args.dry_run:
        # Nothing refused it, or it would have stopped above.
        print(green("dry run: nothing written"))
        return 0
    written = write(plan, args)
    for series in written["series"]:
        for note in series["notes"]:
            print(yellow(f"note, {series['name']}: {note}"))
    print(green(f"wrote {plan.out}"))
    hint = (
        particles_submit_hint(plan.out)
        if isinstance(plan.chosen, ParticleSet)
        else submit_hint(plan.out)
    )
    print(f"next, RELION in a job (README.md): {hint}")
    print(
        f"or, with the journal's checks: python3 scripts/export_relion.py --dry-run --submit "
        f"{plan.out} --config <a lane config of the project>"
    )
    if args.relion_check:
        return 0 if relion_check(plan, args.relion_check, args.threads) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
