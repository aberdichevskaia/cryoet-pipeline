#!/usr/bin/env python3
"""An MRA run with the pipeline's port: a Dynamo project's run again, beside it and
compared with it, or a new run set up from an export folder without Dynamo.

    python scripts/mra_port_run.py outputs/ryr1/dynamo/bin8-2x-pad/mra_pad_ssn_cone5 --device cuda
    python scripts/mra_port_run.py --export outputs/ryr1/dynamo/bin8-2x-pad \\
        --name mra_pad_ssn_g2atan3_port --seeds "subset subset noise" \\
        --schedule coarse_to_fine --first-lowpass 53.76 --last-lowpass 29.4 \\
        --diameter 340 --global-rounds 2 --device cuda

With --export, the pipeline's setup (`mra_setup.plan_from_export`) makes the plan from
the export folder and scripts/dynamo_mra_setup.m's variables, as that script made a
Dynamo project from them (the same seeds but for new noise in a noise seed, the same
mask and searches; scripts/compare_mra_setup.py checks it against Dynamo's), and the
run is written to <export>/<name>, with nothing to compare. With --source, --lane and
--series instead, the plan is made from the particle stacks of those series in the
pipeline project's registry, read where they are (`mra_setup.plan_from_registry`,
docs/mra_from_registry.md: the particles an export of the same arguments would copy),
and the run is written to <source>/mra/<name>. With --split and --half, a consensus
half of a split scripts/consensus_halves.py wrote of two runs of the registry is
refined from the split's start (`mra_setup.plan_from_split`, docs/halves_from_runs.md),
the run written beside the split. That is how the pipeline's own runs are made
(scripts/mra_port_run.sbatch with SOURCE, EXPORT or SPLIT, and NAME). The rest of
this text is about a Dynamo project given instead.

A run is written in the run-record layout (docs/run_records.md, `mra_runs.run_plan`):
plan.json, then setup/ and ite_0001/, ite_0002/, ... each with its run.json, the
particles' poses as Parquet and the maps as MRC. A run begun in Dynamo's layout before
2026-11-05 (settings/, results/, log.txt) is carried on in it to its end, by the writer
that began it (`dynamo_mra_project.run_mra_project`).

reads the Dynamo project's plan (dynamo_mra_project.plan_from_dynamo: its starting
table, seeds, soft mask, particles, and every iteration's search from that
iteration's card), runs it with the port and writes the run beside the Dynamo
project, named --name (default <project>_port):

- --device cuda (or mps, cpu): the torch kernel, float32 unless --dtype float64,
  with the particles dealt among --gpus devices (all the GPUs the job sees unless
  given), --per-gpu processes on each (1 unless given);
- --device numpy: the numpy kernel on --workers processes, the one the replays of
  Dynamo's CPU path checked.

Whatever the device, the seeds and the class averages are made on --workers threads;
they do not depend on it (`dynamo_search.average_class`).

Then it compares the two runs iteration by iteration: how many particles each puts
in the same class, and for those, how far apart their poses are (rotation in
degrees, shift in px) and their CCs. Two exact runs agree everywhere; float32
against Dynamo's float64 CPU parts with the particles whose best candidates tie
within rounding, and from them, through the class averages, more and more. The
same comparison between Dynamo's own GPU and CPU runs of one project is the
yardstick (cone5 against cone5_gpu).

A project the setup made and Dynamo never computed (scripts/dynamo_mra_mdc.sbatch
with SETUP_ONLY=1) is run the same way: Dynamo writes every iteration's card when
the setup unfolds a project, so the port follows the plan Dynamo would have
followed, and there is nothing to compare. That is how the pipeline's runs were
made until 2026-11-02, and how those runs carry on. A global round runs at the
card's dim, downsampled as Dynamo's CPU path does it (GLOBAL_FULL_BOX=1 at the setup
searches it at the full box instead).

A run already under --name carries on from its last finished iteration, so a job
that ran out of time is submitted again as it was; the run must follow the same
plan (the same seeds, mask, starting table and searches in every iteration it
finished), or it is refused. Each iteration starts from what the one before it
wrote, as Dynamo's do, so the run carried on ends as the unstopped one would have,
bit for bit wherever the kernel repeats itself bit for bit (the numpy one does, and
so did the two cone5 runs on A40s). A run that finished every iteration computes
nothing and is compared again. Both layouts are read through
`reports.classification_reader`, so either can be compared with a Dynamo project.

The comparison of classes alone, with chance levels, is
scripts/compare_dynamo_classes.py; the report, scripts/dynamo_classification_report.py.
Disposable, like the rest of scripts/.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from tomobear.backends.dynamo_search import euler_matrix, search_particles
from tomobear.dynamo_mra_project import (
    MraPlan,
    plan_from_dynamo,
    run_mra_project,
    torch_search,
)
from tomobear.mra_runs import Refused, run_plan
from tomobear.mra_setup import (
    SHIFT_LIMIT,
    class_selection,
    plan_from_classes,
    plan_from_export,
    plan_from_registry,
    plan_from_split,
    selected_particles,
)
from tomobear.mra_stop import EARLY_STOP, EarlyStop
from tomobear.reports.classification import ClassificationRun, PoseTable
from tomobear.reports.classification_reader import read_classification
from tomobear.symmetry_expansion import SymmetryExpansion


def _angle(first: np.ndarray, second: np.ndarray) -> float:
    relative = euler_matrix(first) @ euler_matrix(second).T
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(relative)) - 1) / 2))))


def _classes(run: ClassificationRun) -> dict[int, dict[int, int]]:
    """Each finished iteration's class of every particle."""

    return {iteration.number: {int(tag): channel for channel, result in iteration.classes.items()
                               for tag in result.members}
            for iteration in run.iterations}


def computed_by_dynamo(project: Path) -> bool:
    """Has Dynamo finished an iteration of the project, or was it only set up?"""

    return any(project.glob("results/ite_*/averages/refined_table_ref_*_ite_*.tbl"))


def compare(ours: Path, theirs: Path) -> None:
    """Iteration by iteration: same class, and for those, the poses and CCs."""

    runs = [read_classification(path, compute_initial_average=False) for path in (ours, theirs)]
    mine, dynamo = (_classes(run) for run in runs)
    print(f"{ours.name} against {theirs.name}:")
    for number in sorted(set(mine) & set(dynamo)):
        tags = sorted(set(mine[number]) & set(dynamo[number]))
        same = [tag for tag in tags if mine[number][tag] == dynamo[number][tag]]
        angles, shifts, ccs = [], [], []
        tables: dict[tuple[int, int], tuple[PoseTable, dict[int, int]]] = {}
        for tag in same:
            channel = mine[number][tag]
            rows = []
            for side, run in enumerate(runs):
                if (side, channel) not in tables:
                    assert run.poses is not None
                    table = run.poses((number, channel))
                    tables[(side, channel)] = (table, {int(one): row
                                                       for row, one in enumerate(table.tags)})
                table, index = tables[(side, channel)]
                rows.append((table, index[tag]))
            (first, i), (second, j) = rows
            angles.append(_angle(first.angles[i], second.angles[j]))
            shifts.append(float(np.linalg.norm(first.shifts[i] - second.shifts[j])))
            ccs.append(float(first.cc[i] - second.cc[j]))
        if not same:
            print(f"  iteration {number}: no particle in the same class")
            continue
        angle, shift, cc = (np.array(values) for values in (angles, shifts, ccs))
        print(f"  iteration {number}: same class {len(same):,} of {len(tags):,} "
              f"({100 * len(same) / len(tags):.1f}%); their poses: rotation median "
              f"{np.median(angle):.3f}, 95% {np.percentile(angle, 95):.3f}, max "
              f"{angle.max():.2f} deg; shift median {np.median(shift):.3f}, max "
              f"{shift.max():.2f} px; CC difference median {np.median(np.abs(cc)):.1e}, max "
              f"{np.abs(cc).max():.1e}")


def _spacing(export: Path) -> float | None:
    manifest = export / "export_manifest.json"
    return (json.loads(manifest.read_text()).get("pixel_spacing_angstrom")
            if manifest.exists() else None)


def _kernel(args: argparse.Namespace) -> tuple[Any, str, dict[str, Any]]:
    """The search the arguments ask for, its name for the cards of a run in Dynamo's
    layout, and the execution parameters a run record keeps."""

    if args.device == "numpy":
        return (search_particles, f"tomobear numpy, {args.workers} workers",
                {"kernel": "numpy", "workers": args.workers})
    devices = max(1, args.gpus)
    if args.device == "cuda" and args.gpus == 0:
        import torch

        devices = max(1, torch.cuda.device_count())
    search = torch_search(args.device, args.dtype, args.chunk, devices=devices,
                          per_device=args.per_gpu)
    destination = f"tomobear torch {args.device} {args.dtype} x{devices}"
    if args.per_gpu > 1:
        destination += f", {args.per_gpu} processes each"
    return search, destination, {"kernel": "torch", "device": args.device, "dtype": args.dtype,
                                 "devices": devices, "per_device": args.per_gpu,
                                 "chunk": args.chunk}


def dynamo_layout(run: Path) -> bool:
    """A run of the port begun in Dynamo's layout, before 2026-11-05, which is carried on
    in it: the port's writer of that layout marked each of its runs with
    settings/mirrors.json, which Dynamo's own projects do not have. Any other folder
    with files in it, a Dynamo project included, is refused by `run_plan`."""

    return (run / "settings" / "mirrors.json").is_file()


def compute(plan: MraPlan, run: Path, args: argparse.Namespace, spacing: float | None,
            early_stop: EarlyStop | None = None) -> None:
    """The plan into `run`, from where it stopped: in the run-record layout, or in Dynamo's
    for a run begun in it."""

    search, destination, execution = _kernel(args)
    if dynamo_layout(run):
        if early_stop is not None:
            raise SystemExit(f"REFUSED: {run.name} was begun in Dynamo's layout (before "
                             "2026-11-05), which has no early stop; leave out --early-stop")
        print(f"{run.name} was begun in Dynamo's layout (before 2026-11-05) and is carried on "
              "in it")
        run_mra_project(plan, run, search=search, destination=destination,
                        workers=args.workers, spacing=spacing, resume=True)
        return
    try:
        run_plan(plan, run, search=search, execution=execution, workers=args.workers,
                 early_stop=early_stop)
    except Refused as error:
        raise SystemExit(f"REFUSED: {error}") from None


# What a run asked for by hand gives, which a lane's [mra] gives instead: the setup's
# variables, the schedule's shape and early stop.
_SETUP_OPTIONS = (
    "seeds", "reference", "schedule", "first_lowpass", "last_lowpass", "diameter",
    "lowpass_steps", "mask_radius", "mask_edge", "mask_file", "global_rounds", "global_step",
    "global_full_box", "antialias", "cone_steps", "shift_limit", "data_folder",
    "symmetry_expansion", "symmetry_axis_offset", "rounds", "iterations_per_round",
    "refine_levels", "early_stop", "stop_patience", "angular_step", "lowpass", "highpass",
    "inplane_range", "inplane_step", "refine_factor", "search_box", "shift_centre",
    "classification_mask", "symmetry", "axis_offset",
)
# What only a run the pipeline sets up has: each refused with a Dynamo project, whose
# search is Dynamo's own (and whose classification mask is its
# settings/mask_classification.em).
_NEW_RUN_OPTIONS = (
    "rounds", "iterations_per_round", "refine_levels", "angular_step", "lowpass", "highpass",
    "inplane_range", "inplane_step", "refine_factor", "search_box", "shift_centre",
    "classification_mask", "symmetry", "axis_offset",
)


def _whole_numbers(text: str | None, flag: str) -> list[int] | None:
    """--iterations-per-round or --refine-levels: one whole number, or one per round."""

    if text is None:
        return None
    try:
        return [int(one) for one in text.split()]
    except ValueError:
        raise SystemExit(f"REFUSED: {flag} takes whole numbers, one or one per round; got "
                         f"{text!r}") from None


def _numbers(text: str | None, flag: str, unit: str) -> list[float] | None:
    """--angular-step, --lowpass and the rest given per round: numbers in `unit`, one or
    one per round."""

    if text is None:
        return None
    try:
        return [float(one) for one in text.split()]
    except ValueError:
        raise SystemExit(f"REFUSED: {flag} takes {unit}, one or one per round; got "
                         f"{text!r}") from None


def lane_plan(args: argparse.Namespace) -> tuple[MraPlan, Path, EarlyStop | None]:
    """The MRA a lane config's [mra] asks for over the defaults (docs/mra_in_lanes.md), on
    --source's particles of the lane's label, and its run folder: the plan a run asked for
    by hand with the same numbers gives, with how they were asked for beside them in
    plan.json (setup.request)."""

    import tomllib

    from tomobear.mra_lane import LaneMraError, config_sha256, lane_mra
    from tomobear.particle_sources import registry_particles

    text = args.config.read_text()
    digest = config_sha256(text)
    if args.config_sha256 is not None and digest != args.config_sha256:
        raise SystemExit(
            f"REFUSED: {args.config} has changed since it was submitted (sha256 {digest[:12]}, "
            f"submitted {args.config_sha256[:12]}): the MRA it asks for now is not the one its "
            "dry run showed; dry-run the lane and submit it again"
        )
    try:
        mra = lane_mra(tomllib.loads(text))
    except (LaneMraError, tomllib.TOMLDecodeError) as error:
        raise SystemExit(f"REFUSED: {args.config}: {error}") from None
    if args.name != mra.name:
        raise SystemExit(f"REFUSED: --name {args.name} is not the run {args.config} asks for, "
                         f"{mra.name}")
    source = args.source.resolve()
    if source != Path(mra.project).resolve():
        raise SystemExit(f"REFUSED: --source {args.source} is not the lane's project, "
                         f"{mra.project}")
    quiet = lambda _: None  # noqa: E731
    selection = None
    if mra.from_run is None:
        particles = registry_particles(source, mra.label, args.series, mra.decoy_label,
                                       log=quiet)
    else:
        # Part of an earlier run: the particles one of its iterations put in the classes
        # named, as that run read them.
        chosen = class_selection(source / "mra" / mra.from_run, mra.from_classes,
                                 iteration=mra.from_iteration, start_poses=mra.start_poses)
        named = chosen.particles
        if named["label"] != mra.label or list(named["series"]) != list(args.series):
            raise SystemExit(f"REFUSED: run {mra.from_run} read {named['label']!r} of series "
                             f"{' '.join(named['series'])}, not the lane's {mra.label!r} of "
                             f"{' '.join(args.series)}")
        particles = selected_particles(chosen, log=quiet)
        selection = {"run": mra.from_run, "iteration": chosen.iteration,
                     "classes": list(chosen.classes), "start_poses": chosen.start_poses,
                     "particles": len(chosen.tags)}
    print(f"the MRA of {args.config} (sha256 {digest[:12]}):")
    for line in mra.describe(particles.box, particles.pixel_size, len(particles.particles)):
        print(f"  {line}")
    options = mra.options(particles.pixel_size)
    if mra.from_run is None:
        plan = plan_from_registry(source, mra.label, args.series, mra.seeds,
                                  decoy_label=mra.decoy_label, workers=args.workers, **options)
    else:
        plan = plan_from_classes(chosen.run, chosen.classes, mra.seeds,
                                 iteration=chosen.iteration, start_poses=chosen.start_poses,
                                 workers=args.workers, **options)
    request = mra.request(args.config, text, particles.pixel_size, args.series, selection)
    return (replace(plan, setup={**plan.setup, "request": request}), source / "mra" / args.name,
            mra.early_stop)


def _early_stop(args: argparse.Namespace) -> EarlyStop | None:
    """--early-stop and --stop-patience, as the runner takes them; None when off."""

    if args.early_stop in (None, "off"):
        return None
    return EarlyStop(patience=args.stop_patience or EarlyStop().patience)


def new_run(args: argparse.Namespace) -> int:
    """A run set up without Dynamo, from an export folder or from a project's registry:
    nothing to compare it with."""

    options: dict[str, Any] = dict(
        schedule=args.schedule,
        first_lowpass=args.first_lowpass, last_lowpass=args.last_lowpass,
        diameter=args.diameter, lowpass_steps=args.lowpass_steps,
        mask_radius=args.mask_radius, mask_edge=args.mask_edge, mask_file=args.mask_file,
        classification_mask_file=args.classification_mask,
        global_rounds=args.global_rounds, global_step=args.global_step,
        global_full_box=args.global_full_box,
        cone_steps=[float(step) for step in args.cone_steps.split()],
        shift_limit=(SHIFT_LIMIT if args.shift_limit is None else
                     _numbers(args.shift_limit, "--shift-limit", "px")),
        antialias=args.antialias, workers=args.workers,
        rounds=args.rounds,
        iterations=_whole_numbers(args.iterations_per_round, "--iterations-per-round"),
        refine_levels=_whole_numbers(args.refine_levels, "--refine-levels"),
        angular_steps=_numbers(args.angular_step, "--angular-step", "degrees"),
        lowpass=_numbers(args.lowpass, "--lowpass", "A"),
        highpass=_numbers(args.highpass, "--highpass", "Fourier px"),
        inplane_range=_numbers(args.inplane_range, "--inplane-range", "degrees"),
        inplane_step=_numbers(args.inplane_step, "--inplane-step", "degrees"),
        refine_factor=_numbers(args.refine_factor, "--refine-factor", "numbers"),
        search_box=_whole_numbers(args.search_box, "--search-box"),
        shift_centre=None if args.shift_centre is None else args.shift_centre.split(),
        symmetry=None if args.symmetry is None else args.symmetry.split(),
        axis_offset=args.axis_offset,
    )
    if args.symmetry_expansion is not None:
        try:
            options["symmetry_expansion"] = SymmetryExpansion(
                args.symmetry_expansion, tuple(args.symmetry_axis_offset or (0.0, 0.0)))
        except ValueError as error:
            raise SystemExit(f"REFUSED: the setup: {error}") from None
    early_stop = _early_stop(args)
    try:
        if args.config is not None:
            plan, run, early_stop = lane_plan(args)
            where, spacing = args.source.resolve(), None
        elif args.export is not None:
            where = args.export.resolve()
            plan = plan_from_export(where, args.seeds.split(), data_folder=args.data_folder,
                                    reference_file=args.reference, **options)
            run, spacing = where / args.name, _spacing(where)
        elif args.source is not None:
            where = args.source.resolve()
            plan = plan_from_registry(where, args.lane, args.series, args.seeds.split(),
                                      decoy_label=args.decoy_lane,
                                      reference_file=args.reference, **options)
            run, spacing = where / "mra" / args.name, None
        else:
            where = args.split.resolve()
            plan = plan_from_split(where, args.half, **options)
            run, spacing = where.parent / args.name, None
    except ValueError as error:
        raise SystemExit(f"REFUSED: the setup: {error}") from None
    if args.iterations is not None:
        first = slice(0, args.iterations)
        plan = replace(plan, settings=plan.settings[first], cards=plan.cards[first],
                       mra=plan.mra[first],
                       symmetry=None if plan.symmetry is None else plan.symmetry[first])
    compute(plan, run, args, spacing, early_stop)
    print(f"{args.name} was set up from {where}: no Dynamo project to compare it with")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("project", type=Path, nargs="?",
                        help="the Dynamo MRA project to run again (or --export)")
    parser.add_argument("--name", default=None,
                        help="the port's project; default <project>_port, given with --export")
    parser.add_argument("--device", default="cuda",
                        help="cuda, mps or cpu for the torch kernel; numpy for the numpy one")
    parser.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    parser.add_argument("--chunk", type=int, default=256, help="torch: candidates per batch")
    parser.add_argument("--workers", type=int, default=1,
                        help="threads averaging the seeds and classes; with --device numpy, "
                        "also the processes searching")
    parser.add_argument("--gpus", type=int, default=0,
                        help="torch on cuda: how many GPUs to deal the particles among; "
                        "0 (default) for all the job sees")
    parser.add_argument("--per-gpu", type=int, default=1,
                        help="torch: processes sharing each device")
    parser.add_argument("--iterations", type=int, default=None,
                        help="only the first so many of the project's iterations")
    parser.add_argument("--compare-only", action="store_true",
                        help="compare an existing port run with the project, run nothing")
    registry = parser.add_argument_group(
        "a new run from a pipeline project's registry: the particle stacks of --series, read "
        "where they are; the setup's variables below")
    registry.add_argument("--source", type=Path, default=None,
                          help="the pipeline project (its artifacts.json and manifests/)")
    registry.add_argument("--lane", default=None,
                          help="the label of the particle stacks; leave out for unlabelled ones")
    registry.add_argument("--series", nargs="+", default=None,
                          help="the tilt-series, in the order to number them")
    registry.add_argument("--decoy-lane", default=None,
                          help="the label of decoy stacks of the same series, after the particles")
    registry.add_argument("--config", type=Path, default=None,
                          help="a lane config: the MRA its [mra] asks for over the defaults "
                          "(docs/mra_in_lanes.md), on --source's particles of the lane's label; "
                          "the setup's variables below are then left out")
    registry.add_argument("--config-sha256", default=None,
                          help="with --config: refuse it if its text has changed since the "
                          "submission that gave this sha256")
    halves = parser.add_argument_group(
        "a consensus half: one half of a split of two runs of the registry, refined from "
        "the split's start; the schedule's variables below")
    halves.add_argument("--split", type=Path, default=None,
                        help="the split, <project>/mra/<name> of consensus_halves.py split")
    halves.add_argument("--half", type=int, choices=(1, 2), default=None)
    setup = parser.add_argument_group(
        "a new run, set up from an export folder without Dynamo, with the variables of "
        "scripts/dynamo_mra_setup.m (see its header)")
    setup.add_argument("--export", type=Path, default=None,
                       help="an export folder of scripts/export_dynamo.py: particles/, initial.tbl")
    setup.add_argument("--seeds", default=None,
                       help='one kind per channel, e.g. "subset subset noise"; or "map" with '
                       "--reference")
    setup.add_argument("--reference", type=Path, default=None,
                       help="the map a 'map' seed refines from, in the particles' box")
    setup.add_argument("--schedule", default="fixed", choices=("fixed", "coarse_to_fine"))
    setup.add_argument("--first-lowpass", type=float, default=40.0, help="A (coarse_to_fine)")
    setup.add_argument("--last-lowpass", type=float, default=22.0, help="A (coarse_to_fine)")
    setup.add_argument("--lowpass", default=None,
                       help='A, one number or one per round, "40 33 28 25 22": each round\'s '
                       "low-pass in place of the schedule's (first to last for coarse_to_fine, "
                       "16 Fourier px for fixed), Dynamo's low; not with --first-lowpass, "
                       "--last-lowpass or --lowpass-steps")
    setup.add_argument("--highpass", default=None,
                       help="Fourier px, one number or one per round: Dynamo's high, the band's "
                       "low end (default 2)")
    setup.add_argument("--diameter", type=float, default=290.0,
                       help="A, the particle where it is widest: the angular steps and the mask")
    setup.add_argument("--lowpass-steps", default="angstrom", choices=("angstrom", "fourier"))
    setup.add_argument("--mask-radius", type=float, default=None,
                       help="px; default the particle's radius plus 3 px")
    setup.add_argument("--mask-edge", type=float, default=2.0, help="px")
    setup.add_argument("--mask-file", type=Path, default=None,
                       help="a mask of any shape in the particles' box, instead of the sphere")
    setup.add_argument("--classification-mask", type=Path, default=None,
                       help="a second mask in the particles' box: each particle's class is "
                            "chosen by its correlations under it, computed again after the "
                            "search (Dynamo's mask_classification); default the mask")
    setup.add_argument("--global-rounds", type=int, default=0,
                       help="the first rounds that search every orientation")
    setup.add_argument("--global-step", type=float, default=None,
                       help="deg: a coarser grid for the global rounds, refined to their step")
    setup.add_argument("--angular-step", default=None,
                       help='deg, one number or one per round, "18 8 7": each round\'s angular '
                       "step in place of atan(resolution / diameter), refined --refine-levels "
                       "times from it; not with --global-step")
    setup.add_argument("--global-full-box", action="store_true",
                       help="search the global rounds at the full box, not downsampled")
    setup.add_argument("--antialias", action="store_true",
                       help="not Dynamo's: low-pass every map to the global rounds' smaller box "
                       "before shrinking it, so finer noise does not fold into their band")
    setup.add_argument("--cone-steps", default="3",
                       help='the cones\' width in steps: one number or one per round, "5 5 3 3 3"; '
                       "0 keeps each particle's axis and turns it in plane only")
    setup.add_argument("--inplane-range", default=None,
                       help="deg, one number or one per round: Dynamo's inplane_range, how far "
                       "the search turns a particle about its axis (default the cone's width; "
                       "360 for the global rounds)")
    setup.add_argument("--inplane-step", default=None,
                       help="deg, one number or one per round: Dynamo's inplane_sampling "
                       "(default the round's angular step)")
    setup.add_argument("--refine-factor", default=None,
                       help="one number or one per round: Dynamo's refine_factor, each "
                       "refinement level's range in steps of the level before (default 2; the "
                       "step halves whatever it is)")
    setup.add_argument("--search-box", default=None,
                       help="px, even, one number or one per round: Dynamo's dim, the box each "
                       "round searches in, downsampled from the particles' (default the full box; "
                       "the global rounds' own smaller box); not with --global-full-box")
    setup.add_argument("--rounds", type=int, default=None,
                       help="how many rounds (default the schedule's: 5 for coarse_to_fine, "
                       "its low-pass in equal steps from first to last; 1 for fixed)")
    setup.add_argument("--iterations-per-round", default=None,
                       help='each round\'s iterations: one number or one per round, "1 1 1 2 3" '
                       "(default 1 per round for coarse_to_fine, 5 for fixed); not --iterations, "
                       "which runs only the first so many of the plan")
    setup.add_argument("--refine-levels", default=None,
                       help="how often each iteration refines its angular grid around a "
                       "particle's best angle, halving the step: 0 or more, one number or one "
                       "per round (default 2, three passes against the iteration's one "
                       "reference)")
    setup.add_argument("--early-stop", default=None, choices=EARLY_STOP,
                       help="fsc: end a round once no class's even/odd FSC at 0.5 reaches a "
                       "finer shell than its best, and go on with the next round; off "
                       "(default) computes every iteration (tomobear.mra_stop)")
    setup.add_argument("--stop-patience", type=int, default=None,
                       help="with --early-stop fsc: iterations in a row without a finer shell "
                       "that end a round (default 1, as RELION's auto-refine)")
    setup.add_argument("--shift-limit", default=None,
                       help="px of the particles' box, one number or one per round: how far a "
                       "particle may move from its shift centre, Dynamo's area_search "
                       f"(default {SHIFT_LIMIT:g})")
    setup.add_argument("--shift-centre", default=None,
                       help="box or previous, one or one per round: where the shift limit is "
                       "measured from, the box centre (default; Dynamo's area_search_modus 1) "
                       "or the shift the iteration starts from (modus 2)")
    setup.add_argument("--symmetry", default=None,
                       help="cN or h[dphi,rise], one or one per round: each reference "
                            "symmetrized about an N-fold z axis or along a helix about z "
                            "(rise in px of the particles' box, searched at it) before it "
                            "is searched with, as Dynamo's sym; default c1, none. Dynamo's "
                            "dN is not ported")
    setup.add_argument("--axis-offset", type=float, nargs="+", default=None, metavar="PX",
                       help="DX DY [DZ] px: the axis of the particles' average at their "
                       "starting poses runs through the box centre + (DX, DY), as "
                       "scripts/rotational_symmetry.py reports it; every particle is moved "
                       "so that it lands on the box's z axis, which --symmetry turns about "
                       "(dynamo_mra_setup.m's axis_offset)")
    setup.add_argument("--data-folder", default="particles")
    setup.add_argument("--symmetry-expansion", type=int, default=None, metavar="N",
                       help="not Dynamo's: read every particle N times, turned by k * 360 / N "
                       "about the reference's N-fold z axis (docs/symmetry_expansion.md); "
                       "particles of a registry or a split, local searches only")
    setup.add_argument("--symmetry-axis-offset", type=float, nargs=2, default=None,
                       metavar=("OX", "OY"),
                       help="px: the axis runs through the box centre + (OX, OY, 0), as "
                       "scripts/rotational_symmetry.py reports it (default 0 0)")
    args = parser.parse_args()
    if args.symmetry_axis_offset is not None and args.symmetry_expansion is None:
        parser.error("--symmetry-axis-offset goes with --symmetry-expansion")
    if args.axis_offset is not None and len(args.axis_offset) not in (2, 3):
        parser.error("--axis-offset takes DX DY or DX DY DZ px")
    if args.axis_offset is not None and args.symmetry_expansion is not None:
        parser.error("--symmetry-expansion turns its copies about --symmetry-axis-offset; "
                     "leave out --axis-offset")
    if args.stop_patience is not None and args.early_stop != "fsc":
        parser.error("--stop-patience goes with --early-stop fsc")
    if args.stop_patience is not None and args.stop_patience < 1:
        parser.error("--stop-patience is a whole number of iterations, at least 1")
    if args.lowpass is not None:
        ends = [name for name in ("first_lowpass", "last_lowpass", "lowpass_steps")
                if getattr(args, name) != parser.get_default(name)]
        if ends:
            parser.error("--lowpass gives every round's low-pass; leave out "
                         + ", ".join(f"--{name.replace('_', '-')}" for name in ends))
    if args.search_box is not None and args.global_full_box:
        parser.error("--search-box gives every round's box; leave out --global-full-box")

    given = [args.project is not None, args.export is not None, args.source is not None,
             args.split is not None]
    if sum(given) != 1:
        parser.error("give a Dynamo project, or --export, --source or --split for a new run; "
                     "one of them")
    if args.source is None and (args.series or args.lane or args.decoy_lane):
        parser.error("--series, --lane and --decoy-lane go with --source")
    if (args.split is None) != (args.half is None):
        parser.error("--split and --half go together")
    if args.split is not None:
        if args.name is None:
            parser.error("a half needs --name")
        if args.seeds is not None or args.reference is not None:
            parser.error("a half's seed is its split's start_reference.mrc; leave out --seeds "
                         "and --reference")
        if args.data_folder != "particles":
            parser.error("--data-folder is an export's; a half reads the stacks")
        if args.compare_only:
            parser.error("a new run has no Dynamo project to compare with")
        return new_run(args)
    if args.config is not None:
        if args.source is None or not args.series or args.name is None:
            parser.error("--config needs --source, --series and --name")
        if args.lane is not None or args.decoy_lane is not None:
            parser.error("--config takes the label from [lane] variant and the decoys from "
                         "[mra] decoy_label; leave out --lane and --decoy-lane")
        given = [name for name in _SETUP_OPTIONS if getattr(args, name) != parser.get_default(name)]
        if given:
            parser.error("--config takes the setup from the lane's [mra]; leave out "
                         + ", ".join(f"--{name.replace('_', '-')}" for name in given))
        if args.compare_only:
            parser.error("a new run has no Dynamo project to compare with")
        return new_run(args)
    if args.config_sha256 is not None:
        parser.error("--config-sha256 goes with --config")
    if args.export is not None or args.source is not None:
        if args.name is None or args.seeds is None:
            parser.error("a new run needs --name and --seeds")
        if args.source is not None and not args.series:
            parser.error("--source needs --series")
        if args.source is not None and args.data_folder != "particles":
            parser.error("--data-folder is an export's; a run from the registry reads the stacks")
        if args.compare_only:
            parser.error("a new run has no Dynamo project to compare with")
        return new_run(args)

    if args.antialias:
        parser.error("--antialias sets up a new run; a Dynamo project searches as Dynamo set "
                     "it up")
    shaped = [name for name in _NEW_RUN_OPTIONS if getattr(args, name) is not None]
    if shaped:
        parser.error(", ".join(f"--{name.replace('_', '-')}" for name in shaped)
                     + " sets up a new run; a Dynamo project searches as Dynamo set it up "
                     "(--iterations runs only the first so many of its iterations)")
    if args.early_stop is not None:
        parser.error("--early-stop needs the rounds of a run set up by the pipeline; a "
                     "Dynamo project's are Dynamo's")
    if args.symmetry_expansion is not None:
        parser.error("--symmetry-expansion sets up a new run; a Dynamo project reads its "
                     "particles as Dynamo set it up")
    project = args.project.resolve()
    out = project.parent / (args.name or f"{project.name}_port")
    computed = computed_by_dynamo(project)
    if args.compare_only and not computed:
        raise SystemExit(f"{project}: Dynamo has not computed it, so there is nothing to compare")
    if not args.compare_only:
        compute(plan_from_dynamo(project, iterations=args.iterations), out, args,
                _spacing(project.parent))
    if not computed:
        print(f"{project.name} was set up and not computed by Dynamo: nothing to compare")
        return 0
    compare(out, project)
    print(f"classes with chance levels: python scripts/compare_dynamo_classes.py {project} {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
