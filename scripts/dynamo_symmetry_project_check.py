#!/usr/bin/env python3
"""Symmetrized projects computed by Dynamo, replayed by the port.

A round's `sym` makes Dynamo symmetrize each channel's starting reference before the
search prepares it, with the Fourier coverage of the average it is
(`preprocessReferences`), and, with a classification mask, the reference of the CCs
computed again under it, without a coverage (`recomputeCC`). The port does the same in
`dynamo_mra.mra_iteration` with `symmetrize`, which scripts/dynamo_symmetry_check.py
measured alone against `dynamo_sym`. This script checks the whole on two phantom
projects it makes here, has the installed Dynamo compute, and replays with
scripts/port_acceptance.py, which compares each prepared reference, the searches, the
classes, the class averages and their coverages with Dynamo's:

- `sym_mra`: two channels (MRA) from the two phantom maps of
  scripts/dynamo_classification_mask_check.py, with its classification mask; round 1 c3
  at the full box, round 2 c2 at dim 16 of 24, one iteration each;
- `sym_map`: one channel without MRA (a map seed), c4, two iterations;
- `helix_mra` (2026-12-17): as `sym_mra`, round 1 'h[-40,3,3]' (three copies) at the
  full box, round 2 'h[25,2.5]' (Dynamo's default repetitions) at dim 16 of 24, where
  Dynamo takes the rise in px of the 16 px box for the search (five copies) and of the
  24 px box for the classification CCs (seven);
- `helix_map`: as `sym_map`, 'h[-40,3,3]'.

Every particle stands nearly upright (tilt within a few degrees of 0, turned at random
about z), so their missing wedges, turned about z, leave the averages a missing cone
about z: a coverage that varies inside the sphere after the turns, by which Dynamo
divides the symmetrized reference's spectrum from iteration 2 on.

Decided before the run: PASSED when port_acceptance passes every iteration of the
projects run, and in iteration 2 of each, every channel's starting coverage, turned and
averaged as `symmetrize` turns it, varies inside the sphere (sample std of 1e-5 or
more), so that the division was there to reproduce. The helical projects were added
with the same rule, before their first run.

    python scripts/dynamo_symmetry_project_check.py --work <scratch folder> \\
        [--dynamo ~/Downloads/dynamo-v-1.1.511_MCR-9.8.0_MACI64_withMCR] [--cores 4]

Run one Dynamo project at a time: two parallel pools on one machine collide.
Exit status 0 when it PASSED, 1 when not.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from dynamo_classification_cc_check import BOX, run_dynamo, turned
from dynamo_classification_mask_check import COUNT, NOISE, maps, masks, table_text

from tomobear.backends.dynamo_search import (
    _inner_sphere,
    dynamo_csym,
    dynamo_hsym,
    helical_repetitions,
    read_symmetry,
    wedge,
)
from tomobear.reports.dynamo_project import read_em, write_em

TILT_SPREAD = 4.0
ROUND = {"cr": "12", "cs": "6", "ir": "12", "is": "6", "rf": "1", "rff": "2", "high": "2",
         "low": "10", "lim": "[2,2,2]", "limm": "1", "thrm": "0"}
PROJECTS = {
    "sym_mra": {"nref": 2, "rounds": [{"ite": 1, "sym": "c3", "dim": BOX},
                                      {"ite": 1, "sym": "c2", "dim": 16}]},
    "sym_map": {"nref": 1, "rounds": [{"ite": 2, "sym": "c4", "dim": BOX}]},
    "helix_mra": {"nref": 2, "rounds": [{"ite": 1, "sym": "h[-40,3,3]", "dim": BOX},
                                        {"ite": 1, "sym": "h[25,2.5]", "dim": 16}]},
    "helix_map": {"nref": 1, "rounds": [{"ite": 2, "sym": "h[-40,3,3]", "dim": BOX}]},
}
VARIES = 1e-5


def setup_script(name: str, nref: int, rounds: list[dict], classify: bool) -> str:
    # With one reference Dynamo reads each of them as a file, with more as a folder.
    sources = {"template": (f"{name}_seeds", "template_initial_ref_001.em"),
               "table": (f"{name}_tables", "table_initial_ref_001.tbl"),
               "fmask": (f"{name}_fmasks", "fmask_initial_ref_001.em")}
    lines = ["try", f"project = '{name}';", "dynamo_vpr(project);",
             "dynamo_vpr_put(project, '-data', 'particles');",
             f"dynamo_vpr_put(project, '-nref', '{nref}');",
             f"dynamo_vpr_put(project, '-mra', '{int(nref > 1)}');"]
    lines += [f"dynamo_vpr_put(project, '-{key}', '{folder if nref > 1 else folder + '/' + file}');"
              for key, (folder, file) in sources.items()]
    lines += ["dynamo_vpr_put(project, '-mask', 'mask_align.em');",
              "dynamo_vpr_put(project, '-smask', 'mask_align.em');"]
    # Without one, the alignment mask again, as dynamo_mra_setup.m gives it: unfold
    # aborts on the default my_mask.em, which does not exist.
    cmask = "mask_classify.em" if classify else "mask_align.em"
    lines.append(f"dynamo_vpr_put(project, '-cmask', '{cmask}');")
    for number, settings in enumerate(rounds, 1):
        values = {**ROUND, "ite": str(settings["ite"]), "nref": str(nref),
                  "mra": str(int(nref > 1)), "sym": settings["sym"], "dim": str(settings["dim"])}
        lines += [f"dynamo_vpr_put(project, '-{key}_r{number}', '{value}');"
                  for key, value in values.items()]
    lines += [f"for r = {len(rounds) + 1}:8, dynamo_vpr_put(project, sprintf('-ite_r%d', r), "
              "'0'); end",
              "dynamo_vpr_put(project, '-destination', 'standalone');",
              "dynamo_vpr_put(project, '-cores', '__CORES__');",
              "dynamo_vpr_check(project);", "dynamo_vpr_unfold(project);",
              "disp('SETUP DONE');", "catch e", "disp(getReport(e, 'extended'));", "end"]
    return "\n".join(lines) + "\n"


def make(work: Path) -> None:
    """The particles, nearly upright, and each project's seeds, tables and coverages."""

    rng = np.random.default_rng(20261216)
    a, b = maps()
    tilts = [(-60 + int(rng.integers(-10, 11)), 60 + int(rng.integers(-10, 11)))
             for _ in range(COUNT)]
    truths = np.column_stack([rng.uniform(0, 360, COUNT),
                              np.abs(rng.normal(0, TILT_SPREAD, COUNT)),
                              rng.uniform(0, 360, COUNT)])
    (work / "particles").mkdir(parents=True)
    for index in range(COUNT):
        signal = turned((a, b)[index % 2], truths[index])
        cut = np.fft.ifftn(np.fft.fftn(signal) * np.fft.ifftshift(wedge(BOX, tilts[index]))).real
        particle = cut + rng.normal(0, NOISE, signal.shape)
        write_em(work / "particles" / f"particle_{index + 1:05d}.em", particle.astype(np.float32))
    starts = truths + rng.normal(0, 3, truths.shape)
    starts[:, 1] = np.abs(starts[:, 1])
    for name, project in PROJECTS.items():
        for folder in ("seeds", "tables", "fmasks"):
            (work / f"{name}_{folder}").mkdir()
        for channel, seed in enumerate((a, b)[:project["nref"]], 1):
            write_em(work / f"{name}_seeds" / f"template_initial_ref_{channel:03d}.em",
                     seed.astype(np.float32))
            write_em(work / f"{name}_fmasks" / f"fmask_initial_ref_{channel:03d}.em",
                     np.ones((BOX,) * 3, dtype=np.float32))
            (work / f"{name}_tables" / f"table_initial_ref_{channel:03d}.tbl").write_text(
                table_text(starts, tilts))
    align, classify = masks()
    write_em(work / "mask_align.em", align.astype(np.float32))
    write_em(work / "mask_classify.em", classify.astype(np.float32))


def coverage_spread(work: Path, name: str, channel: int, symmetry: str) -> float | None:
    """The sample std, inside the sphere `symmetrize` reads, of iteration 2's starting
    coverage turned and averaged as `symmetrize` turns it; None without Dynamo's file."""

    path = (work / name / "results" / "ite_0002" / "starting_values"
            / f"fmask_starting_reference_ref_{channel:03d}_ite_0002.em")
    if not path.exists():
        return None
    coverage, operator = read_em(path), read_symmetry(symmetry)
    if operator.kind == "c":
        weights = dynamo_csym(coverage, operator.order)
    else:
        repetitions = helical_repetitions(len(coverage), operator.rise, operator.repetitions)
        weights = dynamo_hsym(coverage, operator.dphi, 0.0, repetitions)[0]
    inside = _inner_sphere(BOX, BOX // 2 - 2)
    return float(weights[inside].astype(float).std(ddof=1))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", required=True, help="Scratch folder; its contents are replaced.")
    parser.add_argument("--dynamo", default=str(Path.home() / "Downloads" /
                                                "dynamo-v-1.1.511_MCR-9.8.0_MACI64_withMCR"))
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--projects", nargs="+", choices=sorted(PROJECTS), default=list(PROJECTS),
                        help="Only these projects (default: all).")
    args = parser.parse_args(argv)
    work, dynamo = Path(args.work).resolve(), Path(args.dynamo).expanduser().resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    make(work)

    failures = []
    for name in args.projects:
        project = PROJECTS[name]
        script = setup_script(name, project["nref"], project["rounds"], project["nref"] > 1)
        output = run_dynamo(dynamo, work, script.replace("__CORES__", str(args.cores)))
        if "SETUP DONE" not in output:
            failures.append(f"{name}: Dynamo did not set it up; see {work / 'dynamo.log'}")
            continue
        print(f"{name}: computing in Dynamo", flush=True)
        with open(work / f"{name}.log", "w") as log:
            subprocess.run([str(dynamo / "MacOS" / "run_dynamo_execute_project.sh"),
                            str(dynamo / "MCRforMac"), name], cwd=work, stdout=log,
                           stderr=subprocess.STDOUT, timeout=7200)
        by_iteration = [settings["sym"] for settings in project["rounds"]
                        for _ in range(settings["ite"])]
        second = by_iteration[1]
        for channel in range(1, project["nref"] + 1):
            spread = coverage_spread(work, name, channel, second)
            if spread is None:
                failures.append(f"{name}: no iteration 2 coverage for channel {channel}; see "
                                f"{work / (name + '.log')}")
                continue
            print(f"{name}, channel {channel}: iteration 2's coverage, turned ({second}), has "
                  f"a std of {spread:.2e} inside the sphere")
            if spread < VARIES:
                failures.append(f"{name}, channel {channel}: the coverage does not vary "
                                f"({spread:.1e}); nothing divided to reproduce")
        print(f"\nport_acceptance.py on {name}, every particle:", flush=True)
        iterations = [str(number) for number in range(1, len(by_iteration) + 1)]
        replay = subprocess.run([sys.executable,
                                 str(Path(__file__).with_name("port_acceptance.py")),
                                 str(work / name), "--iterations", *iterations,
                                 "--particles", "0", "--workers", str(args.cores)])
        if replay.returncode != 0:
            failures.append(f"{name}: the port's replay")
        print(flush=True)
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("PASSED: the port symmetrizes as Dynamo does, the coverage division included")
    return 0


if __name__ == "__main__":
    sys.exit(main())
