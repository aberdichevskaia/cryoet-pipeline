#!/usr/bin/env python3
"""An MRA project with a classification mask, computed by Dynamo, replayed by the port.

When an MRA project's classification mask is not its alignment mask, Dynamo's MRA
plugin computes each particle's CC again under the classification mask
(`dpkproject.recomputeCC`, table column 11) and assigns the classes by it, not by the
search's CC (column 10). The port does the same in `dynamo_mra.mra_iteration` with
`classification_ccs`; scripts/dynamo_classification_cc_check.py measured that CC
alone against `dynamo_data_CC`. This script checks the whole: it makes a phantom
project here, has the installed Dynamo compute it, and runs
scripts/port_acceptance.py on it, which replays each iteration from Dynamo's own
inputs and compares the searches, the CCs under the classification mask, the classes
and the class averages.

The phantom: two maps, A (four blobs) and B (A and a fifth, faint blob), COUNT
particles, every other one B, each turned at random, cut by its own missing wedge and
under white noise, starting a few degrees from its true pose. The channels start from
A and from B. The alignment mask is a soft sphere; the classification mask a block
around the fifth blob, partly outside the box's sphere. Two iterations of one round:
the second starts from the first's class averages.

Decided before the run: PASSED when port_acceptance passes every iteration, Dynamo's
classes are its column 11's (port_acceptance checks it), and in every iteration
Dynamo's own column 10 would have put at least MOVED particles in another class than
column 11 did, so the classification mask decided something the port had to
reproduce.

    python scripts/dynamo_classification_mask_check.py --work <scratch folder> \\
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
from dynamo_classification_cc_check import BOX, phantom, run_dynamo, turned

from tomobear.backends.dynamo_search import wedge
from tomobear.dynamo_mra import assign
from tomobear.mra_setup import soft_sphere
from tomobear.reports.dynamo_project import read_table, write_em

COUNT = 80
# B's fifth blob and the noise: tuned on the port's own CC (2026-12-16) so that the
# block and the sphere disagree on about one particle in seven at the true poses.
FAINT, NOISE = 0.3, 0.4
ITERATIONS = 2
MOVED = 4
PROJECT = "cmask_check"
TAG, CC, CLASS = 0, 9, 33


def maps() -> tuple[np.ndarray, np.ndarray]:
    grid = np.indices((BOX,) * 3).astype(float)
    a = phantom()
    blob = np.exp(-((grid[0] - 12) ** 2 + (grid[1] - 17) ** 2 + (grid[2] - 6) ** 2)
                  / (2 * 1.5 ** 2))
    return a, a + FAINT * blob


def masks() -> tuple[np.ndarray, np.ndarray]:
    block = np.zeros((BOX,) * 3)
    block[8:17, 13:22, 2:11] = 1.0
    return soft_sphere(9, BOX, 2).astype(float), block


def table_text(angles: np.ndarray, tilts: list[tuple[int, int]]) -> str:
    lines = []
    for tag in range(1, COUNT + 1):
        row = [0.0] * 36
        row[0], row[1], row[2] = tag, 1, 1
        row[6:9] = angles[tag - 1]
        row[12] = 1  # ftype 1: a wedge about y
        row[13:15] = tilts[tag - 1]
        row[15:17] = [-90, 90]
        row[19] = 1
        row[23:26] = [100, 100, 100]
        lines.append(" ".join(f"{value:.10g}" for value in row))
    return "\n".join(lines) + "\n"


SETUP = f"""try
project = '{PROJECT}';
dynamo_vpr(project);
dynamo_vpr_put(project, '-data', 'particles');
dynamo_vpr_put(project, '-nref', '2');
dynamo_vpr_put(project, '-mra', '1');
dynamo_vpr_put(project, '-template', 'seeds');
dynamo_vpr_put(project, '-table', 'tables');
dynamo_vpr_put(project, '-fmask', 'fmasks');
dynamo_vpr_put(project, '-mask', 'mask_align.em');
dynamo_vpr_put(project, '-cmask', 'mask_classify.em');
dynamo_vpr_put(project, '-smask', 'mask_align.em');
dynamo_vpr_put(project, '-ite_r1', '{ITERATIONS}');
dynamo_vpr_put(project, '-nref_r1', '2');
dynamo_vpr_put(project, '-mra_r1', '1');
dynamo_vpr_put(project, '-thrm_r1', '0');
dynamo_vpr_put(project, '-cr_r1', '12');
dynamo_vpr_put(project, '-cs_r1', '6');
dynamo_vpr_put(project, '-ir_r1', '12');
dynamo_vpr_put(project, '-is_r1', '6');
dynamo_vpr_put(project, '-rf_r1', '1');
dynamo_vpr_put(project, '-rff_r1', '2');
dynamo_vpr_put(project, '-high_r1', '2');
dynamo_vpr_put(project, '-low_r1', '10');
dynamo_vpr_put(project, '-dim_r1', '{BOX}');
dynamo_vpr_put(project, '-lim_r1', '[2,2,2]');
dynamo_vpr_put(project, '-limm_r1', '1');
dynamo_vpr_put(project, '-sym_r1', 'c1');
for r = 2:8, dynamo_vpr_put(project, sprintf('-ite_r%d', r), '0'); end
dynamo_vpr_put(project, '-destination', 'standalone');
dynamo_vpr_put(project, '-cores', '__CORES__');
dynamo_vpr_check(project);
dynamo_vpr_unfold(project);
disp('SETUP DONE');
catch e
disp(getReport(e, 'extended'));
end
"""


def make(work: Path) -> None:
    rng = np.random.default_rng(20261216)
    a, b = maps()
    tilts = [(-60 + int(rng.integers(-10, 11)), 60 + int(rng.integers(-10, 11)))
             for _ in range(COUNT)]
    truths = np.column_stack([rng.uniform(0, 360, COUNT),
                              np.degrees(np.arccos(rng.uniform(-1, 1, COUNT))),
                              rng.uniform(0, 360, COUNT)])
    for folder in ("particles", "seeds", "tables", "fmasks"):
        (work / folder).mkdir(parents=True)
    for index in range(COUNT):
        signal = turned((a, b)[index % 2], truths[index])
        cut = np.fft.ifftn(np.fft.fftn(signal) * np.fft.ifftshift(wedge(BOX, tilts[index]))).real
        particle = cut + rng.normal(0, NOISE, signal.shape)
        write_em(work / "particles" / f"particle_{index + 1:05d}.em", particle.astype(np.float32))
    starts = truths + rng.normal(0, 3, truths.shape)
    for channel, seed in enumerate((a, b), 1):
        write_em(work / "seeds" / f"template_initial_ref_{channel:03d}.em",
                 seed.astype(np.float32))
        write_em(work / "fmasks" / f"fmask_initial_ref_{channel:03d}.em",
                 np.ones((BOX,) * 3, dtype=np.float32))
        (work / "tables" / f"table_initial_ref_{channel:03d}.tbl").write_text(
            table_text(starts, tilts))
    align, classify = masks()
    write_em(work / "mask_align.em", align.astype(np.float32))
    write_em(work / "mask_classify.em", classify.astype(np.float32))
    (work / "truth.txt").write_text("".join(f"{index + 1} {index % 2 + 1}\n"
                                            for index in range(COUNT)))


def refined(work: Path, number: int) -> dict[int, np.ndarray]:
    folder = work / PROJECT / "results" / f"ite_{number:04d}" / "averages"
    tables = {}
    for channel in (1, 2):
        path = folder / f"refined_table_ref_{channel:03d}_ite_{number:04d}.tbl"
        if path.exists():
            table = read_table(path)
            tables[channel] = table[np.argsort(table[:, TAG], kind="stable")]
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", required=True, help="Scratch folder; its contents are replaced.")
    parser.add_argument("--dynamo", default=str(Path.home() / "Downloads" /
                                                "dynamo-v-1.1.511_MCR-9.8.0_MACI64_withMCR"))
    parser.add_argument("--cores", type=int, default=4)
    args = parser.parse_args(argv)
    work, dynamo = Path(args.work).resolve(), Path(args.dynamo).expanduser().resolve()
    if work.exists():
        shutil.rmtree(work)
    make(work)

    output = run_dynamo(dynamo, work, SETUP.replace("__CORES__", str(args.cores)))
    if "SETUP DONE" not in output:
        print(f"FAILED: Dynamo did not set the project up; see {work / 'dynamo.log'}")
        return 1
    with open(work / "project.log", "w") as log:
        subprocess.run([str(dynamo / "MacOS" / "run_dynamo_execute_project.sh"),
                        str(dynamo / "MCRforMac"), PROJECT], cwd=work, stdout=log,
                       stderr=subprocess.STDOUT, timeout=7200)

    failures = []
    truth = np.arange(COUNT) % 2 + 1
    for number in range(1, ITERATIONS + 1):
        tables = refined(work, number)
        if len(tables) != 2:
            failures.append(f"iteration {number}: Dynamo left {len(tables)} refined tables of 2; "
                            f"see {work / 'project.log'}")
            continue
        theirs = tables[1][:, CLASS].astype(int)
        by_search = assign({channel: table[:, CC] for channel, table in tables.items()})
        moved = int(np.sum(by_search != theirs))
        print(f"iteration {number}: Dynamo's classes {int(np.sum(theirs == truth))} of {COUNT} "
              f"true, by column 10 {int(np.sum(by_search == truth))}; the classification mask "
              f"moved {moved} particles")
        if moved < MOVED:
            failures.append(f"iteration {number}: the classification mask moved {moved} "
                            f"particles, under {MOVED}: nothing to reproduce")
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        return 1

    print("\nport_acceptance.py, every particle:", flush=True)
    replay = subprocess.run([sys.executable, str(Path(__file__).with_name("port_acceptance.py")),
                             str(work / PROJECT), "--particles", "0",
                             "--workers", str(args.cores)])
    if replay.returncode != 0:
        print("FAILED: the port's replay")
        return 1
    print("PASSED: the port classifies under the classification mask as Dynamo does")
    return 0


if __name__ == "__main__":
    sys.exit(main())
