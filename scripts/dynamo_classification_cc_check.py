#!/usr/bin/env python3
"""Measure the port's classification CC against Dynamo's own, particle by particle.

When an MRA project's classification mask is not its alignment mask, Dynamo's MRA
plugin (`dynamo_plugin_post_multireference_tutorial.m`, 1.1.591's source) assigns each
particle by table column 11, which `dpkproject.recomputeCC` fills with
`dynamo_data_CC`: the particle at its found pose taken back to the reference's frame,
the reference filtered by the particle's rotated wedge, and their Pearson correlation
over the mask's nonzero voxels. The port's `classification_cc` is that, read from the
source; this script runs `dynamo_data_CC` itself on the same particles, poses, wedges,
reference and masks and sets the two side by side.

Three masks: a soft sphere inside the box's sphere, the whole box (its corners are
outside the sphere, so it tells whether the particle is kept only inside it), and an
off-centre block. The particle may or may not be kept inside the sphere; both are
computed, and the source does not say which `dynamo_shift_rot` does.

Decided before the run: PASSED when one of the two agrees with Dynamo to 1e-5 on every
particle of every mask, and the whole-box mask tells the two apart (they differ there by
more than that), so the agreement says which it is.

    python scripts/dynamo_classification_cc_check.py --work <scratch folder> \\
        [--dynamo ~/Downloads/dynamo-v-1.1.511_MCR-9.8.0_MACI64_withMCR]

Exit status 0 when it PASSED, 1 when not.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from tomobear.backends.dynamo_search import classification_cc, euler_matrix
from tomobear.mra_setup import soft_sphere
from tomobear.reports.dynamo_project import read_table, write_em

BOX = 24
COUNT = 8
TOLERANCE = 1e-5
TILTS = [(-60, 50), (-45, 60), (-55, 55), (-70, 40), (-50, 65), (-60, 60), (-35, 70), (-65, 45)]


def phantom() -> np.ndarray:
    """Four Gaussian blobs of different sizes, placed without symmetry; (z, y, x)."""

    grid = np.indices((BOX,) * 3).astype(float)
    volume = np.zeros((BOX,) * 3)
    for (z, y, x), sigma, weight in (((12, 12, 12), 3.0, 1.0), ((12, 12, 17), 1.6, 0.8),
                                     ((15, 8, 12), 1.3, 0.6), ((8, 13, 9), 1.1, 0.5)):
        volume += weight * np.exp(-((grid[0] - z) ** 2 + (grid[1] - y) ** 2
                                    + (grid[2] - x) ** 2) / (2 * sigma ** 2))
    return volume


def turned(volume: np.ndarray, angles: np.ndarray) -> np.ndarray:
    matrix = euler_matrix(angles)[::-1, ::-1]
    centre = (np.array(volume.shape) - 1) / 2
    return ndimage.affine_transform(volume, matrix, offset=centre - matrix @ centre, order=3)


def masks() -> dict[str, np.ndarray]:
    block = np.zeros((BOX,) * 3)
    block[4:15, 6:21, 2:13] = 1.0
    return {"sphere": soft_sphere(8, BOX, 2).astype(float), "whole_box": np.ones((BOX,) * 3),
            "block": block}


def table_text(angles: np.ndarray, shifts: np.ndarray) -> str:
    lines = []
    for tag in range(1, COUNT + 1):
        row = [0.0] * 36
        row[0], row[1], row[2] = tag, 1, 1
        row[3:6] = shifts[tag - 1]
        row[6:9] = angles[tag - 1]
        row[12] = 1  # ftype 1: a wedge about y
        row[13:15] = TILTS[tag - 1]
        row[15:17] = [-90, 90]
        row[19] = 1
        row[23:26] = [100, 100, 100]
        row[35] = 1.0
        lines.append(" ".join(f"{value:.10g}" for value in row))
    return "\n".join(lines) + "\n"


def run_dynamo(dynamo: Path, work: Path, script: str) -> str:
    (work / "check.m").write_text(script)
    command = (f"source '{dynamo}/dynamo_activate_mac_shipped_MCR.sh' > /dev/null 2>&1; "
               f"cd '{work}'; dynamo")
    result = subprocess.run(["bash", "-c", command], input="eval(fileread('check.m'))\nexit\n",
                            capture_output=True, text=True, timeout=1800)
    (work / "dynamo.log").write_text(result.stdout + result.stderr)
    return result.stdout + result.stderr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", required=True, help="Scratch folder; its contents are replaced.")
    parser.add_argument("--dynamo", default=str(Path.home() / "Downloads" /
                                                "dynamo-v-1.1.511_MCR-9.8.0_MACI64_withMCR"))
    args = parser.parse_args(argv)
    work, dynamo = Path(args.work).resolve(), Path(args.dynamo).expanduser().resolve()
    if work.exists():
        shutil.rmtree(work)
    (work / "particles").mkdir(parents=True)

    rng = np.random.default_rng(20261216)
    reference = phantom()
    truths = np.column_stack([rng.uniform(0, 360, COUNT), rng.uniform(0, 180, COUNT),
                              rng.uniform(0, 360, COUNT)])
    particles = [turned(reference, truth) + rng.normal(0, 0.1, reference.shape)
                 for truth in truths]
    # The poses CCs are computed at: near each particle's own, off by a few degrees
    # and a fraction of a voxel, so the correlations are neither all high nor noise.
    angles = truths + rng.normal(0, 4, truths.shape)
    shifts = rng.uniform(-2, 2, (COUNT, 3))
    for tag, particle in enumerate(particles, 1):
        write_em(work / "particles" / f"particle_{tag:05d}.em", particle.astype(np.float32))
    write_em(work / "template.em", reference.astype(np.float32))
    (work / "table.tbl").write_text(table_text(angles, shifts))
    chosen = masks()
    script = ["try"]
    for name, mask in chosen.items():
        write_em(work / f"mask_{name}.em", mask.astype(np.float32))
        script += [f"[t, o] = dynamo_data_CC('particles', 'template.em', '-table', "
                   f"'table.tbl', '-mask', 'mask_{name}.em');", f"dwrite(t, 'cc_{name}.tbl');",
                   f"fid = fopen('cc_{name}.txt', 'w'); fprintf(fid, '%.15g\\n', o.CC); "
                   "fclose(fid);"]
    script += ["catch e", "disp(getReport(e, 'extended'));", "end"]
    run_dynamo(dynamo, work, "\n".join(script) + "\n")

    failures, best = [], {}
    for name, mask in chosen.items():
        path, full = work / f"cc_{name}.tbl", work / f"cc_{name}.txt"
        if not path.exists() or not full.exists():
            failures.append(f"{name}: Dynamo wrote no table; see {work / 'dynamo.log'}")
            continue
        # The table holds five decimals; o.CC, by ascending tag (intersect's order), all.
        table = read_table(path)
        theirs = np.loadtxt(full)
        if np.max(np.abs(np.round(theirs, 5) - table[np.argsort(table[:, 0])][:, 10])) > 1e-9:
            failures.append(f"{name}: o.CC is not the table's column 11")
        ours = {sphere: np.array([classification_cc(particles[i], reference, angles[i],
                                                    shifts[i], TILTS[i], mask,
                                                    particle_sphere=sphere)
                                  for i in range(COUNT)]) for sphere in (False, True)}
        for sphere, values in ours.items():
            best[name, sphere] = float(np.max(np.abs(values - theirs)))
        print(f"\n{name}: {'tag':>3} {'Dynamo':>12} {'no sphere':>12} {'sphere':>12}")
        for i in range(COUNT):
            print(f"  {i + 1:>3} {theirs[i]:12.8f} {ours[False][i]:12.8f} {ours[True][i]:12.8f}")
        print(f"  max |ours - Dynamo|: no sphere {best[name, False]:.2e}, "
              f"sphere {best[name, True]:.2e}")
    if not failures:
        agreeing = [sphere for sphere in (False, True)
                    if all(best[name, sphere] <= TOLERANCE for name in chosen)]
        if len(agreeing) != 1:
            failures.append(f"agreeing to {TOLERANCE:g} on every mask: "
                            f"{['no sphere', 'sphere'][agreeing[0]] if agreeing else 'neither'}"
                            + (" and both" if len(agreeing) == 2 else ""))
        elif min(best["whole_box", not agreeing[0]], 1.0) <= TOLERANCE:
            failures.append("the whole box does not tell the two apart")
    print()
    if failures:
        print("FAILED:")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print(f"PASSED: classification_cc is Dynamo's dynamo_data_CC to {TOLERANCE:g}, with the "
          f"particle {'kept inside the sphere' if agreeing[0] else 'not cut to the sphere'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
