#!/usr/bin/env python3
"""Measure how Dynamo refines its angular grid, level by level, against the port's rule.

Read first from Dynamo's source (1.1.591, the same in 1.1.511's): `dynamo_align` and the
project's `+dpkproject/pipeline_align_one_particle.m` both refine through
`dynamo__multigrid_convention.m`. At every level the step halves, the range becomes
refine_factor times the level before's step, and a range of 0 stays 0. Until 2026-12-15
the port divided the step by refine_factor instead and opened a range of 0, which is the
same only at refine_factor 2 with both ranges open.

`dynamo_align` prints every level it searches: the number of angle triplets and the cone
and in-plane ranges. This script aligns one phantom particle with the installed Dynamo in
cases chosen so that the two rules disagree, reads those lines, and sets them against
what the port's `next_level` and `angle_list` give under the rule as it is now and as it
was. It also reads the angles Dynamo found: with a closed cone the axis (tdrot, tilt)
must come back as it went in.

Decided before the run: PASSED when every level of every case is the new rule's (count
and both ranges, to the two decimals Dynamo prints), the default case and every case's
first level are the old rule's too (the controls: the reading is right), each other case
differs from the old rule at some level, and the closed cone keeps its axis.

    python scripts/dynamo_refine_check.py --work <scratch folder> \\
        [--dynamo ~/Downloads/dynamo-v-1.1.511_MCR-9.8.0_MACI64_withMCR]

Exit status 0 when it PASSED, 1 when not.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import mrcfile
import numpy as np
from scipy import ndimage

from tomobear.backends.dynamo_search import angle_list, euler_matrix, next_level

BOX = 24
START = (30.0, 40.0, 50.0)  # tdrot, tilt, narot: old_angles of every case
TURN = (37.0, 47.0, 64.0)  # the particle: the phantom turned by these, off START's axis
# name: cone_range, cone_sampling, inplane_range, inplane_sampling, refine, refine_factor
CASES = {
    "default": (15.0, 5.0, 15.0, 5.0, 2, 2.0),
    "closed_cone": (0.0, 5.0, 30.0, 5.0, 2, 2.0),
    "factor_1.5": (30.0, 10.0, 30.0, 10.0, 2, 1.5),
    "closed_inplane_factor_3": (12.0, 6.0, 0.0, 6.0, 2, 3.0),
    "dynamo_default_1.8": (20.0, 8.0, 20.0, 8.0, 3, 1.8),
}
CONTROLS = {"default"}
LEVEL = re.compile(r"(?:Coarsest level:|Refining level:\s*(\d+))\s*\((\d+) triplets\)\.\s*"
                   r"cone_range:\s*(-?\d+\.\d+)\.\s*inplane_range:\s*(-?\d+\.\d+)")
FOUND = re.compile(r"^FOUND (\S+) ([-\d.]+) ([-\d.]+) ([-\d.]+)$", re.MULTILINE)
CASE = re.compile(r"^CASE (\S+)$", re.MULTILINE)


def old_level(cr: float, cs: float, ir: float, ins: float,
              factor: float) -> tuple[float, float, float, float]:
    """The port's rule until 2026-12-15 (refine_particle on main, 6987ec1)."""

    return factor * cs, cs / factor, factor * ins, ins / factor


def predicted(case: tuple[float, float, float, float, int, float], rule) -> list[tuple]:
    """Each level's (triplets, cone range, in-plane range) under `rule`, as Dynamo prints
    them: ranges to two decimals."""

    cr, cs, ir, ins, refine, factor = case
    levels = []
    for _ in range(refine + 1):
        levels.append((len(angle_list(START, cr, cs, ir, ins)), round(cr, 2), round(ir, 2)))
        cr, cs, ir, ins = rule(cr, cs, ir, ins, factor)
    return levels


def phantom() -> np.ndarray:
    """Four Gaussian blobs of different sizes, placed without symmetry; (z, y, x)."""

    grid = np.indices((BOX,) * 3).astype(float)
    volume = np.zeros((BOX,) * 3)
    for (z, y, x), sigma, weight in (((12, 12, 12), 3.0, 1.0), ((12, 12, 17), 1.6, 0.8),
                                     ((15, 8, 12), 1.3, 0.6), ((8, 13, 9), 1.1, 0.5)):
        volume += weight * np.exp(-((grid[0] - z) ** 2 + (grid[1] - y) ** 2
                                    + (grid[2] - x) ** 2) / (2 * sigma ** 2))
    return volume


def turned(volume: np.ndarray, angles: tuple[float, float, float]) -> np.ndarray:
    """The volume turned about its centre: any turn off START's axis serves, since only
    the levels' grids and whether the axis moves are measured."""

    matrix = euler_matrix(angles)[::-1, ::-1]  # x, y, z -> z, y, x
    centre = (np.array(volume.shape) - 1) / 2
    return ndimage.affine_transform(volume, matrix, offset=centre - matrix @ centre, order=3)


def write_mrc(path: Path, data: np.ndarray) -> None:
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.ascontiguousarray(data, dtype=np.float32))
        mrc.voxel_size = 1.0


def run_dynamo(dynamo: Path, work: Path, script: str) -> str:
    (work / "check.m").write_text(script)
    command = (f"source '{dynamo}/dynamo_activate_mac_shipped_MCR.sh' > /dev/null 2>&1; "
               f"cd '{work}'; dynamo")
    result = subprocess.run(["bash", "-c", command], input="eval(fileread('check.m'))\nexit\n",
                            capture_output=True, text=True, timeout=3600)
    (work / "dynamo.log").write_text(result.stdout + result.stderr)
    return result.stdout + result.stderr


def matlab_script() -> str:
    lines = ["try", "t = dread('template.mrc'); p = dread('particle.mrc');"]
    for name, (cr, cs, ir, ins, refine, factor) in CASES.items():
        lines += [
            f"disp('CASE {name}');",
            f"o = dynamo_align(p, t, 'cone_range', {cr:g}, 'cone_sampling', {cs:g}, "
            f"'inplane_range', {ir:g}, 'inplane_sampling', {ins:g}, 'refine', {refine}, "
            f"'refine_factor', {factor:g}, 'old_angles', [{' '.join(f'{a:g}' for a in START)}], "
            "'v', 1);",
            f"disp(sprintf('FOUND {name} %.6f %.6f %.6f', o.ptable(7), o.ptable(8), "
            "o.ptable(9)));",
        ]
    lines += ["catch e", "disp(getReport(e, 'extended'));", "end"]
    return "\n".join(lines) + "\n"


def measured_levels(output: str) -> dict[str, list[tuple]]:
    """Each case's printed levels, in the order printed."""

    found: dict[str, list[tuple]] = {}
    marks = [(match.start(), match.group(1)) for match in CASE.finditer(output)]
    for index, (start, name) in enumerate(marks):
        end = marks[index + 1][0] if index + 1 < len(marks) else len(output)
        found[name] = [(int(match.group(2)), float(match.group(3)), float(match.group(4)))
                       for match in LEVEL.finditer(output[start:end])]
    return found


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
    work.mkdir(parents=True)

    template = phantom()
    particle = turned(template, TURN) + np.random.default_rng(20261215).normal(
        0, 0.05, template.shape)
    write_mrc(work / "template.mrc", template)
    write_mrc(work / "particle.mrc", particle)
    output = run_dynamo(dynamo, work, matlab_script())
    measured = measured_levels(output)
    angles = {match.group(1): tuple(float(match.group(k)) for k in (2, 3, 4))
              for match in FOUND.finditer(output)}

    failures = []
    for name, case in CASES.items():
        new, old = predicted(case, next_level), predicted(case, old_level)
        got = measured.get(name, [])
        print(f"\n{name}: cone {case[0]:g}/{case[1]:g}, in-plane {case[2]:g}/{case[3]:g}, "
              f"refine {case[4]}, refine_factor {case[5]:g}")
        print(f"  {'level':<6} {'Dynamo':<24} {'new rule':<24} {'old rule':<24}")
        for level in range(max(len(got), len(new))):
            cells = [f"{one[level][0]} @ {one[level][1]:g}/{one[level][2]:g}"
                     if level < len(one) else "-" for one in (got, new, old)]
            print(f"  {level:<6} {cells[0]:<24} {cells[1]:<24} {cells[2]:<24}")
        if name in angles:
            print("  found  tdrot {:.4f}, tilt {:.4f}, narot {:.4f}".format(*angles[name]))
        if got != new:
            failures.append(f"{name}: Dynamo's levels are not the new rule's")
        if not got or got[0] != old[0]:
            failures.append(f"{name}: the first level is not the old rule's either: the "
                            "reading or the grid is off, not the rule")
        if name in CONTROLS and got != old:
            failures.append(f"{name}: a control, yet not the old rule's")
        if name not in CONTROLS and new == old:
            failures.append(f"{name}: the rules agree here, so it tells nothing")
    closed = angles.get("closed_cone")
    if closed is None or not np.allclose(closed[:2], START[:2], atol=1e-4):
        failures.append(f"closed_cone: the axis moved, {closed}")
    print()
    if failures:
        print("FAILED:")
        for failure in failures:
            print(f"  {failure}")
        print(f"Dynamo's output: {work / 'dynamo.log'}")
        return 1
    print("PASSED: Dynamo refines as the port's next_level now does: the step halves, the "
          "range is refine_factor of the level before's steps, and a range of 0 stays 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
