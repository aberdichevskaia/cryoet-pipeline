#!/usr/bin/env python3
"""Did the copies of a symmetry-expanded run keep their own turns?

    python scripts/symmetry_copies.py outputs/ryr1/mra/refine_h1_c4x

For a run set up with --symmetry-expansion N (docs/symmetry_expansion.md), reads the
poses of its setup and of every finished iteration, and for every particle turns each
copy's pose back by the copy's own turn (S_k^T M_k) and measures it against copy 0's.
Copies that kept their turns agree, near 0 deg; a copy that went over to another
copy's turn lies near a multiple of 360 / N, and then two copies hold one pose and the
particle counts twice in that average. Prints, per iteration, how many copies lie
nearest to 0 and how many nearest to another turn, and how far the first ones are
from copy 0's pose (median and 90th percentile): after a local refinement that is the
particle's asymmetry, which the copies see differently, plus the search's noise.

Reads only the run's own files. Disposable, like the rest of scripts/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cryoet_pipeline.mra_runs import PARTICLES, PLAN, node_folder
from cryoet_pipeline.particle_tables import read_particle_table
from cryoet_pipeline.runs import completed
from cryoet_pipeline.symmetry_expansion import (
    SymmetryExpansion,
    copy_disagreement,
    stride_of_copies,
)

ANGLES = ("tdrot_deg", "tilt_deg", "narot_deg")


def summary(folder: Path, expansion: SymmetryExpansion) -> str:
    columns, _ = read_particle_table(folder / PARTICLES)
    tags = columns["particle_id"].astype(int)
    angles = np.column_stack([columns[name] for name in ANGLES])
    found = copy_disagreement(tags, angles, expansion,
                              stride_of_copies(tags, expansion.order))
    if not found:
        return "no particle with all its copies"
    values = np.concatenate(list(found.values()))
    step = 360.0 / expansion.order
    nearest = np.round(values / step).astype(int)
    kept = values[nearest == 0]
    moved = int(np.sum(nearest != 0))
    particles_moved = sum(1 for one in found.values() if np.any(np.round(one / step) != 0))
    spread = (f"kept copies {np.median(kept):.1f} deg from copy 0 (median), "
              f"{np.percentile(kept, 90):.1f} (90%)" if len(kept) else "no copy kept its turn")
    return (f"{len(found):,} particles: {len(kept):,} of {len(values):,} copies kept their "
            f"turns, {moved:,} went over to another copy's ({particles_moved:,} particles); "
            f"{spread}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="a run of the run-record layout")
    args = parser.parse_args()
    run = args.run.resolve()
    if not (run / PLAN).is_file():
        raise SystemExit(f"{run}: no such run (no {PLAN})")
    plan = json.loads((run / PLAN).read_text())
    recorded = ((plan.get("setup") or {}).get("variables") or {}).get("symmetry_expansion")
    if not recorded:
        raise SystemExit(f"{run}: not set up with a symmetry expansion")
    expansion = SymmetryExpansion(int(recorded["order"]), tuple(recorded["axis_offset_px"]))
    print(f"{run.name}: {expansion.describe()}")
    for number in range(len(plan.get("iterations") or []) + 1):
        folder = node_folder(run, number)
        if completed(folder) is None:
            break
        name = "setup" if number == 0 else f"iteration {number}"
        print(f"  {name:12s} {summary(folder, expansion)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
