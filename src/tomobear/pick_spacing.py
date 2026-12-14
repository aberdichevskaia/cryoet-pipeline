"""Keep picks a minimum distance apart, the better-scoring one of each close pair.

pytom's extraction (0.14.0) zeroes a sphere of radius `int((d / 2) / voxel)`
around every peak it takes, so two of its picks can sit as close as that
radius plus one voxel: half a particle apart. On the ribo-mdc lane (bin8,
290 A at 9.784 A/px, radius 14) the classes of one MRA run held 124 such pairs
at the same x and y and exactly 15 voxels apart in z, most of them split
between two classes: one particle picked twice, from the two ends of a
correlation peak the missing wedge stretches along z (the stretching is the
likely reading, not a measured one). Classification and averaging then count
that particle twice.

The rule here: picks closer than a given distance are one particle, and the
one with the higher score stays. It is greedy by score, as pytom's own
extraction is and as RELION's autopicker prunes a cluster of peaks: the best
pick is kept and every pick closer to it than the distance goes, then the best
of what is left, and so on. Equal scores keep the earlier row, so the result
does not depend on how a sort breaks ties.

What a minimum distance costs is real neighbours closer than it: particles
packed tighter than their largest extent, as ribosomes in a polysome or
receptors in an array can be. On RyR1 (mra_pad_ssn_g2) one diameter, 340 A,
would have dropped 43.5% of the picks, whose nearest neighbours spread evenly
from pytom's limit to the diameter. So it is off unless a lane asks for it
(decided 2026-12-07: losing real particles is worse than keeping duplicates,
which are removed after alignment, by distance, as RELION's Subset selection
and this repository's RELION export do). Every dropped pick is recorded with
the pick that displaced it and how far away it was, and pytom's own list is
kept beside the spaced one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from cryoet_pipeline.particles import read_star_loop
from cryoet_pipeline.pick_geometry import write_star_subset

COORDINATE_COLUMNS = ("rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ")


@dataclass(frozen=True)
class DroppedPick:
    row: int
    """The dropped pick's data row, counted as `read_star_loop` counts them."""
    kept_row: int
    """The better-scoring kept pick it was too close to."""
    distance_px: float


@dataclass(frozen=True)
class Spacing:
    min_distance_px: float
    kept_rows: tuple[int, ...]
    """In file order, so the spaced list keeps pytom's ordering."""
    dropped: tuple[DroppedPick, ...]


def keep_apart(
    coordinates_px: np.ndarray, scores: np.ndarray, min_distance_px: float
) -> Spacing:
    """Which picks stay when no two may be closer than `min_distance_px`.

    `coordinates_px` is (n, 3) in voxels, `scores` (n,), higher better. A pick
    exactly `min_distance_px` from a kept one stays: only closer ones go.
    """

    coordinates = np.asarray(coordinates_px, dtype=np.float64)
    values = np.asarray(scores, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(f"expected (n, 3) coordinates, got shape {coordinates.shape}")
    if values.shape != (len(coordinates),):
        raise ValueError(
            f"expected one score per pick, got {values.shape} for {len(coordinates)} picks"
        )
    if not np.all(np.isfinite(coordinates)) or not np.all(np.isfinite(values)):
        raise ValueError("pick coordinates and scores must be finite")
    if not min_distance_px > 0:
        raise ValueError("the minimum distance must be positive")
    if len(coordinates) == 0:
        return Spacing(min_distance_px=float(min_distance_px), kept_rows=(), dropped=())

    # Best first; a stable sort keeps equal scores in file order.
    order = np.argsort(-values, kind="stable")
    tree = cKDTree(coordinates)
    removed = np.zeros(len(coordinates), dtype=bool)
    kept: list[int] = []
    dropped: list[DroppedPick] = []
    for row in (int(index) for index in order):
        if removed[row]:
            continue
        kept.append(row)
        for neighbour in tree.query_ball_point(coordinates[row], r=min_distance_px):
            if neighbour == row or removed[neighbour]:
                continue
            distance = float(np.linalg.norm(coordinates[neighbour] - coordinates[row]))
            if distance < min_distance_px:
                removed[neighbour] = True
                dropped.append(DroppedPick(int(neighbour), row, distance))
    return Spacing(
        min_distance_px=float(min_distance_px),
        kept_rows=tuple(sorted(kept)),
        dropped=tuple(sorted(dropped, key=lambda pick: pick.row)),
    )


def space_star(source: Path, destination: Path, min_distance_px: float) -> Spacing | None:
    """Write `source`'s picks kept `min_distance_px` apart to `destination`.

    Scores are `rlnLCCmax`; without that column the rows are taken as ranked
    best first, the order pytom writes them in. None, with nothing written,
    when the file has no x, y and z to measure distances with.
    """

    columns, rows = read_star_loop(source)
    if any(name not in columns for name in COORDINATE_COLUMNS):
        return None
    coordinates = np.array(
        [[float(fields[columns.index(name)]) for name in COORDINATE_COLUMNS] for fields in rows],
        dtype=np.float64,
    )
    if "rlnLCCmax" in columns:
        score_index = columns.index("rlnLCCmax")
        scores = np.array([float(fields[score_index]) for fields in rows], dtype=np.float64)
    else:
        scores = -np.arange(len(rows), dtype=np.float64)
    spacing = keep_apart(coordinates, scores, min_distance_px)
    write_star_subset(source, destination, spacing.kept_rows)
    return spacing
