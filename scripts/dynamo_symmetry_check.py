#!/usr/bin/env python3
"""Measure the port's symmetrization against Dynamo's own `dynamo_sym`.

An MRA round's `sym` reaches the port in two places, as it reaches Dynamo: each
channel's starting reference is symmetrized before the search prepares it
(`+dpkproject/preprocessReferences.m`: `dynamo_sym(map, sym, 'fmask', fmask)` with the
coverage of the average the reference is), and the reference the classification CCs
use, without a coverage (`dpkproject.recomputeCC`). The port's
`dynamo_search.symmetrize` is that, read from 1.1.591's source; this script runs the
installed Dynamo on the same maps and sets the two side by side:

- `dynamo_rot` on a turn about three axes (the port's `dynamo_rot`);
- `dynamo_sym` with c2, c3, c4, c6 and c7 on a map without symmetry, given as float32
  (as Dynamo reads it) and as float64 (as the port's MRA holds its maps);
- `dynamo_sym(..., 'c3' and 'c4', 'fmask', coverage)` for a full coverage, a missing
  wedge about y and a missing cone about z: the last two vary after the turns, so
  Dynamo divides the spectrum by them;
- `dynamo_ellipsoid(10, box)`, the sphere the coverage's spread is read in;
- `dynamo_sym` with helical operators (2026-12-17): Dynamo's default repetitions, a
  rise that is not whole, an even number of repetitions, more repetitions than
  `dynamo_hsym` takes for the map (its coverage takes them all), no turn, numbers
  given by spaces; three of them with the three coverages; `dynamo_hsym`'s count of
  copies for each; its cylinder, `dynamo_cylinder([N/2 - 1, N/2 - 2], N)`; and a
  fourth number, which the port refuses, against the same operator without it;
- `dynamo_sym` with d2 and d3, to record why the port refuses 'dN': each map's
  correlation with itself turned by 180 deg about every axis perpendicular to z, every
  5 deg of azimuth, inside the sphere.

Decided before the run: PASSED when the port is Dynamo's to 1e-6 of the map's largest
value on float32 maps and to 1e-5 on float64 ones, for every operator with and without
coverage; the wedge and cone coverages change Dynamo's map by more than 1e-3 of it (so
the division was there to reproduce); the spheres are the same voxel for voxel; and
neither Dynamo 'dN' map has a 2-fold perpendicular to z (correlation under 0.9 at every
azimuth) while a D2 average made with `dynamo_rot` has one (over 0.999). For the
helical operators, decided before their first run: the same tolerances for every
operator with and without coverage; the wedge and cone coverages change Dynamo's map
by more than 1e-3; the copies counted as `helical_copies` counts them; the cylinder
the same voxel for voxel; and the fourth number leaving Dynamo's map unchanged, bit
for bit.

    python scripts/dynamo_symmetry_check.py --work <scratch folder> \\
        [--dynamo ~/Downloads/dynamo-v-1.1.511_MCR-9.8.0_MACI64_withMCR]

Exit status 0 when it PASSED, 1 when not.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from dynamo_classification_cc_check import run_dynamo
from scipy import ndimage

from tomobear.backends.dynamo_search import (
    _inner_sphere,
    _xyz,
    dynamo_rot,
    helical_copies,
    helical_cylinder,
    helical_repetitions,
    read_symmetry,
    resample,
    symmetrize,
    wedge,
)
from tomobear.reports.dynamo_project import read_em, write_em

BOX = 24
ORDERS = (2, 3, 4, 6, 7)
COVERED = (3, 4)
SINGLE, DOUBLE, DIVIDED = 1e-6, 1e-5, 1e-3
NO_TWOFOLD, TWOFOLD = 0.9, 0.999
TURN = [30.0, 20.0, 10.0]
HELICAL = ("h[-60,4]", "h[30,2.5,5]", "h[45,3,4]", "h[20,1.5,40]", "h[0,3]", "h 60 5 6")
HELICAL_COVERED = ("h[-60,4]", "h[30,2.5,5]", "h[20,1.5,40]")
FOURTH, WITHOUT_FOURTH = "h[-60,4,5,6]", "h[-60,4,5]"


def volume() -> np.ndarray:
    """Smoothed noise without symmetry, zero near the faces; float32, (z, y, x)."""

    rng = np.random.default_rng(20261216)
    v = ndimage.gaussian_filter(rng.normal(size=(BOX,) * 3), 1.2)
    v[:3] = v[-3:] = 0
    v[:, :3] = v[:, -3:] = 0
    v[:, :, :3] = v[:, :, -3:] = 0
    return (v / np.abs(v).max()).astype(np.float32)


def coverages() -> dict[str, np.ndarray]:
    """Centred Fourier coverages: full, a missing wedge about y, a missing cone about z."""

    x, y, z = _xyz(BOX).astype(float)
    radius = np.sqrt(x * x + y * y + z * z)
    with np.errstate(invalid="ignore"):
        polar = np.degrees(np.arccos(np.where(radius > 0, np.abs(z) / np.maximum(radius, 1e-9),
                                              1.0)))
    cone = ((polar > 25) | (radius == 0)).astype(np.float32)
    return {"full": np.ones((BOX,) * 3, dtype=np.float32),
            "wedge": wedge(BOX, (-50, 60)).astype(np.float32), "cone": cone}


def correlation(first: np.ndarray, second: np.ndarray, inside: np.ndarray) -> float:
    a, b = first[inside] - first[inside].mean(), second[inside] - second[inside].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def best_twofold(volume: np.ndarray, inside: np.ndarray) -> tuple[float, int]:
    """The largest correlation with itself turned 180 deg about an axis perpendicular to
    z, over azimuths every 5 deg: [phi, 180, -phi] turns about the axis at phi."""

    return max((correlation(volume, resample(volume, [phi, 180, -phi],
                                             coordinates_in_double=True)[0], inside), phi)
               for phi in range(0, 180, 5))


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

    v = volume()
    write_em(work / "v.em", v)
    covered = coverages()
    script = ["try", "v = dread('v.em');",
              f"dwrite(dynamo_rot(v, [{', '.join(f'{a:g}' for a in TURN)}]), 'rot.em');",
              "dwrite(single(dynamo_ellipsoid(10, size(v))), 'ellipsoid.em');"]
    for order in ORDERS:
        script.append(f"dwrite(dynamo_sym(v, 'c{order}'), 'c{order}.em');")
    for name, coverage in covered.items():
        write_em(work / f"fmask_{name}.em", coverage)
        script.append(f"f = dread('fmask_{name}.em');")
        for order in COVERED:
            script.append(f"dwrite(dynamo_sym(v, 'c{order}', 'fmask', f), 'c{order}_{name}.em');")
    script += [f"dwrite(single(dynamo_cylinder([{BOX // 2 - 1}, {BOX // 2 - 2}], {BOX})), "
               "'cylinder.em');", "fid = fopen('copies.txt', 'w');"]
    for index, operator in enumerate(HELICAL):
        helix = read_symmetry(operator)
        repetitions = helical_repetitions(BOX, helix.rise, helix.repetitions)
        script += [f"dwrite(dynamo_sym(v, '{operator}'), 'h{index}.em');",
                   f"o = dynamo_hsym(v, 'phi', {helix.dphi!r}, 'dz', {helix.rise!r}, 'reps', "
                   f"{repetitions}); fprintf(fid, '%d\\n', o.reps);"]
        if operator in HELICAL_COVERED:
            for name in covered:
                script += [f"f = dread('fmask_{name}.em');",
                           f"dwrite(dynamo_sym(v, '{operator}', 'fmask', f), "
                           f"'h{index}_{name}.em');"]
    script += ["fclose(fid);", f"dwrite(dynamo_sym(v, '{FOURTH}'), 'fourth.em');",
               f"dwrite(dynamo_sym(v, '{WITHOUT_FOURTH}'), 'without_fourth.em');"]
    script += ["dwrite(dynamo_sym(v, 'd2'), 'd2.em');", "dwrite(dynamo_sym(v, 'd3'), 'd3.em');",
               "disp('CHECK DONE');", "catch e", "disp(getReport(e, 'extended'));", "end"]
    output = run_dynamo(dynamo, work, "\n".join(script) + "\n")
    if "CHECK DONE" not in output:
        print(f"FAILED: Dynamo did not finish; see {work / 'dynamo.log'}")
        return 1

    failures = []
    scale = float(np.abs(v).max())

    def compare(label: str, theirs: np.ndarray, single: np.ndarray, double: np.ndarray) -> None:
        gaps = (float(np.abs(single.astype(float) - theirs).max()) / scale,
                float(np.abs(double - theirs).max()) / scale)
        print(f"  {label:<14} float32 {gaps[0]:.1e}   float64 {gaps[1]:.1e}")
        if gaps[0] > SINGLE or gaps[1] > DOUBLE:
            failures.append(f"{label}: {gaps[0]:.1e} (float32), {gaps[1]:.1e} (float64)")

    print("|port - Dynamo|, of the map's largest value:")
    theirs = read_em(work / "rot.em").astype(float)
    compare("dynamo_rot", theirs, dynamo_rot(v, TURN), dynamo_rot(v.astype(float), TURN))
    for order in ORDERS:
        compare(f"c{order}", read_em(work / f"c{order}.em").astype(float),
                symmetrize(v, f"c{order}"), symmetrize(v.astype(float), f"c{order}"))
    for name, coverage in covered.items():
        for order in COVERED:
            theirs = read_em(work / f"c{order}_{name}.em").astype(float)
            compare(f"c{order}, {name}", theirs,
                    symmetrize(v, f"c{order}", fmask=coverage),
                    symmetrize(v.astype(float), f"c{order}", fmask=coverage.astype(float)))
            if name != "full":
                plain = read_em(work / f"c{order}.em").astype(float)
                change = float(np.abs(theirs - plain).max()) / scale
                print(f"  {'':<14} the coverage changed Dynamo's map by {change:.1e}")
                if change <= DIVIDED:
                    failures.append(f"c{order} with the {name} coverage: Dynamo's map changed "
                                    f"by {change:.1e}, nothing divided")

    print("\nhelical:")
    counted = [int(line) for line in (work / "copies.txt").read_text().split()]
    for index, operator in enumerate(HELICAL):
        helix = read_symmetry(operator)
        copies = helical_copies(BOX, helix.rise, helix.repetitions)
        label = helix.name
        compare(label, read_em(work / f"h{index}.em").astype(float),
                symmetrize(v, operator), symmetrize(v.astype(float), operator))
        print(f"  {'':<14} {counted[index]} copies averaged by dynamo_hsym, {copies} counted "
              "by the port")
        if counted[index] != copies:
            failures.append(f"{label}: dynamo_hsym averaged {counted[index]} copies, the port "
                            f"counts {copies}")
        if operator not in HELICAL_COVERED:
            continue
        for name, coverage in covered.items():
            theirs = read_em(work / f"h{index}_{name}.em").astype(float)
            compare(f"{label}, {name}", theirs, symmetrize(v, operator, fmask=coverage),
                    symmetrize(v.astype(float), operator, fmask=coverage.astype(float)))
            if name != "full":
                plain = read_em(work / f"h{index}.em").astype(float)
                change = float(np.abs(theirs - plain).max()) / scale
                print(f"  {'':<14} the coverage changed Dynamo's map by {change:.1e}")
                if change <= DIVIDED:
                    failures.append(f"{label} with the {name} coverage: Dynamo's map changed "
                                    f"by {change:.1e}, nothing divided")
    cylinder = read_em(work / "cylinder.em") > 0.5
    differ = int(np.sum(cylinder != (helical_cylinder(BOX) > 0.5)))
    print(f"  dynamo_cylinder: {differ} voxels differ from the port's")
    if differ:
        failures.append(f"the helical cylinder differs from dynamo_cylinder's in {differ} voxels")
    fourth = float(np.abs(read_em(work / "fourth.em").astype(float)
                          - read_em(work / "without_fourth.em").astype(float)).max())
    print(f"  {FOURTH} against {WITHOUT_FOURTH} in Dynamo: largest difference {fourth:.1e}")
    if fourth != 0:
        failures.append(f"Dynamo's {FOURTH} differs from {WITHOUT_FOURTH} by {fourth:.1e}: the "
                        "fourth number does something; the port's refusal says it does not")
    try:
        read_symmetry(FOURTH)
        failures.append(f"the port took {FOURTH}")
    except ValueError:
        pass

    ellipsoid = read_em(work / "ellipsoid.em") > 0.5
    differ = int(np.sum(ellipsoid != _inner_sphere(BOX, 10)))
    print(f"\ndynamo_ellipsoid(10, {BOX}): {differ} voxels differ from the port's sphere")
    if differ:
        failures.append(f"the sphere differs from dynamo_ellipsoid's in {differ} voxels")

    x, y, z = _xyz(BOX).astype(float)
    inside = x * x + y * y + z * z < (BOX / 2 - 2) ** 2
    print("\nDynamo's dN, inside the sphere of radius N/2 - 2:")
    for order in (2, 3):
        d = read_em(work / f"d{order}.em").astype(float)
        about_z = correlation(d, resample(d, [360 / order, 0, 0],
                                          coordinates_in_double=True)[0], inside)
        best, azimuth = best_twofold(d, inside)
        print(f"  d{order}: turned {360 / order:g} deg about z {about_z:.4f}; best 2-fold "
              f"perpendicular to z {best:.4f} (azimuth {azimuth} deg)")
        if best >= NO_TWOFOLD:
            failures.append(f"Dynamo's d{order} map has a 2-fold perpendicular to z ({best:.4f})")
    vd = v.astype(float)
    proper = (vd + dynamo_rot(vd, [180, 0, 0]) + dynamo_rot(vd, [0, 180, 0])
              + dynamo_rot(vd, [90, 180, -90])) / 4
    best, azimuth = best_twofold(proper, inside)
    print(f"  a D2 average made with dynamo_rot: best 2-fold {best:.4f} (azimuth {azimuth} deg)")
    if best <= TWOFOLD:
        failures.append(f"the D2 average's 2-fold reads {best:.4f}: the measure cannot tell")

    print()
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("PASSED: symmetrize is Dynamo's dynamo_sym for cN and helical h, with and without a "
          "coverage; Dynamo's dN imposes no dihedral 2-fold; a fourth helical number does "
          "nothing in Dynamo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
