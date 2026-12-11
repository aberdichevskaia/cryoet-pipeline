#!/usr/bin/env python
"""How well each fine alignment of a tilt series holds its gold beads, one measure for all.

Two alignments by different programs cannot be compared by their own numbers:
tiltalign reports the residual of the beads it fitted, AreTomo2 and AreTomo3 the
shift of their last projection-matching pass, and each number is small by its
own rule. This measures them on one thing neither AreTomo has seen: the beads
that beadtrack followed through the series.

The beads' positions in the tracking stack are taken back to the tilt stack the
alignments start from (through the binning and the coarse alignment the
tracking stack was made with). Each alignment's transforms then bring them into
its aligned frame, where the tomogram is reconstructed: the tilt axis runs along
y through the centre, so a bead at (X, Y, Z) is seen on a view at angle t at
x = X cos t + Z sin t, y = Y. For each bead the X, Y and Z that fit its
positions best are solved, by least squares, and what remains is the residual:
how far the alignment leaves each bead from where one rigid bead would be seen.
Shifts, rotations, the tilt axis and the angle steps between views all show in
it. A tilt-angle offset common to every view does not, nor an X-axis tilt: both
turn the whole specimen and change nothing in how the views agree with each
other.

The bead alignment itself was fitted to these beads, so its residual here is a
floor that no other alignment is expected to reach; the one to set beside the
others is tiltalign's leave-out error, which its QC records. Before that, the
measure is checked against tiltalign: on the model tiltalign was given, the bead
alignment's residual here must come within 10% of the mean residual tiltalign
reported, or the numbers are not to be trusted.

Each alignment is then turned by the one angle, the same on every view, that
fits the beads best: a turn of the aligned frame about its centre, which is what
another tilt axis angle would do. When an alignment's residual falls to about
tiltalign's leave-out error after it, the tilt axis was what set it apart; when
it stays, the difference lies elsewhere, view by view. The turn is one number
fitted to every point, so it lowers any residual a little; the bead alignment's
own turn shows how little. The axis is then also moved across the aligned
frame, every view by the same distance along x: a tilt axis that does not pass
through the centre leaves the most at the highest tilts, about half that at 0
deg, and nothing near 24 deg (for views to 42 deg), after each bead's fit.

Only views every compared alignment has are counted, and only beads seen on at
least --min-views of them. Nothing is written; reading the bead model needs
IMOD's model2point.

Usage, from the repository root:

    python scripts/bead_residual.py --project outputs/ryr1-tutorial --series 161

Exit status 0 when the check against tiltalign agrees or cannot run, 1 when it
disagrees, 2 on a usage error.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cryoet_pipeline.artifacts import ArtifactRegistry
from cryoet_pipeline.backends.alignment import (
    imod_environment,
    parse_imod_xf,
    resolve_imod_executable,
    run_command,
)
from cryoet_pipeline.backends.protocols import BackendContext
from cryoet_pipeline.models import Artifact, ArtifactKind, DevicePreference, TiltAlignment

AGREEMENT = 0.10  # how close the bead alignment's residual must come to tiltalign's
PATCH_TRACKERS = ("imod-patch-track",)


@dataclass(frozen=True)
class BeadTrack:
    """Tracked positions: one row per point, in the tracking stack's model coordinates."""

    bead: np.ndarray  # (n,) a bead's number, the same on every point of it
    section: np.ndarray  # (n,) the tracking stack's section, from 0
    xy: np.ndarray  # (n, 2) x and y from the image's corner, as IMOD models store them


@dataclass(frozen=True)
class TrackingFrame:
    """What took the tilt stack to the tracking stack."""

    binning: int
    tracking_size: tuple[int, int]  # (nx, ny) of the tracking stack
    raw_size: tuple[int, int]  # (nx, ny) of the tilt stack
    included_z_values: Sequence[int]  # tracking section -> tilt stack z
    prealign: Mapping[int, tuple[np.ndarray, np.ndarray]]  # z -> (A, shift in raw px)


@dataclass(frozen=True)
class Geometry:
    """One alignment, as reconstruction uses it: z -> (A, shift in raw px, tilt angle)."""

    transforms: Mapping[int, tuple[np.ndarray, np.ndarray, float]]


@dataclass(frozen=True)
class Residuals:
    bead: np.ndarray
    z: np.ndarray
    vectors: np.ndarray  # (n, 2) in raw pixels of the aligned frame


def raw_positions(track: BeadTrack, frame: TrackingFrame) -> tuple[np.ndarray, np.ndarray]:
    """The tracked points' z values and positions in the tilt stack, from its corner.

    The tracking stack is the tilt stack binned (the remainder cut at the far
    edge), then moved by the coarse transforms with their shifts divided by the
    binning, about the binned image's centre.
    """

    sections = track.section
    if np.any(sections < 0) or np.any(sections >= len(frame.included_z_values)):
        raise ValueError("the bead model has points on sections the tracking stack does not have")
    z_values = np.asarray(frame.included_z_values, dtype=int)[sections]
    centre = np.asarray(frame.tracking_size, dtype=float) / 2.0
    raw = np.empty_like(track.xy, dtype=float)
    for z in np.unique(z_values):
        rows = z_values == z
        matrix, shift = frame.prealign[int(z)]
        binned = np.linalg.solve(matrix, (track.xy[rows] - centre - shift / frame.binning).T).T
        raw[rows] = frame.binning * (binned + centre)
    return z_values, raw


def _aligned_points(
    bead: np.ndarray,
    z_values: np.ndarray,
    raw_xy: np.ndarray,
    geometry: Geometry,
    raw_size: tuple[int, int],
    views: set[int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The points on the views wanted, in the aligned frame about its centre, and their angles."""

    wanted = set(geometry.transforms) if views is None else views & set(geometry.transforms)
    keep = np.isin(z_values, sorted(wanted))
    bead, z_values, raw_xy = bead[keep], z_values[keep], raw_xy[keep]
    centre = np.asarray(raw_size, dtype=float) / 2.0
    aligned = np.empty_like(raw_xy, dtype=float)
    angles = np.empty(len(z_values))
    for z in np.unique(z_values):
        rows = z_values == z
        matrix, shift, angle = geometry.transforms[int(z)]
        aligned[rows] = (raw_xy[rows] - centre) @ matrix.T + shift
        angles[rows] = math.radians(angle)
    return bead, z_values, aligned, angles


def bead_residuals(
    bead: np.ndarray,
    z_values: np.ndarray,
    raw_xy: np.ndarray,
    geometry: Geometry,
    raw_size: tuple[int, int],
    *,
    views: set[int] | None = None,
    min_views: int = 3,
) -> Residuals:
    """Each point's distance, in the aligned frame, from where its rigid bead would be seen."""

    return _residual_vectors(
        *_aligned_points(bead, z_values, raw_xy, geometry, raw_size, views), min_views
    )


def best_turn(
    bead: np.ndarray,
    z_values: np.ndarray,
    raw_xy: np.ndarray,
    geometry: Geometry,
    raw_size: tuple[int, int],
    *,
    views: set[int] | None = None,
    min_views: int = 3,
) -> tuple[float, Residuals]:
    """The one turn of the aligned frame, the same on every view, that fits the beads best.

    Turning the aligned frame about its centre turns the tilt axis an alignment
    gives every view. A point p turned by d is cos(d) p + sin(d) Jp, with Jp = p
    turned a quarter, and the residual is linear in the points, so it is
    cos(d) u + sin(d) v, u and v the residuals of the points and of the points
    turned a quarter. Its sum of squares is a quadratic form in (cos d, sin d),
    least on the eigenvector of the smaller eigenvalue: the turn is solved
    exactly, with no search and no limit. Degrees, counter-clockwise with x to the
    right and y up, and the residual it leaves.
    """

    turn, _, residuals = best_axis(
        bead, z_values, raw_xy, geometry, raw_size, views=views, min_views=min_views,
        move=False,
    )
    return turn, residuals


def best_axis(
    bead: np.ndarray,
    z_values: np.ndarray,
    raw_xy: np.ndarray,
    geometry: Geometry,
    raw_size: tuple[int, int],
    *,
    views: set[int] | None = None,
    min_views: int = 3,
    move: bool = True,
) -> tuple[float, float, Residuals]:
    """The tilt axis turned and moved across, the same on every view, as the beads fit best.

    Moving every view by c along x is moving the tilt axis across the aligned
    frame: a bead is then seen at X cos t + Z sin t + c, which no rigid bead
    gives, so it is an error, unlike a move along y, which every bead's Y takes
    up. The residual of a move is c w, w the residual of moving every point by
    one pixel, so with the turn (see best_turn) it is cos(d) u + sin(d) v + c w;
    c is solved by least squares for any turn, and what is left of u and v once
    w is taken out of them gives the turn as before. Both exact. The turn in
    degrees, the move in raw pixels along x (what is added to every view), and
    the residual left.
    """

    bead, z_values, aligned, angles = _aligned_points(
        bead, z_values, raw_xy, geometry, raw_size, views
    )
    u = _residual_vectors(bead, z_values, aligned, angles, min_views)
    quarter = aligned @ np.array([[0.0, -1.0], [1.0, 0.0]]).T  # (x, y) -> (-y, x)
    v = _residual_vectors(bead, z_values, quarter, angles, min_views)
    across = np.column_stack([np.ones(len(aligned)), np.zeros(len(aligned))])
    w = _residual_vectors(bead, z_values, across, angles, min_views).vectors
    ww = float(np.sum(w * w))
    if not move or ww == 0.0:
        w, ww = np.zeros_like(w), 1.0

    def without_move(vectors: np.ndarray) -> np.ndarray:
        return vectors - float(np.sum(vectors * w)) / ww * w

    pu, pv = without_move(u.vectors), without_move(v.vectors)
    uu, uv, vv = float(np.sum(pu * pu)), float(np.sum(pu * pv)), float(np.sum(pv * pv))
    _, eigenvectors = np.linalg.eigh(np.array([[uu, uv], [uv, vv]]))
    cos_d, sin_d = eigenvectors[:, 0]
    if cos_d < 0:
        cos_d, sin_d = -cos_d, -sin_d
    turned = cos_d * u.vectors + sin_d * v.vectors
    shift = -float(np.sum(turned * w)) / ww
    return (
        math.degrees(math.atan2(sin_d, cos_d)),
        shift,
        Residuals(u.bead, u.z, turned + shift * w),
    )


def transform_rotation_deg(geometry: Geometry, views: set[int]) -> float:
    """How far an alignment's transforms turn the views, averaged over the views compared."""

    turns = [
        math.atan2(m[1, 0] - m[0, 1], m[0, 0] + m[1, 1])
        for z, (m, _, _) in geometry.transforms.items() if z in views
    ]
    return math.degrees(math.atan2(np.mean(np.sin(turns)), np.mean(np.cos(turns))))


def _wrapped(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


def _residual_vectors(
    bead: np.ndarray,
    z_values: np.ndarray,
    aligned: np.ndarray,
    angles: np.ndarray,
    min_views: int,
) -> Residuals:
    beads_out, z_out, vectors = [], [], []
    for number in np.unique(bead):
        rows = np.flatnonzero(bead == number)
        if len(np.unique(z_values[rows])) < min_views:
            continue
        design = np.column_stack([np.cos(angles[rows]), np.sin(angles[rows])])
        solution, *_ = np.linalg.lstsq(design, aligned[rows, 0], rcond=None)
        dx = aligned[rows, 0] - design @ solution
        dy = aligned[rows, 1] - aligned[rows, 1].mean()
        beads_out.append(bead[rows])
        z_out.append(z_values[rows])
        vectors.append(np.column_stack([dx, dy]))
    if not vectors:
        raise ValueError(f"no bead is seen on {min_views} or more of the views compared")
    return Residuals(np.concatenate(beads_out), np.concatenate(z_out), np.concatenate(vectors))


def summary(residuals: Residuals, pixel_nm: float) -> dict[str, Any]:
    lengths = np.hypot(residuals.vectors[:, 0], residuals.vectors[:, 1]) * pixel_nm
    per_view = {
        int(z): float(lengths[residuals.z == z].mean()) for z in np.unique(residuals.z)
    }
    return {
        "points": int(len(lengths)),
        "beads": int(len(np.unique(residuals.bead))),
        "views": int(len(per_view)),
        "mean_nm": float(lengths.mean()),
        "rms_nm": float(np.sqrt(np.mean(lengths**2))),
        "median_nm": float(np.median(lengths)),
        "p95_nm": float(np.percentile(lengths, 95)),
        "max_nm": float(lengths.max()),
        "per_view_mean_nm": per_view,
    }


def geometry_of(alignment: TiltAlignment) -> Geometry:
    return Geometry(
        {
            t.z_value: (
                np.array([[t.a11, t.a12], [t.a21, t.a22]]),
                np.array([t.shift_x_px, t.shift_y_px]),
                t.tilt_angle_deg,
            )
            for t in alignment.transforms
        }
    )


def read_bead_model(path: Path, workdir: Path) -> BeadTrack:
    """An IMOD fiducial model's points; each object and contour is one bead."""

    context = BackendContext(output_dir=workdir, device=DevicePreference.CPU, parameters={})
    model2point = resolve_imod_executable("model2point", context)
    with tempfile.TemporaryDirectory(prefix=".bead-residual-", dir=workdir) as name:
        folder = Path(name).resolve()
        text = folder / "points.txt"
        result = run_command(
            [str(model2point), "-object", "-input", str(path.resolve()), "-output", str(text)],
            cwd=folder,
            env=imod_environment(model2point, context),
        )
        if result.returncode != 0 or not text.is_file():
            raise RuntimeError(f"model2point could not read {path}: {result.stderr.strip()}")
        rows = [line.split() for line in text.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} holds no points")
    table = np.array([[float(value) for value in row[:5]] for row in rows])
    # A contour number repeats in each object, so the pair names the bead.
    pairs = table[:, 0].astype(int) * 1_000_000 + table[:, 1].astype(int)
    sections = np.rint(table[:, 4]).astype(int)
    return BeadTrack(pairs, sections, table[:, 2:4])


# --- the project's records -------------------------------------------------------------


def _one(registry: ArtifactRegistry, artifact_id: str) -> Artifact:
    for artifact in registry.artifacts:
        if artifact.id == artifact_id:
            return artifact
    raise LookupError(f"the registry has no {artifact_id}")


def _parent(registry: ArtifactRegistry, artifact: Artifact, kind: ArtifactKind) -> Artifact:
    for parent_id in artifact.parent_ids:
        parent = _one(registry, parent_id)
        if parent.kind is kind:
            return parent
    raise LookupError(f"{artifact.id} has no {kind.value} among its parents")


def _source_stack(registry: ArtifactRegistry, stack_id: str) -> str:
    """The tilt stack a stack was made from: itself, or an aligned stack's parent.

    Every fine alignment's transforms take the tilt stack to the aligned frame,
    whichever stack the program read, so the beads must come from that tilt stack.
    """

    stack = _one(registry, stack_id)
    if stack.kind is ArtifactKind.TILT_STACK:
        return stack.id
    return _parent(registry, stack, ArtifactKind.TILT_STACK).id


def fine_alignments(registry: ArtifactRegistry, series: str) -> list[Artifact]:
    return [
        a for a in registry.artifacts
        if a.kind is ArtifactKind.ALIGNMENT and a.covers(series)
        and a.parameters.get("stage") == "fine" and a.path.is_file()
    ]


def bead_model(registry: ArtifactRegistry, series: str, model_id: str | None) -> Artifact:
    if model_id is not None:
        model = _one(registry, model_id)
    else:
        models = [
            a for a in registry.artifacts
            if a.kind is ArtifactKind.FIDUCIAL_MODEL and a.covers(series)
            and a.backend not in PATCH_TRACKERS
        ]
        if not models:
            raise LookupError(
                f"the project has no bead model for {series}: beadtrack has not run on it "
                "(a lane with [fiducials], through fine-align-tilt-series)"
            )
        if len(models) > 1:
            names = ", ".join(a.id for a in models)
            raise LookupError(f"{series} has several bead models ({names}); name one with --model")
        model = models[0]
    if model.backend in PATCH_TRACKERS:
        raise ValueError(f"{model.id} tracks patches, not beads")
    if not model.path.is_file():
        raise FileNotFoundError(f"bead model not found: {model.path}")
    return model


def tracking_frame(registry: ArtifactRegistry, model: Artifact) -> tuple[TrackingFrame, Artifact]:
    tracking = _parent(registry, model, ArtifactKind.ALIGNED_TILT_STACK)
    if tracking.parameters.get("purpose") != "fiducial_tracking":
        raise ValueError(f"{tracking.id} is not a fiducial-tracking stack")
    tilt_stack = _parent(registry, tracking, ArtifactKind.TILT_STACK)
    included = [int(z) for z in tracking.parameters["included_z_values"]]
    prexg = parse_imod_xf(Path(tracking.parameters["prealign_transform_path"]))
    if len(prexg) != len(included):
        raise ValueError(
            f"{tracking.id}: {len(prexg)} coarse transforms for {len(included)} sections"
        )
    if tracking.shape is None or tilt_stack.shape is None or not tracking.binning:
        raise ValueError(f"{tracking.id} or {tilt_stack.id} does not record its size or binning")
    frame = TrackingFrame(
        binning=int(tracking.binning),
        tracking_size=(int(tracking.shape[2]), int(tracking.shape[1])),
        raw_size=(int(tilt_stack.shape[2]), int(tilt_stack.shape[1])),
        included_z_values=included,
        prealign={
            z: (np.array([[v[0], v[1]], [v[2], v[3]]]), np.array([v[4], v[5]]))
            for z, v in zip(included, prexg, strict=True)
        },
    )
    return frame, tilt_stack


def nominal_angles(
    registry: ArtifactRegistry, model: Artifact, frame: TrackingFrame
) -> dict[int, float]:
    tracking = _parent(registry, model, ArtifactKind.ALIGNED_TILT_STACK)
    path = tracking.parameters.get("tilt_file_path")
    if not path or not Path(path).is_file():
        return {}
    angles = [float(line) for line in Path(path).read_text().split()]
    if len(angles) != len(frame.included_z_values):
        return {}
    return dict(zip(frame.included_z_values, angles, strict=True))


def label_of(artifact: Artifact, series: str) -> str:
    prefix = f"{series}:alignment:"
    return artifact.id[len(prefix):] if artifact.id.startswith(prefix) else artifact.id


def program_of(artifact: Artifact, alignment: TiltAlignment) -> str:
    versions = artifact.software_versions
    if alignment.backend == "aretomo" and "aretomo" in versions:
        return versions["aretomo"]
    if alignment.backend == "imod-tiltalign":
        return "tiltalign" + (f" ({versions['imod']})" if "imod" in versions else "")
    return alignment.backend


def qc_of(alignment_path: Path) -> dict[str, Any]:
    name = alignment_path.name.replace("_alignment.json", "_alignment_qc.json")
    qc = alignment_path.with_name(name)
    return json.loads(qc.read_text()) if qc.is_file() else {}


def run(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    project = Path(args.project)
    registry = ArtifactRegistry.load(project / "artifacts.json")
    series = args.series
    model = bead_model(registry, series, args.model)
    frame, tilt_stack = tracking_frame(registry, model)
    tracking = _parent(registry, model, ArtifactKind.ALIGNED_TILT_STACK)
    pixel_nm = float(tracking.parameters["raw_pixel_spacing_angstrom"]) / 10.0

    chosen = fine_alignments(registry, series)
    if args.alignment:
        wanted = set(args.alignment)
        chosen = [a for a in chosen if label_of(a, series) in wanted]
        missing = wanted - {label_of(a, series) for a in chosen}
        if missing:
            raise LookupError(f"{series} has no fine alignment {', '.join(sorted(missing))}")
    if not chosen:
        raise LookupError(f"{series} has no fine alignment on disk")
    alignments: list[tuple[Artifact, TiltAlignment]] = []
    for artifact in chosen:
        alignment = TiltAlignment.model_validate_json(artifact.path.read_text())
        if _source_stack(registry, alignment.input_stack_id) != tilt_stack.id:
            raise ValueError(
                f"{artifact.id} aligns a stack made from another tilt stack than "
                f"{tilt_stack.id}, which the beads were tracked on"
            )
        alignments.append((artifact, alignment))

    track = read_bead_model(model.path, project)
    z_values, raw_xy = raw_positions(track, frame)
    common = set.intersection(*(set(geometry_of(a).transforms) for _, a in alignments))
    common &= set(frame.included_z_values)
    angles = nominal_angles(registry, model, frame)

    rows = []
    for artifact, alignment in alignments:
        geometry = geometry_of(alignment)
        result = bead_residuals(
            track.bead, z_values, raw_xy, geometry, frame.raw_size,
            views=common, min_views=args.min_views,
        )
        turn, after = best_turn(
            track.bead, z_values, raw_xy, geometry, frame.raw_size,
            views=common, min_views=args.min_views,
        )
        rotation = transform_rotation_deg(geometry, common)
        axis_turn, axis_move, moved = best_axis(
            track.bead, z_values, raw_xy, geometry, frame.raw_size,
            views=common, min_views=args.min_views,
        )
        rows.append({
            "alignment": label_of(artifact, series),
            "program": program_of(artifact, alignment),
            "backend": alignment.backend,
            "qc": qc_of(artifact.path),
            **summary(result, pixel_nm),
            "turn": {
                "degrees": turn,
                "rotation_deg": rotation,
                "rotation_after_deg": _wrapped(rotation + turn),
                **summary(after, pixel_nm),
            },
            "axis": {
                "turn_deg": axis_turn,
                "move_nm": axis_move * pixel_nm,
                **summary(moved, pixel_nm),
            },
        })

    check = None
    status = 0
    beads_route = [(a, al) for a, al in alignments if al.backend == "imod-tiltalign"]
    for artifact, alignment in beads_route:
        qc = qc_of(artifact.path)
        reported = qc.get("residual_mean_nm")
        given = artifact.path.with_name(
            artifact.path.name.replace("_alignment.json", "_alignment_input.fid")
        )
        if reported is None or not given.is_file():
            continue
        given_track = read_bead_model(given, project)
        given_z, given_xy = raw_positions(given_track, frame)
        ours = summary(
            bead_residuals(given_track.bead, given_z, given_xy, geometry_of(alignment),
                           frame.raw_size, min_views=args.min_views),
            pixel_nm,
        )["mean_nm"]
        difference = (ours - reported) / reported
        agrees = abs(difference) <= AGREEMENT
        check = {
            "alignment": label_of(artifact, series),
            "model": str(given),
            "ours_mean_nm": ours,
            "tiltalign_mean_nm": float(reported),
            "difference": difference,
            "agrees": agrees,
        }
        status = 0 if agrees else 1
        break

    report = {
        "series": series,
        "bead_model": str(model.path),
        "views_compared": sorted(common),
        "nominal_tilt_deg": {str(z): angles[z] for z in sorted(common) if z in angles},
        "min_views": args.min_views,
        "alignments": rows,
        "check_against_tiltalign": check,
    }
    return report, status


def print_report(report: dict[str, Any]) -> None:
    rows = report["alignments"]
    print(f"{report['series']}: bead residual of each fine alignment, from {report['bead_model']}")
    first = rows[0]
    print(f"  {len(report['views_compared'])} views that every alignment has; "
          f"{first['beads']} beads seen on {report['min_views']} or more of them; "
          f"{first['points']} points")
    print()
    width = max(len(r["alignment"]) for r in rows)
    pwidth = max(len(r["program"]) for r in rows)
    print(f"  {'alignment':<{width}}  {'program':<{pwidth}}  "
          "  mean    rms  median   p95    max  (nm)")
    for r in rows:
        print(f"  {r['alignment']:<{width}}  {r['program']:<{pwidth}}  "
              f"{r['mean_nm']:6.3f} {r['rms_nm']:6.3f} {r['median_nm']:6.3f} "
              f"{r['p95_nm']:6.3f} {r['max_nm']:6.3f}")
    print()
    for r in rows:
        if r["backend"] == "imod-tiltalign":
            leave_out = r["qc"].get("global_leave_out_error_nm")
            text = (f"tiltalign's leave-out error, {leave_out:.3f} nm, is the number to set "
                    "beside the others" if leave_out is not None else
                    "its QC records no leave-out error")
            print(f"  {r['alignment']} was fitted to these beads, so its residual is the "
                  f"floor; {text}.")
    check = report["check_against_tiltalign"]
    if check is None:
        print("  Not checked against tiltalign: no bead alignment with its input model and QC.")
    else:
        verdict = ("the measure reproduces it" if check["agrees"] else
                   f"more than {AGREEMENT:.0%} apart: do not trust these numbers")
        print(f"  Check: on the model tiltalign was given, {check['alignment']} leaves "
              f"{check['ours_mean_nm']:.3f} nm here and tiltalign reported "
              f"{check['tiltalign_mean_nm']:.3f} nm ({check['difference']:+.1%}): {verdict}.")
    print()
    print("  Each alignment with its tilt axis turned by the one angle, the same on every view,")
    print("  that fits the beads best. Rotation is how far its transforms turn the views (mean")
    print("  over the views); the turn takes it to the beads' choice:")
    print(f"  {'alignment':<{width}}  rotation  beads' choice    turn    mean    rms  (deg, nm)")
    for r in rows:
        t = r["turn"]
        print(f"  {r['alignment']:<{width}}  {t['rotation_deg']:8.2f}  "
              f"{t['rotation_after_deg']:13.2f}  {t['degrees']:+6.2f}  "
              f"{t['mean_nm']:6.3f} {t['rms_nm']:6.3f}")
    print()
    print("  And with the axis also moved across the aligned frame, every view by the same")
    print("  distance along x, as the beads fit best (the move is what is added to the views):")
    print(f"  {'alignment':<{width}}     turn  move (nm)    mean    rms  (deg, nm)")
    for r in rows:
        a = r["axis"]
        print(f"  {r['alignment']:<{width}}  {a['turn_deg']:+7.2f}  {a['move_nm']:+9.2f}  "
              f"{a['mean_nm']:6.3f} {a['rms_nm']:6.3f}")
    print()
    _print_per_view(report, rows, "Mean residual per view (nm):",
                    lambda r: r["per_view_mean_nm"])
    print()
    _print_per_view(report, rows,
                    "Mean residual per view after each alignment's axis is turned and moved (nm):",
                    lambda r: r["axis"]["per_view_mean_nm"])


def _print_per_view(report: dict[str, Any], rows: list[dict[str, Any]], title: str,
                    values_of: Callable[[dict[str, Any]], Mapping[int, float]]) -> None:
    print(f"  {title}")
    names = [r["alignment"] for r in rows]
    print("    z   tilt  " + "  ".join(f"{n:>{max(len(n), 6)}}" for n in names))
    for z in report["views_compared"]:
        tilt = report["nominal_tilt_deg"].get(str(z))
        tilt_text = f"{tilt:6.1f}" if tilt is not None else "      "
        values = []
        for r, n in zip(rows, names, strict=True):
            value = values_of(r).get(z)
            cell = max(len(n), 6)
            values.append(f"{value:>{cell}.3f}" if value is not None else " " * cell)
        print(f"  {z:3d} {tilt_text}  " + "  ".join(values))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--project", required=True,
                        help="the project folder, e.g. outputs/ryr1-tutorial")
    parser.add_argument("--series", required=True, help="the tilt series, e.g. 161")
    parser.add_argument(
        "--alignment", action="append", default=None,
        help="a fine alignment by its label after '<series>:alignment:', e.g. fine or "
        "fine:aretomo3; repeat for more; default: every fine alignment of the series",
    )
    parser.add_argument("--model", default=None,
                        help="the bead model's registry id, when there are several")
    parser.add_argument("--min-views", type=int, default=3,
                        help="count a bead only when it is seen on this many of the views compared")
    parser.add_argument("--json", action="store_true", help="print the numbers as JSON")
    args = parser.parse_args(argv)
    if args.min_views < 3:
        parser.error("--min-views must be 3 or more: with two views a bead fits any alignment")
    try:
        report, status = run(args)
    except (LookupError, ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
