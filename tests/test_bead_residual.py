"""scripts/bead_residual.py measures each fine alignment on the beads beadtrack followed.

Synthetic series stand in for real ones: beads at known places, views made by a
known alignment, tracked positions written as the tracking stack holds them
(binned, then moved by coarse transforms). The true alignment must leave
nothing; a turned axis or a shifted view must leave something, where it is; a
tilt-angle offset common to all views must change nothing; the best common turn
must find a turned axis and take it back, and leave a shifted view where it is. On real data the
measure gave back tiltalign's own mean residual within 1% on five RyR1 series
(10 December 2026), which these tests cannot hold: they hold the arithmetic.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from cryoet_pipeline.artifacts import ArtifactRegistry
from cryoet_pipeline.models import AlignmentTransform, Artifact, ArtifactKind, TiltAlignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bead_residual  # noqa: E402

RAW = (5760, 4092)  # nx, ny of the tilt stack, a K3 frame at 1.68 A
BINNING = 2
TRACKING = (RAW[0] // BINNING, RAW[1] // BINNING)
ANGLES = np.arange(-42.0, 43.0, 3.0)
Z_VALUES = list(range(len(ANGLES)))  # collected from -42 up, so tilt order is z order
PIXEL_NM = 0.168


def _rotation(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s], [s, c]])


def _true_geometry(rng: np.random.Generator) -> bead_residual.Geometry:
    """Views turned near -84 deg, scaled within 1%, shifted up to 40 px, as tiltalign has them."""

    transforms = {}
    for z, angle in zip(Z_VALUES, ANGLES, strict=True):
        matrix = _rotation(-84.0 + rng.normal(0, 0.2)) * (1 + rng.normal(0, 0.005))
        transforms[z] = (matrix, rng.uniform(-40, 40, 2), float(angle))
    return bead_residual.Geometry(transforms)


def _series(rng: np.random.Generator, geometry: bead_residual.Geometry, *, beads: int = 30,
            noise_px: float = 0.0):
    """Beads seen through `geometry`, written as the tracking stack holds them."""

    positions = np.column_stack([
        # x across the aligned frame (the raw frame's short side, turned by the
        # alignment), y along the tilt axis, z through a 50 nm slab
        rng.uniform(-1800, 1800, beads), rng.uniform(-2600, 2600, beads),
        rng.uniform(-150, 150, beads),
    ])
    prealign = {
        z: (np.eye(2) * 1.0000005, rng.uniform(-200, 200, 2)) for z in Z_VALUES
    }
    raw_centre = np.array(RAW) / 2.0
    tracking_centre = np.array(TRACKING) / 2.0
    bead, section, xy = [], [], []
    for number, (x, y, zz) in enumerate(positions):
        for index, z in enumerate(Z_VALUES):
            matrix, shift, angle = geometry.transforms[z]
            t = math.radians(angle)
            aligned = np.array([x * math.cos(t) + zz * math.sin(t), y])
            raw = np.linalg.solve(matrix, aligned - shift) + raw_centre
            pre_matrix, pre_shift = prealign[z]
            tracked = pre_matrix @ (raw / BINNING - tracking_centre) + pre_shift / BINNING \
                + tracking_centre
            bead.append(number)
            section.append(index)
            xy.append(tracked + rng.normal(0, noise_px, 2))
    track = bead_residual.BeadTrack(np.array(bead), np.array(section), np.array(xy))
    frame = bead_residual.TrackingFrame(BINNING, TRACKING, RAW, Z_VALUES, prealign)
    return track, frame


def _mean_nm(track, frame, geometry, **kwargs) -> dict:
    z, raw = bead_residual.raw_positions(track, frame)
    return bead_residual.summary(
        bead_residual.bead_residuals(track.bead, z, raw, geometry, RAW, **kwargs), PIXEL_NM
    )


def test_the_alignment_that_made_the_views_leaves_no_residual() -> None:
    rng = np.random.default_rng(1)
    geometry = _true_geometry(rng)
    track, frame = _series(rng, geometry)
    assert _mean_nm(track, frame, geometry)["max_nm"] < 1e-6


def test_a_tilt_offset_common_to_every_view_changes_nothing() -> None:
    rng = np.random.default_rng(2)
    geometry = _true_geometry(rng)
    track, frame = _series(rng, geometry, noise_px=0.3)
    offset = bead_residual.Geometry(
        {z: (m, s, a + 4.0) for z, (m, s, a) in geometry.transforms.items()}
    )
    assert _mean_nm(track, frame, offset)["mean_nm"] == pytest.approx(
        _mean_nm(track, frame, geometry)["mean_nm"], rel=1e-9
    )


def test_a_turned_axis_leaves_a_residual_that_grows_with_the_turn() -> None:
    rng = np.random.default_rng(3)
    geometry = _true_geometry(rng)
    track, frame = _series(rng, geometry)

    def turned(deg: float) -> bead_residual.Geometry:
        r = _rotation(deg)
        return bead_residual.Geometry(
            {z: (r @ m, r @ s, a) for z, (m, s, a) in geometry.transforms.items()}
        )

    small, large = _mean_nm(track, frame, turned(0.3)), _mean_nm(track, frame, turned(1.0))
    assert 0.01 < small["mean_nm"] < large["mean_nm"]


def test_a_shifted_view_shows_on_that_view() -> None:
    rng = np.random.default_rng(4)
    geometry = _true_geometry(rng)
    track, frame = _series(rng, geometry)
    moved = dict(geometry.transforms)
    matrix, shift, angle = moved[20]
    moved[20] = (matrix, shift + np.array([3.0, -2.0]), angle)
    per_view = _mean_nm(track, frame, bead_residual.Geometry(moved))["per_view_mean_nm"]
    assert max(per_view, key=per_view.get) == 20
    assert per_view[20] > 3 * max(v for z, v in per_view.items() if z != 20)


def test_tracking_noise_comes_back_at_its_size() -> None:
    rng = np.random.default_rng(5)
    geometry = _true_geometry(rng)
    track, frame = _series(rng, geometry, beads=60, noise_px=0.5)
    # 0.5 tracking px per axis is 1 raw px; the mean length of a 2D Gaussian
    # vector is 1.25 sigma, less what each bead's three fitted numbers take up.
    expected = 1.2533 * BINNING * 0.5 * PIXEL_NM * math.sqrt(1 - 3 / (2 * len(ANGLES)))
    assert _mean_nm(track, frame, geometry)["mean_nm"] == pytest.approx(expected, rel=0.08)


def _turned(geometry: bead_residual.Geometry, deg: float) -> bead_residual.Geometry:
    """The aligned frame turned about its centre, counter-clockwise: another tilt axis angle."""

    r = _rotation(deg)
    return bead_residual.Geometry(
        {z: (r @ m, r @ s, a) for z, (m, s, a) in geometry.transforms.items()}
    )


def _best_turn(track, frame, geometry, **kwargs):
    z, raw = bead_residual.raw_positions(track, frame)
    return bead_residual.best_turn(track.bead, z, raw, geometry, RAW, **kwargs)


@pytest.mark.parametrize("deg", [0.7, -2.5])
def test_the_best_turn_finds_a_turned_axis_and_takes_it_back(deg: float) -> None:
    rng = np.random.default_rng(8)
    geometry = _true_geometry(rng)
    track, frame = _series(rng, geometry)
    turn, after = _best_turn(track, frame, _turned(geometry, deg))
    assert turn == pytest.approx(-deg, abs=1e-6)
    assert bead_residual.summary(after, PIXEL_NM)["max_nm"] < 1e-6


def test_the_turn_found_is_the_turn_applied_and_the_least() -> None:
    rng = np.random.default_rng(9)
    geometry = _turned(_true_geometry(rng), 0.4)
    track, frame = _series(rng, _true_geometry(rng), noise_px=0.3)
    turn, after = _best_turn(track, frame, geometry)

    def squares(residuals) -> float:
        return float(np.sum(residuals.vectors**2))

    z, raw = bead_residual.raw_positions(track, frame)
    applied = bead_residual.bead_residuals(track.bead, z, raw, _turned(geometry, turn), RAW)
    assert squares(after) == pytest.approx(squares(applied), rel=1e-9)
    for step in (-0.05, 0.05):
        nearby = bead_residual.bead_residuals(
            track.bead, z, raw, _turned(geometry, turn + step), RAW
        )
        assert squares(nearby) > squares(after)


def test_the_alignment_that_made_the_views_needs_no_turn() -> None:
    rng = np.random.default_rng(10)
    geometry = _true_geometry(rng)
    track, frame = _series(rng, geometry, beads=60, noise_px=0.3)
    turn, after = _best_turn(track, frame, geometry)
    before = _mean_nm(track, frame, geometry)["mean_nm"]
    assert abs(turn) < 0.02
    assert bead_residual.summary(after, PIXEL_NM)["mean_nm"] == pytest.approx(before, rel=0.01)


def test_a_turn_cannot_take_back_a_shifted_view() -> None:
    rng = np.random.default_rng(4)
    geometry = _true_geometry(rng)
    track, frame = _series(rng, geometry)
    moved = dict(geometry.transforms)
    matrix, shift, angle = moved[20]
    moved[20] = (matrix, shift + np.array([3.0, -2.0]), angle)
    _, after = _best_turn(track, frame, bead_residual.Geometry(moved))
    per_view = bead_residual.summary(after, PIXEL_NM)["per_view_mean_nm"]
    assert max(per_view, key=per_view.get) == 20
    assert per_view[20] > 3 * max(v for z, v in per_view.items() if z != 20)


def test_the_rotation_of_the_transforms_is_read_in_degrees() -> None:
    geometry = bead_residual.Geometry({
        0: (_rotation(-84.2) * 1.01, np.zeros(2), -3.0),
        1: (_rotation(-83.8) * 0.99, np.zeros(2), 0.0),
        2: (_rotation(170.0), np.zeros(2), 3.0),
    })
    assert bead_residual.transform_rotation_deg(geometry, {0, 1}) == pytest.approx(-84.0)
    assert bead_residual._wrapped(-84.0 + 0.5) == pytest.approx(-83.5)
    assert bead_residual._wrapped(179.0 + 3.0) == pytest.approx(-178.0)
    assert bead_residual._wrapped(-179.0 - 3.0) == pytest.approx(178.0)


def _moved(geometry: bead_residual.Geometry, x: float, y: float = 0.0) -> bead_residual.Geometry:
    """Every view moved by the same (x, y) in the aligned frame."""

    return bead_residual.Geometry(
        {z: (m, s + np.array([x, y]), a) for z, (m, s, a) in geometry.transforms.items()}
    )


def _best_axis(track, frame, geometry, **kwargs):
    z, raw = bead_residual.raw_positions(track, frame)
    return bead_residual.best_axis(track.bead, z, raw, geometry, RAW, **kwargs)


def test_a_tilt_axis_off_the_centre_is_found_and_moved_back() -> None:
    rng = np.random.default_rng(11)
    geometry = _true_geometry(rng)
    track, frame = _series(rng, geometry)
    off = _moved(geometry, 40.0)
    per_view = _mean_nm(track, frame, off)["per_view_mean_nm"]
    # nothing near 24 deg, the most at the ends, about half that at 0 deg
    at = {round(a): per_view[z] for z, a in zip(Z_VALUES, ANGLES, strict=True)}
    assert at[24] < 0.3 * at[0] and at[-24] < 0.3 * at[0]
    assert 1.6 * at[0] < at[42] < 2.8 * at[0]
    turn, move, after = _best_axis(track, frame, off)
    assert turn == pytest.approx(0.0, abs=1e-6)
    assert move == pytest.approx(-40.0, abs=1e-6)
    assert bead_residual.summary(after, PIXEL_NM)["max_nm"] < 1e-6
    # the turn alone cannot take it back
    _, turned_only = _best_turn(track, frame, off)
    assert bead_residual.summary(turned_only, PIXEL_NM)["mean_nm"] > 0.5 * _mean_nm(
        track, frame, off)["mean_nm"]


def test_a_move_along_the_axis_changes_nothing() -> None:
    rng = np.random.default_rng(12)
    geometry = _true_geometry(rng)
    track, frame = _series(rng, geometry)
    along = _moved(geometry, 0.0, 40.0)
    assert _mean_nm(track, frame, along)["max_nm"] < 1e-6
    _, move, _ = _best_axis(track, frame, along)
    assert move == pytest.approx(0.0, abs=1e-6)


def test_a_turned_and_moved_axis_is_found_together() -> None:
    rng = np.random.default_rng(13)
    geometry = _true_geometry(rng)
    track, frame = _series(rng, geometry)
    off = _moved(_turned(geometry, 0.7), 40.0)
    turn, move, after = _best_axis(track, frame, off)
    assert turn == pytest.approx(-0.7, abs=1e-6)
    # turning back by 0.7 deg turns the 40 px move too; its part along y is taken up
    assert move == pytest.approx(-40.0 * math.cos(math.radians(0.7)), abs=1e-6)
    assert bead_residual.summary(after, PIXEL_NM)["max_nm"] < 1e-6


def test_the_alignment_that_made_the_views_needs_no_move() -> None:
    rng = np.random.default_rng(14)
    geometry = _true_geometry(rng)
    track, frame = _series(rng, geometry, beads=60, noise_px=0.3)
    turn, move, after = _best_axis(track, frame, geometry)
    assert abs(turn) < 0.02 and abs(move) < 0.5
    before = _mean_nm(track, frame, geometry)["mean_nm"]
    assert bead_residual.summary(after, PIXEL_NM)["mean_nm"] == pytest.approx(before, rel=0.01)


def test_only_views_and_beads_named_are_counted() -> None:
    rng = np.random.default_rng(6)
    geometry = _true_geometry(rng)
    track, frame = _series(rng, geometry, noise_px=0.3)
    some = set(Z_VALUES[:10])
    result = _mean_nm(track, frame, geometry, views=some)
    assert set(result["per_view_mean_nm"]) == some
    z, raw = bead_residual.raw_positions(track, frame)
    with pytest.raises(ValueError, match="no bead is seen on 4"):
        bead_residual.bead_residuals(track.bead, z, raw, geometry, RAW, views={0, 1, 2},
                                     min_views=4)


# --- the script on a project ------------------------------------------------------------


def _alignment(geometry: bead_residual.Geometry, backend: str, stack_id: str) -> TiltAlignment:
    return TiltAlignment(
        tilt_series_id="S", backend=backend, stage="fine", input_stack_id=stack_id,
        input_binning=1, tilt_axis_angle_deg=84.0, transform_semantics="global",
        transforms=[
            AlignmentTransform(z_value=z, tilt_angle_deg=a, a11=m[0, 0], a12=m[0, 1],
                               a21=m[1, 0], a22=m[1, 1], shift_x_px=s[0], shift_y_px=s[1])
            for z, (m, s, a) in geometry.transforms.items()
        ],
    )


def _project(tmp_path: Path, monkeypatch, *, reported_nm: float | None,
             model_backend: str = "imod-beadtrack", other_stack: bool = False,
             move_px: float = 0.0):
    rng = np.random.default_rng(7)
    beads_geometry = _true_geometry(rng)
    track, frame = _series(rng, beads_geometry, noise_px=0.3)
    r = _rotation(0.5)
    turned = bead_residual.Geometry(
        {z: (r @ m, r @ s + np.array([move_px, 0.0]), a)
         for z, (m, s, a) in beads_geometry.transforms.items()}
    )
    project = tmp_path / "project"
    fine = project / "alignments" / "S" / "fine"
    fine.mkdir(parents=True)
    fiducials = project / "fiducials" / "S"
    fiducials.mkdir(parents=True)
    prexg = fiducials / "S_fiducial.prexg"
    prexg.write_text("".join(
        f"{m[0, 0]} {m[0, 1]} {m[1, 0]} {m[1, 1]} {s[0]} {s[1]}\n"
        for m, s in (frame.prealign[z] for z in Z_VALUES)
    ))
    tilt_file = fiducials / "S_fiducial.rawtlt"
    tilt_file.write_text("".join(f"{a}\n" for a in ANGLES))
    model_path = fiducials / "S_imod-beadtrack.fid"
    model_path.write_text("stand-in\n")
    (fine / "S_fine_alignment_input.fid").write_text("stand-in\n")

    beads_json = fine / "S_fine_alignment.json"
    beads_json.write_text(
        _alignment(beads_geometry, "imod-tiltalign", "S:tracking").model_dump_json()
    )
    qc = {"global_leave_out_error_nm": 0.4}
    if reported_nm is not None:
        qc["residual_mean_nm"] = reported_nm
    (fine / "S_fine_alignment_qc.json").write_text(json.dumps(qc))
    aretomo_json = fine / "S_fine_aretomo3_alignment.json"
    aretomo_json.write_text(
        _alignment(turned, "aretomo", "S:other_stack" if other_stack else "S:tilt_stack")
        .model_dump_json()
    )

    def artifact(**fields) -> Artifact:
        return Artifact(tilt_series_ids=["S"], **fields)

    artifacts = [
        artifact(id="S:tilt_stack", kind=ArtifactKind.TILT_STACK, path=project / "raw.mrc",
                 shape=(len(Z_VALUES), RAW[1], RAW[0])),
        artifact(id="S:other_stack", kind=ArtifactKind.TILT_STACK, path=project / "other.mrc",
                 shape=(len(Z_VALUES), RAW[1], RAW[0])),
        artifact(id="S:tracking", kind=ArtifactKind.ALIGNED_TILT_STACK,
                 path=fiducials / "S_fiducial_bin2_preali.mrc", parent_ids=["S:tilt_stack"],
                 shape=(len(Z_VALUES), TRACKING[1], TRACKING[0]), binning=BINNING,
                 parameters={"purpose": "fiducial_tracking", "included_z_values": Z_VALUES,
                             "prealign_transform_path": str(prexg),
                             "tilt_file_path": str(tilt_file),
                             "raw_pixel_spacing_angstrom": PIXEL_NM * 10}),
        artifact(id="S:fiducial_model", kind=ArtifactKind.FIDUCIAL_MODEL, path=model_path,
                 parent_ids=["S:tracking"], backend=model_backend),
        artifact(id="S:alignment:fine", kind=ArtifactKind.ALIGNMENT, path=beads_json,
                 parent_ids=["S:tracking", "S:fiducial_model"], parameters={"stage": "fine"},
                 software_versions={"imod": "IMOD 5.1.12"}),
        artifact(id="S:alignment:fine:aretomo3", kind=ArtifactKind.ALIGNMENT, path=aretomo_json,
                 parent_ids=["S:tilt_stack"], parameters={"stage": "fine"},
                 software_versions={"aretomo": "AreTomo3 2.3.0"}),
    ]
    ArtifactRegistry(artifacts=artifacts).write(project / "artifacts.json")
    monkeypatch.setattr(bead_residual, "read_bead_model", lambda path, workdir: track)
    return project, track, frame, beads_geometry


def _run(project: Path, capsys, *extra: str) -> tuple[int, dict]:
    status = bead_residual.main(["--project", str(project), "--series", "S", "--json", *extra])
    out = capsys.readouterr().out
    return status, (json.loads(out) if status != 2 else {})


def test_the_script_measures_each_alignment_and_checks_itself_against_tiltalign(
    tmp_path, monkeypatch, capsys
) -> None:
    project, track, frame, geometry = _project(tmp_path, monkeypatch, reported_nm=None)
    expected = _mean_nm(track, frame, geometry)["mean_nm"]
    # tiltalign's own number comes from its QC; written here as what it would be.
    qc = project / "alignments" / "S" / "fine" / "S_fine_alignment_qc.json"
    qc.write_text(
        json.dumps({"residual_mean_nm": expected * 1.05, "global_leave_out_error_nm": 0.4})
    )
    status, report = _run(project, capsys)
    assert status == 0
    rows = {row["alignment"]: row for row in report["alignments"]}
    assert set(rows) == {"fine", "fine:aretomo3"}
    assert rows["fine"]["mean_nm"] == pytest.approx(expected)
    # its axis turned 0.5 deg: on a K3 field that is as large as the tracking noise
    assert rows["fine:aretomo3"]["mean_nm"] > 1.5 * rows["fine"]["mean_nm"]
    assert rows["fine:aretomo3"]["program"] == "AreTomo3 2.3.0"
    assert report["check_against_tiltalign"]["agrees"] is True
    assert report["views_compared"] == Z_VALUES

    # turned back by the beads, it lands on the bead alignment's rotation and residual
    fine, aretomo3 = rows["fine"]["turn"], rows["fine:aretomo3"]["turn"]
    assert abs(fine["degrees"]) < 0.05
    assert aretomo3["degrees"] == pytest.approx(-0.5, abs=0.05)
    assert fine["rotation_deg"] == pytest.approx(-84.0, abs=0.2)
    assert aretomo3["rotation_deg"] == pytest.approx(fine["rotation_deg"] + 0.5, abs=1e-6)
    assert aretomo3["rotation_after_deg"] == pytest.approx(fine["rotation_after_deg"], abs=0.05)
    assert aretomo3["mean_nm"] == pytest.approx(rows["fine"]["mean_nm"], rel=0.05)


def test_the_printed_report_shows_the_turn(tmp_path, monkeypatch, capsys) -> None:
    project, *_ = _project(tmp_path, monkeypatch, reported_nm=None)
    assert bead_residual.main(["--project", str(project), "--series", "S"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    header = next(i for i, row in enumerate(lines)
                  if row.split()[:2] == ["alignment", "rotation"])
    table = {row.split()[0]: row.split()[1:] for row in lines[header + 1:header + 3]}
    rotation, choice, turn, *_ = table["fine:aretomo3"]
    assert float(turn) == pytest.approx(-0.5, abs=0.05)
    assert float(choice) == pytest.approx(float(rotation) + float(turn), abs=0.011)
    assert "after each alignment's axis is turned and moved" in out

    def column(title: str) -> float:
        start = next(i for i, row in enumerate(lines) if title in row) + 2
        return sum(float(row.split()[3]) for row in lines[start:start + len(Z_VALUES)])

    # fine:aretomo3 is the fourth column; turned back, it comes down to the beads' floor
    assert column("after each alignment's axis") < 0.8 * column("Mean residual per view (nm)")


def test_a_check_more_than_ten_percent_off_fails(tmp_path, monkeypatch, capsys) -> None:
    project, track, frame, geometry = _project(tmp_path, monkeypatch, reported_nm=None)
    expected = _mean_nm(track, frame, geometry)["mean_nm"]
    qc = project / "alignments" / "S" / "fine" / "S_fine_alignment_qc.json"
    qc.write_text(json.dumps({"residual_mean_nm": expected * 1.2}))
    status, report = _run(project, capsys)
    assert status == 1
    assert report["check_against_tiltalign"]["agrees"] is False


def test_one_alignment_can_be_asked_for(tmp_path, monkeypatch, capsys) -> None:
    project, *_ = _project(tmp_path, monkeypatch, reported_nm=1.0)
    status, report = _run(project, capsys, "--alignment", "fine:aretomo3")
    assert [row["alignment"] for row in report["alignments"]] == ["fine:aretomo3"]
    assert report["check_against_tiltalign"] is None
    assert status == 0


def test_patch_tracking_is_not_beads(tmp_path, monkeypatch, capsys) -> None:
    project, *_ = _project(tmp_path, monkeypatch, reported_nm=1.0, model_backend="imod-patch-track")
    status = bead_residual.main(["--project", str(project), "--series", "S"])
    assert status == 2
    assert "has no bead model" in capsys.readouterr().err
    status = bead_residual.main(
        ["--project", str(project), "--series", "S", "--model", "S:fiducial_model"]
    )
    assert status == 2
    assert "tracks patches, not beads" in capsys.readouterr().err


def test_an_alignment_of_another_tilt_stack_is_refused(tmp_path, monkeypatch, capsys) -> None:
    project, *_ = _project(tmp_path, monkeypatch, reported_nm=1.0, other_stack=True)
    status = bead_residual.main(["--project", str(project), "--series", "S"])
    assert status == 2
    assert "another tilt stack" in capsys.readouterr().err


def test_an_axis_off_the_centre_is_found_on_a_project(tmp_path, monkeypatch, capsys) -> None:
    project, *_ = _project(tmp_path, monkeypatch, reported_nm=1.0, move_px=30.0)
    _, report = _run(project, capsys)
    rows = {row["alignment"]: row for row in report["alignments"]}
    fine, aretomo3 = rows["fine"], rows["fine:aretomo3"]
    assert abs(fine["axis"]["turn_deg"]) < 0.05 and abs(fine["axis"]["move_nm"]) < 0.1
    assert aretomo3["axis"]["turn_deg"] == pytest.approx(-0.5, abs=0.05)
    assert aretomo3["axis"]["move_nm"] == pytest.approx(-30.0 * PIXEL_NM, abs=0.1)
    assert aretomo3["axis"]["mean_nm"] == pytest.approx(fine["mean_nm"], rel=0.05)
    # the turn alone leaves the move
    assert aretomo3["turn"]["mean_nm"] > 1.5 * fine["mean_nm"]
