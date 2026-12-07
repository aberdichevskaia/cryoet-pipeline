from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import typer
import zarr

# A picked series, from the decoys' tests.
from test_null_decoys import SERIES, _membrane_lane, project  # noqa: F401
from typer.testing import CliRunner

from cryoet_pipeline import cli
from cryoet_pipeline.artifacts import ArtifactRegistry
from cryoet_pipeline.models import (
    Artifact,
    ArtifactKind,
    AxisOrder,
    TiltImage,
    TiltSeriesManifest,
)
from cryoet_pipeline.particles import read_star_loop
from cryoet_pipeline.pick_geometry import (
    MembraneRule,
    PickGeometry,
    measure_picks,
    summarize,
    unrelated_angles,
    write_star_subset,
)
from cryoet_pipeline.rotations import matrix_to_relion_euler, relion_euler_to_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_series  # noqa: E402

_SHAPE = (48, 48, 48)
_CENTRE = np.array([24.0, 24.0, 24.0])  # x, y, z
_RADIUS = 15.0
_PATCH_PX = 6.0
"""The normal's patch: a plate of the 1.5-voxel shell, small against its radius."""


def _membrane() -> np.ndarray:
    """A spherical shell about 1.5 voxels thick, as (z, y, x)."""

    z, y, x = np.indices(_SHAPE)
    radius = np.sqrt((x - _CENTRE[0]) ** 2 + (y - _CENTRE[1]) ** 2 + (z - _CENTRE[2]) ** 2)
    return np.abs(radius - _RADIUS) < 0.75


def _angles_with_z_along(direction: tuple[float, float, float]) -> tuple[float, float, float]:
    """RELION angles whose template z axis lands on `direction` in the tomogram."""

    z_axis = np.asarray(direction, dtype=float)
    z_axis /= np.linalg.norm(z_axis)
    helper = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(helper, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    matrix = np.column_stack([x_axis, y_axis, z_axis])
    angles = matrix_to_relion_euler(matrix)
    # The pipeline's convention, x_tomogram = A @ x_template: the column is the axis.
    np.testing.assert_allclose(relion_euler_to_matrix(*angles)[:, 2], z_axis, atol=1e-9)
    return angles


# Each: a position (x, y, z) and the direction its template z axis points.
_PICKS = {
    # Under the membrane, axis outward: toward the membrane, along its normal.
    "inside_outward": ((33.0, 24.0, 24.0), (1.0, 0.0, 0.0)),
    # Same place, axis tangential: right distance, wrong orientation.
    "inside_tangential": ((33.0, 24.0, 24.0), (0.0, 1.0, 0.0)),
    # Outside the shell, axis outward: along the normal but pointing away.
    "outside_outward": ((24.0, 45.0, 24.0), (0.0, 1.0, 0.0)),
    # Far from any membrane.
    "centre": ((24.0, 24.0, 24.0), (0.0, 0.0, 1.0)),
    # On the membrane itself, where there is no direction to it.
    "on_membrane": ((9.0, 24.0, 24.0), (1.0, 0.0, 0.0)),
}


def _write_picks_star(
    path: Path,
    picks: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] | None = None,
) -> list[str]:
    picks = _PICKS if picks is None else picks
    rows = []
    for index, ((x, y, z), direction) in enumerate(picks.values()):
        rot, tilt, psi = _angles_with_z_along(direction)
        rows.append(
            f"{x:.6f} {y:.6f} {z:.6f} {rot:.6f} {tilt:.6f} {psi:.6f} {0.5 - 0.01 * index:.6f}"
        )
    path.write_text(
        "# Created by the starfile Python package\n\n"
        "data_particles\n\n"
        "loop_\n"
        "_rlnCoordinateX #1\n"
        "_rlnCoordinateY #2\n"
        "_rlnCoordinateZ #3\n"
        "_rlnAngleRot #4\n"
        "_rlnAngleTilt #5\n"
        "_rlnAnglePsi #6\n"
        "_rlnLCCmax #7\n" + "\n".join(rows) + "\n"
    )
    return list(picks)


def _measured(tmp_path: Path) -> dict[str, PickGeometry]:
    star = tmp_path / "picks.star"
    names = _write_picks_star(star)
    return dict(
        zip(names, measure_picks(star, _membrane(), patch_radius_px=_PATCH_PX), strict=True)
    )


def test_distance_and_axis_angle_follow_the_membrane(tmp_path: Path) -> None:
    picks = _measured(tmp_path)

    inside = picks["inside_outward"]
    # Radius 9 against a shell whose inner voxels sit at about 14.25 to 15.
    assert 5.0 <= inside.distance_px <= 6.5
    assert inside.axis_angle_deg < 15.0, "outward, toward the membrane above it"
    assert inside.normal_angle_deg < 15.0

    tangential = picks["inside_tangential"]
    assert tangential.distance_px == inside.distance_px
    assert tangential.normal_angle_deg > 75.0

    outside = picks["outside_outward"]
    assert 4.5 <= outside.distance_px <= 6.5
    # Along the normal as a line, but pointing away from the membrane below it.
    assert outside.axis_angle_deg > 165.0
    assert outside.normal_angle_deg < 15.0

    centre = picks["centre"]
    assert 13.5 <= centre.distance_px <= 15.0
    # Every voxel of the shell is about as near: no one normal is this pick's.
    assert math.isnan(centre.normal_angle_deg)
    assert centre.normal is None

    on = picks["on_membrane"]
    assert on.distance_px == 0.0
    # In the membrane there is no side to point to, but there is a normal: the
    # pick's axis runs along it.
    assert math.isnan(on.axis_angle_deg)
    assert on.normal_angle_deg < 15.0


def test_the_rule_keeps_what_sits_and_points_as_the_target_does(tmp_path: Path) -> None:
    picks = _measured(tmp_path)

    def kept(rule: MembraneRule) -> set[str]:
        return {name for name, pick in picks.items() if rule.keeps(pick, 1.0)}

    lattice = MembraneRule(
        max_distance_angstrom=8.0,
        normal_angle_deg=0.0,
        angle_tolerance_deg=20.0,
        axis_direction="toward",
    )
    assert kept(lattice) == {"inside_outward"}
    # Either side of the membrane once the direction is not asked for, and in
    # it: a pick on the membrane has a normal, though no side.
    either = MembraneRule(max_distance_angstrom=8.0, normal_angle_deg=0.0, angle_tolerance_deg=20.0)
    assert kept(either) == {"inside_outward", "outside_outward", "on_membrane"}
    # Distance alone, for a target with no fixed orientation: a pick on the
    # membrane has no angle, but no angle is asked of it.
    distance_only = MembraneRule(max_distance_angstrom=8.0)
    assert kept(distance_only) == {
        "inside_outward",
        "inside_tangential",
        "outside_outward",
        "on_membrane",
    }
    assert kept(MembraneRule(min_distance_angstrom=1.0, max_distance_angstrom=8.0)) == {
        "inside_outward",
        "inside_tangential",
        "outside_outward",
    }
    # Any angle at all, at any distance: a pick with no normal still has none.
    assert kept(MembraneRule(normal_angle_deg=0.0, angle_tolerance_deg=90.0)) == {
        "inside_outward",
        "inside_tangential",
        "outside_outward",
        "on_membrane",
    }
    # A target meeting the membrane at its own angle, here a right angle.
    assert kept(
        MembraneRule(max_distance_angstrom=8.0, normal_angle_deg=90.0, angle_tolerance_deg=20.0)
    ) == {"inside_tangential"}


def _slab() -> np.ndarray:
    """A flat membrane 7 voxels thick, z 20 to 26, as (z, y, x): thicker than a
    pick is far from its middle, as a bilayer at a fine pixel is."""

    membrane = np.zeros(_SHAPE, dtype=bool)
    membrane[20:27] = True
    return membrane


def test_a_pick_inside_the_membrane_is_measured_against_its_plane(tmp_path: Path) -> None:
    """A transmembrane protein's centre can lie in the bilayer. Before the normal
    was a fitted plane it was the direction from the pick to the membrane, which
    there is none of inside it, and every such pick was dropped."""

    star = tmp_path / "slab.star"
    names = _write_picks_star(
        star,
        {
            "in_along": ((24.0, 24.0, 22.0), (0.0, 0.0, 1.0)),
            "in_across": ((24.0, 24.0, 22.0), (1.0, 0.0, 0.0)),
            "above_toward": ((24.0, 24.0, 34.0), (0.0, 0.0, -1.0)),
            "above_away": ((24.0, 24.0, 34.0), (0.0, 0.0, 1.0)),
        },
    )
    picks = dict(
        zip(names, measure_picks(star, _slab(), patch_radius_px=10.0), strict=True)
    )

    assert picks["in_along"].distance_px == 0.0
    assert picks["in_along"].normal_angle_deg < 1.0
    assert picks["in_across"].normal_angle_deg > 89.0
    assert math.isnan(picks["in_along"].axis_angle_deg)
    assert picks["above_toward"].axis_angle_deg < 1.0
    assert picks["above_away"].axis_angle_deg > 179.0

    rule = MembraneRule(max_distance_angstrom=10.0, normal_angle_deg=0.0, angle_tolerance_deg=20.0)
    assert {name for name, pick in picks.items() if rule.keeps(pick, 1.0)} == {
        "in_along",
        "above_toward",
        "above_away",
    }
    # A side is asked for, and inside the membrane there is none.
    toward = MembraneRule(
        max_distance_angstrom=10.0,
        normal_angle_deg=0.0,
        angle_tolerance_deg=20.0,
        axis_direction="toward",
    )
    assert {name for name, pick in picks.items() if toward.keeps(pick, 1.0)} == {"above_toward"}


def test_a_membrane_that_is_no_plate_gives_no_normal(tmp_path: Path) -> None:
    """A thin tube spreads along one direction only, and a slab thicker than the
    patch fills it as a ball does: neither has one normal."""

    tube = np.zeros(_SHAPE, dtype=bool)
    tube[23:26, 23:26, :] = True
    star = tmp_path / "tube.star"
    _write_picks_star(star, {"beside": ((24.0, 30.0, 24.0), (0.0, 1.0, 0.0))})
    (beside,) = measure_picks(star, tube, patch_radius_px=8.0)
    assert beside.normal is None
    assert math.isnan(beside.normal_angle_deg)

    star = tmp_path / "thick.star"
    _write_picks_star(star, {"in": ((24.0, 24.0, 22.0), (0.0, 0.0, 1.0))})
    (inside,) = measure_picks(star, _slab(), patch_radius_px=3.0)
    assert inside.normal is None
    (inside,) = measure_picks(star, _slab(), patch_radius_px=10.0)
    assert inside.normal is not None


def _geometry(axis: np.ndarray, normal: np.ndarray) -> PickGeometry:
    angle = math.degrees(math.acos(min(1.0, abs(float(np.dot(axis, normal))))))
    return PickGeometry(
        row=0,
        x_px=0.0,
        y_px=0.0,
        z_px=0.0,
        score=None,
        distance_px=1.0,
        axis_angle_deg=angle,
        normal_angle_deg=angle,
        axis=(float(axis[0]), float(axis[1]), float(axis[2])),
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
    )


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_unrelated_axes_fall_near_the_normal_one_minus_cos_of_the_time() -> None:
    """For directions spread evenly, |cos| is uniform, so the share within an
    angle t of a line is 1 - cos t: the number the default tolerance quotes."""

    rng = np.random.default_rng(7)
    axes = _unit(rng.normal(size=(1500, 3)))
    normals = _unit(rng.normal(size=(1500, 3)))
    picks = [_geometry(axis, normal) for axis, normal in zip(axes, normals, strict=True)]
    edges = [10.0 * index for index in range(10)]

    result = unrelated_angles(picks, edges, (0.0, 30.0))

    assert result is not None
    per_bin, share = result
    assert share == pytest.approx(1.0 - math.cos(math.radians(30.0)), abs=0.003)
    expected = [
        len(picks) * (math.cos(math.radians(low)) - math.cos(math.radians(low + 10.0)))
        for low in edges[:-1]
    ]
    np.testing.assert_allclose(per_bin, expected, rtol=0.03)


def test_the_null_pairs_each_axis_with_the_other_picks_normals() -> None:
    """Two picks, each axis along its own normal, the normals at right angles:
    every pick is at 0 deg, and every pairing of one's axis with the other's
    normal at 90."""

    x, y = np.eye(3)[0], np.eye(3)[1]
    picks = [_geometry(x, x), _geometry(y, y)]
    rule = MembraneRule(normal_angle_deg=0.0, angle_tolerance_deg=20.0)

    summary = summarize(picks, [True, True], voxel_size_angstrom=1.0, rule=rule)

    histogram = summary["normal_angle_histogram"]
    assert [entry["picks"] for entry in histogram] == [2] + [0] * 8
    assert [entry["expected_if_unrelated"] for entry in histogram] == [0.0] * 8 + [2.0]
    angle_rule = summary["angle_rule"]
    assert angle_rule["observed"] == 2
    assert angle_rule["expected_if_unrelated"] == 0.0


def test_the_excess_over_the_null_says_whether_axes_follow_their_membranes() -> None:
    rng = np.random.default_rng(11)
    normals = _unit(rng.normal(size=(400, 3)))
    rule = MembraneRule(normal_angle_deg=0.0, angle_tolerance_deg=30.0)

    def excess(axes: np.ndarray, normals: np.ndarray) -> float:
        picks = [_geometry(axis, normal) for axis, normal in zip(axes, normals, strict=True)]
        summary = summarize(picks, [True] * len(picks), voxel_size_angstrom=1.0, rule=rule)
        return float(summary["angle_rule"]["excess_standard_errors"])

    # Each axis 10 deg or less off its own normal: far above the pairing.
    tilted = _unit(normals + 0.15 * _unit(rng.normal(size=(400, 3))))
    assert excess(tilted, normals) > 10.0
    # Axes that ignore the membranes: the excess is a standard score, mean 0 and
    # spread 1 over many draws. One draw can be 3 off (seed 11 here was).
    unrelated = [
        excess(_unit(rng.normal(size=(200, 3))), _unit(rng.normal(size=(200, 3))))
        for _ in range(40)
    ]
    assert abs(float(np.mean(unrelated))) < 0.5
    assert 0.6 < float(np.std(unrelated)) < 1.4


def test_a_rule_refuses_what_it_could_not_apply() -> None:
    with pytest.raises(ValueError, match="go together"):
        MembraneRule(normal_angle_deg=0.0)
    with pytest.raises(ValueError, match="larger than the minimum"):
        MembraneRule(min_distance_angstrom=50.0, max_distance_angstrom=20.0)
    with pytest.raises(ValueError, match="axis direction"):
        MembraneRule(axis_direction="inward")
    with pytest.raises(ValueError, match="0 to 90"):
        MembraneRule(normal_angle_deg=120.0, angle_tolerance_deg=10.0)


def test_the_subset_keeps_the_header_and_the_rows_asked_for(tmp_path: Path) -> None:
    source = tmp_path / "picks.star"
    _write_picks_star(source)
    destination = tmp_path / "kept.star"

    assert write_star_subset(source, destination, [0, 2]) == 2

    columns, rows = read_star_loop(source)
    kept_columns, kept_rows = read_star_loop(destination)
    assert kept_columns == columns
    # Row numbers mean what read_star_loop means by them.
    assert kept_rows == [rows[0], rows[2]]
    header = source.read_text().split("_rlnLCCmax #7\n")[0]
    assert destination.read_text().startswith(header)


def _series_registry(tmp_path: Path, *, with_segmentation: bool = True) -> tuple[Path, Path]:
    tomogram_path = tmp_path / "tomogram.zarr"
    zarr.save(tomogram_path, np.zeros(_SHAPE, dtype=np.float32))
    tomogram = Artifact(
        id="TS_TEST:tomogram:fine:bin8",
        kind=ArtifactKind.TOMOGRAM,
        path=tomogram_path,
        shape=_SHAPE,
        axis_order=AxisOrder.ZYX,
        pixel_spacing_angstrom=1.0,
        variant="bin8",
        parameters={"tilt_series_id": "TS_TEST", "tomogram_branch": "full"},
    )
    segmentation_path = tmp_path / "segmentation.zarr"
    zarr.save(segmentation_path, _membrane().astype(np.float32))
    segmentation = Artifact(
        id="TS_TEST:segmentation:full:membrain-seg:bin8",
        kind=ArtifactKind.SEGMENTATION,
        path=segmentation_path,
        parent_ids=[tomogram.id],
        shape=_SHAPE,
        variant="bin8",
        parameters={"tilt_series_id": "TS_TEST", "tomogram_branch": "full"},
    )
    star = tmp_path / "picks" / "TS_TEST_full_pytom-match-pick_bin8_particles.star"
    star.parent.mkdir()
    _write_picks_star(star)
    picks = Artifact(
        id="TS_TEST:picks:full:pytom-match-pick:bin8",
        kind=ArtifactKind.PICKS,
        path=star,
        parent_ids=[tomogram.id],
        shape=(len(_PICKS),),
        pixel_spacing_angstrom=1.0,
        variant="bin8",
        parameters={
            "backend": "pytom-match-pick",
            "tilt_series_id": "TS_TEST",
            "tomogram_branch": "full",
            "input_tomogram_id": tomogram.id,
            "segmentation_id": segmentation.id if with_segmentation else None,
            "pytom_job_json_path": str(tmp_path / "TS_TEST_job.json"),
            "qc_path": str(tmp_path / "picking_qc.json"),
        },
    )
    registry = ArtifactRegistry.empty()
    for artifact in (tomogram, segmentation, picks):
        registry.add(artifact)
    registry_path = tmp_path / "artifacts.json"
    registry.write(registry_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        TiltSeriesManifest(
            tilt_series_id="TS_TEST",
            source_mdoc=Path("TS_TEST.mdoc"),
            raw_pixel_spacing_angstrom=1.0,
            images=[
                TiltImage(
                    z_value=0,
                    tilt_angle_deg=0.0,
                    subframe_path="frame.mrc",
                    num_subframes=1,
                    pixel_spacing_angstrom=1.0,
                    binning=1,
                )
            ],
        ).model_dump_json()
    )
    return registry_path, manifest_path


def _filter(tmp_path: Path, registry: Path, manifest: Path, *extra: str) -> object:
    return CliRunner().invoke(
        cli.app,
        [
            "filter-picks",
            "--manifest",
            str(manifest),
            "--registry",
            str(registry),
            "--out",
            str(tmp_path / "outputs"),
            "--variant",
            "bin8",
            "--output-variant",
            "bin8-membrane",
            "--max-membrane-distance-angstrom",
            "8",
            "--normal-angle-deg",
            "0",
            "--angle-tolerance-deg",
            "20",
            "--axis-direction",
            "toward",
            "--normal-patch-radius-angstrom",
            str(_PATCH_PX),
            *extra,
        ],
    )


def test_the_kept_picks_are_a_pick_list_extraction_can_select(tmp_path: Path) -> None:
    registry_path, manifest_path = _series_registry(tmp_path)

    result = _filter(tmp_path, registry_path, manifest_path)

    assert result.exit_code == 0, result.output
    assert "kept 1 of 5" in result.output
    registry = ArtifactRegistry.load(registry_path)
    manifest = TiltSeriesManifest.model_validate_json(manifest_path.read_text())
    # Found by its label, the way extract-particles --variant finds picks.
    filtered = cli._picks_artifact(registry, manifest, variant="bin8-membrane")
    original = registry.get("TS_TEST:picks:full:pytom-match-pick:bin8")
    assert filtered.id == "TS_TEST:picks:full:pytom-match-pick:bin8-membrane"
    assert filtered.parent_ids == [original.id, "TS_TEST:segmentation:full:membrain-seg:bin8"]
    assert filtered.shape == (1,)
    # What extraction reads from picks is carried over unchanged.
    for key in ("input_tomogram_id", "pytom_job_json_path", "backend", "tomogram_branch"):
        assert filtered.parameters[key] == original.parameters[key]
    assert filtered.parameters["membrane_filter"]["kept"] == 1
    _, rows = read_star_loop(filtered.path)
    _, original_rows = read_star_loop(original.path)
    assert rows == [original_rows[0]]
    # The original is untouched and still selected by its own label.
    assert cli._picks_artifact(registry, manifest, variant="bin8").id == original.id
    report = json.loads(Path(filtered.parameters["qc_path"]).read_text())
    assert report["kept"] == 1
    # The pick at the sphere's centre has the membrane evenly around it, and the
    # one on the membrane has a normal but no side.
    assert report["no_direction"] == 2
    assert report["no_normal"] == 1
    assert filtered.parameters["membrane_filter"]["normal_patch_radius_angstrom"] == _PATCH_PX


def test_an_angle_without_a_tolerance_takes_the_default(tmp_path: Path) -> None:
    """A lane leaves the tolerance out unless the person changes it."""

    registry_path, manifest_path = _series_registry(tmp_path)
    result = CliRunner().invoke(
        cli.app,
        [
            "filter-picks", "--manifest", str(manifest_path), "--registry", str(registry_path),
            "--out", str(tmp_path / "outputs"), "--variant", "bin8",
            "--output-variant", "bin8-membrane", "--normal-angle-deg", "0",
            "--normal-patch-radius-angstrom", str(_PATCH_PX), "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "angle tolerance: 30 deg, the default" in result.output
    [report] = (tmp_path / "outputs").rglob("*_membrane_filter_qc.json")
    assert json.loads(report.read_text())["rule"]["angle_tolerance_deg"] == 30.0


def test_a_dry_run_reports_and_registers_nothing(tmp_path: Path) -> None:
    registry_path, manifest_path = _series_registry(tmp_path)
    before = registry_path.read_text()

    result = _filter(tmp_path, registry_path, manifest_path, "--dry-run")

    assert result.exit_code == 0, result.output
    assert "dry run: nothing registered" in result.output
    assert "distance to membrane" in result.output
    assert registry_path.read_text() == before
    tables = list((tmp_path / "outputs").rglob("*_membrane_filter.tsv"))
    assert len(tables) == 1
    assert not list((tmp_path / "outputs").rglob("*bin8-membrane_particles.star"))


def test_a_filtered_list_finds_its_template_and_membrane_through_its_lineage(
    tmp_path: Path,
) -> None:
    """visualize-picks once looked these up by label and refused a filtered list.

    The filtered picks carry a label of their own, while the template, its mask
    and the segmentation keep the lane's, so the label finds none of them.
    """

    def artifact(
        id_: str,
        kind: ArtifactKind,
        parents: list[str],
        *,
        variant: str = "bin8",
        template_id: str | None = None,
    ) -> Artifact:
        parameters: dict[str, object] = {"tilt_series_id": "TS_TEST"}
        if template_id is not None:
            parameters["template_id"] = template_id
        return Artifact(
            id=id_,
            kind=kind,
            path=tmp_path / id_.replace(":", "_"),
            parent_ids=parents,
            variant=variant,
            parameters=parameters,
        )

    tomogram = artifact("TS_TEST:tomogram", ArtifactKind.TOMOGRAM, [])
    template = artifact("TS_TEST:template", ArtifactKind.TEMPLATE, [])
    mask = artifact(
        "TS_TEST:template_mask", ArtifactKind.TEMPLATE_MASK, [template.id], template_id=template.id
    )
    segmentation = artifact("TS_TEST:segmentation", ArtifactKind.SEGMENTATION, [tomogram.id])
    match = artifact(
        "TS_TEST:template_match",
        ArtifactKind.TEMPLATE_MATCH,
        [tomogram.id, segmentation.id, template.id, mask.id],
    )
    picks = artifact("TS_TEST:picks:bin8", ArtifactKind.PICKS, [match.id])
    filtered = artifact(
        "TS_TEST:picks:bin8-membrane",
        ArtifactKind.PICKS,
        [picks.id, segmentation.id],
        variant="bin8-membrane",
    )
    registry = ArtifactRegistry.empty()
    for one in (tomogram, template, mask, segmentation, match, picks, filtered):
        registry.add(one)
    manifest = TiltSeriesManifest.model_validate_json(
        _series_registry(tmp_path / "manifest_only")[1].read_text()
    )

    with pytest.raises(typer.BadParameter, match="no template"):
        cli._template_artifacts(registry, manifest, variant="bin8-membrane")
    assert cli._template_from_picks(registry, filtered) == (template, mask)
    assert registry.ancestors_of_kind(filtered.id, ArtifactKind.SEGMENTATION) == [segmentation]
    # And the lane's own picks still find the same ones.
    assert cli._template_from_picks(registry, picks) == (template, mask)


def test_picks_matched_against_template_files_find_the_registered_pair(tmp_path: Path) -> None:
    """The pick ablation passes its templates as files, made under labels of their own.

    Its picks have no template in their lineage and their label finds none, but
    they record the files; when those are a registered template and its mask,
    that pair is what the report and visualize-picks should show.
    """

    def artifact(id_: str, kind: ArtifactKind, variant: str, **parameters: object) -> Artifact:
        return Artifact(
            id=id_,
            kind=kind,
            path=tmp_path / f"{id_.replace(':', '_')}.mrc",
            variant=variant,
            parameters={"tilt_series_id": "TS_TEST", **parameters},
        )

    template = artifact("TS_TEST:template:tpl60", ArtifactKind.TEMPLATE, "bin8-abl-tpl60")
    mask = artifact(
        "TS_TEST:template_mask:tpl60",
        ArtifactKind.TEMPLATE_MASK,
        "bin8-abl-tpl60",
        template_id=template.id,
    )
    other_mask = tmp_path / "another_mask.mrc"

    def picks(template_path: object, mask_path: object) -> Artifact:
        return artifact(
            "TS_TEST:picks:abl",
            ArtifactKind.PICKS,
            "bin8-abl-new25-pl",
            pytom_template_path=template_path,
            pytom_template_mask_path=mask_path,
        )

    registry = ArtifactRegistry.empty()
    for one in (template, mask):
        registry.add(one)
    matched = picks(str(template.path), str(mask.path))
    assert cli._template_from_picks(registry, matched) == (template, mask)
    # A file that is not registered, or a mask other than the template's own,
    # names no pair, and the caller falls back to the label.
    unregistered = picks(str(tmp_path / "x.mrc"), str(mask.path))
    assert cli._template_from_picks(registry, unregistered) is None
    assert cli._template_from_picks(registry, picks(str(template.path), str(other_mask))) is None
    assert cli._template_from_picks(registry, picks(None, None)) is None


def test_picks_searched_without_a_membrane_are_refused(tmp_path: Path) -> None:
    registry_path, manifest_path = _series_registry(tmp_path, with_segmentation=False)

    result = _filter(tmp_path, registry_path, manifest_path)

    assert result.exit_code != 0
    assert "no membrane" in result.output


def test_extraction_cuts_the_filtered_picks_into_the_lane_s_particles(
    project: Path,  # noqa: F811
) -> None:
    """A lane with [membrane_filter] extracts the kept picks, under the label
    filter-picks gave them, into particles under the lane's own label, the one
    its MRA reads."""

    registry_path = project / "artifacts.json"
    registry = ArtifactRegistry.load(registry_path)
    real = registry.get(f"{SERIES}:picks:full:pytom-match-pick:bin8")
    kept_star = real.path.with_name("kept.star")
    write_star_subset(real.path, kept_star, [0, 1])
    kept = Artifact.model_validate(
        {
            **real.model_dump(mode="json"),
            "id": f"{SERIES}:picks:full:pytom-match-pick:bin8-membrane",
            "variant": "bin8-membrane",
            "path": str(kept_star),
            "parent_ids": [real.id],
            "shape": [2],
            "parameters": {**real.parameters, "filtered_from": real.id},
        }
    )
    registry.add(kept)
    registry.commit(registry_path)
    lane = _membrane_lane(4)
    lane["membrane_filter"] = {"normal_angle_deg": 0}
    command = dict(run_series.build_steps(lane, project, SERIES))["extract-particles"]

    result = CliRunner().invoke(cli.app, command)

    assert result.exit_code == 0, result.output
    registry = ArtifactRegistry.load(registry_path)
    [stack] = [
        artifact
        for artifact in registry.artifacts
        if artifact.kind is ArtifactKind.PARTICLE_STACK
    ]
    assert stack.variant == "bin8"
    assert kept.id in stack.parent_ids
    assert real.id not in stack.parent_ids
    assert stack.shape is not None and stack.shape[0] == 2

    # The bypass inputs take no registered picks to select.
    bypass = CliRunner().invoke(
        cli.app,
        [*command, "--picks-star", str(real.path)],
    )
    assert bypass.exit_code != 0
    assert "bypass" in bypass.output
