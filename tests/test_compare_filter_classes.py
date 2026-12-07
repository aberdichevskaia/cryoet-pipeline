"""scripts/compare_filter_classes.py: the filter's decision on each particle's pick, by class."""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
import compare_filter_classes as script  # noqa: E402
from test_class_visualization import SETUP, _classes, _project  # noqa: E402
from test_classification_report import SECOND, TAGS, make_project, row, write_table  # noqa: E402
from test_mra_from_registry import QUIET, SERIES, _short  # noqa: E402

from cryoet_pipeline.backends.dynamo_search import native_to_dynamo  # noqa: E402
from cryoet_pipeline.mra_runs import PARTICLES, node_folder, run_plan  # noqa: E402
from cryoet_pipeline.mra_setup import plan_from_registry  # noqa: E402
from cryoet_pipeline.particle_tables import read_particle_table  # noqa: E402

LABEL = "bin8-mftest"
HEADER = ("row\tx_px\ty_px\tz_px\tscore\tdistance_angstrom\taxis_angle_deg\t"
          "normal_angle_deg\tkept")
# What each status writes: kept, normal angle, distance.
WRITTEN = {script.KEPT: (1, 3.0, 40.0), script.DROPPED: (0, 70.0, 150.0),
           script.NO_NORMAL: (0, float("nan"), 30.0)}
STATUSES = (script.KEPT, script.DROPPED, script.NO_NORMAL)


def _status(tag: int) -> str:
    return STATUSES[tag % 3]


def _write_table(project: Path, series: str, picks: list[tuple[np.ndarray, str]]) -> Path:
    """A filter-picks table: two picks that no particle came from, then the picks given
    in reverse, each with its status, so that no row is a particle's own index."""

    path = (project / "qc" / series / "picking"
            / f"{series}_full_pytom-match-pick_{LABEL}_membrane_filter.tsv")
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = [(np.array([500.0, 500.0, 50.0]), script.KEPT),
             (np.array([520.0, 480.0, 60.0]), script.DROPPED)]
    lines = [HEADER]
    for number, (position, status) in enumerate([*extra, *reversed(picks)]):
        kept, angle, distance = WRITTEN[status]
        x, y, z = position
        lines.append(f"{number}\t{x:.2f}\t{y:.2f}\t{z:.2f}\t{0.2 - 0.001 * number:.6f}\t"
                     f"{distance:.1f}\t{180 - angle:.1f}\t{angle:.1f}\t{kept}")
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture(scope="module")
def mra_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    project = _project(tmp_path_factory.mktemp("filter_classes"))
    plan = _short(plan_from_registry(project, "bin8", SERIES, ["subset", "noise"], **SETUP,
                                     **QUIET))
    folder = project / "mra" / "first"
    run_plan(plan, folder, **QUIET)
    return folder


def _particles(run: Path) -> dict[int, tuple[str, np.ndarray]]:
    setup, _ = read_particle_table(node_folder(run, 0) / PARTICLES)
    return {int(tag): (str(series), np.array([x, y, z], dtype=float))
            for tag, series, x, y, z in zip(setup["particle_id"], setup["tilt_series_id"],
                                            setup["position_x_px"], setup["position_y_px"],
                                            setup["position_z_px"], strict=True)}


def _tables(project: Path, particles: dict[int, tuple[str, np.ndarray]],
            series: tuple[str, ...]) -> None:
    """A table per series named, each pick 0.4 px off its particle's position."""

    for name in series:
        _write_table(project, name, [(position + 0.4, _status(tag))
                                     for tag, (owner, position) in sorted(particles.items())
                                     if owner == name])


def test_each_particle_takes_its_own_picks_decision(mra_run: Path, tmp_path: Path) -> None:
    project = tmp_path / "project"
    particles = _particles(mra_run)
    _tables(project, particles, ("TS_A", "TS_B"))
    expected = Counter((channel, _status(tag)) for channel, tags in _classes(mra_run).items()
                       for tag in tags)

    data, notes = script.match(script.read_run(mra_run, None, None), project, LABEL, 1.0)

    assert Counter(zip(data["class"].tolist(), data["status"].tolist(), strict=True)) == expected
    assert notes == ["  TS_A: 9 picks in TS_A_full_pytom-match-pick_bin8-mftest_membrane_filter"
                     ".tsv; 7 of 7 particles matched (max offset 0.69 px)",
                     "  TS_B: 8 picks in TS_B_full_pytom-match-pick_bin8-mftest_membrane_filter"
                     ".tsv; 6 of 6 particles matched (max offset 0.69 px)"]


def test_a_series_without_a_table_is_named_with_its_particles(mra_run: Path,
                                                              tmp_path: Path) -> None:
    project = tmp_path / "project"
    particles = _particles(mra_run)
    _tables(project, particles, ("TS_A",))

    data, notes = script.match(script.read_run(mra_run, None, None), project, LABEL, 1.0)

    assert len(data["class"]) == 7
    assert notes[-1] == f"  no filter table under {LABEL}: TS_B (6)"


def test_a_pick_further_than_the_limit_is_not_matched(mra_run: Path, tmp_path: Path) -> None:
    project = tmp_path / "project"
    particles = _particles(mra_run)
    _tables(project, particles, ("TS_A", "TS_B"))

    # Each pick is 0.4 px off on every axis: 0.69 px away.
    with pytest.raises(SystemExit) as caught:
        script.match(script.read_run(mra_run, None, None), project, LABEL, 0.5)

    message = str(caught.value)
    assert "TS_A: 9 picks in" in message and "0 of 7 particles matched, 7 not within 0.5 px" \
        in message
    assert message.endswith("no particle was matched to a filter table")


def test_the_report_counts_by_class(mra_run: Path, tmp_path: Path,
                                    capsys: pytest.CaptureFixture[str]) -> None:
    project = tmp_path / "project"
    particles = _particles(mra_run)
    _tables(project, particles, ("TS_A", "TS_B"))
    classes = _classes(mra_run)

    script.report(script.read_run(mra_run, None, None), project, LABEL, 1.0, 60.0)

    lines = capsys.readouterr().out.splitlines()
    row: dict[str, list[str]] = {}
    for line in lines:
        if len(line) > 32:
            row.setdefault(line[:32].strip(), line[32:].split())
    channels = sorted(classes)
    assert row[""] == [*(token for channel in channels for token in ("class", str(channel))),
                       "all"]
    for status in STATUSES:
        counts = [sum(_status(tag) == status for tag in classes[channel])
                  for channel in channels]
        assert row[status] == [str(count) for count in [*counts, sum(counts)]]
    # Kept picks are written 40 A from the membrane, the others 150 A or 30 A.
    near = [sum(_status(tag) != script.DROPPED for tag in classes[channel])
            / len(classes[channel]) for channel in channels]
    assert row["within 60 A of the membrane"][:-1] == [f"{share:.0%}" for share in near]


def _first_six(tag: int) -> str:
    return "TS_A" if tag <= 6 else "TS_B"


def _dynamo_project(tmp_path: Path, *, positions_in_manifest: bool,
                    series_of: Callable[[int], str] = _first_six) -> tuple[Path, dict]:
    """The synthetic Dynamo project in its export folder, its manifest naming each tag's
    series and pick (or, without, its starting tables holding the pick + 0.5), tag 12 a
    decoy."""

    folder = make_project(tmp_path)
    picks = {tag: np.array([20.0 * tag, 10.0 + tag, 30.0]) for tag in TAGS}
    particles = []
    for tag in TAGS:
        record = {"score": 0.1}
        if positions_in_manifest:
            record |= dict(zip(("x_px", "y_px", "z_px"), picks[tag].tolist(), strict=True))
        particles.append({"tag": tag, "run": series_of(tag),
                          "native_record": record, "decoy": tag == 12})
    (folder.parent / "export_manifest.json").write_text(json.dumps({"particles": particles}))
    if not positions_in_manifest:
        starting = folder / "results" / "ite_0001" / "starting_values"
        for path in starting.glob("starting_table_ref_*_ite_0001.tbl"):
            channel = int(path.stem.split("_")[3])
            rows = []
            for tag in TAGS:
                values = [0.0] * 35
                values[0], values[1], values[2] = tag, 1, 1
                values[19], values[33] = (1 if tag <= 6 else 2), channel
                values[23:26] = (picks[tag] + 0.5).tolist()
                rows.append(values)
            write_table(path, rows)
    return folder, picks


@pytest.mark.parametrize("positions_in_manifest", [True, False])
def test_a_dynamo_project_reads_its_export(tmp_path: Path, positions_in_manifest: bool) -> None:
    folder, picks = _dynamo_project(tmp_path, positions_in_manifest=positions_in_manifest)
    project = tmp_path / "project"
    for name, tags in (("TS_A", range(1, 7)), ("TS_B", range(7, 13))):
        _write_table(project, name, [(picks[tag], _status(tag)) for tag in tags])

    particles = script.read_run(folder, None, None)
    data, notes = script.match(particles, project, LABEL, 1.0)

    assert particles.decoys == 1 and 12 not in particles.tags
    expected = Counter((SECOND[tag], _status(tag)) for tag in TAGS if tag != 12)
    assert Counter(zip(data["class"].tolist(), data["status"].tolist(), strict=True)) == expected
    assert "5 of 5 particles matched (max offset 0.00 px)" in notes[1]


def test_a_dynamo_project_without_its_manifest_is_refused(tmp_path: Path) -> None:
    folder = make_project(tmp_path)

    with pytest.raises(SystemExit, match="--export"):
        script.read_run(folder, None, None)


def _towards(axis: np.ndarray) -> np.ndarray:
    """Dynamo angles turning the reference's z axis onto `axis`."""

    z = np.array([0.0, 0.0, 1.0])
    axis = axis / np.linalg.norm(axis)
    turn = np.cross(z, axis)
    if np.linalg.norm(turn) < 1e-9:
        matrix = np.eye(3)
    else:
        unit = turn / np.linalg.norm(turn)
        angle = np.arccos(np.clip(z @ axis, -1, 1))
        k = np.array([[0, -unit[2], unit[1]], [unit[2], 0, -unit[0]], [-unit[1], unit[0], 0]])
        matrix = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    return native_to_dynamo(matrix, np.zeros(3), 16)[0]


# Along the beam (a top view, never measured); across it along x (measured by any range
# through 0); and 35 deg from the beam towards -x, which a series over -60..50 deg did
# not measure and one over -50..60 deg did: the range's sign matters there.
BEAM, ACROSS = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
ASIDE = np.array([np.sin(np.radians(-35)), 0.0, np.cos(np.radians(-35))])
STARTING = {**{tag: BEAM for tag in range(1, 7)}, 7: ACROSS, 8: ACROSS, 9: ACROSS,
            10: ASIDE, 11: ASIDE, 12: ACROSS}
REFINED = {**STARTING, 3: ACROSS, 9: BEAM}
# Each channel's table holds every particle aligned to its own reference: a class's
# members are read from their own channel, never from this other one's.
ELSEWHERE = np.array([0.0, 1.0, 0.0])


def _alternate(tag: int) -> str:
    """Odd tags in one series, even in the other: the particles matched series by series
    then come in another order than the run's."""

    return "TS_A" if tag % 2 else "TS_B"


def _oriented_project(tmp_path: Path, manifest_ranges: dict | None = None) -> tuple[Path, dict]:
    """The synthetic Dynamo project with STARTING axes at the picks, REFINED ones in the
    second iteration's tables, and the series tilted over -60..50 deg (ytilt -50..60)."""

    folder, picks = _dynamo_project(tmp_path, positions_in_manifest=True,
                                    series_of=_alternate)
    if manifest_ranges is not None:
        manifest = json.loads((folder.parent / "export_manifest.json").read_text())
        manifest["wedge"] = {"ranges": manifest_ranges}
        (folder.parent / "export_manifest.json").write_text(json.dumps(manifest))

    def oriented(values: list[float], axis: np.ndarray) -> list[float]:
        values[6:9] = _towards(axis).tolist()
        values[13], values[14] = -50.0, 60.0
        return values

    starting = folder / "results" / "ite_0001" / "starting_values"
    for path in starting.glob("starting_table_ref_*_ite_0001.tbl"):
        channel = int(path.stem.split("_")[3])
        write_table(path, [oriented(row(tag, channel), STARTING[tag]) for tag in TAGS])
    averages = folder / "results" / "ite_0002" / "averages"
    for channel in (1, 2):
        write_table(averages / f"refined_table_ref_{channel:03d}_ite_0002.tbl",
                    [oriented(row(tag, SECOND[tag], averaged=int(SECOND[tag] == channel),
                                  cc=0.1 * channel + 0.01 * tag),
                              REFINED[tag] if SECOND[tag] == channel else ELSEWHERE)
                     for tag in TAGS])
    project = tmp_path / "project"
    for name in ("TS_A", "TS_B"):
        _write_table(project, name, [(picks[tag], _status(tag)) for tag in TAGS
                                     if _alternate(tag) == name])
    return folder, project


def test_each_decision_says_how_its_particles_faced_the_beam(tmp_path: Path) -> None:
    folder, project = _oriented_project(tmp_path)
    particles = script.read_run(folder, None, None)
    data, _ = script.match(particles, project, LABEL, 1.0)

    rows = script.orientation_rows(particles, data)

    np.testing.assert_allclose(particles.tilt_ranges, [[-60.0, 50.0]] * 11)
    keys = ("particles", "measured_pick", "measured_refined", "near_beam_pick",
            "near_beam_refined", "turn_deg")
    expected = {
        (1, script.KEPT): (2, 0.0, 0.5, 1.0, 0.5, 45.0),        # tags 3, 6; 3 turned across
        (1, script.DROPPED): (2, 0.0, 0.0, 1.0, 1.0, 0.0),      # tags 1, 4
        (1, script.NO_NORMAL): (2, 0.0, 0.0, 1.0, 1.0, 0.0),    # tags 2, 5
        (2, script.KEPT): (1, 1.0, 0.0, 0.0, 1.0, 90.0),        # tag 9, turned to the beam
        (2, script.DROPPED): (2, 0.5, 0.5, 0.0, 0.0, 0.0),      # tags 7 across, 10 aside
        (2, script.NO_NORMAL): (2, 0.5, 0.5, 0.0, 0.0, 0.0),    # tags 8 across, 11 aside
        (0, script.KEPT): (3, 1 / 3, 1 / 3, 2 / 3, 2 / 3, 90.0),
        (0, script.DROPPED): (4, 0.25, 0.25, 0.5, 0.5, 0.0),
        (0, script.NO_NORMAL): (4, 0.25, 0.25, 0.5, 0.5, 0.0),
    }
    assert set(rows) == set(expected)
    for key, values in expected.items():
        np.testing.assert_allclose([rows[key][name] for name in keys], values, atol=1e-6,
                                   err_msg=str(key))


def test_a_manifest_range_unlike_the_tables_is_reported(tmp_path: Path) -> None:
    folder, _ = _oriented_project(tmp_path, manifest_ranges={"TS_A": [-50.0, 60.0],
                                                              "TS_B": [-60.0, 50.0]})

    particles = script.read_run(folder, None, None)

    assert particles.problems == ["TS_A: the table's tilt range (-60.0, 50.0) is not the "
                                  "export manifest's (-50.0, 60.0)"]


def test_a_run_record_gives_the_setup_and_last_iteration_poses(mra_run: Path) -> None:
    from class_orientations import axis_of

    setup, _ = read_particle_table(node_folder(mra_run, 0) / PARTICLES)
    last, _ = read_particle_table(node_folder(mra_run, 2) / PARTICLES)
    angles = ("tdrot_deg", "tilt_deg", "narot_deg")
    refined = {int(tag): np.array([last[name][i] for name in angles])
               for i, tag in enumerate(last["particle_id"]) if last["assigned"][i]}

    particles = script.read_run(mra_run, None, None)

    for i, tag in enumerate(particles.tags):
        row = int(np.flatnonzero(setup["particle_id"] == tag)[0])
        np.testing.assert_allclose(particles.starting_axes[i],
                                   axis_of(np.array([setup[name][row] for name in angles]), 2))
        np.testing.assert_allclose(particles.refined_axes[i], axis_of(refined[int(tag)], 2))
        np.testing.assert_allclose(particles.tilt_ranges[i], [-setup["tilt_max_deg"][row],
                                                              -setup["tilt_min_deg"][row]])
    assert not np.allclose(particles.starting_axes, particles.refined_axes)
