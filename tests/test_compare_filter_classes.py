"""scripts/compare_filter_classes.py: the filter's decision on each particle's pick, by class."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
import compare_filter_classes as script  # noqa: E402
from test_class_visualization import SETUP, _classes, _project  # noqa: E402
from test_classification_report import SECOND, TAGS, make_project, write_table  # noqa: E402
from test_mra_from_registry import QUIET, SERIES, _short  # noqa: E402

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
    for row, (position, status) in enumerate([*extra, *reversed(picks)]):
        kept, angle, distance = WRITTEN[status]
        x, y, z = position
        lines.append(f"{row}\t{x:.2f}\t{y:.2f}\t{z:.2f}\t{0.2 - 0.001 * row:.6f}\t"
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
    row = {line[:32].strip(): line[32:].split() for line in lines if len(line) > 32}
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


def _dynamo_project(tmp_path: Path, *, positions_in_manifest: bool) -> tuple[Path, dict]:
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
        particles.append({"tag": tag, "run": "TS_A" if tag <= 6 else "TS_B",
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
