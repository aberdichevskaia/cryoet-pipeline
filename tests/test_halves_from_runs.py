"""Consensus halves from runs of a registry (docs/halves_from_runs.md): the split as a
run of its own, the halves refined from it, `maps` knowing them by it."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import mrcfile
import numpy as np
import pytest
import torch

pytest.importorskip("pyarrow")
pytest.importorskip("matplotlib")

from test_mra_from_registry import QUIET, ROOT, SERIES, SETUP, _project, _short  # noqa: E402

from cryoet_pipeline.filters import low_pass_filter_volume  # noqa: E402
from cryoet_pipeline.mra_runs import Refused, run_plan  # noqa: E402
from cryoet_pipeline.mra_setup import (  # noqa: E402
    ANGLES,
    SHIFTS,
    TAG,
    class_selection,
    plan_from_registry,
    plan_from_split,
)
from cryoet_pipeline.mra_stop import EarlyStop  # noqa: E402
from cryoet_pipeline.particle_sources import registry_particles  # noqa: E402
from cryoet_pipeline.particle_tables import read_particle_table  # noqa: E402
from cryoet_pipeline.reports.classification_reader import read_classification  # noqa: E402
from cryoet_pipeline.reports.dynamo_project import average_at_poses, read_map  # noqa: E402
from cryoet_pipeline.runs import completed  # noqa: E402
from cryoet_pipeline.symmetry_expansion import (  # noqa: E402
    SymmetryExpansion,
    symmetrized,
    tag_stride,
)

SCRIPT = ROOT / "scripts" / "consensus_halves.py"
SCHEDULE = {"mask_radius": 3, "mask_edge": 2, "schedule": "coarse_to_fine",
            "first_lowpass": 30.0, "last_lowpass": 22.0}
POSE = ("shift_x_px", "shift_y_px", "shift_z_px", "tdrot_deg", "tilt_deg", "narot_deg")


def _halves_script(*arguments: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, arguments)],
                          capture_output=True, text=True, check=False)


@dataclass(frozen=True)
class Split:
    project: Path
    run: Path
    channel: int
    split: Path
    halves: tuple[Path, Path]


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Split:
    """A run of the registry split against itself, and both halves refined one iteration."""
    project = _project(tmp_path_factory.mktemp("halves"))
    run = project / "mra" / "mra_a"
    run_plan(_short(plan_from_registry(project, "bin8", SERIES, **SETUP, **QUIET)), run, **QUIET)
    last = read_classification(run, compute_initial_average=False).iterations[-1]
    channel = max(last.classes, key=lambda one: len(last.classes[one].members))
    split = project / "mra" / "split_a"
    result = _halves_script("split", f"{run}:{channel}", "--agree", f"{run}:{channel}",
                            "--start-lowpass", 40, "--out", split)
    assert result.returncode == 0, result.stdout + result.stderr
    halves = []
    for half in (1, 2):
        plan = _short(plan_from_split(split, half, **SCHEDULE, **QUIET), 1)
        halves.append(project / "mra" / f"split_a-half{half}")
        run_plan(plan, halves[-1], **QUIET)
    return Split(project, run, channel, split, (halves[0], halves[1]))


def test_two_runs_of_a_registry_are_split_into_a_run_of_their_own(made: Split) -> None:
    record = completed(made.split)
    assert record is not None and record.step == "consensus-split"
    assert [item.slot for item in record.inputs] == ["poses", "agree"]
    iteration = completed(made.run / "ite_0002")
    assert iteration is not None
    assert {item.fingerprint for item in record.inputs} == {iteration.fingerprint}
    assert [selection.name for selection in record.selections] == ["half 1", "half 2"]
    # Where the project is stays out of the fingerprint: the runs' plans name it.
    assert record.content_params["particles"] == {"label": "bin8", "series": SERIES,
                                                  "decoy_label": None}
    columns, _ = read_particle_table(made.split / "halves.parquet")
    run = read_classification(made.run, compute_initial_average=False)
    members = run.iterations[-1].classes[made.channel].members
    assert columns["particle_id"].tolist() == members.tolist()
    # Neighbours within half the box go to one half: recorded, so it is fingerprinted.
    assert record.content_params["neighbour_distance_px"] == run.box_px / 2
    assert set(columns["half"].tolist()) == {1, 2}
    # Each particle starts from its refined pose in the run.
    assert run.poses is not None
    refined = run.poses((2, made.channel))
    rows = {int(tag): row for row, tag in enumerate(refined.tags)}
    for at, tag in enumerate(columns["particle_id"]):
        row = rows[int(tag)]
        assert [columns[name][at] for name in ("tdrot_deg", "tilt_deg", "narot_deg")] == \
            refined.angles[row].tolist()
        assert [columns[name][at] for name in ("shift_x_px", "shift_y_px", "shift_z_px")] == \
            refined.shifts[row].tolist()
    assert (made.split / "start_reference.mrc").is_file()


def test_a_half_is_set_up_from_its_split(made: Split) -> None:
    split = completed(made.split)
    assert split is not None
    columns, _ = read_particle_table(made.split / "halves.parquet")
    fingerprints = set()
    for half, folder in enumerate(made.halves, 1):
        setup = completed(folder / "setup")
        assert setup is not None and setup.selection == f"half {half}"
        named = {item.slot: item for item in setup.inputs}
        assert named["selection"].fingerprint == split.fingerprint
        assert named["selection"].path == str(made.split)
        fingerprints.add(setup.fingerprint)
        table, _ = read_particle_table(folder / "setup" / "particles.parquet")
        chosen = columns["half"] == half
        assert table["particle_id"].tolist() == columns["particle_id"][chosen].tolist()
        np.testing.assert_array_equal(table["tdrot_deg"], columns["tdrot_deg"][chosen])
        np.testing.assert_array_equal(table["shift_z_px"], columns["shift_z_px"][chosen])
        # The tags are the first run's, each the same stack and index.
        ours = read_classification(folder, compute_initial_average=False).identity
        theirs = read_classification(made.run, compute_initial_average=False).identity
        assert ours == {tag: theirs[tag] for tag in ours}
    assert len(fingerprints) == 2
    with pytest.raises(ValueError, match="leave out seeds"):
        plan_from_split(made.split, 1, seeds=["noise", "noise"], **QUIET)
    with pytest.raises(ValueError, match="not a split"):
        plan_from_split(made.run, 1, **QUIET)


def test_maps_knows_the_halves_by_their_split(made: Split, tmp_path: Path) -> None:
    out = tmp_path / "consensus"
    result = _halves_script("maps", made.halves[1], made.halves[0], "--out", out)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "iteration 1 of both halves" in result.stdout
    assert "the halves started from the poses the first run refined" in result.stdout
    for half, folder in enumerate(made.halves, 1):
        written = mrcfile.read(tmp_path / f"consensus_half{half}.mrc")
        np.testing.assert_array_equal(written, mrcfile.read(folder / "ite_0001" / "average_1.mrc"))
    assert "--randomize-beyond-angstrom 40" in result.stdout
    same = _halves_script("maps", made.halves[0], made.halves[0], "--out", tmp_path / "same")
    assert same.returncode != 0 and "not the two halves of one split" in same.stderr


def test_a_split_from_the_picks_starts_the_halves_where_picking_put_them(
        made: Split, tmp_path: Path) -> None:
    picked = made.project / "mra" / "split_picked"
    result = _halves_script("split", f"{made.run}:{made.channel}", "--agree",
                            f"{made.run}:{made.channel}", "--start-lowpass", 40,
                            "--start-poses", "picked", "--workers", 2, "--out", picked)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "starting poses: the poses mra_a started the particles from" in result.stdout
    record, refined_split = completed(picked), completed(made.split)
    assert record is not None and refined_split is not None
    # Named only when asked for, so a split made before keeps its fingerprint.
    assert "start_poses" not in refined_split.content_params
    assert record.content_params == {**refined_split.content_params, "start_poses": "picked"}
    assert record.fingerprint != refined_split.fingerprint
    columns, _ = read_particle_table(picked / "halves.parquet")
    refined, _ = read_particle_table(made.split / "halves.parquet")
    # The same particles in the same halves: only where they start differs.
    tags = columns["particle_id"].astype(int)
    assert tags.tolist() == refined["particle_id"].tolist()
    assert columns["half"].tolist() == refined["half"].tolist()

    # Each starts at its pick's pose, read here from the registry, not from the run.
    particles = registry_particles(made.project, "bin8", SERIES, **QUIET)
    rows = {int(tag): row for row, tag in enumerate(particles.tags)}
    index = [rows[int(tag)] for tag in tags]
    picks = np.column_stack([particles.shifts[index], particles.angles[index]])
    np.testing.assert_array_equal(np.column_stack([columns[name] for name in POSE]), picks)
    assert not np.array_equal(np.column_stack([refined[name] for name in POSE]), picks)

    # One start: their average at those poses under the run's mask, low-passed.
    average = average_at_poses((particles.volume(int(tag)) for tag in tags),
                               particles.angles[index], particles.shifts[index],
                               [particles.tilt_ranges[row] for row in index],
                               mrcfile.read(made.run / "setup" / "mask.mrc"))
    expected = low_pass_filter_volume(torch.from_numpy(average), cutoff_angstrom=40,
                                      pixel_spacing_angstrom=particles.pixel_size).numpy()
    np.testing.assert_array_equal(mrcfile.read(picked / "start_reference.mrc"), expected)

    # Each half is set up with its particles there, and once refined, `maps` says where
    # they started and takes no half of each split for a pair.
    folders = []
    for half in (1, 2):
        plan = plan_from_split(picked, half, **SCHEDULE, **QUIET)
        chosen = columns["half"] == half
        assert plan.table[:, TAG].astype(int).tolist() == tags[chosen].tolist()
        np.testing.assert_array_equal(
            np.column_stack([plan.table[:, SHIFTS], plan.table[:, ANGLES]]), picks[chosen])
        folders.append(made.project / "mra" / f"split_picked-half{half}")
        run_plan(_short(plan, 1), folders[-1], **QUIET)
    maps = _halves_script("maps", *folders, "--out", tmp_path / "picked")
    assert maps.returncode == 0, maps.stdout + maps.stderr
    assert "the halves started from their picks' poses" in maps.stdout
    assert json.loads((tmp_path / "picked_fsc.json").read_text())["start_poses"] == "picked"
    mixed = _halves_script("maps", folders[0], made.halves[1], "--out", tmp_path / "mixed")
    assert mixed.returncode != 0 and "not the two halves of one split" in mixed.stderr


def test_a_split_of_runs_that_read_other_particles_is_refused(made: Split) -> None:
    other = made.project / "mra" / "mra_reversed"
    run_plan(_short(plan_from_registry(made.project, "bin8", SERIES[::-1], **SETUP, **QUIET), 1),
             other, **QUIET)
    refused = _halves_script("split", f"{made.run}:{made.channel}", "--agree", f"{other}:1",
                             "--start-lowpass", 40, "--out", made.project / "mra" / "split_b")
    assert refused.returncode != 0 and "read different particles" in refused.stderr
    elsewhere = _halves_script("split", f"{made.run}:{made.channel}", "--agree",
                               f"{made.run}:{made.channel}", "--start-lowpass", 40,
                               "--out", made.project / "split_c")
    assert elsewhere.returncode != 0 and "lives in" in elsewhere.stderr
    missing = _halves_script("split", f"{made.project / 'mra' / 'mra_none'}:1", "--agree",
                             f"{made.run}:{made.channel}", "--start-lowpass", 40,
                             "--out", made.project / "mra" / "split_e")
    assert missing.returncode != 0
    assert missing.stderr.strip() == f"{made.project / 'mra' / 'mra_none'}: no such run"
    again = _halves_script("split", f"{made.halves[0]}:1", "--agree", f"{made.halves[1]}:1",
                           "--start-lowpass", 40, "--out", made.project / "mra" / "split_d")
    assert again.returncode != 0 and "is not split again" in again.stderr
    idle = _halves_script("split", f"{made.run}:{made.channel}", "--agree",
                          f"{made.run}:{made.channel}", "--start-lowpass", 40, "--start-poses",
                          "picked", "--workers", 0, "--out", made.project / "mra" / "split_f")
    assert idle.returncode != 0 and "--workers 0: give at least 1" in idle.stderr
    assert not (made.project / "mra" / "split_f").exists()
    # A half run carried on under another split is refused, as any other plan is.
    with pytest.raises(Refused):
        run_plan(_short(plan_from_split(made.split, 2, **SCHEDULE, **QUIET), 1), made.halves[0],
                 **QUIET)
    # Early stop could stop the two halves at different iterations: refused before a file.
    early = made.project / "mra" / "split_a-half1-early"
    with pytest.raises(Refused, match="not for a consensus half"):
        run_plan(plan_from_split(made.split, 1, **SCHEDULE, **QUIET), early,
                 early_stop=EarlyStop(), **QUIET)
    assert not early.exists()


def test_the_job_script_refines_a_half(made: Split) -> None:
    arguments = [sys.executable, str(ROOT / "scripts/mra_port_run.py"), "--split", str(made.split),
                 "--half", "2", "--name", "half_job", "--mask-radius", "3", "--schedule",
                 "coarse_to_fine", "--first-lowpass", "30", "--last-lowpass", "22",
                 "--iterations", "1", "--device", "numpy"]
    result = subprocess.run(arguments, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    setup = completed(made.project / "mra" / "half_job" / "setup")
    assert setup is not None and setup.selection == "half 2"
    seeded = subprocess.run([*arguments[:-2], "--seeds", "map", "--device", "numpy"],
                            capture_output=True, text=True, check=False)
    assert seeded.returncode == 2 and "leave out --seeds" in seeded.stderr


def test_a_half_is_refined_symmetry_expanded(made: Split, tmp_path: Path) -> None:
    """docs/symmetry_expansion.md: a half read four times, each copy its own tag on the
    same stack and index, turned by narot; the start symmetrised; kept apart from the
    plain half by its record, and refused where the copies cannot be read."""
    expansion = SymmetryExpansion(4)
    plan = plan_from_split(made.split, 1, symmetry_expansion=expansion, **SCHEDULE, **QUIET)
    columns, _ = read_particle_table(made.split / "halves.parquet")
    chosen = columns["half"] == 1
    tags = columns["particle_id"][chosen].astype(int)
    stride = tag_stride(tags)
    table_tags = plan.table[:, TAG].astype(int)
    assert table_tags.tolist() == sorted((tags[None, :] + stride * np.arange(4)[:, None])
                                         .ravel().tolist())
    rows = {int(tag): row for row, tag in enumerate(table_tags)}
    for tag, narot, tdrot in zip(tags, columns["narot_deg"][chosen],
                                 columns["tdrot_deg"][chosen], strict=True):
        for k in range(4):
            angles = plan.table[rows[tag + k * stride], ANGLES]
            assert (angles[2] - narot - 90 * k + 180) % 360 - 180 == pytest.approx(0, abs=1e-9)
            assert angles[0] == tdrot
            np.testing.assert_array_equal(plan.table[rows[tag + k * stride], SHIFTS],
                                          plan.table[rows[tag], SHIFTS])
        np.testing.assert_array_equal(plan.particles.load(tag + 3 * stride),
                                      plan.particles.load(tag))
    start = read_map(made.split / "start_reference.mrc")
    np.testing.assert_allclose(plan.references[1],
                               symmetrized(start, expansion).astype(np.float32), atol=1e-6)
    assert plan.setup["variables"]["symmetry_expansion"] == {"order": 4,
                                                             "axis_offset_px": [0.0, 0.0]}
    assert plan.setup["derived"]["particles_before_expansion"] == len(tags)

    run = made.project / "mra" / "split_a-half1-c4x"
    run_plan(_short(plan, 1), run, **QUIET)
    setup, plain = completed(run / "setup"), completed(made.halves[0] / "setup")
    assert setup is not None and plain is not None
    assert setup.fingerprint != plain.fingerprint
    assert setup.selection == "half 1"
    identity = read_classification(run, compute_initial_average=False).identity
    assert len(identity) == 4 * len(tags)
    assert all(identity[tag] == identity[tag % stride] for tag in identity)

    mixed = _halves_script("maps", run, made.halves[1], "--out", tmp_path / "mixed")
    assert mixed.returncode != 0 and "different symmetry expansions" in mixed.stderr
    with pytest.raises(ValueError, match="copies of a symmetry expansion"):
        class_selection(run, [1])
    copies = subprocess.run([sys.executable, str(ROOT / "scripts" / "symmetry_copies.py"),
                             str(run)], capture_output=True, text=True, check=False)
    assert copies.returncode == 0, copies.stderr
    assert f"setup        {len(tags):,} particles: {3 * len(tags):,} of {3 * len(tags):,} " \
        "copies kept their turns" in copies.stdout
    assert "iteration 1" in copies.stdout

    with pytest.raises(ValueError, match="global round"):
        plan_from_split(made.split, 1, symmetry_expansion=expansion, global_rounds=1,
                        **SCHEDULE, **QUIET)
    with pytest.raises(ValueError, match="neighbour's turn"):
        plan_from_split(made.split, 1, symmetry_expansion=expansion, cone_steps=[40],
                        **SCHEDULE, **QUIET)
    job = subprocess.run(
        [sys.executable, str(ROOT / "scripts/mra_port_run.py"), "--split", str(made.split),
         "--half", "2", "--name", "half_job_c4x", "--mask-radius", "3", "--schedule",
         "coarse_to_fine", "--first-lowpass", "30", "--last-lowpass", "22",
         "--symmetry-expansion", "4", "--symmetry-axis-offset", "0.5", "-0.5",
         "--iterations", "1", "--device", "numpy"],
        capture_output=True, text=True, check=False)
    assert job.returncode == 0, job.stderr
    recorded = completed(made.project / "mra" / "half_job_c4x" / "setup")
    assert recorded is not None
    assert recorded.content_params["symmetry_expansion"] == {"order": 4,
                                                             "axis_offset_px": [0.5, -0.5]}
