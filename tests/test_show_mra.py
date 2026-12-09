"""scripts/show_mra.py says where an MRA run stands: which iterations are done, running,
left out or to come, what the finished ones gave, the checks per round, and an estimate
of the rest from the run's own search rate. It writes nothing."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_mra_setup import _export, _plan

from cryoet_pipeline.backends.dynamo_search import (
    SearchSettings,
    _rotation_between_deg,
    euler_matrix,
    refine_particle,
)
from cryoet_pipeline.mra_runs import node_folder, run_path, run_plan
from cryoet_pipeline.mra_stop import EarlyStop, shells_of
from cryoet_pipeline.reports.classification import class_changes
from cryoet_pipeline.reports.classification_reader import read_mra_run
from cryoet_pipeline.runs import RunRecord, completed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import show_mra  # noqa: E402

QUIET = {"log": lambda _: None}
SCRIPT = ROOT / "scripts" / "show_mra.py"
START = datetime(2026, 12, 8, 10, 0).astimezone()


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """The default schedule (five rounds of one iteration, refine 2), in which a class is
    dropped and a particle changes class; and two rounds of three iterations with early
    stop, which leaves the last two out."""
    export = _export(tmp_path_factory.mktemp("status"))
    default, stopped = export / "c2f", export / "stopped"
    run_plan(_plan(export), default, **QUIET)
    run_plan(_plan(export, rounds=2, iterations=[3, 3], refine_levels=0), stopped,
             early_stop=EarlyStop(), **QUIET)
    return default, stopped


def _files(folder: Path) -> dict[str, int]:
    return {str(path.relative_to(folder)): path.stat().st_mtime_ns
            for path in sorted(folder.rglob("*")) if path.is_file()}


def test_the_orientations_counted_are_those_the_search_tries() -> None:
    # Against the search's own trace, pass by pass.
    rng = np.random.default_rng(3)
    particle = rng.standard_normal((16, 16, 16))
    mask = np.zeros((16, 16, 16))
    mask[4:12, 4:12, 4:12] = 1
    for cone, step, refine in ((30.0, 10.0, 2), (20.0, 7.5, 1), (0.0, 5.0, 0)):
        settings = SearchSettings(cone_aperture=cone, cone_sampling=step, inplane_range=cone,
                                  inplane_sampling=step, refine=refine, low=6.0)
        found = refine_particle(particle, particle, mask, (10.0, 40.0, 70.0), (0, 0, 0),
                                (-60.0, 60.0), settings)
        search = asdict(settings)
        assert show_mra.candidates(search) == sum(level["candidate_count"]
                                                  for level in found.levels)
        assert show_mra.finest_deg(search) == pytest.approx(found.levels[-1]["cone_sampling"])
    # A global round at 9 deg with refine 2 tries 21,561 a search, as measured on max.
    assert show_mra.candidates({"cone_aperture": 360, "cone_sampling": 9.0,
                                "inplane_range": 360, "inplane_sampling": 9.0, "refine": 2,
                                "refine_factor": 2.0}) == 21_561


def test_the_turn_between_poses_is_the_searchs_rotation() -> None:
    rng = np.random.default_rng(1)
    first, second = rng.uniform(-180, 180, (40, 3)), rng.uniform(-180, 180, (40, 3))
    expected = [_rotation_between_deg(euler_matrix(a), euler_matrix(b))
                for a, b in zip(first, second, strict=True)]
    np.testing.assert_allclose(show_mra.turn_deg(first, second), expected, atol=1e-9)


@pytest.mark.parametrize(("text", "seconds"), [
    ("30", 1800), ("48:12", 2892), ("18:48:12", 67692), ("1-02:03:04", 93784),
    ("2-00:00:00", 172800), ("1-12", 129600), ("UNLIMITED", None), ("INVALID", None), ("", None),
])
def test_slurm_times_are_read_in_all_their_forms(text: str, seconds: float | None) -> None:
    assert show_mra.slurm_seconds(text) == seconds


def test_a_finished_run_reads_as_its_records_say(runs: tuple[Path, Path]) -> None:
    default, _ = runs
    status = show_mra.read_status(default, slurm=False)
    assert status.state == "finished" and status.current is None
    assert status.done == [1, 2, 3, 4, 5] and not status.to_come and not status.left_out
    assert [one.passes for one in status.rounds] == [3] * 5
    # Changed class as the report counts it, from its own reader.
    report = read_mra_run(default, compute_initial_average=False)
    changes = class_changes(report.iterations)
    assert [one.result.changed for one in status.iterations if one.result] == changes
    assert any(changes[1:]), "no particle changed class; the comparison would prove little"
    for one, iteration in zip(status.iterations, report.iterations, strict=True):
        assert one.result is not None
        assert one.result.classes == {k: len(result.members)
                                      for k, result in iteration.classes.items()}
    # The classes each iteration searched are those the one before left alive.
    assert [one.channels for one in status.iterations] == [3] + [
        len(iteration.classes) for iteration in report.iterations[:-1]]
    dropped = [check.text for one in status.rounds for check in one.checks]
    assert any("dropped in iteration" in text for text in dropped)
    assert not status.checks


def test_a_run_early_stop_shortened_shows_what_it_left_out(runs: tuple[Path, Path]) -> None:
    _, stopped = runs
    path = run_path(stopped)
    assert path.left_out, "early stop ended no round of the test plan; change it"
    status = show_mra.read_status(stopped, slurm=False)
    assert status.left_out == list(path.left_out) and status.done == list(path.done)
    assert [one.state for one in status.iterations if one.number in path.left_out] == \
        ["left out"] * len(path.left_out)
    # The measure each iteration kept, as kept.
    for number in path.done:
        record = completed(node_folder(stopped, number))
        result = status.iterations[number - 1].result
        assert record is not None and result is not None
        assert {k: shells for k, (shells, _) in result.fsc.items()} == shells_of(record.metrics)
    texts = [check.text for one in status.rounds for check in one.checks]
    assert any("left out" in text and "V-15" in text for text in texts)
    lines = "\n".join(show_mra.render(status))
    assert "e/o FSC 0.5" in lines and "never a resolution" in lines


def _timed(run: Path, minutes: dict[int, tuple[float, float]], job: str = "777",
           devices: int = 2) -> datetime:
    """Each finished iteration's record given these (whole, searching) minutes, back to
    back from START, by `job` on `devices` cards; returns when the last ended."""
    clock = START
    for number, (whole, searching) in sorted(minutes.items()):
        path = node_folder(run, number) / "run.json"
        record = json.loads(path.read_text())
        record["started_at"] = clock.isoformat(timespec="seconds")
        clock += timedelta(minutes=whole)
        record["ended_at"] = clock.isoformat(timespec="seconds")
        record["metrics"]["search_seconds"] = searching * 60
        record["slurm_job_id"] = job
        record["execution_params"] = {"kernel": "torch", "devices": devices}
        path.write_text(json.dumps(record))
    return clock


def _cut(default: Path, tmp_path: Path, keep: int) -> Path:
    """A copy of the run as a job left it after iteration `keep`, on the next one."""
    run = tmp_path / "mra" / "cut"
    shutil.copytree(default, run)
    for number in range(keep + 1, 6):
        shutil.rmtree(node_folder(run, number))
    (run / f"{node_folder(run, keep + 1).name}.tmp-{uuid.uuid4()}").mkdir()
    (run.parent / "cut.lock").write_text(
        f"job 777 (ryr1-mra) on maxg14, pid 4242, since {START.isoformat(timespec='seconds')}\n")
    return run


def test_a_running_run_is_estimated_from_its_own_search_rate(
        runs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    default, _ = runs
    run = _cut(default, tmp_path, keep=3)
    # Iteration 5 searches at half the box: its rate is scaled by the voxels.
    plan = json.loads((run / "plan.json").read_text())
    plan["iterations"][4]["search"]["dim"] = 8
    (run / "plan.json").write_text(json.dumps(plan))
    status = show_mra.read_status(run, slurm=False)
    searched = [one.channels for one in status.iterations[:3]]
    work = [status.iterations[n].candidates * 12 * searched[n] for n in range(3)]
    rate = 0.5  # seconds an orientation, particle and class, on one card
    ended = _timed(run, {n + 1: (rate * work[n] / 2 / 60 + 0.5, rate * work[n] / 2 / 60)
                         for n in range(3)})
    now = ended + timedelta(minutes=1)
    monkeypatch.setattr(show_mra, "_slurm", lambda command: [
        ["RUNNING", "2:00:00", "0:00:05", "2:00:05", "maxg14"]] if command[0] == "squeue" else [])

    status = show_mra.read_status(run, now=now)
    assert status.state == "running" and status.current == 4 and status.to_come == [4, 5]
    four, five = status.iterations[3], status.iterations[4]
    assert four.state == "running" and four.minutes == pytest.approx(1.0)
    alive = four.channels
    assert alive == five.channels == len(completed(node_folder(run, 3)).selections)
    assert four.estimate_minutes == pytest.approx(rate * four.candidates * 12 * alive / 2 / 60
                                                  + 0.5)
    assert four.basis == "measured at this box" and five.basis == "scaled from 16 px"
    assert five.estimate_minutes == pytest.approx(
        rate * (8 / 16) ** 3 * five.candidates * 12 * alive / 2 / 60 + 0.5)
    assert status.remaining_minutes == pytest.approx(
        four.estimate_minutes - 1.0 + five.estimate_minutes)
    assert status.finish_at is not None and "rough" in (status.eta_basis or "")
    # The iteration the job is on: its estimate less the minute it has run.
    assert status.current_minutes == pytest.approx(four.estimate_minutes - 1.0)
    assert datetime.fromisoformat(status.current_finish_at or "") == (
        now + timedelta(minutes=status.current_minutes)).replace(second=0, microsecond=0)
    # Five seconds left of the job's limit: it will not see the run's end.
    [limit] = [check for check in status.checks if "time limit" in check.text]
    assert limit.level == "W" and "in iteration 4" in limit.text
    lines = "\n".join(show_mra.render(status))
    assert "running iteration 4 of 5 (round 4 of 5)" in lines
    assert "job 777 (ryr1-mra) RUNNING on maxg14" in lines
    left = show_mra._duration(status.current_minutes)
    assert f"  iteration 4: about {left} left, done near " in lines
    assert f"  whole MRA: about {show_mra._duration(status.remaining_minutes)} left" in lines
    assert "early stop" not in lines
    assert f"left: about {left} of iteration 4, about " in show_mra.overview_line(status)
    # With early stop on, the whole MRA's estimate says it does not foresee it.
    stopping = replace(status, early_stop={"criterion": "fsc", "patience": 1})
    assert "early stop, which is on, may leave some out" in "\n".join(
        show_mra.render(stopping))
    assert show_mra.overview_line(stopping).count("(early stop not counted)") == 1
    # Past its estimate, the iteration has nothing left to count.
    late = show_mra.read_status(run, now=now + timedelta(minutes=four.estimate_minutes))
    assert late.current_minutes == 0.0
    assert late.remaining_minutes == pytest.approx(five.estimate_minutes)
    assert "  iteration 4: past its estimate of about " in "\n".join(show_mra.render(late))


def test_a_job_that_ended_mid_iteration_leaves_the_run_stopped(
        runs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    default, _ = runs
    run = _cut(default, tmp_path, keep=2)
    _timed(run, {1: (10.0, 9.0), 2: (10.0, 9.0)})
    monkeypatch.setattr(show_mra, "_slurm", lambda command: [] if command[0] == "squeue" else [
        ["TIMEOUT", "1-00:00:12", "1-00:00:00", "2026-12-09T10:00:12", "maxg14"]])
    status = show_mra.read_status(run)
    assert status.state == "stopped" and status.current == 3
    assert status.iterations[2].state == "attempt left" and status.finish_at is None
    # The half-done attempt is not kept: iteration 3 counts from its start, with no time
    # to end near until a job is on it.
    three = status.iterations[2]
    assert status.current_minutes == pytest.approx(three.estimate_minutes)
    assert status.current_finish_at is None
    lines = "\n".join(show_mra.render(status))
    assert (f"  iteration 3: about {show_mra._duration(three.estimate_minutes)}, from its "
            "start, once a job is on it") in lines
    assert "  whole MRA: about " in lines and "of computing, once a job is on it" in lines
    [stopped] = [check for check in status.checks if check.level == "W"]
    assert "job 777 ended TIMEOUT while iteration 3 was half done" in stopped.text
    assert "carries on with iteration 3" in stopped.text
    # No Slurm to ask: whether a job is on it is not known, and said so.
    unknown = show_mra.read_status(run, slurm=False)
    assert unknown.state == "not known" and unknown.iterations[2].state == "begun"
    assert any("Slurm was not asked" in check.text for check in unknown.checks)


def test_a_failed_attempt_gives_its_error(runs: tuple[Path, Path], tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    default, _ = runs
    run = _cut(default, tmp_path, keep=2)
    shutil.rmtree(next(run.glob("ite_0003.tmp-*")))
    failed = run / "attempts" / str(uuid.uuid4())
    failed.mkdir(parents=True)
    record = RunRecord(id=failed.name, step="mra-iteration", step_version=1,
                       backend="dynamo-port", backend_version=1,
                       content_params={"iteration": 3}, fingerprint="x", status="failed",
                       started_at="2026-12-08T11:00:00+01:00", ended_at="2026-12-08T11:05:00+01:00",
                       slurm_job_id="778", host="maxg15",
                       error="OutOfMemoryError: CUDA out of memory")
    (failed / "run.json").write_text(record.model_dump_json())
    monkeypatch.setattr(show_mra, "_slurm", lambda command: [] if command[0] == "squeue" else [
        ["FAILED", "0:05:00", "1-00:00:00", "2026-12-08T11:05:00", "maxg15"]])
    status = show_mra.read_status(run)
    assert status.state == "stopped"
    texts = [check.text for check in status.checks if check.level == "W"]
    assert any(text.startswith("iteration 3: an attempt failed") and "CUDA out of memory" in text
               for text in texts)


def test_classes_still_changing_at_the_end_are_flagged() -> None:
    iterations = {number: show_mra.Iteration(number=number, round=1, state="done", search="",
                                             candidates=1, dim=16) for number in (1, 2)}
    last = show_mra.Result(classes={1: 60, 2: 40}, dropped=[], changed=11, cc=0.1,
                           rotation_deg=None, shift_px=None)
    iterations[2].result = last
    plan = {"iterations": [{"search": {"low": 4, "cone_aperture": 10, "cone_sampling": 5,
                                       "refine": 0}}] * 2}
    path = SimpleNamespace(stops=(), done=(1, 2), last=2, finished=True)
    [round_] = show_mra._rounds([range(1, 3)], plan, iterations, 16, 10.0, path)
    [check] = round_.checks
    assert check.level == "W" and "11 particles (11%) changed class in iteration 2" in check.text
    last.changed = 10  # 10 %, not over it
    assert not show_mra._rounds([range(1, 3)], plan, iterations, 16, 10.0, path)[0].checks
    # A run still going on is not judged by an iteration that is not its last.
    last.changed = 50
    path.finished = False
    assert not show_mra._rounds([range(1, 3)], plan, iterations, 16, 10.0, path)[0].checks


def test_the_script_reads_a_run_a_folder_of_runs_and_a_lane(
        runs: tuple[Path, Path], tmp_path: Path) -> None:
    default, stopped = runs
    before = {**_files(default), **_files(stopped)}
    shown = subprocess.run([sys.executable, str(SCRIPT), str(stopped), "--no-slurm"],
                           capture_output=True, text=True, check=False)
    assert shown.returncode == 0, shown.stderr
    assert "finished, 4 of 6 iterations, 2 left out by early stop" in shown.stdout
    as_json = subprocess.run([sys.executable, str(SCRIPT), str(default), "--json", "--no-slurm"],
                             capture_output=True, text=True, check=False)
    document = json.loads(as_json.stdout)
    assert document["state"] == "finished" and document["done"] == [1, 2, 3, 4, 5]
    every = subprocess.run([sys.executable, str(SCRIPT), str(default.parent), "--no-slurm"],
                           capture_output=True, text=True, check=False)
    assert every.returncode == 0 and "2 MRA runs" in every.stdout
    assert "c2f  finished" in every.stdout and "stopped  finished" in every.stdout
    assert {**_files(default), **_files(stopped)} == before
    assert not list(default.parent.glob("*.lock"))

    # A lane names its run: <project>/mra/<[mra] name>.
    project = tmp_path / "project"
    shutil.copytree(stopped, project / "mra" / "mine")
    text = (ROOT / "configs" / "lanes" / "ryr1-bin8.toml").read_text()
    text = text.replace('project = "outputs/ryr1"', f'project = "{project}"')
    config = tmp_path / "lane.toml"
    config.write_text(text + '\n[mra]\nname = "mine"\n')
    lane = subprocess.run([sys.executable, str(SCRIPT), str(config), "--no-slurm"],
                          capture_output=True, text=True, check=False)
    assert lane.returncode == 0, lane.stderr
    assert lane.stdout.startswith(f"{project / 'mra' / 'mine'}: finished")
    config.write_text(text + '\n[mra]\nname = "other"\n')
    missing = subprocess.run([sys.executable, str(SCRIPT), str(config), "--no-slurm"],
                             capture_output=True, text=True, check=False)
    assert missing.returncode == 1 and "no such run yet" in missing.stdout
    assert "mine  finished" in missing.stdout
