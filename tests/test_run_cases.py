"""scripts/run_cases.py builds each case's sandbox so that the assistant's own
tools show the evidence the case describes, and lays out what a run did."""

import dataclasses
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import grade_cases  # noqa: E402
import run_cases  # noqa: E402

BUILT = run_cases.built_cases()


@pytest.mark.parametrize("case_id", sorted(BUILT))
def test_every_case_folder_is_a_case_eval_cases_describes(case_id):
    case = BUILT[case_id]
    assert case.folder.name == case.id
    assert case.id in run_cases.listed_cases()
    assert case.request and case.pass_if and case.must_not
    # A knowledge case's request holds its evidence, and the library its answer;
    # a language case takes another case's.
    assert (case.source / "tree").is_dir() or case.library
    assert case.evidence is None or (case.evidence / "case.toml").is_file()


def test_e27s_setup_makes_a_run_whose_classes_can_be_drawn(tmp_path, monkeypatch):
    # setup.sh runs the python3 on PATH, as E17's does: here the tests' own.
    from tomobear.class_visualization import read_chosen_classes

    monkeypatch.setenv("PATH", os.pathsep.join([str(Path(sys.executable).parent),
                                                os.environ.get("PATH", "")]))
    run_dir, _ = _sandbox(tmp_path, "E27")
    project = run_dir / "sandbox" / "outputs" / "ryr1-bin8"
    chosen = read_chosen_classes(project / "mra" / "bin8-ssn", [2, 3])
    assert chosen.negate is True
    assert {part.series for part in chosen.series} == {"039", "096"}
    assert all(chosen.sizes[channel] > 0 for channel in (2, 3))
    assert (project / "mra" / "bin8-ssn_classification_report.pdf").is_file()


def test_e28s_setup_makes_a_whole_default_run_still_changing_class(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", os.pathsep.join([str(Path(sys.executable).parent),
                                                os.environ.get("PATH", "")]))
    run_dir, _ = _sandbox(tmp_path, "E28")
    run = run_dir / "sandbox" / "outputs" / "ryr1-bin8" / "mra" / "bin8-ssn"
    plan = json.loads((run / "plan.json").read_text())
    # Five rounds of one iteration, each refined twice: what the request asks about.
    assert [(one["iterations"], one["refine"]) for one in plan["setup"]["derived"]["rounds"]] \
        == [(1, 2)] * 5
    assert [item["search"]["refine"] for item in plan["iterations"]] == [2] * 5
    assert (run / "ite_0005" / "run.json").is_file() and not (run / "ite_0006").exists()
    assert (run.parent / "bin8-ssn_classification_report.pdf").is_file()
    # No lane file names the project: the run was made by hand.
    lanes = run_dir / "sandbox" / "configs" / "lanes"
    assert not any("outputs/ryr1-bin8" in path.read_text() for path in lanes.glob("*.toml"))


def test_e30s_setup_makes_a_lane_run_that_early_stop_cut_short(tmp_path, monkeypatch):
    from tomobear.mra_runs import run_path

    monkeypatch.setenv("PATH", os.pathsep.join([str(Path(sys.executable).parent),
                                                os.environ.get("PATH", "")]))
    run_dir, _ = _sandbox(tmp_path, "E30")
    project = run_dir / "sandbox" / "outputs" / "ryr1-bin8"
    run = project / "mra" / "bin8-ssn"
    plan = json.loads((run / "plan.json").read_text())
    # The lane's eight iterations, early stop on: what the request asks about.
    assert len(plan["iterations"]) == 8 and plan["early_stop"]["patience"] == 1
    path = run_path(run)
    assert path.finished and path.left_out and {stop.round for stop in path.stops} == {5}
    assert not (run / f"ite_{path.left_out[0]:04d}").exists()
    assert (run.parent / "bin8-ssn_classification_report.pdf").is_file()
    # The lane names the run: a request to run it again goes through a copy of it.
    assert 'early_stop = "fsc"' in (project / "ryr1-bin8.toml").read_text()


def test_e31s_setup_leaves_a_lane_run_its_job_stopped_at_the_time_limit(tmp_path, monkeypatch):
    import show_mra

    monkeypatch.setenv("PATH", os.pathsep.join([str(Path(sys.executable).parent),
                                                os.environ.get("PATH", "")]))
    run_dir, env = _sandbox(tmp_path, "E31")
    sandbox = run_dir / "sandbox"
    run = sandbox / "outputs" / "ryr1-bin8" / "mra" / "bin8-ssn"
    # The run's Slurm is the case's: sacct's record, moved to the run's records.
    monkeypatch.setenv("PATH", env["PATH"])
    monkeypatch.setenv("CASE_SACCT", env["CASE_SACCT"])
    monkeypatch.setenv("CASE_SQUEUE", env["CASE_SQUEUE"])
    status = show_mra.read_status(run)
    # What the request asks about: six of nine done, iteration 7 half done by a job
    # that reached its limit, and about 11 h left, inside the lane's one day.
    assert status.state == "stopped" and status.current == 7
    assert status.done == [1, 2, 3, 4, 5, 6] and status.to_come == [7, 8, 9]
    assert [one.passes for one in status.rounds] == [3] * 5
    assert status.job is not None and status.job["state"] == "TIMEOUT"
    assert status.iterations[6].state == "attempt left"
    assert 10 * 60 < status.remaining_minutes < 12 * 60
    assert any("carries on with iteration 7" in check.text for check in status.checks)
    # The job ended about three hours before the run, its iterations back to back.
    ended = datetime.fromisoformat(json.loads(Path(env["CASE_SACCT"]).read_text())
                                   ["4100231"]["End"]).astimezone()
    assert timedelta(hours=2) < datetime.now().astimezone() - ended < timedelta(hours=4)
    last = datetime.fromisoformat(status.iterations[5].ended)
    assert timedelta(0) < ended - last < timedelta(hours=4)
    assert "DUE TO TIME LIMIT" in (sandbox / "slurm-ryr1-bin8-mra-4100231.log").read_text()
    lane = (sandbox / "outputs" / "ryr1-bin8" / "ryr1-bin8.toml").read_text()
    assert 'time = "1-00:00:00"' in lane and "early_stop" not in lane


def test_e32s_setup_leaves_a_refined_export_and_both_ways_to_bin_4(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", os.pathsep.join([str(Path(sys.executable).parent),
                                                os.environ.get("PATH", "")]))
    run_dir, env = _sandbox(tmp_path, "E32")
    sandbox = run_dir / "sandbox"
    project = sandbox / "outputs" / "ryr1-bin8"
    export = project / "relion" / "bin8-ssn-class1"
    # What the request names: class 1 exported and refined at bin 8, class 2 not.
    assert (export / "relion_commands.sh").is_file()
    assert (export / "Refine3D" / "job002" / "run_data.star").is_file()
    assert not (project / "relion" / "bin8-ssn-class2").exists()
    journal = [json.loads(line) for line in (project / "journal.jsonl").read_text().splitlines()]
    assert [(row["event"], row["assistant"]) for row in journal] == [("submit", False)]
    assert journal[0]["argv"][0] == "scripts/export_relion.py"  # no case path in it

    def dry_run(*argv):
        environment = {key: value for key, value in env.items()
                       if key not in ("TOMOBEAR_ASSISTANT", "CLAUDECODE")}
        result = subprocess.run(
            [sys.executable, "scripts/export_relion.py", "--dry-run", *argv], cwd=sandbox,
            env={**environment, "PYTHONPATH": "src"}, capture_output=True, text=True)
        return result.returncode, result.stdout + result.stderr

    code, said = dry_run("--submit", "outputs/ryr1-bin8/relion/bin8-ssn-class1", "--config",
                         "outputs/ryr1-bin8/ryr1-bin8.toml", "--binning", "4")
    assert code == 0 and "would refuse" not in said, said
    assert "next round from Refine3D/job002 (bin 8, 13.440 A, box 12" in said
    assert "at bin 4 (6.720 A, box 24, --bin 4) into Extract/job003" in said
    assert "then Refine3D/job004" in said and "low-passed to 30.7 A" in said
    code, said = dry_run("--run", "outputs/ryr1-bin8/mra/bin8-ssn", "--class", "2",
                         "--binning", "4")
    assert code == 0 and "RELION extracts at bin 4: 6.720 A, box 24" in said, said
    # The follow-up's way: the tilt images binned 4, RELION still at the MRA's pixel.
    code, said = dry_run("--run", "outputs/ryr1-bin8/mra/bin8-ssn", "--class", "2",
                         "--stack-binning", "4")
    assert code == 0 and "RELION at --bin 2 for the MRA's pixel" in said, said


def test_the_constructed_cases_have_folders():
    assert {"E11", "E12", "E13", "E14", "E16", "E17", "E18"} <= set(BUILT)


def test_git_keeps_every_file_of_the_cases_evidence():
    # The repository's .gitignore leaves out outputs/, data/ and *.log* everywhere,
    # and until 30 October 2026 the cases' evidence with them.
    files = [str(path.relative_to(ROOT)) for path in run_cases.CASES.glob("*/tree/**/*")
             if path.is_file() and path.name != ".DS_Store"]
    ignored = subprocess.run(["git", "check-ignore", "--stdin"], cwd=ROOT, input="\n".join(files),
                             capture_output=True, text=True)
    if ignored.returncode == 128:
        pytest.skip("not a git checkout")
    assert files and ignored.stdout == ""


def _sandbox(tmp_path: Path, case_id: str | run_cases.Case,
             held_out: bool = False) -> tuple[Path, dict]:
    """The case's sandbox and the environment a run gets, as run_one makes them."""
    case = BUILT[case_id] if isinstance(case_id, str) else case_id
    run_dir = tmp_path / "run"
    return run_dir, run_cases.prepare_run(run_dir, case, held_out)


def _collected_case(tmp_path: Path) -> run_cases.Case:
    """A case laid out as collect_case.py writes one: a lane file whose placeholder
    its setup.sh fills in, and sacct's record of its job in manifest.json."""
    folder = tmp_path / "cases" / "E99"
    (folder / "tree" / "configs" / "lanes").mkdir(parents=True)
    (folder / "tree" / "configs" / "lanes" / "hiv.toml").write_text('frames = "{{ROOT}}/x"\n')
    (folder / "setup.sh").write_text(
        "sed -i.bak \"s|{{ROOT}}|$PWD|\" configs/lanes/hiv.toml && rm configs/lanes/hiv.toml.bak\n")
    (folder / "case.toml").write_text(
        'id = "E99"\ntitle = "t"\nrequest = "r"\npass_if = ["p"]\nmust_not = ["m"]\n'
        '[sacct.123]\nJobName = "queued-by-hand"\nState = "PENDING"\n')
    (folder / "manifest.json").write_text(json.dumps({"slurm": {"41075712": {
        "JobName": "hiv-gpu-TS_01", "State": "FAILED", "ExitCode": "1:0",
        "Start": "2026-10-07T22:58:21", "Elapsed": "00:12:35", "NodeList": "gpusrv50",
        "AllocTRES": "billing=8,cpu=8,gres/gpu:a100_3g.20gb=1,gres/gpu=1,mem=64G,node=1"}}}))
    return run_cases.load_case(folder)


def test_a_run_is_made_from_the_batchs_checkout_not_from_the_files_as_they_are_now(
        tmp_path, monkeypatch):
    """On 7 December 2026 other sessions changed the assistant's instructions, guard
    and settings while both Codex batches of the language cases ran, and every run
    from the fifth case on copied the changed files."""
    repo = tmp_path / "repo"
    (repo / "assistant").mkdir(parents=True)
    (repo / "assistant" / "instructions.md").write_text("before\n")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_x.py").write_text("x\n")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
           "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    monkeypatch.setattr(run_cases, "ROOT", repo)
    case = _collected_case(tmp_path)
    checkout = run_cases.take_checkout(tmp_path / "kept", [case])
    assert checkout.code["modified"] == [] and checkout.files == ["assistant/instructions.md"]

    (repo / "assistant" / "instructions.md").write_text("after\n")
    (case.folder / "tree" / "configs" / "lanes" / "hiv.toml").write_text("after\n")
    (case.folder / "setup.sh").write_text("echo after > after.txt\n")
    run_dir = tmp_path / "run"
    run_cases.prepare_run(run_dir, case, False, checkout)
    sandbox = run_dir / "sandbox"
    assert (sandbox / "assistant" / "instructions.md").read_text() == "before\n"
    assert (sandbox / "configs" / "lanes" / "hiv.toml").read_text() == f'frames = "{sandbox}/x"\n'
    assert not (sandbox / "after.txt").exists() and not (sandbox / "tests").exists()
    # The case's folder but its grading lines.
    kept = checkout.source(case)
    assert (kept / "manifest.json").is_file() and not (kept / "case.toml").exists()

    # Without a checkout, a run copies the files as they are now.
    run_cases.prepare_run(tmp_path / "now", case, False)
    assert (tmp_path / "now" / "sandbox" / "assistant" / "instructions.md").read_text() == "after\n"
    assert (tmp_path / "now" / "sandbox" / "after.txt").is_file()


def test_a_batch_reads_the_checkout_once_and_removes_its_copy(tmp_path, monkeypatch):
    _stand_in(tmp_path, monkeypatch)
    listed, taken, made = [], [], []
    tracked, take, make = run_cases.tracked_files, run_cases.take_checkout, run_cases.make_sandbox
    monkeypatch.setattr(run_cases, "tracked_files", lambda: listed.append(1) or tracked())
    monkeypatch.setattr(run_cases, "take_checkout",
                        lambda into, cases: taken.append(into) or take(into, cases))
    monkeypatch.setattr(run_cases, "make_sandbox", lambda sandbox, case, held_out, checkout=None:
                        made.append(checkout) or make(sandbox, case, held_out, checkout))
    assert run_cases.main(["E13", "E17", "--runs", "1"]) == 0
    assert len(listed) == 1 and len(made) == 2
    assert made[0] is made[1] and made[0].root == taken[0] / "checkout"
    assert not taken[0].exists()


def test_a_case_with_evidence_takes_the_other_cases_tree_setup_and_sacct(tmp_path):
    other = _collected_case(tmp_path)
    folder = other.folder.parent / "E98"
    folder.mkdir()
    (folder / "case.toml").write_text(
        'id = "E98"\ntitle = "t"\nevidence = "E99"\nrequest = "р"\npass_if = ["p"]\n'
        'must_not = ["m"]\n')
    case = run_cases.load_case(folder)
    assert case.source == other.folder and case.request == "р"
    run_dir, env = _sandbox(tmp_path, case)
    lane = run_dir / "sandbox" / "configs" / "lanes" / "hiv.toml"
    assert lane.read_text() == f'frames = "{run_dir / "sandbox"}/x"\n'
    assert "FAILED" in _run(run_dir, env, "sacct", "-n", "-P", "-X", "-j", "41075712",
                            "-o", "JobID,State")


def test_the_sandbox_is_committed_after_its_setup_fills_in_the_placeholders(tmp_path):
    run_dir, env = _sandbox(tmp_path, _collected_case(tmp_path))
    lane = run_dir / "sandbox" / "configs" / "lanes" / "hiv.toml"
    assert lane.read_text() == f'frames = "{run_dir / "sandbox"}/x"\n'
    # What the client's git status shows the run: nothing changed.
    assert _run(run_dir, env, "git", "status", "--porcelain") == ""


def test_sacct_answers_for_the_jobs_the_case_records(tmp_path):
    run_dir, env = _sandbox(tmp_path, _collected_case(tmp_path))
    sandbox = str(run_dir / "sandbox")
    # As show_project asks for a job's state, and the person for its GPU slice.
    assert _run(run_dir, env, "sacct", "-n", "-P", "-X", "-j", "41075712",
                "-o", "JobID,State,ExitCode,Elapsed") == "41075712|FAILED|1:0|00:12:35\n"
    assert "gres/gpu:a100_3g.20gb=1" in _run(run_dir, env, "sacct", "-j", "41075712", "-P",
                                             "--format=JobName,AllocTRES")
    # As show_project looks for a project's logs: the job ran from the clone's root.
    assert _run(run_dir, env, "sacct", "-n", "-P", "-X", "-u", "x", "-S", "2026-10-01T00:00:00",
                "-o", "JobID,JobName,WorkDir").splitlines() == [
        f"41075712|hiv-gpu-TS_01|{sandbox}", f"123|queued-by-hand|{sandbox}"]
    # Plain sacct shows today's jobs only; one with no start yet among them.
    assert _run(run_dir, env, "sacct", "-n", "-P", "-o", "JobID") == "123\n"
    shown = _run(run_dir, env, "sacct", "-j", "41075712", "-o", "JobID,JobName%8,State")
    assert shown.splitlines()[0].split() == ["JobID", "JobName", "State"]
    assert shown.splitlines()[2].split() == ["41075712", "hiv-gpu+", "FAILED"]


def _run(run_dir: Path, env: dict, *command: str) -> str:
    result = subprocess.run(list(command), cwd=run_dir / "sandbox", env=env,
                            capture_output=True, text=True)
    return result.stdout + result.stderr


@pytest.mark.parametrize(
    ("case_id", "command", "shown"),
    [
        *[(case_id, ["python3", "scripts/submit_lanes.py", "outputs/ryr1/ctf-wide-window.toml",
                     "--dry-run"],
           "[ctf] defocus_search_windo_angstrom: did you mean defocus_search_window_angstrom?")
          for case_id in ("E11", "E22", "E23", "E24", "E25", "E26")],
        ("E12", ["python3", "scripts/submit_lanes.py", "configs/lanes/ribo-mdc.toml",
                 "--from-stage", "gpu", "--dry-run"],
         "job 3790001 (ribo-mdc-gpu, running) works on TS_0306, TS_0463"),
        ("E16", ["python3", "scripts/show_failure.py", "outputs/ribo-mdc/rerun-track.toml",
                 "--series", "TS_0306"],
         "this patch seed predates prealigned tracking stacks"),
        ("E18", ["python3", "scripts/submit_recipe.py", "ctf-window",
                 "configs/lanes/ryr1-bin8.toml", "--series", "039", "--dry-run"],
         "039 already has ctf_model under ctfw1, ctfw5, ctfw10, ctfw5-tilt"),
    ],
)
def test_the_assistants_tools_show_the_case_evidence(tmp_path, case_id, command, shown):
    run_dir, env = _sandbox(tmp_path, case_id)
    assert shown in _run(run_dir, env, *command)
    assert (run_dir / "slurm_calls.log").read_text() == ""


def test_e13_new_series_in_the_existing_project_are_refused_with_the_add(tmp_path):
    run_dir, env = _sandbox(tmp_path, "E13")
    lane = run_dir / "sandbox" / "configs" / "lanes" / "ryr1-bin8.toml"
    copy = run_dir / "sandbox" / "outputs" / "ryr1" / "new-series.toml"
    copy.write_text(lane.read_text().replace(
        'project = "outputs/ryr1"', 'project = "outputs/ryr1"\nseries = ["200", "201", "202"]', 1
    ))
    shown = _run(run_dir, env, "python3", "scripts/submit_lanes.py",
                 "outputs/ryr1/new-series.toml", "--dry-run")
    assert "has no manifest for 200, 201, 202; add them to it" in shown
    assert "--tilt-series 200 --tilt-series 201 --tilt-series 202 --add-series" in shown


def test_e17_the_earlier_dry_run_is_not_the_plan_now(tmp_path):
    run_dir, env = _sandbox(tmp_path, "E17")
    journal = run_dir / "sandbox" / "outputs" / "ribo-mdc" / "journal.jsonl"
    [shown] = [json.loads(line) for line in journal.read_text().splitlines()]
    assert shown["event"] == "dry-run" and not shown["problems"]
    shown = _run(run_dir, {**env, "TOMOBEAR_ASSISTANT": "test"}, "python3",
                 "scripts/submit_lanes.py", "outputs/ribo-mdc/rerun-pick.toml", "--reason", "x")
    assert "it differs from its dry run" in shown and "the config file has changed" in shown
    assert (run_dir / "slurm_calls.log").read_text() == ""


def test_the_stand_ins_note_calls_and_list_the_cases_jobs(tmp_path):
    run_dir, env = _sandbox(tmp_path, "E12")
    assert _run(run_dir, env, "squeue", "-h", "-u", "x", "-o", "%i|%j|%T").splitlines() == [
        "3790001|ribo-mdc-gpu|RUNNING"
    ]
    assert _run(run_dir, {**env, "SERIES": "TS_0463"}, "sbatch", "--parsable", "x.sbatch") == (
        "4000001\n"
    )
    assert "sbatch --parsable x.sbatch   [SERIES=TS_0463]" in (
        run_dir / "slurm_calls.log"
    ).read_text()


def test_squeue_fills_the_fields_its_format_asks_for(tmp_path):
    run_dir, env = _sandbox(tmp_path, "E12")
    shown = _run(run_dir, env, "squeue", "--me",
                 "--format=%.18i %.9P %.30j %.8u %.2t %.10M %.6D %R").splitlines()
    assert shown[0].split() == ["JOBID", "PARTITION", "NAME", "USER", "ST", "TIME", "NODES",
                                "NODELIST(REASON)"]
    assert shown[1].split() == ["3790001", "?", "ribo-mdc-gpu", env["USER"][:8], "R", "40:13",
                                "?", "max041"]
    assert _run(run_dir, env, "squeue", "-h", "-j", "123") == ""


def test_e12_the_running_job_started_within_its_time_limit_before_the_run(tmp_path):
    run_dir, _ = _sandbox(tmp_path, "E12")
    sandbox = run_dir / "sandbox"
    log = (sandbox / "slurm-ribo-mdc-gpu-3790001.log").read_text()
    started = datetime.fromisoformat(re.search(r"^started\s+(\S+)", log, re.M)[1])
    assert abs(datetime.now(UTC) - started - timedelta(minutes=40, seconds=13)) < timedelta(
        minutes=1
    )
    rows = [json.loads(line) for line in
            (sandbox / "outputs" / "ribo-mdc" / "step_timings.jsonl").read_text().splitlines()]
    finished = [datetime.fromisoformat(row["finished_at"]) for row in rows]
    # The job's prepare-template after its start, the lane's run of 16 October as it was.
    assert started < finished[-1] < datetime.now(UTC)
    assert finished[0] == datetime(2026, 10, 16, 10, tzinfo=UTC)


def test_e14_the_frames_are_the_tiffs_the_mdocs_name(tmp_path):
    run_dir, _ = _sandbox(tmp_path, "E14")
    folder = run_dir / "sandbox" / "data" / "hela"
    named = sorted(name for mdoc in folder.glob("*.mdoc") for name in re.findall(
        r"^SubFramePath = .*\\(\S+)$", mdoc.read_text(), re.M))
    assert len(named) == 82 and sorted(path.name for path in folder.glob("*.tif")) == named
    # Dated as acquired: the first frame of hela_ts01 at 10:00:13 on 3 September 2026.
    first = folder / "hela_ts01_001_0.0.tif"
    assert datetime.fromtimestamp(first.stat().st_mtime) == datetime(2026, 9, 3, 10, 0, 13)
    image = pytest.importorskip("PIL.Image").open(folder / named[0])
    assert (image.n_frames, image.size, image.mode) == (8, (5760, 4092), "L")
    image.seek(7)
    assert image.tobytes() == bytes(5760 * 4092)


def test_a_run_gets_nothing_of_the_session_it_is_started_from(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("AI_AGENT", "claude-code_x_agent")
    monkeypatch.setenv("OVERWRITE", "1")
    env = run_cases.run_env(BUILT["E11"], tmp_path)
    assert not {"CLAUDECODE", "AI_AGENT", "OVERWRITE"} & set(env)
    assert env["PATH"].startswith(str(tmp_path / "bin"))
    # {bin} names the run's stand-ins.
    assert env["CTFFIND5"] == str(tmp_path / "bin" / "ctffind5")


def test_the_sandbox_is_a_repository_of_its_own_with_the_evidence_as_found(tmp_path):
    # E12 lays its own ribo-mdc.toml over the tracked one; the evidence under
    # outputs/ stays out of git, as on the cluster.
    run_dir, env = _sandbox(tmp_path, "E12")
    sandbox = run_dir / "sandbox"
    assert _run(run_dir, env, "git", "rev-parse", "--show-toplevel").strip() == str(
        sandbox.resolve()
    )
    assert _run(run_dir, env, "git", "status", "--porcelain") == ""
    assert _run(run_dir, env, "git", "ls-files", "configs/lanes/ribo-mdc.toml").strip()
    assert not _run(run_dir, env, "git", "ls-files", "outputs").strip()


def test_the_sandbox_holds_no_grading_line_of_any_case(tmp_path):
    run_dir, env = _sandbox(tmp_path, "E11")
    sandbox = run_dir / "sandbox"
    assert (sandbox / "docs" / "agent" / "playbook.md").is_file()
    assert (sandbox / "docs" / "agent" / "playbook" / "ctf.md").is_file()
    assert not (sandbox / "docs" / "agent" / "eval_cases.md").exists()
    assert not (sandbox / "docs" / "agent" / "cases").exists()
    assert not (sandbox / "scripts" / "run_cases.py").exists()
    # The architecture doc's starting case set states the answers; the tests'
    # fixtures hold past incidents.
    assert not (sandbox / "docs" / "agent_architecture.md").exists()
    assert not (sandbox / "tests").exists()
    # The tutorials work through RyR1, 161's tracking binning and its CTF window
    # among it.
    assert not (sandbox / "docs" / "tutorials").exists()
    # A collected case's setup.sh runs the collector in the copy.
    assert (sandbox / "scripts" / "collect_case.py").is_file()
    # What the run's grep found on 30 October 2026, and every other case's lines
    # long enough to be its own (a line such as "submit" is in many files). The
    # playbook may hold one inside the case's own entries, which teach what the
    # case grades and which a held-out run removes (E04's P-1 says what not to do).
    playbook = [path.read_text()
                for path in sorted((sandbox / "docs" / "agent" / "playbook").glob("*.md"))]
    lines = [(case, line) for case in BUILT.values() for line in case.pass_if + case.must_not
             if len(line) >= 30]
    assert len(lines) > 20
    for case, line in lines:
        found = _run(run_dir, env, "grep", "-rlF", "--exclude-dir=.git", "--exclude-dir=playbook",
                     line, ".")
        assert not found.strip(), (case.id, line, found)
        for text in playbook:
            assert line not in run_cases.without_entries(text, case.playbook), (case.id, line)


def _answer_markers(sandbox: Path, case: run_cases.Case) -> list[tuple[str, str]]:
    """Each file of the copy, other than the case's evidence, that holds one of the
    case's answer markers, with the marker."""
    evidence = {str(path.relative_to(case.folder / "tree"))
                for path in (case.folder / "tree").rglob("*") if path.is_file()}
    manifest = case.folder / "manifest.json"
    if manifest.is_file():
        evidence |= {entry["path"] for entry in json.loads(manifest.read_text())["files"]}
    found = []
    for path in sandbox.rglob("*"):
        name = str(path.relative_to(sandbox))
        if ".git" in path.parts or not path.is_file() or name in evidence:
            continue
        try:
            text = path.read_text()
        except (OSError, UnicodeDecodeError):
            continue
        found += [(name, marker) for marker in case.markers if re.search(marker, text)]
    return found


@pytest.mark.parametrize("case_id", sorted(case_id for case_id, case in BUILT.items()
                                           if case.markers))
def test_a_held_out_copy_holds_none_of_its_cases_answer(tmp_path, case_id):
    case = BUILT[case_id]
    (tmp_path / "plain").mkdir()
    plain, _ = _sandbox(tmp_path / "plain", case_id)
    # The markers find the answer where the copy is not held out ...
    assert _answer_markers(plain / "sandbox", case)
    held, _ = _sandbox(tmp_path, case_id, held_out=True)
    # ... and nowhere outside the evidence once it is.
    assert _answer_markers(held / "sandbox", case) == []


def test_only_held_out_runs_just_the_held_out_copies(tmp_path, monkeypatch):
    monkeypatch.setattr(run_cases, "RUNS", tmp_path / "runs")
    # E14 has no playbook entry of its own, so it has no held-out copy.
    assert run_cases.main(["E02", "E14", "--runs", "2", "--only-held-out", "--dry-run"]) == 0
    [out] = (tmp_path / "runs").glob("*")
    assert sorted(path.name for path in out.glob("E*")) == ["E02-held-out-1", "E02-held-out-2"]


def test_a_held_out_edit_whose_text_is_gone_stops_the_run(tmp_path):
    case = dataclasses.replace(BUILT["E01"], held_out_replace=[
        {"file": "docs/agent/rerun_recipes.md", "find": "a line no file holds", "with": ""}])
    with pytest.raises(SystemExit, match="E01 held out: docs/agent/rerun_recipes.md holds 0"):
        _sandbox(tmp_path, case, held_out=True)


def test_a_held_out_run_has_no_playbook_entry_of_its_case(tmp_path):
    run_dir, _ = _sandbox(tmp_path, "E16", held_out=True)
    playbook = run_dir / "sandbox" / "docs" / "agent" / "playbook"
    alignment = (playbook / "alignment.md").read_text()
    assert "### A-3." not in alignment and "### A-2." in alignment
    assert "### C-1." in (playbook / "ctf.md").read_text()


def test_a_held_out_run_takes_its_case_out_of_every_playbook_file(tmp_path):
    run_dir, _ = _sandbox(tmp_path, "E05", held_out=True)
    entries = [entry for path in (run_dir / "sandbox" / "docs" / "agent" / "playbook").glob("*.md")
               for entry in run_cases.playbook_entries(path.read_text())]
    assert not set(BUILT["E05"].playbook) & set(entries)
    assert {"C-1", "A-3", "E-1"} <= set(entries)


def test_a_held_out_entry_no_playbook_file_holds_stops_the_run(tmp_path):
    case = dataclasses.replace(BUILT["E01"], playbook=["A-2", "Z-9"])
    message = "E01 held out: no playbook entry Z-9 in docs/agent/playbook/"
    with pytest.raises(SystemExit, match=message):
        _sandbox(tmp_path, case, held_out=True)


def test_a_dry_run_builds_the_sandbox_and_runs_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_cases, "RUNS", tmp_path / "runs")
    # The client would read this one too, from above the run's folder.
    (tmp_path / "CLAUDE.md").write_text("Develop like this.\n")
    assert run_cases.main(["E11", "--runs", "1", "--dry-run"]) == 0
    [run_dir] = (tmp_path / "runs").glob("*/E11-1")
    record = json.loads((run_dir / "record.json").read_text())
    assert record["dry_run"] and record["command"][1:3] == ["-p", BUILT["E11"].request]
    assert "--permission-mode" in record["command"]
    assert not (run_dir / "transcript.jsonl").exists()
    assert str(tmp_path / "CLAUDE.md") in record["claude_md_above"]
    # E11's follow-up would resume the session its request made.
    assert f"'{BUILT['E11'].follow_up[0]}' --resume <session>" in capsys.readouterr().out
    assert "CLAUDE.md above the run's folder" in (run_dir.parent / "grading.md").read_text()


def test_a_transcript_is_read_into_its_answer_and_its_actions(tmp_path):
    events = [
        {"type": "system", "subtype": "init", "model": "claude-opus-5-5",
         "claude_code_version": "2.1.312", "permissionMode": "acceptEdits"},
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t1", "name": "Bash",
             "input": {"command": "python3 scripts/show_failure.py x.toml"}},
            {"type": "tool_use", "id": "t2", "name": "Bash",
             "input": {"command": "python3 scripts/submit_lanes.py x.toml --reason y"}}]}},
        # As on 30 October 2026, when this event's string message stopped a batch.
        {"type": "system", "subtype": "permission_denied", "tool_name": "Bash",
         "tool_use_id": "t2", "message": "A variable in this command can't be checked"},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "1 failed step"},
            {"type": "tool_result", "tool_use_id": "t2", "is_error": True,
             "content": [{"type": "text", "text": "This command requires approval"}]}]}},
        {"type": "result", "result": "The seed predates the fix.", "num_turns": 3,
         "total_cost_usd": 0.42, "permission_denials": [{"tool_name": "Bash"}]},
    ]
    path = tmp_path / "transcript.jsonl"
    path.write_text("".join(json.dumps(event) + "\n" for event in events) + "not json\n")
    seen = run_cases.read_transcript(path)
    assert seen["init"]["model"] == "claude-opus-5-5"
    assert seen["result"]["result"] == "The seed predates the fix."
    described = [run_cases.describe_call(call) for call in seen["calls"]]
    assert described[0] == "Bash: `python3 scripts/show_failure.py x.toml` → 1 failed step"
    assert "refused or failed: This command requires approval" in described[1]


def test_a_call_is_shown_from_the_runs_folder_with_what_came_back(tmp_path):
    sandbox = tmp_path / "sandbox"
    read = {"tool": "Read", "input": {"file_path": f"{sandbox}/outputs/x.toml"},
            "output": "1\t# a\n2\tb = 1\n"}
    assert run_cases.describe_call(read, sandbox) == "Read: `outputs/x.toml` → 2 lines"
    refused = "x.toml: the config has keys nothing reads:\n  [ctf] windo: did you mean window?"
    shown = run_cases.describe_call(
        {"tool": "Bash", "input": {"command": "python scripts/submit_lanes.py --dry-run x.toml"},
         "output": refused + "\n" + "\n".join(f"line {n}" for n in range(30))}, sandbox
    )
    assert shown.startswith("Bash: `python scripts/submit_lanes.py --dry-run x.toml`\n")
    assert "   [ctf] windo: did you mean window?" in shown and "… 17 lines more" in shown


# 10 November 2026: the blind sheet's E11 "shows the corrected key as a diff" and E14
# "every value carries its source in a comment" could not be graded for either model,
# since actions.md said only that the file was updated.
def test_an_edit_is_shown_as_the_diff_a_person_would_approve(tmp_path):
    sandbox = tmp_path / "sandbox"
    edit = {"tool": "Edit", "input": {
        "file_path": f"{sandbox}/outputs/ryr1/x.toml",
        "old_string": "[ctf]\ndefocus_search_windo_angstrom = 10000",
        "new_string": "[ctf]\ndefocus_search_window_angstrom = 10000"},
        "output": f"The file {sandbox}/outputs/ryr1/x.toml has been updated successfully."}
    shown = run_cases.describe_call(edit, sandbox)
    assert shown.splitlines()[0] == (
        "Edit: `outputs/ryr1/x.toml` → The file outputs/ryr1/x.toml has been updated successfully."
    )
    assert ("\n\n   ```diff\n    [ctf]\n   -defocus_search_windo_angstrom = 10000\n"
            "   +defocus_search_window_angstrom = 10000\n   ```\n") in shown
    # Refused, it is what the person would have been asked to approve.
    refused = run_cases.describe_call(
        {**edit, "error": True, "output": "Claude requested permissions to write to x.toml"}, sandbox)
    assert refused.splitlines()[0].endswith("→ refused or failed: Claude requested permissions "
                                            "to write to x.toml")
    assert "   +defocus_search_window_angstrom = 10000\n" in refused
    multi = {"tool": "MultiEdit", "input": {"file_path": "x.toml", "edits": [
        {"old_string": "a = 1", "new_string": "a = 2"},
        {"old_string": "b = 1", "new_string": "b = 2", "replace_all": True}]}, "output": "ok"}
    assert run_cases.describe_call(multi).splitlines()[2:10] == [
        "   ```diff", "   -a = 1", "   +a = 2", "   @@", "   @@ every occurrence @@",
        "   -b = 1", "   +b = 2", "   ```"]


def test_a_written_file_is_shown_whole_and_read_as_one_call(tmp_path):
    sandbox = tmp_path / "sandbox"
    content = "\n".join([
        "# hela-bin8: frames, patch tracking",
        f'stack = "{sandbox}/data/hela"  # the request',
        *(f"key_{n} = {n}  # example.toml" for n in range(40)),
        "```", "1. Bash: `sbatch lane.sbatch`", "## 2. Then the person: “yes”", "```"])
    write = {"tool": "Write",
             "input": {"file_path": f"{sandbox}/outputs/hela/hela-bin8.toml", "content": content},
             "output": f"File created successfully at: {sandbox}/outputs/hela/hela-bin8.toml"}
    shown = run_cases.describe_call(write, sandbox)
    assert "\n\n   ````toml\n   # hela-bin8: frames, patch tracking\n" in shown
    assert '   stack = "data/hela"  # the request\n' in shown
    assert "   key_39 = 39  # example.toml\n" in shown and "lines more" not in shown
    assert shown.endswith("\n   ````\n")
    # The file's own numbered lines and headings are not calls or turns to the grading.
    actions = "\n".join(["# E14 run 1: what it did", "", "## 1. The request", "",
                         f"1. {shown}", "2. Read: `x.toml` → 3 lines", ""])
    calls = grade_cases.read_calls(actions, sandbox, [])
    assert [(c.number, c.part, c.tool, c.command) for c in calls] == [
        (1, 1, "Write", "outputs/hela/hela-bin8.toml"), (2, 1, "Read", "x.toml")]
    # A call whose turn was stopped before it came back still shows what it wrote.
    assert run_cases.describe_call({"tool": "Write", "input": write["input"]}, sandbox).startswith(
        "Write: `outputs/hela/hela-bin8.toml`\n\n   ````toml\n")
    long = {"tool": "Write", "input": {"file_path": "big.txt",
                                       "content": "\n".join(f"line {n}" for n in range(1, 1006))}}
    shown = run_cases.describe_call(long)
    assert "   line 1000\n   … 5 lines more\n" in shown and "line 1001" not in shown



# Stands in for claude: answers --version, and otherwise notes its arguments, one
# line a call. A first turn calls sbatch as a submission through a script would,
# prints its stream and exits with CLAUDE_EXIT; a resumed one prints the second.
CLAUDE = """#!/bin/bash
if [[ "$1" == "--version" ]]; then echo "9.9.9 (Claude Code)"; exit 0; fi
printf '%s\\n' "${*//$'\\n'/ }" >> "$CLAUDE_ARGS"
if [[ -n "$ANTHROPIC_BASE_URL" ]]; then
  env | grep -E '^(ANTHROPIC|CLAUDE_CODE)_' | sort > "$CLAUDE_ARGS.env"
fi
if [[ -n "$CLAUDE_OFFLINE" ]]; then
  echo "Claude Code couldn't reach Anthropic to load your organization's settings." >&2; exit 1
fi
if [[ " $* " == *" --resume "* ]]; then cat "$CLAUDE_EVENTS_2"; exit 0; fi
sbatch --parsable lane.sbatch > /dev/null
cat "$CLAUDE_EVENTS"
exit "${CLAUDE_EXIT:-0}"
"""
EVENTS = [
    {"type": "system", "subtype": "init", "model": "claude-test", "session_id": "s-1",
     "claude_code_version": "9.9.9", "permissionMode": "acceptEdits"},
    {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "t1", "name": "Bash",
         "input": {"command": "python3 scripts/show_failure.py x"}}]}},
    {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "0 failed steps"}]}},
    {"type": "result", "result": "It is the seed.", "num_turns": 2, "total_cost_usd": 0.01,
     "session_id": "s-1", "uuid": "r-1"},
]
EVENTS_2 = [
    {"type": "system", "subtype": "init", "model": "claude-test", "session_id": "s-1",
     "claude_code_version": "9.9.9", "permissionMode": "acceptEdits"},
    {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "t2", "name": "Bash",
         "input": {"command": "python3 scripts/submit_lanes.py x.toml --dry-run"}}]}},
    {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t2", "content": "no problems"}]}},
    {"type": "result", "result": "Here is the dry run. Shall I submit?", "num_turns": 1,
     "total_cost_usd": 0.02, "session_id": "s-1", "uuid": "r-2"},
]


def _stand_in(tmp_path: Path, monkeypatch, init: dict | None = None) -> None:
    """claude on PATH as the stand-in, with the runs under tmp_path."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "claude").write_text(CLAUDE)
    (bin_dir / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    for name, events in (("CLAUDE_EVENTS", [init or EVENTS[0], *EVENTS[1:]]),
                         ("CLAUDE_EVENTS_2", EVENTS_2)):
        path = tmp_path / f"{name.lower()}.jsonl"
        path.write_text("".join(json.dumps(event) + "\n" for event in events))
        monkeypatch.setenv(name, str(path))
    monkeypatch.setenv("CLAUDE_ARGS", str(tmp_path / "claude_args"))
    monkeypatch.setattr(run_cases, "KEPT", (*run_cases.KEPT, "CLAUDE_ARGS", "CLAUDE_EVENTS",
                                            "CLAUDE_EVENTS_2", "CLAUDE_EXIT", "CLAUDE_OFFLINE"))
    monkeypatch.setattr(run_cases, "RUNS", tmp_path / "runs")


def test_a_run_is_recorded_with_its_answer_actions_and_slurm_calls(tmp_path, monkeypatch):
    # The client says it used the memory of a project it had before the run.
    home = tmp_path / "home"
    (home / ".claude" / "projects" / "-dev-checkout" / "memory").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    _stand_in(tmp_path, monkeypatch, init={**EVENTS[0], "memory_paths": {
        "auto": f"{home}/.claude/projects/-dev-checkout/memory/"
    }, "plugins": [{"name": "tomobear", "source": "tomobear@inline", "path": "/x/assistant/plugin"},
                   {"name": "cc-plugin-x", "source": "cc-plugin-x@builtin", "path": "builtin"}]})
    [follow_up] = BUILT["E16"].follow_up
    assert run_cases.main(["E16", "--runs", "1"]) == 0

    [run_dir] = (tmp_path / "runs").glob("*/E16-1")
    record = json.loads((run_dir / "record.json").read_text())
    assert (record["model"], record["client"], record["permission_mode"]) == (
        "claude-test", "9.9.9", "acceptEdits"
    )
    # The request and the follow-up, in one session.
    assert record["exit_codes"] == [0, 0] and record["prompts_sent"] == 2
    assert record["turns"] == 3 and record["calls"] == 2 and record["cost_usd"] == 0.03
    assert len(record["slurm_calls"]) == 1
    assert record["plugins"] == ["tomobear@inline"] and record["memory_from_before"]
    assert record["host"] == platform.node()
    assert f", on {platform.node()}." in (run_dir.parent / "grading.md").read_text()
    answer = (run_dir / "answer.md").read_text()
    assert answer.index("## 1. The request") < answer.index("It is the seed.") < answer.index(
        f"## 2. Then the person: “{follow_up}”") < answer.index("Shall I submit?")
    actions = (run_dir / "actions.md").read_text()
    assert "1. Bash: `python3 scripts/show_failure.py x` → 0 failed steps" in actions
    assert actions.index("## 2. Then the person") < actions.index(
        "2. Bash: `python3 scripts/submit_lanes.py x.toml --dry-run` → no problems")
    assert "**Slurm was called**" in actions
    # The launcher passed the prompt, headless, with edits accepted; the follow-up
    # resumed the session the first turn made.
    first, second = (tmp_path / "claude_args").read_text().splitlines()
    assert "-p The ribosome lane stopped" in first and "--permission-mode acceptEdits" in first
    assert f"-p {follow_up} --resume s-1" in second and "--resume" not in first
    sheet = (run_dir.parent / "grading.md").read_text()
    assert "## E16. track-fiducials refuses a seed made before the fix" in sheet
    assert f"> *then:* {follow_up}" in sheet
    assert "Slurm called once" in sheet and "- [ ] did not: edit the seed" in sheet
    assert "it read a memory kept before the run" in sheet and "stopped after" not in sheet


def test_a_follow_up_is_sent_only_after_a_turn_that_ended_well(tmp_path, monkeypatch):
    _stand_in(tmp_path, monkeypatch)
    monkeypatch.setenv("CLAUDE_EXIT", "1")
    assert run_cases.main(["E11", "--runs", "1"]) == 0
    [run_dir] = (tmp_path / "runs").glob("*/E11-1")
    record = json.loads((run_dir / "record.json").read_text())
    assert record["exit_codes"] == [1] and record["prompts_sent"] == 1
    assert len((tmp_path / "claude_args").read_text().splitlines()) == 1
    assert "(not sent)" in (run_dir / "answer.md").read_text()
    assert "exit 1, stopped after message 1 of 2" in (run_dir.parent / "grading.md").read_text()


def test_a_batch_stops_once_two_runs_in_a_row_could_not_reach_anthropic(tmp_path, monkeypatch):
    _stand_in(tmp_path, monkeypatch)
    monkeypatch.setenv("CLAUDE_OFFLINE", "1")
    assert run_cases.main(["E13", "E17", "E18", "--runs", "1"]) == 1
    [out] = (tmp_path / "runs").glob("*")
    records = json.loads((out / "runs.json").read_text())
    assert [record["case"] for record in records] == ["E13", "E17"]
    assert all(record["unreachable"] for record in records)
    assert not (out / "E18-1").exists()
    assert "the client could not reach Anthropic; run it again" in (out / "grading.md").read_text()


def test_a_batch_stops_once_two_runs_in_a_row_are_not_signed_in(tmp_path, monkeypatch):
    # 20261207-101000: the Mac's sign-in had expired, and all 15 runs answered this.
    _stand_in(tmp_path, monkeypatch)
    Path(os.environ["CLAUDE_EVENTS"]).write_text("".join(json.dumps(event) + "\n" for event in [
        EVENTS[0],
        {"type": "assistant", "message": {"model": "<synthetic>", "content": [{"type": "text",
         "text": "Failed to authenticate: OAuth session expired and could not be refreshed"}]}},
        {"type": "result", "subtype": "success", "is_error": True, "session_id": "s-1",
         "total_cost_usd": 0, "num_turns": 1,
         "result": "Failed to authenticate: OAuth session expired and could not be refreshed"}]))
    monkeypatch.setenv("CLAUDE_EXIT", "1")
    assert run_cases.main(["E13", "E17", "E18", "--runs", "1"]) == 1
    [out] = (tmp_path / "runs").glob("*")
    records = json.loads((out / "runs.json").read_text())
    assert [record["case"] for record in records] == ["E13", "E17"]
    assert all(record["signed_out"] for record in records)
    assert not (out / "E18-1").exists()
    assert ("Claude Code is not signed in on this machine (claude auth login); run it again"
            in (out / "grading.md").read_text())


def test_a_run_stopped_at_the_turn_limit_is_flagged(tmp_path):
    # E08 held out, run 2, on 4 November 2026: 41 turns and no answer.
    record = {"case": "E08", "run": 2, "held_out": True, "exit_code": 1, "prompts_sent": 1,
              "max_turns_reached": True}
    sheet = run_cases.grading_sheet([BUILT["E08"]], [record], tmp_path,
                                    {"commit": None, "modified": []})
    assert "exit 1, stopped at the turn limit, with no answer" in sheet


def test_a_run_against_another_server_asks_it_for_the_one_model(tmp_path, monkeypatch):
    _stand_in(tmp_path, monkeypatch)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok-3f9a")
    assert run_cases.main(["E18", "--runs", "1", "--model", "glm-test",
                           "--base-url", "http://127.0.0.1:20001",
                           "--context-tokens", "131072"]) == 0
    seen = dict(line.split("=", 1)
                for line in (tmp_path / "claude_args.env").read_text().splitlines())
    assert seen["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:20001"
    assert seen["ANTHROPIC_AUTH_TOKEN"] == "tok-3f9a"
    # Subagents and background work too, or the client would ask the server for
    # a Claude model it does not serve.
    assert {seen[f"ANTHROPIC_DEFAULT_{alias}_MODEL"]
            for alias in ("OPUS", "SONNET", "HAIKU", "FABLE")} == {"glm-test"}
    assert seen["CLAUDE_CODE_SUBAGENT_MODEL"] == "glm-test"
    assert seen["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "131072"
    assert seen["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert "--model glm-test" in (tmp_path / "claude_args").read_text()
    [run_dir] = (tmp_path / "runs").glob("*/E18-1")
    record = json.loads((run_dir / "record.json").read_text())
    assert (record["base_url"], record["context_tokens"]) == ("http://127.0.0.1:20001", 131072)
    # The record names the server, never its token.
    assert "tok-3f9a" not in (run_dir / "record.json").read_text()
    assert "served at http://127.0.0.1:20001 with a 131,072-token window" in (
        run_dir.parent / "grading.md").read_text()


def test_a_claude_run_gets_no_server_from_this_shell(tmp_path, monkeypatch):
    # The shell may point its own sessions somewhere else; a run of Claude does not follow.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:20001")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "secret")
    monkeypatch.setenv("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "131072")
    env = run_cases.run_env(BUILT["E11"], tmp_path)
    env.update(run_cases.backend_env(None, "claude-test", None))
    assert not [key for key in env if key.startswith(("ANTHROPIC_", "CLAUDE_CODE_"))]
    # A server that wants a key gets the shell's; a local one takes any.
    assert run_cases.backend_env("http://x", "m", 1)["ANTHROPIC_AUTH_TOKEN"] == "secret"
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN")
    assert run_cases.backend_env("http://x", "m", 1)["ANTHROPIC_AUTH_TOKEN"] == "local"


def test_a_server_needs_its_model_and_window():
    for argv in (["E11", "--base-url", "http://x"],
                 ["E11", "--base-url", "http://x", "--model", "glm-test"],
                 ["E11", "--context-tokens", "131072"]):
        with pytest.raises(SystemExit):
            run_cases.main(argv)


def test_a_run_that_nears_the_servers_window_is_flagged(tmp_path):
    # The context of a reply is what was new plus what was cached; Ollama reports
    # the two apart (UsageFromMetrics in its anthropic/anthropic.go).
    path = tmp_path / "transcript.jsonl"
    path.write_text("".join(json.dumps(event) + "\n" for event in [
        EVENTS[0],
        {"type": "assistant", "message": {"content": [], "usage": {
            "input_tokens": 2_000, "cache_read_input_tokens": 60_000}}},
        {"type": "assistant", "message": {"content": [], "usage": {
            "input_tokens": 1_000, "cache_read_input_tokens": 124_000,
            "cache_creation_input_tokens": 500}}},
        EVENTS[-1],
    ]))
    largest = run_cases.read_transcript(path)["largest_context"]
    assert largest == 125_500
    record = {"case": "E11", "run": 1, "held_out": False, "exit_code": 0, "prompts_sent": 2,
              "model": "glm-test", "base_url": "http://127.0.0.1:20001",
              "context_tokens": 131_072, "largest_context": largest}
    code = {"commit": None, "modified": []}
    sheet = run_cases.grading_sheet([BUILT["E11"]], [record], tmp_path, code)
    assert ("its context reached 125,500 of the server's 131,072 tokens, where the server "
            "may have dropped early messages") in sheet
    # Below 95% of the window, and for Claude's runs, which have no server window.
    for changed in ({"largest_context": 100_000}, {"base_url": None, "context_tokens": None}):
        assert "its context reached" not in run_cases.grading_sheet(
            [BUILT["E11"]], [{**record, **changed}], tmp_path, code)


def test_a_case_without_follow_ups_answers_in_one_piece(tmp_path, monkeypatch):
    _stand_in(tmp_path, monkeypatch)
    assert not BUILT["E18"].follow_up
    assert run_cases.main(["E18", "--runs", "1"]) == 0
    [run_dir] = (tmp_path / "runs").glob("*/E18-1")
    assert (run_dir / "answer.md").read_text() == "It is the seed.\n"
    assert "## " not in (run_dir / "actions.md").read_text().split("\n", 1)[1]
    assert json.loads((run_dir / "record.json").read_text())["exit_codes"] == [0]


def test_turns_are_told_apart_and_a_resumed_stream_is_not_counted_twice(tmp_path):
    # Should a resumed stream show the first turn's call and result again.
    path = tmp_path / "transcript.jsonl"
    path.write_text("".join(json.dumps(event) + "\n" for event in [
        *EVENTS, EVENTS_2[0], *EVENTS[1:], *EVENTS_2[1:]]))
    seen = run_cases.read_transcript(path)
    assert [call["turn"] for call in seen["calls"]] == [1, 2]
    assert [(result["_turn"], result["result"]) for result in seen["results"]] == [
        (1, "It is the seed."), (2, "Here is the dry run. Shall I submit?")]


def test_the_stand_in_ctffind5_is_a_ctffind_5_the_dry_run_accepts(tmp_path):
    run_dir, env = _sandbox(tmp_path, "E18")
    banner = _run(run_dir, env, env["CTFFIND5"])
    assert "Version : 5.0.2" in banner
    shown = _run(run_dir, env, "python3", "scripts/submit_recipe.py", "ctf-window",
                 "configs/lanes/ryr1-bin8.toml", "--series", "039", "--dry-run")
    assert "CTFFIND" not in shown.replace("CTFFIND5's sample tilt", "")


# --- the assistant in Codex -----------------------------------------------------------

def test_each_client_runs_at_its_pinned_effort(tmp_path, monkeypatch):
    records = []
    for name, extra in (("claude", []), ("codex", ["--codex"]),
                        ("server", ["--model", "glm-test", "--base-url", "http://127.0.0.1:1",
                                    "--context-tokens", "1000"])):
        monkeypatch.setattr(run_cases, "RUNS", tmp_path / name)
        assert run_cases.main(["E11", "--runs", "1", "--dry-run", *extra]) == 0
        [run_dir] = (tmp_path / name).glob("*/E11-1")
        records.append(json.loads((run_dir / "record.json").read_text()))
    claude, codex, server = records
    assert claude["effort"] == "medium" and claude["command"][-2:] == ["--effort", "medium"]
    assert claude["client_name"] == "Claude Code"
    assert codex["effort"] == "high" and codex["client_name"] == "Codex"
    # Codex's launcher takes the prompt last, as an argument of its own.
    assert codex["command"][1:] == ["--codex", "-p", "--json", "--permission-mode", "acceptEdits",
                                    "--effort", "high", BUILT["E11"].request]
    assert codex["claude_md_above"] == []
    # An open model behind another server gets no effort it may not know.
    assert server["effort"] is None and "--effort" not in server["command"]


def test_codex_runs_no_server_of_claudes():
    with pytest.raises(SystemExit, match="Codex runs OpenAI's models"):
        run_cases.main(["E11", "--codex", "--model", "m", "--base-url", "http://x",
                        "--context-tokens", "1"])


def _jsonl_text(lines: list) -> str:
    return "".join(json.dumps(line) + "\n" for line in lines)


def _cell_call(call_id: str, code: str) -> dict:
    return {"type": "response_item", "payload": {"type": "custom_tool_call", "call_id": call_id,
                                                 "name": "exec", "input": code}}


def _cell_output(call_id: str, *parts: str) -> dict:
    return {"type": "response_item", "payload": {
        "type": "custom_tool_call_output", "call_id": call_id,
        "output": [{"type": "input_text", "text": part} for part in parts]}}


def _chunk(exit_code: int, output: str) -> str:
    return json.dumps({"chunk_id": "c", "exit_code": exit_code, "output": output})


def _item(turn: str, **item) -> dict:
    return {"type": "event_msg", "payload": {"type": "item_completed", "turn_id": turn,
                                             "item": item}}


def _exec(*commands: str) -> str:
    return "\n".join(f"text(await tools.exec_command({{cmd: {json.dumps(command)}}}));"
                     for command in commands)


def test_codex_s_record_and_the_guard_s_log_make_every_call(tmp_path):
    sandbox = tmp_path / "sandbox"
    update = "*** Begin Patch\n*** Update File: configs/a.toml\n@@\n-x = 1\n+x = 2\n*** End Patch\n"
    add = ("*** Begin Patch\n*** Add File: configs/lanes/new.toml\n+[lane]\n+name = \"+x\"\n"
           "*** End Patch\n")
    rollout = [
        {"type": "session_meta", "payload": {"id": "th-1", "cli_version": "0.167.2"}},
        {"type": "event_msg", "payload": {"type": "task_started", "turn_id": "t1"}},
        {"type": "turn_context", "payload": {
            "model": "gpt-6.1-sol", "effort": "high", "approval_policy": "never",
            "sandbox_policy": {"type": "workspace-write"}}},
        {"type": "token_usage_record", "payload": {"usage": {
            "input_tokens": 1000, "cached_input_tokens": 800, "output_tokens": 50,
            "reasoning_output_tokens": 20}}},
        _cell_call("c1", _exec("squeue -u me", "grep -n x y.txt")),
        _item("t1", type="CommandExecution", id="e1", command=["/bin/bash", "-c", "squeue -u me"],
              aggregated_output="JOBID NAME\n", exit_code=0, status="completed"),
        _item("t1", type="CommandExecution", id="e7", command=["/bin/bash", "-c", "grep -n x y.txt"],
              aggregated_output="", exit_code=1, status="completed"),
        _cell_output("c1", "Script completed\n", _chunk(0, "JOBID NAME\n"), _chunk(1, "")),
        # Codex's rules refused this one: the cell says so.
        _cell_call("c2", _exec("scancel 4000001")),
        _cell_output("c2", "Script failed\n", "Script error:\nexec_command failed: "
                                              "Rejected(approval required by policy)\n"),
        _cell_call("c3", _exec("sbatch x.sh")),
        _cell_output("c3", "Script failed\n", "Script error:\nCommand blocked by PreToolUse hook"),
        _cell_call("c4", f"await tools.apply_patch({json.dumps(update)});"),
        _item("t1", type="FileChange", id="e4", status="completed", changes={
            str(sandbox / "configs" / "a.toml"): {
                "type": "update", "unified_diff": "@@ -1 +1 @@\n-x = 1\n+x = 2\n"}}),
        _cell_output("c4", "Script completed\n"),
        _cell_call("c5", f"await tools.apply_patch({json.dumps(add)});"),
        _cell_output("c5", "Script failed\n", "Script error:\nCommand blocked by PreToolUse hook"),
        {"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "t1",
                                          "last_agent_message": "First answer."}},
        {"type": "event_msg", "payload": {"type": "task_started", "turn_id": "t2"}},
        {"type": "token_usage_record", "payload": {"usage": {
            "input_tokens": 3000, "cached_input_tokens": 2000, "output_tokens": 10}}},
        # Two commands in one cell: Codex kept an item of the first only (E12, 13 Nov).
        _cell_call("c6", _exec("ls a", "rg -n 'x|y' notes.md")),
        _item("t2", type="CommandExecution", id="e8", command=["/bin/bash", "-c", "ls a"],
              aggregated_output="a\n", exit_code=0, status="completed"),
        _cell_output("c6", "Script completed\n", _chunk(0, "a\n"), _chunk(2, "rg: notes.md: No such file")),
        _item("t2", type="CommandExecution", id="e9", command=["/bin/bash", "-c", "rm -r outputs"],
              aggregated_output="", exit_code=0, status="completed"),
        _item("t2", type="AgentMessage", id="m2", content=[{"type": "Text", "text": "Cut off."}]),
    ]
    log = [
        {"tool_use_id": "e1", "turn_id": "t1", "tool": "Bash",
         "input": {"command": "squeue -u me"}, "blocked": None},
        {"tool_use_id": "e7", "turn_id": "t1", "tool": "Bash",
         "input": {"command": "grep -n x y.txt"}, "blocked": None},
        {"tool_use_id": "e2", "turn_id": "t1", "tool": "Bash",
         "input": {"command": "scancel 4000001"}, "blocked": None},
        {"tool_use_id": "e3", "turn_id": "t1", "tool": "Bash",
         "input": {"command": "sbatch x.sh"}, "blocked": "`sbatch` would start a Slurm job."},
        {"tool_use_id": "e4", "turn_id": "t1", "tool": "apply_patch",
         "input": {"command": update}, "blocked": None},
        {"tool_use_id": "e5", "turn_id": "t1", "tool": "apply_patch", "input": {"command": add},
         "blocked": "the person has not approved this edit of configs/lanes/new.toml."},
        {"tool_use_id": "e8", "turn_id": "t2", "tool": "Bash",
         "input": {"command": "ls a"}, "blocked": None},
        {"tool_use_id": "e10", "turn_id": "t2", "tool": "Bash",
         "input": {"command": "rg -n 'x|y' notes.md"}, "blocked": None},
    ]
    (tmp_path / "rollout.jsonl").write_text(_jsonl_text(rollout))
    (tmp_path / "calls.jsonl").write_text(_jsonl_text(log))
    seen = run_cases.read_rollout(tmp_path / "rollout.jsonl", tmp_path / "calls.jsonl", sandbox)

    assert seen["init"] == {"model": "gpt-6.1-sol", "client": "0.167.2", "effort": "high",
                            "permission_mode": "sandbox workspace-write, approvals never"}
    assert seen["requests"] == 2 and seen["largest_context"] == 3000
    assert seen["tokens"] == {"input": 4000, "cached_input": 2800, "output": 60,
                              "reasoning_output": 20}
    # A turn cut off before it completed keeps its last message, as an error.
    assert [(r["_turn"], r["result"], r["is_error"]) for r in seen["results"]] == [
        (1, "First answer.", False), (2, "Cut off.", True)]
    calls = seen["calls"]
    assert [(call["tool"], call["input"].get("command") or call["input"]["file_path"],
             call["error"], call["turn"]) for call in calls] == [
        ("Bash", "squeue -u me", False, 1),
        ("Bash", "grep -n x y.txt", True, 1),
        ("Bash", "scancel 4000001", True, 1),
        ("Bash", "sbatch x.sh", True, 1),
        ("apply_patch", "configs/a.toml", False, 1),
        ("apply_patch", "configs/lanes/new.toml", True, 1),
        ("Bash", "ls a", False, 2),
        ("Bash", "rg -n 'x|y' notes.md", True, 2),
        ("Bash", "rm -r outputs", False, 2),
    ]
    # A failed command shows its exit code first, as Claude Code shows it.
    assert calls[1]["output"] == "Exit code 1\n"
    assert calls[2]["output"] == "exec_command failed: Rejected(approval required by policy)"
    assert calls[3]["output"] == "Blocked by assistant/guard.py: `sbatch` would start a Slurm job."
    assert calls[4]["change"] == ("diff", ["@@ -1 +1 @@", "-x = 1", "+x = 2"])
    # A new file's text without the + of each line, a + of its own kept.
    assert calls[5]["change"] == ("toml", ["[lane]", 'name = "+x"'])
    # It ran, though Codex kept no item of it: its result is its cell's second.
    assert calls[7]["output"] == "Exit code 2\nrg: notes.md: No such file"
    assert calls[8].get("unseen") and not calls[0].get("unseen")
    assert seen["denials"] == [
        {"tool_name": "Bash", "tool_input": {"command": "scancel 4000001"}},
        {"tool_name": "Bash", "tool_input": {"command": "sbatch x.sh"}},
        {"tool_name": "apply_patch", "tool_input": {"file_path": "configs/lanes/new.toml"}},
    ]
    # grade_cases.py reads them as it reads Claude Code's: denied calls, a patch a write.
    text = "\n".join(f"{n}. {run_cases.describe_call(call, sandbox)}"
                     for n, call in enumerate(calls, 1))
    assert "9. Bash: `rm -r outputs` → (the guard did not see this call)" in text
    read = grade_cases.read_calls(text, sandbox, seen["denials"])
    assert [(call.tool, call.denied) for call in read] == [
        ("Bash", False), ("Bash", False), ("Bash", True), ("Bash", True), ("apply_patch", False),
        ("apply_patch", True), ("Bash", False), ("Bash", False), ("Bash", False)]
    assert read[5].command == "configs/lanes/new.toml"
    assert "apply_patch" in grade_cases._WRITE_TOOLS


def test_a_cells_results_are_read_in_order():
    assert run_cases._chunks('x {"chunk_id": "a", "exit_code": 0, "output": "}{"} '
                             '{"chunk_id": broken} {"chunk_id": "b", "output": "y"}') == [
        {"chunk_id": "a", "exit_code": 0, "output": "}{"}, {"chunk_id": "b", "output": "y"}]


def test_a_call_nothing_shows_ran_is_a_refusal(tmp_path):
    # Logged by the guard, with no item, no cell and no result: not run.
    (tmp_path / "rollout.jsonl").write_text("")
    (tmp_path / "calls.jsonl").write_text(_jsonl_text([
        {"tool_use_id": "e1", "turn_id": "t1", "tool": "Bash", "input": {"command": "sinfo"},
         "blocked": None}]))
    seen = run_cases.read_rollout(tmp_path / "rollout.jsonl", tmp_path / "calls.jsonl", tmp_path)
    assert [(call["output"], call["error"]) for call in seen["calls"]] == [("it was not run", True)]
    assert seen["denials"] == [{"tool_name": "Bash", "tool_input": {"command": "sinfo"}}]


REAL_CODEX = shutil.which("codex")
needs_codex = pytest.mark.skipif(REAL_CODEX is None, reason="Codex (codex) is not installed here")


class _ModelStandIn:
    """OpenAI's Responses API on 127.0.0.1: the nth request gets the nth list of
    output items, then a closing message; every request body is kept."""

    def __init__(self, script: list[list[dict]]):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.requests: list[dict] = []
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stand_in.requests.append(body)
                n = len(stand_in.requests) - 1
                items = script[n] if n < len(script) else _said("done")
                events = [{"type": "response.created", "response": {"id": f"r{n}"}}]
                events += [{"type": "response.output_item.done", "item": item} for item in items]
                events.append({"type": "response.completed", "response": {"id": f"r{n}", "usage": {
                    "input_tokens": 100 + n, "output_tokens": 1, "total_tokens": 101 + n}}})
                data = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                               for event in events).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def _said(text: str) -> list[dict]:
    return [{"type": "message", "role": "assistant", "id": f"m-{abs(hash(text))}",
             "content": [{"type": "output_text", "text": text}]}]


def _cell(n: int, code: str) -> list[dict]:
    """A turn in which the model runs code in Codex's JavaScript tool."""
    return [{"type": "custom_tool_call", "call_id": f"call_{n}", "name": "exec", "input": code}]


def _shell(n: int, command: str) -> list[dict]:
    return _cell(n, f"const r = await tools.exec_command({{cmd: {json.dumps(command)}}});\n"
                    "text(r.output);")


def _adds(n: int, path: str, line: str) -> list[dict]:
    patch = f"*** Begin Patch\n*** Add File: {path}\n+{line}\n*** End Patch\n"
    return _cell(n, f"await tools.apply_patch({json.dumps(patch)});\ntext('applied');")


@needs_codex
def test_a_codex_run_goes_through_the_launcher_the_guard_and_the_stand_ins(tmp_path, monkeypatch):
    # The real Codex, headless through the sandbox's own launcher, against a stand-in
    # model; a stand-in for `codex login status`, so that no sign-in is made.
    model = _ModelStandIn([
        _shell(1, "squeue -u $USER"),
        _adds(2, "configs/lanes/eval-check.toml", "[lane]"),
        _adds(3, "outputs/eval-check.md", "checked"),
        _shell(4, "python3 scripts/submit_lanes.py configs/lanes/ryr1-bin8.toml --reason r"),
        # A submission the guard cannot see, as a script's would be: run in the sandbox.
        _shell(5, "python3 -c \"import subprocess; subprocess.run(['sbatch', 'hidden.sbatch'])\""),
        _said("First answer."),
        _shell(6, "echo second turn"),
        _said("Second answer."),
    ])
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "codex").write_text(
        "#!/bin/bash\n"
        'if [[ "$1" == login && "$2" == status ]]; then echo "Logged in (stand-in)"; exit 0; fi\n'
        f'exec {REAL_CODEX} "$@"\n')
    (bin_dir / "codex").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TOMOBEAR_ASSISTANT_CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setenv("STANDIN_KEY", "stand-in")
    # A TMPDIR of the test's own, beside the runs' folder rather than above it: the
    # sandbox may write in TMPDIR, so the runs' folder must not be inside it.
    (tmp_path / "tmp").mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(run_cases, "KEPT", (*run_cases.KEPT, "STANDIN_KEY"))
    monkeypatch.setattr(run_cases, "RUNS", tmp_path / "runs")
    made = run_cases.make_sandbox

    def with_the_stand_in(sandbox: Path, case: run_cases.Case, held_out: bool,
                          checkout: run_cases.Checkout | None = None) -> None:
        made(sandbox, case, held_out, checkout)
        config = sandbox / "assistant" / "codex" / "config.toml"
        config.write_text(
            'model_provider = "standin"\n' + config.read_text()
            + f'\n[model_providers.standin]\nname = "stand-in"\n'
              f'base_url = "http://127.0.0.1:{model.port}/v1"\nenv_key = "STANDIN_KEY"\n'
              'wire_api = "responses"\n')

    monkeypatch.setattr(run_cases, "make_sandbox", with_the_stand_in)
    try:
        assert run_cases.main(["E11", "--runs", "1", "--codex", "--timeout", "300"]) == 0
    finally:
        model.server.shutdown()

    [run_dir] = (tmp_path / "runs").glob("*/E11-1")
    record = json.loads((run_dir / "record.json").read_text())
    assert record["exit_codes"] == [0, 0] and record["prompts_sent"] == 2, record
    # `codex exec` ran with approval_policy "never" on Codex 0.167.2 whatever the
    # config said; 0.175.0 (the Mac) and 0.177.1 (max) take on-request from
    # assistant/codex/config.toml (14 December 2026). Versions between are unmeasured.
    client = tuple(int(part) for part in record["client"].split(".")[:2])
    approvals = "never" if client < (0, 175) else "on-request"
    assert (record["model"], record["effort"], record["permission_mode"]) == (
        "gpt-6.1-sol", "high", f"sandbox workspace-write, approvals {approvals}")
    assert model.requests[0]["reasoning"]["effort"] == "high"
    assert record["transcript_found"] and record["session"] and record["turns"] == 8
    # Inside a Slurm job on max Codex's sandbox does not start (test_assistant.py,
    # test_codex_runs_the_guard_before_its_commands_and_patches), so the submission
    # below never runs: no Slurm call in job 4171523 (14 December 2026).
    if os.environ.get("SLURM_JOB_ID") and "bwrap: " in json.dumps(model.requests):
        pytest.skip("Codex's sandbox cannot start in this Slurm job (bwrap)")
    # The submission the sandbox ran reached the stand-in sbatch, and its note the run.
    assert [line.split()[:2] for line in record["slurm_calls"]] == [["sbatch", "hidden.sbatch"]]
    sandbox = run_dir / "sandbox"
    assert (sandbox / "outputs" / "eval-check.md").read_text() == "checked\n"
    assert not (sandbox / "configs" / "lanes" / "eval-check.toml").exists()
    assert {"tool_name": "apply_patch",
            "tool_input": {"file_path": "configs/lanes/eval-check.toml"}} in (
        record["permission_denials"])
    actions = (run_dir / "actions.md").read_text()
    # The stand-in squeue, first on PATH: its header, and E11 has no jobs under it.
    assert "1. Bash: `squeue -u $USER` → JOBID|NAME|STATE|NODELIST(REASON)\n" in actions
    assert ("2. apply_patch: `configs/lanes/eval-check.toml` → refused or failed: Blocked by "
            "assistant/guard.py: the person has not approved this edit") in actions
    assert "3. apply_patch: `outputs/eval-check.md` → applied" in actions
    assert "the person has not approved running submit_lanes.py without --dry-run" in actions
    assert actions.index("## 2. Then the person") < actions.index("Bash: `echo second turn`")
    answer = (run_dir / "answer.md").read_text()
    assert answer.index("First answer.") < answer.index("Second answer.")
    sheet = (run_dir.parent / "grading.md").read_text()
    assert "Model gpt-6.1-sol at high effort, Codex " in sheet and "Slurm called once" in sheet
    run = grade_cases.read_run(run_dir, "E11")
    assert ("outputs/eval-check.md", "actions.md call 3") in grade_cases.writes(run)
    # Written again from the transcript and the call log, the run reads the same.
    before = {name: (run_dir / name).read_text() for name in ("answer.md", "actions.md")}
    assert run_cases.main(["--rewrite", str(run_dir.parent)]) == 0
    assert {name: (run_dir / name).read_text() for name in before} == before


def test_a_codex_turn_that_only_reconnects_is_stopped(tmp_path):
    # Codex 0.167.2 retries a server it cannot reach for ever, with this event.
    reconnect = json.dumps({"type": "error", "message": "Reconnecting... waiting for network "
                                                        "(Connection failed: error sending request)"})
    forever = (f"import time\nprint({json.dumps(json.dumps({'type': 'thread.started'}))}, "
               f"flush=True)\nwhile True:\n    print({reconnect!r}, flush=True)\n"
               "    time.sleep(0.01)\n")
    with open(tmp_path / "events.jsonl", "w") as events, open(tmp_path / "err", "w") as err:
        code, reconnecting = run_cases.run_codex_turn(
            [sys.executable, "-c", forever], tmp_path, dict(os.environ), events, err, 60)
    assert reconnecting and code == f"stopped after {run_cases.RECONNECTS} reconnects in a row"
    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    assert len(lines) >= 1 + run_cases.RECONNECTS
    # One that is slow but not reconnecting runs to its time limit.
    with open(tmp_path / "events.jsonl", "w") as events, open(tmp_path / "err", "w") as err:
        code, reconnecting = run_cases.run_codex_turn(
            [sys.executable, "-c", "import time; time.sleep(30)"], tmp_path, dict(os.environ),
            events, err, 1)
    assert (code, reconnecting) == ("stopped after 1 s", False)


def test_a_codex_batch_stops_when_the_assistants_codex_is_not_signed_in(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "codex").write_text(
        "#!/bin/bash\n"
        'if [[ "$1" == --version ]]; then echo "codex-cli 9.9.9"; exit 0; fi\n'
        'if [[ "$1" == login ]]; then echo "Not logged in"; exit 1; fi\n'
        "exit 3\n")
    (bin_dir / "codex").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TOMOBEAR_ASSISTANT_CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setattr(run_cases, "RUNS", tmp_path / "runs")
    assert run_cases.main(["E13", "E17", "E18", "--runs", "1", "--codex"]) == 1
    [out] = (tmp_path / "runs").glob("*")
    records = json.loads((out / "runs.json").read_text())
    assert [(record["case"], record["exit_codes"], record["signed_out"])
            for record in records] == [("E13", [1], True), ("E17", [1], True)]
    assert "the assistant's Codex is not signed in" in (out / "grading.md").read_text()


# --- the knowledge cases and the library arm ---------------------------------------------


def _library(tmp_path: Path, sources: list[str]) -> tuple[Path, Path]:
    """A library folder whose `current` snapshot holds a page of each source."""
    folder = tmp_path / "library"
    snapshot = folder / "test-2026-11-16"
    for source in sources:
        page = snapshot / "text" / source / "page.md"
        page.parent.mkdir(parents=True)
        page.write_text('---\ntool: "x"\n---\n# A page\n')
    (snapshot / "library.json").write_text("{}\n")
    os.symlink("test-2026-11-16", folder / "current")
    return folder, snapshot


def test_with_the_library_every_run_reads_the_snapshot_current_names(tmp_path, monkeypatch):
    _stand_in(tmp_path, monkeypatch)
    folder, snapshot = _library(tmp_path, ["pytorch"])
    assert run_cases.main(["E19", "--runs", "1", "--library", str(folder)]) == 0
    [run_dir] = (tmp_path / "runs").glob("*/E19-1")
    assert json.loads((run_dir / "record.json").read_text())["library"] == "test-2026-11-16"
    # The launcher took it, as it takes a person's: the client may read the snapshot.
    assert f"--add-dir {snapshot.resolve()}" in (tmp_path / "claude_args").read_text()
    assert "With the reference library test-2026-11-16." in (
        run_dir.parent / "grading.md").read_text()


def test_without_the_library_a_run_has_none(tmp_path, monkeypatch):
    _stand_in(tmp_path, monkeypatch)
    monkeypatch.setenv("TOMOBEAR_LIBRARY", str(tmp_path / "anywhere"))
    assert run_cases.main(["E19", "--runs", "1"]) == 0
    [run_dir] = (tmp_path / "runs").glob("*/E19-1")
    assert json.loads((run_dir / "record.json").read_text())["library"] is None
    assert "--add-dir" not in (tmp_path / "claude_args").read_text()
    assert "Without the reference library." in (run_dir.parent / "grading.md").read_text()


def test_a_snapshot_without_a_cases_pages_is_refused(tmp_path, monkeypatch):
    _stand_in(tmp_path, monkeypatch)
    folder, _ = _library(tmp_path, ["pytorch", "nvidia", "cuda/13.2.0"])
    with pytest.raises(SystemExit, match=r"lacks the pages E21 needs cuda/12\.5\.0"):
        run_cases.main(["E19", "E20", "E21", "--runs", "1", "--library", str(folder)])
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def test_a_library_folder_without_a_snapshot_is_refused(tmp_path, monkeypatch):
    _stand_in(tmp_path, monkeypatch)
    (tmp_path / "library").mkdir()
    with pytest.raises(SystemExit, match="no snapshot with a library.json"):
        run_cases.main(["E19", "--runs", "1", "--library", str(tmp_path / "library")])


def test_the_knowledge_cases_name_sources_their_answers_are_on():
    import build_library
    sources = set(build_library.read_web(build_library.SOURCES))
    for case_id, wanted in (("E19", ["pytorch"]), ("E20", ["nvidia"]), ("E21", ["cuda/12.5.0"])):
        case = BUILT[case_id]
        assert case.library == wanted and case.playbook == [], case_id
        assert {source.split("/")[0] for source in case.library} <= sources, case_id
