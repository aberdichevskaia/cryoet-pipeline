"""The checks scripts/submit_lanes.py makes before it submits: outputs are
overwritten only with --overwrite, every dry run and submission goes into the
project's journal, and the assistant submits only the dry run it showed."""

import json
import os
import re
import sys
import time
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import submit_lanes  # noqa: E402

# Stands in for sbatch: notes the OVERWRITE it was given and its arguments, fails
# on the call SBATCH_FAIL_AT counts to, and otherwise answers with a job id. With
# --test-only it submits nothing and counts nothing: it notes its arguments in
# SBATCH_TESTS and answers as Slurm does, refusing any whose arguments hold
# SBATCH_TEST_REFUSE.
SBATCH = """#!/bin/bash
if [[ " $* " == *" --test-only "* ]]; then
    echo "$*" >> "$SBATCH_TESTS"
    if [[ -n "${SBATCH_TEST_REFUSE:-}" && "$*" == *"$SBATCH_TEST_REFUSE"* ]]; then
        echo "sbatch: error: Batch job submission failed: Invalid partition name specified" >&2
        exit 1
    fi
    echo "sbatch: Job 4242 to start at 2026-11-24T16:00:00 using 8 processors" \
        "on nodes gpu54 in partition cryo5000" >&2
    exit 0
fi
echo "${OVERWRITE:-}|$*" >> "$SBATCH_CALLS"
n=$(wc -l < "$SBATCH_CALLS" | tr -d ' ')
if [[ "$n" == "${SBATCH_FAIL_AT:-0}" ]]; then
    echo "sbatch: error: Batch job submission failed: Invalid qos specification" >&2
    exit 1
fi
echo $((1000 + n))
"""
# Stands in for squeue: fails with SQUEUE_EXIT, and otherwise lists SQUEUE_LINES.
SQUEUE = """#!/bin/bash
if [[ -n "${SQUEUE_EXIT:-}" ]]; then
    echo "squeue: error: Unable to contact slurm controller" >&2
    exit "$SQUEUE_EXIT"
fi
if [[ -n "${SQUEUE_LINES:-}" ]]; then printf '%s\\n' "$SQUEUE_LINES"; fi
"""
# Stands in for CTFFIND: its start-up banner, with FAKE_CTFFIND_VERSION, then
# its first question; it reads nothing and stops.
CTFFIND = """#!/bin/bash
echo "        **   Welcome to Ctffind   **"
echo ""
echo "            Version : ${FAKE_CTFFIND_VERSION:-5.0.2}"
echo "    Library Version : 2.0.0-alpha-295"
echo ""
echo "Input image file name [input.mrc]                  :"
"""
REASON = ["--reason", "Anna asked: rerun TS_A and TS_B"]


@pytest.fixture
def lane(tmp_path, monkeypatch):
    return make_lane(tmp_path, monkeypatch)


def make_lane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """ribo-bin8 moved onto two empty stacks and a project in tmp_path, submitted
    by a person, with sbatch and squeue replaced by SBATCH and SQUEUE."""

    data = tmp_path / "data"
    data.mkdir()
    for series in ("TS_A", "TS_B"):
        (data / f"{series}.mrc").write_bytes(b"")
        (data / f"{series}.mrc.mdoc").write_text("")
    text = (ROOT / "configs" / "lanes" / "ribo-bin8.toml").read_text()
    for pattern, value in (
        (r'^project = ".*"$', f'project = "{tmp_path / "project"}"'),
        (r"^series = \[.*\]$", 'series = ["TS_A", "TS_B"]'),
        (r'^mdoc = ".*"$', f'mdoc = "{data}/{{series}}.mrc.mdoc"'),
        (r'^stack = ".*"$', f'stack = "{data}/{{series}}.mrc"'),
    ):
        text, count = re.subn(pattern, lambda _, v=value: v, text, count=1, flags=re.MULTILINE)
        assert count == 1, f"ribo-bin8.toml has no line {pattern}"
    config = tmp_path / "lane.toml"
    config.write_text(text)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # A CTFFIND 5 ahead of whatever CTFFIND the machine has (MDC's is 4.1.14).
    for name, script in (("sbatch", SBATCH), ("squeue", SQUEUE), ("ctffind5", CTFFIND)):
        (bin_dir / name).write_text(script)
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("SBATCH_CALLS", str(tmp_path / "sbatch_calls"))
    monkeypatch.setenv("SBATCH_TESTS", str(tmp_path / "sbatch_tests"))
    monkeypatch.setenv("PYTOMO_MP_DIR", "/opt/pytom")
    # A person, whatever runs the tests, until a test says otherwise.
    for name in (
        *submit_lanes.CLIENT_VARIABLES, "OVERWRITE", "SBATCH_FAIL_AT", "SQUEUE_EXIT",
        "SQUEUE_LINES", "FAKE_CTFFIND_VERSION", "SBATCH_TEST_REFUSE",
    ):
        monkeypatch.delenv(name, raising=False)
    return config


def _run(capsys, config: Path, *args: str) -> tuple[int, str, str]:
    code = submit_lanes.main([str(config), *args])
    out, err = capsys.readouterr()
    return code, out, err


def _journal(config: Path) -> list[dict]:
    path = config.parent / "project" / submit_lanes.JOURNAL
    return [json.loads(line) for line in path.read_text().splitlines()]


def _overwrite_per_call(config: Path) -> list[str]:
    """The OVERWRITE each sbatch call saw."""
    path = config.parent / "sbatch_calls"
    if not path.exists():
        return []
    return [line.split("|", 1)[0] for line in path.read_text().splitlines()]


def _name_ctffind(lane: Path) -> None:
    """Have the lane name its CTFFIND as "$CTFFIND5", as ribo-mdc and ryr1-bin8 do."""
    text = lane.read_text()
    assert "[executables]\n" in text
    lane.write_text(text.replace("[executables]\n", '[executables]\nctffind = "$CTFFIND5"\n', 1))


def test_overwrite_reaches_the_jobs_only_from_the_flag(lane, capsys):
    assert _run(capsys, lane)[0] == 0
    assert _run(capsys, lane, "--overwrite")[0] == 0
    assert _overwrite_per_call(lane) == ["", "", "1", "1"]


@pytest.mark.parametrize("dry_run", [[], ["--dry-run"]], ids=["submit", "dry-run"])
def test_overwrite_in_the_environment_is_refused(lane, monkeypatch, dry_run):
    # Left in a shell by one rerun, it would overwrite in every later one.
    monkeypatch.setenv("OVERWRITE", "1")
    with pytest.raises(SystemExit, match="give --overwrite"):
        submit_lanes.main([str(lane), *dry_run])
    assert not _overwrite_per_call(lane)


def test_submit_does_not_pass_on_an_inherited_overwrite_either(lane, monkeypatch):
    # For a caller other than main(), which refuses it before this point.
    monkeypatch.setenv("OVERWRITE", "1")
    plan = submit_lanes.plan(tomllib.loads(lane.read_text()), lane)
    submit_lanes.submit(plan, plan.stages, dry_run=False)
    assert _overwrite_per_call(lane) == ["", ""]


def test_the_assistant_submits_the_dry_run_it_showed_and_only_once(lane, capsys, monkeypatch):
    monkeypatch.setenv("CRYOET_ASSISTANT", "test-client 1.0")
    code, _, err = _run(capsys, lane, *REASON)
    assert code == 1 and "no dry run of it is on record" in err

    code, out, _ = _run(capsys, lane, "--dry-run")
    assert code == 0 and "within 30 minutes" in out
    assert _run(capsys, lane, *REASON)[0] == 0
    assert len(_overwrite_per_call(lane)) == 2

    # The same dry run again would queue a second chain on the same series.
    code, _, err = _run(capsys, lane, *REASON)
    assert code == 1 and "it was submitted at" in err
    assert len(_overwrite_per_call(lane)) == 2


def test_a_submission_that_differs_from_its_dry_run_is_refused(lane, capsys, monkeypatch):
    monkeypatch.setenv("CRYOET_ASSISTANT", "test-client 1.0")
    assert _run(capsys, lane, "--dry-run")[0] == 0
    for args, said in (
        (["--overwrite"], "only one of them has --overwrite"),
        (["--from-stage", "gpu"], "the stages differ"),
    ):
        code, _, err = _run(capsys, lane, *args, *REASON)
        assert code == 1 and said in err

    monkeypatch.setenv("PYTOMO_MP_DIR", "/elsewhere/pytom")
    code, _, err = _run(capsys, lane, *REASON)
    assert code == 1 and "$PYTOMO_MP_DIR differs" in err
    monkeypatch.setenv("PYTOMO_MP_DIR", "/opt/pytom")

    lane.write_text(lane.read_text() + "# edited after the dry run\n")
    code, _, err = _run(capsys, lane, *REASON)
    assert code == 1 and "the config file has changed" in err
    assert not _overwrite_per_call(lane)


def test_a_stale_a_foreign_or_a_failing_dry_run_does_not_count(lane, capsys, monkeypatch):
    monkeypatch.setenv("CRYOET_ASSISTANT", "test-client 1.0")
    path = lane.parent / "project" / submit_lanes.JOURNAL

    def edit_last_entry(**fields):
        rows = _journal(lane)
        rows[-1].update(fields)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    _run(capsys, lane, "--dry-run")
    edit_last_entry(at=(datetime.now(UTC) - timedelta(minutes=31)).isoformat(timespec="seconds"))
    code, _, err = _run(capsys, lane, *REASON)
    assert code == 1 and "31 minutes old" in err

    _run(capsys, lane, "--dry-run")
    edit_last_entry(user="someone-else")
    code, _, err = _run(capsys, lane, *REASON)
    assert code == 1 and "was someone-else's" in err

    # A dry run that would have been refused is not one to agree to, even after
    # what it found has been put right.
    stack = lane.parent / "data" / "TS_B.mrc"
    stack.unlink()
    assert "once the problems above are resolved" in _run(capsys, lane, "--dry-run")[1]
    stack.write_bytes(b"")
    code, _, err = _run(capsys, lane, *REASON)
    assert code == 1 and "found problems" in err
    assert not _overwrite_per_call(lane)


def test_the_assistant_says_why(lane, monkeypatch):
    monkeypatch.setenv("AI_AGENT", "some-client_1-0_agent")
    with pytest.raises(SystemExit, match="needs --reason"):
        submit_lanes.main([str(lane)])
    assert not _overwrite_per_call(lane)


def test_a_codex_session_is_held_to_the_gate_and_named_in_the_journal(lane, capsys, monkeypatch):
    # Codex sets CODEX_THREAD_ID in every command it runs, with or without the launcher.
    monkeypatch.setenv("CODEX_THREAD_ID", "01a1d045-3fd9-7721-bd8a-0f3b0a576f50")
    with pytest.raises(SystemExit, match="needs --reason"):
        submit_lanes.main([str(lane)])
    _run(capsys, lane, "--dry-run")
    assert _run(capsys, lane, *REASON)[0] == 0
    _, submitted, _ = _journal(lane)
    assert submitted["assistant"] is True
    assert submitted["client"] == {"CODEX_THREAD_ID": "01a1d045-3fd9-7721-bd8a-0f3b0a576f50"}


def test_the_journal_says_what_was_shown_and_submitted_and_by_whom(lane, capsys, monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "session-1")
    monkeypatch.setenv("CRYOET_ASSISTANT_MODEL", "model-x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-for-the-journal")
    _run(capsys, lane, "--dry-run")
    assert _run(capsys, lane, *REASON)[0] == 0

    shown, submitted, result = _journal(lane)
    assert [shown["event"], submitted["event"], result["event"]] == [
        "dry-run", "submit", "submitted",
    ]
    assert shown["plan"] == submitted["plan"]
    assert submitted["reason"] == REASON[1]
    assert submitted["config_text"] == lane.read_text()
    assert submitted["assistant"] is True
    assert submitted["client"] == {
        "CLAUDECODE": "1",
        "CLAUDE_CODE_SESSION_ID": "session-1",
        "CRYOET_ASSISTANT_MODEL": "model-x",
    }
    assert result["id"] == submitted["id"]
    assert result["jobs"] == {"cpu": "1001", "gpu": "1002"}
    assert result["series"] == ["TS_A", "TS_B"]
    assert "not-for-the-journal" not in (lane.parent / "project" / submit_lanes.JOURNAL).read_text()


def test_a_config_copy_is_journaled_with_its_difference_from_the_lane_file(tmp_path):
    source = ROOT / "configs" / "lanes" / "ribo-bin8.toml"
    text = source.read_text() + "# one series only\n"
    cfg = tomllib.loads(text)
    diff = submit_lanes.config_diff(cfg, tmp_path / "copy.toml", text)
    assert diff["from"] == "configs/lanes/ribo-bin8.toml"
    assert "+# one series only" in diff["diff"]
    # A lane file itself is identified by the commit instead.
    assert submit_lanes.config_diff(cfg, source, text) is None


def test_a_refused_stage_is_journaled_with_the_jobs_already_queued(lane, capsys, monkeypatch):
    monkeypatch.setenv("SBATCH_FAIL_AT", "2")
    code, _, err = _run(capsys, lane)
    assert code == 1
    assert "Invalid qos" in err and "scancel 1001" in err
    failed = _journal(lane)[-1]
    assert failed["event"] == "submit-failed"
    assert failed["jobs"] == {"cpu": "1001"}


def test_overwrite_lists_the_recorded_runs_it_may_replace(lane, capsys):
    project = lane.parent / "project"
    project.mkdir()
    rows = [
        # This lane's own run of a labelled step.
        {"series": "TS_A", "step": "reconstruct-tomogram", "variant": "bin8", "exit_code": 0},
        # A shared step, whichever lane ran it, and whether or not it finished.
        {"series": "TS_B", "step": "align-tilt-series", "variant": "bin4", "exit_code": 1},
        # Another lane's run of a labelled step is not this lane's to replace.
        {"series": "TS_B", "step": "pick-particles", "variant": "bin4", "exit_code": 0},
    ]
    (project / "step_timings.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    code, out, _ = _run(capsys, lane, "--dry-run", "--overwrite")
    assert code == 0
    assert "OVERWRITE='1'" in out
    listed = out.split("may replace what these recorded runs wrote:\n")[1].splitlines()[:3]
    assert listed[:2] == ["    TS_A: reconstruct-tomogram", "    TS_B: align-tilt-series"]
    assert not listed[2].startswith("    ")


def test_a_series_that_a_queued_job_of_the_project_works_on_is_refused(lane, capsys, monkeypatch):
    assert _run(capsys, lane)[0] == 0  # jobs 1001 and 1002, on TS_A and TS_B
    monkeypatch.setenv("SQUEUE_LINES", "1001|project-cpu|RUNNING\n1002|project-gpu|PENDING")

    code, _, err = _run(capsys, lane, "--dry-run")
    assert code == 0
    assert "would refuse" in err
    assert "job 1001 (project-cpu, running) works on TS_A, TS_B" in err
    assert "job 1002 (project-gpu, pending) works on TS_A, TS_B" in err

    code, _, err = _run(capsys, lane)
    assert code == 1 and "refused" in err
    assert len(_overwrite_per_call(lane)) == 2  # nothing more was submitted


def test_a_jobs_series_come_from_the_journal_then_its_log_then_its_name(lane, tmp_path):
    plan = submit_lanes.plan(tomllib.loads(lane.read_text()), lane)
    project = tmp_path / "project"
    project.mkdir()
    journal = [
        {"event": "submitted", "jobs": {"cpu": "2001"}, "series": ["TS_B"]},
        {"event": "submitted", "jobs": {"cpu": "2002"}, "series": ["TS_C"]},
    ]
    (project / submit_lanes.JOURNAL).write_text("".join(json.dumps(row) + "\n" for row in journal))
    logs = {
        # A recipe's header names series and project on one line.
        "slurm-ctf-window-3001.log": f"job x\nseries    TS_A in {project}\n\n",
        "slurm-pick-ablation-3002_1.log": "series    TS_A in /elsewhere/project\n",
        "slurm-null-4001.log": f"project     {project}   config c\nseries      TS_C\n",
        # The header ends at its blank line; what comes after is not its series.
        "slurm-avg-4002.log": f"project     {project}   variant bin8\n\nseries 039: 12\n",
    }
    for name, text in logs.items():
        (tmp_path / name).write_text(text)
    queued = [
        ("2001", "project-cpu"), ("2002", "project-cpu"), ("3001", "ctf-window"),
        ("3002_1", "pick-ablation"), ("4001", "null"), ("4002", "avg"),
        ("5001", "project-gpu"), ("5002", "other-gpu"),
    ]
    jobs = [{"id": id, "name": name, "state": "RUNNING"} for id, name in queued]

    found = submit_lanes.busy({}, plan, jobs, root=tmp_path)
    assert [problem.split(" (")[0] for problem in found] == [
        "job 2001", "job 3001", "job 4002", "job 5001",
    ]
    assert "works on TS_B," in found[0] and "works on TS_A," in found[1]
    assert all("may be any of them" in problem for problem in found[2:])



def test_an_mra_run_beside_an_mra_job_of_another_run_is_no_problem(lane, tmp_path):
    """The one exception the assistant makes to two jobs on a series
    (assistant/instructions.md): an MRA-only submission is not held up by an MRA job
    of another run, and is by an MRA job of the same run or a job that writes the
    series' files; a lane that runs steps waits for an MRA job."""
    plan = submit_lanes.plan(tomllib.loads(lane.read_text()), lane)
    project = tmp_path / "project"
    project.mkdir()
    run = "project/mra/bin8-ssn"
    journal = [
        {"event": "submit", "id": "a",
         "plan": {"stages": [{"name": "mra", "kind": "mra"}], "mra": {"run": run}}},
        {"event": "submitted", "id": "a", "jobs": {"mra": "7001"}, "series": ["TS_A"]},
        {"event": "submitted", "id": "b", "jobs": {"cpu": "7002"}, "series": ["TS_A"]},
    ]
    (project / submit_lanes.JOURNAL).write_text("".join(json.dumps(row) + "\n" for row in journal))
    mra = [{"id": "7001", "name": "project-mra", "state": "RUNNING"}]
    cpu = [{"id": "7002", "name": "project-cpu", "state": "RUNNING"}]

    assert submit_lanes.busy({}, plan, mra, root=tmp_path,
                             reading="project/mra/bin8-ssn-c1-local") == []
    (same,) = submit_lanes.busy({}, plan, mra, root=tmp_path, reading=run)
    assert "one job at a time on a run" in same
    (steps,) = submit_lanes.busy({}, plan, mra, root=tmp_path)
    assert "would run steps on them" in steps
    (writing,) = submit_lanes.busy({}, plan, cpu, root=tmp_path, reading=run)
    assert "whose particles" in writing


def test_a_job_of_another_project_or_another_clone_is_not_this_projects(lane, tmp_path):
    """On cryoem.se on 3 December 2026 job ryr1-tutorial-2-mra, the MRA of
    outputs/ryr1-tutorial-2, was taken for a job of outputs/ryr1-tutorial: the log of
    a lane's MRA names its project in a line nothing read, and the job's name begins
    with the other project folder's name."""
    plan = submit_lanes.plan(tomllib.loads(lane.read_text()), lane)
    project = tmp_path / "project"
    project.mkdir()
    other = tmp_path / "project-2"
    other.mkdir()
    (other / submit_lanes.JOURNAL).write_text("")
    # The header line as mra_port_run.sbatch writes it for a lane's MRA.
    (echo,) = [line for line in (ROOT / "scripts" / "mra_port_run.sbatch").read_text().splitlines()
               if "its [mra]" in line]
    template = echo.strip().removeprefix('echo "').removesuffix('"')
    def mra_log(source: Path, series: str) -> str:
        line = (template.replace("$CONFIG", "lane.toml").replace("$SOURCE", str(source))
                .replace("$SERIES", series))
        return f"lock        a.lock, held by this job to its end\nnode        gpu54\n{line}\n"
    (tmp_path / "slurm-project-2-mra-8001.log").write_text(mra_log(other, "TS_A TS_B"))
    (tmp_path / "slurm-project-mra-8002.log").write_text(mra_log(project, "TS_A"))
    clone = tmp_path / "clone-2"
    clone.mkdir()
    queued = [
        ("8001", "project-2-mra", None),          # its log names project-2
        ("8002", "project-mra", None),            # its log names this project
        ("8003", "project-2-gpu", None),          # no log yet; project-2 has its name
        ("8004", "project-gpu", str(clone)),      # no log here; sent from another clone
        ("8005", "project-gpu", str(tmp_path)),   # no log yet; sent from this clone
        ("8006", "project-gpu", None),            # no log yet; Slurm said not where from
    ]
    jobs = [{"id": id, "name": name, "state": "PENDING", **({"workdir": where} if where else {})}
            for id, name, where in queued]

    found = submit_lanes.busy({}, plan, jobs, root=tmp_path)
    assert [problem.split(" (")[0] for problem in found] == ["job 8002", "job 8005", "job 8006"]
    assert "works on TS_A," in found[0]

    # Without a project beside it to have the name, one that begins with this
    # project's counts as this project's.
    (other / submit_lanes.JOURNAL).unlink()
    found = submit_lanes.busy({}, plan, jobs, root=tmp_path)
    assert "job 8003" in [problem.split(" (")[0] for problem in found]


def test_squeue_says_where_each_job_was_submitted_from(lane, monkeypatch):
    monkeypatch.setenv("SQUEUE_LINES", "1|a-cpu|RUNNING|/x/clone\n2|a-gpu|PENDING|(null)\n"
                                       "3|a-mra|PENDING")
    assert submit_lanes.queued_jobs() == [
        {"id": "1", "name": "a-cpu", "state": "RUNNING", "workdir": "/x/clone"},
        {"id": "2", "name": "a-gpu", "state": "PENDING"},
        {"id": "3", "name": "a-mra", "state": "PENDING"},
    ]


def _course_lane(name: str, project: Path) -> tuple[Path, dict, submit_lanes.Plan]:
    """A Stockholm tutorial lane, moved onto a project in tmp_path."""
    text = (ROOT / "docs" / "tutorials" / "ryr1" / name).read_text()
    text, count = re.subn(r'^project = ".*"$', f'project = "{project}"', text, count=1,
                          flags=re.MULTILINE)
    assert count == 1
    path = project.parent / name
    path.write_text(text)
    cfg = tomllib.loads(text)
    return path, cfg, submit_lanes.plan(cfg, path)


def _journaled(path: Path, cfg: dict, stage: str, start: str, until: str, job: str,
               mra: str | None = None) -> list[dict]:
    """The journal entries of one job of a lane submitted with the file as it is."""
    plan = {"project": cfg["run"]["project"], "series": cfg["run"]["series"],
            "stages": [{"name": stage, "from": start, "until": until,
                        **({"kind": "mra"} if mra else {})}]}
    if mra:
        plan["mra"] = {"run": mra, "label": cfg["lane"]["variant"]}
    return [
        {"event": "submit", "id": f"s{job}", "config": str(path), "config_text": path.read_text(),
         "plan": plan},
        {"event": "submitted", "id": f"s{job}", "jobs": {stage: job}, "series": plan["series"]},
    ]


def test_a_branch_and_the_mra_of_another_branch_need_not_wait_for_each_other(tmp_path):
    """Steps that all write under labels of their own change nothing an MRA job
    reads whose particles neither carry those labels nor descend from them: on
    3 December 2026 the course's AreTomo2 branch of 161 waited for the MRA of the
    bead-aligned lane, although nothing it writes is read there."""
    project = tmp_path / "project"
    project.mkdir()
    main, main_cfg, main_plan = _course_lane("ryr1-tutorial-stockholm.toml", project)
    branch, branch_cfg, branch_plan = _course_lane("ryr1-tutorial-stockholm-161-aretomo.toml",
                                                   project)
    run = f"{project}/mra/bin8-ssn-g17"
    journal = [
        *_journaled(main, main_cfg, "mra", "mra", "mra", "9001", mra=run),
        *_journaled(branch, branch_cfg, "cpu-aretomo", "build-ctf-stack",
                    "reconstruct-tomogram", "9002"),
        *_journaled(main, main_cfg, "gpu", "segment-tomogram", "extract-particles", "9003"),
        *_journaled(branch, branch_cfg, "mra", "mra", "mra", "9004", mra=f"{project}/mra/b"),
    ]
    (project / submit_lanes.JOURNAL).write_text("".join(json.dumps(row) + "\n" for row in journal))
    def job(id: str, name: str) -> list[dict]:
        return [{"id": id, "name": name, "state": "RUNNING"}]
    def written(cfg: dict, start: str, until: str) -> frozenset[str] | None:
        return submit_lanes.labels_written(cfg, str(project), ["161"], [(start, until)])

    # The branch from its own alignment to its tomogram, beside the lane's MRA.
    own = written(branch_cfg, "fine-align-tilt-series", "reconstruct-tomogram")
    assert own == {"aretomo", "bin8-aretomo"}
    beside: list[str] = []
    assert submit_lanes.busy(branch_cfg, branch_plan, job("9001", "project-mra"),
                             root=tmp_path, writes=own, beside=beside) == []
    assert beside == [
        f"job 9001 (project-mra, running), the MRA run {run}: its particles carry or descend "
        "from bin8, and these steps write only under aretomo, bin8-aretomo"
    ]
    # Steps every lane shares, the branch's motion correction among them, wait.
    assert written(branch_cfg, "prepare-tilt-series", "fine-align-tilt-series") is None
    (shared,) = submit_lanes.busy(branch_cfg, branch_plan, job("9001", "project-mra"),
                                  root=tmp_path, writes=None)
    assert "would run steps on them" in shared
    # So do the lane's own steps under the particles' label, and the branch's
    # alignment beside the branch's MRA, whose particles descend from it.
    assert written(main_cfg, "segment-tomogram", "extract-particles") == {"bin8"}
    assert submit_lanes.busy(main_cfg, main_plan, job("9001", "project-mra"), root=tmp_path,
                             writes=frozenset({"bin8"}))
    assert submit_lanes.busy(branch_cfg, branch_plan, job("9004", "project-mra"),
                             root=tmp_path, writes=frozenset({"aretomo"}))

    # The other way round: the lane's MRA beside the branch's steps, while the
    # branch's file is as it was submitted, since its job reads it when it starts.
    reading = f"{project}/mra/bin8-ssn-c1"
    beside = []
    assert submit_lanes.busy(main_cfg, main_plan, job("9002", "project-cpu-aretomo"),
                             root=tmp_path, reading=reading, beside=beside) == []
    assert beside == [
        "job 9002 (project-cpu-aretomo, running): it writes only under aretomo, bin8-aretomo, "
        "and the particles this lane reads carry or descend from bin8"
    ]
    (gpu,) = submit_lanes.busy(main_cfg, main_plan, job("9003", "project-gpu"), root=tmp_path,
                               reading=reading)
    assert "whose particles this lane reads" in gpu
    branch.write_text(branch.read_text() + "\n# changed after it was submitted\n")
    (changed,) = submit_lanes.busy(main_cfg, main_plan, job("9002", "project-cpu-aretomo"),
                                   root=tmp_path, reading=reading)
    assert "whose particles this lane reads" in changed

    # Decoys come from another lane, whose labels the config does not say.
    assert submit_lanes.particles_lineage(
        {**main_cfg, "mra": {"decoy_label": "decoys"}}, str(project), ["161"]) is None


def test_a_membrane_filter_s_label_is_one_the_particles_descend_from():
    """filter-picks writes the kept picks under a label of their own and
    extraction cuts them into particles under the lane's: the busy check has to
    know both, or a job rewriting the filtered picks would not wait for an MRA
    reading their particles."""
    cfg = tomllib.loads(
        (ROOT / "docs" / "tutorials" / "ryr1" / "ryr1-tutorial.toml").read_text()
    )
    cfg["membrane_filter"] = {"normal_angle_deg": 0}
    project = "outputs/p"

    assert submit_lanes.labels_written(
        cfg, project, ["161"], [("filter-picks", "filter-picks")]
    ) == {"bin8-membrane"}
    assert submit_lanes.labels_written(
        cfg, project, ["161"], [("filter-picks", "extract-particles")]
    ) == {"bin8-membrane", "bin8"}
    assert "bin8-membrane" in submit_lanes.particles_lineage(cfg, project, ["161"])


def test_a_dry_run_names_the_jobs_it_need_not_wait_for(lane, capsys, monkeypatch):
    project = lane.parent / "project"
    project.mkdir()
    text, count = re.subn(r'^variant = "bin8"', 'variant = "bin8-b"\nalignment_variant = "b"',
                          lane.read_text(), count=1, flags=re.MULTILINE)
    assert count == 1
    branch = lane.parent / "branch.toml"
    branch.write_text(text)
    run = f"{project}/mra/bin8-a"
    journal = _journaled(lane, tomllib.loads(lane.read_text()), "mra", "mra", "mra", "9001",
                         mra=run)
    (project / submit_lanes.JOURNAL).write_text("".join(json.dumps(row) + "\n" for row in journal))
    monkeypatch.setenv("SQUEUE_LINES", "9001|project-mra|RUNNING")

    code, out, err = _run(capsys, branch, "--from-stage", "gpu", "--dry-run")
    assert code == 0 and "would refuse" not in err
    assert ("  not waiting for these jobs, which neither read what it writes nor write what it "
            "reads:\n    job 9001 (project-mra, running), the MRA run " + run) in out
    # Its cpu stage imports the stack again, which every lane of the project shares.
    code, out, err = _run(capsys, branch, "--dry-run")
    assert f"would refuse: {branch}: job 9001 (project-mra, running) is the MRA run {run}" in err
    assert "not waiting for" not in out


def test_a_squeue_that_fails_is_a_problem_and_a_missing_one_a_note(
    lane, tmp_path, capsys, monkeypatch
):
    monkeypatch.setenv("SQUEUE_EXIT", "1")
    code, _, err = _run(capsys, lane, "--dry-run")
    assert code == 0
    assert "would refuse" in err and "Unable to contact slurm controller" in err
    assert _run(capsys, lane)[0] == 1
    assert not _overwrite_per_call(lane)

    # No Slurm here, as on a laptop: a dry run says what it could not check.
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    code, _, err = _run(capsys, lane, "--dry-run")
    assert code == 0
    assert "no squeue here" in err and "would refuse" not in err
    assert "not checked whether Slurm takes the stages' resources: no sbatch here" in err


def test_a_ctffind_4_that_estimate_ctf_would_find_is_refused(lane, capsys, monkeypatch):
    # MDC's ctffind on PATH is CTFFIND 4.1.14 (ribo-mdc job 3781480, 2026-10-28).
    monkeypatch.setenv("FAKE_CTFFIND_VERSION", "4.1.14")
    found = lane.parent / "bin" / "ctffind5"
    code, _, err = _run(capsys, lane, "--dry-run")
    assert code == 0
    assert f"would refuse: {lane}: estimate-ctf would run {found}, which is CTFFIND 4.1.14" in err
    code, _, err = _run(capsys, lane)
    assert code == 1 and "which is CTFFIND 4.1.14" in err
    assert not _overwrite_per_call(lane)


def test_a_lane_that_fits_no_ctf_is_not_asked(lane, capsys, monkeypatch):
    monkeypatch.setenv("FAKE_CTFFIND_VERSION", "4.1.14")
    # The GPU stage fits no CTF, so neither PATH's CTFFIND nor a named one matters.
    assert "CTFFIND" not in _run(capsys, lane, "--from-stage", "gpu", "--dry-run")[2]
    _name_ctffind(lane)
    monkeypatch.setenv("CTFFIND5", "/opt/ctffind5")
    assert "CTFFIND" not in _run(capsys, lane, "--from-stage", "gpu", "--dry-run")[2]


def test_a_ctffind_that_is_missing_or_silent_is_noted_not_refused(
    lane, capsys, monkeypatch, tmp_path
):
    (tmp_path / "bin" / "ctffind5").unlink()
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path / "bin"), "/usr/bin", "/bin"]))
    code, _, err = _run(capsys, lane, "--dry-run")
    assert code == 0 and "refuse" not in err
    assert "neither ctffind5 nor ctffind is on PATH here" in err

    # One that prints nothing and waits is stopped after the probe's time.
    silent = tmp_path / "bin" / "ctffind"
    silent.write_text("#!/bin/bash\nexec sleep 30\n")
    silent.chmod(0o755)
    monkeypatch.setattr(submit_lanes, "CTFFIND_PROBE_SECONDS", 0.3)
    started = time.monotonic()
    code, _, err = _run(capsys, lane, "--dry-run")
    assert time.monotonic() - started < 10
    assert code == 0 and "refuse" not in err
    assert f"not checked which CTFFIND {silent} is: it printed no version within 0.3 s" in err


def test_a_ctffind_that_keeps_asking_is_read_and_stopped(tmp_path):
    asking = tmp_path / "ctffind"
    asking.write_text(
        '#!/bin/bash\necho "            Version : 4.1.14"\n'
        'while true; do echo "Input image file name [input.mrc] :"; done\n'
    )
    asking.chmod(0o755)
    started = time.monotonic()
    assert submit_lanes.ctffind_version(str(asking)) == "4.1.14"
    assert time.monotonic() - started < 5


def test_the_banner_is_read_as_the_ctf_backend_reads_it():
    from cryoet_pipeline.backends.ctf import ctffind_version

    for banner in (
        "**   Welcome to Ctffind   **\n    Library Version : 2.0.0-alpha\n"
        "            Version : 5.0.2\n",
        "**   Welcome to Ctffind   **\n            Version : 4.1.14\n",
        "no banner here",
    ):
        mine = submit_lanes._CTFFIND_VERSION.search(banner)
        assert (mine["version"] if mine else None) == ctffind_version(banner)


def test_ctffind5_is_taken_before_ctffind_as_the_backend_takes_it(lane, capsys, tmp_path):
    older = tmp_path / "bin" / "ctffind"
    older.write_text('#!/bin/bash\necho "            Version : 4.1.14"\n')
    older.chmod(0o755)
    assert "CTFFIND" not in _run(capsys, lane, "--dry-run")[2]


def test_a_named_ctffind_that_is_a_directory_is_refused_with_the_program_in_it(
    lane, capsys, monkeypatch, tmp_path
):
    # ribo-mdc's cpu job 3789938 (2026-10-29) was given CTFFIND5 as the directory
    # CTFFIND 5 is installed in, and stopped at estimate-ctf after the queue wait.
    install = tmp_path / "ctffind-5.0.2"
    program = install / "cisTEM" / "bin" / "ctffind"
    program.parent.mkdir(parents=True)
    program.write_text(CTFFIND)
    program.chmod(0o755)
    _name_ctffind(lane)
    monkeypatch.setenv("CTFFIND5", str(install))
    code, _, err = _run(capsys, lane, "--dry-run")
    assert code == 0
    assert (
        f'would refuse: {lane}: [executables] ctffind "$CTFFIND5": {install} is a directory, '
        "and estimate-ctf would stop on it; name the CTFFIND program in it instead, such as "
        f"{program}\n"
    ) in err
    code, _, err = _run(capsys, lane)
    assert code == 1 and f"{install} is a directory" in err
    assert not _overwrite_per_call(lane)

    # Named itself, the program is taken.
    monkeypatch.setenv("CTFFIND5", str(program))
    assert "CTFFIND" not in _run(capsys, lane, "--dry-run")[2]

    # A directory with no CTFFIND where installs put one is refused all the same.
    program.unlink()
    monkeypatch.setenv("CTFFIND5", str(install))
    code, _, err = _run(capsys, lane, "--dry-run")
    assert f"{install} is a directory" in err and "such as" not in err


def test_a_named_ctffind_that_is_missing_or_not_executable_is_refused(
    lane, capsys, monkeypatch, tmp_path
):
    _name_ctffind(lane)
    missing = tmp_path / "ctffind-5.0.2" / "ctffind"
    monkeypatch.setenv("CTFFIND5", str(missing))
    code, _, err = _run(capsys, lane, "--dry-run")
    assert code == 0
    assert f'would refuse: {lane}: [executables] ctffind "$CTFFIND5": no file {missing},' in err
    assert _run(capsys, lane)[0] == 1

    unrunnable = tmp_path / "ctffind"
    unrunnable.write_text(CTFFIND)
    unrunnable.chmod(0o644)
    monkeypatch.setenv("CTFFIND5", str(unrunnable))
    code, _, err = _run(capsys, lane, "--dry-run")
    assert code == 0
    assert (
        f'would refuse: {lane}: [executables] ctffind "$CTFFIND5": {unrunnable} is not executable,'
    ) in err
    assert _run(capsys, lane)[0] == 1
    assert not _overwrite_per_call(lane)


def test_a_named_ctffind_4_is_refused_and_a_named_ctffind_5_taken(
    lane, capsys, monkeypatch, tmp_path
):
    # The CTFFIND the lane names is asked, not the CTFFIND 4.1.14 that MDC has on PATH.
    (tmp_path / "bin" / "ctffind5").write_text('#!/bin/bash\necho "            Version : 4.1.14"\n')
    named = tmp_path / "ctffind-5.0.2" / "ctffind"
    named.parent.mkdir()
    named.write_text(CTFFIND)
    named.chmod(0o755)
    _name_ctffind(lane)
    monkeypatch.setenv("CTFFIND5", str(named))
    assert "CTFFIND" not in _run(capsys, lane, "--dry-run")[2]

    monkeypatch.setenv("FAKE_CTFFIND_VERSION", "4.1.14")
    code, _, err = _run(capsys, lane, "--dry-run")
    assert code == 0
    assert (
        f'would refuse: {lane}: [executables] ctffind "$CTFFIND5": {named} is CTFFIND 4.1.14,'
    ) in err
    code, _, err = _run(capsys, lane)
    assert code == 1 and f"{named} is CTFFIND 4.1.14" in err
    assert not _overwrite_per_call(lane)


def test_a_named_ctffind_that_states_no_version_is_noted_not_refused(
    lane, capsys, monkeypatch, tmp_path
):
    silent = tmp_path / "ctffind"
    silent.write_text("#!/bin/bash\nexec sleep 30\n")
    silent.chmod(0o755)
    _name_ctffind(lane)
    monkeypatch.setenv("CTFFIND5", str(silent))
    monkeypatch.setattr(submit_lanes, "CTFFIND_PROBE_SECONDS", 0.3)
    code, _, err = _run(capsys, lane, "--dry-run")
    assert code == 0 and "refuse" not in err
    assert f"not checked which CTFFIND {silent} is: it printed no version within 0.3 s" in err


def test_a_named_ctffind_whose_variable_is_not_set_is_refused_once(lane, capsys, monkeypatch):
    _name_ctffind(lane)
    monkeypatch.delenv("CTFFIND5", raising=False)
    code, _, err = _run(capsys, lane, "--dry-run")
    assert code == 0
    assert f"would refuse: {lane}: $CTFFIND5 is not set (used by stage 'cpu')" in err
    assert "[executables] ctffind" not in err


@pytest.mark.parametrize("dry_run", [[], ["--dry-run"]], ids=["submit", "dry-run"])
def test_unset_variables_are_followed_once_by_where_they_come_from(
        lane, capsys, monkeypatch, dry_run):
    # "$X is not set" alone was read as "X is not installed" on a first dry run on max.
    _name_ctffind(lane)
    monkeypatch.delenv("CTFFIND5", raising=False)
    monkeypatch.delenv("PYTOMO_MP_DIR")
    code, _, err = _run(capsys, lane, *dry_run)
    assert code == (0 if dry_run else 1)
    assert "$CTFFIND5 is not set" in err and "$PYTOMO_MP_DIR is not set" in err
    assert err.count(submit_lanes.UNSET_HINT) == 1
    assert "cryoet-tools.sh" in submit_lanes.UNSET_HINT
    assert not _overwrite_per_call(lane)


def test_no_word_on_variables_when_every_one_is_set(lane, capsys, monkeypatch):
    _name_ctffind(lane)
    monkeypatch.setenv("CTFFIND5", str(lane.parent / "bin" / "ctffind5"))
    code, _, err = _run(capsys, lane, "--dry-run")
    assert code == 0 and "refuse" not in err
    assert submit_lanes.UNSET_HINT not in err


# --- Combinations that have not run on real data -----------------------------------

UNTRIED = "has not run on real data yet"


def test_a_lane_of_a_combination_that_has_run_gets_no_warning(lane, capsys):
    code, out, _ = _run(capsys, lane, "--dry-run")
    assert code == 0
    assert UNTRIED not in out


def test_a_lane_of_an_untried_combination_is_warned_on_its_dry_run_and_its_submission(
        lane, capsys):
    # ribo-bin8's stacks, aligned on beads instead of patches: stack + beads.
    text = lane.read_text()
    for old, new in (('seed_backend = "imod-patch-seed"', 'seed_backend = "imod-autofidseed"'),
                     ('track_backend = "imod-patch-track"', 'track_backend = "imod-beadtrack"')):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    lane.write_text(text)

    code, out, err = _run(capsys, lane, "--dry-run")
    assert code == 0, err
    warning = ("  warning: stack + beads, no membranes has not run on real data yet, so this "
               "lane is the first")
    # Right under the lane's own line, before its jobs.
    lines = out.splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith(f"# {lane}:"))
    assert lines[header + 1].startswith(warning)
    code, out, err = _run(capsys, lane)
    assert code == 0, err
    assert warning in out


def test_the_combinations_that_have_run_are_the_ones_pipeline_map_lists():
    text = (ROOT / "docs" / "agent" / "pipeline_map.md").read_text()
    start = text.index("### Which combinations have run on real data")
    section = text[start:text.index("\n### ", start + 1)]
    listed = re.findall(r"^- \*\*(.+?):\*\*", section, flags=re.MULTILINE)
    assert sorted(listed) == sorted(
        submit_lanes.run_series.combination_text(combination)
        for combination in submit_lanes.run_series.RUN_ON_REAL_DATA)


@pytest.mark.parametrize(("name", "combination"), [
    ("example", ("frames", "beads", "membranes")),
    ("gag-bin8", ("frames", "beads", "membranes")),
    ("ribo-bin8", ("stack", "patches", "no membranes")),
    ("ryr1-bin8", ("frames", "beads", "membranes")),
])
def test_each_tracked_lane_is_read_as_its_combination(name, combination):
    cfg = tomllib.loads((ROOT / "configs" / "lanes" / f"{name}.toml").read_text())
    assert submit_lanes.run_series.lane_combination(cfg) == combination
    assert combination in submit_lanes.run_series.RUN_ON_REAL_DATA


def _frames_lane(lane: Path, monkeypatch, movies: tuple[str, ...]) -> Path:
    """gag-bin8 moved onto a folder of the files `movies` names, for a project not
    made yet, beside the `lane` fixture, whose stand-ins it shares."""
    frames, mdocs = lane.parent / "frames", lane.parent / "mdocs"
    frames.mkdir()
    mdocs.mkdir()
    for name in movies:
        (frames / name).write_bytes(b"")
    text = (ROOT / "configs" / "lanes" / "gag-bin8.toml").read_text()
    for pattern, value in (
        (r'^project = ".*"$', f'project = "{lane.parent / "frames-project"}"'),
        (r'^frames = ".*"$', f'frames = "{frames}"'),
        (r'^mdocs = ".*"$', f'mdocs = "{mdocs}"'),
    ):
        text, count = re.subn(pattern, lambda _, v=value: v, text, count=1, flags=re.MULTILINE)
        assert count == 1, f"gag-bin8.toml has no line {pattern}"
    for name in ("MOTIONCOR3", "MEMBRAIN_EXE", "MEMBRAIN_CKPT"):
        monkeypatch.setenv(name, f"/opt/{name.lower()}")
    # Empty stand-ins, which init could not read; what init would find is tested
    # on real TIFFs below.
    monkeypatch.setattr(submit_lanes, "init_preview", lambda cfg, plan: ([], []))
    config = lane.parent / "frames-lane.toml"
    config.write_text(text)
    return config


def test_a_lane_of_eer_movies_is_warned_although_its_combination_ran_on_others(
        lane, monkeypatch, capsys):
    # frames + beads + membranes has run, on MRC and TIFF movies; no EER lane has.
    config = _frames_lane(lane, monkeypatch,
                          ("TS_01_001.eer", "TS_01_002.eer", "gain.gain", "TS_01.mdoc"))
    code, out, err = _run(capsys, config, "--dry-run")
    assert code == 0, err
    assert "would refuse" not in err
    lines = out.splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith(f"# {config}:"))
    assert lines[header + 1].startswith(
        "  warning: EER frames + beads + membranes has not run on real data yet, so this "
        "lane is the first")


def test_a_lane_of_tiff_movies_beside_an_mrc_gain_is_not_warned(lane, monkeypatch, capsys):
    config = _frames_lane(lane, monkeypatch,
                          ("TS_01_001.tif", "TS_01_002.tif", "CountRef.mrc", "TS_01.mrc.mdoc"))
    code, out, err = _run(capsys, config, "--dry-run")
    assert code == 0, err
    assert "would refuse" not in err
    assert UNTRIED not in out


def test_movie_formats_reads_the_suffixes_as_the_pipeline_does(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    for name in ("a.EER", "b.tiff", "c.mrcs", "d.gain", "e.mdoc", "f.log"):
        (frames / name).write_bytes(b"")
    cfg = {"lane": {"input": "frames"}, "data": {"frames": str(frames)}}
    assert submit_lanes.movie_formats(cfg) == {"eer", "tiff", "mrc"}
    # None from a folder that cannot be listed, nor from a stack lane.
    gone = {**cfg, "data": {"frames": str(tmp_path / "gone")}}
    assert submit_lanes.movie_formats(gone) == set()
    assert submit_lanes.movie_formats({**cfg, "lane": {"input": "stack"}}) == set()


def test_a_dry_run_asks_slurm_about_every_stage_and_submits_nothing(lane, capsys):
    code, out, err = _run(capsys, lane, "--dry-run")
    assert code == 0, err
    stages = submit_lanes.plan(tomllib.loads(lane.read_text()), lane).stages
    asked = (lane.parent / "sbatch_tests").read_text().splitlines()
    assert len(asked) == len(stages)
    for line, stage in zip(asked, stages, strict=True):
        # The submission's own options, without the dependency on a job not there yet.
        args = line.split()
        assert args[0] == "--test-only"
        assert args[1 : 1 + len(stage.sbatch)] == list(stage.sbatch)
        assert f"--time={stage.time}" in args and args[-1] == "scripts/lane.sbatch"
        assert not any(arg.startswith("--dependency") for arg in args)
    assert ("  Slurm, asked with sbatch --test-only (nothing submitted; each stage alone, "
            "without waiting for the one before):") in out
    # Without the job number Slurm draws for the test, which no job holds.
    assert ("    cpu: to start at 2026-11-24T16:00:00 using 8 processors on nodes "
            "gpu54 in partition cryo5000") in out
    assert "4242" not in out
    assert not _overwrite_per_call(lane)


def test_a_stage_slurm_refuses_is_refused_before_any_job_is_submitted(
        lane, capsys, monkeypatch):
    # The second stage's partition, as a lane carried to another site would name it.
    monkeypatch.setenv("SBATCH_TEST_REFUSE", "--partition=gpu_p")
    code, out, err = _run(capsys, lane, "--dry-run")
    assert code == 0
    assert "would refuse: " in err and "Slurm refuses stage 'gpu' (--partition=gpu_p " in err
    assert "Invalid partition name specified" in err
    assert "    gpu:" not in out
    # The submission asks again before its first sbatch, so the cpu stage is not
    # left in the queue alone.
    code, _, err = _run(capsys, lane)
    assert code == 1 and "refused: " in err
    assert not _overwrite_per_call(lane)


def _tiff_frames(folder: Path, series: str) -> None:
    """Three tilts of one series, named as the RyR1 frames are, two frames each."""
    import numpy as np
    import tifffile

    folder.mkdir(exist_ok=True)
    for tilt, angle in enumerate((-3.0, 0.0, 3.0)):
        tifffile.imwrite(folder / f"tomogram_{series}_{tilt}_{angle}.tif",
                         np.zeros((2, 4, 4), dtype=np.uint16), photometric="minisblack")


def _ryr1_lane(lane: Path, monkeypatch, gain: Path, series: str | None = None) -> Path:
    """ryr1-bin8 moved onto TIFF frames of series 1 and the gain `gain`, for a
    project not made yet, asking for `series` or, without it, every one init finds."""
    frames = lane.parent / "frames"
    _tiff_frames(frames, "1")
    text = (ROOT / "configs" / "lanes" / "ryr1-bin8.toml").read_text()
    project = f'project = "{lane.parent / "ryr1-project"}"'
    for pattern, value in (
        (r'^project = ".*"$', project + (f'\nseries = ["{series}"]' if series else "")),
        (r'^frames = ".*"$', f'frames = "{frames}"\npixel_size_angstrom = 1.35'),
        (r'^gain_reference = ".*"$', f'gain_reference = "{gain}"'),
    ):
        text, count = re.subn(pattern, lambda _, v=value: v, text, count=1, flags=re.MULTILINE)
        assert count == 1, f"ryr1-bin8.toml has no line {pattern}"
    for name in ("MOTIONCOR3", "MEMBRAIN_EXE", "MEMBRAIN_CKPT", "CTFFIND5"):
        monkeypatch.setenv(name, f"/opt/{name.lower()}")
    config = lane.parent / "ryr1-lane.toml"
    config.write_text(text)
    return config


def test_a_dry_run_shows_what_init_would_find_and_writes_no_project(
        lane, monkeypatch, capsys):
    gain = lane.parent / "gain.mrc"
    gain.write_bytes(b"")
    config = _ryr1_lane(lane, monkeypatch, gain)
    code, out, err = _run(capsys, config, "--dry-run")
    assert code == 0, err
    assert "cryoet init would refuse" not in err and "[motion] gain_reference" not in err
    assert "  init would find 1: 3 tilts, -3 to 3 deg, 2 frames per tilt, 1.35 A/px" in out
    project = lane.parent / "ryr1-project"
    assert not (project / "manifests").exists() and not (project / "artifacts.json").exists()


def test_a_series_init_would_not_find_is_refused_by_the_dry_run(lane, monkeypatch, capsys):
    gain = lane.parent / "gain.mrc"
    gain.write_bytes(b"")
    config = _ryr1_lane(lane, monkeypatch, gain, series="161")
    code, out, err = _run(capsys, config, "--dry-run")
    assert code == 0
    [refusal] = [line for line in err.splitlines() if "cryoet init would refuse: " in line]
    assert refusal.startswith("would refuse: ") and "161" in refusal
    assert "init would find" not in out


def test_a_missing_gain_reference_is_refused_where_motion_correction_runs(
        lane, monkeypatch, capsys):
    gone = lane.parent / "no-gain.mrc"
    config = _ryr1_lane(lane, monkeypatch, gone)
    code, _, err = _run(capsys, config, "--dry-run")
    assert code == 0
    assert f"would refuse: {config}: [motion] gain_reference: no file {gone}" in err
    # A submission from a later stage runs no motion correction, and needs no gain.
    code, _, err = _run(capsys, config, "--dry-run", "--from-stage", "align")
    assert code == 0 and "[motion] gain_reference" not in err


def test_a_dry_run_that_would_refuse_makes_no_new_project_folder(lane, monkeypatch, capsys):
    config = _ryr1_lane(lane, monkeypatch, lane.parent / "no-gain.mrc")
    project = lane.parent / "ryr1-project"
    code, out, err = _run(capsys, config, "--dry-run")
    assert code == 0 and "would refuse: " in err
    assert not project.exists()
    assert f"not journaled: {project} does not exist yet" in err
    assert "recorded in" not in out
    # A project folder that is there gets the entry, problems and all.
    project.mkdir()
    code, out, err = _run(capsys, config, "--dry-run")
    assert code == 0 and "not journaled" not in err
    journal = (project / submit_lanes.JOURNAL).read_text().splitlines()
    [entry] = [json.loads(line) for line in journal]
    assert entry["event"] == "dry-run"
    assert any("gain_reference: no file" in problem for problem in entry["problems"])


RULES_HEADER = ("  set where the lab's rules leave the key unset (docs/agent/lane_questions.md, "
                "\"Every key\"); each needs its reason, a request or a comment in the lane:")


def test_a_dry_run_lists_what_the_lane_sets_against_the_lab_rules_with_the_rule(lane, capsys):
    # ribo-bin8 picks the best 600 by hand; the rule leaves the count unset.
    code, out, err = _run(capsys, lane, "--dry-run")
    assert code == 0, err
    lines = out.splitlines()
    start = lines.index(RULES_HEADER)
    listed = []
    for line in lines[start + 1:]:
        if not line.startswith("    ["):
            break
        listed.append(line)
    assert ("    [pick] number_of_particles = 600; the rule: unset: twice the peaks above "
            "pytom's false-positive cut-off, by the lab's rule. A number only when the "
            "person asks for one") in listed
    assert "    [pick] cut_off = 0.0; the rule: unset: twice the peaks" in "\n".join(listed)
    # Keys the rule sets to a value, not to unset, are not listed: ribo-bin8 sets
    # [ctf] amplitude_contrast as example.toml does.
    assert not any("amplitude_contrast" in line for line in listed)
    # Shown on the submission too, as the untried-combination warning is.
    code, out, err = _run(capsys, lane)
    assert code == 0, err
    assert RULES_HEADER in out


def test_the_lab_rules_own_lane_sets_nothing_against_them():
    cfg = tomllib.loads((ROOT / "configs" / "lanes" / "example.toml").read_text())
    assert submit_lanes.set_against_rules(cfg) == []


def test_the_course_lane_sets_the_four_the_tutorials_name():
    cfg = tomllib.loads(
        (ROOT / "docs" / "tutorials" / "ryr1" / "ryr1-tutorial-stockholm.toml").read_text())
    keys = [line.split(" = ", 1)[0] for line in submit_lanes.set_against_rules(cfg)]
    assert keys == ["[ctf] defocus_search_window_angstrom", "[ctf] max_excluded_views",
                    "[extract] pad_edges", "[mra] global_step_deg"]
    for name in ("ryr1-stockholm-with-assistant.md", "ryr1-stockholm-without-assistant.md"):
        text = re.sub(r"\s+", " ", (ROOT / "docs" / "tutorials" / name).read_text())
        assert ("`[ctf] defocus_search_window_angstrom`, `[ctf] max_excluded_views`, "
                "`[extract] pad_edges` and `[mra] global_step_deg`") in text, name


def test_the_course_lane_names_the_mra_run_the_tutorials_name():
    # Its 17 deg grid is not the rule's, so the run cannot take the rule's folder,
    # bin8-ssn, which the course's results hold; the tutorials' paths follow it.
    from cryoet_pipeline.mra_lane import lane_mra

    cfg = tomllib.loads(
        (ROOT / "docs" / "tutorials" / "ryr1" / "ryr1-tutorial-stockholm.toml").read_text())
    mra = lane_mra(cfg)
    assert mra.name == "bin8-ssn-g17"
    assert mra.values["global_step"].value == 17.0
    for name in ("ryr1-stockholm-with-assistant.md", "ryr1-stockholm-without-assistant.md"):
        text = (ROOT / "docs" / "tutorials" / name).read_text()
        assert "mra/bin8-ssn-g17" in text and "bin8-ssn-g17-class" in text, name


def test_ryr1_bin8_carries_the_pick_counts_the_assistant_copied():
    # What the ryr1-assistant lane took from it on 26 November 2026.
    cfg = tomllib.loads((ROOT / "configs" / "lanes" / "ryr1-bin8.toml").read_text())
    keys = [line.split(" = ", 1)[0] for line in submit_lanes.set_against_rules(cfg)]
    assert "[pick] number_of_particles" in keys
    assert "[pick] number_of_false_positives" in keys


def test_only_rows_whose_one_source_is_a_rule_that_leaves_the_key_unset_count(monkeypatch,
                                                                             tmp_path):
    doc = tmp_path / "lane_questions.md"
    doc.write_text(
        "| Keys | From | How |\n|---|---|---|\n"
        "| `[pick] number_of_particles, cut_off` | rule | unset: the rule |\n"
        "| `[fine_align] backend` | rule, person | unset: tiltalign |\n"
        "| `[ctf] amplitude_contrast` | rule | 0.07, as [example](../x.md) says |\n"
        "| `[pick] volume_split` | rule | Unset, unless [memory](../y.md) runs out |\n"
    )
    monkeypatch.setattr(submit_lanes, "LANE_QUESTIONS", doc)
    cfg = {"pick": {"number_of_particles": 5, "cut_off": 0.1, "volume_split": "2,2,1"},
           "fine_align": {"backend": "aretomo"}, "ctf": {"amplitude_contrast": 0.1}}
    assert submit_lanes.set_against_rules(cfg) == [
        "[pick] number_of_particles = 5; the rule: unset: the rule",
        "[pick] cut_off = 0.1; the rule: unset: the rule",
        '[pick] volume_split = "2,2,1"; the rule: Unset, unless memory runs out',
    ]
    assert submit_lanes.set_against_rules({"pick": {}}) == []


def test_every_row_of_the_key_table_is_one_the_dry_run_reads():
    text = submit_lanes.LANE_QUESTIONS.read_text()
    start = text.index("## Every key")
    end = text.find("\n## ", start + 1)
    rows = [line for line in text[start:end if end > 0 else None].splitlines()
            if line.startswith("| `[")]
    assert rows
    unread = [row[:80] for row in rows if not submit_lanes._KEY_ROW.match(row)]
    assert not unread


def test_a_missing_table_is_said_not_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(submit_lanes, "LANE_QUESTIONS", tmp_path / "nothing.md")
    [line] = submit_lanes.set_against_rules({"pick": {"number_of_particles": 5}})
    assert line.startswith("not compared with the lab's rules: ")
