"""The project summary: per series and step, the last run and the QC verdict this
lane sees, and the lane's jobs as their logs tell it."""

import copy
import json
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_series  # noqa: E402
import show_project  # noqa: E402

LANE = tomllib.loads((ROOT / "configs" / "lanes" / "ribo-bin8.toml").read_text())
FINISHED = "2026-10-27T10:00:00+00:00"


def _config() -> dict:
    config = copy.deepcopy(LANE)
    config["run"]["project"] = "outputs/p"
    config["run"]["series"] = ["A", "B", "C"]
    return config


def _run(series: str, step: str, exit_code: int = 0, **lane: str) -> dict:
    # A row as run_series.py writes it; without `lane`, one written before rows
    # named their lane.
    return {"series": series, "step": step, "seconds": 1.0, "disk_delta_bytes": 0,
            "exit_code": exit_code, "finished_at": FINISHED, **lane}


def _qc(root: Path, series: str, qc_type: str, status: str, warnings: tuple[str, ...] = (),
        variant: str | None = None) -> dict:
    path = root / "outputs" / "p" / "qc" / series / f"{qc_type}_{variant}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"status": status, "warnings": list(warnings)}))
    # The registry's copy of the status says pass: the document is the verdict.
    return {"id": f"{series}:qc:{qc_type}:{variant}", "kind": "qc",
            "path": str(path.relative_to(root)), "variant": variant, "parent_ids": [],
            "parameters": {"qc_type": qc_type, "tilt_series_id": series, "status": "pass"}}


def _project(root: Path) -> list[str]:
    """Series A ran the whole chain, B crashed while seeding, C never ran, and D
    is in the project but not in the lane's list."""
    project = root / "outputs" / "p"
    chain = [name for name, _ in run_series.build_steps(_config(), project, "A")]
    this_lane = {"lane": "ribo-bin8", "variant": "bin8"}
    seed = chain.index("generate-fiducial-seed")
    rows = [_run("A", step, **this_lane) for step in chain]
    rows += [_run("B", step, **this_lane) for step in chain[:seed]]
    rows += [
        _run("B", "generate-fiducial-seed", 139, **this_lane),
        # Another lane of the project picked A under its own label, and failed.
        _run("A", "pick-particles", 1, lane="ribo-bin4", variant="bin4"),
        # A run from before rows named their lane counts for every lane.
        _run("D", "pick-particles"),
    ]
    project.mkdir(parents=True)
    (project / "step_timings.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows) + '{"series": "A", "st'
    )
    artifacts = [
        _qc(root, "A", "coarse_alignment_report", "pass"),
        _qc(root, "A", "fine_alignment", "warning",
            ("mean residual 0.900 nm exceeds warning threshold 0.800 nm",)),
        _qc(root, "A", "ctf_estimation", "pass"),
        # A CTF experiment under its own label is not the lane's CTF.
        _qc(root, "A", "ctf_estimation", "fail", ("every view unfitted",), variant="ctfw5"),
        _qc(root, "A", "particle_picking", "pass", variant="bin8"),
        _qc(root, "A", "particle_picking", "fail", variant="bin4"),
        _qc(root, "A", "picks_score_selection", "warning",
            ("the threshold keeps every pick",), variant="bin8"),
        _qc(root, "B", "coarse_alignment_report", "fail",
            ("residual maximum shift 144.000 px exceeds failure threshold 5.000 px",)),
    ]
    (project / "artifacts.json").write_text(
        json.dumps({"schema_version": 1, "artifacts": artifacts})
    )
    (project / "manifests").mkdir()
    for series in ("A", "B", "C", "D"):
        (project / "manifests" / f"{series}.json").write_text("{}")
    (root / "slurm-p-cpu-123.log").write_text(
        "job         p-cpu (123) on node1\n"
        "started     2026-10-27T09:00:00+00:00\n"
        "project     outputs/p   config configs/lanes/ribo-bin8.toml\n"
        "series      A B C\n"
        "preflight   ok\n"
        "# FAILED at generate-fiducial-seed (exit 139) for B.\n"
    )
    # The same job name from another project with the same directory name.
    (root / "slurm-p-cpu-99.log").write_text(
        "job         p-cpu (99) on node1\n"
        "project     outputs/elsewhere/p   config x.toml\n"
        "finished    2026-10-20T09:00:00+00:00\n"
    )
    return chain


def test_each_step_shows_its_last_run_and_the_verdict_this_lane_sees(tmp_path):
    chain = _project(tmp_path)
    summary = show_project.summarize(_config(), tmp_path, slurm=False)
    assert summary["steps"] == chain
    assert [row["id"] for row in summary["series"]] == ["A", "B", "C", "D"]
    steps = {row["id"]: row["steps"] for row in summary["series"]}

    a = steps["A"]
    assert a["qc-coarse-alignment"]["state"] == "ok"
    # The document's status, not the registry's copy of it.
    assert a["fine-align-tilt-series"]["state"] == "warning"
    # Neither the CTF experiment nor the other lane's picking is this lane's.
    assert a["estimate-ctf"]["state"] == "ok"
    assert a["pick-particles"]["state"] == "ok"
    # Ran, and has no QC of its own.
    assert a["extract-particles"]["state"] == "ok"

    b = steps["B"]
    assert b["qc-coarse-alignment"]["state"] == "fail"
    assert b["generate-fiducial-seed"]["state"] == "crashed"
    assert b["generate-fiducial-seed"]["exit_code"] == 139
    assert b["track-fiducials"]["state"] == "none"

    assert {entry["state"] for entry in steps["C"].values()} == {"none"}
    assert steps["D"]["pick-particles"]["state"] == "ok"

    other = {row["id"]: row["other_qc"] for row in summary["series"]}
    assert [record["qc_type"] for record in other["A"]] == ["picks_score_selection"]


def test_the_jobs_are_this_projects_as_their_logs_tell_it(tmp_path):
    _project(tmp_path)
    jobs = show_project.summarize(_config(), tmp_path, slurm=False)["jobs"]
    assert [job["id"] for job in jobs] == ["123"]
    assert jobs[0]["outcome"] == "failed"
    assert jobs[0]["series"] == ["A", "B", "C"]
    assert jobs[0]["failed"] == [
        {"series": "B", "step": "generate-fiducial-seed", "exit_code": 139}
    ]


def test_a_job_submitted_from_another_folder_is_found_where_sacct_says_it_ran(
    tmp_path, tmp_path_factory, monkeypatch
):
    """Its log is in the folder it was submitted from, and the project in its
    header is a path from there."""
    _project(tmp_path)
    runs = tmp_path_factory.mktemp("runs")
    (runs / "outputs").mkdir()
    # The folder reaches the project through a link, as cryoet-runs does in Munich.
    (runs / "outputs" / "p").symlink_to(tmp_path / "outputs" / "p")
    (runs / "slurm-p-gpu-A-130.log").write_text(
        "job         p-gpu-A (130) on node2\n"
        "project     outputs/p   config p.toml\n"
        "series      A\n"
        "# FAILED at pick-particles (exit 1) for A.\n"
    )
    # Another folder's project of the same name is not this one.
    other = tmp_path_factory.mktemp("other")
    (other / "outputs" / "p").mkdir(parents=True)
    (other / "slurm-p-gpu-140.log").write_text(
        "job         p-gpu (140) on node2\nproject     outputs/p   config q.toml\n"
    )
    asked = []

    def slurm(command):
        asked.append(command)
        if "JobID,JobName,WorkDir" not in command:
            return []
        # Job 123 was submitted from the root, so its log is found both ways.
        return [["123", "p-cpu", str(tmp_path)], ["130", "p-gpu-A", str(runs)],
                ["140", "p-gpu", str(other)], ["150", "ribo-cpu", str(runs)]]

    monkeypatch.setattr(show_project, "_slurm", slurm)
    jobs = show_project.summarize(_config(), tmp_path)["jobs"]
    assert {job["id"]: job["log"] for job in jobs} == {
        "123": "slurm-p-cpu-123.log",
        "130": str(runs / "slurm-p-gpu-A-130.log"),
    }
    # Asked from a week before the first step the project records.
    [sacct] = [command for command in asked if "JobID,JobName,WorkDir" in command]
    since = datetime.fromisoformat(sacct[sacct.index("-S") + 1]).astimezone(UTC)
    assert since == datetime(2026, 10, 20, 9, 59, 59, tzinfo=UTC)


def test_the_table_marks_a_crash_and_points_at_its_log(tmp_path):
    _project(tmp_path)
    summary = show_project.summarize(_config(), tmp_path, series=["A", "B"], slurm=False)
    lines = show_project.render(summary)
    row_b = next(line for line in lines if line.startswith("B "))
    assert "X139" in row_b.split()
    assert "F" in row_b.split()
    text = "\n".join(lines)
    assert "B  generate-fiducial-seed  exit 139" in text
    assert "slurm-p-cpu-123.log" in text
    assert "residual maximum shift 144.000 px exceeds failure threshold" in text
    assert "the threshold keeps every pick" in text
    assert "every view unfitted" not in text


def test_a_crash_points_only_at_a_job_of_the_lane_that_labels_the_step(tmp_path):
    """Lanes of one project share job names; the log names each job's lane."""
    _project(tmp_path)
    # This lane's pick on A crashed in a job whose log is not here, and so did the
    # other lane's, in job 200.
    with (tmp_path / "outputs" / "p" / "step_timings.jsonl").open("a") as handle:
        row = _run("A", "pick-particles", 1, lane="ribo-bin8", variant="bin8")
        handle.write("\n" + json.dumps(row) + "\n")
    (tmp_path / "slurm-p-gpu-200.log").write_text(
        "job         p-gpu (200) on node2\n"
        "project     outputs/p   config configs/lanes/ribo-bin4.toml\n"
        "series      A\n\n# ---- A (ribo-bin4) ----\n\n# pick-particles\n"
        "# FAILED at pick-particles (exit 1) for A.\n"
    )
    lines = show_project.render(show_project.summarize(_config(), tmp_path, slurm=False))
    [crash] = [line for line in lines if line.startswith("  A  pick-particles  exit 1")]
    assert "slurm-p-gpu-200.log" not in crash
    assert "  p-gpu  200  lane ribo-bin4  failed  slurm-p-gpu-200.log" in lines

    other = _config()
    other["lane"].update(name="ribo-bin4", variant="bin4")
    lines = show_project.render(show_project.summarize(other, tmp_path, slurm=False))
    [crash] = [line for line in lines if line.startswith("  A  pick-particles  exit 1")]
    assert crash.endswith("slurm-p-gpu-200.log")


def test_a_timing_row_names_the_lane_that_ran_it(tmp_path):
    run_series.record_timing(tmp_path, series="A", step="pick-particles", lane="ribo-bin8",
                             variant="bin8", seconds=1.0, disk_delta_bytes=0, exit_code=0)
    row = json.loads((tmp_path / "step_timings.jsonl").read_text())
    assert (row["lane"], row["variant"]) == ("ribo-bin8", "bin8")


def test_a_timing_row_finishes_when_its_step_did(tmp_path):
    """Not after the size walk that follows it: the report reads the step's span
    from the finish and the seconds."""
    ended = datetime(2026, 10, 28, 12, 0, 5, 700000, tzinfo=UTC)
    run_series.record_timing(tmp_path, series="A", step="estimate-ctf", lane="ribo-bin8",
                             variant="bin8", seconds=54.2, disk_delta_bytes=0, exit_code=0,
                             finished_at=ended)
    row = json.loads((tmp_path / "step_timings.jsonl").read_text())
    assert (row["finished_at"], row["seconds"]) == ("2026-10-28T12:00:05+00:00", 54.2)


# A lane that aligns its series on its own, beside the shared alignment: the
# tutorial's branch of 161, whose fine alignment and CTF fit carry "aretomo".
BRANCH = tomllib.loads(
    (ROOT / "docs" / "tutorials" / "ryr1" / "ryr1-tutorial-161-aretomo.toml").read_text()
)
TRUNK = tomllib.loads((ROOT / "docs" / "tutorials" / "ryr1" / "ryr1-tutorial.toml").read_text())


def _labels(config: dict) -> dict[str, str]:
    return show_project.step_labels(run_series.build_steps(config, Path("outputs/p"), "161"))


def test_a_timing_row_records_the_label_its_step_ran_under(tmp_path):
    run_series.record_timing(tmp_path, series="161", step="fine-align-tilt-series",
                             lane="ryr1-tutorial-161-aretomo", variant="bin8-aretomo",
                             seconds=1.0, disk_delta_bytes=0, exit_code=0, label="aretomo")
    assert json.loads((tmp_path / "step_timings.jsonl").read_text())["label"] == "aretomo"


def test_the_labels_of_a_lane_that_aligns_on_its_own():
    assert _labels(BRANCH) == {
        "fine-align-tilt-series": "aretomo", "build-ctf-stack": "aretomo",
        "estimate-ctf": "aretomo", "build-final-aligned-stack": "bin8-aretomo",
        "correct-ctf": "bin8-aretomo", "reconstruct-tomogram": "bin8-aretomo",
        "segment-tomogram": "bin8-aretomo", "prepare-template": "bin8-aretomo",
        "pick-particles": "bin8-aretomo", "visualize-picks": "bin8-aretomo",
        "extract-particles": "bin8-aretomo",
    }
    assert "fine-align-tilt-series" not in _labels(TRUNK)


def test_each_lane_sees_its_own_run_of_a_step_the_other_shares(tmp_path):
    """The trunk shares fine alignment and the branch labels it: neither sees the
    other's run of it, and a row from before labels were recorded counts for the
    lane that shares the step, as it did."""
    step = "fine-align-tilt-series"
    rows = [
        _run("161", step, 0, lane="ryr1-tutorial", variant="bin8", label=None),
        _run("161", step, 1, lane="ryr1-tutorial-161-aretomo", variant="bin8-aretomo",
             label="aretomo"),
    ]
    project = tmp_path / "p"
    project.mkdir()
    (project / "step_timings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    trunk = show_project.last_runs(project, {"161"}, _labels(TRUNK), "bin8")
    branch = show_project.last_runs(project, {"161"}, _labels(BRANCH), "bin8-aretomo")
    assert trunk[("161", step)]["exit_code"] == 0
    assert branch[("161", step)]["exit_code"] == 1

    old = _run("161", step, 0, lane="ryr1-tutorial", variant="bin8")
    (project / "step_timings.jsonl").write_text(json.dumps(old) + "\n")
    assert ("161", step) in show_project.last_runs(project, {"161"}, _labels(TRUNK), "bin8")
    assert ("161", step) not in show_project.last_runs(
        project, {"161"}, _labels(BRANCH), "bin8-aretomo"
    )


def test_each_lane_sees_the_qc_of_its_own_alignment(tmp_path):
    shared = _qc(tmp_path, "161", "fine_alignment", "pass")
    own = _qc(tmp_path, "161", "fine_alignment", "warning", variant="aretomo")
    coarse = _qc(tmp_path, "161", "coarse_alignment", "pass")
    project = tmp_path / "outputs" / "p"
    (project / "artifacts.json").write_text(json.dumps({"artifacts": [shared, own, coarse]}))

    def seen(config: dict, variant: str) -> set[tuple[str, str]]:
        return {(record["qc_type"], record["status"]) for record in show_project.qc_records(
            tmp_path, project, {"161"}, variant, _labels(config))}

    assert seen(TRUNK, "bin8") == {("fine_alignment", "pass"), ("coarse_alignment", "pass")}
    assert seen(BRANCH, "bin8-aretomo") == {
        ("fine_alignment", "warning"), ("coarse_alignment", "pass")
    }


def test_a_lane_with_a_membrane_filter_sees_the_filter_s_qc_under_its_step(tmp_path):
    """filter-picks writes its QC under the filtered picks' label, which is not the
    lane's: the lane that runs it sees it, as its own step, and no other lane does."""
    filtered = copy.deepcopy(TRUNK)
    filtered["membrane_filter"] = {"normal_angle_deg": 0}
    qc = _qc(tmp_path, "161", "picks_membrane_filter", "warning", variant="bin8-membrane")
    project = tmp_path / "outputs" / "p"
    (project / "artifacts.json").write_text(json.dumps({"artifacts": [qc]}))

    def seen(config: dict) -> list[tuple[str | None, str]]:
        return [(record["step"], record["status"]) for record in show_project.qc_records(
            tmp_path, project, {"161"}, "bin8", _labels(config))]

    assert _labels(filtered)["filter-picks"] == "bin8-membrane"
    assert seen(filtered) == [("filter-picks", "warning")]
    assert seen(TRUNK) == []


def test_a_failure_is_the_lane_s_whose_label_its_step_ran_under(tmp_path):
    log = tmp_path / "slurm-p-align-aretomo-300.log"
    log.write_text(
        "job         p-align-aretomo (300) on node3\n"
        "project     outputs/p   config docs/tutorials/ryr1/ryr1-tutorial-161-aretomo.toml\n"
        "series      161\n\n# ---- 161 (ryr1-tutorial-161-aretomo) ----\n\n"
        "# fine-align-tilt-series\n"
        "tomobear fine-align-tilt-series --manifest m --registry r --out p "
        "--backend aretomo --variant aretomo\n"
        "# FAILED at fine-align-tilt-series (exit 1) for 161.\n"
    )
    job = show_project.read_job_log(log, tmp_path)
    [failure] = job["failed"]
    assert failure["label"] == "aretomo"
    step = failure["step"]
    assert not show_project.lane_sees(job, step, "ryr1-tutorial", _labels(TRUNK),
                                      failure["label"])
    assert show_project.lane_sees(job, step, "ryr1-tutorial-161-aretomo", _labels(BRANCH),
                                  failure["label"])
