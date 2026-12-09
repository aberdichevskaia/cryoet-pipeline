from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_relion.py"


def _script():
    spec = importlib.util.spec_from_file_location("export_relion_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "tomogram_binning, raw_pixel, expected",
    [
        (8, 0.675, 2),  # super-resolution sums to the camera's 1.35 A
        (4, 1.68, 1),  # already at the camera's pixel
        (8, 0.4, 4),  # 1.6 A; 3 would be 1.2 A but does not divide 8
        (2, 0.3, 2),  # never coarser than the tomogram
        (6, 0.4, 3),
    ],
)
def test_default_stack_binning_reaches_an_angstrom_dividing_the_tomogram(
    tomogram_binning: int, raw_pixel: float, expected: int
) -> None:
    assert _script().default_stack_binning(tomogram_binning, raw_pixel) == expected


def test_class_spec_reads_run_and_class() -> None:
    script = _script()
    assert script._class_spec("outputs/p/mra/run2:3") == (Path("outputs/p/mra/run2"), 3)
    with pytest.raises(argparse.ArgumentTypeError):
        script._class_spec("outputs/p/mra/run2")


def _record(**changes):
    record = {
        "recipe": "export-relion",
        "config": "/p/mra/run2",
        "series": "class 1 after iteration 5",
        "project": "/p",
        "particles": 300,
        "duplicates_left_out": 2,
        "stacks": {"TS_01": {"binning": 2, "views": 41, "relion_bin": 2, "notes": []}},
        "out": "/p/relion/run2-class1",
        "relion_check": False,
        "env": {},
    }
    return {**record, **changes}


def _dry_run(record, *, user="anna", minutes_ago=5, event="dry-run"):
    from datetime import UTC, datetime, timedelta

    at = (datetime.now(UTC) - timedelta(minutes=minutes_ago)).isoformat(timespec="seconds")
    return {"event": event, "user": user, "at": at, "plan": record, "problems": []}


def _refusal(record, rows, *, assistant=True, reason="Anna asked for class 1"):
    from datetime import UTC, datetime

    who = {"user": "anna", "assistant": assistant}
    return _script().refusal(record, who, reason, rows, datetime.now(UTC))


def test_a_person_exports_without_a_dry_run_on_record() -> None:
    assert _refusal(_record(), [], assistant=False, reason=None) is None


def test_the_assistant_exports_only_the_dry_run_it_showed() -> None:
    record = _record()
    assert _refusal(record, [_dry_run(record)]) is None
    assert "needs --reason" in _refusal(record, [_dry_run(record)], reason=" ")
    assert "no dry run" in _refusal(record, [])
    assert "minutes old" in _refusal(record, [_dry_run(record, minutes_ago=45)])
    assert "anna2's" in _refusal(record, [_dry_run(record, user="anna2")])
    changed = _record(particles=299)
    assert "differs" in _refusal(changed, [_dry_run(record)])
    later = _record(series="class 1 after iteration 6")  # an iteration finished since
    assert "no dry run" in _refusal(later, [_dry_run(record)])
    used = [_dry_run(record, minutes_ago=6), _dry_run(record, minutes_ago=1, event="submit")]
    assert "submitted" in _refusal(record, used)


def test_the_commands_load_relion_check_it_and_use_the_gpus(tmp_path) -> None:
    import subprocess
    from types import SimpleNamespace

    plan = SimpleNamespace(
        chosen=SimpleNamespace(box=48, pixel_angstrom=5.4, channel=1),
        series=[SimpleNamespace(relion_bin=4)],
    )
    text = _script().commands_text(plan, diameter=130.0, ini_high=40.0)
    script = tmp_path / "relion_commands.sh"
    script.write_text(text)
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0
    assert "module load $RELION5_MODULE" in text and 'PATH="$RELION5_HOME/bin:$PATH"' in text
    assert "--b 96 --crop 48 --bin 4" in text and "reference/class_1.mrc" in text
    assert '${GPU_ARGS[@]+"${GPU_ARGS[@]}"}' in text
    assert "--particle_diameter 130 " in text and "--ini_high 40 " in text
    # Without RELION it stops before anything runs, saying what is missing.
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    result = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
    assert result.returncode == 2 and "relion_tomo_subtomo not found" in result.stderr
    assert not (tmp_path / "Extract").exists()


def _stubs(folder, *, refine_starts=True):
    """Stand-ins for RELION and mpirun that log their arguments."""

    folder.mkdir(parents=True)
    log = folder / "calls.log"
    for name in ("relion_tomo_subtomo", "relion_refine_mpi", "mpirun"):
        stub = folder / name
        stub.write_text(f'#!/bin/sh\necho "{name} $*" >> "{log}"\n')
        stub.chmod(0o755)
    refine = folder / "relion_refine"
    refine.write_text(
        "#!/bin/sh\necho 'RELION version: 5.0.1-commit-test'\n"
        if refine_starts
        else "#!/bin/sh\necho 'relion_refine: error while loading shared libraries: "
        "libucp.so.0' >&2\nexit 127\n"
    )
    refine.chmod(0o755)
    return log


def _commands(tmp_path):
    from types import SimpleNamespace

    plan = SimpleNamespace(
        chosen=SimpleNamespace(box=48, pixel_angstrom=5.4, channel=1),
        series=[SimpleNamespace(relion_bin=4)],
    )
    script = tmp_path / "export" / "relion_commands.sh"
    script.parent.mkdir()
    script.write_text(_script().commands_text(plan, diameter=130.0, ini_high=40.0))
    return script


def test_a_relion_that_does_not_start_stops_the_commands_first(tmp_path) -> None:
    import subprocess

    script = _commands(tmp_path)
    log = _stubs(tmp_path / "bin", refine_starts=False)
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": str(tmp_path)}
    result = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
    assert result.returncode == 2
    assert "does not start" in result.stderr and "libucp.so.0" in result.stderr
    assert not log.exists() and not (script.parent / "Extract").exists()


def test_the_commands_run_extract_then_refine(tmp_path) -> None:
    import subprocess

    script = _commands(tmp_path)
    log = _stubs(tmp_path / "bin")
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": str(tmp_path), "USE_GPU": "0"}
    result = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert "RELION version: 5.0.1" in result.stdout
    calls = log.read_text().splitlines()
    assert calls[0].startswith("relion_tomo_subtomo --i optimisation_set.star")
    # 2D stacks: RELION 5.1.1 refuses its own 3D pseudo-subtomograms in Refine3D.
    assert " --stack2d " in calls[0]
    assert calls[1].startswith("mpirun -n 3 relion_refine_mpi --ios Extract/job001/")
    assert "--gpu" not in calls[1]
    assert (script.parent / "Extract" / "job001").is_dir()


def test_relion_can_come_from_an_installation_folder(tmp_path) -> None:
    import subprocess

    script = _commands(tmp_path)
    home = tmp_path / "relion-5.0.1"
    log = _stubs(home / "bin")
    (home / "lib").mkdir()
    subtomo = home / "bin" / "relion_tomo_subtomo"
    subtomo.write_text(f'#!/bin/sh\necho "LD=$LD_LIBRARY_PATH" >> "{log}"\n')
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "USE_GPU": "0",
        "RELION5_HOME": str(home),
        "LD_LIBRARY_PATH": "/opt/mpi/lib",
    }
    result = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    calls = log.read_text().splitlines()
    assert calls[0] == f"LD={home / 'lib'}:/opt/mpi/lib"
    assert calls[1].startswith("mpirun -n 3 relion_refine_mpi")


def test_too_few_slurm_tasks_stop_the_commands_first(tmp_path) -> None:
    import subprocess

    script = _commands(tmp_path)
    log = _stubs(tmp_path / "bin")
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": str(tmp_path), "SLURM_NTASKS": "1"}
    result = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
    assert result.returncode == 2 and "--ntasks=3" in result.stderr
    assert not log.exists()


def test_mpirun_keeps_its_session_files_where_it_is_told(tmp_path) -> None:
    import subprocess

    script = _commands(tmp_path)
    log = _stubs(tmp_path / "bin")
    mpirun = tmp_path / "bin" / "mpirun"
    mpirun.write_text(f'#!/bin/sh\necho "PRTE=$PRTE_MCA_prte_tmpdir_base" >> "{log}"\n')
    local = tmp_path / "local"
    env = {
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "USE_GPU": "0",
        "SLURM_NTASKS": "3",
        "RELION5_MPI_TMPDIR": str(local),
    }
    result = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert log.read_text().splitlines()[-1] == f"PRTE={local}"


def test_the_submission_hint_names_the_export_folder(tmp_path) -> None:
    folder = tmp_path / "relion" / "run2-class1"
    hint = _script().submit_hint(folder)
    assert f"--chdir={folder.resolve()}" in hint
    assert "--nodes=1 --ntasks=3" in hint and '--wrap "./relion_commands.sh"' in hint


def test_the_dry_run_names_the_halves_and_the_largest_group(tmp_path) -> None:
    from types import SimpleNamespace

    chosen = SimpleNamespace(
        channel=1,
        run=tmp_path / "run2",
        iteration=5,
        members=[None] * 6,
        decoys_left_out=0,
        not_agreed=0,
        agreed_with=None,
        box=52,
        pixel_angstrom=13.44,
        source="plan.json",
    )
    plan = SimpleNamespace(
        chosen=chosen,
        duplicates=[],
        min_distance=13.0,
        halves={1: 1, 2: 2, 3: 1, 4: 2, 5: 2, 6: 1},
        linked_sizes=(3, 2),
        kept=[1, 2, 3, 4, 5, 6],
        seed=0,
        series=[],
        out=tmp_path / "out",
    )
    text = "\n".join(_script().describe(plan))
    assert (
        "exported: 6; half 1 3, half 2 3 (2 groups of neighbours within a box kept "
        "together, the largest 3; seed 0)"
    ) in text
    plan.linked_sizes = ()
    assert "(no neighbours within a box; seed 0)" in "\n".join(_script().describe(plan))


def test_the_diameter_comes_from_the_plan_or_half_the_box(tmp_path) -> None:
    import json

    script = _script()
    dynamo = tmp_path / "mra_pad_ssn_g2atan"
    dynamo.mkdir()
    assert script.particle_diameter(dynamo, 52, 13.44) == 52 * 13.44 / 2
    run = tmp_path / "run2"
    run.mkdir()
    (run / "plan.json").write_text(
        json.dumps({"setup": {"variables": {"diameter_angstrom": 340.0}}})
    )
    assert script.particle_diameter(run, 52, 13.44) == 340.0


# --submit: an export's relion_commands.sh in a Slurm job, after its dry run.

GPU_STAGE = ("--partition=gpu", "--gres=gpu:a40:1", "--cpus-per-task=8", "--mem=64G")
CPU_STAGE = ("--partition=normal", "--cpus-per-task=8", "--mem=32G")


def _stage(script, name, sbatch, *, mra=False):
    return script.submit_lanes.Stage(
        name=name, start=script.run_series.MRA_STEP if mra else "import-tilt-stack",
        end="extract-particles", time="10:00:00", sbatch=tuple(sbatch), env=frozenset(),
    )


def _export(tmp_path, *, kind="class"):
    """A finished export as relion_commands.sh's job sees it: its run record, naming the
    project's registry, and the commands."""

    from cryoet_pipeline.runs import RunInput, RunRecord

    project = tmp_path / "proj"
    folder = project / "relion" / "run2-class1"
    folder.mkdir(parents=True)
    content = {"particles": ["TS_01:picks:pytom"]} if kind == "particles" else {"run": "r", "class": 1}
    record = RunRecord(
        id="e1", step="export-relion", step_version=3, backend="relion5", backend_version=1,
        content_params=content, fingerprint="f", status="succeeded",
        inputs=[RunInput(slot="registry", path=str(project / "artifacts.json"), fingerprint="f")],
        started_at="2026-12-07T16:00:00+00:00", ended_at="2026-12-07T16:01:00+00:00",
    )
    (folder / "run.json").write_text(record.model_dump_json())
    commands = folder / "relion_commands.sh"
    commands.write_text("#!/usr/bin/env bash\necho RELION\n")
    commands.chmod(0o755)
    return folder, project


@pytest.fixture
def submitting(tmp_path, monkeypatch):
    """export_relion.py --submit on a synthetic export and lane: who runs it, the queue,
    Slurm's answer and sbatch are stand-ins; the journal is the project's own file."""

    from types import SimpleNamespace

    script = _script()
    lanes = script.submit_lanes
    folder, project = _export(tmp_path)
    config = tmp_path / "lane.toml"
    config.write_text("[run]\nproject = 'proj'\n")
    home = tmp_path / "relion-5.0.1"
    (home / "bin").mkdir(parents=True)
    (home / "bin" / "relion_refine").write_text("")
    for key in (*script.RELION_VARIABLES, *script.RELION_FIXED):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RELION5_MODULE", "openmpi/v5.0.5-xchu")
    monkeypatch.setenv("RELION5_HOME", str(home))
    state = SimpleNamespace(
        script=script, folder=folder, project=project, config=config, assistant=False,
        stages=[_stage(script, "cpu", CPU_STAGE), _stage(script, "gpu", GPU_STAGE)],
        queue=[], slurm=(None, "to start at 2026-12-07T17:00:00 on maxg11"), sbatch=[],
    )
    monkeypatch.setattr(
        script.run_series, "read_config", lambda path: (config.read_text(), {})
    )
    monkeypatch.setattr(
        lanes, "plan",
        lambda cfg, path: lanes.Plan(config=path, project="proj", series=(),
                                     stages=tuple(state.stages)),
    )
    monkeypatch.setattr(
        lanes, "_who",
        lambda: {"user": "anna", "host": "maxg12", "assistant": state.assistant, "client": {}},
    )
    monkeypatch.setattr(lanes, "queued_jobs", lambda: state.queue)
    monkeypatch.setattr(script, "relion_slurm", lambda options, wrap="": state.slurm)

    def sbatch(command):
        state.sbatch.append(command)
        return "4101023"

    monkeypatch.setattr(script, "relion_sbatch", sbatch)

    def run(*extra):
        return script.main(["--submit", str(folder), "--config", str(config), *extra])

    def journal():
        import json

        path = project / "journal.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    state.run, state.journal = run, journal
    return state


def test_the_dry_run_takes_where_the_job_runs_from_the_lanes_gpu_stage(submitting, capsys):
    assert submitting.run("--dry-run") == 0
    out = capsys.readouterr()
    assert "would refuse" not in out.err
    command = next(line for line in out.out.splitlines() if "sbatch --parsable" in line)
    assert (
        "--nodes=1 --ntasks=3 --cpus-per-task=8 --time=1-00:00:00 --partition=gpu "
        "--gres=gpu:a40:1 --mem=64G --job-name=relion-run2-class1 "
        f"--chdir={submitting.folder.resolve()} --export=ALL --wrap ./relion_commands.sh"
    ) in command
    assert "stage 'gpu'" in out.out and "not taken from it: --cpus-per-task=8" in out.out
    assert "$RELION5_MODULE = openmpi/v5.0.5-xchu" in out.out
    assert "Slurm: to start at" in out.out
    [row] = submitting.journal()
    assert row["event"] == "dry-run" and row["recipe"] == "relion" and row["problems"] == []
    assert row["plan"]["stage"] == "gpu" and row["plan"]["kind"] == "class"
    assert submitting.sbatch == []


def test_the_assistant_submits_the_dry_run_it_showed_and_only_once(
    submitting, monkeypatch, capsys
):
    submitting.assistant = True
    assert submitting.run("--reason", " ") == 2
    assert "needs --reason" in capsys.readouterr().err
    assert submitting.run("--reason", "Anna asked to refine class 1") == 2
    assert "no dry run of it is on record" in capsys.readouterr().err
    assert submitting.run("--dry-run") == 0
    monkeypatch.setenv("RELION5_MODULE", "relion/v5/gpu/sm86-cu11.7")
    assert submitting.run("--reason", "Anna asked to refine class 1") == 2
    assert "$RELION5_MODULE differs" in capsys.readouterr().err
    assert submitting.run("--dry-run") == 0
    assert submitting.run("--reason", "Anna asked to refine class 1") == 0
    out = capsys.readouterr().out
    assert "submitted: job 4101023" in out
    assert str(submitting.folder.resolve() / "slurm-4101023.out") in out
    [command] = submitting.sbatch
    assert command[:2] == ["sbatch", "--parsable"] and command[-2:] == ["--wrap", "./relion_commands.sh"]
    events = [row["event"] for row in submitting.journal()]
    assert events == ["dry-run", "dry-run", "submit", "submitted"]
    closing = submitting.journal()[-1]
    assert closing["jobs"] == {"relion": "4101023"} and closing["recipe"] == "relion"
    assert submitting.run("--reason", "Anna asked to refine class 1") == 2
    assert "it was submitted at" in capsys.readouterr().err
    assert len(submitting.sbatch) == 1


def test_a_person_submits_without_a_dry_run_on_record(submitting):
    assert submitting.run() == 0
    assert len(submitting.sbatch) == 1


def _ran(state, monkeypatch):
    (state.folder / "Refine3D").mkdir()


def _cpu_lane(state, monkeypatch):
    state.stages = [_stage(state.script, "cpu", CPU_STAGE)]


def _mpi(state, monkeypatch):
    monkeypatch.setenv("MPI", "4")


def _no_relion(state, monkeypatch):
    monkeypatch.delenv("RELION5_HOME")
    monkeypatch.delenv("RELION5_MODULE")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")


def _empty_home(state, monkeypatch):
    monkeypatch.setenv("RELION5_HOME", str(state.folder.parent))


def _journaled_job(state, monkeypatch):
    lanes = state.script.submit_lanes
    lanes.write_journal(str(state.project), {
        "event": "submitted", "recipe": "relion", "id": "s1",
        "config": str(state.folder.resolve()), "jobs": {"relion": "77"},
    })
    state.queue = [{"id": "77", "name": "relion-run2-class1", "state": "RUNNING"}]


def _named_job(state, monkeypatch):
    state.queue = [{"id": "78", "name": "relion-run2-class1", "state": "PENDING",
                    "workdir": str(state.folder)}]


def _slurm_refuses(state, monkeypatch):
    state.slurm = ("Slurm refuses the job: invalid partition specified: gpu", None)


def _not_executable(state, monkeypatch):
    (state.folder / "relion_commands.sh").chmod(0o644)


@pytest.mark.parametrize(
    "setup, said",
    [
        (_ran, "RELION has run in"),
        (_cpu_lane, "asks for a GPU: name one with --stage"),
        (_mpi, "$MPI set in this shell"),
        (_no_relion, "RELION would not be found in the job"),
        (_empty_home, "has no bin/relion_refine"),
        (_journaled_job, "job 77 (relion-run2-class1, running) runs this export's RELION"),
        (_named_job, "job 78 (relion-run2-class1, pending) runs this export's RELION"),
        (_slurm_refuses, "invalid partition specified"),
        (_not_executable, "is not executable"),
    ],
)
def test_the_dry_run_names_what_the_submission_refuses(
    submitting, monkeypatch, capsys, setup, said
):
    setup(submitting, monkeypatch)
    assert submitting.run("--dry-run") == 0
    assert f"would refuse: " in (err := capsys.readouterr().err) and said in err
    assert submitting.journal()[-1]["problems"]
    assert submitting.run() == 2
    assert said in capsys.readouterr().err
    assert submitting.sbatch == []


def test_a_class_needs_a_gpu_stage_even_when_named(submitting, capsys):
    assert submitting.run("--stage", "cpu") == 2
    assert "stage 'cpu'" in (err := capsys.readouterr().err) and "Refine3D needs one" in err
    assert submitting.run("--stage", "gpu2") == 2
    assert "has no stage 'gpu2'; its stages: cpu, gpu" in capsys.readouterr().err


def test_a_job_of_the_same_name_in_another_folder_is_another_exports(submitting, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    submitting.queue = [{"id": "79", "name": "relion-run2-class1", "state": "RUNNING",
                         "workdir": str(other)}]
    assert submitting.run() == 0


def test_picks_or_particles_take_the_stage_without_a_gpu(submitting, tmp_path, capsys):
    import shutil

    shutil.rmtree(submitting.project)
    _export(tmp_path, kind="particles")
    assert submitting.run("--dry-run") == 0
    out = capsys.readouterr()
    assert "would refuse" not in out.err
    assert "--ntasks=1 --cpus-per-task=8 --time=12:00:00 --partition=normal --mem=32G" in out.out
    assert "gres" not in next(line for line in out.out.splitlines() if "sbatch --parsable" in line)


def test_of_several_stages_the_mra_one_or_the_last_is_taken() -> None:
    """The RyR1 frame lanes ask for a GPU in their motion stage too: the job goes where
    the lane's later work runs, not where MotionCor3 does."""

    script = _script()
    lanes = script.submit_lanes
    motion = _stage(script, "motion", ("--partition=gpu", "--gres=gpu:a40:1", "--mem=16G"))
    gpu, mra = _stage(script, "gpu", GPU_STAGE), _stage(script, "mra", GPU_STAGE, mra=True)
    align, cpu = _stage(script, "align", CPU_STAGE), _stage(script, "cpu", CPU_STAGE)

    def lane(*stages):
        return lanes.Plan(config=Path("lane.toml"), project="p", series=(), stages=stages)

    assert script.relion_stage(lane(motion, align, cpu, gpu), None, gpu=True) == (gpu, None)
    assert script.relion_stage(lane(motion, align, cpu, gpu), None, gpu=False) == (cpu, None)
    assert script.relion_stage(lane(motion, mra, gpu), None, gpu=True) == (mra, None)
    assert script.relion_stage(lane(motion, gpu), "motion", gpu=True) == (motion, None)
    stage, why = script.relion_stage(lane(align, cpu), None, gpu=True)
    assert stage is None and "no stage of lane.toml asks for a GPU" in why


def test_only_a_finished_export_is_submitted(submitting, capsys):
    record = submitting.folder / "run.json"
    record.write_text(record.read_text().replace('"export-relion"', '"mra"'))
    assert submitting.run("--dry-run") == 2
    assert "holds a run of mra, not an export to RELION" in capsys.readouterr().err
    record.unlink()
    assert submitting.run("--dry-run") == 2
    assert "holds no finished export" in capsys.readouterr().err


def test_submit_takes_no_export_options() -> None:
    with pytest.raises(SystemExit):
        _script().main(["--submit", "x", "--config", "lane.toml", "--class", "1"])
    with pytest.raises(SystemExit):
        _script().main(["--run", "r", "--class", "1", "--stage", "gpu"])


def test_lanes_and_recipes_let_an_exports_relion_job_by(tmp_path) -> None:
    """busy: a RELION job reads and writes only its export's folder, so it holds up no
    series; the same journal entries under a recipe's name would."""

    script = _script()
    lanes = script.submit_lanes
    assert script.RELION_ACTION in lanes.APART
    project = tmp_path / "proj"
    lane = lanes.Plan(config=tmp_path / "lane.toml", project=str(project),
                      series=("TS_01",), stages=())
    jobs = [{"id": "77", "name": "relion-run2-class1", "state": "RUNNING"}]
    for recipe, expected in (("relion", []), ("repick", ["may be any of them"])):
        if (project / "journal.jsonl").exists():
            (project / "journal.jsonl").unlink()
        lanes.write_journal(str(project), {
            "event": "submit", "recipe": recipe, "id": "s1", "config": "x",
            "plan": {"recipe": recipe, "config": "x", "series": None},
        })
        lanes.write_journal(str(project), {
            "event": "submitted", "recipe": recipe, "id": "s1", "config": "x",
            "jobs": {recipe: "77"},
        })
        found = lanes.busy({}, lane, jobs)
        assert len(found) == len(expected)
        assert all(text in line for text, line in zip(expected, found, strict=True))


# --submit --before-after: did RELION improve on what it was given? Its job reconstructs
# the last Refine3D's particles at the poses it started from and at those it ended with.

OPTICS = ("rlnOpticsGroup", "rlnImageSize", "rlnTomoSubtomogramBinning", "rlnImagePixelSize")
PARTICLE_LABELS = (
    "rlnTomoName", "rlnTomoParticleName", "rlnCenteredCoordinateXAngst",
    "rlnCenteredCoordinateYAngst", "rlnCenteredCoordinateZAngst", "rlnAngleRot",
    "rlnAngleTilt", "rlnAnglePsi", "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst",
    "rlnRandomSubset", "rlnOpticsGroup",
)


def _refined(folder, *, finished=True, box=48, binning="4.000000", symmetry="C1"):
    """Refine3D/job002 of an export, with what a finished one writes that the
    reconstructions read, and the export's own particles.star."""

    from cryoet_pipeline.relion_export import RelionParticle, star_text, write_particles

    particles = [
        RelionParticle(tomogram=series, number=number,
                       centred_angstrom=(100.0 * number, -50.0, 20.0),
                       angles_deg=(10.0, 20.0, 30.0), half_set=1 + number % 2)
        for series, count in (("039", 3), ("096", 5)) for number in range(1, count + 1)
    ]
    write_particles(folder / "particles.star", particles)
    rows = [(p.tomogram, f"{p.tomogram}/{p.number}", *p.centred_angstrom, *p.angles_deg,
             0.0, 0.0, 0.0, p.half_set, 1) for p in particles]
    star = star_text([("optics", OPTICS, [(1, box, binning, 13.44)]),
                      ("particles", PARTICLE_LABELS, rows)])
    job = folder / "Refine3D" / "job002"
    job.mkdir(parents=True)
    names = ["run_it000_data.star", "run_it000_optimisation_set.star", "run_sampling.star"]
    if finished:
        names += ["run_data.star", "run_model.star", "run_optimisation_set.star"]
    for name in names:
        (job / name).write_text(star)
    (job / "run_sampling.star").write_text(
        f"\ndata_sampling_general\n\n_rlnSymmetryGroup {symmetry}\n\n")
    if finished:
        (job / "run_model.star").write_text(
            "\ndata_model_general\n\n_rlnCurrentResolution 38.8\n_rlnPixelSize 13.44\n\n")
    return job


def test_the_plan_reads_box_binning_and_symmetry_from_relions_own_files(
    tmp_path, monkeypatch
):
    script = _script()
    folder, _ = _export(tmp_path)
    _refined(folder, symmetry="C4")
    monkeypatch.setattr(script, "exported_tomograms",
                        lambda folder, project: {"039": "039:t", "096": "096:tomogram:fine:bin8"})
    plan, problems = script.before_after_plan(folder, "proj")
    assert problems == [] and plan.refine.name == "job002"
    assert (plan.box, plan.binning, plan.symmetry, plan.particles) == (48, 4, "C4", 8)
    # The series with most particles, and the stack binning the export used for it.
    assert plan.check["series"] == "096" and plan.check["tomogram"] == "096:tomogram:fine:bin8"
    assert plan.out == folder / "before_after" / "job002"
    text = script.before_after_text(plan)
    assert ("relion_tomo_reconstruct_particle --i Refine3D/job002/run_it000_optimisation_set.star"
            " \\\n    --o \"$OUT/mra/\" --b 96 --crop 48 --bin 4 --sym C4") in text
    assert ("relion_tomo_reconstruct_particle --i Refine3D/job002/run_optimisation_set.star"
            " \\\n    --o \"$OUT/relion/\" --b 96 --crop 48 --bin 4 --sym C4") in text
    assert "relion_particle_check.py --project" in text and "--series 096" in text
    assert "--tomogram-id 096:tomogram:fine:bin8 --box 48" in text


@pytest.mark.parametrize(
    "change, said",
    [
        (lambda job: (job / "run_data.star").unlink(), "Refine3D/job002 has not finished"),
        (lambda job: (job / "run_it000_optimisation_set.star").unlink(),
         "has no run_it000_optimisation_set.star"),
        (lambda job: (job / "run_data.star").write_text(
            (job / "run_data.star").read_text().replace(" 4.000000 ", " 2.500000 ")),
         "not an even box and a whole binning"),
    ],
)
def test_the_plan_refuses_what_it_cannot_reconstruct(tmp_path, change, said):
    script = _script()
    folder, _ = _export(tmp_path)
    change(_refined(folder))
    plan, problems = script.before_after_plan(folder, "proj")
    assert plan is None and said in problems[0]


def test_without_the_tomograms_the_exports_check_is_left_out_and_said(tmp_path):
    script = _script()
    folder, _ = _export(tmp_path)  # its run "r" is no MRA run
    _refined(folder)
    plan, problems = script.before_after_plan(folder, "proj")
    assert problems == [] and plan.check is None
    assert plan.check_note.startswith("the export's own check is left out")
    text = script.before_after_text(plan)
    assert "relion_particle_check" not in text and "# the export's own check is left out" in text


def _half_maps(folder, last, seed):
    import mrcfile
    import numpy as np

    rng = np.random.default_rng(seed)
    box = 48
    frequency, half = np.fft.fftfreq(box) * box, np.fft.rfftfreq(box) * box
    z, y, x = np.meshgrid(frequency, frequency, half, indexing="ij")
    shells = np.sqrt(x * x + y * y + z * z)
    amplitude = 0.143 / 0.857 * np.exp((last + 0.5) / 2.0)
    white = np.fft.rfftn(rng.normal(size=(box,) * 3))
    signal = np.fft.irfftn(white * np.sqrt(amplitude * np.exp(-shells / 2.0)),
                           s=(box,) * 3, axes=(0, 1, 2))
    folder.mkdir(parents=True)
    for number in (1, 2):
        with mrcfile.new(folder / f"half{number}.mrc") as handle:
            handle.set_data((signal + rng.normal(size=signal.shape)).astype(np.float32))
            handle.voxel_size = 13.44


def test_the_jobs_script_reconstructs_both_and_show_relion_reads_it(tmp_path, monkeypatch):
    """The written script, run by bash with stand-ins for RELION: the two reconstructions
    with the same options, the export's check after them, and what show_relion makes of
    the half maps they leave."""

    import subprocess

    script = _script()
    folder, _ = _export(tmp_path)
    _refined(folder)
    monkeypatch.setattr(script, "exported_tomograms",
                        lambda folder, project: {"039": "039:t", "096": "096:t"})
    plan, _ = script.before_after_plan(folder, "proj")
    plan.out.mkdir(parents=True)
    job_script = plan.out / "before_after.sh"
    job_script.write_text(script.before_after_text(plan))
    made = tmp_path / "made"
    _half_maps(made / "mra", 10, 1)
    _half_maps(made / "relion", 18, 2)
    log = _stubs(tmp_path / "bin")
    stub = tmp_path / "bin" / "relion_tomo_reconstruct_particle"
    stub.write_text(f"""#!/bin/sh
echo "relion_tomo_reconstruct_particle $*" >> "{log}"
while [ $# -gt 0 ]; do
    case "$1" in --o) out="$2"; shift;; --i) set="$2"; shift;; esac; shift
done
case "$set" in *run_it000*) from="{made}/mra";; *) from="{made}/relion";; esac
mkdir -p "$out" && cp "$from/half1.mrc" "$from/half2.mrc" "$out"
""")
    stub.chmod(0o755)
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": str(tmp_path),
           "SLURM_CPUS_PER_TASK": "6"}
    result = subprocess.run(["bash", str(job_script)], capture_output=True, text=True,
                            env=env, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    calls = log.read_text().splitlines()
    assert calls == [
        "relion_tomo_reconstruct_particle --i Refine3D/job002/run_it000_optimisation_set.star "
        "--o before_after/job002/mra/ --b 96 --crop 48 --bin 4 --sym C1 --j 6",
        "relion_tomo_reconstruct_particle --i Refine3D/job002/run_optimisation_set.star "
        "--o before_after/job002/relion/ --b 96 --crop 48 --bin 4 --sym C1 --j 6",
    ]
    codes = (plan.out / "exit_codes.txt").read_text().split("\n")
    assert codes[:2] == ["mra 0", "relion 0"]
    # The check ran, on a project that is none, and failed; the job went on regardless.
    assert codes[2].startswith("export_check ") and codes[2] != "export_check 0"
    assert "--series 096" in (plan.out / "before_after.sh").read_text()

    import show_relion

    found = show_relion.read_export(folder)["refine"][0]["before_after"]
    assert found["state"] == "measured" and found["judgement"]["verdict"] == "better"
    assert any("the export's check stopped" in one for one in found["checks"])


def _refine3d(state):
    _refined(state.folder)


def test_the_before_after_dry_run_takes_a_cpu_stage_and_writes_nothing(
    submitting, monkeypatch, capsys
):
    script = submitting.script
    monkeypatch.setattr(script, "exported_tomograms", lambda folder, project: {"096": "096:t"})
    assert submitting.run("--before-after", "--dry-run") == 0
    assert "has no Refine3D job" in capsys.readouterr().err
    _refine3d(submitting)
    monkeypatch.setenv("MPI", "4")  # relion_commands.sh's; the reconstructions take none
    assert submitting.run("--before-after", "--dry-run") == 0
    out = capsys.readouterr()
    assert "would refuse" not in out.err
    command = next(line for line in out.out.splitlines() if "sbatch --parsable" in line)
    assert (
        "--nodes=1 --ntasks=1 --cpus-per-task=8 --time=02:00:00 --partition=normal "
        "--mem=32G --job-name=relion-ba-run2-class1 "
        f"--chdir={submitting.folder.resolve()} --export=ALL "
        "--wrap 'bash before_after/job002/before_after.sh'"
    ) in command
    assert "before and after: RELION reconstructs the 8 particles of Refine3D/job002" in out.out
    assert "checks the export's geometry on series 096 (096:t)" in out.out
    row = submitting.journal()[-1]
    assert row["recipe"] == "relion-before-after" and row["plan"]["refine"] == "job002"
    assert row["plan"]["script_sha256"] and "commands_sha256" not in row["plan"]
    assert not (submitting.folder / "before_after").exists() and submitting.sbatch == []


def test_a_gpu_stage_lends_where_it_runs_but_no_gpu(submitting, monkeypatch, capsys):
    _refine3d(submitting)
    assert submitting.run("--before-after", "--stage", "gpu", "--dry-run") == 0
    command = next(line for line in capsys.readouterr().out.splitlines()
                   if "sbatch --parsable" in line)
    assert "--partition=gpu" in command and "--mem=64G" in command and "gres" not in command


def test_the_assistant_submits_the_before_after_it_showed(submitting, capsys):
    _refine3d(submitting)
    submitting.assistant = True
    reason = "Anna asked whether RELION improved class 1"
    assert submitting.run("--before-after", "--reason", reason) == 2
    assert "no dry run of it is on record" in capsys.readouterr().err
    # The class's own submission's dry run is not this one's.
    assert submitting.run("--dry-run") == 0
    assert submitting.run("--before-after", "--reason", reason) == 2
    assert submitting.run("--before-after", "--dry-run") == 0
    assert submitting.run("--before-after", "--reason", reason) == 0
    out = capsys.readouterr().out
    assert "submitted: job 4101023" in out
    assert f"once it has ended: python3 scripts/show_relion.py {submitting.folder.resolve()}" in out
    [command] = submitting.sbatch
    assert command[-2:] == ["--wrap", "bash before_after/job002/before_after.sh"]
    written = submitting.folder / "before_after" / "job002" / "before_after.sh"
    assert written.is_file() and "relion_tomo_reconstruct_particle" in written.read_text()
    closing = submitting.journal()[-1]
    assert closing["event"] == "submitted" and closing["recipe"] == "relion-before-after"
    assert closing["jobs"] == {"relion-before-after": "4101023"}
    # Made once: a second one is refused, by the journal and by the folder.
    assert submitting.run("--before-after", "--dry-run") == 0
    assert "is there already" in capsys.readouterr().err


def test_a_refused_sbatch_leaves_no_before_after_folder(submitting, monkeypatch, capsys):
    _refine3d(submitting)
    script = submitting.script

    def refuses(command):
        raise script.submit_lanes.SubmitError("sbatch refused it: QOSMaxSubmitJobPerUserLimit", [])

    monkeypatch.setattr(script, "relion_sbatch", refuses)
    assert submitting.run("--before-after") == 2
    assert "QOSMaxSubmitJobPerUserLimit" in capsys.readouterr().err
    assert not (submitting.folder / "before_after" / "job002").exists()
    assert submitting.journal()[-1]["event"] == "submit-failed"


def test_a_before_after_job_in_the_queue_holds_the_next(submitting, capsys):
    _refine3d(submitting)
    submitting.queue = [{"id": "79", "name": "relion-ba-run2-class1", "state": "PENDING",
                         "workdir": str(submitting.folder)}]
    assert submitting.run("--before-after", "--dry-run") == 0
    assert "job 79 (relion-ba-run2-class1, pending) runs this export's" in capsys.readouterr().err
    assert "relion-before-after" in submitting.script.submit_lanes.APART


def test_before_after_goes_with_submit() -> None:
    with pytest.raises(SystemExit):
        _script().main(["--run", "r", "--class", "1", "--before-after"])
