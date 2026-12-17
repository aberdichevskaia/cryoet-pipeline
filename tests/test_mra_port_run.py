"""scripts/mra_port_run.py: a project computed again and compared, or only set up and
computed, or a new run set up from an export without Dynamo; each written in the
run-record layout, and a run begun in Dynamo's layout carried on in it."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from test_dynamo_mra_project import _project
from test_mra_setup import _export, _write_mrc

from tomobear.dynamo_mra_project import plan_from_dynamo, run_mra_project
from tomobear.particle_tables import read_particle_table
from tomobear.runs import completed

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "mra_port_run.py"


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *arguments], capture_output=True,
                          text=True, check=False)


def test_a_project_only_set_up_is_computed_with_nothing_to_compare(tmp_path: Path) -> None:
    # The fake project holds what Dynamo's setup leaves: settings, starting tables and
    # every iteration's card, and no iteration computed.
    project, _ = _project(tmp_path)
    result = _run(str(project), "--device", "numpy")
    assert result.returncode == 0, result.stderr
    assert "mra_t was set up and not computed by Dynamo: nothing to compare" in result.stdout
    run = tmp_path / "mra_t_port"
    assert all(completed(run / node) is not None for node in ("setup", "ite_0001", "ite_0002"))
    assert not (run / "log.txt").exists() and not (run / "settings").exists()
    # Each iteration's time, and how much of it was the search.
    for number in (1, 2):
        assert re.search(rf"^ite_{number:04d}: class 1 \d+, class 2 \d+; \d+\.\d min, "
                         r"\d+\.\d of it searching$", result.stdout, re.MULTILINE), result.stdout
    again = _run(str(project), "--compare-only")
    assert again.returncode != 0 and "nothing to compare" in again.stderr
    # Submitted again, as a job out of time is: the run is there, finished.
    again = _run(str(project), "--device", "numpy")
    assert again.returncode == 0, again.stderr
    assert "mra_t_port: all 2 iterations finished before; nothing to compute" in again.stdout


def test_a_new_run_is_set_up_from_an_export_without_dynamo(tmp_path: Path) -> None:
    export = _export(tmp_path)
    arguments = ("--export", str(export), "--name", "mra_n", "--seeds", "noise noise",
                 "--mask-radius", "5", "--schedule", "coarse_to_fine", "--first-lowpass", "50",
                 "--shift-limit", "2", "--iterations", "1", "--device", "numpy")
    result = _run(*arguments)
    assert result.returncode == 0, result.stderr
    assert "seed 1: noise" in result.stdout
    assert ("round 1: 1 iteration(s), low-pass 3 px (53.3 A), cone and in-plane 31.2 deg in "
            "10.4 deg steps") in result.stdout
    assert "mra_n was set up from" in result.stdout
    run = export / "mra_n"
    assert completed(run / "ite_0001") is not None
    asked = json.loads((run / "plan.json").read_text())
    setup = asked["setup"]
    assert setup["variables"]["seeds"] == ["noise", "noise"]
    assert asked["iterations"][0]["search"]["shift_limit"] == 2.0
    assert "shifts: up to 2 px (20.0 A) from the box centre in every round" in result.stdout
    assert completed(run / "ite_0001").execution_params == {"kernel": "numpy", "workers": 1}
    # Submitted again: the plan made again is the run's, and it is finished.
    again = _run(*arguments)
    assert again.returncode == 0, again.stderr
    assert "mra_n: all 1 iterations finished before; nothing to compute" in again.stdout
    # A folder that is not a run of the pipeline's, a Dynamo project say, is refused.
    other = _run(*("mra_t" if argument == "mra_n" else argument for argument in arguments))
    assert other.returncode == 1
    assert other.stderr.startswith(f"REFUSED: {export / 'mra_t'} holds files but no plan.json")
    # Anti-aliased: the plan names it in the global round, and the log says so.
    shrunk = _run("--export", str(export), "--name", "mra_a", "--seeds", "noise noise",
                  "--mask-radius", "5", "--schedule", "coarse_to_fine", "--first-lowpass", "50",
                  "--global-rounds", "1", "--global-step", "60", "--antialias",
                  "--iterations", "1", "--device", "numpy")
    assert shrunk.returncode == 0, shrunk.stderr
    assert "particles at 10 px of 16 (low-passed to its Nyquist first)" in shrunk.stdout
    searches = [item["search"] for item in
                json.loads((export / "mra_a" / "plan.json").read_text())["iterations"]]
    assert [search.get("antialias", False) for search in searches] == [True]
    alone = _run("--export", str(export), "--name", "mra_b", "--seeds", "noise noise",
                 "--antialias", "--device", "numpy")
    assert alone.returncode == 1 and "antialias changes only global rounds" in alone.stderr
    # The setup's refusals end the script with REFUSED, not a traceback.
    refused = _run("--export", str(export), "--name", "x", "--seeds", "subset subset",
                   "--device", "numpy")
    assert refused.returncode == 1
    assert refused.stderr.strip() == ("REFUSED: the setup: 12 particles cannot give 2 disjoint "
                                      "subsets of 300")
    both = _run(str(export / "mra_t"), "--export", str(export), "--seeds", "noise noise")
    assert both.returncode == 2 and "one of them" in both.stderr


def test_rounds_iterations_and_refine_levels_are_asked_for_by_flag(tmp_path: Path) -> None:
    export = _export(tmp_path)
    shaped = ("--export", str(export), "--name", "mra_s", "--seeds", "noise noise",
              "--mask-radius", "5", "--schedule", "coarse_to_fine", "--first-lowpass", "50",
              "--rounds", "2", "--iterations-per-round", "1 2", "--refine-levels", "0")
    # Only the first iteration is computed; the setup's record names every round.
    result = _run(*shaped, "--iterations", "1", "--device", "numpy")
    assert result.returncode == 0, result.stderr
    assert "round 2: 2 iteration(s), low-pass 7 px" in result.stdout
    assert "refined 0 times" in result.stdout
    asked = json.loads((export / "mra_s" / "plan.json").read_text())
    assert [(one["iterations"], one["refine"]) for one in asked["setup"]["derived"]["rounds"]] \
        == [(1, 0), (2, 0)]
    assert asked["iterations"][0]["search"]["refine"] == 0
    wrong = _run(*shaped[:-1], "two", "--device", "numpy")
    assert wrong.returncode == 1 and "REFUSED: --refine-levels takes whole numbers" in wrong.stderr
    fixed = _run("--export", str(export), "--name", "x", "--seeds", "noise noise",
                 "--rounds", "2", "--device", "numpy")
    assert fixed.returncode == 1 and "one band in one round" in fixed.stderr
    # A Dynamo project searches as Dynamo set it up.
    project = _run(str(export / "mra_t"), "--rounds", "3", "--device", "numpy")
    assert project.returncode == 2 and "--rounds sets up a new run" in project.stderr
    project = _run(str(export / "mra_t"), "--angular-step", "9", "--device", "numpy")
    assert project.returncode == 2 and "--angular-step sets up a new run" in project.stderr


def test_angular_steps_are_asked_for_by_flag(tmp_path: Path) -> None:
    export = _export(tmp_path)
    stepped = ("--export", str(export), "--name", "mra_a", "--seeds", "noise noise",
               "--mask-radius", "5", "--schedule", "coarse_to_fine", "--first-lowpass", "50",
               "--rounds", "2", "--global-rounds", "1", "--refine-levels", "1")
    result = _run(*stepped, "--angular-step", "20 9", "--iterations", "1", "--device", "numpy")
    assert result.returncode == 0, result.stderr
    assert "360 deg in 20.0 deg steps refined 1 times by 2 to 10.0 deg" in result.stdout
    asked = json.loads((export / "mra_a" / "plan.json").read_text())
    assert asked["setup"]["variables"]["angular_step_deg"] == [20.0, 9.0]
    assert [one["sampling_deg"] for one in asked["setup"]["derived"]["rounds"]] == [20.0, 9.0]
    wrong = _run(*stepped, "--angular-step", "fine", "--device", "numpy")
    assert wrong.returncode == 1 and "REFUSED: --angular-step takes degrees" in wrong.stderr
    both = _run(*stepped, "--angular-step", "9", "--global-step", "30", "--device", "numpy")
    assert both.returncode == 1 and "leave out global_step" in both.stderr


def test_dynamos_round_settings_are_asked_for_by_flag(tmp_path: Path) -> None:
    export = _export(tmp_path)
    base = ("--export", str(export), "--name", "mra_d", "--seeds", "noise noise",
            "--mask-radius", "5", "--schedule", "coarse_to_fine", "--rounds", "2")
    result = _run(*base, "--lowpass", "50 30", "--highpass", "1", "--inplane-range", "30 20",
                  "--inplane-step", "3", "--refine-factor", "1.5", "--search-box", "12 16",
                  "--shift-limit", "3 2", "--shift-centre", "previous", "--iterations", "1",
                  "--device", "numpy")
    assert result.returncode == 0, result.stderr
    asked = json.loads((export / "mra_d" / "plan.json").read_text())
    assert asked["setup"]["variables"]["lowpass_angstrom"] == [50.0, 30.0]
    assert asked["setup"]["variables"]["first_lowpass_angstrom"] is None
    search = asked["iterations"][0]["search"]
    assert (search["low"], search["high"], search["inplane_range"], search["inplane_sampling"],
            search["refine_factor"], search["dim"], search["shift_limit"],
            search["area_search_modus"]) == (3.0, 1.0, 30.0, 3.0, 1.5, 12, 3.0, 2)
    second = asked["setup"]["derived"]["rounds"][1]
    assert (second["low_px"], second["inplane_range_deg"], second["dim_px"]) == (5, 20.0, 16)
    assert "particles at 12 px of 16; in-plane 30.0 deg in 3.0 deg steps" in result.stdout
    # Refused before anything is read: what --lowpass replaces, and a box beside the
    # global rounds' full one.
    both = _run(*base, "--lowpass", "50 30", "--first-lowpass", "60", "--device", "numpy")
    assert both.returncode == 2 and "leave out --first-lowpass" in both.stderr
    boxes = _run(*base, "--search-box", "12", "--global-full-box", "--device", "numpy")
    assert boxes.returncode == 2 and "leave out --global-full-box" in boxes.stderr
    # Refused by the setup.
    wrong = _run(*base, "--highpass", "low", "--device", "numpy")
    assert wrong.returncode == 1 and "REFUSED: --highpass takes Fourier px" in wrong.stderr
    centre = _run(*base, "--shift-centre", "middle", "--device", "numpy")
    assert centre.returncode == 1 and "shift_centre is 'box'" in centre.stderr
    # A Dynamo project searches as Dynamo set it up; a lane's [mra] gives them.
    project = _run(str(export / "mra_t"), "--refine-factor", "1.5", "--device", "numpy")
    assert project.returncode == 2 and "--refine-factor sets up a new run" in project.stderr
    lane = _run("--config", str(tmp_path / "lane.toml"), "--source", str(tmp_path), "--series",
                "a", "--name", "n", "--shift-centre", "previous")
    assert lane.returncode == 2 and "leave out --shift-centre" in lane.stderr


def test_a_computed_project_is_run_again_and_compared(tmp_path: Path) -> None:
    # A computed project in Dynamo's layout, made by the port itself: the same code again,
    # in the run-record layout, agrees everywhere.
    project, _ = _project(tmp_path)
    run_mra_project(plan_from_dynamo(project), tmp_path / "computed", log=lambda _: None)
    result = _run(str(tmp_path / "computed"), "--device", "numpy", "--name", "again")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "again" / "plan.json").is_file()
    assert "again against computed:" in result.stdout
    for number in (1, 2):
        assert (f"iteration {number}: same class 12 of 12 (100.0%); their poses: rotation "
                "median 0.000") in result.stdout
    assert "classes with chance levels" in result.stdout


def test_a_run_begun_in_dynamos_layout_is_carried_on_in_it(tmp_path: Path) -> None:
    project, _ = _project(tmp_path)
    run = tmp_path / "mra_t_port"
    run_mra_project(plan_from_dynamo(project, iterations=1), run, log=lambda _: None)
    result = _run(str(project), "--device", "numpy")
    assert result.returncode == 0, result.stderr
    assert ("mra_t_port was begun in Dynamo's layout (before 2026-11-05) and is carried on in "
            "it") in result.stdout
    assert (run / "log.txt").read_text() == "iteration 1 ok\niteration 2 ok\n"
    assert not (run / "plan.json").exists()


def test_a_classification_mask_is_asked_for_by_flag(tmp_path: Path) -> None:
    export = _export(tmp_path)
    block = np.zeros((16,) * 3)
    block[3:11, 5:13, 2:9] = 1
    path = _write_mrc(tmp_path / "block.mrc", block)
    result = _run("--export", str(export), "--name", "mra_c", "--seeds", "noise noise",
                  "--mask-radius", "5", "--schedule", "coarse_to_fine", "--rounds", "2",
                  "--classification-mask", str(path), "--iterations", "1", "--device", "numpy")
    assert result.returncode == 0, result.stderr
    asked = json.loads((export / "mra_c" / "plan.json").read_text())
    assert asked["setup"]["files"]["classification_mask_file"] == str(path.resolve())
    assert (export / "mra_c" / "setup" / "classification_mask.mrc").exists()
    columns, _ = read_particle_table(export / "mra_c" / "ite_0001" / "particles.parquet")
    assert "classification_cc" in columns
    # A Dynamo project classifies under its own settings/mask_classification.em; a
    # lane's [mra] gives the mask.
    project = _run(str(export / "mra_t"), "--classification-mask", str(path), "--device",
                   "numpy")
    assert (project.returncode == 2
            and "--classification-mask sets up a new run" in project.stderr)
    lane = _run("--config", str(tmp_path / "lane.toml"), "--source", str(tmp_path), "--series",
                "a", "--name", "n", "--classification-mask", str(path))
    assert lane.returncode == 2 and "leave out --classification-mask" in lane.stderr


def test_a_symmetry_is_asked_for_by_flag(tmp_path: Path) -> None:
    export = _export(tmp_path)
    base = ("--export", str(export), "--seeds", "noise noise", "--mask-radius", "5",
            "--schedule", "coarse_to_fine", "--rounds", "2", "--iterations", "2",
            "--device", "numpy")
    result = _run(*base, "--name", "mra_s", "--symmetry", "c1 c3")
    assert result.returncode == 0, result.stderr
    asked = json.loads((export / "mra_s" / "plan.json").read_text())
    assert [item.get("symmetry") for item in asked["iterations"]] == [None, "c3"]
    assert all(item["fourier_masks"] for item in asked["iterations"])
    assert "symmetry by round: 1 c1, 2 c3" in result.stdout
    assert list((export / "mra_s" / "ite_0001").glob("fmask_*.mrc"))
    wrong = _run(*base, "--name", "mra_d2", "--symmetry", "d2")
    assert wrong.returncode == 1 and "dihedral" in wrong.stderr
    # A Dynamo project symmetrizes as its cards say; a lane's [mra] gives the symmetry.
    project = _run(str(export / "mra_t"), "--symmetry", "c2", "--device", "numpy")
    assert project.returncode == 2 and "--symmetry sets up a new run" in project.stderr
    lane = _run("--config", str(tmp_path / "lane.toml"), "--source", str(tmp_path), "--series",
                "a", "--name", "n", "--symmetry", "c2")
    assert lane.returncode == 2 and "leave out --symmetry" in lane.stderr


def test_an_axis_offset_is_asked_for_by_flag(tmp_path: Path) -> None:
    # dynamo_mra_setup.m's axis_offset (2026-12-17): the particles moved onto the axis.
    export = _export(tmp_path)
    base = ("--export", str(export), "--seeds", "noise noise", "--mask-radius", "5",
            "--schedule", "coarse_to_fine", "--rounds", "2", "--iterations", "1",
            "--device", "numpy", "--symmetry", "c4")
    result = _run(*base, "--name", "mra_a", "--axis-offset", "-0.45", "-0.45")
    assert result.returncode == 0, result.stderr
    asked = json.loads((export / "mra_a" / "plan.json").read_text())
    assert asked["setup"]["variables"]["axis_offset_px"] == [-0.45, -0.45, 0.0]
    assert "axis: every particle moved so that the axis through the centre + " \
        "(-0.45, -0.45, 0) px" in result.stdout
    for extra, words in ((["--axis-offset", "1"], "takes DX DY or DX DY DZ"),
                         (["--axis-offset", "1", "2", "--symmetry-expansion", "4"],
                          "leave out --axis-offset")):
        refused = _run(*base, "--name", "mra_b", *extra)
        assert refused.returncode == 2 and words in refused.stderr
    project = _run(str(export / "mra_t"), "--axis-offset", "1", "2", "--device", "numpy")
    assert project.returncode == 2 and "--axis-offset sets up a new run" in project.stderr
    lane = _run("--config", str(tmp_path / "lane.toml"), "--source", str(tmp_path), "--series",
                "a", "--name", "n", "--axis-offset", "1", "2")
    assert lane.returncode == 2 and "leave out --axis-offset" in lane.stderr
