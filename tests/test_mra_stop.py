"""cryoet_pipeline.mra_stop and early stop in an MRA run: a round ends once no class's
even/odd FSC reaches a finer shell than its best for `patience` iterations in a row."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_mra_setup import _export, _plan

from cryoet_pipeline import mra_runs
from cryoet_pipeline.mra_runs import Refused, run_path, run_plan
from cryoet_pipeline.mra_stop import (
    EarlyStop,
    Stop,
    Watch,
    fsc_shells,
    read_stops,
    round_spans,
    shells_of,
    write_stops,
)
from cryoet_pipeline.reports.classification_reader import read_classification
from cryoet_pipeline.runs import completed

ROOT = Path(__file__).resolve().parents[1]
QUIET = {"log": lambda _: None}


def _fed(spans, patience, measures):
    watch = Watch(spans, EarlyStop(patience=patience))
    return [watch.after(number, shells) for number, shells in measures]


def test_a_round_ends_after_patience_iterations_without_a_finer_shell() -> None:
    spans = [range(1, 4), range(4, 7)]
    one = _fed(spans, 1, [(1, {1: 3}), (2, {1: 4}), (3, {1: 4}), (4, {1: 4})])
    # Iteration 3 has not gained, but it is its round's last; iteration 4 ends round 2.
    assert one == [None, None, None, Stop(round=2, after=4, next=7, patience=1)]
    two = _fed(spans, 2, [(1, {1: 3}), (2, {1: 3}), (3, {1: 3}), (4, {1: 3}), (5, {1: 3})])
    # The count starts again with round 2, so it ends after two of its iterations.
    assert two == [None, None, None, None, Stop(round=2, after=5, next=7, patience=2)]
    assert Stop(round=1, after=2, next=4, patience=1).left_out == range(3, 4)


def test_back_at_its_best_is_no_gain_and_one_class_finer_or_nothing_measured_is() -> None:
    spans = [range(1, 6)]
    # Down a shell and back again: neither beats 5.
    assert _fed(spans, 2, [(1, {1: 5}), (2, {1: 4}), (3, {1: 5})])[-1] == \
        Stop(round=1, after=3, next=6, patience=2)
    # Class 2 finer is a gain, though class 1 fell back.
    assert _fed(spans, 1, [(1, {1: 5, 2: 3}), (2, {1: 4, 2: 4})]) == [None, None]
    # Nothing measured (no class with two members) is never a reason to stop.
    assert _fed(spans, 1, [(1, {1: 5}), (2, {}), (3, {})]) == [None, None, None]


def test_round_spans_follow_the_setups_rounds_as_far_as_the_plan_goes() -> None:
    rounds = [{"iterations": 2}, {"iterations": 3}]
    assert round_spans(rounds, 5) == [range(1, 3), range(3, 6)]
    assert round_spans(rounds, 3) == [range(1, 3), range(3, 4)]
    with pytest.raises(ValueError, match="hold 5 iterations, the plan 6"):
        round_spans(rounds, 6)


def test_early_stop_takes_a_whole_patience_and_only_the_fsc() -> None:
    for patience in (0, 1.5):
        with pytest.raises(ValueError, match="whole number of iterations"):
            EarlyStop(patience=patience)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="measures 'fsc'"):
        EarlyStop(criterion="classes")


def test_the_measure_counts_the_shells_held_at_half() -> None:
    rng = np.random.default_rng(1)
    box = 16
    mask = np.ones((box,) * 3)
    smooth = rng.standard_normal((box,) * 3)
    same, spacing = fsc_shells(smooth, smooth, mask, 10.0)
    assert same == box // 2 and spacing is None  # every shell holds; no crossing to report
    noise, crossing = fsc_shells(rng.standard_normal((box,) * 3),
                                 rng.standard_normal((box,) * 3), mask, 10.0)
    assert noise < 3
    assert shells_of({"class_2_fsc_shells": 4.0, "class_2_fsc_angstrom": 40.0,
                      "class_10_particles": 3.0, "seconds": 1.0}) == {2: 4}


def test_stops_are_read_back_as_written(tmp_path: Path) -> None:
    stops = {4: Stop(2, 4, 7, 1), 2: Stop(1, 2, 4, 1)}
    write_stops(tmp_path, stops)
    assert read_stops(tmp_path) == stops
    assert read_stops(tmp_path / "none") == {}


@pytest.fixture
def flat(monkeypatch: pytest.MonkeyPatch):
    """Every class measures 5 shells in every iteration: the first gains, then none."""

    def measured(particles, step, tilt_ranges, mask, spacing, *, workers=1):
        return {int(channel): (5, 20.0) for channel in step.surviving}

    monkeypatch.setattr(mra_runs, "class_shells", measured)


def test_a_stopped_round_is_left_out_and_the_next_starts_from_its_last(
    tmp_path: Path, flat: None,
) -> None:
    export = _export(tmp_path)
    plan = _plan(export, rounds=2, iterations=[3, 3], refine_levels=0)
    run = tmp_path / "mra_e"
    lines: list[str] = []
    run_plan(plan, run, early_stop=EarlyStop(), log=lines.append)

    assert sorted(path.name for path in run.iterdir()) == [
        "ite_0001", "ite_0002", "ite_0004", "plan.json", "setup", "stops.json"]
    assert "mra_e: round 1 ended after iteration 2: no class's even/odd FSC reached a finer " \
        "shell than its best for 1 iteration; iteration 3 left out" in lines
    assert any(line.endswith("iterations 5 to 6 left out") for line in lines)
    assert read_stops(run) == {2: Stop(1, 2, 4, 1), 4: Stop(2, 4, 7, 1)}
    # Iteration 4 started from iteration 2, and its fingerprint holds that.
    second, fourth = completed(run / "ite_0002"), completed(run / "ite_0004")
    assert second is not None and fourth is not None
    (previous,) = [item for item in fourth.inputs if item.slot == "previous"]
    assert (previous.path, previous.fingerprint) == ("ite_0002", second.fingerprint)
    assert fourth.metrics["class_1_fsc_shells"] == 5.0 and "fsc_seconds" in fourth.metrics
    path = run_path(run)
    assert (path.done, path.left_out, path.finished, path.computing) == (
        (1, 2, 4), (3, 5, 6), True, 3)
    assert json.loads((run / "plan.json").read_text())["early_stop"] == {
        "criterion": "fsc", "threshold": 0.5, "patience": 1}

    # Asked again, nothing is computed; asked another way, it is refused before anything
    # is written.
    again: list[str] = []
    run_plan(plan, run, early_stop=EarlyStop(), log=again.append)
    assert again == ["mra_e: all 3 iterations finished before (3 left out by early stop); "
                     "nothing to compute"]
    before = (run / "plan.json").read_text()
    with pytest.raises(Refused, match="round 1 ended after iteration 2.*asked again without "
                                      "early stop, it would go on otherwise"):
        run_plan(plan, run, **QUIET)
    with pytest.raises(Refused, match="asked again with stop_patience 2"):
        run_plan(plan, run, early_stop=EarlyStop(patience=2), **QUIET)
    assert (run / "plan.json").read_text() == before

    # The report reads the iterations computed and names the stops.
    report = read_classification(run, compute_initial_average=False)
    assert [one.number for one in report.iterations] == [1, 2, 4]
    assert (report.planned_iterations, report.left_out_iterations) == (3, 3)
    assert not [line for line in report.problems if "iteration" in line]
    rows = {(row.group, row.name): row.value for row in report.parameters}
    assert rows[("Early stop", "round 1")].endswith("iteration 3 left out")
    assert rows[("Early stop", "rule")].startswith(
        "a round ends when no class's even/odd FSC holds at 0.5 to a finer shell")
    assert "even/odd FSC at 0.5: class 1 5 shells (20 Å)" in (report.iterations[0].summary or "")


def test_early_stop_carries_a_run_on_only_where_it_has_not_gone_further(
    tmp_path: Path, flat: None,
) -> None:
    export = _export(tmp_path)
    plan = _plan(export, rounds=2, iterations=[3, 3], refine_levels=0)
    # Patience 3 never ends a round of three: every iteration is computed and measured.
    run = tmp_path / "mra_p"
    run_plan(plan, run, early_stop=EarlyStop(patience=3), **QUIET)
    assert run_path(run).done == (1, 2, 3, 4, 5, 6) and not (run / "stops.json").exists()
    with pytest.raises(Refused, match="went on from iteration 2 to 3; asked again with "
                                      "stop_patience 1, round 1 would end after iteration 2"):
        run_plan(plan, run, early_stop=EarlyStop(), **QUIET)

    # A run without early stop, only its first round computed (as --iterations 3 does),
    # carried on with it: the iterations done were not measured, so the rule starts with
    # the first that is.
    short = tmp_path / "mra_q"
    first = slice(0, 3)
    run_plan(replace(plan, settings=plan.settings[first], cards=plan.cards[first],
                     mra=plan.mra[first]), short, **QUIET)
    run_plan(plan, short, early_stop=EarlyStop(), **QUIET)
    assert run_path(short).done == (1, 2, 3, 4, 5)
    assert read_stops(short) == {5: Stop(2, 5, 7, 1)}


def test_early_stop_needs_the_rounds_of_the_pipelines_setup(tmp_path: Path) -> None:
    plan = _plan(_export(tmp_path), rounds=2, refine_levels=0)
    plan.setup["derived"].pop("rounds")
    with pytest.raises(Refused, match="early stop needs the rounds of a plan the pipeline's "
                                      "setup made"):
        run_plan(plan, tmp_path / "mra_d", early_stop=EarlyStop(), **QUIET)
    assert not (tmp_path / "mra_d" / "plan.json").exists()


def test_a_measured_run_keeps_each_classs_shells(tmp_path: Path) -> None:
    run = tmp_path / "mra_m"
    run_plan(_plan(_export(tmp_path), rounds=2, refine_levels=0), run,
             early_stop=EarlyStop(patience=1), **QUIET)
    records = [completed(run / f"ite_{number:04d}") for number in run_path(run).done]
    measured = [shells_of(record.metrics) for record in records if record is not None]
    assert any(measured)
    assert all(count >= 0 for one in measured for count in one.values())


def _port(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "mra_port_run.py"),
                           *arguments], capture_output=True, text=True, check=False)


def test_early_stop_is_asked_for_by_flag(tmp_path: Path) -> None:
    export = _export(tmp_path)
    asked = ("--export", str(export), "--name", "mra_f", "--seeds", "noise noise",
             "--mask-radius", "5", "--schedule", "coarse_to_fine", "--first-lowpass", "50",
             "--rounds", "2", "--refine-levels", "0", "--device", "numpy")
    result = _port(*asked, "--early-stop", "fsc", "--stop-patience", "2")
    assert result.returncode == 0, result.stderr
    assert json.loads((export / "mra_f" / "plan.json").read_text())["early_stop"][
        "patience"] == 2
    assert "even/odd FSC at 0.5: class" in result.stdout
    alone = _port(*asked, "--stop-patience", "2")
    assert alone.returncode == 2 and "--stop-patience goes with --early-stop fsc" in alone.stderr
    project = _port(str(export / "mra_t"), "--early-stop", "fsc", "--device", "numpy")
    assert project.returncode == 2 and "--early-stop needs the rounds" in project.stderr


def test_a_run_on_a_class_takes_the_last_iteration_early_stop_computed(
    tmp_path: Path, flat: None,
) -> None:
    pytest.importorskip("pyarrow")
    from test_mra_class_runs import SETUP
    from test_mra_from_registry import SERIES, _project

    from cryoet_pipeline.mra_setup import class_selection, plan_from_registry

    project = _project(tmp_path)
    plan = plan_from_registry(project, "bin8", SERIES, ["subset", "noise"], **SETUP, rounds=2,
                              iterations=[2, 2], refine_levels=0, **QUIET)
    run = project / "mra" / "first"
    run_plan(plan, run, early_stop=EarlyStop(), **QUIET)
    assert run_path(run).done == (1, 2, 3) and run_path(run).left_out == (4,)
    sizes = {int(name.split("_")[1]): count for name, count in
             completed(run / "ite_0003").metrics.items() if name.endswith("_particles")}
    channel = max(sizes, key=sizes.__getitem__)
    assert class_selection(run, [channel]).iteration == 3
    with pytest.raises(ValueError, match="early stop left out iteration 4 .round 2 ended "
                                         "after iteration 3"):
        class_selection(run, [channel], iteration=4)
