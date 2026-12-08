"""scripts/early_stop_replay.py measures a finished run again as the runner measures it,
and its verdicts are where the runner's early stop ends a round."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_mra_setup import _export, _plan

from cryoet_pipeline.mra_runs import run_path, run_plan
from cryoet_pipeline.mra_stop import EarlyStop

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import early_stop_replay  # noqa: E402

QUIET = {"log": lambda _: None}
SHAPE = {"rounds": 2, "iterations": [3, 3], "refine_levels": 0}


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """One plan run twice on the same export: without early stop, then with it."""
    export = _export(tmp_path_factory.mktemp("replay"))
    plan = _plan(export, **SHAPE)
    whole, stopped = export / "mra_whole", export / "mra_stopped"
    run_plan(plan, whole, **QUIET)
    run_plan(plan, stopped, early_stop=EarlyStop(), **QUIET)
    return whole, stopped


def _files(run: Path) -> dict[str, float]:
    return {str(path.relative_to(run)): path.stat().st_mtime_ns
            for path in sorted(run.rglob("*")) if path.is_file()}


def test_the_replay_gives_the_measures_a_run_with_early_stop_kept(
        runs: tuple[Path, Path]) -> None:
    _, stopped = runs
    result = early_stop_replay.replay(stopped)
    assert [one.number for one in result.measured] == list(run_path(stopped).done)
    assert all(one.recorded is not None for one in result.measured)
    assert [one.shells for one in result.measured] == [one.recorded
                                                       for one in result.measured]
    assert result.measured[0].changed is None
    assert all(one.changed is not None for one in result.measured[1:])


def test_the_replay_of_the_whole_run_foresees_where_early_stop_ended_a_round(
        runs: tuple[Path, Path]) -> None:
    whole, stopped = runs
    stops = run_path(stopped).stops
    # The case is only a test if early stop ended a round of this plan.
    assert stops, "early stop ended no round of the test plan; change SHAPE"
    assert run_path(whole).done == (1, 2, 3, 4, 5, 6) and not run_path(whole).stops
    result = early_stop_replay.replay(whole, (1,))
    exact = [verdict.stop for verdict in result.verdicts if verdict.exact and verdict.stop]
    assert exact == [stops[0]]
    # The two runs computed the same iterations up to the stop, so measure the same.
    before = {one.number: one.shells for one in result.measured}
    again = {one.number: one.shells for one in early_stop_replay.replay(stopped).measured}
    assert all(before[number] == again[number] for number in again
               if number <= stops[0].after)


def test_the_script_prints_and_writes_nothing_into_the_run(
        runs: tuple[Path, Path], tmp_path: Path) -> None:
    whole, _ = runs
    script = ROOT / "scripts" / "early_stop_replay.py"
    before = _files(whole)
    out = tmp_path / "replay.json"
    result = subprocess.run([sys.executable, str(script), str(whole), "--patience", "1", "2",
                             "--json", str(out)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "6 of 6 planned iterations computed, rounds of 3, 3" in result.stdout
    assert "changed class" in result.stdout and "patience 2:" in result.stdout
    document = json.loads(out.read_text())
    assert len(document["iterations"]) == 6 and document["threshold"] == 0.5
    assert _files(whole) == before
    inside = subprocess.run([sys.executable, str(script), str(whole), "--json",
                             str(whole / "replay.json")], capture_output=True, text=True,
                            check=False)
    assert inside.returncode == 2 and "inside the run" in inside.stderr
