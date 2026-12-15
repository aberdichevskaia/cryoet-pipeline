"""Following a lane from the page (step 2 of docs/dashboard.md): the status the
page polls, which must stay cheap and never wait for Slurm, and the revisions that
tell a page its results changed."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import pytest
from test_dashboard import _get, _results

from tomobear.dashboard.mra import ClassificationRuns
from tomobear.dashboard.server import ResultsServer
from tomobear.dashboard.status import LaneStatus, Snapshot


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _wait_until(condition, seconds: float = 10) -> None:  # noqa: ANN001
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_slurm_is_asked_at_most_once_a_minute_whatever_the_number_of_pages() -> None:
    calls: list[list[str]] = []
    gate = threading.Event()

    def runner(arguments: Sequence[str]) -> str:
        calls.append(list(arguments))
        gate.wait(10)
        return json.dumps({"lane": "gag-bin8", "call": len(calls)})

    clock = Clock()
    snapshot = Snapshot(["show_project.py", "lane.toml", "--json"], runner, clock=clock)
    first = snapshot.ask()
    assert first["data"] is None and first["running"] is True  # answered at once, not waited
    for _ in range(50):  # fifty pages polling while the first run is under way
        assert snapshot.ask()["running"] is True
    gate.set()
    _wait_until(lambda: not snapshot.ask()["running"])
    assert len(calls) == 1
    done = snapshot.ask()
    assert done["data"] == {"lane": "gag-bin8", "call": 1} and done["checked"] and not done["error"]
    clock.now += 59
    snapshot.ask()
    assert len(calls) == 1
    clock.now += 2
    snapshot.ask()
    _wait_until(lambda: not snapshot.ask()["running"])
    assert len(calls) == 2


def test_a_failed_check_keeps_the_last_good_snapshot_and_says_why() -> None:
    answers = [json.dumps({"lane": "ok"}), RuntimeError("sacct: error: Slurm is down"),
               json.dumps({"lane": "back"})]

    def runner(arguments: Sequence[str]) -> str:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    clock = Clock()
    snapshot = Snapshot(["x"], runner, clock=clock)
    snapshot.ask(wait=True)
    checked = snapshot.ask()["checked"]
    clock.now += 61
    snapshot.ask(wait=True)
    after = snapshot.ask()
    assert after["data"] == {"lane": "ok"} and after["checked"] == checked
    assert after["error"] == "RuntimeError: sacct: error: Slurm is down"
    # When it failed, so that the page says which check, not only that one did.
    assert after["failed_at"] and not snapshot.ask()["running"]
    clock.now += 61
    snapshot.ask(wait=True)
    again = snapshot.ask()
    assert again["data"] == {"lane": "back"} and not again["error"] and not again["failed_at"]


def test_a_server_without_a_lane_says_so_and_refuses_odd_names(tmp_path: Path) -> None:
    status = LaneStatus(tmp_path, None)
    assert "no lane to follow" in status.lane_document()["error"]
    with pytest.raises(KeyError):
        status.failure("TS_01", "pick-particles")
    lane = LaneStatus(tmp_path, Path("lane.toml"), runner=lambda arguments: "{}")
    for series, step in [("../etc", "x"), ("TS_01", "a b"), ("TS_01;rm", "x")]:
        with pytest.raises(KeyError):
            lane.failure(series, step)


def test_the_failure_of_a_step_runs_show_failure_for_that_step(tmp_path: Path) -> None:
    asked: list[list[str]] = []

    def runner(arguments: Sequence[str]) -> str:
        asked.append(list(arguments))
        return json.dumps({"failures": [{"series": "TS_01", "step": "pick-particles",
                                         "lines": [{"line": 12, "text": "CUDA error"}]}]})

    status = LaneStatus(tmp_path, Path("configs/lanes/gag-bin8.toml"), runner=runner)
    answer = status.failure("TS_01", "pick-particles")
    assert answer["data"]["failures"][0]["lines"][0]["text"] == "CUDA error"
    assert asked == [[str(tmp_path / "scripts" / "show_failure.py"), "configs/lanes/gag-bin8.toml",
                      "--series", "TS_01", "--step", "pick-particles", "--earlier-excerpts",
                      "--json"]]
    status.failure("TS_01", "pick-particles")
    assert len(asked) == 1  # kept for a minute


def test_the_status_answer_carries_revisions_and_the_lane(tmp_path: Path) -> None:
    results = _results(tmp_path)
    runs = tmp_path / "mra"
    runs.mkdir()
    asked: list[str] = []

    def runner(arguments: Sequence[str]) -> str:
        asked.append(Path(arguments[0]).name)
        if asked[-1] == "show_mra.py":
            return json.dumps({"run": Path(arguments[1]).name, "state": "running", "current": 4})
        return json.dumps({"lane": "gag-bin8", "series": []})

    lane = LaneStatus(tmp_path, Path("lane.toml"), runner=runner)
    server = ResultsServer(("127.0.0.1", 0), results, "t0k",
                           classification=ClassificationRuns(runs, cache_dir=tmp_path / "c"),
                           status=lane)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base, cookie = f"http://127.0.0.1:{server.port}", f"{server.cookie_name}=t0k"
    try:
        assert _get(f"{base}/api/status")[0] == 403
        status, _, body = _get(f"{base}/api/status", cookie)
        first = json.loads(body)
        assert status == 200 and first["read"] is True
        assert first["revision"] == results.revision()
        _wait_until(lambda: json.loads(_get(f"{base}/api/status", cookie)[2])["lane"]["data"])
        lane_now = json.loads(_get(f"{base}/api/status", cookie)[2])["lane"]
        assert lane_now["data"]["lane"] == "gag-bin8"
        overview = json.loads(_get(f"{base}/api/project", cookie)[2])
        assert overview["revision"] == first["revision"]
        assert overview["classification_revision"] == first["classification_revision"]

        (runs / "run1").mkdir()
        (runs / "run1" / "plan.json").write_text("{}")
        second = json.loads(_get(f"{base}/api/status", cookie)[2])
        assert second["classification_revision"] != first["classification_revision"]
        assert second["revision"] == first["revision"]
        # Where that run stands: show_mra.py on its folder, once a minute at most.
        for _ in range(2):
            status, _, body = _get(f"{base}/api/mra-status/run1", cookie)
            assert status == 200 and json.loads(body)["data"] == {
                "run": "run1", "state": "running", "current": 4}
        assert asked.count("show_mra.py") == 1
        assert _get(f"{base}/api/mra-status/run2", cookie)[0] == 404
        assert _get(f"{base}/api/mra-status/..", cookie)[0] == 404
        registry = results.project / "artifacts.json"
        registry.write_text(registry.read_text() + "\n")
        third = json.loads(_get(f"{base}/api/status", cookie)[2])
        assert third["revision"] != first["revision"]
        assert _get(f"{base}/api/failure/..%2Fx/step", cookie)[0] == 404
        assert _get(f"{base}/favicon.ico")[0] == 204
    finally:
        server.shutdown()
        server.server_close()


def test_polls_are_not_logged_while_they_succeed(tmp_path: Path,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    server = ResultsServer(("127.0.0.1", 0), _results(tmp_path), "t0k")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base, cookie = f"http://127.0.0.1:{server.port}", f"{server.cookie_name}=t0k"
    try:
        capsys.readouterr()
        for _ in range(3):
            _get(f"{base}/api/status", cookie)
            _get(f"{base}/healthz")
        _get(f"{base}/api/status")  # refused: logged
        logged = capsys.readouterr().err.splitlines()
        assert len(logged) == 1 and '"GET /api/status HTTP/1.1" 403' in logged[0]
    finally:
        server.shutdown()
        server.server_close()
