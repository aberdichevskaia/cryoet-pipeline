"""Where a lane stands, for the page that follows it: step 2 of docs/dashboard.md.

The page polls /api/status every few seconds. That answer is cheap: the registry's
revision (modification times, no parsing) and the last snapshot of the lane, which
is `scripts/show_project.py --json` as the terminal assistant reads it, with each
step's last run, its QC and warnings, and the lane's Slurm jobs.

show_project.py calls sacct and squeue and takes seconds (4.7 s for gag-bin8 on
Munich's login node, 15 December 2026), so it never runs inside a request: a
request starts it in a thread when the snapshot is older than a minute and no run
is under way, and answers with the snapshot it has, saying when it was taken. However
many pages are open, the cluster is asked at most once a minute. A failed run keeps
the last good snapshot and adds the error, so a page keeps showing the last state
it knew and says how old it is.

`scripts/show_failure.py --json` gives the log lines that matter for a step that
crashed, and for the jobs a step failed in before it passed when run again
(`--earlier-excerpts`), asked by a page when a person opens that step, and kept
for a minute too.
`scripts/show_mra.py --json` says where a classification run stands (the iteration a
job is on, the estimate of the rest from the run's own search rate), asked while a page
shows that run, and kept for a minute: it asks squeue about the run's job.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

EVERY_SECONDS = 60.0
TIMEOUT_SECONDS = 180.0

Runner = Callable[[Sequence[str]], str]
"""Runs one of the repository's show_*.py scripts and returns its stdout."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def script_runner(root: Path) -> Runner:
    """The scripts of this clone, with this clone's code, in this Python."""

    def run(arguments: Sequence[str]) -> str:
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(root / "src"), *filter(None, environment.get("PYTHONPATH", "").split(os.pathsep))])
        done = subprocess.run([sys.executable, *arguments], cwd=root, env=environment,
                              capture_output=True, text=True, timeout=TIMEOUT_SECONDS)
        if done.returncode != 0 and not done.stdout.strip():
            raise RuntimeError(done.stderr.strip().splitlines()[-1] if done.stderr.strip()
                               else f"exit {done.returncode}")
        return done.stdout

    return run


class Snapshot:
    """One command's last good answer, asked again in a thread when it is old."""

    def __init__(self, arguments: Sequence[str], runner: Runner, *,
                 every: float = EVERY_SECONDS, clock: Callable[[], float] = time.monotonic
                 ) -> None:
        self.arguments = list(arguments)
        self.runner = runner
        self.every = every
        self.clock = clock
        self.data: Any = None
        self.checked: str | None = None
        self.took: float | None = None
        self.error: str | None = None
        self.failed_at: str | None = None
        self.asked_at: float | None = None
        self.running = False
        self._lock = threading.Lock()

    def _refresh(self) -> None:
        began = self.clock()
        try:
            data = json.loads(self.runner(self.arguments))
        except Exception as exc:  # noqa: BLE001 - kept and shown, the last good data stays
            with self._lock:
                self.error = f"{type(exc).__name__}: {exc}"
                self.failed_at = _now()
                self.running = False
            return
        with self._lock:
            self.data = data
            self.checked = _now()
            self.took = round(self.clock() - began, 1)
            self.error = None
            self.running = False

    def ask(self, *, wait: bool = False) -> dict[str, Any]:
        """The snapshot as it is; a new run started in a thread if it is old."""

        with self._lock:
            old = self.asked_at is None or self.clock() - self.asked_at >= self.every
            start = old and not self.running
            if start:
                self.running = True
                self.asked_at = self.clock()
        if start:
            thread = threading.Thread(target=self._refresh, daemon=True, name="status")
            thread.start()
            if wait:
                thread.join(TIMEOUT_SECONDS)
        with self._lock:
            return {"data": self.data, "checked": self.checked, "took": self.took,
                    "error": self.error, "failed_at": self.failed_at if self.error else None,
                    "running": self.running}


class LaneStatus:
    """The lane's snapshot and its failures' excerpts, for one server."""

    def __init__(self, root: Path, lane: Path | None, *, runner: Runner | None = None,
                 every: float = EVERY_SECONDS) -> None:
        self.root = root
        self.lane = lane
        self.runner = runner or script_runner(root)
        self.every = every
        self.project = (Snapshot([str(root / "scripts" / "show_project.py"), str(lane), "--json"],
                                 self.runner, every=every) if lane is not None else None)
        self.failures: dict[tuple[str, str], Snapshot] = {}
        self.runs: dict[Path, Snapshot] = {}
        self._guard = threading.Lock()

    def lane_document(self) -> dict[str, Any]:
        if self.project is None:
            return {"data": None, "checked": None, "took": None, "running": False,
                    "failed_at": None,
                    "error": "this server was started with --project, not --lane: it has no "
                             "lane to follow"}
        return self.project.ask()

    def failure(self, series: str, step: str) -> dict[str, Any]:
        """show_failure.py for one step of one series, waited for: a person asked."""

        if self.lane is None:
            raise KeyError("this server was started without a lane")
        if not series.replace("_", "").replace("-", "").replace(".", "").isalnum() \
                or not step.replace("-", "").isalnum():
            raise KeyError(f"no step {step} of {series}")
        with self._guard:
            snapshot = self.failures.get((series, step))
            if snapshot is None:
                snapshot = Snapshot([str(self.root / "scripts" / "show_failure.py"),
                                     str(self.lane), "--series", series, "--step", step,
                                     "--earlier-excerpts", "--json"],
                                    self.runner, every=self.every)
                self.failures[(series, step)] = snapshot
        return snapshot.ask(wait=True)

    def mra(self, run: Path) -> dict[str, Any]:
        """show_mra.py for one run folder (the caller checked it is one): waited for
        the first time, then the last answer while the next is asked."""

        with self._guard:
            snapshot = self.runs.get(run)
            if snapshot is None:
                snapshot = Snapshot([str(self.root / "scripts" / "show_mra.py"), str(run),
                                     "--json"], self.runner, every=self.every)
                self.runs[run] = snapshot
        return snapshot.ask(wait=snapshot.data is None and snapshot.error is None)
