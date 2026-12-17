#!/usr/bin/env python3
"""The cluster side of scripts/open_dashboard: find a lane's results server, or start one.

    python scripts/dashboard_server.py ensure --lane configs/lanes/gag-bin8.toml \\
        --sbatch-arg=--partition=cpu_p --sbatch-arg=--qos=cpu_normal
    python scripts/dashboard_server.py stop --lane configs/lanes/gag-bin8.toml
    python scripts/dashboard_server.py list
    python scripts/dashboard_server.py status --job 45091171

Run on the login node, from the clone's root, by the launcher over ssh; a person can
run it too. What it says as it goes is on stderr; the one line a program reads is on
stdout, `TOMOBEAR-DASHBOARD` and JSON, after whatever a login prints.

ensure, for a lane (its [run] project and [lane] variant, as serve_results.py reads
them; the config must read and hold no unknown keys, but the project need not have
a registry yet):

1. a server whose record (outputs/.dashboard/, written by serve_results.py) says
   it listens, in a Slurm job that squeue still shows running, is answered as it is;
2. a job submitted earlier for this lane that is still queued or starting is waited
   for, so a second command does not start a second server; one on its way out
   (Slurm's COMPLETING, or its record says it stopped, as after `stop`) is not;
3. otherwise scripts/serve_results.sbatch is submitted with --sbatch-arg (the site's
   partition and QOS), and waited for until its record says it listens.

It waits at most --wait seconds. A job still queued then is left queued, and its
state and Slurm's reason are answered: the same command later finds it. A job that
ended without listening is answered with sacct's state and the end of its log.

A record whose job squeue no longer shows is stale and is never answered. A record
without a job (a server started by hand outside Slurm) is answered marked
unverified: the launcher's request through the tunnel decides.

stop cancels the lane's server job; list shows every record and its job's state.
status answers whether a server's job still runs, and how it ended if not (sacct's
state, its log): the launcher asks when a tunnel it had will not open again.
Nothing here touches the project or any pipeline job.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _records() -> Any:
    """src/tomobear/dashboard/records.py of this clone, loaded as a file: importing it
    as part of the package would import the package, pydantic's models among it, 2.2 s
    on Munich's login node (15 December 2026) for a module of the standard library only."""

    import importlib.util

    path = ROOT / "src" / "tomobear" / "dashboard" / "records.py"
    spec = importlib.util.spec_from_file_location("tomobear_dashboard_records", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_RECORDS = _records()
PROGRESS = _RECORDS.PROGRESS
machine_line = _RECORDS.machine_line
read_record = _RECORDS.read_record
record_path = _RECORDS.record_path
records_dir = _RECORDS.records_dir

JOB_SCRIPT = ROOT / "scripts" / "serve_results.sbatch"
# A job in these states may still come to listen; COMPLETING is a job on its way out.
STARTING = {"PENDING", "CONFIGURING", "RUNNING", "REQUEUED", "RESIZING", "SUSPENDED"}
POLL_SECONDS = 2.0


def say(text: str) -> None:
    print(f"{PROGRESS}{text}", file=sys.stderr, flush=True)


def lane_target(lane: Path, variant: str | None, mra: Path | None) -> dict[str, Any]:
    """The lane's project, label and folder of runs, refused as run_series refuses a
    config that does not read or holds keys nothing reads."""

    import run_series

    _, config = run_series.read_config(lane)
    run_series.check_keys(config, lane)
    name = (config.get("run") or {}).get("project")
    if not name:
        raise SystemExit(f"{lane}: no [run] project")
    project = Path(name) if Path(name).is_absolute() else ROOT / name
    label = variant or (config.get("lane") or {}).get("variant")
    folder = mra or project / "mra"
    return {"project": project, "variant": label, "mra": folder,
            "record": record_path(ROOT, project, label, folder)}


def job_state(job: str) -> dict[str, str] | None:
    """squeue's state, reason, node and end time for a job, or None once it is gone."""

    try:
        done = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T|%r|%N|%e"],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    line = done.stdout.strip().splitlines()
    if done.returncode != 0 or not line:
        return None
    state, reason, node, end = (line[0].split("|") + ["", "", "", ""])[:4]
    return {"state": state, "reason": reason, "node": node, "end": end}


def ended(job: str) -> str:
    """What sacct says of a job that left the queue, where sacct can be run."""

    try:
        done = subprocess.run(["sacct", "-n", "-X", "-j", job, "-o", "State,ExitCode,Elapsed"],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return "unknown (no sacct)"
    return " ".join(done.stdout.split()) or "unknown (sacct says nothing)"


def job_log(job: str) -> Path:
    """Where serve_results.sbatch's log is: the clone's root, as every job's."""

    return ROOT / f"slurm-tomobear-dashboard-{job}.log"


def log_tail(path: Path, lines: int = 15) -> list[str]:
    try:
        return path.read_text(errors="replace").splitlines()[-lines:]
    except OSError:
        return []


def live_record(target: dict[str, Any]) -> dict[str, Any] | None:
    """The lane's record if its server listens and its job still runs."""

    record = read_record(target["record"])
    if not record or record.get("state") != "ready":
        return None
    job = record.get("job_id")
    if not job:
        return {**record, "verified": False}
    state = job_state(str(job))
    if state is None or state["state"] != "RUNNING":
        return None
    return {**record, "verified": True, "job_end": state["end"]}


def job_file(target: dict[str, Any]) -> Path:
    return target["record"].with_suffix(".job")


def submit(target: dict[str, Any], lane: Path, sbatch_args: list[str],
           variant: str | None, mra: Path | None) -> str:
    command = ["sbatch", "--parsable", *sbatch_args, str(JOB_SCRIPT),
               "--lane", str(lane), "--handshake", str(target["record"]), "--host", "127.0.0.1"]
    if variant:
        command += ["--variant", variant]
    if mra:
        command += ["--mra", str(mra)]
    records_dir(ROOT).mkdir(parents=True, exist_ok=True)
    records_dir(ROOT).chmod(0o700)
    done = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, timeout=60)
    if done.returncode != 0:
        raise RuntimeError(f"sbatch refused the server job: {done.stderr.strip() or done.stdout}")
    job = done.stdout.strip().split(";")[0]
    job_file(target).write_text(job + "\n")
    return job


def wait_for(job: str, target: dict[str, Any], seconds: float) -> dict[str, Any]:
    """Until the job's record says it listens, the job leaves the queue, or time is up."""

    deadline = time.monotonic() + seconds
    said = None
    log = job_log(job)
    while True:
        record = read_record(target["record"])
        if record and str(record.get("job_id")) == job and record.get("state") == "ready":
            state = job_state(job)
            return {**record, "verified": True, "job_end": state["end"] if state else ""}
        state = job_state(job)
        if state is None:
            return {"state": "failed", "job_id": job, "reason": f"job {job} ended without "
                    f"listening: {ended(job)}", "log": str(log), "log_tail": log_tail(log)}
        message = f"job {job} {state['state'].lower()}" + (
            f" ({state['reason']})" if state["reason"] not in {"", "None"} else "") + (
            f" on {state['node']}" if state["node"] else "")
        if message != said:
            say(message)
            said = message
        if time.monotonic() >= deadline:
            return {"state": state["state"].lower(), "job_id": job, "reason": message,
                    "log": str(log)}
        time.sleep(POLL_SECONDS)


def ensure(args: argparse.Namespace) -> dict[str, Any]:
    target = lane_target(args.lane, args.variant, args.mra)
    found = live_record(target)
    if found is not None:
        say(f"a server for this lane runs already: job {found.get('job_id') or '(none)'} "
            f"on {found['node']}, port {found['port']}")
        return {**found, "reused": True}
    try:
        job = job_file(target).read_text().strip()
    except OSError:
        job = ""
    state = job_state(job) if job else None
    record = read_record(target["record"]) or {}
    ending = str(record.get("job_id")) == job and record.get("state") == "stopped"
    if state is not None and state["state"] in STARTING and not ending:
        say(f"job {job}, submitted earlier for this lane, is {state['state'].lower()}: "
            "waiting for it")
    else:
        if state is not None:
            say(f"job {job}, this lane's last server, is ending "
                f"({'stopped' if ending else state['state'].lower()}): starting another")
        if not JOB_SCRIPT.is_file():
            raise RuntimeError(f"no {JOB_SCRIPT.relative_to(ROOT)} in this clone: it predates "
                               "the launcher")
        job = submit(target, args.lane, args.sbatch_arg, args.variant, args.mra)
        say(f"submitted the server as job {job}")
    return {**wait_for(job, target, args.wait), "reused": False}


def stop(args: argparse.Namespace) -> dict[str, Any]:
    target = lane_target(args.lane, args.variant, args.mra)
    record = read_record(target["record"]) or {}
    jobs = {str(record["job_id"])} if record.get("job_id") else set()
    try:
        jobs.add(job_file(target).read_text().strip())
    except OSError:
        pass
    stopped = []
    for job in sorted(one for one in jobs if one):
        if job_state(job) is not None:
            subprocess.run(["scancel", job], check=False, timeout=30)
            stopped.append(job)
    say(f"cancelled job {', '.join(stopped)}" if stopped else "no server job runs for this lane")
    return {"state": "stopped", "jobs": stopped}


def listing(_: argparse.Namespace) -> dict[str, Any]:
    found = []
    for path in sorted(records_dir(ROOT).glob("*.json")):
        record = read_record(path) or {}
        job = record.get("job_id")
        state = job_state(str(job)) if job else None
        found.append({"record": path.name, "project": record.get("project"),
                      "variant": record.get("variant"), "state": record.get("state"),
                      "job_id": job, "job_state": state["state"] if state else "gone",
                      "node": record.get("node"), "port": record.get("port")})
        say(f"{path.name}: {record.get('state')}, job {job} "
            f"{state['state'].lower() if state else 'gone'}, {record.get('node')}:"
            f"{record.get('port')}")
    if not found:
        say(f"no records in {records_dir(ROOT)}")
    return {"state": "listed", "servers": found}


def status(args: argparse.Namespace) -> dict[str, Any]:
    """A server's job as Slurm has it: running, or ended and how; says nothing on
    stderr, as the launcher asks it each time a tunnel does not open again."""

    job = args.job
    state = job_state(job)
    if state is not None:
        return {"state": state["state"].lower(), "job_id": job, "node": state["node"],
                "job_end": state["end"]}
    log = job_log(job)
    return {"state": "ended", "job_id": job, "reason": f"job {job} ended: {ended(job)}",
            "log": str(log), "log_tail": log_tail(log, 5)}


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("ensure", "stop"):
        one = commands.add_parser(name)
        one.add_argument("--lane", type=Path, required=True,
                         help="the lane config, relative to the clone's root")
        one.add_argument("--variant", default=None,
                         help="label of the picks, instead of the lane's")
        one.add_argument("--mra", type=Path, default=None,
                         help="folder of classification runs; default <project>/mra")
    ensure_parser = commands.choices["ensure"]
    ensure_parser.add_argument("--sbatch-arg", action="append", default=[],
                               help="passed to sbatch, such as --partition=cpu_p; repeat it")
    ensure_parser.add_argument("--wait", type=float, default=300.0,
                               help="seconds to wait for the job to listen (default 300)")
    commands.add_parser("list")
    commands.add_parser("status").add_argument("--job", required=True,
                                               help="the server's Slurm job")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = arguments().parse_args(argv)
    try:
        answer = {"ensure": ensure, "stop": stop, "list": listing,
                  "status": status}[args.command](args)
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        answer = {"state": "failed", "reason": str(error)}
    except SystemExit as refused:  # a lane config that does not read
        if isinstance(refused.code, int):
            raise
        answer = {"state": "failed", "reason": str(refused.code)}
    print(machine_line(answer), flush=True)
    return 0 if answer.get("state") not in {"failed"} else 1


if __name__ == "__main__":
    sys.exit(main())
