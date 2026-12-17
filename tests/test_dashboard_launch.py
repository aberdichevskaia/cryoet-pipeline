"""Opening the result pages from a laptop: the server's record, the cluster side
(scripts/dashboard_server.py) and the launcher (scripts/open_dashboard).

Slurm and ssh are stand-ins here: `squeue`, `sacct` and `sbatch` scripts on PATH
answer from files a test writes, and an `ssh` script prints a login banner and
the cluster side's line for a command, and forwards a port as `ssh -N -L` does
(saying "open failed" as ssh does when nothing listens at the far end). The
server behind the stand-in tunnel is the real one. What only the cluster can
show (the jump to a node, its host key, sbatch's real options) is checked there,
and said so in docs/dashboard.md.
"""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_report import _project

from tomobear.dashboard.data import ResultsProject
from tomobear.dashboard.records import (
    SENTINEL,
    host_keys,
    machine_line,
    parse_machine_line,
    read_record,
    record_key,
    record_path,
    write_record,
)
from tomobear.dashboard.server import ResultsServer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dashboard_server  # noqa: E402
import serve_results  # noqa: E402

LAUNCHER = ROOT / "scripts" / "open_dashboard"


# ---- the record ---------------------------------------------------------------------------


def test_a_record_is_replaced_whole_and_readable_by_its_owner_only(tmp_path: Path) -> None:
    path = tmp_path / "outputs" / ".dashboard" / "hiv-bin8-0123456789.json"
    write_record(path, {"state": "ready", "token": "t0k"})
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert read_record(path) == {"format": 1, "state": "ready", "token": "t0k"}
    write_record(path, {"state": "stopped"})
    assert read_record(path) == {"format": 1, "state": "stopped"}
    assert list(path.parent.iterdir()) == [path]  # no partial file left behind
    path.write_text("{")
    assert read_record(path) is None
    assert read_record(tmp_path / "none.json") is None


def test_records_live_in_the_clone_outputs_not_in_home(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TOMOBEAR_DASHBOARD_RECORDS", raising=False)
    found = record_path(tmp_path, tmp_path / "outputs" / "hiv", "bin8",
                        tmp_path / "outputs" / "hiv" / "mra")
    assert found.parent == tmp_path / "outputs" / ".dashboard"
    assert found.name.startswith("hiv-bin8-") and found.suffix == ".json"


def test_a_record_key_tells_lanes_and_clones_apart(tmp_path: Path) -> None:
    project = tmp_path / "a" / "hiv"
    project.mkdir(parents=True)
    other = tmp_path / "b" / "hiv"
    other.mkdir(parents=True)
    keys = {record_key(project, "bin8", project / "mra"),
            record_key(project, "bin4", project / "mra"),
            record_key(project, None, project / "mra"),
            record_key(project, "bin8", tmp_path / "runs"),
            record_key(other, "bin8", other / "mra")}
    assert len(keys) == 5
    assert record_key(project, "bin8", project / "mra") == record_key(
        project / ".." / "hiv", "bin8", project / "mra")


def test_the_machine_line_is_found_among_a_banner_and_greetings() -> None:
    answer = {"state": "ready", "port": 41451}
    text = "\n".join(["=====", "# Do NOT run jobs on Submit/Login Nodes",
                      f"{SENTINEL}not json", machine_line(answer), "bye"])
    assert parse_machine_line(text) == answer
    assert parse_machine_line("no line here") is None


def test_host_keys_are_read_as_type_and_key(tmp_path: Path) -> None:
    (tmp_path / "ssh_host_ed25519_key.pub").write_text("ssh-ed25519 AAAAC3Nz root@node\n")
    (tmp_path / "ssh_host_rsa_key.pub").write_text("ssh-rsa AAAAB3Nz\n")
    assert host_keys(tmp_path) == ["ssh-ed25519 AAAAC3Nz", "ssh-rsa AAAAB3Nz"]
    assert host_keys(tmp_path / "none") == []


# ---- a lane before its first result ----------------------------------------------------------


def _lane(tmp_path: Path, project: Path, extra: str = "") -> Path:
    lane = tmp_path / "lane.toml"
    lane.write_text(f'[lane]\nvariant = "bin8"\n{extra}\n[run]\nproject = "{project}"\n')
    return lane


def test_a_lane_without_a_registry_is_served_waiting_and_makes_no_project_folder(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    project = tmp_path / "outputs" / "fresh"
    handshake = tmp_path / "records" / "fresh.json"
    seen: dict[str, object] = {}

    def stop(self: ResultsServer) -> None:
        assert self.read.wait(60)
        seen["record"] = read_record(handshake)
        seen["overview"] = self.project.overview()
        raise KeyboardInterrupt

    monkeypatch.setattr(serve_results.ResultsServer, "serve_forever", stop)
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    assert serve_results.main(["--lane", str(_lane(tmp_path, project)),
                               "--handshake", str(handshake)]) == 0
    printed = capsys.readouterr().out
    assert "no registry yet" in printed and "the page waits" in printed
    record = seen["record"]
    assert isinstance(record, dict)
    assert record["state"] == "ready" and record["job_id"] == "4242"
    assert record["variant"] == "bin8" and record["host"] == "127.0.0.1"
    assert isinstance(record["port"], int) and len(record["token"]) >= 24
    overview = seen["overview"]
    assert isinstance(overview, dict)
    assert overview["series"] == [] and "no results yet" in overview["waiting"]
    assert read_record(handshake)["state"] == "stopped"  # type: ignore[index]
    assert not project.exists()
    # What the job prints goes to its log, a file in the clone: no token in it.
    assert record["token"] not in printed and "?token=" not in printed
    assert str(handshake) in printed


def test_a_server_ending_leaves_a_newer_servers_record_alone(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "outputs" / "fresh"
    handshake = tmp_path / "records" / "fresh.json"
    newer = {"state": "ready", "job_id": "5151", "port": 40001, "token": "newer"}

    def replaced(self: ResultsServer) -> None:
        assert self.read.wait(60)
        write_record(handshake, newer)  # the next server, started while this one ends
        raise KeyboardInterrupt

    monkeypatch.setattr(serve_results.ResultsServer, "serve_forever", replaced)
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    assert serve_results.main(["--lane", str(_lane(tmp_path, project)),
                               "--handshake", str(handshake)]) == 0
    assert read_record(handshake) == {"format": 1, **newer}


def test_a_lane_with_unknown_keys_is_refused_before_serving(tmp_path: Path) -> None:
    lane = _lane(tmp_path, tmp_path / "p", 'variantt = "x"')
    with pytest.raises(SystemExit, match="variantt"):
        serve_results.main(["--lane", str(lane)])


def test_the_revision_changes_when_the_registry_does(tmp_path: Path) -> None:
    project = _project(tmp_path)
    results = ResultsProject(project, cache_dir=tmp_path / "cache")
    first = results.revision()
    assert first is not None and results.overview()["revision"] == first
    registry = project / "artifacts.json"
    registry.write_text(registry.read_text() + " ")
    assert results.revision() != first
    assert ResultsProject(tmp_path / "none", cache_dir=tmp_path / "c").revision() is None


# ---- the cluster side ------------------------------------------------------------------


@pytest.fixture
def slurm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """squeue, sacct, sbatch and scancel stand-ins. squeue answers a job from
    <state>/<job>, sbatch records its arguments and, unless <state>/hold exists,
    writes the server's record as the job's server would."""

    state = tmp_path / "slurm"
    bin_dir = tmp_path / "bin"
    state.mkdir()
    bin_dir.mkdir()
    python = sys.executable
    scripts = {
        "squeue": f"""#!{python}
import sys, pathlib
job = sys.argv[sys.argv.index('-j') + 1]
found = pathlib.Path({str(state)!r}) / job
if not found.is_file():
    print('slurm_load_jobs error: Invalid job id specified', file=sys.stderr); sys.exit(1)
print(found.read_text().strip())
""",
        "sacct": f"""#!{python}
print('FAILED 1:0 00:00:03')
""",
        "scancel": f"""#!{python}
import sys, pathlib
pathlib.Path({str(state)!r}, 'cancelled').write_text(sys.argv[1])
(pathlib.Path({str(state)!r}) / sys.argv[1]).unlink(missing_ok=True)
""",
        "sbatch": f"""#!{python}
import json, sys, pathlib
state = pathlib.Path({str(state)!r})
(state / 'sbatch_args').write_text(json.dumps(sys.argv[1:]))
job = '777'
if (state / 'fail').exists():
    print('sbatch: error: invalid partition specified: nowhere', file=sys.stderr); sys.exit(1)
if (state / 'hold').exists():
    (state / job).write_text('PENDING|Priority||N/A')
else:
    (state / job).write_text('RUNNING|None|cpusrv83.scidom.de|2026-12-16T02:00:00')
    handshake = sys.argv[sys.argv.index('--handshake') + 1]
    sys.path.insert(0, {str(ROOT / 'src')!r})
    from tomobear.dashboard.records import write_record
    write_record(pathlib.Path(handshake), {{'state': 'ready', 'job_id': job,
        'node': 'cpusrv83.scidom.de', 'port': 41451, 'token': 't0k', 'user': 'someone',
        'host': '127.0.0.1', 'host_keys': ['ssh-ed25519 AAAA']}})
print(job + ';cluster')
""",
    }
    for name, text in scripts.items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TOMOBEAR_DASHBOARD_RECORDS", str(tmp_path / "records"))
    monkeypatch.setattr(dashboard_server, "POLL_SECONDS", 0.05)
    return state


def _ensure(capsys: pytest.CaptureFixture[str], *argv: str) -> dict:
    code = dashboard_server.main(["ensure", *argv])
    answer = parse_machine_line(capsys.readouterr().out)
    assert answer is not None
    answer["exit"] = code
    return answer


def test_a_server_is_submitted_with_the_site_options_and_waited_for(
        tmp_path: Path, slurm: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lane = _lane(tmp_path, tmp_path / "outputs" / "hiv")
    answer = _ensure(capsys, "--lane", str(lane), "--sbatch-arg=--partition=cpu_p",
                     "--sbatch-arg=--qos=cpu_normal")
    assert answer["state"] == "ready" and answer["reused"] is False and answer["exit"] == 0
    assert answer["job_id"] == "777" and answer["verified"] is True
    assert answer["job_end"] == "2026-12-16T02:00:00"
    submitted = json.loads((slurm / "sbatch_args").read_text())
    assert submitted[:3] == ["--parsable", "--partition=cpu_p", "--qos=cpu_normal"]
    assert submitted[3].endswith("scripts/serve_results.sbatch")
    assert submitted[submitted.index("--host") + 1] == "127.0.0.1"
    assert submitted[submitted.index("--lane") + 1] == str(lane)
    assert Path(submitted[submitted.index("--handshake") + 1]).parent == tmp_path / "records"


def test_a_running_server_is_found_and_a_stale_one_replaced(
        tmp_path: Path, slurm: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lane = _lane(tmp_path, tmp_path / "outputs" / "hiv")
    assert _ensure(capsys, "--lane", str(lane))["reused"] is False
    (slurm / "sbatch_args").unlink()
    again = _ensure(capsys, "--lane", str(lane))
    assert again["state"] == "ready" and again["reused"] is True
    assert not (slurm / "sbatch_args").exists()  # nothing submitted the second time

    (slurm / "777").unlink()  # the job ended; its record still says ready
    third = _ensure(capsys, "--lane", str(lane))
    assert third["reused"] is False and (slurm / "sbatch_args").exists()


def test_a_queued_job_is_left_queued_and_found_again(
        tmp_path: Path, slurm: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lane = _lane(tmp_path, tmp_path / "outputs" / "hiv")
    (slurm / "hold").write_text("")
    answer = _ensure(capsys, "--lane", str(lane), "--wait", "0")
    assert answer["state"] == "pending" and "Priority" in answer["reason"]
    assert answer["exit"] == 0 and not (slurm / "cancelled").exists()
    (slurm / "sbatch_args").unlink()
    _ensure(capsys, "--lane", str(lane), "--wait", "0")
    assert not (slurm / "sbatch_args").exists()  # waited for, not submitted twice


def test_a_job_that_ends_without_listening_says_why(
        tmp_path: Path, slurm: Path, capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch) -> None:
    lane = _lane(tmp_path, tmp_path / "outputs" / "hiv")
    (slurm / "hold").write_text("")
    monkeypatch.setattr(dashboard_server, "job_log", lambda job: tmp_path / f"slurm-{job}.log")
    (tmp_path / "slurm-777.log").write_text("Traceback ...\nModuleNotFoundError: no tomobear\n")
    original = dashboard_server.job_state

    def vanishing(job: str) -> dict | None:
        state = original(job)
        (slurm / job).unlink(missing_ok=True)  # gone after the first look
        return state

    monkeypatch.setattr(dashboard_server, "job_state", vanishing)
    answer = _ensure(capsys, "--lane", str(lane))
    assert answer["state"] == "failed" and answer["exit"] == 1
    assert "FAILED 1:0" in answer["reason"]
    assert answer["log_tail"][-1] == "ModuleNotFoundError: no tomobear"


def test_a_server_on_its_way_out_is_not_waited_for(
        tmp_path: Path, slurm: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # As in Munich on 15 December: `stop`, then the same command at once, while
    # Slurm still shows the cancelled job COMPLETING and its record says stopped.
    lane = _lane(tmp_path, tmp_path / "outputs" / "hiv")
    _ensure(capsys, "--lane", str(lane))
    [handshake] = (tmp_path / "records").glob("*.json")
    write_record(handshake, {**read_record(handshake), "state": "stopped"})  # type: ignore[dict-item]
    (slurm / "777").write_text("COMPLETING|None|cpusrv83.scidom.de|")
    (slurm / "sbatch_args").unlink()
    answer = _ensure(capsys, "--lane", str(lane), "--wait", "2")
    assert (slurm / "sbatch_args").exists()  # a new server submitted
    assert answer["state"] == "ready" and answer["reused"] is False

    # A job COMPLETING whose record was never marked (killed, not stopped) is not
    # waited for either.
    (slurm / "777").write_text("COMPLETING|None|cpusrv83.scidom.de|")
    (slurm / "sbatch_args").unlink()
    answer = _ensure(capsys, "--lane", str(lane), "--wait", "2")
    assert (slurm / "sbatch_args").exists() and answer["state"] == "ready"

    # Nor one Slurm still shows running whose server has said it stopped.
    write_record(handshake, {**read_record(handshake), "state": "stopped"})  # type: ignore[dict-item]
    (slurm / "777").write_text("RUNNING|None|cpusrv83.scidom.de|")
    (slurm / "sbatch_args").unlink()
    answer = _ensure(capsys, "--lane", str(lane), "--wait", "2")
    assert (slurm / "sbatch_args").exists() and answer["state"] == "ready"


def test_sbatch_refusing_and_a_bad_lane_are_answered_not_raised(
        tmp_path: Path, slurm: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (slurm / "fail").write_text("")
    answer = _ensure(capsys, "--lane", str(_lane(tmp_path, tmp_path / "p")))
    assert answer["state"] == "failed" and "invalid partition" in answer["reason"]
    answer = _ensure(capsys, "--lane", str(_lane(tmp_path, tmp_path / "p", 'variantt = "x"')))
    assert answer["state"] == "failed" and "variantt" in answer["reason"]
    answer = _ensure(capsys, "--lane", str(tmp_path / "none.toml"))
    assert answer["state"] == "failed" and "no lane config" in answer["reason"]


def test_stop_cancels_only_the_lanes_server_job(
        tmp_path: Path, slurm: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lane = _lane(tmp_path, tmp_path / "outputs" / "hiv")
    _ensure(capsys, "--lane", str(lane))
    (slurm / "45021657").write_text("RUNNING|None|cpusrv81|")  # someone's interactive job
    assert dashboard_server.main(["stop", "--lane", str(lane)]) == 0
    assert (slurm / "cancelled").read_text() == "777"
    assert (slurm / "45021657").exists()


def test_status_says_whether_a_servers_job_runs_and_how_it_ended(
        tmp_path: Path, slurm: Path, capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dashboard_server, "job_log", lambda job: tmp_path / f"slurm-{job}.log")
    (tmp_path / "slurm-45091171.log").write_text("".join(f"line {n}\n" for n in range(9)))
    (slurm / "45091171").write_text("RUNNING|None|cpusrv05|2026-12-16T17:46:29")
    assert dashboard_server.main(["status", "--job", "45091171"]) == 0
    out = capsys.readouterr()
    answer = parse_machine_line(out.out)
    assert answer == {"state": "running", "job_id": "45091171", "node": "cpusrv05",
                      "job_end": "2026-12-16T17:46:29"}
    assert out.err == ""  # asked at every try of the tunnel: it says nothing as it goes

    (slurm / "45091171").unlink()
    assert dashboard_server.main(["status", "--job", "45091171"]) == 0
    answer = parse_machine_line(capsys.readouterr().out)
    assert answer is not None and answer["state"] == "ended"
    assert answer["reason"] == "job 45091171 ended: FAILED 1:0 00:00:03"
    assert answer["log_tail"] == [f"line {n}" for n in range(4, 9)]


# ---- the launcher ---------------------------------------------------------------------------


FAKE_SSH = """#!{python}
import json, os, socket, sys, threading
args = sys.argv[1:]
with open(os.environ['FAKE_SSH_LOG'], 'a') as log:
    log.write(json.dumps(args) + '\\n')
if '-O' in args:
    sys.exit(0)
if '-N' in args:
    if os.path.exists(os.environ['FAKE_SSH_GONE']):  # as Munich's nodes after the job
        print('Access denied by pam_slurm_adopt: you have no active jobs on this node',
              file=sys.stderr)
        print('Connection closed by UNKNOWN port 65535', file=sys.stderr)
        sys.exit(255)
    _, local, _, remote = args[args.index('-L') + 1].split(':')
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(('127.0.0.1', int(local)))
    except OSError:
        print(f'bind [127.0.0.1]:{{local}}: Address already in use', file=sys.stderr)
        sys.exit(255)
    listener.listen(16)
    def copy(source, target):
        try:
            while True:
                chunk = source.recv(65536)
                if not chunk:
                    break
                target.sendall(chunk)
        except OSError:
            pass
        finally:
            for one in (source, target):
                try:
                    one.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
    while True:
        client, _ = listener.accept()
        try:
            upstream = socket.create_connection(('127.0.0.1', int(remote)), timeout=5)
        except OSError:
            print('channel 2: open failed: connect failed: Connection refused',
                  file=sys.stderr, flush=True)
            client.close()
            continue
        threading.Thread(target=copy, args=(client, upstream), daemon=True).start()
        threading.Thread(target=copy, args=(upstream, client), daemon=True).start()
print('=' * 20, file=sys.stderr)
print('# Do NOT run jobs on Submit/Login Nodes', file=sys.stderr)
print('tomobear-dashboard: submitted the server as job 777', file=sys.stderr)
print('Last login: today')
answer_file = os.environ['FAKE_SSH_ANSWER']
if 'dashboard_server.py status' in args[-1]:
    answer_file = os.environ['FAKE_SSH_STATUS']
    if open(answer_file).read().startswith('hang'):  # as hpc-submit02 on 17 December
        threading.Event().wait(60)  # bounded, so a launcher without a limit fails
    if open(answer_file).read().startswith('exit 255'):
        print('ssh: connect to host hpc-submit02.scidom.de port 22: Operation timed out',
              file=sys.stderr)
        sys.exit(255)
with open(answer_file) as answer:
    print('TOMOBEAR-DASHBOARD ' + answer.read().strip())
"""


@pytest.fixture
def laptop(tmp_path: Path) -> Iterator[dict]:
    """A real server, a stand-in ssh on PATH, and a HOME of its own for the launcher."""

    server = ResultsServer(("127.0.0.1", 0), ResultsProject(
        _project(tmp_path), cache_dir=tmp_path / "cache"), "secret-token-of-the-server")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    bin_dir = tmp_path / "laptop-bin"
    bin_dir.mkdir()
    (bin_dir / "ssh").write_text(FAKE_SSH.format(python=sys.executable))
    (bin_dir / "ssh").chmod(0o755)
    home = tmp_path / "h"
    home.mkdir()
    answer = tmp_path / "answer.json"
    record = {"format": 1, "state": "ready", "node": "cpusrv83.scidom.de",
              "host": "127.0.0.1", "port": server.port, "token": server.token,
              "user": "anna.berdichevskaia", "job_id": "777", "reused": False,
              "host_keys": ["ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINode"],
              "job_end": "2026-12-16T02:00:00"}
    answer.write_text(json.dumps(record))
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
           "HOME": str(home), "FAKE_SSH_LOG": str(tmp_path / "ssh.log"),
           "FAKE_SSH_ANSWER": str(answer), "FAKE_SSH_GONE": str(tmp_path / "gone"),
           "FAKE_SSH_STATUS": str(tmp_path / "status.json"), "PYTHONUNBUFFERED": "1"}
    try:
        yield {"server": server, "env": env, "answer": answer, "record": record,
               "home": home, "log": tmp_path / "ssh.log", "gone": tmp_path / "gone",
               "status": tmp_path / "status.json"}
    finally:
        server.shutdown()
        server.server_close()


def _launch(laptop: dict, *argv: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(LAUNCHER), "--ssh", "hpc-submit02.scidom.de", "--repo",
         "/lustre/clone", "--lane", "configs/lanes/gag-bin8.toml", "--no-open",
         "--timeout", "15", *argv],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=laptop["env"])


def _read_until(process: subprocess.Popen, pattern: str, seconds: float = 60) -> list[str]:
    lines: list[str] = []
    deadline = time.monotonic() + seconds
    assert process.stdout is not None
    while time.monotonic() < deadline:
        line = process.stdout.readline()
        if not line:
            break
        lines.append(line.rstrip())
        if re.search(pattern, line):
            return lines
    raise AssertionError(f"no {pattern!r} in:\n" + "\n".join(lines))


def _browse(url: str) -> tuple[int, bytes]:
    """As a browser opens the link: the token, the cookie it sets, the redirect."""

    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    with opener.open(url, timeout=10) as response:
        return response.status, response.read()


def _stop(process: subprocess.Popen) -> str:
    process.send_signal(signal.SIGINT)
    out, _ = process.communicate(timeout=30)
    return out


def _tunnels(laptop: dict) -> list[list[str]]:
    return [one for one in map(json.loads, laptop["log"].read_text().splitlines())
            if "-N" in one]


def test_one_command_prints_a_working_link_after_asking_through_the_tunnel(
        laptop: dict) -> None:
    process = _launch(laptop)
    try:
        lines = _read_until(process, r"http://127\.0\.0\.1:\d+/\?token=")
        url = lines[-1].strip()
        port = int(re.search(r":(\d+)/", url).group(1))  # type: ignore[union-attr]
        status, body = _browse(url)
        assert status == 200 and b"<canvas" in body
    finally:
        out = _stop(process)
    text = "\n".join(lines) + out
    assert re.search(r"\[\s*\d+\.\d s\] server started: job 777 on cpusrv83\.scidom\.de", text)
    assert "until 2026-12-16T02:00:00" in text
    assert "Do NOT run jobs" not in text  # the banner is left out, the progress shown
    assert "submitted the server as job 777" in text
    assert "tunnel closed. The server job keeps running" in text
    assert process.returncode == 0
    tunnel = _tunnels(laptop)[0]
    assert tunnel[-1] == "anna.berdichevskaia@cpusrv83.scidom.de"
    assert f"127.0.0.1:{port}:127.0.0.1:{laptop['server'].port}" in tunnel
    assert "ExitOnForwardFailure=yes" in tunnel and "StrictHostKeyChecking=yes" in tunnel
    proxy = next(one for one in tunnel if one.startswith("ProxyCommand="))
    assert "-W %h:%p hpc-submit02.scidom.de" in proxy
    known = next(one for one in tunnel if one.startswith("UserKnownHostsFile="))
    assert Path(known.split("=", 1)[1]).read_text() == (
        "cpusrv83.scidom.de ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINode\n")
    config = json.loads((laptop["home"] / ".config" / "tomobear" / "open_dashboard.json")
                        .read_text())
    assert config["default"] == "hpc-submit02.scidom.de"
    assert config["sites"]["hpc-submit02.scidom.de"]["lane"] == "configs/lanes/gag-bin8.toml"


def test_a_taken_local_port_is_said_and_another_taken(laptop: dict) -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        busy = taken.getsockname()[1]
        process = _launch(laptop, "--port", str(busy))
        try:
            lines = _read_until(process, r"http://127\.0\.0\.1:\d+/\?token=")
        finally:
            _stop(process)
    assert any(f"port {busy} is taken" in line for line in lines)
    assert f":{busy}/" not in lines[-1]


def test_the_tunnel_is_opened_again_on_the_same_port_when_it_drops(laptop: dict) -> None:
    process = _launch(laptop)
    try:
        url = _read_until(process, r"http://127\.0\.0\.1:\d+/\?token=")[-1].strip()
        first = subprocess.run(["pgrep", "-f", "laptop-bin/ssh -N"], capture_output=True,
                               text=True).stdout.split()
        assert len(first) == 1
        os.kill(int(first[0]), signal.SIGKILL)
        lines = _read_until(process, "the tunnel is back")
        assert any("the tunnel dropped" in line for line in lines)
        assert _browse(url)[0] == 200  # the same port, the same link
    finally:
        _stop(process)
    ports = {next(one for one in tunnel if one.startswith("127.0.0.1:"))
             for tunnel in _tunnels(laptop)}
    assert len(_tunnels(laptop)) == 2 and len(ports) == 1


def _node_gone(laptop: dict, status: str) -> None:
    """The server's node turns the tunnel away, as Munich's does once the job ended,
    and the login node answers status as given; then the open tunnel drops."""

    laptop["status"].write_text(status)
    laptop["gone"].write_text("")
    first = subprocess.run(["pgrep", "-f", "laptop-bin/ssh -N"], capture_output=True,
                           text=True).stdout.split()
    assert len(first) == 1
    os.kill(int(first[0]), signal.SIGKILL)


def _asked(laptop: dict) -> list[list[str]]:
    return [one for one in map(json.loads, laptop["log"].read_text().splitlines())
            if "dashboard_server.py status" in one[-1]]


@pytest.mark.parametrize(("sacct", "tail", "said", "unsaid"), [
    ("TIMEOUT 0:0 02:00:04", "error: slurm_get_node_energy: Connection refused",
     "TIMEOUT 0:0 02:00:04, its time limit", "slurm_get_node_energy"),
    ("OUT_OF_MEMORY 0:125 00:40:12", "MemoryError", "    MemoryError", "its time limit"),
])
def test_the_command_stops_and_says_how_when_the_servers_job_has_ended(
        laptop: dict, sacct: str, tail: str, said: str, unsaid: str) -> None:
    # 16 December 2026 in Munich: job 45091171 reached its 2 hours, and the launcher
    # went on opening the tunnel every 30 s for hours, the node saying pam_slurm_adopt.
    process = _launch(laptop)
    try:
        _read_until(process, r"http://127\.0\.0\.1:\d+/\?token=")
        _node_gone(laptop, json.dumps({
            "state": "ended", "job_id": "777", "reason": f"job 777 ended: {sacct}",
            "log": "/lustre/clone/slurm-tomobear-dashboard-777.log", "log_tail": [tail]}))
        out, _ = process.communicate(timeout=60)
    finally:
        if process.poll() is None:
            _stop(process)
    assert process.returncode == 1
    assert f"stopped: the server's job 777 ended: {sacct}" in out
    assert said in out and unsaid not in out
    assert "its log: /lustre/clone/slurm-tomobear-dashboard-777.log" in out
    assert "the same command starts a new one" in out
    assert len(_tunnels(laptop)) == 2  # the first, and one try after it dropped
    asked = _asked(laptop)
    assert len(asked) == 1 and "--job 777" in asked[0][-1]
    assert "ConnectTimeout=30" in asked[0]


@pytest.mark.parametrize(("status", "job", "said"), [
    ('{"state": "running", "job_id": "777"}', "777", "job 777 is running"),
    ("exit 255", "777", "the login node could not be asked about job 777"),
    ('{"state": "running"}', None, "the server runs outside Slurm"),
])
def test_the_tunnel_is_tried_again_while_the_job_runs_or_cannot_be_asked(
        laptop: dict, status: str, job: str | None, said: str) -> None:
    laptop["answer"].write_text(json.dumps({**laptop["record"], "job_id": job}))
    process = _launch(laptop)
    try:
        _read_until(process, r"http://127\.0\.0\.1:\d+/\?token=")
        _node_gone(laptop, status)
        lines = _read_until(process, "not yet")
    finally:
        out = _stop(process)
    assert said in lines[-1] and "trying again" in lines[-1]
    assert "pam_slurm_adopt" in lines[-1]
    assert process.returncode == 0 and "stopped:" not in out
    assert len(_asked(laptop)) == (0 if job is None else 1)


def test_a_server_that_does_not_answer_is_a_failure_with_the_reason(laptop: dict) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        nothing = probe.getsockname()[1]
    laptop["answer"].write_text(json.dumps({**laptop["record"], "port": nothing}))
    process = _launch(laptop, "--timeout", "4")
    out, _ = process.communicate(timeout=60)
    assert process.returncode == 1
    assert "stopped: no answer through the tunnel within 4 s" in out
    assert "nothing listens there" in out or "the server may have stopped" in out
    assert "http://127.0.0.1" not in out


def test_another_program_on_the_port_is_not_taken_for_the_server(
        laptop: dict, tmp_path: Path) -> None:
    import http.server

    class Other(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = b'{"service": "jupyter"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    other = http.server.HTTPServer(("127.0.0.1", 0), Other)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    try:
        laptop["answer"].write_text(json.dumps({**laptop["record"],
                                                "port": other.server_address[1]}))
        process = _launch(laptop)
        out, _ = process.communicate(timeout=60)
    finally:
        other.shutdown()
        other.server_close()
    assert process.returncode == 1 and "not as a results server" in out


def test_a_stale_token_and_a_failed_start_are_said(laptop: dict) -> None:
    laptop["answer"].write_text(json.dumps({**laptop["record"], "token": "old"}))
    process = _launch(laptop)
    out, _ = process.communicate(timeout=60)
    assert process.returncode == 1 and "refused the token from its record" in out

    laptop["log"].unlink()
    laptop["answer"].write_text(json.dumps({
        "state": "failed", "reason": "job 777 ended without listening: FAILED 1:0",
        "log": "/lustre/clone/slurm-tomobear-dashboard-777.log",
        "log_tail": ["ModuleNotFoundError: No module named 'tomobear'"]}))
    process = _launch(laptop)
    out, _ = process.communicate(timeout=60)
    assert process.returncode == 1
    assert "no server: job 777 ended without listening" in out
    assert "ModuleNotFoundError" in out and not _tunnels(laptop)


def test_a_queued_server_is_left_queued(laptop: dict) -> None:
    laptop["answer"].write_text(json.dumps({"state": "pending", "job_id": "777",
                                            "reason": "job 777 pending (Priority)"}))
    process = _launch(laptop)
    out, _ = process.communicate(timeout=60)
    assert process.returncode == 1
    assert "job 777 pending (Priority)" in out and "stays queued" in out


def _launcher_module():  # noqa: ANN202
    import importlib.machinery
    import importlib.util

    loader = importlib.machinery.SourceFileLoader("open_dashboard", str(LAUNCHER))
    spec = importlib.util.spec_from_loader("open_dashboard", loader)
    assert spec is not None
    launcher = importlib.util.module_from_spec(spec)
    loader.exec_module(launcher)
    return launcher


def test_a_login_node_that_hangs_is_not_waited_for_past_the_limit(
        laptop: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = _launcher_module()
    for key in ("PATH", "FAKE_SSH_LOG", "FAKE_SSH_ANSWER", "FAKE_SSH_STATUS"):
        monkeypatch.setenv(key, laptop["env"][key])
    monkeypatch.setattr(launcher, "STATUS_LIMIT", 2.0)
    laptop["status"].write_text("hang")
    chosen = {"ssh": "hpc-submit02.scidom.de", "repo": "/lustre/clone",
              "lane": "configs/lanes/gag-bin8.toml"}
    began = time.monotonic()
    state, said = launcher.job_now(chosen, "", {"job_id": "777"})
    assert time.monotonic() - began < 10
    assert state == "unknown"
    assert said == ("the login node could not be asked about job 777 (ssh "
                    "hpc-submit02.scidom.de gave no answer within 2 s)")

    laptop["status"].write_text('{"state": "running", "job_id": "777"}')
    assert launcher.on_cluster(chosen, "", "status", job="777", limit=30.0) == {
        "state": "running", "job_id": "777"}  # an answer in time is taken


def test_the_control_socket_leaves_room_for_the_name_ssh_binds_first(tmp_path: Path) -> None:
    """Munich, 15 December 2026: ~/.cache/tomobear/ssh (46 characters) plus %C and
    ssh's temporary suffix came to 104 bytes, one too many for macOS."""

    launcher = _launcher_module()
    long = Path("/Users/anna_berdichevskaia/.cache/tomobear/ssh")
    short = tmp_path / "s"
    assert len(str(long)) + 1 + 40 + 17 >= launcher.SOCKET_LIMIT
    if len(str(short)) + 1 + 40 + 17 < launcher.SOCKET_LIMIT:
        assert launcher.control_path([long, short]) == str(short / "%C")
        assert stat.S_IMODE(short.stat().st_mode) == 0o700
    assert launcher.control_path([long]) == ""
    assert not long.exists() or long.is_dir()


def test_settings_are_remembered_and_the_command_line_wins(tmp_path: Path) -> None:
    launcher = _launcher_module()
    path = tmp_path / "config.json"
    config = launcher.read_config(path)
    args = launcher.arguments().parse_args([
        "--ssh", "hpc-submit02.scidom.de", "--repo", "/lustre/clone", "--lane", "a.toml",
        "--sbatch-arg=--partition=cpu_p", "--sbatch-arg=--qos=cpu_normal"])
    chosen = launcher.settings(args, config)
    assert launcher.remember(chosen, config, path) is True
    assert launcher.remember(chosen, launcher.read_config(path), path) is False
    again = launcher.settings(launcher.arguments().parse_args(["--lane", "b.toml"]),
                              launcher.read_config(path))
    assert again == {"ssh": "hpc-submit02.scidom.de", "repo": "/lustre/clone",
                     "lane": "b.toml", "variant": None, "mra": None,
                     "sbatch": ["--partition=cpu_p", "--qos=cpu_normal"]}
    with pytest.raises(launcher.Failure, match="no --ssh"):
        launcher.settings(launcher.arguments().parse_args([]), {"sites": {}})
    record = {"node": "cpusrv14.scidom.de", "port": 36385, "user": "anna.berdichevskaia",
              "host": "127.0.0.1", "host_keys": []}
    tunnel = launcher.tunnel_command(chosen, "/tmp/tomobear-501/%C", record, 54611)
    proxy = next(one for one in tunnel if one.startswith("ProxyCommand="))
    # ssh expands % in a ProxyCommand: the hop's %C must reach it as %%C.
    assert "ControlPath=/tmp/tomobear-501/%%C" in proxy and "-W %h:%p" in proxy
    assert launcher.shared("/tmp/tomobear-501/%C")[3] == "ControlPath=/tmp/tomobear-501/%C"
    listing = launcher.cluster_command(chosen, "list", 300)
    assert "dashboard_server.py list" in listing and "--lane" not in listing
    command = launcher.cluster_command(chosen, "ensure", 300)
    assert command.startswith("bash -c ")
    assert "source scripts/activate_env.sh >&2" in command
    assert "--sbatch-arg=--partition=cpu_p" in command and "--wait 300" in command
