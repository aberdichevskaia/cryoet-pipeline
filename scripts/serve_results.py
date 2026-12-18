#!/usr/bin/env python3
"""A project's results in a browser, served from where the data are.

    python3 scripts/serve_results.py --lane configs/lanes/ryr1-bin8.toml
    python3 scripts/serve_results.py --project outputs/ryr1 --variant bin8 --port 8765

A lane config names its project ([run] project) and the label of its picks ([lane]
variant), as scripts/show_project.py reads them; --project and --variant say the
same by hand, and --variant overrides the lane's label. A project holding several
lanes' picks (outputs/ryr1 holds bin8's and bin4's) needs the label.

Run it on the cluster, in a slogin job or a small job of its own, and open the
link it prints from a laptop through the SSH tunnel it also prints. The tunnel
goes through the login node as Slurm names it, which a laptop outside the site
may reach only by another name or through a gateway: --login (or
TOMOBEAR_SSH_LOGIN) gives the Host of the laptop's ~/.ssh/config to print instead,
for example --login max-login where that Host jumps through MDC's gateway. The page
shows each series' tomogram as slabs on a slider, through z and through y, with
the picks drawn on them, a score histogram with a threshold, and each pick's
views turned into the template's frame. For the classification runs in
<project>/mra (or --mra): every iteration's classes, their sizes, each map's z
sections and central views, the maps in Mol*, and the FSC between half runs.

Run it from the clone's root, like every command: the registry names files from
there. Read-only: it reads the registry, never locks it, and writes only its cache of
pictures (by default <project>/results_cache). It listens at once and prints the
link, then reads the project's overview once, as the page's first request would, and
says what it found and how long that took. A page opened meanwhile says it is reading
the project and fills in when the reading is done. Then, while the page is in use, it
reads what pictures and classification runs need: the modules that cut slabs
(matplotlib), those that draw the picks' tiles (torch) and the classification runs
(scipy too), and says that as well. On nodes that had not read the environment
the overview had waited 109 and 222 s for them, in two measurements (Munich, 17
December 2026; docs/dashboard.md, Status); until the runs are read the page names
them as being read. The first look at a series cuts its slabs: a few seconds for a
bin8 tomogram once its file and the slabs' modules have been read, 22 and 98 s the
first time on such a node. Later looks read the cache, until the tomogram or the
picks are newer than it. Each answer is logged with
the time it took.

A lane whose first step has not run yet has no registry: given by --lane, with a
config that reads, the server starts anyway and its page waits for the first result.

--record writes where the server is (node, port, token, the node's host keys) to
the clone's outputs/.dashboard/, readable by the owner only, for scripts/open_dashboard on a
laptop to find, through scripts/dashboard_server.py on the login node. That is how
the launcher starts a server in a job of its own and finds it again; a server
started by hand with --record, in a job that is already running, is found the same
way.

Steps 1 and 2 of docs/dashboard.md.
"""

from __future__ import annotations

import argparse
import getpass
import importlib
import os
import secrets
import signal
import socket
import sys
import threading
import time
import tomllib
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from tomobear.dashboard.chat import ChatService, ChatStore, ClaudeCode, Codex, view_note
from tomobear.dashboard.data import ResultsProject
from tomobear.dashboard.mra import ClassificationRuns
from tomobear.dashboard.records import (
    SERVICE,
    host_keys,
    read_record,
    record_key,
    record_path,
    records_dir,
    write_record,
)
from tomobear.dashboard.server import LOCAL_ONLY, ResultsServer, tunnel_lines
from tomobear.dashboard.status import LaneStatus

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "vendor"
LANES = ROOT / "configs" / "lanes"


def _from_root(path: str | Path) -> Path:
    """Paths in a lane config are relative to the repository root."""

    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def lane_project(lane: Path) -> tuple[Path, str | None]:
    """A lane config's project folder and the label of its picks. A config that does
    not read, or holds keys nothing reads, is refused as run_series refuses it."""

    import run_series

    _, config = run_series.read_config(lane)
    run_series.check_keys(config, lane)
    name = (config.get("run") or {}).get("project")
    if not name:
        raise SystemExit(f"{lane}: no [run] project")
    return _from_root(name), (config.get("lane") or {}).get("variant")


def registry_hint(project: Path) -> str:
    """What a --project that holds no registry probably meant: the project of a lane
    of that name, and the folders beside it that hold one."""

    hints = []
    lane = LANES / f"{project.name}.toml"
    if lane.is_file():
        try:
            config = tomllib.loads(lane.read_text())
        except tomllib.TOMLDecodeError:
            config = {}
        target = (config.get("run") or {}).get("project")
        label = (config.get("lane") or {}).get("variant")
        if target:
            hints.append(f"{project.name} is a lane, whose project is {target}"
                         + (f" and whose picks are labelled {label}" if label else "")
                         + f": give --lane {lane.relative_to(ROOT)}")
    parent = project.parent
    if parent.is_dir():
        found = sorted(one.name for one in parent.iterdir() if (one / "artifacts.json").is_file())
        if found:
            hints.append(f"the folders in {parent} that hold a registry: {', '.join(found)}")
    return "".join(f"\n  {one}" for one in hints)


def access_lines(host: str, port: int, token: str, *, node: str, user: str,
                 login: str | None, environ: Mapping[str, str],
                 kept: Path | None = None) -> list[str]:
    """What to do on a laptop to open the pages: in a Slurm job, or with the login
    node named, the tunnel first; then the link.

    With `kept`, the record scripts/open_dashboard reads the token from, the link is
    printed without its token: what is printed here goes to the job's log, a file in
    the clone that others may read, and the launcher prints the whole link on the
    laptop.

    Without --login the login node is the host Slurm took the job from, under the
    cluster's user name. A laptop may not reach it by that name: from outside MDC
    max-login2 is reached only through MDC's ssh gateway, under a Host of the
    laptop's ~/.ssh/config, and a short name resolves only inside a site.
    """

    submit = environ.get("SLURM_SUBMIT_HOST")
    named = login or (f"{user}@{submit}" if submit else None)
    link = (f"  http://localhost:{port}/?token={token}" if kept is None else
            f"  http://localhost:{port}/ with the token from {kept} (readable by you only): "
            "scripts/open_dashboard prints the whole link")
    if named is None and not environ.get("SLURM_JOB_ID"):
        return ["open:", link]
    lines = ["on your laptop, open a tunnel first:"]
    lines += [f"  {one}" for one in tunnel_lines(host, port, node, named, user)]
    if login is None:
        lines += [f"  ({named or '<login node>'} is the login node as Slurm names it: where your "
                  "laptop reaches it",
                  "  by another name or through a gateway, write that Host of its ~/.ssh/config "
                  "instead,",
                  "  or name it once with --login or TOMOBEAR_SSH_LOGIN)"]
    if host in LOCAL_ONLY:
        lines += ["  (where the node refuses ssh, start this again with --host 0.0.0.0: the "
                  "tunnel then",
                  "  ends on the login node)"]
    else:
        # Munich, 27 November 2026: hpc-submit02 answered "connect failed: No route to
        # host" for a node's port, and the tunnel through to the node worked.
        lines += ['  (if ssh answers "connect failed", the login node cannot reach this port; '
                  "the tunnel",
                  "  can end on the node instead, where this server listens too:",
                  *(f"  {one})" for one in tunnel_lines("127.0.0.1", port, node, named, user))]
    # Munich, 27 November 2026: VS Code, connected to the login node, had forwarded the
    # port from there and held 127.0.0.1:<port> on the laptop, so the tunnel took only
    # [::1] and a browser met one dead end or the other.
    lines += ["  (from VS Code on the login node: VS Code may forward this port from the login "
              "node,",
              "  where the server is not; if ssh then says the port is in use, stop that forward "
              "in",
              "  VS Code's Ports panel, and open the link in your browser, not in VS Code)"]
    return [*lines, "then open:", link]


def _lap(since: float) -> str:
    return f"{time.monotonic() - since:.1f} s"


def read_once(project: ResultsProject) -> str:
    """Read the overview as the page's first request will, and say what was found and
    how long it took.

    In Munich on 27 November 2026 a page whose scripts had arrived stayed empty, with
    no answer to that request in the log yet. Read here, the wait is in the log with
    its time, and a page that asked meanwhile is answered when it is done. A failure
    is said, not raised: the page says the same.
    """

    began = time.monotonic()
    try:
        overview = project.overview()
    except Exception as exc:  # noqa: BLE001 - the page says the same failure
        return f"reading the project took {_lap(began)}: then failed: {type(exc).__name__}: {exc}"
    series = overview["series"]
    if "waiting" in overview:
        return f"read in {_lap(began)}: no registry yet"
    with_picks = sum(1 for one in series if one["picks"])
    return f"read in {_lap(began)}: {len(series)} series, {with_picks} with picks"


PICTURE_MODULES = (
    ("the slabs' modules", "tomobear.reports.sections.tomogram"),
    ("the picks' tiles' modules", "tomobear.reports.sections.gallery"),
)
"""Imported after the overview, before a page asks for a picture that needs them."""


def read_later(classification: ClassificationRuns) -> str:
    """After the overview: import what the pictures need and read every classification
    run, in the order a page is likely to want them, and say how long each took. Sets
    classification.read at the end, whatever happened, so that a listing reads the
    runs from then on. A failure is said, not raised."""

    began = time.monotonic()
    parts: list[str] = []
    try:
        for label, module in PICTURE_MODULES:
            mark = time.monotonic()
            importlib.import_module(module)
            parts.append(f"{label} {_lap(mark)}")
        mark = time.monotonic()
        if classification.folder.is_dir():
            listing = classification.listing(read=True)
            runs = listing["runs"]
            unread = sum(1 for one in runs if "problem" in one)
            parts.append(
                f"{len(runs)} classification run{'' if len(runs) == 1 else 's'}"
                + (f" ({unread} could not be read)" if unread else "")
                + ("" if runs else " (a run is listed by its plan.json; Dynamo's layout is not)")
                + f" and {len(listing['fsc'])} FSC in {classification.folder}, {_lap(mark)}"
            )
        else:
            parts.append(f"no classification runs: no folder {classification.folder}")
    except Exception as exc:  # noqa: BLE001 - the page says the same failure when it asks
        parts.append(f"then failed: {type(exc).__name__}: {exc}")
    finally:
        classification.read.set()
    return f"then in {_lap(began)}: " + "; ".join(parts)


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--lane", type=Path, default=None,
                       help="a lane config: its [run] project, and its [lane] variant as the "
                       "label of the picks")
    where.add_argument("--project", type=Path, default=None,
                       help="the project folder, holding artifacts.json and manifests/")
    parser.add_argument("--variant", default=None,
                        help="label of the picks to show, as for tomobear report --variant; "
                        "with --lane, instead of the lane's")
    parser.add_argument("--port", type=int, default=0,
                        help="port to listen on; 0 (the default) takes a free one")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on; the default lets only this node in")
    parser.add_argument("--login", default=os.environ.get("TOMOBEAR_SSH_LOGIN"),
                        help="the login node as your laptop reaches it, for the tunnel line: a "
                        "Host of the laptop's ~/.ssh/config, or user@host; default "
                        "$TOMOBEAR_SSH_LOGIN, else the host Slurm took the job from")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="where pictures are kept; default <project>/results_cache")
    parser.add_argument("--mra", type=Path, default=None,
                        help="the folder of classification runs and FSC curves; default "
                        "<project>/mra, where a lane's MRA writes them")
    parser.add_argument("--assets", type=Path, default=ASSETS,
                        help="the libraries scripts/fetch_viewer_assets.py fetched; "
                        f"default {ASSETS}")
    parser.add_argument("--record", action="store_true",
                        help="write where this server is to outputs/.dashboard/, for "
                        "scripts/open_dashboard on a laptop to find it")
    parser.add_argument("--handshake", type=Path, default=None,
                        help="write that record to this file instead")
    parser.add_argument("--no-chat", action="store_true",
                        help="no chat with the assistant on the page (Claude Code and Codex, "
                        "each under your own sign-in; docs/dashboard.md)")
    return parser


def chat_service(folder: Path, variant: str | None, mra: Path, lane: Path | None,
                 project: ResultsProject, classification: ClassificationRuns) -> ChatService:
    """The page's chat: scripts/assistant's Claude Code and Codex, the chats kept in
    outputs/.dashboard/chats/<record key>/, readable by the owner only."""

    lane_file = lane.absolute() if lane is not None else None

    def describe(view: str) -> tuple[str, str]:
        return view_note(view, root=ROOT, lane=lane_file, project=folder.absolute(),
                         series=project.series_names(), runs=classification.run_names(),
                         fsc=classification.fsc_names(), runs_folder=mra.absolute())

    store = ChatStore(records_dir(ROOT) / "chats" / record_key(folder, variant, mra))
    return ChatService(store, {"claude": ClaudeCode(ROOT), "codex": Codex(ROOT)}, describe)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def warm_up(server: ResultsServer, project: ResultsProject,
            classification: ClassificationRuns) -> None:
    """Read the overview once, as the page's first request would, say so, and let the
    requests that wait for it through; then read what pictures and classification
    runs need (read_later). In a thread: the server answers meanwhile."""

    try:
        note = read_once(project)
        server.read_note = note
        print(f"  {note}", flush=True)
    finally:
        server.read.set()
    print(f"  {read_later(classification)}", flush=True)


def stop_on_sigterm() -> None:
    """Slurm stops a job, at scancel or its time limit, with SIGTERM: stop as Ctrl-C
    does, so the record says the server stopped."""

    def stop(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, stop)


def main(argv: list[str] | None = None) -> int:
    parser = arguments()
    args = parser.parse_args(argv)
    began = time.monotonic()

    if args.lane is not None:
        folder, label = lane_project(args.lane)
        variant = args.variant or label
    else:
        folder, variant = args.project, args.variant
    if not (folder / "artifacts.json").is_file():
        if args.lane is None:
            parser.error(f"no registry at {folder / 'artifacts.json'}{registry_hint(folder)}")
        print(f"no registry yet at {folder / 'artifacts.json'}: the page waits for the "
              "lane's first result", flush=True)
    cache = args.cache_dir or folder / "results_cache"
    mra = args.mra or folder / "mra"
    project = ResultsProject(folder, cache_dir=cache, variant=variant)
    token = secrets.token_urlsafe(24)
    classification = ClassificationRuns(mra, cache_dir=cache)
    chat = None if args.no_chat else chat_service(folder, variant, mra, args.lane, project,
                                                  classification)
    server = ResultsServer((args.host, args.port), project, token, assets=args.assets,
                           classification=classification,
                           status=LaneStatus(ROOT, args.lane if args.lane else None),
                           chat=chat)
    server.read.clear()
    classification.read.clear()  # until read_later has read the runs
    node = socket.gethostname()
    user = getpass.getuser()
    record = None
    handshake = args.handshake or (record_path(ROOT, folder, variant, mra) if args.record else None)
    if handshake is not None:
        record = {
            "service": SERVICE, "state": "ready", "node": node, "host": args.host,
            "port": server.port, "token": token, "user": user, "pid": os.getpid(),
            "job_id": os.environ.get("SLURM_JOB_ID"), "host_keys": host_keys(),
            "project": str(folder.absolute()), "variant": variant,
            "lane": str(args.lane) if args.lane else None, "mra": str(mra.absolute()),
            "cache": str(cache.absolute()), "started": now(),
        }
        write_record(handshake, record)
    print(f"serving {folder.absolute()}" + (f", picks labelled {variant}" if variant else "")
          + f", on {node}, port {server.port}, listening after "
          f"{time.monotonic() - began:.1f} s")
    print(f"pictures are kept in {cache.absolute()}")
    if handshake is not None:
        print(f"where it is, for scripts/open_dashboard: {handshake}")
    if not server.viewer_available:
        print(f"no Mol* in {args.assets}: the 3D view is off until "
              "scripts/fetch_viewer_assets.py has run")
    for line in access_lines(args.host, server.port, token, node=node, user=user,
                             login=args.login, environ=os.environ, kept=args.handshake):
        print(line)
    print("Ctrl-C stops it.", flush=True)
    print(f"reading {folder.absolute()} once; the page fills in when this is done...",
          flush=True)
    threading.Thread(target=warm_up, args=(server, project, classification),
                     name="warm-up", daemon=True).start()
    stop_on_sigterm()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        for client in (chat.clients.values() if chat is not None else ()):
            if isinstance(client, (ClaudeCode, Codex)):
                client.close()  # each chat's Claude Code, Codex's app-server
        if record is not None and handshake is not None:
            # Only while the record is still this server's: a new server for the
            # lane, started while this one ends, has written its own there.
            current = read_record(handshake)
            if current is None or current.get("token") == record.get("token"):
                write_record(handshake, {**record, "state": "stopped", "stopped": now()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
