"""Where a results server says where it is: one record per project, label of picks
and folder of classification runs, in the clone's outputs/.dashboard.

Not the home folder, whose quota is small (Munich), not /tmp, which is per node
and tiny at MDC, and not the project, which a lane that has not run yet does not
have: a folder made for it ahead of time would stay behind if the lane never runs.
outputs/ is git-ignored and is where a clone's generated files live already. The
server job's own log goes where every job's log goes, slurm-<name>-<job>.log in
the clone's root.

The server writes it (`scripts/serve_results.py --record`), the cluster side of
the Mac launcher reads it (`scripts/dashboard_server.py`), and the launcher
(`scripts/open_dashboard`) opens its tunnel by it. A record holds the server's
token, so it is written readable by its owner only, and replaced whole, never
edited in place, so a reader sees the old record or the new one.

A record also carries the public host keys of the node the server runs on, read
there from /etc/ssh. The launcher's tunnel ends on that node, which the laptop has
usually never seen; checking the node's key against what the job itself read on
the node keeps ssh's host key check on without asking the person to accept a key
it cannot judge (Munich publishes no ssh_known_hosts for its nodes).

Standard library only: the cluster side reads records before the pipeline's
modules are needed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

FORMAT = 1
"""Raised when a field changes meaning, so an older launcher says so instead of guessing."""

SENTINEL = "TOMOBEAR-DASHBOARD "
"""The cluster side's one machine-readable line on stdout starts with this, followed
by JSON: a login banner or a shell's greeting may print before it."""

PROGRESS = "tomobear-dashboard: "
"""The cluster side's progress lines on stderr start with this, so the launcher shows
them and leaves out a login banner; the rest is kept for when something fails."""

SERVICE = "tomobear-results"
"""What /healthz answers, so the launcher knows the port is our server and not another."""

HOST_KEY_FILES = ("ssh_host_ed25519_key.pub", "ssh_host_ecdsa_key.pub", "ssh_host_rsa_key.pub")


def records_dir(root: Path) -> Path:
    """<clone>/outputs/.dashboard, or $TOMOBEAR_DASHBOARD_RECORDS."""

    named = os.environ.get("TOMOBEAR_DASHBOARD_RECORDS")
    return Path(named) if named else root / "outputs" / ".dashboard"


def record_key(project: Path, variant: str | None, mra: Path) -> str:
    """The record's name: the project's folder name and label, readable, and a hash of
    the full paths, so two clones' projects of one name keep apart."""

    identity = "\0".join([str(project.resolve()), variant or "", str(mra.resolve())])
    digest = hashlib.sha256(identity.encode()).hexdigest()[:10]
    label = re.sub(r"[^A-Za-z0-9_.-]", "_", project.resolve().name) or "project"
    return f"{label}-{variant}-{digest}" if variant else f"{label}-{digest}"


def record_path(root: Path, project: Path, variant: str | None, mra: Path) -> Path:
    return records_dir(root) / f"{record_key(project, variant, mra)}.json"


def write_record(path: Path, record: dict[str, Any]) -> None:
    """Replace the record whole, readable by its owner only."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.name == ".dashboard":
        os.chmod(path.parent, 0o700)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump({"format": FORMAT, **record}, stream, indent=1, sort_keys=True)
        stream.write("\n")
    os.replace(partial, path)


def read_record(path: Path) -> dict[str, Any] | None:
    """The record, or None where there is none or it cannot be read as one."""

    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def host_keys(folder: Path = Path("/etc/ssh")) -> list[str]:
    """The node's public host keys as `type base64`, for a known_hosts line."""

    keys = []
    for name in HOST_KEY_FILES:
        try:
            fields = (folder / name).read_text().split()
        except OSError:
            continue
        if len(fields) >= 2:
            keys.append(f"{fields[0]} {fields[1]}")
    return keys


def machine_line(document: dict[str, Any]) -> str:
    """The one line a program reads: the sentinel and compact JSON."""

    return SENTINEL + json.dumps(document, sort_keys=True, separators=(",", ":"))


def parse_machine_line(text: str) -> dict[str, Any] | None:
    """The last sentinel line's JSON in a stream that may hold anything else."""

    found = None
    for line in text.splitlines():
        if line.startswith(SENTINEL):
            try:
                found = json.loads(line[len(SENTINEL):])
            except ValueError:
                continue
    return found
