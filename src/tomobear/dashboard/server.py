"""A small web server for the result pages, run on the cluster next to the data.

Standard library only. It serves the page (`static/`), the JSON documents and
pictures of `data.ResultsProject`, and nothing else: no request writes to the
project.

A port opened on a compute node can be reached by every user of the cluster, and
the data are unpublished. So every request needs a token: the link the server
prints carries it once, the server answers with a cookie and a redirect to the
same page without it, and the cookie carries it from then on. The cookie's name
holds the port, since a browser keeps cookies per host, not per port, and two
servers on one laptop's localhost would otherwise overwrite each other's. By
default the server listens on 127.0.0.1 only.

One path needs no token: /healthz, which says only that this is a results server
and whether it has read its project yet. The Mac launcher asks it through the
tunnel before it opens a browser, so that a port that answers is known to be this
server and not another program's.

The chat (chat.py) is the only thing a page sends: POST /api/chat with a question,
answered with its events as JSON lines while they come (application/x-ndjson),
POST /api/chat/<id>/stop, and POST /api/chat/<id>/permission with the person's Allow
or Deny to a client's question. A POST needs the cookie too, JSON as its type, and, when
the browser names the page it comes from (Origin), this server's own page: another
site open in the same browser cannot ask in the person's name. GET
/api/chat/<id>/events?after=n takes a stream up again, after a page was reloaded.
"""

from __future__ import annotations

import hmac
import json
import math
import re
import sys
import threading
import time
import traceback
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from tomobear.dashboard.chat import ChatError, ChatService
from tomobear.dashboard.data import ResultsProject
from tomobear.dashboard.mra import ClassificationRuns
from tomobear.dashboard.records import SERVICE
from tomobear.dashboard.status import LaneStatus

STATIC = Path(__file__).with_name("static")
STATIC_FILES = {
    "app.js": "text/javascript; charset=utf-8",
    "mra.js": "text/javascript; charset=utf-8",
    "ctf.js": "text/javascript; charset=utf-8",
    "chat.js": "text/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
}
VIEWER_FILES = {
    "molstar/molstar.js": "text/javascript; charset=utf-8",
    "molstar/molstar.css": "text/css; charset=utf-8",
}
"""The libraries a page may load from the assets folder (configs/viewer_assets.toml)."""

QUIET_PATHS = frozenset({"/healthz", "/api/status"})
"""Asked every few seconds by every open page: logged only when not answered 200."""

TOKEN_IN_QUERY = re.compile(r"token=[^&\s\"]*")
"""The sign-in link's token in a request line, masked before the line is logged:
the log is a file on the cluster (Munich, 15 December 2026: a Slurm job's log in
the clone's root), which others may read."""

READ_WAIT_SECONDS = 600.0
"""How long a request for the project waits for the server's first reading of it."""

MAX_BODY_BYTES = 256 * 1024
STREAM_SECONDS = 3600.0
"""How long one answer streams before the page takes it up again (events?after=n)."""
HEARTBEAT_SECONDS = 15.0
"""A blank line this often while a turn is quiet, so a tunnel does not drop the stream."""


class ResultsServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], project: ResultsProject, token: str,
                 assets: Path | None = None,
                 classification: ClassificationRuns | None = None,
                 status: LaneStatus | None = None, chat: ChatService | None = None) -> None:
        super().__init__(address, ResultsHandler)
        self.project = project
        self.token = token
        self.assets = assets
        self.classification = classification
        self.status = status
        self.chat = chat
        self.read = threading.Event()
        """Set once the project has been read the first time (serve_results.warm_up);
        a server made without that step counts as read."""
        self.read.set()
        self.read_note = ""

    @property
    def viewer_available(self) -> bool:
        return self.assets is not None and all(
            (self.assets / name).is_file() for name in VIEWER_FILES
        )

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    @property
    def cookie_name(self) -> str:
        return f"tomobear_results_{self.port}"


class ResultsHandler(BaseHTTPRequestHandler):
    server: ResultsServer
    server_version = "tomobear-results"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """One line per answer, when it is sent: the clock, the client, the request, the
        status, and how long the answer took to make. A line is written only once the
        answer is ready, so a page waiting on a request shows nothing here until then.
        The polls every open page makes are left out while they succeed."""

        if (urlsplit(getattr(self, "path", "")).path in QUIET_PATHS
                and getattr(self, "_status", None) == HTTPStatus.OK):
            return
        began = getattr(self, "_began", None)
        took = f" {time.monotonic() - began:.1f} s" if began is not None else ""
        said = TOKEN_IN_QUERY.sub("token=<hidden>", format % args)
        sys.stderr.write(f"{time.strftime('%H:%M:%S')} {self.address_string()} {said}{took}\n")

    def _cookie_token(self) -> str | None:
        header = self.headers.get("Cookie")
        if not header:
            return None
        cookie = SimpleCookie()
        try:
            cookie.load(header)
        except Exception:
            return None
        morsel = cookie.get(self.server.cookie_name)
        return morsel.value if morsel is not None else None

    def _matches(self, value: str | None) -> bool:
        return value is not None and hmac.compare_digest(value, self.server.token)

    def do_GET(self) -> None:  # noqa: N802
        self._began = time.monotonic()
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        if url.path == "/favicon.ico":  # asked by every browser, with or without the cookie
            self._bytes(HTTPStatus.NO_CONTENT, b"", "image/x-icon", cache="max-age=86400")
            return
        if url.path == "/healthz":
            self._json(HTTPStatus.OK, {
                "service": SERVICE,
                "state": "ready" if self.server.read.is_set() else "reading",
                "port": self.server.port,
            })
            return
        if "token" in query:
            if not self._matches(query["token"][0]):
                self._text(HTTPStatus.FORBIDDEN, "wrong token\n")
                return
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", url.path or "/")
            self.send_header(
                "Set-Cookie",
                f"{self.server.cookie_name}={self.server.token}; Path=/; HttpOnly; "
                "SameSite=Strict",
            )
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if not self._matches(self._cookie_token()):
            self._text(HTTPStatus.FORBIDDEN,
                       "open the link the server printed, with its token\n")
            return
        self._query = query
        try:
            self._route(url.path)
        except KeyError as exc:
            self._json(HTTPStatus.NOT_FOUND, {"error": str(exc.args[0] if exc.args else exc)})
        except Exception as exc:
            traceback.print_exc()
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})

    def _route(self, path: str) -> None:
        project = self.server.project
        parts = [unquote(part) for part in path.split("/") if part]
        if not parts:
            self._file(STATIC / "index.html", "text/html; charset=utf-8")
        elif parts[0] == "static" and len(parts) == 2 and parts[1] in STATIC_FILES:
            self._file(STATIC / parts[1], STATIC_FILES[parts[1]])
        elif parts[0] == "vendor" and "/".join(parts[1:]) in VIEWER_FILES:
            name = "/".join(parts[1:])
            if not self.server.viewer_available or self.server.assets is None:
                raise KeyError("Mol* is not installed here: run scripts/fetch_viewer_assets.py")
            # Pinned by sha256, so a file at a path never changes.
            self._bytes(HTTPStatus.OK, (self.server.assets / name).read_bytes(),
                        VIEWER_FILES[name], cache="private, max-age=31536000, immutable")
        elif parts == ["api", "project"]:
            self.server.read.wait(READ_WAIT_SECONDS)
            classification = self.server.classification
            self._json(HTTPStatus.OK, {
                **project.overview(),
                "viewer3d": self.server.viewer_available,
                "classification": classification.listing() if classification else None,
                "classification_revision": classification.revision() if classification else None,
            })
        elif parts == ["api", "status"]:
            self._json(HTTPStatus.OK, self._status())
        elif parts[0] == "api" and parts[1:2] in (["chat"], ["chats"]):
            self._chat_get(parts)
        elif parts[0] == "api" and len(parts) == 4 and parts[1] == "failure":
            if self.server.status is None:
                raise KeyError("this server follows no lane")
            self._json(HTTPStatus.OK, self.server.status.failure(parts[2], parts[3]))
        elif parts[0] == "api" and len(parts) == 3 and parts[1] == "mra-status":
            # Where a classification run stands (show_mra.py), asked while a page shows it.
            runs = self.server.classification
            if runs is None or self.server.status is None or not runs.has_run(parts[2]):
                raise KeyError(f"no classification run {parts[2]}")
            self._json(HTTPStatus.OK, self.server.status.mra(runs.folder / parts[2]))
        elif parts[0] == "api" and len(parts) == 3 and parts[1] == "ctf":
            self._json(HTTPStatus.OK, project.ctf(parts[2]))
        elif parts[0] == "api" and len(parts) == 3 and parts[1] == "series":
            self._json(HTTPStatus.OK, project.series(parts[2]))
        elif (parts[0] == "api" and len(parts) == 3 and parts[1] in {"mra", "fsc"}) \
                or parts[0] in {"mra", "fsc"}:
            self._classification(parts)
        elif parts[0] == "map" and len(parts) == 4:
            map_path = project.map_file(parts[1], parts[2], parts[3])
            self._bytes(HTTPStatus.OK, map_path.read_bytes(), "application/octet-stream",
                        cache="no-store")
        elif parts[0] == "img" and len(parts) == 4:
            body = project.picture(parts[1], parts[2], parts[3])
            # The key is in the path, so a picture at a path never changes.
            self._bytes(HTTPStatus.OK, body, "image/png",
                        cache="private, max-age=31536000, immutable")
        else:
            raise KeyError(f"nothing at {path}")

    # ---- the chat (chat.py) ----------------------------------------------------------

    def _chats(self) -> ChatService:
        if self.server.chat is None:
            raise KeyError("this server was started without the chat (--no-chat)")
        return self.server.chat

    def _chat_get(self, parts: list[str]) -> None:
        """/api/chats, /api/chat/providers, /api/chat/<id>, /api/chat/<id>/events?after=n."""

        chats = self._chats()
        query = getattr(self, "_query", {})
        if parts == ["api", "chats"]:
            self._json(HTTPStatus.OK, {"chats": chats.store.listing()})
        elif parts == ["api", "chat", "providers"]:
            fresh = query.get("fresh", ["0"])[0] == "1"
            self._json(HTTPStatus.OK, {"providers": chats.providers(fresh=fresh)})
        elif len(parts) == 3:
            self._json(HTTPStatus.OK, chats.store.get(parts[2]).document())
        elif len(parts) == 4 and parts[3] == "events":
            try:
                after = max(0, int(query.get("after", ["0"])[0]))
            except ValueError:
                after = 0
            self._stream(chats.store.get(parts[2]), after)
        else:
            raise KeyError(f"nothing at /{'/'.join(parts)}")

    def do_POST(self) -> None:  # noqa: N802
        self._began = time.monotonic()
        url = urlsplit(self.path)
        if not self._matches(self._cookie_token()):
            self._text(HTTPStatus.FORBIDDEN, "open the link the server printed, with its token\n")
            return
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{self.headers.get('Host', '')}":
            self._text(HTTPStatus.FORBIDDEN, "a request from another page\n")
            return
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            self._text(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send JSON\n")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY_BYTES:
            self._text(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "too long\n")
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            body = None
        if not isinstance(body, dict):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "send a JSON object"})
            return
        parts = [unquote(part) for part in url.path.split("/") if part]
        try:
            chats = self._chats()
            if parts == ["api", "chat"]:
                chat, first = chats.ask(body.get("chat") or None, str(body.get("provider", "")),
                                        str(body.get("text", "")), str(body.get("view", "")))
                self._stream(chat, first)
            elif len(parts) == 4 and parts[:2] == ["api", "chat"] and parts[3] == "stop":
                self._json(HTTPStatus.OK, chats.stop(parts[2]).summary())
            elif len(parts) == 4 and parts[:2] == ["api", "chat"] and parts[3] == "permission":
                # The person's Allow or Deny to a client's question, by its ID.
                question, allow = body.get("question"), body.get("allow")
                if not isinstance(question, str) or not isinstance(allow, bool):
                    self._json(HTTPStatus.BAD_REQUEST,
                               {"error": "send the question's ID and allow, true or false"})
                    return
                self._json(HTTPStatus.OK, chats.answer(parts[2], question, allow).summary())
            else:
                raise KeyError(f"nothing to send to {url.path}")
        except ChatError as exc:
            self._json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except KeyError as exc:
            self._json(HTTPStatus.NOT_FOUND, {"error": str(exc.args[0] if exc.args else exc)})
        except Exception as exc:
            traceback.print_exc()
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})

    def _stream(self, chat: Any, after: int) -> None:
        """A chat's events from number `after` on, one JSON object a line, as they come,
        until its turn ends. A page that goes away leaves the turn running."""

        self._status = HTTPStatus.OK
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("X-Chat-Id", chat.id)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        deadline = time.monotonic() + STREAM_SECONDS
        number = after
        while True:
            events, running = chat.after(number, HEARTBEAT_SECONDS)
            body = b"".join(json.dumps(_finite_only(event)).encode() + b"\n" for event in events)
            try:
                self.wfile.write(body or b"\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            number += len(events)
            if not running or time.monotonic() > deadline:
                return

    def _status(self) -> dict[str, Any]:
        """What a page polls: cheap fingerprints of what it shows, and the lane's last
        snapshot, which never waits for Slurm (status.LaneStatus)."""

        server = self.server
        classification = server.classification
        # No lane, no panel: a server started with --project follows nothing.
        lane = (server.status.lane_document()
                if server.status is not None and server.status.lane is not None else None)
        return {
            "revision": server.project.revision(),
            "classification_revision": classification.revision() if classification else None,
            "read": server.read.is_set(),
            "lane": lane,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

    def _classification(self, parts: list[str]) -> None:
        """/api/mra/<run>, /mra/<run>/<key>/<file>, /api/fsc/<name>, /fsc/<name>/<key>/<file>."""

        runs = self.server.classification
        if runs is None:
            raise KeyError("this server was started without a folder of classification runs")
        if parts[0] == "api" and len(parts) == 3:
            document = runs.run(parts[2]) if parts[1] == "mra" else runs.fsc(parts[2])
            self._json(HTTPStatus.OK, document)
        elif parts[0] == "mra" and len(parts) == 4:
            body = runs.run_file(parts[1], parts[2], parts[3])
            kind = "image/png" if parts[3].endswith(".png") else "application/octet-stream"
            self._bytes(HTTPStatus.OK, body, kind, cache="private, max-age=31536000, immutable")
        elif parts[0] == "fsc" and len(parts) == 4:
            self._bytes(HTTPStatus.OK, runs.fsc_file(parts[1], parts[2], parts[3]),
                        "application/octet-stream", cache="no-store")
        else:
            raise KeyError(f"nothing at /{'/'.join(parts)}")

    def _file(self, path: Path, content_type: str) -> None:
        self._bytes(HTTPStatus.OK, path.read_bytes(), content_type, cache="no-store")

    def _json(self, status: HTTPStatus, document: Any) -> None:
        # A browser's JSON has no NaN or Infinity: any that slipped through become null.
        body = json.dumps(_finite_only(document), allow_nan=False).encode()
        self._bytes(status, body, "application/json", cache="no-store")

    def _text(self, status: HTTPStatus, text: str) -> None:
        self._bytes(status, text.encode(), "text/plain; charset=utf-8", cache="no-store")

    def _bytes(self, status: HTTPStatus, body: bytes, content_type: str, *, cache: str) -> None:
        self._status = status
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)


def _finite_only(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite_only(one) for key, one in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_only(one) for one in value]
    return value


LOCAL_ONLY = frozenset({"127.0.0.1", "localhost", "::1"})


def tunnel_lines(host: str, port: int, node: str, login: str | None,
                 user: str | None = None) -> list[str]:
    """What to type on a laptop to reach a server on a cluster node, by how it listens.

    `login` is the login node as the laptop reaches it: a Host of the laptop's
    ~/.ssh/config, which may itself go through a gateway, or user@host. Listening
    on 127.0.0.1, only the node itself reaches the port, so the tunnel has to end
    on the node: through the login node with -J, which a site allows when it lets
    a user ssh to a node running their job. The node is named with the cluster's
    user name, since the laptop's own is seldom the same and no Host of its
    ~/.ssh/config names a compute node. Listening on every address, the login
    node can forward to the node's port directly.
    """

    login_name = login or "<login node>"
    if host in LOCAL_ONLY:
        target = f"{user}@{node}" if user else node
        return [f"ssh -N -L {port}:localhost:{port} -J {login_name} {target}"]
    return [f"ssh -N -L {port}:{node}:{port} {login_name}"]
