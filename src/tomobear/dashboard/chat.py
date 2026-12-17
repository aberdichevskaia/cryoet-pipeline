"""The results page's chat with the terminal assistant: step 4 of docs/dashboard.md.

A person asks about what the page shows, in Claude Code or in Codex, as they would
in a terminal with scripts/assistant. Each runs under the person's own account and
spends that person's subscription: they sign in once, in a terminal on the cluster,
in the client's own flow (`claude auth login`, `scripts/assistant --codex --login`).
This module never sees a credential, and removes the API keys a shell may hold from
the clients' environment (CLEARED_VARIABLES): in `claude -p` a key in the
environment wins over the sign-in, and the chat is meant to spend the subscription.

Both clients run with the assistant's setup from scripts/assistant, never as plain
`claude` or `codex`: its instructions, skills, permission rules and guard
(assistant/guard.py), no MCP servers and none of the person's claude.ai connectors.

* Claude Code: one `scripts/assistant -p` per chat, with `--input-format stream-json
  --output-format stream-json --include-partial-messages --permission-prompt-tool
  stdio`, kept between the chat's questions: each question is the next line on its
  stdin, as in a terminal session. Claude Code starts a login shell once per process
  to take a snapshot of the person's shell setup, and each command then runs in a
  plain `bash -c` that reads the snapshot (strace in Munich, 17 December 2026: the
  snapshot 2.9 to 3.5 s, as it runs ~/.bashrc twice with its conda block; each
  command after it 0.01 s; the client's start 2.6 s on a node that had read it
  before). Started anew per question, it paid both on every question; kept, a second
  question had its client in 0.0 s and its first command in 0.2 s, against 2.6 and
  3.3 s (Munich, the same day). A process that has waited CLAUDE_WAIT_SECONDS for
  its chat's next question ends, and so does the one that waited longest when more
  than CLAUDE_MOST_WAITING wait; the chat's next question then starts one with
  `--resume` and the session's ID. What the assistant's rules would ask the person
  about in a terminal comes as a `can_use_tool` control request; the page asks the
  person, and their answer goes back on stdin (measured with Claude Code 2.1.339 on
  this Mac, 16 December 2026: allowed ran, denied did not; deny rules and the guard
  refuse before any question). Stopped by a signal, which ends the process: the next
  question resumes the session.
* Codex: one `scripts/assistant --codex --app-server` for the server's life, spoken
  to over stdio (JSON-RPC): a thread per chat, in the read-only sandbox of a
  terminal session, `turn/start` per question, `turn/interrupt` to stop. Codex runs
  no hook a person has not trusted, and app-server, unlike `codex` and `codex exec`,
  takes no --dangerously-bypass-hook-trust: so before every turn the guard's hooks,
  those of the home's hooks.json, which scripts/assistant has just copied from this
  clone, are marked trusted the way Codex's own /hooks does it (Munich and this Mac,
  15 December 2026: untrusted, the guard did not run and `echo ... | bash`, which it
  refuses, ran). Every command must then have passed a guard hook first; one that
  starts without stops the turn. Codex's questions to the person (run outside the
  sandbox, change a file, more permissions) are put to the person in the page.

Either way the page asks what a terminal would, with Allow and Deny, and nothing
more: the person's answer is the only one sent, Stop denies a question still open,
and so does the end of the turn.

The server adds a note to each question saying what the page shows (view_note):
the lane, the series or run, the figures on screen and where they come from, so
the answer can name the figure and its source. The person's own words go on as
they wrote them. Each chat is kept as JSON in the clone's outputs/.dashboard,
readable by its owner only, like the server's record.

Every event of a turn carries t, its seconds since the question, so a slow answer
shows where its time went: `started` when the client is up and has the question
(Claude Code's init, Codex's turn/start answered), each command's `tool`, then its
`tool-done` or `tool-error`, the text, the end (17 December 2026: answers of 218 and
274 s in Munich could not be taken apart, only the question having a time).
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

CLEARED_VARIABLES = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY",
                     "CODEX_API_KEY")
"""Removed from both clients' environment: each spends the person's sign-in."""

PROVIDERS = ("claude", "codex")
LABELS = {"claude": "Claude Code", "codex": "Codex"}
SIGN_IN = {
    "claude": "In a terminal on the cluster, run `claude auth login` and sign in with "
              "your Claude account (Pro, Max, Team or Enterprise), then reload this page.",
    "codex": "In a terminal on the cluster, in the clone, run `scripts/assistant --codex "
             "--login` and sign in with your ChatGPT account, then reload this page.",
}

GUARD_COMMAND = 'python3 "$TOMOBEAR_ASSISTANT_REPO/assistant/guard.py"'
"""The one command the assistant's hooks.json runs (assistant/codex/hooks.json)."""

MAX_QUESTION_CHARS = 20_000
CHAT_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
NAME = re.compile(r"^[A-Za-z0-9_.+-]{1,200}$")
STATUS_EVERY_SECONDS = 30.0
REQUEST_SECONDS = 120.0
STOP_GRACE_SECONDS = 5.0
CLAUDE_WAIT_SECONDS = 20 * 60.0
"""How long a chat's Claude Code waits for the chat's next question before it ends."""
CLAUDE_MOST_WAITING = 3
"""How many Claude Code processes may wait for a next question; the longest waiting
ends first. One waiting held 99 MB in Munich (ps, 17 December 2026)."""


class ChatError(RuntimeError):
    """Said to the person in the chat, as it is."""


def client_environment(base: dict[str, str] | None = None,
                       home: Path | None = None) -> dict[str, str]:
    """The server's environment without API keys, with ~/.local/bin last on PATH: both
    clients' installers put their program there, and a Slurm job started from a
    non-interactive shell may not have it on PATH."""

    environment = {key: value for key, value in (base or os.environ).items()
                   if key not in CLEARED_VARIABLES}
    local = (home or Path.home()) / ".local" / "bin"
    parts = [part for part in environment.get("PATH", "").split(os.pathsep) if part]
    if local.is_dir() and str(local) not in parts:
        parts.append(str(local))
    environment["PATH"] = os.pathsep.join(parts)
    return environment


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _first_lines(text: Any, limit: int = 400) -> str:
    text = text if isinstance(text, str) else json.dumps(text)
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ---- chats -----------------------------------------------------------------------------


class Chat:
    """One conversation with one client: its events, as the page draws them."""

    def __init__(self, chat_id: str, provider: str, *, title: str = "",
                 session: str | None = None, created: str | None = None,
                 events: list[dict[str, Any]] | None = None) -> None:
        self.id = chat_id
        self.provider = provider
        self.title = title
        self.session = session
        """Claude Code's session ID or Codex's thread ID, once the first turn has one."""
        self.created = created or _now()
        self.events: list[dict[str, Any]] = events or []
        self.running = False
        self.stopping = False
        self.changed = threading.Condition()
        self.questions: dict[str, Callable[[bool], None]] = {}
        """The client's permission questions the person has not answered yet."""
        self.began: float | None = None
        """time.monotonic() when the running turn's question came: its events carry t."""

    def emit(self, kind: str, **fields: Any) -> dict[str, Any]:
        with self.changed:
            event = {"n": len(self.events), "type": kind, **fields}
            if self.began is not None:
                event["t"] = round(time.monotonic() - self.began, 1)
            self.events.append(event)
            self.changed.notify_all()
            return event

    def ask_person(self, *, tool: str, detail: str, reason: str = "", path: str = "",
                   respond: Callable[[bool], None]) -> None:
        """Put a client's permission question to the person. respond(allow) sends the
        answer back, once: theirs, or no when the turn stops or ends first."""

        question = secrets.token_hex(6)
        with self.changed:
            open_ = self.running and not self.stopping
            if open_:
                self.questions[question] = respond
                self.emit("permission", id=question, tool=tool, detail=detail,
                          reason=reason, path=path)
        if not open_:
            respond(False)

    def answer(self, question: str, allow: bool, by: str = "person") -> None:
        with self.changed:
            respond = self.questions.pop(question, None)
            if respond is None:
                raise ChatError("that question is no longer open")
            self.emit("permission-answer", id=question, allow=allow, by=by)
        respond(allow)

    def close_questions(self, by: str) -> None:
        """No to every question still open: the turn stopped or ended."""

        with self.changed:
            questions = list(self.questions)
        for question in questions:
            try:
                self.answer(question, False, by=by)
            except ChatError:
                continue  # answered meanwhile

    def after(self, n: int, timeout: float) -> tuple[list[dict[str, Any]], bool]:
        """The events from number n on, waited for while a turn runs; and whether one runs."""

        with self.changed:
            if len(self.events) <= n and self.running:
                self.changed.wait(timeout)
            return self.events[n:], self.running

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "provider": self.provider, "title": self.title,
                "created": self.created, "running": self.running,
                "questions": sum(1 for event in self.events if event["type"] == "question")}

    def document(self) -> dict[str, Any]:
        with self.changed:
            return {**self.summary(), "session": self.session, "events": list(self.events)}

    def stored(self) -> dict[str, Any]:
        """As kept on disk: a turn's text pieces joined into one event each."""

        events: list[dict[str, Any]] = []
        with self.changed:
            for event in self.events:
                if event["type"] == "text" and events and events[-1]["type"] == "text":
                    events[-1] = {**events[-1], "text": events[-1]["text"] + event["text"]}
                else:
                    events.append(dict(event))
        for number, event in enumerate(events):
            event["n"] = number
        return {"format": 1, "id": self.id, "provider": self.provider, "title": self.title,
                "session": self.session, "created": self.created, "events": events}


class ChatStore:
    """The chats of one server, each a JSON file readable by its owner only."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._chats: dict[str, Chat] = {}
        self._guard = threading.Lock()

    def create(self, provider: str) -> Chat:
        chat_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        chat = Chat(chat_id, provider)
        with self._guard:
            self._chats[chat_id] = chat
        return chat

    def get(self, chat_id: str) -> Chat:
        if not CHAT_ID.match(chat_id):
            raise KeyError(f"no chat {chat_id}")
        with self._guard:
            chat = self._chats.get(chat_id)
            if chat is not None:
                return chat
            path = self.folder / f"{chat_id}.json"
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError):
                raise KeyError(f"no chat {chat_id}") from None
            if data.get("provider") not in PROVIDERS:
                raise KeyError(f"no chat {chat_id}")
            chat = Chat(chat_id, data["provider"], title=data.get("title", ""),
                        session=data.get("session"), created=data.get("created"),
                        events=list(data.get("events", [])))
            self._chats[chat_id] = chat
            return chat

    def listing(self) -> list[dict[str, Any]]:
        names = ({path.stem for path in self.folder.glob("*.json")}
                 if self.folder.is_dir() else set())
        with self._guard:
            names |= set(self._chats)
        chats = []
        for name in sorted(names, reverse=True):
            try:
                chats.append(self.get(name).summary())
            except KeyError:
                continue
        return chats

    def save(self, chat: Chat) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        os.chmod(self.folder, 0o700)
        path = self.folder / f"{chat.id}.json"
        partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
        descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            json.dump(chat.stored(), stream, indent=1)
            stream.write("\n")
        os.replace(partial, path)


# ---- the clients ------------------------------------------------------------------------


class Client(Protocol):
    name: str

    def status(self) -> dict[str, Any]: ...

    def run(self, chat: Chat, prompt: str, store: ChatStore) -> str: ...

    def stop(self, chat: Chat) -> None: ...


def _tool_detail(name: str, arguments: dict[str, Any], limit: int = 300) -> str:
    for key in ("command", "skill", "file_path", "pattern", "path", "url", "description"):
        value = arguments.get(key)
        if isinstance(value, str) and value:
            return _first_lines(value, limit)
    return ""


QUESTION_DETAIL_CHARS = 4000
"""How much of a command or file a permission question shows: the person decides on it."""

GUARD_SAID = "Blocked by assistant/guard.py"
"""How assistant/guard.py's refusals begin, with either client."""


def _question_detail(tool: str, arguments: dict[str, Any]) -> str:
    """What a permission question shows: the command, or the file and what changes."""

    detail = _tool_detail(tool, arguments, QUESTION_DETAIL_CHARS)
    old, new, content = (arguments.get(key) for key in ("old_string", "new_string", "content"))
    if isinstance(new, str):
        detail += f"\n\nreplacing:\n{old if isinstance(old, str) else ''}\nwith:\n{new}"
    elif isinstance(content, str):
        detail += f"\n\nwritten as:\n{content}"
    return _first_lines(detail, QUESTION_DETAIL_CHARS)


def _permissions_wanted(wanted: dict[str, Any]) -> str:
    """Codex's request for more permissions, in words: what it would read, write, reach."""

    said = []
    files = wanted.get("fileSystem") or {}
    for kind in ("write", "read"):
        paths = files.get(kind) or []
        if paths:
            said.append(f"{kind}: " + ", ".join(str(path) for path in paths))
    for entry in files.get("entries") or []:
        said.append(_first_lines(entry, 300))
    if (wanted.get("network") or {}).get("enabled"):
        said.append("the network")
    return "\n".join(said) or _first_lines(wanted, QUESTION_DETAIL_CHARS)


def _result_text(content: Any) -> str:
    if isinstance(content, list):
        content = "\n".join(block.get("text", "") for block in content
                            if isinstance(block, dict))
    return content if isinstance(content, str) else json.dumps(content)


class _Lines:
    """JSON lines to a process's stdin, from any thread; quiet once it has gone."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream
        self.lock = threading.Lock()

    def send(self, message: dict[str, Any]) -> bool:
        with self.lock:
            try:
                self.stream.write(json.dumps(message) + "\n")
                self.stream.flush()
                return True
            except (BrokenPipeError, OSError, ValueError):
                return False

    def close(self) -> None:
        with self.lock:
            try:
                self.stream.close()
            except (BrokenPipeError, OSError, ValueError):
                pass


class _ClaudeProcess:
    """One chat's `scripts/assistant -p`, kept between the chat's questions."""

    def __init__(self, process: subprocess.Popen[str]) -> None:
        self.process = process
        self.stdin = _Lines(process.stdin)
        self.errors: deque[str] = deque(maxlen=20)
        self.reader = threading.Thread(target=lambda: self.errors.extend(
            line.rstrip() for line in process.stderr or ()), daemon=True)
        self.reader.start()
        self.waiting_since: float | None = None
        """time.monotonic() when it answered the chat's last question; None while it
        answers one."""

    def alive(self) -> bool:
        return self.process.poll() is None

    def end(self) -> None:
        """Close its stdin, on which Claude Code ends; signal it if it does not."""

        self.stdin.close()
        try:
            self.process.wait(STOP_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            ClaudeCode._signal(self.process)
        self.reader.join(5)


class ClaudeCode:
    """`scripts/assistant -p` per chat, streamed as JSON lines, kept between its questions."""

    name = "claude"

    def __init__(self, root: Path, *, launcher: Sequence[str] | None = None,
                 environment: Callable[[], dict[str, str]] = client_environment,
                 wait_seconds: float = CLAUDE_WAIT_SECONDS,
                 most_waiting: int = CLAUDE_MOST_WAITING) -> None:
        self.root = root
        self.launcher = list(launcher or [str(root / "scripts" / "assistant")])
        self.environment = environment
        self.wait_seconds = wait_seconds
        self.most_waiting = most_waiting
        self._processes: dict[str, _ClaudeProcess] = {}
        self._guard = threading.Lock()
        self._sweeper: threading.Thread | None = None
        self._closed = threading.Event()

    def status(self) -> dict[str, Any]:
        environment = self.environment()
        program = shutil.which("claude", path=environment.get("PATH"))
        if program is None:
            return {"signed_in": False, "detail": "Claude Code (claude) is not installed "
                                                  "for this account here."}
        try:
            done = subprocess.run([program, "auth", "status", "--json"], env=environment,
                                  capture_output=True, text=True, timeout=60,
                                  stdin=subprocess.DEVNULL, cwd=self.root)
            data = json.loads(done.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            return {"signed_in": False, "detail": f"`claude auth status` failed: {exc}"}
        if not data.get("loggedIn"):
            return {"signed_in": False, "detail": "Claude Code is not signed in here."}
        if data.get("authMethod") != "claude.ai":
            # A Console login or an API key bills the API, which this chat is not for.
            return {"signed_in": False,
                    "detail": f"Claude Code is signed in with {data.get('authMethod')}, not a "
                              "Claude subscription; this chat runs on a subscription only."}
        plan = data.get("subscriptionType")
        return {"signed_in": True, "detail": f"signed in, {plan} plan" if plan else "signed in",
                "plan": plan}

    def run(self, chat: Chat, prompt: str, store: ChatStore) -> str:
        question = {"type": "user", "session_id": "", "parent_tool_use_id": None,
                    "message": {"role": "user", "content": prompt}}
        claude = self._waiting(chat)
        if claude is None or not claude.alive() or not claude.stdin.send(question):
            if claude is not None:  # it ended while it waited
                self._forget(chat, claude)
                claude.end()
            claude = self._start(chat)
            claude.stdin.send(question)
        result: dict[str, Any] | None = None
        try:
            for line in claude.process.stdout or ():
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                result = self._event(chat, event, store, claude.process, claude.stdin) or result
                if event.get("type") == "result":
                    break  # answered: it waits for the chat's next question
        finally:
            if result is not None and not chat.stopping and claude.alive():
                self._keep(claude)
            else:
                self._forget(chat, claude)
                claude.end()
        if chat.stopping:
            return "stopped"
        if result is None:
            raise ChatError("Claude Code ended without an answer"
                            + (f": {' '.join(claude.errors)}" if claude.errors else
                               f" (exit {claude.process.returncode})"))
        if result.get("is_error"):
            raise ChatError(_first_lines(result.get("result") or result.get("subtype")))
        return "done"

    # -- the chats' processes --

    def _start(self, chat: Chat) -> _ClaudeProcess:
        arguments = [*self.launcher, "-p", "--input-format", "stream-json",
                     "--output-format", "stream-json", "--verbose",
                     "--include-partial-messages", "--permission-prompt-tool", "stdio"]
        if chat.session:
            arguments += ["--resume", chat.session]
        process = subprocess.Popen(arguments, cwd=self.root, env=self.environment(),
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, bufsize=1,
                                   start_new_session=True)
        claude = _ClaudeProcess(process)
        with self._guard:
            self._processes[chat.id] = claude
        return claude

    def _waiting(self, chat: Chat) -> _ClaudeProcess | None:
        """The chat's process if one waits for its next question, now answering it."""

        with self._guard:
            claude = self._processes.get(chat.id)
            if claude is not None:
                claude.waiting_since = None
        return claude

    def _forget(self, chat: Chat, claude: _ClaudeProcess) -> None:
        with self._guard:
            if self._processes.get(chat.id) is claude:
                del self._processes[chat.id]

    def _keep(self, claude: _ClaudeProcess) -> None:
        """It waits for its chat's next question; past CLAUDE_MOST_WAITING waiting, the
        one that waited longest ends."""

        with self._guard:
            claude.waiting_since = time.monotonic()
            waiting = sorted((one.waiting_since, chat_id)
                             for chat_id, one in self._processes.items()
                             if one.waiting_since is not None)
            ended = [self._processes.pop(chat_id)
                     for _, chat_id in waiting[:max(0, len(waiting) - self.most_waiting)]]
            if self._sweeper is None:
                self._sweeper = threading.Thread(target=self._sweep, daemon=True,
                                                 name="claude-sweeper")
                self._sweeper.start()
        for one in ended:
            threading.Thread(target=one.end, daemon=True).start()

    def _sweep(self) -> None:
        """End the processes that waited wait_seconds for their chat's next question."""

        while not self._closed.wait(min(30.0, max(0.05, self.wait_seconds / 4))):
            now = time.monotonic()
            with self._guard:
                ended = [self._processes.pop(chat_id)
                         for chat_id, one in list(self._processes.items())
                         if one.waiting_since is not None
                         and now - one.waiting_since >= self.wait_seconds]
            for one in ended:
                one.end()

    def close(self) -> None:
        """End every chat's process: the server is stopping."""

        self._closed.set()
        with self._guard:
            ended = list(self._processes.values())
            self._processes.clear()
        for one in ended:
            if one.waiting_since is None:
                self._signal(one.process)  # still answering
            one.end()

    def _event(self, chat: Chat, event: dict[str, Any], store: ChatStore,
               process: subprocess.Popen[str], stdin: _Lines) -> dict[str, Any] | None:
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            source = event.get("apiKeySource")
            if source not in (None, "none"):
                # A key from settings (apiKeyHelper, say) would bill the API instead of
                # the person's subscription: stop before the question goes anywhere.
                self._signal(process)
                raise ChatError(f"Claude Code would use an API key here ({source}), not your "
                                "subscription; the chat stopped. Remove the key from Claude "
                                "Code's settings, or ask in a terminal.")
            if event.get("session_id") and event["session_id"] != chat.session:
                chat.session = event["session_id"]
                store.save(chat)
            chat.emit("started")
        elif kind == "stream_event":
            inner = event.get("event") or {}
            delta = inner.get("delta") or {}
            if inner.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
                chat.emit("text", text=delta.get("text", ""))
        elif kind == "assistant":
            for block in (event.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    chat.emit("tool", id=block.get("id", ""), name=block.get("name", ""),
                              detail=_tool_detail(block.get("name", ""), block.get("input") or {}))
        elif kind == "user" and not chat.stopping:
            # After Stop, Claude Code reports the interrupted call as refused "by the
            # user": the chat already says it stopped, so that is left out.
            content = (event.get("message") or {}).get("content")
            for block in content if isinstance(content, list) else []:
                if isinstance(block, dict) and block.get("type") == "tool_result" \
                        and not block.get("is_error"):
                    chat.emit("tool-done", tool=block.get("tool_use_id", ""))
                elif isinstance(block, dict) and block.get("type") == "tool_result":
                    said = _result_text(block.get("content"))
                    if GUARD_SAID in said:
                        # The guard's refusal, said in the chat as Codex's is.
                        chat.emit("note", text=_first_lines(said[said.index(GUARD_SAID):]))
                    else:
                        # A command that failed (an exit code, a missing file) or was
                        # refused: under the command, not between the answer's lines.
                        chat.emit("tool-error", tool=block.get("tool_use_id", ""),
                                  text=_first_lines(said, 300))
        elif kind == "control_request":
            self._control(chat, event, stdin)
        elif kind == "result":
            if event.get("session_id"):
                chat.session = event["session_id"]
            return event
        return None

    @staticmethod
    def _control(chat: Chat, event: dict[str, Any], stdin: _Lines) -> None:
        """A control request: a permission question goes to the person; anything else
        (no other is asked for) is refused."""

        request = event.get("request") or {}
        number = event.get("request_id")
        if not number:
            return
        if request.get("subtype") != "can_use_tool":
            stdin.send({"type": "control_response", "response": {
                "subtype": "error", "request_id": number,
                "error": f"the results page does not answer {request.get('subtype')}"}})
            return
        tool = str(request.get("display_name") or request.get("tool_name") or "a tool")
        arguments = request.get("input") or {}

        def respond(allow: bool) -> None:
            body = ({"behavior": "allow", "updatedInput": arguments} if allow else
                    {"behavior": "deny", "message": "The person said no in the results page."})
            stdin.send({"type": "control_response", "response": {
                "subtype": "success", "request_id": number, "response": body}})

        chat.ask_person(tool=tool, detail=_question_detail(tool, arguments),
                        reason=str(request.get("description") or ""),
                        path=str(request.get("blocked_path") or ""), respond=respond)

    @staticmethod
    def _signal(process: subprocess.Popen[str]) -> None:
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, number)
            except (ProcessLookupError, PermissionError):
                return
            try:
                process.wait(STOP_GRACE_SECONDS)
                return
            except subprocess.TimeoutExpired:
                continue

    def stop(self, chat: Chat) -> None:
        with self._guard:
            claude = self._processes.get(chat.id)
        if claude is not None and claude.waiting_since is None:
            threading.Thread(target=self._signal, args=(claude.process,), daemon=True).start()


class _Turn:
    def __init__(self, chat: Chat) -> None:
        self.chat = chat
        self.id: str | None = None
        self.done = threading.Event()
        self.status: str | None = None
        self.error: str | None = None
        self.guarded = 0
        """preToolUse hooks that let a call through and whose call has not started yet."""
        self.unguarded = False
        self.backlog: list[dict[str, Any]] = []
        """Notifications that came before turn/start answered with the turn's ID."""
        self.changes: dict[str, list[str]] = {}
        """The files of each patch item, for a question about it."""
        self.lock = threading.Lock()
        """Held while a notification is handled, so the backlog goes first, in order."""


class Codex:
    """`scripts/assistant --codex --app-server`, one for the server's life."""

    name = "codex"

    def __init__(self, root: Path, *, launcher: Sequence[str] | None = None,
                 environment: Callable[[], dict[str, str]] = client_environment) -> None:
        self.root = root
        self.launcher = list(launcher or [str(root / "scripts" / "assistant"), "--codex",
                                          "--app-server"])
        self.environment = environment
        self.process: subprocess.Popen[str] | None = None
        self.home: Path | None = None
        self._start_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._guard = threading.Lock()
        self._next = 0
        self._pending: dict[int, tuple[threading.Event, dict[str, Any]]] = {}
        self._turns: dict[str, _Turn] = {}
        self._loaded: set[str] = set()
        self._errors: deque[str] = deque(maxlen=30)
        self._stderr: threading.Thread | None = None

    # -- the process --

    def _alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def _ensure(self) -> None:
        with self._start_lock:
            if self._alive():
                return
            self._loaded.clear()
            self._errors.clear()
            process = subprocess.Popen(self.launcher, cwd=self.root, env=self.environment(),
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, bufsize=1,
                                       start_new_session=True)
            self.process = process
            threading.Thread(target=self._read, args=(process,), daemon=True,
                             name="codex-app-server").start()
            self._stderr = threading.Thread(target=lambda: self._errors.extend(
                line.rstrip() for line in process.stderr or ()), daemon=True)
            self._stderr.start()
            answer = self.request("initialize", {"clientInfo": {
                "name": "tomobear-results", "title": "TomoBEAR results page", "version": "1"}})
            self._send({"method": "initialized"})
            home = answer.get("codexHome")
            self.home = Path(home) if home else None

    def _send(self, message: dict[str, Any]) -> None:
        process = self.process
        if process is None or process.stdin is None:
            raise ChatError("Codex's app-server is not running")
        with self._write_lock:
            try:
                process.stdin.write(json.dumps(message) + "\n")
                process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                raise ChatError(self._ended()) from None

    def _ended(self) -> str:
        if self._stderr is not None and not self._alive():
            self._stderr.join(2)  # what scripts/assistant said before it ended
        said = " ".join(line for line in self._errors if line.strip())
        return "Codex's app-server ended" + (f": {_first_lines(said, 800)}" if said else "")

    def request(self, method: str, params: dict[str, Any],
                timeout: float = REQUEST_SECONDS) -> dict[str, Any]:
        with self._guard:
            self._next += 1
            number = self._next
            waiting = (threading.Event(), {})
            self._pending[number] = waiting
        try:
            self._send({"method": method, "id": number, "params": params})
            if not waiting[0].wait(timeout):
                raise ChatError(f"Codex did not answer {method} in {timeout:.0f} s")
        finally:
            with self._guard:
                self._pending.pop(number, None)
        reply = waiting[1]
        if "ended" in reply:
            raise ChatError(self._ended())
        if "error" in reply:
            error = reply["error"]
            raise ChatError(f"Codex refused {method}: "
                            f"{error.get('message', error) if isinstance(error, dict) else error}")
        return reply.get("result") or {}

    def _read(self, process: subprocess.Popen[str]) -> None:
        for line in process.stdout or ():
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if not isinstance(message, dict):
                continue
            if "method" not in message and "id" in message:
                with self._guard:
                    waiting = self._pending.get(message["id"])
                if waiting is not None:
                    waiting[1].update(message)
                    waiting[0].set()
            elif "id" in message:
                self._answer(message)
            else:
                self._notified(message)
        process.wait()
        with self._guard:
            pending = list(self._pending.values())
            turns = list(self._turns.values())
        for event, reply in pending:
            reply["ended"] = True
            event.set()
        for turn in turns:
            turn.error = turn.error or self._ended()
            turn.done.set()

    # -- what Codex asks: the person answers --

    def _reply(self, number: Any, result: dict[str, Any]) -> None:
        try:
            self._send({"id": number, "result": result})
        except ChatError:
            pass  # app-server ended: the turn ends with that

    def _answer(self, message: dict[str, Any]) -> None:
        """Codex's questions, on the reader's thread: each goes to the person and is
        answered when they click, so the reader never waits for them."""

        method = message.get("method", "")
        params = message.get("params") or {}
        number = message["id"]
        turn = self._turn_of(params)
        reason = str(params.get("reason") or "")
        if method in ("item/commandExecution/requestApproval",
                      "item/fileChange/requestApproval"):
            if method.startswith("item/commandExecution"):
                tool = "shell"
                detail = _first_lines(params.get("command") or "", QUESTION_DETAIL_CHARS)
                path = str(params.get("cwd") or "")
            else:
                tool = "patch"
                files = turn.changes.get(str(params.get("itemId"))) if turn else None
                detail = ", ".join(files or []) or "files"
                path = str(params.get("grantRoot") or "")

            def respond(allow: bool) -> None:
                self._reply(number, {"decision": "accept" if allow else "decline"})
        elif method == "item/permissions/requestApproval":
            wanted = params.get("permissions") or {}
            tool = "permissions"
            detail = _permissions_wanted(wanted)
            path = str(params.get("cwd") or "")

            def respond(allow: bool) -> None:
                self._reply(number, {"permissions": wanted, "scope": "turn"} if allow
                            else {"permissions": {}})
        elif method == "mcpServer/elicitation/request":
            self._reply(number, {"action": "decline"})  # it has no MCP servers
            return
        elif method in ("execCommandApproval", "applyPatchApproval"):
            # The protocol's first version; threads started here ask in the one above.
            self._reply(number, {"decision": {"denied": {
                "rejection": "the results page answers only item/... approvals"}}})
            return
        else:
            try:
                self._send({"id": number, "error": {
                    "code": -32601, "message": f"the results page does not answer {method}"}})
            except ChatError:
                pass
            return
        if turn is None:
            respond(False)  # no turn of this server's: nobody to ask
            return
        turn.chat.ask_person(tool=tool, detail=detail, reason=reason, path=path,
                             respond=respond)

    # -- notifications --

    def _turn_of(self, params: dict[str, Any]) -> _Turn | None:
        thread = params.get("threadId")
        with self._guard:
            return self._turns.get(thread) if isinstance(thread, str) else None

    def _notified(self, message: dict[str, Any]) -> None:
        params = message.get("params") or {}
        turn = self._turn_of(params)
        if turn is None:
            return
        turn_id = params.get("turnId") or (params.get("turn") or {}).get("id")
        with turn.lock:
            if turn.id is None:
                turn.backlog.append(message)
            elif not turn_id or turn_id == turn.id:
                self._on(turn, message.get("method", ""), params)

    def _on(self, turn: _Turn, method: str, params: dict[str, Any]) -> None:
        chat = turn.chat
        if method == "item/agentMessage/delta":
            chat.emit("text", text=params.get("delta", ""))
        elif method == "hook/completed":
            run = params.get("run") or {}
            if run.get("eventName") == "preToolUse":
                if run.get("status") == "completed":
                    turn.guarded += 1
                elif run.get("status") == "blocked":
                    entries = [entry.get("text", "") for entry in run.get("entries") or []]
                    chat.emit("note", text=_first_lines(" ".join(entries) or "the guard "
                                                        "refused a command"))
        elif method == "item/started":
            item = params.get("item") or {}
            if item.get("type") in ("commandExecution", "fileChange"):
                if turn.guarded > 0:
                    turn.guarded -= 1
                elif not turn.unguarded:
                    turn.unguarded = True
                    turn.error = ("A command started without the assistant's guard "
                                  "(assistant/guard.py) looking at it first, so the chat "
                                  "stopped the turn.")
                    threading.Thread(target=self._interrupt, args=(turn,), daemon=True).start()
                if item.get("type") == "commandExecution":
                    chat.emit("tool", id=item.get("id", ""), name="shell",
                              detail=_first_lines(item.get("command", ""), 300))
                else:
                    files = [str(change.get("path", "")) for change in item.get("changes") or []]
                    turn.changes[str(item.get("id"))] = files
                    chat.emit("tool", id=item.get("id", ""), name="patch",
                              detail=", ".join(files))
        elif method == "item/completed":
            item = params.get("item") or {}
            if item.get("type") in ("commandExecution", "fileChange"):
                status, code = item.get("status"), item.get("exitCode")
                if status in ("failed", "declined") or code not in (None, 0):
                    chat.emit("tool-error", tool=item.get("id", ""),
                              text="declined" if status == "declined"
                              else f"exit code {code}" if code not in (None, 0) else "failed")
                else:
                    chat.emit("tool-done", tool=item.get("id", ""))
        elif method == "error":
            error = params.get("error") or {}
            if not params.get("willRetry"):
                turn.error = turn.error or _first_lines(error.get("message") or error)
        elif method == "turn/completed":
            body = params.get("turn") or {}
            turn.status = body.get("status")
            if body.get("status") == "failed" and body.get("error"):
                failure = body["error"]
                turn.error = turn.error or _first_lines(
                    failure.get("message") if isinstance(failure, dict) else failure)
            turn.done.set()

    # -- what the chat calls --

    def status(self) -> dict[str, Any]:
        try:
            self._ensure()
            account = self.request("account/read", {"refreshToken": False}, timeout=60)
        except ChatError as exc:
            return {"signed_in": False, "detail": str(exc)}
        except OSError as exc:
            return {"signed_in": False, "detail": f"cannot start Codex: {exc}"}
        found = account.get("account") or {}
        if found.get("type") != "chatgpt":
            return {"signed_in": False, "detail": "Codex is not signed in with a ChatGPT "
                                                  "account here" + (f" ({found.get('type')})"
                                                                    if found else "")}
        plan = found.get("planType")
        return {"signed_in": True, "detail": f"signed in, ChatGPT {plan}" if plan else
                "signed in", "plan": plan}

    def guard(self) -> int:
        """Mark the guard's hooks trusted, as Codex's /hooks would; raise unless every
        hook of the home's hooks.json is the guard's and is trusted. Returns how many."""

        expected = expected_hooks(self.root)
        own: list[dict[str, Any]] = []
        for attempt in range(2):
            listed = self.request("hooks/list", {"cwds": [str(self.root)]}).get("data") or []
            hooks = [hook for entry in listed for hook in entry.get("hooks") or []]
            own = [hook for hook in hooks if self._own(hook)]
            if len(own) != expected or any(hook.get("command") != GUARD_COMMAND for hook in own):
                raise ChatError(f"the assistant's Codex home holds {len(own)} hooks where the "
                                f"clone's assistant/codex/hooks.json has {expected}, or other "
                                "commands; the chat runs Codex only behind the guard")
            waiting = [hook for hook in own if hook.get("trustStatus") != "trusted"
                       or not hook.get("enabled", True)]
            if not waiting:
                return len(own)
            if attempt == 0:
                self.request("config/batchWrite", {"edits": [{
                    "keyPath": "hooks.state", "mergeStrategy": "upsert",
                    "value": {hook["key"]: {"trusted_hash": hook["currentHash"], "enabled": True}
                              for hook in waiting}}], "reloadUserConfig": True})
        raise ChatError("Codex would not run the assistant's guard here (its hooks stay "
                        "untrusted); the chat runs Codex only behind the guard")

    def _own(self, hook: dict[str, Any]) -> bool:
        if self.home is None or not hook.get("sourcePath"):
            return False
        try:
            return Path(hook["sourcePath"]).resolve() == (self.home / "hooks.json").resolve()
        except OSError:
            return False

    def run(self, chat: Chat, prompt: str, store: ChatStore) -> str:
        self._ensure()
        self.guard()
        thread_id = chat.session
        thread_options = {"cwd": str(self.root), "sandbox": "read-only",
                          "approvalPolicy": "on-request"}
        if thread_id is None:
            thread_id = self.request("thread/start", thread_options)["thread"]["id"]
            chat.session = thread_id
            store.save(chat)
            self._loaded.add(thread_id)
        elif thread_id not in self._loaded:
            self.request("thread/resume", {"threadId": thread_id, **thread_options})
            self._loaded.add(thread_id)
        turn = _Turn(chat)
        with self._guard:
            self._turns[thread_id] = turn
        try:
            started = self.request("turn/start", {
                "threadId": thread_id, "input": [{"type": "text", "text": prompt}]})
            with turn.lock:
                turn.id = (started.get("turn") or {}).get("id") or ""
                chat.emit("started")
                for message in turn.backlog:
                    params = message.get("params") or {}
                    turn_id = params.get("turnId") or (params.get("turn") or {}).get("id")
                    if not turn_id or turn_id == turn.id:
                        self._on(turn, message.get("method", ""), params)
                turn.backlog = []
            if chat.stopping:
                self._interrupt(turn)
            turn.done.wait()
        finally:
            with self._guard:
                self._turns.pop(thread_id, None)
        if turn.error and not (chat.stopping and turn.status == "interrupted"):
            raise ChatError(turn.error)
        return "stopped" if turn.status == "interrupted" else "done"

    def _interrupt(self, turn: _Turn) -> None:
        if turn.id is None or turn.chat.session is None:
            return
        try:
            self.request("turn/interrupt", {"threadId": turn.chat.session, "turnId": turn.id},
                         timeout=30)
        except ChatError:
            pass

    def stop(self, chat: Chat) -> None:
        with self._guard:
            turn = self._turns.get(chat.session or "")
        if turn is not None:
            threading.Thread(target=self._interrupt, args=(turn,), daemon=True).start()

    def close(self) -> None:
        if self._alive() and self.process is not None:
            self.process.terminate()


def expected_hooks(root: Path) -> int:
    """How many hook handlers the clone's assistant/codex/hooks.json declares."""

    data = json.loads((root / "assistant" / "codex" / "hooks.json").read_text())
    return sum(len(group.get("hooks") or []) for groups in (data.get("hooks") or {}).values()
               for group in groups)


# ---- what the page shows, said to the assistant ------------------------------------------


def _shown(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def view_note(view: str, *, root: Path, lane: Path | None, project: Path,
              series: Iterable[str], runs: Iterable[str] = (), fsc: Iterable[str] = (),
              runs_folder: Path | None = None) -> tuple[str, str]:
    """What the page shows, as (a label for the page, a note for the assistant).

    Only names and paths the server knows: the assistant reads the numbers itself,
    with its own tools, and so can say where each comes from."""

    kind, _, name = view.partition("/")
    where = (f"the results page of lane {_shown(lane, root)} (project folder "
             f"{_shown(project, root)})" if lane is not None
             else f"the results page of project folder {_shown(project, root)}")
    on_screen = None
    label = "the project"
    if NAME.match(name or ""):
        if kind == "series" and name in series:
            label = f"tomogram and picks of {name}"
            on_screen = (f"series {name}: its tomogram as XY and XZ slabs with the picks as "
                         "circles (figures 'XY slab' and 'XZ slab'), the histogram of the "
                         "picks' scores with a threshold ('Scores'), and the chosen pick's "
                         f"tile ('Pick'), all drawn from the tomogram and picks registered "
                         f"for {name} in the project's artifacts.json")
        elif kind == "ctf" and name in series:
            label = f"CTF of {name}"
            on_screen = (f"the CTF tab of series {name}: the figures 'Defocus per tilt' and "
                         "'How far the CTF fit reached', the fit's diagnostic image of one "
                         "tilt, and its numbers and QC warnings, drawn from the CTF fit "
                         f"registered for {name} in the project's artifacts.json, as the "
                         "PDF report's CTF page")
        elif kind == "mra" and name in runs:
            folder = _shown(runs_folder / name, root) if runs_folder else name
            label = f"classification run {name}"
            on_screen = (f"classification run {name} (folder {folder}): the figure 'Class "
                         "sizes' per iteration, the class averages as z sections, and the "
                         "classes in 3D")
        elif kind == "fsc" and name in fsc:
            label = f"FSC {name}"
            folder = f" in {_shown(runs_folder, root)}" if runs_folder else ""
            on_screen = (f"the FSC {name}{folder}: the figure 'Fourier shell correlation "
                         "between the two halves' and the resolutions it reads")
    note = (f"[Added by the results page, not typed by the person: they are looking at "
            f"{where}"
            + (f"; on screen: {on_screen}" if on_screen else "")
            + ". Answer about that unless they say otherwise, and name the figure and the "
              "file each fact comes from. They read you in the page's chat panel, not in a "
              "terminal: slash commands such as /add-dir do nothing there. What needs their "
              "permission, do as you would in a terminal: the page asks them, with Allow and "
              "Deny, and passes their answer on.]")
    return label, note


# ---- the chat as the server runs it ------------------------------------------------------


class ChatService:
    def __init__(self, store: ChatStore, clients: dict[str, Client],
                 describe: Callable[[str], tuple[str, str]]) -> None:
        self.store = store
        self.clients = clients
        self.describe = describe
        self._status: dict[str, tuple[float, dict[str, Any]]] = {}
        self._status_lock = threading.Lock()

    def providers(self, fresh: bool = False) -> list[dict[str, Any]]:
        answers = []
        for name in PROVIDERS:
            client = self.clients.get(name)
            if client is None:
                answers.append({"name": name, "label": LABELS[name], "signed_in": False,
                                "detail": "not offered by this server"})
                continue
            with self._status_lock:
                known = self._status.get(name)
            if fresh or known is None or time.monotonic() - known[0] > STATUS_EVERY_SECONDS:
                try:
                    answer = client.status()
                except Exception as exc:  # noqa: BLE001 - one client's failure leaves the other
                    answer = {"signed_in": False, "detail": f"{type(exc).__name__}: {exc}"}
                known = (time.monotonic(), answer)
                with self._status_lock:
                    self._status[name] = known
            answers.append({"name": name, "label": LABELS[name], "sign_in": SIGN_IN[name],
                            **known[1]})
        return answers

    def ask(self, chat_id: str | None, provider: str, text: str, view: str
            ) -> tuple[Chat, int]:
        """Start a turn in a thread; the chat and the number of its question's event."""

        if provider not in self.clients:
            raise ChatError(f"no client {provider} here")
        text = text.strip()
        if not text:
            raise ChatError("the question is empty")
        if len(text) > MAX_QUESTION_CHARS:
            raise ChatError(f"the question is longer than {MAX_QUESTION_CHARS} characters")
        chat = self.store.get(chat_id) if chat_id else self.store.create(provider)
        if chat.provider != provider:
            raise ChatError(f"this chat is with {LABELS[chat.provider]}; start a new chat "
                            f"for {LABELS[provider]}")
        label, note = self.describe(view)
        with chat.changed:
            if chat.running:
                raise ChatError("this chat is still answering; stop it first")
            chat.running = True
            chat.stopping = False
            chat.began = time.monotonic()
        if not chat.title:
            chat.title = _first_lines(text.splitlines()[0], 80)
        question = chat.emit("question", text=text, about=label, time=_now())
        threading.Thread(target=self._turn, args=(chat, f"{note}\n\n{text}"), daemon=True,
                         name=f"chat-{chat.id}").start()
        return chat, question["n"]

    def _turn(self, chat: Chat, prompt: str) -> None:
        began = chat.began if chat.began is not None else time.monotonic()
        state = "failed"
        try:
            state = self.clients[chat.provider].run(chat, prompt, self.store)
        except ChatError as exc:
            chat.emit("error", text=str(exc))
        except Exception as exc:  # noqa: BLE001 - said in the chat, the server goes on
            chat.emit("error", text=f"{type(exc).__name__}: {exc}")
        finally:
            chat.close_questions("end")
            if chat.stopping and state != "done":
                state = "stopped"
            # Under the chat's lock, so that a page reading the stream sees the end
            # before it sees the turn no longer running.
            with chat.changed:
                chat.running = False
                chat.stopping = False
                chat.emit("end", state=state, seconds=round(time.monotonic() - began, 1))
                chat.began = None
            try:
                self.store.save(chat)
            except OSError as exc:
                chat.emit("error", text=f"the chat could not be saved: {exc}")

    def stop(self, chat_id: str) -> Chat:
        chat = self.store.get(chat_id)
        with chat.changed:
            if not chat.running:
                return chat
            chat.stopping = True
        chat.close_questions("stop")
        self.clients[chat.provider].stop(chat)
        return chat

    def answer(self, chat_id: str, question: str, allow: bool) -> Chat:
        """The person's answer to a client's permission question."""

        chat = self.store.get(chat_id)
        chat.answer(question, allow)
        return chat
