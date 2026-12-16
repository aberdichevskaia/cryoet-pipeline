"""The results page's chat (src/tomobear/dashboard/chat.py) against stand-ins for
the two clients: a `scripts/assistant -p` that prints Claude Code's stream-json, and
a `codex app-server` that speaks its JSON-RPC over stdio. What the stand-ins answer
was read from the real clients in Munich and on the Mac (15 December 2026,
docs/dashboard.md); these tests hold the chat to what it does with those answers:
no API key reaches a client, the guard's hooks are trusted before a Codex turn and
every command passes one, Codex's questions are answered no, Stop stops, and a
chat is kept readable by its owner only.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tomobear.dashboard import chat as chat_module
from tomobear.dashboard.chat import (
    GUARD_COMMAND,
    Chat,
    ChatError,
    ChatService,
    ChatStore,
    ClaudeCode,
    Codex,
    client_environment,
    expected_hooks,
    view_note,
)
from tomobear.dashboard.data import ResultsProject
from tomobear.dashboard.server import ResultsServer

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"ANTHROPIC_API_KEY": "sk-ant-test", "ANTHROPIC_AUTH_TOKEN": "t",
        "OPENAI_API_KEY": "sk-test", "CODEX_API_KEY": "c"}

FAKE_CLAUDE = r'''
import json, os, signal, sys, time
mode = os.environ.get("FAKE_MODE", "ok")
with open(os.environ["FAKE_CALLS"], "a") as calls:
    calls.write(json.dumps({"argv": sys.argv[1:], "keys": sorted(
        k for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY",
                    "CODEX_API_KEY") if k in os.environ)}) + "\n")
def say(event):
    print(json.dumps(event), flush=True)
def interrupted(*_):
    # What Claude Code 2.1.339 printed in Munich when the chat sent it SIGINT.
    say({"type": "user", "message": {"content": [{"type": "tool_result",
         "tool_use_id": "t2", "is_error": True,
         "content": "The user doesn't want to proceed with this tool use."}]}})
    sys.exit(130)
signal.signal(signal.SIGINT, interrupted)
resumed = "--resume" in sys.argv
session = sys.argv[sys.argv.index("--resume") + 1] if resumed else "session-1"
say({"type": "system", "subtype": "init", "session_id": session,
     "apiKeySource": "ANTHROPIC_API_KEY" if mode == "apikey" else "none"})
if mode == "apikey":
    time.sleep(30)
    sys.exit(0)
def delta(text):
    say({"type": "stream_event", "event": {"type": "content_block_delta", "index": 0,
         "delta": {"type": "text_delta", "text": text}}})
say({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1",
     "name": "Bash", "input": {"command": "python3 scripts/show_project.py lane.toml"}}]}})
say({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1",
     "is_error": True, "content": "Claude requested permissions to use Bash"}]}})
delta("TS_01 is at ")
if mode == "slow":
    time.sleep(30)
delta("extract-particles.")
say({"type": "assistant", "message": {"content": [{"type": "text", "text": "whole"}]}})
say({"type": "result", "subtype": "success", "is_error": False, "result": "done",
     "session_id": session})
'''

FAKE_CODEX = r'''
import json, os, sys, threading
mode = os.environ.get("FAKE_MODE", "ok")
home = os.environ["FAKE_HOME"]
state_path = os.environ["FAKE_STATE"]
log = open(os.environ["FAKE_LOG"], "a")
command = os.environ.get("FAKE_COMMAND", 'python3 "$TOMOBEAR_ASSISTANT_REPO/assistant/guard.py"')
lock = threading.Lock()
def send(message):
    with lock:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()
def trusted():
    try:
        return json.load(open(state_path))
    except (OSError, ValueError):
        return {}
waiting = {}
turns = 0
for line in sys.stdin:
    message = json.loads(line)
    log.write(json.dumps(message) + "\n"); log.flush()
    method = message.get("method")
    if method is None:
        continue  # an answer to one of our requests: logged
    number, params = message.get("id"), message.get("params") or {}
    if method == "initialize":
        send({"id": number, "result": {"codexHome": home}})
    elif method == "account/read":
        send({"id": number, "result": {"account": {"type": "chatgpt", "planType": "plus",
                                                   "email": "someone@example.org"}}})
    elif method == "hooks/list":
        hooks = []
        for index, event in enumerate(["preToolUse", "preToolUse", "permissionRequest"]):
            key = f"{home}/hooks.json:{event}:{index}:0"
            hooks.append({"key": key, "eventName": event, "command": command,
                          "sourcePath": f"{home}/hooks.json", "enabled": True,
                          "currentHash": f"sha256:h{index}",
                          "trustStatus": "trusted" if trusted().get(key) == f"sha256:h{index}"
                          else "untrusted"})
        send({"id": number, "result": {"data": [{"cwd": params["cwds"][0], "hooks": hooks,
                                                  "errors": [], "warnings": []}]}})
    elif method == "config/batchWrite":
        known = trusted()
        for edit in params["edits"]:
            for key, value in edit["value"].items():
                known[key] = value["trusted_hash"]
        json.dump(known, open(state_path, "w"))
        send({"id": number, "result": {"status": "ok"}})
    elif method == "thread/start":
        send({"id": number, "result": {"thread": {"id": "thread-1"}}})
    elif method == "thread/resume":
        send({"id": number, "result": {"thread": {"id": params["threadId"]}}})
    elif method == "turn/start":
        turns += 1
        turn = f"turn-{turns}"
        thread = params["threadId"]
        base = {"threadId": thread, "turnId": turn}
        if mode != "unguarded":
            # Before turn/start's answer, as Codex may send it: the chat keeps it.
            send({"method": "hook/completed", "params": {**base, "run": {
                "eventName": "preToolUse", "status": "completed", "entries": []}}})
        send({"id": number, "result": {"turn": {"id": turn}}})
        send({"method": "item/started", "params": {**base, "startedAtMs": 0, "item": {
            "type": "commandExecution", "id": "c1", "command": "ls configs/lanes"}}})
        if mode == "approval":
            send({"id": 900, "method": "item/commandExecution/requestApproval", "params": {
                **base, "itemId": "c2", "command": "squeue --me", "reason": "needs the network"}})
        if mode in ("unguarded", "slow"):
            send({"method": "item/agentMessage/delta", "params": {**base, "itemId": "m1",
                                                                   "delta": "Looking"}})
            waiting[thread] = turn
            continue
        if mode == "blocked":
            send({"method": "hook/completed", "params": {**base, "run": {
                "eventName": "preToolUse", "status": "blocked",
                "entries": [{"kind": "feedback", "text": "Blocked by assistant/guard.py: no"}]}}})
        for piece in ("TS_01 is at ", "extract-particles."):
            send({"method": "item/agentMessage/delta", "params": {**base, "itemId": "m1",
                                                                   "delta": piece}})
        send({"method": "turn/completed", "params": {"threadId": thread, "turn": {
            "id": turn, "status": "completed"}}})
    elif method == "turn/interrupt":
        send({"id": number, "result": {}})
        turn = waiting.pop(params["threadId"], None)
        if turn:
            send({"method": "turn/completed", "params": {"threadId": params["threadId"],
                  "turn": {"id": turn, "status": "interrupted"}}})
    else:
        send({"id": number, "error": {"code": -32601, "message": method}})
'''


def _script(tmp_path: Path, name: str, text: str) -> list[str]:
    path = tmp_path / name
    path.write_text(text)
    return [sys.executable, str(path)]


def _environment(tmp_path: Path, **extra: str):
    def environment() -> dict[str, str]:
        return client_environment({**os.environ, **KEYS, **extra}, home=tmp_path)
    return environment


def _finished(chat: Chat, timeout: float = 20) -> list[dict]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        events, running = chat.after(0, 0.5)
        if not running and events and events[-1]["type"] == "end":
            return events
    raise AssertionError(f"the turn did not end: {chat.events}")


def _kinds(events: list[dict]) -> list[str]:
    return [event["type"] for event in events]


def _text(events: list[dict]) -> str:
    return "".join(event["text"] for event in events if event["type"] == "text")


# ---- the environment and the store --------------------------------------------------------


def test_no_api_key_reaches_a_client_and_local_bin_is_on_path(tmp_path: Path) -> None:
    (tmp_path / ".local" / "bin").mkdir(parents=True)
    environment = client_environment({"PATH": "/usr/bin", "HOME": "/h", **KEYS}, home=tmp_path)
    assert not set(KEYS) & set(environment)
    assert environment["PATH"].split(os.pathsep) == ["/usr/bin", str(tmp_path / ".local" / "bin")]
    assert environment["HOME"] == "/h"


def test_a_chat_is_kept_readable_by_its_owner_only_with_its_text_joined(tmp_path: Path) -> None:
    store = ChatStore(tmp_path / "chats" / "project-key")
    chat = store.create("claude")
    chat.title = "where is TS_01?"
    chat.session = "session-1"
    chat.emit("question", text="where is TS_01?", about="CTF of TS_01")
    for piece in ("TS_01 ", "is ", "done."):
        chat.emit("text", text=piece)
    chat.emit("end", state="done", seconds=1.0)
    store.save(chat)
    path = store.folder / f"{chat.id}.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.folder.stat().st_mode) == 0o700
    again = ChatStore(store.folder).get(chat.id)
    assert _kinds(again.events) == ["question", "text", "end"]
    assert again.events[1]["text"] == "TS_01 is done." and again.session == "session-1"
    assert [one["id"] for one in ChatStore(store.folder).listing()] == [chat.id]
    with pytest.raises(KeyError):
        store.get("../../etc/passwd")


# ---- Claude Code ------------------------------------------------------------------------


def _claude(tmp_path: Path, mode: str = "ok") -> tuple[ChatService, Path]:
    calls = tmp_path / "claude-calls"
    client = ClaudeCode(ROOT, launcher=_script(tmp_path, "fake_claude.py", FAKE_CLAUDE),
                        environment=_environment(tmp_path, FAKE_MODE=mode,
                                                 FAKE_CALLS=str(calls)))
    service = ChatService(ChatStore(tmp_path / "chats"), {"claude": client},
                          lambda view: (f"label {view}", f"[note about {view}]"))
    return service, calls


def test_claude_answers_and_the_next_question_resumes_its_session(tmp_path: Path) -> None:
    service, calls = _claude(tmp_path)
    chat, first = service.ask(None, "claude", "Where is TS_01?", "series/TS_01")
    assert first == 0
    events = _finished(chat)
    assert _kinds(events) == ["question", "tool", "note", "text", "text", "end"]
    assert events[0]["about"] == "label series/TS_01"
    assert events[1]["detail"] == "python3 scripts/show_project.py lane.toml"
    assert _text(events) == "TS_01 is at extract-particles."  # not the whole message again
    assert events[-1]["state"] == "done" and chat.session == "session-1"
    service.ask(chat.id, "claude", "And its CTF?", "ctf/TS_01")
    _finished(chat)
    first_call, second_call = [json.loads(line) for line in calls.read_text().splitlines()]
    assert first_call["keys"] == [] and second_call["keys"] == []
    prompt = first_call["argv"][first_call["argv"].index("-p") + 1]
    assert prompt == "[note about series/TS_01]\n\nWhere is TS_01?"
    assert "--resume" not in first_call["argv"]
    assert second_call["argv"][second_call["argv"].index("--resume") + 1] == "session-1"
    for option in ("stream-json", "--verbose", "--include-partial-messages"):
        assert option in second_call["argv"]
    stored = json.loads((service.store.folder / f"{chat.id}.json").read_text())
    assert stored["session"] == "session-1" and stored["title"] == "Where is TS_01?"


def test_claude_with_an_api_key_is_stopped_before_it_answers(tmp_path: Path) -> None:
    service, _ = _claude(tmp_path, mode="apikey")
    began = time.monotonic()
    chat, _ = service.ask(None, "claude", "Where is TS_01?", "")
    events = _finished(chat)
    assert time.monotonic() - began < 15  # killed, not waited for
    assert events[-1]["state"] == "failed"
    assert any(event["type"] == "error" and "API key" in event["text"] for event in events)


def test_stop_ends_a_claude_answer_and_says_so(tmp_path: Path) -> None:
    service, _ = _claude(tmp_path, mode="slow")
    chat, _ = service.ask(None, "claude", "Tell me everything.", "")
    deadline = time.monotonic() + 10
    while "text" not in _kinds(chat.events) and time.monotonic() < deadline:
        time.sleep(0.05)
    began = time.monotonic()
    service.stop(chat.id)
    events = _finished(chat)
    assert time.monotonic() - began < 10
    assert events[-1]["state"] == "stopped"
    assert "extract-particles." not in _text(events)
    assert not any("proceed" in event.get("text", "") for event in events)


def test_a_chat_stays_with_its_client(tmp_path: Path) -> None:
    service, _ = _claude(tmp_path)
    chat, _ = service.ask(None, "claude", "Where is TS_01?", "")
    _finished(chat)
    service.clients["codex"] = service.clients["claude"]
    with pytest.raises(ChatError, match="start a new chat"):
        service.ask(chat.id, "codex", "And now?", "")


def test_an_empty_or_huge_question_is_refused(tmp_path: Path) -> None:
    service, calls = _claude(tmp_path)
    with pytest.raises(ChatError):
        service.ask(None, "claude", "   ", "")
    with pytest.raises(ChatError):
        service.ask(None, "claude", "x" * (chat_module.MAX_QUESTION_CHARS + 1), "")
    assert not calls.exists()


# ---- Codex ----------------------------------------------------------------------------


@pytest.fixture
def codex_home(tmp_path: Path) -> Path:
    home = tmp_path / "codex-home"
    home.mkdir()
    (home / "hooks.json").write_text((ROOT / "assistant" / "codex" / "hooks.json").read_text())
    return home


def _codex(tmp_path: Path, home: Path, mode: str = "ok", **extra: str
           ) -> tuple[ChatService, Codex, Path]:
    log = tmp_path / "codex-log"
    client = Codex(ROOT, launcher=_script(tmp_path, "fake_codex.py", FAKE_CODEX),
                   environment=_environment(tmp_path, FAKE_MODE=mode, FAKE_HOME=str(home),
                                            FAKE_STATE=str(tmp_path / "trust.json"),
                                            FAKE_LOG=str(log), **extra))
    service = ChatService(ChatStore(tmp_path / "chats"), {"codex": client},
                          lambda view: ("label", "[note]"))
    return service, client, log


def _sent(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_the_assistant_hooks_json_has_three_guard_hooks() -> None:
    assert expected_hooks(ROOT) == 3
    hooks = json.loads((ROOT / "assistant" / "codex" / "hooks.json").read_text())["hooks"]
    commands = {hook["command"] for groups in hooks.values() for group in groups
                for hook in group["hooks"]}
    assert commands == {GUARD_COMMAND}


def test_codex_trusts_the_guard_then_answers_in_a_read_only_thread(
        tmp_path: Path, codex_home: Path) -> None:
    service, client, log = _codex(tmp_path, codex_home)
    try:
        chat, _ = service.ask(None, "codex", "Where is TS_01?", "series/TS_01")
        events = _finished(chat)
        assert _kinds(events) == ["question", "tool", "text", "text", "end"], events
        assert _text(events) == "TS_01 is at extract-particles."
        assert events[-1]["state"] == "done" and chat.session == "thread-1"
        sent = _sent(log)
        methods = [message.get("method") for message in sent if "method" in message]
        assert methods[:7] == ["initialize", "initialized", "hooks/list", "config/batchWrite",
                               "hooks/list", "thread/start", "turn/start"]
        write = next(message for message in sent if message.get("method") == "config/batchWrite")
        edit = write["params"]["edits"][0]
        assert edit["keyPath"] == "hooks.state" and edit["mergeStrategy"] == "upsert"
        assert {value["trusted_hash"] for value in edit["value"].values()} == {
            "sha256:h0", "sha256:h1", "sha256:h2"}
        thread = next(message for message in sent if message.get("method") == "thread/start")
        assert thread["params"]["sandbox"] == "read-only"
        assert thread["params"]["approvalPolicy"] == "on-request"
        turn = next(message for message in sent if message.get("method") == "turn/start")
        assert turn["params"]["input"] == [{"type": "text", "text": "[note]\n\nWhere is TS_01?"}]
        # The next question: the same thread, the trust already there.
        service.ask(chat.id, "codex", "And its CTF?", "")
        _finished(chat)
        later = [message.get("method") for message in _sent(log)[len(sent):]]
        assert later == ["hooks/list", "turn/start"]
    finally:
        client.close()


def test_codex_is_not_asked_when_its_hooks_are_not_the_guard(
        tmp_path: Path, codex_home: Path) -> None:
    service, client, log = _codex(tmp_path, codex_home, FAKE_COMMAND="python3 other.py")
    try:
        chat, _ = service.ask(None, "codex", "Where is TS_01?", "")
        events = _finished(chat)
        assert events[-1]["state"] == "failed"
        assert any("guard" in event.get("text", "") for event in events if event["type"] == "error")
        methods = [message.get("method") for message in _sent(log)]
        assert "config/batchWrite" not in methods and "thread/start" not in methods
    finally:
        client.close()


def test_a_command_without_the_guard_stops_the_turn(tmp_path: Path, codex_home: Path) -> None:
    service, client, log = _codex(tmp_path, codex_home, mode="unguarded")
    try:
        chat, _ = service.ask(None, "codex", "Where is TS_01?", "")
        events = _finished(chat)
        assert events[-1]["state"] == "failed"
        assert any(event["type"] == "error" and "guard" in event["text"] for event in events)
        assert "turn/interrupt" in [message.get("method") for message in _sent(log)]
    finally:
        client.close()


def test_what_the_guard_blocks_is_said_in_the_chat(tmp_path: Path, codex_home: Path) -> None:
    service, client, _ = _codex(tmp_path, codex_home, mode="blocked")
    try:
        chat, _ = service.ask(None, "codex", "Run it.", "")
        events = _finished(chat)
        assert any(event["type"] == "note" and "assistant/guard.py" in event["text"]
                   for event in events)
    finally:
        client.close()


def test_codex_asking_to_leave_its_sandbox_is_told_no(tmp_path: Path, codex_home: Path) -> None:
    service, client, log = _codex(tmp_path, codex_home, mode="approval")
    try:
        chat, _ = service.ask(None, "codex", "Which jobs run?", "")
        events = _finished(chat)
        answer = next(message for message in _sent(log) if message.get("id") == 900)
        assert answer == {"id": 900, "result": {"decision": "decline"}}
        assert any(event["type"] == "note" and "squeue --me" in event["text"] for event in events)
    finally:
        client.close()


def test_stop_interrupts_a_codex_turn(tmp_path: Path, codex_home: Path) -> None:
    service, client, log = _codex(tmp_path, codex_home, mode="slow")
    try:
        chat, _ = service.ask(None, "codex", "Tell me everything.", "")
        deadline = time.monotonic() + 10
        while "text" not in _kinds(chat.events) and time.monotonic() < deadline:
            time.sleep(0.05)
        service.stop(chat.id)
        events = _finished(chat)
        assert events[-1]["state"] == "stopped"
        interrupt = next(message for message in _sent(log)
                         if message.get("method") == "turn/interrupt")
        assert interrupt["params"] == {"threadId": "thread-1", "turnId": "turn-1"}
    finally:
        client.close()


def test_codex_status_says_the_plan_and_never_the_email(tmp_path: Path, codex_home: Path) -> None:
    _, client, _ = _codex(tmp_path, codex_home)
    try:
        status = client.status()
        assert status["signed_in"] is True and status["plan"] == "plus"
        assert "example.org" not in json.dumps(status)
    finally:
        client.close()


def test_a_codex_that_cannot_start_says_why(tmp_path: Path) -> None:
    failing = _script(tmp_path, "no_codex.py", "import sys\nsys.stderr.write("
                      "'scripts/assistant: cannot confirm the assistant\\'s Codex sign-in\\n')\n"
                      "sys.exit(1)\n")
    client = Codex(ROOT, launcher=failing, environment=_environment(tmp_path))
    status = client.status()
    assert status["signed_in"] is False and "cannot confirm" in status["detail"]


# ---- what the page shows --------------------------------------------------------------


def test_the_note_names_what_the_page_shows_and_only_what_exists(tmp_path: Path) -> None:
    lane = ROOT / "configs" / "lanes" / "gag-bin8.toml"
    project = ROOT / "outputs" / "hiv"
    common = {"root": ROOT, "lane": lane, "project": project, "series": ["TS_01"],
              "runs": ["mra-1"], "fsc": ["mra-1-halves"], "runs_folder": project / "mra"}
    label, note = view_note("ctf/TS_01", **common)
    assert label == "CTF of TS_01"
    assert "configs/lanes/gag-bin8.toml" in note and "outputs/hiv" in note
    assert "'Defocus per tilt'" in note and "not typed by the person" in note
    assert view_note("series/TS_01", **common)[0] == "tomogram and picks of TS_01"
    assert "outputs/hiv/mra/mra-1" in view_note("mra/mra-1", **common)[1]
    assert view_note("fsc/mra-1-halves", **common)[0] == "FSC mra-1-halves"
    for unknown in ("ctf/TS_99", "series/TS_99", "series/../../etc", "mra/TS_01",
                    "fsc/TS_01", "nonsense", ""):
        label, note = view_note(unknown, **common)
        assert label == "the project" and "on screen" not in note


# ---- the server's routes ----------------------------------------------------------------


class _Quick:
    name = "claude"

    def status(self) -> dict:
        return {"signed_in": True, "detail": "signed in", "plan": "max"}

    def run(self, chat: Chat, prompt: str, store: ChatStore) -> str:
        chat.session = "s"
        for piece in ("one ", "two"):
            chat.emit("text", text=piece)
        return "done"

    def stop(self, chat: Chat) -> None:
        pass


@pytest.fixture
def chat_server(tmp_path: Path):
    service = ChatService(ChatStore(tmp_path / "chats"), {"claude": _Quick()},
                          lambda view: ("label", "[note]"))
    project = ResultsProject(tmp_path / "project", cache_dir=tmp_path / "cache")
    server = ResultsServer(("127.0.0.1", 0), project, "secret-token", chat=service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.port}", f"{server.cookie_name}=secret-token", service
    finally:
        server.shutdown()
        server.server_close()


def _post(url: str, body: object, *, cookie: str | None, origin: str | None = None,
          kind: str = "application/json") -> tuple[int, dict[str, str], bytes]:
    headers = {"Content-Type": kind}
    if cookie:
        headers["Cookie"] = cookie
    if origin:
        headers["Origin"] = origin
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers,
                                     method="POST")
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


def _get(url: str, cookie: str) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers={"Cookie": cookie})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_a_question_is_answered_as_a_stream_of_json_lines(chat_server) -> None:
    base, cookie, _ = chat_server
    question = {"provider": "claude", "text": "Where is TS_01?", "view": "series/TS_01"}
    status, headers, body = _post(f"{base}/api/chat", question, cookie=cookie,
                                  origin=base.replace("127.0.0.1", "127.0.0.1"))
    assert status == 200 and headers["Content-Type"] == "application/x-ndjson"
    events = [json.loads(line) for line in body.decode().splitlines() if line.strip()]
    assert _kinds(events) == ["question", "text", "text", "end"]
    chat_id = headers["X-Chat-Id"]
    status, again = _get(f"{base}/api/chat/{chat_id}/events?after=2", cookie)
    assert [json.loads(line)["n"] for line in again.decode().splitlines() if line.strip()] == [2, 3]
    status, listing = _get(f"{base}/api/chats", cookie)
    assert json.loads(listing)["chats"][0]["id"] == chat_id
    status, providers = _get(f"{base}/api/chat/providers", cookie)
    names = [one["name"] for one in json.loads(providers)["providers"]]
    assert names == ["claude", "codex"]


def test_a_question_needs_the_cookie_json_and_this_page(chat_server) -> None:
    base, cookie, service = chat_server
    question = {"provider": "claude", "text": "Where is TS_01?"}
    assert _post(f"{base}/api/chat", question, cookie=None)[0] == 403
    assert _post(f"{base}/api/chat", question, cookie="tomobear_results_1=wrong")[0] == 403
    assert _post(f"{base}/api/chat", question, cookie=cookie,
                 origin="https://elsewhere.example")[0] == 403
    assert _post(f"{base}/api/chat", question, cookie=cookie, kind="text/plain")[0] == 415
    assert service.store.listing() == []
    assert _post(f"{base}/api/chat", {"provider": "nobody", "text": "x"}, cookie=cookie)[0] == 409
    assert _get(f"{base}/api/chat/20261215-000000-abcdef", cookie)[0] == 404


def test_a_server_without_the_chat_says_so(tmp_path: Path) -> None:
    project = ResultsProject(tmp_path / "project", cache_dir=tmp_path / "cache")
    server = ResultsServer(("127.0.0.1", 0), project, "secret-token")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.port}"
        cookie = f"{server.cookie_name}=secret-token"
        status, body = _get(f"{base}/api/chats", cookie)
        assert status == 404 and b"--no-chat" in body
        assert _post(f"{base}/api/chat", {"provider": "claude", "text": "x"},
                     cookie=cookie)[0] == 404
    finally:
        server.shutdown()
        server.server_close()


class _Broken(_Quick):
    name = "codex"

    def status(self) -> dict:
        raise OSError("codex is not installed")

    def run(self, chat: Chat, prompt: str, store: ChatStore) -> str:
        raise ChatError("Codex's app-server ended: not signed in")


def test_one_client_failing_leaves_the_other(tmp_path: Path) -> None:
    service = ChatService(ChatStore(tmp_path / "chats"), {"claude": _Quick(), "codex": _Broken()},
                          lambda view: ("label", "[note]"))
    providers = {one["name"]: one for one in service.providers()}
    assert providers["claude"]["signed_in"] is True
    assert providers["codex"]["signed_in"] is False
    assert "not installed" in providers["codex"]["detail"]
    assert "scripts/assistant --codex --login" in providers["codex"]["sign_in"]
    broken, _ = service.ask(None, "codex", "Where is TS_01?", "")
    assert _finished(broken)[-1]["state"] == "failed"
    working, _ = service.ask(None, "claude", "Where is TS_01?", "")
    assert _text(_finished(working)) == "one two"
