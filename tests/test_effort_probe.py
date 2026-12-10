"""scripts/effort_probe.py: what each request carries, and what each line reports."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "effort_probe.py"
# Reasoning characters a stand-in model writes at each effort.
LENGTH = {"low": 40, "max": 4000}


@pytest.fixture
def server():
    """A service on chat/completions and a proxy on /v1/messages, which log each request."""
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append({"path": self.path, "authorization": self.headers.get("authorization"),
                         "body": body})
            if self.path == "/v1/chat/completions":
                effort = body.get("reasoning_effort")
                if effort not in LENGTH:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"error": "unknown reasoning_effort"}')
                    return
                reply = {"choices": [{"message": {"content": "401",
                                                  "reasoning_content": "r" * LENGTH[effort]}}],
                         "usage": {"completion_tokens": LENGTH[effort] // 4 + 1,
                                   "completion_tokens_details":
                                   {"reasoning_tokens": LENGTH[effort] // 4}}}
            else:
                effort = body["output_config"]["effort"]
                reply = {"content": [{"type": "thinking", "thinking": "t" * LENGTH[effort]},
                                     {"type": "text", "text": "401"}],
                         "usage": {"output_tokens": LENGTH[effort] // 4 + 1}}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"127.0.0.1:{httpd.server_port}", seen
    httpd.shutdown()


def probe(*args: str, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True,
                          text=True, env={"PATH": "/usr/bin:/bin", **env}, timeout=60)


def test_direct_then_proxy(server, tmp_path):
    host, seen = server
    direct = probe("direct", f"http://{host}/v1", "deepseek-v4.1-flash-at-hzdr", "low", "max",
                   env={"API_KEY": "service-key"})
    assert direct.returncode == 0, direct.stderr
    rows = json.loads(direct.stdout)
    assert [row["reasoning_chars"] for row in rows] == [40, 4000]
    assert [row["reasoning_tokens"] for row in rows] == [10, 1000]
    assert [request["body"]["reasoning_effort"] for request in seen] == ["low", "max"]
    assert {request["body"]["model"] for request in seen} == {"deepseek-v4.1-flash-at-hzdr"}
    assert {request["authorization"] for request in seen} == {"Bearer service-key"}

    saved = tmp_path / "direct.json"
    saved.write_text(direct.stdout)
    through = probe("proxy", host, "deepseek-v4.1-flash", "max", str(saved),
                    env={"ANTHROPIC_AUTH_TOKEN": "sk-job"})
    assert through.returncode == 0, through.stderr
    asked = seen[-1]
    assert asked["path"] == "/v1/messages"
    # As Claude Code asks: adaptive thinking, the effort in output_config, the job's key.
    assert asked["body"]["thinking"] == {"type": "adaptive"}
    assert asked["body"]["output_config"] == {"effort": "max"}
    assert asked["body"]["model"] == "deepseek-v4.1-flash"
    assert asked["authorization"] == "Bearer sk-job"
    lines = through.stdout.splitlines()
    assert len(lines) == 4
    assert "reasoning_effort low" in lines[1] and "40 characters of reasoning" in lines[1]
    assert "reasoning_effort max" in lines[2] and "4000 characters of reasoning" in lines[2]
    assert "through the proxy" in lines[3] and "4000 characters of reasoning" in lines[3]
    assert "1001 completion tokens" in lines[3]


def test_a_refused_level_stops_with_the_service_reason(server):
    host, _ = server
    result = probe("direct", f"http://{host}/v1", "m", "low", "ultra",
                   env={"API_KEY": "service-key"})
    assert result.returncode != 0
    assert "HTTP 400" in result.stderr and "unknown reasoning_effort" in result.stderr


def test_wrong_arguments_print_the_usage():
    result = probe("direct", "only-one", env={})
    assert result.returncode == 2
    assert "effort_probe.py direct BASE MODEL LOW HIGH" in result.stderr
