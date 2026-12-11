#!/usr/bin/env python3
"""Does the reasoning effort the client asks for reach the model behind a proxy?

Claude Code asks every model, a non-Claude one behind ANTHROPIC_BASE_URL too,
with thinking {"type": "adaptive"} and output_config {"effort": LEVEL}, LEVEL
being --effort's, high when none is given (measured with Claude Code 2.1.339
against a server that logs requests, 10 December 2026). LiteLLM 1.106.5 turns it
into the service's reasoning_effort, lowering max to high unless the model's
model_info declares it (measured 11 December 2026), so open_model_cases.sbatch
asks the same question once straight to the service's chat/completions at a low
effort and once at the batch's, which shows the service takes it, then once
through the job's proxy on /v1/messages, asked as the client asks; the job then
reads the level the proxy sent from the pacer's USAGE_LOG. Each line here gives
the seconds the answer took, the completion tokens (the reasoning's included)
and the characters of the reasoning the answer carried. One answer each: read a
difference of several times, not a small one.

    API_KEY=... effort_probe.py direct BASE MODEL LOW HIGH > direct.json
    ANTHROPIC_AUTH_TOKEN=... effort_probe.py proxy HOST MODEL EFFORT direct.json

BASE is the service's API root (https://.../v1), MODEL its ID; HOST is the
proxy's host:port and MODEL the name the client asks it for. Disposable.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

# One definite answer (401) that takes some working out, so an effort can show.
QUESTION = ("How many integers from 1 to 1000 are divisible by 3 or by 5 but not "
            "by 15? Answer with the number only.")
MAX_TOKENS = 32000
TIMEOUT = 900


def level(effort: str) -> str | int:
    """A level as a service takes it: a word, or a number (vLLM's 1 to 100)."""
    return int(effort) if effort.isdigit() else effort


def post(url: str, body: dict, headers: dict) -> tuple[dict, float]:
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json", **headers})
    start = time.monotonic()
    try:
        reply = json.load(urllib.request.urlopen(request, timeout=TIMEOUT))
    except urllib.error.HTTPError as error:
        sys.exit(f"{url} answered HTTP {error.code}: {error.read().decode(errors='replace')}")
    except (TimeoutError, urllib.error.URLError) as error:
        sys.exit(f"no answer from {url} within {TIMEOUT} s: {error!r}")
    return reply, time.monotonic() - start


def direct(base: str, model: str, effort: str) -> dict:
    reply, seconds = post(
        f"{base.rstrip('/')}/chat/completions",
        {"model": model, "max_tokens": MAX_TOKENS, "reasoning_effort": level(effort),
         "messages": [{"role": "user", "content": QUESTION}]},
        {"authorization": f"Bearer {os.environ['API_KEY']}"})
    message = (reply.get("choices") or [{}])[0].get("message") or {}
    # vLLM's reasoning parsers wrote reasoning_content, newer ones reasoning.
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    usage = reply.get("usage") or {}
    return {"how": f"direct, reasoning_effort {effort}", "seconds": round(seconds, 1),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {})
            .get("reasoning_tokens"),
            "reasoning_chars": len(reasoning),
            "answer": (message.get("content") or "").strip()[:80]}


def proxy(host: str, model: str, effort: str) -> dict:
    token = os.environ.get("ANTHROPIC_AUTH_TOKEN") or "local"
    reply, seconds = post(
        f"http://{host}/v1/messages",
        {"model": model, "max_tokens": MAX_TOKENS, "thinking": {"type": "adaptive"},
         "output_config": {"effort": effort},
         "messages": [{"role": "user", "content": QUESTION}]},
        {"anthropic-version": "2023-06-01", "x-api-key": token,
         "authorization": f"Bearer {token}"})
    blocks = reply.get("content") or []
    return {"how": f"through the proxy, as the client asks at effort {effort}",
            "seconds": round(seconds, 1),
            "completion_tokens": (reply.get("usage") or {}).get("output_tokens"),
            "reasoning_tokens": None,
            "reasoning_chars": sum(len(block.get("thinking") or "") for block in blocks
                                   if block.get("type") == "thinking"),
            "answer": " ".join(block.get("text", "") for block in blocks
                               if block.get("type") == "text").strip()[:80]}


def show(row: dict) -> str:
    reasoning = (f", {row['reasoning_tokens']} of them reasoning"
                 if row.get("reasoning_tokens") is not None else "")
    return (f"  {row['how']}: {row['seconds']} s, {row['completion_tokens']} completion "
            f"tokens{reasoning}, {row['reasoning_chars']} characters of reasoning; "
            f"answer {row['answer']!r}")


def main(argv: list[str]) -> int:
    if len(argv) == 5 and argv[0] == "direct":
        _, base, model, low, high = argv
        rows = [direct(base, model, low), direct(base, model, high)]
        for row in rows:
            print(show(row), file=sys.stderr)
        print(json.dumps(rows, indent=2))
        return 0
    if len(argv) == 5 and argv[0] == "proxy":
        _, host, model, effort, direct_json = argv
        with open(direct_json) as handle:
            rows = json.load(handle)
        rows.append(proxy(host, model, effort))
        print("effort check, one answer each:")
        for row in rows:
            print(show(row))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
