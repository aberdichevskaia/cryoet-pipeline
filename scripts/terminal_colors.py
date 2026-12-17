"""Colour in what the lane scripts print for a person at a terminal: a refusal or a
failure in red, a warning in yellow, what passed in green.

Only on a terminal. Output into a pipe or a file (a Slurm log, a test's capture, a
`$(...)` that a job script parses) is left as it was, and so is output the terminal
assistant reads, known by the variables submit_lanes.py knows it by: Codex can give a
command a terminal of its own, and escape codes are only noise to a model. NO_COLOR
(https://no-color.org) and TERM=dumb turn colour off too.

Standard library only, like run_series.py, which imports it.
"""

from __future__ import annotations

import os
import sys
from typing import TextIO

RED = "31"
YELLOW = "33"
GREEN = "32"

# The same as submit_lanes.ASSISTANT_MARKERS; tests/test_terminal_colors.py keeps the two
# equal. Kept here as well so that run_series.py and show_project.py need not import
# submit_lanes.py for it.
ASSISTANT_MARKERS = ("TOMOBEAR_ASSISTANT", "AI_AGENT", "CLAUDECODE", "CODEX_THREAD_ID")


def wanted(stream: TextIO | None = None) -> bool:
    """Whether text written to `stream` (standard output when None) may carry colour."""
    stream = sys.stdout if stream is None else stream
    if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        return False
    if any(os.environ.get(name, "").strip() for name in ASSISTANT_MARKERS):
        return False
    isatty = getattr(stream, "isatty", None)
    try:
        return bool(isatty is not None and isatty())
    except ValueError:  # a closed stream
        return False


def paint(text: str, colour: str | None, on: bool = True) -> str:
    """`text` in `colour` when `on`; no colour leaves it as it is."""
    if not on or not colour or not text:
        return text
    return f"\033[{colour}m{text}\033[0m"


def red(text: str, stream: TextIO | None = None) -> str:
    """A refusal or a failure, for `stream` (standard output when None)."""
    return paint(text, RED, wanted(stream))


def yellow(text: str, stream: TextIO | None = None) -> str:
    """A warning, or what was not checked."""
    return paint(text, YELLOW, wanted(stream))


def green(text: str, stream: TextIO | None = None) -> str:
    """What passed: nothing refused, a check passed, a job submitted."""
    return paint(text, GREEN, wanted(stream))
