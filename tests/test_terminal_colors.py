"""Colour in the lane scripts' output: only for a person at a terminal, never in a
pipe, a log or what the assistant reads."""

import io
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import show_project  # noqa: E402
import submit_lanes  # noqa: E402
import terminal_colors  # noqa: E402
from test_show_project import _config, _project  # noqa: E402

ESCAPE = re.compile(r"\033\[[0-9;]*m")


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture
def person(monkeypatch):
    """A person's shell: no assistant, no NO_COLOR, a terminal that shows colour."""
    for name in (*terminal_colors.ASSISTANT_MARKERS, "NO_COLOR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")


def test_the_assistant_is_known_as_submit_lanes_knows_it():
    assert terminal_colors.ASSISTANT_MARKERS == submit_lanes.ASSISTANT_MARKERS


def test_colour_only_on_a_terminal(person):
    assert terminal_colors.wanted(Terminal())
    assert terminal_colors.red("refused: x", Terminal()) == "\033[31mrefused: x\033[0m"
    # A pipe, a file, a test's capture.
    assert not terminal_colors.wanted(io.StringIO())
    assert terminal_colors.red("refused: x", io.StringIO()) == "refused: x"


@pytest.mark.parametrize("name, value", [
    ("NO_COLOR", "1"), ("TERM", "dumb"), ("CLAUDECODE", "1"), ("TOMOBEAR_ASSISTANT", "1"),
    ("CODEX_THREAD_ID", "abc"),
])
def test_no_colour_when_asked_or_for_the_assistant(person, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert not terminal_colors.wanted(Terminal())
    assert terminal_colors.green("ok", Terminal()) == "ok"


def test_the_table_is_the_same_text_with_colour_and_lines_up(tmp_path):
    _project(tmp_path)
    summary = show_project.summarize(_config(), tmp_path, series=["A", "B"], slurm=False)
    plain = show_project.render(summary)
    coloured = show_project.render(summary, color=True)
    assert [ESCAPE.sub("", line) for line in coloured] == plain
    row_b = next(line for line in coloured if ESCAPE.sub("", line).startswith("B "))
    assert "\033[31mX139\033[0m" in row_b
    assert "\033[31mF\033[0m" in row_b
    assert "\033[32mok\033[0m" in "\n".join(coloured)
