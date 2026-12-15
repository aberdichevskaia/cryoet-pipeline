"""The tests run this clone's code: the package from its own src, in pytest's
process and in every Python a test starts, which inherits PYTHONPATH.

An environment installed with `pip install -e .` from another clone imports that
clone's src. On max the environment was installed from the working_branch clone,
and pytest run without PYTHONPATH in a clone of main imported working_branch's
package in its own process, while the spawned workers of a search, which take the
parent's sys.path after scripts had put this clone's src on it, ran main's (job
4171523, 14 December 2026).
"""

import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

sys.path.insert(0, str(SRC))
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(SRC), *(part for part in os.environ.get("PYTHONPATH", "").split(os.pathsep) if part)]
)

# Typer draws a command's error in a box as wide as TERMINAL_WIDTH, or 80 columns
# when it is unset and the output is no terminal, as in CliRunner and in a command
# a test starts. A sentence breaks where a line of the box ends, and the box's
# border then stands between its words, so a test looking for a phrase passed or
# failed with the length of the temporary path in the message: select-picks'
# "raw pytom score" failed on max under a 71-character base folder and passed
# under 70, before the rename to TomoBEAR as after it (job 4179503, 15 December
# 2026). This wide, the box keeps each message on one line. Typer reads the
# variable when it is first imported, which no import above does.
os.environ["TERMINAL_WIDTH"] = "1000"

import tomobear  # noqa: E402

if not Path(tomobear.__file__).resolve().is_relative_to(SRC):
    raise RuntimeError(
        f"tomobear was imported from {Path(tomobear.__file__).parent}, "
        f"not from this clone's {SRC}, before tests/conftest.py ran"
    )
