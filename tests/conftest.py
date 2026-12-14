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

import cryoet_pipeline  # noqa: E402

if not Path(cryoet_pipeline.__file__).resolve().is_relative_to(SRC):
    raise RuntimeError(
        f"cryoet_pipeline was imported from {Path(cryoet_pipeline.__file__).parent}, "
        f"not from this clone's {SRC}, before tests/conftest.py ran"
    )
