"""scripts/rename_to_tomobear.py: what it renames, what it keeps, and its two steps."""

from __future__ import annotations

import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rename_to_tomobear as rename  # noqa: E402


def renamed(line: str) -> str:
    return rename.rename_line(line, Counter(), Counter())


@pytest.mark.parametrize(("old", "new"), [
    ("from cryoet_pipeline.cli import app", "from tomobear.cli import app"),
    ("src/cryoet_pipeline/runs.py", "src/tomobear/runs.py"),
    ("cryoet init --frames /data/ryr1 \\", "tomobear init --frames /data/ryr1 \\"),
    ('echo "cryoet      $(command -v cryoet)"', 'echo "tomobear      $(command -v tomobear)"'),
    ("micromamba activate cryoet-pipeline", "micromamba activate tomobear"),
    ('name = "cryoet-pipeline"', 'name = "tomobear"'),
    ('  "name": "cryoet",', '  "name": "tomobear",'),
    ("skills, which Codex lists as `cryoet:lane-config`",
     "skills, which Codex lists as `tomobear:lane-config`"),
    ('ln -sfn "$REPO/assistant/plugin/skills" "$home/skills/cryoet"',
     'ln -sfn "$REPO/assistant/plugin/skills" "$home/skills/tomobear"'),
    ('cd "$CRYOET_WORK/cryoet-pipeline"', 'cd "$TOMOBEAR_WORK/tomobear"'),
    ("library=${CRYOET_LIBRARY-}", "library=${TOMOBEAR_LIBRARY-}"),
    ("The two `CRYOET_` variables", "The two `TOMOBEAR_` variables"),
    ('"a\\nCRYOET_LIBRARY_SNAPSHOT=x"', '"a\\nTOMOBEAR_LIBRARY_SNAPSHOT=x"'),
    ("~/.cryoet-assistant/codex", "~/.tomobear-assistant/codex"),
    ('prefix="cryoet-cases-"', 'prefix="tomobear-cases-"'),
    ("calls = tmp_path / \"cryoet_calls\"", "calls = tmp_path / \"tomobear_calls\""),
    ("git clone https://github.com/aberdichevskaia/cryoet-pipeline.git",
     "git clone https://github.com/peng-lab/TomoBEAR2.git tomobear"),
    ("git clone https://github.com/aberdichevskaia/cryoet-pipeline.git mine",
     "git clone https://github.com/peng-lab/TomoBEAR2.git mine"),
    ("git@github.com:aberdichevskaia/cryoet-pipeline.git",
     "git@github.com:peng-lab/TomoBEAR2.git"),
    # Stockholm: ~/cryoet is the course's folder; the clone inside it is renamed.
    ("cd ~/cryoet/cryoet-pipeline", "cd ~/cryoet/tomobear"),
    ("export CRYOET_WORK=$HOME/cryoet", "export TOMOBEAR_WORK=$HOME/cryoet"),
    ("CLONE=<account>@login2.cryoem.se:cryoet/cryoet-pipeline",
     "CLONE=<account>@login2.cryoem.se:cryoet/tomobear"),
])
def test_renames(old, new):
    assert renamed(old) == new


@pytest.mark.parametrize("line", [
    "source /fast/AG_Kudryashev/software/cryoet-tools.sh",
    'LIBRARY_SITES = ("/fast/AG_Kudryashev/cryoet-library",)',
    'root = tmp_path / "cryoet-library"',
    '"rm {tmp}/cryoet-lib*/current",',
    "reaching the project through a link as cryoet-runs does in Munich",
    "~/Developer/cryoet-pipeline-benchmarking",
    "import cryoet_data_portal",
    "the CZ cryoET Data Portal",
    "# CryoET Pipeline Handoff Digest",
    "source ~/cryoet/session.sh",
    'cryoet = "cryoet_pipeline.cli:app"  # the old name, rename: keep',
])
def test_keeps(line):
    assert renamed(line) == line
    assert not rename.leftovers_of(line)


def test_the_fingerprinted_backend_name_stays():
    line = 'with writing(out, step=STEP_SPLIT, backend="cryoet-pipeline", out=x) as run:'
    kept = Counter()
    assert rename.rename_line(line, Counter(), kept) == line
    assert kept == {"fingerprinted backend name": 1}


@pytest.mark.parametrize("line", [
    r"none = ['^Bash: .*\bcryoet\s+visualize-classes\b']",
    'if not name.startswith("CRYOET")',
])
def test_what_no_rule_decides_is_left_for_a_hand(line):
    assert rename.leftovers_of(renamed(line))


def test_pyproject_gets_the_version_and_keeps_the_old_command():
    text = ('[project]\nname = "cryoet-pipeline"\nversion = "0.1.0"\n\n'
            '[project.scripts]\ncryoet = "cryoet_pipeline.cli:app"\n')
    result = rename.rename_text("pyproject.toml", text)
    assert result.text == (
        '[project]\nname = "tomobear"\nversion = "2.0.0"\n\n[project.scripts]\n'
        'tomobear = "tomobear.cli:app"\n'
        'cryoet = "tomobear.cli:app"  # the command\'s name before TomoBEAR 2.0, rename: keep\n')
    assert not result.leftovers
    # Run again, on the renamed file, it changes nothing and counts nothing.
    again = rename.rename_text("pyproject.toml", result.text)
    assert again.text == result.text and not again.renamed


def test_the_recorded_runs_are_not_read():
    assert rename.skipped("docs/agent/cases/E04/tree/outputs/hiv/artifacts.json")
    assert not rename.skipped("docs/agent/cases/E04/case.toml")
    assert rename.skipped("scripts/rename_to_tomobear.py")
    assert rename.skipped("docs/tomobear_rename.md")


def _git(root: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.org",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.org"}
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                          text=True, env=env).stdout


@pytest.fixture
def clone(tmp_path):
    root = tmp_path / "cryoet-pipeline"
    (root / "src/cryoet_pipeline").mkdir(parents=True)
    (root / "src/cryoet_pipeline/__init__.py").write_text('"""cryoet_pipeline."""\n')
    (root / "docs/agent/cases/E01/tree").mkdir(parents=True)
    (root / "docs/agent/cases/E01/tree/slurm.log").write_text("cryoet estimate-ctf\n")
    (root / "README.md").write_text("Run `cryoet init`, then read $CRYOET_WORK.\n")
    (root / "image.png").write_bytes(b"\x89PNG\0cryoet")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "start")
    return root


def test_the_report_changes_nothing(clone, capsys):
    rename.main(["--root", str(clone)])
    out = capsys.readouterr().out
    assert "1 tracked files under src/cryoet_pipeline -> src/tomobear" in out
    assert "text: 3 replacements in 2 files" in out
    assert _git(clone, "status", "--porcelain") == ""


def test_move_then_text(clone, capsys):
    rename.main(["--root", str(clone), "--apply", "move"])
    assert (clone / "src/tomobear/__init__.py").is_file()
    with pytest.raises(SystemExit, match="uncommitted changes"):
        rename.main(["--root", str(clone), "--apply", "text"])
    _git(clone, "commit", "-q", "-m", "move")
    rename.main(["--root", str(clone), "--apply", "text"])
    assert (clone / "README.md").read_text() == "Run `tomobear init`, then read $TOMOBEAR_WORK.\n"
    assert (clone / "src/tomobear/__init__.py").read_text() == '"""tomobear."""\n'
    assert (clone / "docs/agent/cases/E01/tree/slurm.log").read_text() == "cryoet estimate-ctf\n"
    assert (clone / "image.png").read_bytes() == b"\x89PNG\0cryoet"
    assert "still saying cryoet after the renames, for a hand to decide: 0" in capsys.readouterr().out


def test_text_waits_for_the_move(clone):
    with pytest.raises(SystemExit, match="run --apply move and commit it first"):
        rename.main(["--root", str(clone), "--apply", "text"])
