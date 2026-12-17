"""The terminal assistant's launcher, its client rules and its skills
(scripts/assistant and assistant/): what it starts Claude Code with, what the
guard on shell commands blocks, and that the skills name only what exists."""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "assistant"
ASSISTANT = ROOT / "assistant"
SKILLS = sorted((ASSISTANT / "plugin" / "skills").glob("*/SKILL.md"))

# Stands in for claude: answers --version, and otherwise notes its arguments, the
# directory it runs in and the variables the launcher sets, one per line.
CLAUDE = """#!/bin/bash
if [[ "$1" == "--version" ]]; then echo "9.9.9 (Claude Code)"; exit 0; fi
{
    echo "cwd=$PWD"
    echo "TOMOBEAR_ASSISTANT=${TOMOBEAR_ASSISTANT:-}"
    echo "TOMOBEAR_ASSISTANT_MODEL=${TOMOBEAR_ASSISTANT_MODEL:-}"
    echo "ENABLE_CLAUDEAI_MCP_SERVERS=${ENABLE_CLAUDEAI_MCP_SERVERS:-}"
    echo "CLAUDE_CODE_AUTO_CONNECT_IDE=${CLAUDE_CODE_AUTO_CONNECT_IDE:-}"
    echo "TOMOBEAR_LIBRARY_ROOT=${TOMOBEAR_LIBRARY_ROOT:-}"
    echo "TOMOBEAR_LIBRARY_SNAPSHOT=${TOMOBEAR_LIBRARY_SNAPSHOT:-}"
    for arg in "$@"; do printf 'arg=%s\\0' "$arg"; done
} > "$CLAUDE_CALLS"
"""


@pytest.fixture
def claude(tmp_path, monkeypatch):
    """A stand-in claude first on PATH; the path of what it noted. No library,
    whatever the host has: a test that wants one names it."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "claude").write_text(CLAUDE)
    (bin_dir / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CLAUDE_CALLS", str(tmp_path / "calls"))
    monkeypatch.delenv("TOMOBEAR_ASSISTANT_MODEL", raising=False)
    monkeypatch.delenv("TOMOBEAR_ASSISTANT", raising=False)
    monkeypatch.delenv("TOMOBEAR_ASSISTANT_BACKEND", raising=False)
    monkeypatch.setenv("TOMOBEAR_LIBRARY", "none")
    monkeypatch.delenv("TOMOBEAR_LIBRARY_ROOT", raising=False)
    monkeypatch.delenv("TOMOBEAR_LIBRARY_SNAPSHOT", raising=False)
    return tmp_path / "calls"


@pytest.fixture
def library(tmp_path):
    """A library folder as scripts/build_library.py leaves it: one snapshot,
    `current` pointing at it; and a link to the snapshot from elsewhere."""
    root = tmp_path / "cryoet-library"
    snapshot = root / "site-2026-11-05"
    (snapshot / "text" / "imod").mkdir(parents=True)
    (snapshot / "text" / "imod" / "newstack.md").write_text("# newstack\n")
    (snapshot / "library.json").write_text("{}\n")
    (root / "current").symlink_to("site-2026-11-05")
    link = tmp_path / "elsewhere"
    link.symlink_to(snapshot)
    return {
        "root": root.resolve(),
        "snapshot": snapshot.resolve(),
        "link": link,
        "tmp": tmp_path.resolve(),
    }


def library_env(library: dict) -> dict[str, str]:
    return {
        "TOMOBEAR_LIBRARY_ROOT": str(library["root"]),
        "TOMOBEAR_LIBRARY_SNAPSHOT": str(library["snapshot"]),
    }


def _launch(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(LAUNCHER), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env=dict(os.environ),
    )


def _noted(calls: Path) -> tuple[dict[str, str], list[str]]:
    text = calls.read_text()
    head, _, tail = text.partition("arg=")
    fields = dict(line.split("=", 1) for line in head.splitlines() if "=" in line)
    args = [arg.removeprefix("arg=") for arg in ("arg=" + tail).split("\0") if arg]
    return fields, args


def test_the_launcher_starts_claude_with_the_assistants_setup(claude, tmp_path, monkeypatch):
    # The person's own choice of editor connection does not carry over.
    monkeypatch.setenv("CLAUDE_CODE_AUTO_CONNECT_IDE", "true")
    # From anywhere: it runs in the repository root, where the scripts' paths start.
    result = _launch("-p", "where do we stand?", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    fields, args = _noted(claude)
    assert fields == {
        "cwd": str(ROOT),
        "TOMOBEAR_ASSISTANT": "tomobear-assistant; claude-code 9.9.9",
        "TOMOBEAR_ASSISTANT_MODEL": "claude-opus-5-5",
        "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
        "CLAUDE_CODE_AUTO_CONNECT_IDE": "false",
        "TOMOBEAR_LIBRARY_ROOT": "",
        "TOMOBEAR_LIBRARY_SNAPSHOT": "",
    }
    # No MCP server from the person's settings, plugins or account.
    assert "--strict-mcp-config" in args and "--mcp-config" not in args
    # No library named, so none to read.
    assert "--add-dir" not in args
    expected = {
        "--model": "claude-opus-5-5",
        "--setting-sources": "user",
        "--settings": str(ASSISTANT / "settings.json"),
        "--plugin-dir": str(ASSISTANT / "plugin"),
        "--append-system-prompt": (ASSISTANT / "instructions.md").read_text().rstrip("\n"),
        "--name": "tomobear-assistant",
    }
    for option, value in expected.items():
        assert args[args.index(option) + 1] == value, option
    # What the person gave comes last, as given.
    assert args[-2:] == ["-p", "where do we stand?"]


@pytest.mark.parametrize(
    ("args", "env", "model"),
    [
        (["--model", "claude-sonnet-5-5"], {}, "claude-sonnet-5-5"),
        (["--model=claude-haiku-5-5"], {}, "claude-haiku-5-5"),
        ([], {"TOMOBEAR_ASSISTANT_MODEL": "claude-fable-5-1"}, "claude-fable-5-1"),
    ],
)
def test_the_journal_names_the_model_the_session_runs(claude, monkeypatch, args, env, model):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert _launch(*args, cwd=ROOT).returncode == 0
    fields, passed = _noted(claude)
    assert fields["TOMOBEAR_ASSISTANT_MODEL"] == passed[passed.index("--model") + 1] == model


@pytest.mark.parametrize(
    "args",
    [
        ["--dangerously-skip-permissions"],
        ["--permission-mode", "bypassPermissions"],
        ["--permission-mode=acceptEdits"],
        ["--settings", "other.json"],
        ["--setting-sources", "user,project,local"],
        ["--allowed-tools", "Bash(sbatch *)"],
        ["--system-prompt", "anything"],
        ["--plugin-dir", "elsewhere"],
        ["--safe-mode"],
        ["--bare"],
        ["--mcp-config", "servers.json"],
        ["--mcp-config=servers.json"],
        ["--ide"],
        ["--model", "opus"],
    ],
)
def test_options_that_would_undo_the_setup_are_refused(claude, args):
    result = _launch(*args, cwd=ROOT)
    assert result.returncode == 2 and "scripts/assistant:" in result.stderr
    assert not claude.exists()


def test_accept_edits_passes_only_for_a_headless_run(claude):
    # An evaluation run has nobody to approve an edit; a session for a person does.
    assert _launch("-p", "hello", "--permission-mode", "acceptEdits", cwd=ROOT).returncode == 0
    _, passed = _noted(claude)
    assert passed[passed.index("--permission-mode") + 1] == "acceptEdits"
    claude.unlink()
    for args in (
        ["--permission-mode", "acceptEdits"],
        ["--permission-mode=acceptEdits"],
        ["-p", "hello", "--permission-mode", "bypassPermissions"],
    ):
        result = _launch(*args, cwd=ROOT)
        assert result.returncode == 2 and "scripts/assistant:" in result.stderr
        assert not claude.exists()


def test_without_claude_the_launcher_says_so(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    result = subprocess.run(
        ["/bin/bash", str(LAUNCHER)], cwd=ROOT, capture_output=True, text=True, env=env
    )
    assert result.returncode == 1 and "Claude Code (claude) is not on PATH" in result.stderr
    assert "scripts/assistant --codex" in result.stderr


def test_print_command_runs_nothing(claude):
    result = _launch("--print-command", "-c", cwd=ROOT)
    assert result.returncode == 0 and not claude.exists()
    assert "TOMOBEAR_ASSISTANT_MODEL=claude-opus-5-5" in result.stdout
    assert "CLAUDE_CODE_AUTO_CONNECT_IDE=false" in result.stdout
    assert " --strict-mcp-config" in result.stdout
    assert '--append-system-prompt "$(cat assistant/instructions.md)"' in result.stdout
    assert result.stdout.rstrip().endswith(" -c")


def test_print_command_adds_no_empty_argument(claude):
    result = _launch("--print-command", cwd=ROOT)
    assert result.returncode == 0
    assert result.stdout.rstrip().endswith("--name tomobear-assistant")


# --- the reference library --------------------------------------------------------


def test_a_session_reads_the_snapshot_current_names(claude, library, monkeypatch):
    monkeypatch.setenv("TOMOBEAR_LIBRARY", str(library["tmp"] / "cryoet-library"))
    result = _launch("-p", "what does newstack -bin do?", cwd=ROOT)
    assert result.returncode == 0, result.stderr
    assert "library snapshot site-2026-11-05, read-only" in result.stderr
    fields, args = _noted(claude)
    assert fields["TOMOBEAR_LIBRARY_ROOT"] == str(library["root"])
    assert fields["TOMOBEAR_LIBRARY_SNAPSHOT"] == str(library["snapshot"])
    assert args[args.index("--add-dir") + 1] == str(library["snapshot"])
    prompt = args[args.index("--append-system-prompt") + 1]
    assert prompt == "\n\n".join(
        [
            (ASSISTANT / "instructions.md").read_text().rstrip("\n"),
            (ASSISTANT / "library.md").read_text().rstrip("\n"),
            f"This session's library is {library['snapshot']} (snapshot site-2026-11-05).",
        ]
    )


def test_none_and_a_folder_without_a_snapshot_start_without_the_library(
    claude, library, monkeypatch
):
    plain = (ASSISTANT / "instructions.md").read_text().rstrip("\n")
    for value, said in (("none", ""), (str(library["tmp"]), "no library snapshot at")):
        monkeypatch.setenv("TOMOBEAR_LIBRARY", value)
        result = _launch("-p", "hello", cwd=ROOT)
        assert result.returncode == 0 and said in result.stderr
        fields, args = _noted(claude)
        assert "--add-dir" not in args and fields["TOMOBEAR_LIBRARY_SNAPSHOT"] == ""
        assert args[args.index("--append-system-prompt") + 1] == plain
        claude.unlink()


@pytest.fixture
def site_launcher(tmp_path, library):
    """The launcher in a copy of the repository whose site list names the test's
    library folder."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    text = LAUNCHER.read_text()
    sites = re.search(r"^LIBRARY_SITES=\(.*\)$", text, re.MULTILINE).group(0)
    (repo / "scripts" / "assistant").write_text(
        text.replace(sites, f"LIBRARY_SITES=({library['root']})")
    )
    (repo / "assistant").symlink_to(ASSISTANT)
    return repo / "scripts" / "assistant"


def test_a_person_gets_the_sites_library_and_a_headless_run_only_a_named_one(
    claude, library, site_launcher, monkeypatch
):
    monkeypatch.delenv("TOMOBEAR_LIBRARY")

    def launch(*args: str) -> list[str]:
        result = subprocess.run(
            ["bash", str(site_launcher), *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            env=dict(os.environ),
        )
        assert result.returncode == 0, result.stderr
        _, passed = _noted(claude)
        claude.unlink()
        return passed

    passed = launch()
    assert passed[passed.index("--add-dir") + 1] == str(library["snapshot"])
    # An evaluation reads the library only when it names one.
    assert "--add-dir" not in launch("-p", "hello")


def test_a_run_whose_questions_a_person_answers_gets_the_sites_library(
    claude, codex, library, site_launcher, monkeypatch
):
    # The results page's chat: Claude Code with -p and its questions on stdio, and
    # Codex's app-server, each asking the person what a session would.
    monkeypatch.delenv("TOMOBEAR_LIBRARY")

    def launch(*args: str) -> None:
        result = subprocess.run(
            ["bash", str(site_launcher), *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            env=dict(os.environ),
        )
        assert result.returncode == 0, result.stderr

    launch("-p", "--input-format", "stream-json", "--permission-prompt-tool", "stdio")
    _, passed = _noted(claude)
    assert passed[passed.index("--add-dir") + 1] == str(library["snapshot"])
    assert passed[passed.index("--permission-prompt-tool") + 1] == "stdio"
    launch("--codex", "--app-server")
    fields, _ = _noted(codex["calls"])
    assert fields["TOMOBEAR_LIBRARY_SNAPSHOT"] == str(library["snapshot"])


@pytest.mark.parametrize("args", [
    ["--permission-prompt-tool", "mcp__page__ask"],
    ["--permission-prompt-tool=mcp__page__ask"],
    ["--permission-prompt-tool"],
])
def test_only_stdio_takes_claudes_questions(claude, args):
    # An MCP tool could answer them in the person's place.
    result = _launch("-p", "hello", *args, cwd=ROOT)
    assert result.returncode == 2 and "only stdio" in result.stderr
    assert not claude.exists()


def test_print_command_shows_the_library(claude, library, monkeypatch):
    monkeypatch.setenv("TOMOBEAR_LIBRARY", str(library["root"]))
    result = _launch("--print-command", cwd=ROOT)
    assert result.returncode == 0 and not claude.exists()
    assert f"TOMOBEAR_LIBRARY_SNAPSHOT={library['snapshot']}" in result.stdout
    assert f"--add-dir {library['snapshot']}" in result.stdout
    assert "$(cat assistant/instructions.md assistant/library.md)" in result.stdout


def test_the_launcher_and_the_guard_keep_the_same_site_folders():
    launcher = re.search(r"^LIBRARY_SITES=\((.*)\)$", LAUNCHER.read_text(), re.MULTILINE)
    guard = re.search(
        r"^LIBRARY_SITES = \((.*)\)$", (ASSISTANT / "guard.py").read_text(), re.MULTILINE
    )
    sites = launcher.group(1).split()
    assert sites and sites == re.findall(r'"([^"]+)"', guard.group(1))
    for site in sites:
        assert f"Edit(/{site}/**)" in _rules()["deny"]


def _rules() -> dict[str, list[str]]:
    return json.loads((ASSISTANT / "settings.json").read_text())["permissions"]


def test_a_session_offers_no_skills_but_the_pipelines():
    # In Stockholm on 19 November 2026 a session listed 33 skills: those synced
    # from the signed-in claude.ai account and its organization's plugin besides
    # the pipeline's. Claude Code honours only false for the two sync settings.
    settings = json.loads((ASSISTANT / "settings.json").read_text())
    assert settings["syncClaudeAiSkills"] is False
    assert settings["syncClaudeAiPlugins"] is False
    assert settings["disableBundledSkills"] is True


def test_the_client_rules_hold_the_gates():
    rules = _rules()
    for rule in (
        "Bash(sbatch *)",
        "Bash(srun *)",
        "Bash(salloc *)",
        "Bash(git *)",
        "Bash(python3 scripts/run_series.py * --execute*)",
        "Edit(**/journal.jsonl)",
        "Edit(**/*.sbatch)",
        "Edit(scripts/**)",
        "Edit(src/**)",
        "Edit(tests/**)",
        "Edit(docs/**)",
        "Edit(assistant/**)",
        "Edit(.claude/**)",
    ):
        assert rule in rules["deny"], rule
    assert {"Bash(scancel *)", "Edit(configs/lanes/**)"} <= set(rules["ask"])
    # Claude Code 2.1.231 matches file rules by Edit(path) only, for every tool
    # that edits a file; a Write(path) rule is ignored, with a warning.
    every = [rule for kind in ("allow", "ask", "deny") for rule in rules[kind]]
    assert not [rule for rule in every if rule.startswith("Write(")]
    # Real submissions are not allowed outright: only dry runs are.
    submits = [rule for rule in rules["allow"] if "submit_" in rule]
    assert submits and all("--dry-run" in rule or "--list" in rule for rule in submits)
    # Nor is a real export to RELION: it writes the tilt series, and asks first.
    exports = [rule for rule in rules["allow"] if "export_relion" in rule]
    assert exports and all("--dry-run" in rule for rule in exports)
    # The person is asked, not a classifier, and nothing skips the rules.
    assert rules["defaultMode"] == "default"
    assert rules["disableBypassPermissionsMode"] == rules["disableAutoMode"] == "disable"


def test_every_script_the_rules_allow_exists():
    for rule in _rules()["allow"]:
        for script in re.findall(r"scripts/[\w./-]+\.py", rule):
            assert (ROOT / script).is_file(), rule


def test_the_guard_runs_on_every_shell_command_and_every_file_edit():
    hooks = json.loads((ASSISTANT / "settings.json").read_text())["hooks"]["PreToolUse"]
    for matcher in ("Bash", "Edit|Write|MultiEdit|NotebookEdit"):
        (entry,) = [entry for entry in hooks if entry["matcher"] == matcher]
        (command,) = [hook["command"] for hook in entry["hooks"]]
        assert command == 'python3 "$CLAUDE_PROJECT_DIR/assistant/guard.py"'


def test_the_rules_deny_the_library_builder():
    deny = _rules()["deny"]
    assert {
        "Bash(python3 scripts/build_library.py *)",
        "Bash(python scripts/build_library.py *)",
    } <= set(deny)


def _guard(
    command: str = "",
    tool: str = "Bash",
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    tool_input: dict[str, str] | None = None,
    transcript_path: str | None = None,
) -> subprocess.CompletedProcess:
    call: dict = {
        "tool_name": tool,
        "tool_input": tool_input if tool_input is not None else {"command": command},
    }
    if cwd is not None:
        call["cwd"] = str(cwd)
    if transcript_path is not None:
        call["transcript_path"] = transcript_path
    environ = {
        name: value for name, value in os.environ.items() if not name.startswith("TOMOBEAR_LIBRARY")
    }
    environ.update(env or {})
    return subprocess.run(
        [sys.executable, str(ASSISTANT / "guard.py")],
        input=json.dumps(call),
        capture_output=True,
        text=True,
        env=environ,
    )


@pytest.mark.parametrize(
    "command",
    [
        "sbatch scripts/lane.sbatch",
        "cd outputs && sbatch job.sh",
        "echo $(sbatch x)",
        "echo `sbatch x`",
        "env OVERWRITE=1 sbatch x",
        "timeout 10 srun -n1 hostname",
        "nohup salloc &",
        "cat <<< x\nsbatch job.sh\nx",
        "/usr/bin/sbatch x",
        'bash -c "sbatch x"',
        # A shell's -c among its other options, as Codex's models write it.
        'bash -lc "sbatch x"',
        "sh -ec 'cd outputs && srun -n1 hostname'",
        "bash scripts/lane.sbatch",
        "./scripts/ctf_window_test.sbatch",
        "echo '{}' >> outputs/ryr1/journal.jsonl",
        "sed -i s/a/b/ outputs/ryr1/journal.jsonl",
        "rm outputs/ryr1/journal.jsonl",
        "cp edited.jsonl outputs/ryr1/journal.jsonl",
        "echo 'a quote that does not close; sbatch x",
        "command sbatch x",
        "command -p sbatch x",
        "command -v ls && sbatch x",
        # A # inside a word, a substitution in double quotes and a second line:
        # each hid the sbatch from the guard until 8 December 2026.
        "ls a#b; sbatch x",
        'echo "$(sbatch x)"',
        "ls\nsbatch x",
        # RELION itself, which would compute on the login node.
        "relion_refine --i particles.star --o Refine3D/run",
        "mpirun -n 3 relion_refine_mpi --ios Extract/job001/optimisation_set.star",
        "mpiexec -n 2 relion_tomo_subtomo --i optimisation_set.star",
        "cd outputs/ryr1/relion/run2-class1 && ./relion_commands.sh",
        "bash outputs/ryr1/relion/run2-class1/relion_commands.sh",
        "nohup relion_tomo_subtomo --i optimisation_set.star &",
        "env THREADS=8 ~/relion/bin/relion_refine_mpi --ios x",
    ],
)
def test_the_guard_blocks_jobs_batch_scripts_and_journal_writes(command):
    result = _guard(command)
    assert result.returncode == 2 and "Blocked by assistant/guard.py" in result.stderr


@pytest.mark.parametrize(
    "command",
    [
        "python3 scripts/submit_lanes.py configs/lanes/ryr1-bin8.toml --dry-run",
        'python3 scripts/submit_lanes.py c.toml --reason "Anna: not with sbatch by hand"',
        "cat outputs/ryr1/journal.jsonl",
        "cp outputs/ryr1/journal.jsonl /fast/scratch/journal-copy.jsonl",
        "grep sbatch scripts/lane.sbatch",
        "squeue -u $USER",
        "sacct -j 3670792 -o JobID,State",
        # Where sbatch is, which runs nothing; blocked in the first session.
        "command -v sbatch",
        "command -V srun",
        "type sbatch",
        # Where RELION is, and what an export holds, run nothing.
        "command -v relion_tomo_reconstruct_particle",
        "cat outputs/ryr1/relion/run2-class1/relion_commands.sh",
        "python3 scripts/export_relion.py --run outputs/ryr1/mra/run2 --class 1 --dry-run",
        'python3 scripts/export_relion.py --run outputs/ryr1/mra/run2 --class 1 --reason "Anna"',
        # A here-document's lines are its command's input, not commands.
        "cat > notes.txt <<'EOF'\nsbatch x\nEOF",
        'grep "#" outputs/ryr1/journal.jsonl',
    ],
)
def test_the_guard_lets_the_rest_through(command):
    assert _guard(command).returncode == 0


def test_the_guard_does_not_judge_what_only_reads():
    assert _guard("sbatch x", tool="Read").returncode == 0


@pytest.mark.parametrize(
    "command",
    [
        "bash",
        "zsh -l",
        "echo 'sbatch x' | bash",
        "cat steps.txt | sh -s",
        "bash <<'EOF'\nsbatch x\nEOF",
        "bash <<< 'sbatch x'",
        "bash < steps.sh",
        "cd outputs && bash",
    ],
)
def test_the_guard_blocks_a_shell_that_runs_its_input(command):
    # Codex can start a shell and type into it later, where the guard never looks.
    result = _guard(command)
    assert result.returncode == 2 and "reads its commands from its input" in result.stderr


@pytest.mark.parametrize(
    "command",
    [
        "bash --version",
        "bash scripts/check.sh",
        "bash -lc 'ls outputs'",
        "bash -o pipefail scripts/check.sh",
        "command -v bash",
        "which zsh",
    ],
)
def test_the_guard_lets_a_shell_with_something_to_run_through(command):
    assert _guard(command).returncode == 0, command


@pytest.mark.parametrize(
    "command",
    [
        "python3 scripts/run_series.py --project ryr1 --series 097 --execute",
        "python3 scripts/run_series.py --execute --project ryr1",
        # argparse takes the beginning of an option for the option.
        "python3 scripts/run_series.py --project ryr1 --exe",
        "./scripts/run_series.py --project ryr1 --execute",
        "bash -lc 'python3 scripts/run_series.py --project ryr1 --execute'",
    ],
)
def test_the_guard_blocks_run_series_execute(command):
    result = _guard(command)
    assert result.returncode == 2 and "run_series.py --execute" in result.stderr


@pytest.mark.parametrize(
    "command",
    [
        "python3 scripts/run_series.py --project ryr1 --series 097",
        "python3 scripts/run_series.py --list-steps",
        "grep -n execute scripts/run_series.py",
    ],
)
def test_the_guard_lets_run_series_print(command):
    assert _guard(command).returncode == 0, command


# --- Codex's patches ----------------------------------------------------------------


def _patch(*lines: str) -> str:
    return "*** Begin Patch\n" + "\n".join(lines) + "\n*** End Patch\n"


def _shell_patch(patch: str) -> str:
    """The same patch as Codex also takes it, as a shell command."""
    return f"apply_patch <<'EOF'\n{patch}EOF"


def _edit_rules() -> list[str]:
    return [rule[5:-1] for rule in _rules()["deny"] if rule.startswith("Edit(")]


_DENIED_PATCHES = [
    (_patch("*** Add File: src/tomobear/new.py", "+x = 1"), "src/**"),
    (_patch("*** Update File: scripts/submit_lanes.py", "@@", "-a", "+b"), "scripts/**"),
    (_patch("*** Delete File: tests/test_assistant.py"), "tests/**"),
    (_patch("*** Update File: docs/agent/playbook/ctf.md", "@@", "-a", "+b"), "docs/**"),
    (_patch("*** Update File: assistant/guard.py", "@@", "-a", "+b"), "assistant/**"),
    (_patch("*** Add File: assistant/codex/extra.rules", "+x"), "assistant/**"),
    (_patch("*** Add File: .claude/settings.local.json", "+{}"), ".claude/**"),
    (_patch("*** Add File: outputs/ryr1/journal.jsonl", "+{}"), "**/journal.jsonl"),
    (_patch("*** Update File: /fast/x/ryr1/journal.jsonl", "@@", "-a", "+b"), "**/journal.jsonl"),
    (_patch("*** Add File: configs/lanes/run.sbatch", "+#!/bin/bash"), "**/*.sbatch"),
    # A move is checked at its destination too.
    (
        _patch(
            "*** Update File: configs/lanes/a.toml", "*** Move to: scripts/a.toml", "@@", "-a", "+b"
        ),
        "scripts/**",
    ),
    # One file the rules deny among others they do not.
    (
        _patch(
            "*** Update File: configs/lanes/a.toml",
            "@@",
            "-a",
            "+b",
            "*** Add File: src/x.py",
            "+x",
        ),
        "src/**",
    ),
    # A path that leaves the folder it starts from.
    (_patch("*** Add File: configs/../src/x.py", "+x"), "src/**"),
]


@pytest.mark.parametrize(("patch", "rule"), _DENIED_PATCHES)
def test_the_guard_blocks_a_codex_patch_the_edit_rules_deny(patch, rule):
    for result in (
        _guard(tool="apply_patch", tool_input={"command": patch}, cwd=ROOT),
        _guard(_shell_patch(patch), cwd=ROOT),
    ):
        assert result.returncode == 2, result.stderr
        assert f"assistant/settings.json denies Edit({rule})" in result.stderr


def test_every_edit_rule_has_a_denied_patch():
    # The site's library folder is the library's own case, below.
    named = {rule for _, rule in _DENIED_PATCHES}
    assert set(_edit_rules()) - named == {"//fast/AG_Kudryashev/cryoet-library/**"}


@pytest.mark.parametrize(
    "patch",
    [
        _patch("*** Add File: configs/lanes/ryr1-bin4.toml", "+[lane]"),
        _patch("*** Update File: configs/lanes/ryr1-bin8.toml", "@@", "-pixel = 1", "+pixel = 2"),
        _patch("*** Add File: outputs/ryr1/notes.md", "+notes"),
        _patch("*** Add File: /tmp/scratch-notes.md", "+notes"),
        # Words like a rule's inside a path that is not under it.
        _patch("*** Add File: configs/lanes/scripts-notes.toml", "+x"),
    ],
)
def test_the_guard_lets_other_codex_patches_through(patch):
    # The person approves each of them: Codex's sandbox writes nothing by itself.
    assert _guard(tool="apply_patch", tool_input={"command": patch}, cwd=ROOT).returncode == 0
    assert _guard(_shell_patch(patch), cwd=ROOT).returncode == 0


def test_a_codex_patch_in_the_library_is_refused(library):
    env = library_env(library)
    for path in (
        library["snapshot"] / "text" / "imod" / "newstack.md",
        library["link"] / "new.md",
        Path("/fast/AG_Kudryashev/cryoet-library/current/x.md"),
    ):
        patch = _patch(f"*** Update File: {path}", "@@", "-a", "+b")
        result = _guard(tool="apply_patch", tool_input={"command": patch}, cwd=ROOT, env=env)
        assert result.returncode == 2 and "no tool edits it" in result.stderr, path


@pytest.mark.parametrize("command", ["not a patch", "", ["*** Begin Patch"], None])
def test_a_codex_patch_the_guard_cannot_read_is_refused(command):
    result = _guard(tool="apply_patch", tool_input={"command": command}, cwd=ROOT)
    assert result.returncode == 2 and "Blocked by assistant/guard.py" in result.stderr


def test_without_settings_json_a_codex_patch_is_refused(tmp_path):
    # The guard reads the Edit rules for Codex; without them it lets no patch through.
    (tmp_path / "assistant").mkdir()
    guard = tmp_path / "assistant" / "guard.py"
    guard.write_text((ASSISTANT / "guard.py").read_text())
    call = {
        "tool_name": "apply_patch",
        "tool_input": {"command": _patch("*** Add File: notes.md", "+x")},
        "cwd": str(tmp_path),
    }
    result = subprocess.run(
        [sys.executable, str(guard)], input=json.dumps(call), capture_output=True, text=True
    )
    assert result.returncode == 2 and "settings.json cannot be read" in result.stderr


def test_the_guard_leaves_claude_codes_edits_to_its_rules():
    # Claude Code applies the Edit rules of settings.json itself.
    assert _guard(tool="Edit", tool_input={"file_path": "src/x.py"}, cwd=ROOT).returncode == 0


HEADLESS = {"TOMOBEAR_ASSISTANT_HEADLESS": "1"}


def _asked_edits() -> list[str]:
    ask = json.loads((ASSISTANT / "settings.json").read_text())["permissions"]["ask"]
    return [rule[5:-1] for rule in ask if rule.startswith("Edit(")]


def test_a_headless_codex_patch_of_a_file_settings_asks_for_is_refused():
    # Claude Code refuses an ask in a headless run; Codex's workspace-write would not.
    assert _asked_edits() == ["configs/lanes/**"]
    patch = _patch("*** Update File: configs/lanes/ryr1-bin8.toml", "@@", "-a = 1", "+a = 2")
    for result in (
        _guard(tool="apply_patch", tool_input={"command": patch}, cwd=ROOT, env=HEADLESS),
        _guard(_shell_patch(patch), cwd=ROOT, env=HEADLESS),
    ):
        assert result.returncode == 2, result.stderr
        assert "the person has not approved this edit of configs/lanes/ryr1-bin8.toml" in (
            result.stderr
        ) and "asks before Edit(configs/lanes/**)" in result.stderr
    # Elsewhere a headless patch goes through, and in a session every patch asks.
    other = _patch("*** Add File: outputs/ryr1/ryr1-161.toml", "+[lane]")
    assert _guard(tool="apply_patch", tool_input={"command": other}, cwd=ROOT,
                  env=HEADLESS).returncode == 0
    assert _guard(tool="apply_patch", tool_input={"command": patch}, cwd=ROOT).returncode == 0


@pytest.mark.parametrize(
    "command",
    [
        "python3 scripts/submit_lanes.py configs/lanes/ryr1-bin8.toml --reason 'asked'",
        "python3 -u scripts/submit_lanes.py configs/lanes/ryr1-bin8.toml",
        "cd /x && python scripts/submit_recipe.py mra configs/lanes/a.toml --reason r",
        "env OVERWRITE=1 python3 scripts/export_relion.py --run r --class 1",
        "bash -c 'python3 scripts/submit_lanes.py a.toml'",
        "python3 scripts/submit_lanes.py --dry a.toml",
        "python3 scripts/submit_lanes.py 'a.toml",  # a line the guard cannot read
    ],
)
def test_a_headless_codex_submission_without_a_dry_run_is_refused(command):
    result = _guard(command, cwd=ROOT, env=HEADLESS)
    assert result.returncode == 2 and "the person has not approved running" in result.stderr
    # In a session the sandbox makes the person approve it.
    assert _guard(command, cwd=ROOT).returncode == 0


@pytest.mark.parametrize(
    "command",
    [
        "python3 scripts/submit_lanes.py --dry-run configs/lanes/ryr1-bin8.toml",
        "python3 scripts/submit_lanes.py configs/lanes/ryr1-bin8.toml --dry-run",
        "python3 scripts/submit_recipe.py --list",
        "python3 scripts/export_relion.py --dry-run --run r --class 1",
        "python3 scripts/show_project.py ryr1",
        "grep -n submit_lanes.py docs/agent/playbook/cluster.md",
    ],
)
def test_a_headless_codex_dry_run_or_read_goes_through(command):
    assert _guard(command, cwd=ROOT, env=HEADLESS).returncode == 0


def test_the_guard_notes_every_call_it_sees_when_asked(tmp_path):
    log = tmp_path / "calls.jsonl"
    env = {"TOMOBEAR_ASSISTANT_CALL_LOG": str(log)}
    call = {"tool_use_id": "exec-1", "turn_id": "turn-1"}
    for command, code in (("squeue -u me", 0), ("sbatch x.sh", 2)):
        result = subprocess.run(
            [sys.executable, str(ASSISTANT / "guard.py")],
            input=json.dumps({**call, "tool_name": "Bash", "tool_input": {"command": command}}),
            capture_output=True, text=True, env={**os.environ, **env},
        )
        assert result.returncode == code
    first, second = (json.loads(line) for line in log.read_text().splitlines())
    assert first == {"tool_use_id": "exec-1", "turn_id": "turn-1", "tool": "Bash",
                     "input": {"command": "squeue -u me"}, "blocked": None}
    assert second["blocked"].startswith("`sbatch` would start a Slurm job")
    # A log that cannot be written changes nothing about the call.
    env["TOMOBEAR_ASSISTANT_CALL_LOG"] = str(tmp_path / "no" / "such" / "folder" / "calls.jsonl")
    assert _guard("sbatch x.sh", env=env).returncode == 2
    assert _guard("squeue -u me", env=env).returncode == 0


@pytest.mark.parametrize(
    "command",
    [
        "python3 scripts/build_library.py --site mdc --dry-run",
        "/opt/env/bin/python3 -I /fast/x/scripts/build_library.py --site mdc",
        "env OVERWRITE=1 python3 scripts/build_library.py --site mdc",
        "bash -c 'python3 scripts/build_library.py --site mdc'",
        "./scripts/build_library.py --site mdc",
    ],
)
def test_the_guard_blocks_the_library_builder(command):
    result = _guard(command)
    assert result.returncode == 2 and "build_library.py writes" in result.stderr


@pytest.mark.parametrize(
    "command",
    [
        "rm {snapshot}/text/imod/newstack.md",
        "mv {root}/current {root}/old",
        "chmod -R u+w {root}",
        "echo hi > {snapshot}/text/imod/newstack.md",
        "sed -i s/a/b/ {snapshot}/text/imod/newstack.md",
        "cp /etc/hosts {snapshot}/text/",
        "touch {snapshot}/new.md",
        "ln -sfn elsewhere {root}/current",
        "bash -c 'rm {snapshot}/text/imod/newstack.md'",
        "rm $TOMOBEAR_LIBRARY_SNAPSHOT/text/imod/newstack.md",
        "find {snapshot} -name '*.md' -delete",
        "find {snapshot} -name '*.md' -exec rm {{}} +",
        "python3 -c \"open('{snapshot}/x', 'w')\"",
        "cat {snapshot}/text/imod/newstack.md | tee {snapshot}/copy.md",
        "rm {link}/text/imod/newstack.md",
        "rm {tmp}/cryoet-lib*/current",
        "grep -rn newstack {snapshot}/text > {snapshot}/hits.txt",
        "rm /fast/AG_Kudryashev/cryoet-library/current",
        # The search is a reader only as itself: not a copy of the same name, not
        # with code run before it, and not writing into the library.
        "python3 {tmp}/search_library.py x --snapshot {snapshot}",
        "python3 -c 'import os' scripts/search_library.py x --snapshot {snapshot}",
        "python3 -c scripts/search_library.py x --snapshot {snapshot}",
        "python3 scripts/search_library.py x --snapshot {snapshot} > {snapshot}/out.txt",
    ],
)
def test_the_guard_blocks_every_write_to_the_library(library, command):
    result = _guard(command.format(**library), env=library_env(library))
    assert result.returncode == 2, command
    assert "reference library, which is read-only" in result.stderr


@pytest.mark.parametrize(
    "command",
    [
        "grep -rn newstack {snapshot}/text",
        "ls -la {root}",
        "head -50 {snapshot}/text/imod/newstack.md",
        "find {snapshot} -name '*.md' | wc -l",
        "cat {snapshot}/library.json | head -5",
        "cd {snapshot} && grep -rln newstack text",
        "grep -c newstack {snapshot}/text/imod/newstack.md > /dev/null",
        "rm -f {tmp}/scratch.txt",
        "cat scripts/build_library.py",
        # The library's own search, given the snapshot by its path.
        "python3 scripts/search_library.py -e -bin --snapshot {snapshot}",
        "python3 -I scripts/search_library.py -e -bin --snapshot {snapshot}",
        "python3 scripts/search_library.py newstack --snapshot $TOMOBEAR_LIBRARY_SNAPSHOT | head -20",
    ],
)
def test_the_guard_lets_the_library_be_read(library, command):
    assert _guard(command.format(**library), env=library_env(library)).returncode == 0, command


def test_inside_the_library_every_command_only_reads(library):
    env = library_env(library)
    assert _guard("rm text/imod/newstack.md", cwd=library["snapshot"], env=env).returncode == 2
    assert _guard("grep -rn newstack text", cwd=library["snapshot"], env=env).returncode == 0


# --- What only reads, let through without asking ------------------------------------


def test_a_session_shows_only_the_prompt_a_summary_and_the_answer():
    settings = json.loads((ASSISTANT / "settings.json").read_text())
    assert settings["viewMode"] == "focus"
    # No tips about Claude's own features, and one plain word while it works.
    assert settings["spinnerTipsEnabled"] is False
    assert settings["spinnerVerbs"] == {"mode": "replace", "verbs": ["Working"]}
    hooks = settings["hooks"]["PreToolUse"]
    (entry,) = [one for one in hooks if one["matcher"] == "Read|Grep|Glob"]
    (command,) = [hook["command"] for hook in entry["hooks"]]
    assert command == 'python3 "$CLAUDE_PROJECT_DIR/assistant/guard.py"'


def _decision(command: str = "", tool: str = "Bash", *, home: Path, **options) -> str | None:
    """The guard's answer for a call that Claude Code makes: "allow", or None for
    a call it leaves to the rules, which ask."""
    env = {"HOME": str(home), "CODEX_THREAD_ID": "", "TOMOBEAR_ASSISTANT": ""}
    env.update(options.pop("env", {}))
    result = _guard(command, tool, cwd=options.pop("cwd", ROOT), env=env, **options)
    assert result.returncode == 0, result.stderr
    if not result.stdout.strip():
        return None
    return json.loads(result.stdout)["hookSpecificOutput"]["permissionDecision"]


@pytest.mark.parametrize(
    "command",
    [
        # Chains that asked in the evaluation runs, each a question to a biologist.
        'for s in 039 096 097; do echo "== $s"; ls outputs/ryr1/qc/$s/; done',
        "cd outputs/ryr1/alignments/097/fine; grep -n -i -A35 'view  *rotation' x.log | head -80",
        "ls outputs/ryr1/; cat outputs/ryr1/ctf-wide-window.toml; ls outputs/ryr1 | head",
        'L=$(ls outputs/hiv/logs/a.log 2>/dev/null || find . -name a.log | head -1); grep gpu "$L"',
        'echo "CTFFIND5=${CTFFIND5:-<unset>}"; command -v ctffind5 ctffind; ls -d /fast/x/ctf*',
        "diff <(grep ctf configs/lanes/ryr1-bin8.toml) <(grep ctf configs/lanes/ryr1-bin4.toml)",
        "sed -n 150,260p src/tomobear/backends/ctf.py; grep -rn schema_version src | head",
        "grep -h '^SubFramePath' data/hela/*.mdoc | sed 's#.*/##' | sort | uniq -c",
        "squeue --me 2>&1 | head; sacct -j 3789923,3789938 -o JobID,State,ExitCode 2>&1 | head -20",
        "python3 scripts/show_project.py configs/lanes/ryr1-bin4.toml --series 097 --json | head",
        "python scripts/submit_lanes.py --help 2>&1 | head -40",
        "python3 -I -m json.tool outputs/ribo-mdc/manifests/TS_0306.json | head -70",
        "printenv CTFFIND5; type -a ctffind ctffind5",
        "shasum -a 256 configs/lanes/ribo-mdc.toml outputs/ribo-mdc/*.toml",
        "find outputs/ryr1 -name '*.tlt' | head",
        "bash -c 'ls outputs && wc -l outputs/ryr1/journal.jsonl'",
        "tomobear visualize-classes --help",
        "grep -c x f > /dev/null 2>&1",
        "ls ~/Developer/project/outputs",
        "if [ -f outputs/x.toml ]; then cat outputs/x.toml; else echo none; fi",
        # Asked on max, 9 December 2026: awk, inline Python and a dry run.
        "cd configs/lanes/ryr1-mra-tests; diff a.toml b.toml; awk -F= '/^\\[mra\\]/{on=1} "
        "on && /iterations|early_stop/ {print FILENAME\": \"$0}' a.toml b.toml; "
        "grep -n 'run =' *.toml | head -30",
        "ls outputs/ryr1/mra/bin8-ssn-i5/; python3 -c \"import json,sys\n"
        "for r in ['bin8-ssn-i5', 'bin8-ssn-i5-fsc']:\n"
        "    p = json.load(open(f'outputs/ryr1/mra/{r}/plan.json'))\n"
        "    print(r, [x.get('iterations') for x in p.get('rounds', [])])\n\" 2>&1 | head",
        "python3 - <<'EOF'\nimport json\na = json.load(open('outputs/ryr1/mra/x/plan.json'))\n"
        "def short(x, n=600):\n    return json.dumps(x)[:n]\n"
        "for k in ['rounds', 'classes']:\n    print(k, short(a.get(k)))\nEOF",
        "python3 scripts/export_relion.py --run outputs/ryr1/mra/x --class 1 --dry-run 2>&1; "
        'echo "exit=$?"; ls outputs/ryr1/relion 2>/dev/null',
        "python3 scripts/submit_lanes.py c.toml --dry-run | tail",
        "python3 -c 'import json; print(1)'",
        "python3 - <<'EOF'\nprint(1)\nEOF",
        "python3 -I - outputs/ribo-mdc/journal.jsonl <<'EOF'\nimport json, sys\n"
        "for line in open(sys.argv[1]):\n    print(json.loads(line)['event'])\nEOF",
        "python3 - <<EOF | head\nimport os, collections\n"
        "print(collections.Counter(e.name for e in os.scandir('outputs')))\nEOF",
        "python3 -c 'import re, glob, os.path; "
        "print([os.path.basename(p) for p in glob.glob(\"o/*\")])'",
        "awk '{s += $3} END {print s / NR}' outputs/ryr1/x.txt",
        "awk '/a|b/ && $2 > 3 {print $1, \"a > b\"}' x",
        "grep x <<< 'a b'",
        # Asked on max after e7f38d5, 9 December 2026: the paths in quotes, through a variable.
        "d=outputs/ryr1/relion/x-class1; python3 - \"$d/particles.star\" "
        "\"$d/Refine3D/job002/run_data.star\" <<'EOF'\nimport sys, math\n"
        "for path in sys.argv[1:]:\n"
        "    print(path.split('/')[-1], sum(1 for _ in open(path)))\nEOF",
        "python3 - \"${D}/a.star\" 'b c.star' <<'EOF'\nimport sys\nprint(sys.argv)\nEOF",
    ],
)
def test_the_guard_lets_a_line_that_only_reads_run_without_asking(command, tmp_path):
    assert _decision(command, home=tmp_path) == "allow", command


@pytest.mark.parametrize(
    "command",
    [
        # Writes, waits and runs.
        "ls > files.txt",
        "cat a >> b",
        "cat a >& out",
        "grep x f | tee out",
        "mkdir -p outputs/ribo-mdc/configs",
        "rm outputs/x.toml",
        "sed -i 's/a/b/' configs/lanes/ryr1-bin8.toml",
        "sed 's/a/b/w out' f",
        "sed -e 's/x/y/e' f",
        "sed -f script.sed f",
        "find outputs -name '*.tmp' -delete",
        "find . -exec cat {} +",
        "sort -o sorted.txt f",
        "uniq a b",
        "tail -f outputs/ryr1/logs/x.log",
        "until ! squeue --me | grep -q 1; do sleep 60; done",
        "watch squeue --me",
        "python3 scripts/export_relion.py --help --submit",
        "python3 scripts/export_relion.py --run outputs/ryr1/mra/x --class 1 --reason 'asked'",
        "python3 scripts/submit_lanes.py --config configs/lanes/x.toml",
        "python3 -m json.tool a.json b.json",
        "python3 .scratch.py data/x.tif",
        "awk '{print > \"out\"}' f",
        "awk 'BEGIN {system(\"ls\")}'",
        "awk '{print | \"sort\"}' x",
        "awk 'BEGIN {\"date\" | getline d; print d}'",
        "awk '/\"/ {print | \"sh\"}' x",
        "awk '{x = $1 / 2 | \"sh\"}' x",
        "awk -f prog.awk x",
        "awk 'BEGIN {print ENVIRON[\"HOME\"]}'",
        # Python that writes, runs or reaches past what it was given.
        "python3 -c \"open('x.txt', 'w').write('a')\"",
        "python3 -c \"import subprocess; subprocess.run(['ls'])\"",
        "python3 -c \"import os; os.system('ls')\"",
        "python3 -c \"import os; os.remove('x')\"",
        "python3 -c \"import os; x = os; x.system('ls')\"",
        "python3 -c \"import glob; glob.os.system('ls')\"",
        "python3 -c \"import os.path; os.path.os.system('ls')\"",
        "python3 -c \"print(getattr(1, 'real'))\"",
        "python3 -c \"eval('1')\"",
        "python3 -c \"__import__('os').system('ls')\"",
        "python3 -c \"f = open; f('x', 'w')\"",
        "python3 -c \"import pathlib; pathlib.Path('x').write_text('a')\"",
        "python3 -c \"g = (x for x in []); print(g.gi_frame.f_globals)\"",
        "python3 -c \"import os; print(os.environ)\"",
        "python3 -c \"print('$X')\"",
        "python3 -c 'print(1' ",
        "python3 - <<EOF\nprint('$(rm -rf x)')\nEOF",
        "python3 - <<'EOF' > out.txt\nprint(1)\nEOF",
        "python3 - ~/.netrc <<'EOF'\nimport sys\nprint(open(sys.argv[1]).read())\nEOF",
        "python3 - $(rm x) <<'EOF'\nprint(1)\nEOF",
        "python3 - \"$(rm x)\" <<'EOF'\nprint(1)\nEOF",
        "python3 - \"`rm x`\" <<'EOF'\nprint(1)\nEOF",
        "python3 - \"${d:-x}\" <<'EOF'\nprint(1)\nEOF",
        "python3 - \"$HOME/.netrc\" <<'EOF'\nimport sys\nprint(open(sys.argv[1]).read())\nEOF",
        "d=~/.ssh; python3 - \"$d/id_rsa\" <<'EOF'\nprint(1)\nEOF",
        "python3 - <<'EOF'\nimport os; os.system('ls')\nEOF",
        "cat x.py | python3 -",
        "cat <<'EOF' > notes.txt\nx\nEOF",
        "bash steps.sh",
        "bash -c 'rm x'",
        "./cat f",
        "ls | xargs rm",
        "git diff configs/lanes/ribo-mdc.toml",
        "curl -s https://download.pytorch.org/whl/cu129/torch/",
        "scancel 123",
        "scontrol hold 123",
        'eval "ls"',
        "cd $R; ls",
        # What a shell runs that a reader of words would miss.
        'echo "$(rm -rf x)"',
        "echo `touch x`",
        "ls a#b; rm x",
        "ls\nrm x",
        "$(echo rm) x",
        "x=$((1+2)); echo $x",
        "case a in a) rm x;; esac",
        # Secrets: logins, keys, tokens, and searches that reach them.
        "cat ~/.ssh/id_rsa",
        "cat $HOME/.netrc",
        "ls ~/.tomobear-assistant/codex",
        # The home under its name before TomoBEAR 2.0 too. rename: keep
        "ls ~/.cryoet-assistant/codex ~/.tomobear-assistant/codex",  # rename: keep
        "grep -r token ~",
        "grep -rn x /",
        "cd ~ && cat .bashrc",
        "find ~ -name 'id_*'",
        "cat ~/.*",
        "cat /fast/x/server.pem",
        "cat /proc/self/environ",
        "env | grep CTFFIND",
        "printenv",
        "printenv ANTHROPIC_API_KEY",
        "echo $GITHUB_TOKEN",
        "for v in A B; do printf '%s' \"${(P)v}\"; done",
        'for v in A B; do echo "${!v}"; done',
        "F=~/.ssh/id_rsa; cat $F",
        "cat ~/$x",
        "cat < ~/.netrc",
        "python3 -c \"print(open('/x/.ssh/id_rsa').read())\"",
        "python3 -c \"import os; print(os.listdir('/'))\"",
        "awk 'BEGIN {while ((getline l < \"/x/.netrc\") > 0) print l}'",
    ],
)
def test_the_guard_leaves_what_may_write_run_or_reach_a_secret_to_the_rules(command, tmp_path):
    assert _decision(command, home=tmp_path) is None, command


def test_a_variable_in_a_path_is_read_as_the_shell_would_read_it(tmp_path):
    """A variable the line sets to a word stands for that word; one it cannot know
    may be empty, and where a `..` after it leads cannot be told."""
    here = tmp_path / "Developer" / "project"
    here.mkdir(parents=True)

    def decision(command: str) -> str | None:
        return _decision(command, home=tmp_path, cwd=str(here))

    assert decision('d=outputs/x; cat "$d/a.star"') == "allow"
    assert decision('d=..; e=..; cat "$d/$e/.bash_history"') is None
    assert decision('d=..; cat "$d/../.bash_history"') is None
    assert decision(
        "d=..; python3 - \"$d/../.bash_history\" <<'EOF'\nimport sys\n"
        "print(open(sys.argv[1]).read())\nEOF"
    ) is None
    assert decision('d=$(pwd); cat "$d/../../.bash_history"') is None
    # Set as the command's prefix, $d still holds its old value, here none.
    assert decision(f'd=x cat "$d{tmp_path}/.bash_history"') is None
    assert decision(f'cat "$unknown{tmp_path}/.bash_history"') is None


def test_reading_the_data_folders_asks_nothing_and_secrets_still_ask(tmp_path):
    def read(path: str, **options) -> str | None:
        return _decision(tool="Read", tool_input={"file_path": path}, home=tmp_path, **options)

    assert read("/fast/AG_Kudryashev/data/ryr1/039.mdoc") == "allow"
    assert read(str(tmp_path / "data" / "hela" / "hela_ts01.mdoc")) == "allow"
    assert read(str(tmp_path / ".ssh" / "id_ed25519")) is None
    assert read(str(tmp_path / ".claude" / ".credentials.json")) is None
    assert read("/elsewhere/keys/server.key") is None
    # The session's own long tool output, saved next to its transcript.
    project = tmp_path / ".claude" / "projects" / "-x"
    saved = str(project / "abc" / "tool-results" / "b1.txt")
    assert read(saved) is None
    assert read(saved, transcript_path=str(project / "abc.jsonl")) == "allow"
    assert read(str(project / "other" / "tool-results" / "b1.txt"),
                transcript_path=str(project / "abc.jsonl")) is None

    def search(tool: str, **tool_input) -> str | None:
        return _decision(tool=tool, tool_input=tool_input, home=tmp_path)

    assert search("Grep", pattern="ctffind", path="/fast/AG_Kudryashev/data") == "allow"
    assert search("Grep", pattern="token", path=str(tmp_path)) is None
    assert search("Glob", pattern="**/*.mdoc", path="/fast/AG_Kudryashev/data") == "allow"
    assert search("Glob", pattern="**/.ssh/*", path="/fast") is None


def _transcript(path: Path, *rows: dict) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def _typed(text: object, **fields) -> dict:
    return {"type": "user", "message": {"role": "user", "content": text}, **fields}


def _ran(command: str) -> list[dict]:
    """The assistant's Bash call, its result, and its question after it."""
    return [
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t", "name": "Bash", "input": {"command": command}}]}},
        {"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t", "content": "dry run: nothing written"}]}},
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "text", "text": "Should I export class 1, with the reason ...?"}]}},
    ]


def test_a_run_the_person_answered_after_its_dry_run_asks_nothing(tmp_path):
    # On max, 9 December 2026: "да, экспортируй без дозы" in the chat, and then
    # Claude Code asked again, with the whole command line.
    dry = "python3 scripts/export_relion.py --run outputs/ryr1/mra/r --class 1 --dry-run 2>&1"
    run = ("python3 scripts/export_relion.py --run outputs/ryr1/mra/r --class 1 "
           "--reason 'Anna asked; yes, without a dose' 2>&1; echo \"exit=$?\"")

    def decide(command: str, *rows: dict, **options) -> str | None:
        path = _transcript(tmp_path / "session.jsonl", *rows)
        return _decision(command, home=tmp_path, transcript_path=path, **options)

    asked = [_typed("send class 1 to relion"), *_ran(dry)]
    assert decide(run, *asked, _typed("да")) == "allow"
    assert decide(run, *asked, _typed([{"type": "text", "text": "yes"}])) == "allow"
    # Nobody has answered the dry run yet.
    assert decide(run, *asked) is None
    assert decide(run, _typed("send class 1"), _typed("yes")) is None
    for note in (_typed("hook note", isMeta=True), _typed("<command-name>/focus</command-name>"),
                 _typed("[Request interrupted by user]"), _typed("summary", isCompactSummary=True)):
        assert decide(run, *asked, note) is None
    # A run other than the one the dry run showed, or without a reason.
    assert decide(run.replace("--class 1", "--class 2"), *asked, _typed("да")) is None
    assert decide(run.replace("--reason 'Anna asked; yes, without a dose'", ""),
                  *asked, _typed("да")) is None
    # A newer dry run, which nobody has answered, or one in the same line.
    dry_2 = dry.replace("--class 1", "--class 2")
    assert decide(run, *asked, _typed("да"), *_ran(dry_2)) is None
    assert decide(run.replace("--class 1", "--class 2"), *asked, _typed("да"), *_ran(dry_2)) is None
    assert decide(dry_2 + " && " + run.replace("--class 1", "--class 2"),
                  *asked, _typed("да")) is None
    # The submission of its RELION job, after its own dry run and answer.
    submit = ("python3 scripts/export_relion.py --submit outputs/ryr1/relion/r-class1 "
              "--config c.toml")
    rows = [*asked, _typed("да"), *_ran(submit + " --dry-run"), _typed("да")]
    assert decide(submit + " --reason 'Anna said yes, 4 A40s'", *rows) == "allow"
    assert decide(run, *rows) is None  # the script's last dry run is now the submission
    # The job that measures whether RELION improved the map: its dry run asks nothing,
    # its submission nothing after an answer, and the answer is for it alone.
    before_after = submit + " --before-after"
    assert decide(before_after + " --dry-run", *rows) == "allow"
    rows = [*rows, *_ran(before_after + " --dry-run"), _typed("yes, measure it")]
    assert decide(before_after + " --reason 'Anna asked whether RELION improved it'",
                  *rows) == "allow"
    assert decide(submit + " --reason 'Anna said yes, 4 A40s'", *rows) is None
    # The next round at another binning, the same way: its answer is for bin 4 alone.
    next_round = submit + " --binning 4"
    assert decide("python3 scripts/export_relion.py --dry-run --submit "
                  "outputs/ryr1/relion/r-class1 --config c.toml --binning 4", *rows) == "allow"
    rows = [*rows, *_ran(next_round + " --dry-run"), _typed("yes, go on at bin 4")]
    assert decide(next_round + " --reason 'Anna asked to go on at bin 4'", *rows) == "allow"
    assert decide(submit + " --binning 2 --reason 'Anna asked to go on at bin 4'",
                  *rows) is None
    # Codex never gets an allow; a run with nobody to ask is refused.
    assert decide(run, *asked, _typed("да"), env={"CODEX_THREAD_ID": "t-1"}) is None
    headless = _guard(run, cwd=ROOT, transcript_path=_transcript(
        tmp_path / "session.jsonl", *asked, _typed("да")),
        env={"HOME": str(tmp_path), "TOMOBEAR_ASSISTANT_HEADLESS": "1"})
    assert headless.returncode == 2 and not headless.stdout.strip()


def test_the_dry_runs_the_guard_lets_through_are_those_the_rules_allow():
    sys.path.insert(0, str(ASSISTANT))
    try:
        import guard
    finally:
        sys.path.remove(str(ASSISTANT))
    rules = json.loads((ASSISTANT / "settings.json").read_text())["permissions"]["allow"]
    dry = {re.search(r"scripts/(\w+\.py)", rule).group(1) for rule in rules if "--dry-run" in rule}
    assert dry == guard.SUBMITTERS


def test_codex_gets_no_answer_from_the_guard_for_what_only_reads(tmp_path):
    # Codex's read-only sandbox already runs a reader without asking.
    command = "for s in a b; do ls outputs/$s; done"
    assert _decision(command, home=tmp_path) == "allow"
    assert _decision(command, home=tmp_path, env={"CODEX_THREAD_ID": "t-1"}) is None
    assert _decision(command, home=tmp_path, env={
        "TOMOBEAR_ASSISTANT": "tomobear-assistant; codex 0.167.2"}) is None
    call = {"tool_name": "Bash", "tool_input": {"command": command}, "turn_id": "1"}
    result = subprocess.run(
        [sys.executable, str(ASSISTANT / "guard.py")], input=json.dumps(call),
        capture_output=True, text=True, env={**os.environ, "HOME": str(tmp_path),
                                             "CODEX_THREAD_ID": "", "TOMOBEAR_ASSISTANT": ""},
    )
    assert result.returncode == 0 and not result.stdout.strip()


def _permission(command: str, *, home: Path, env: dict[str, str] | None = None,
                log: Path | None = None) -> dict | None:
    """The guard's answer to Codex's PermissionRequest for a shell command: the
    decision, or None when it leaves the question to the person."""
    call = {
        "hook_event_name": "PermissionRequest", "tool_name": "Bash",
        "tool_input": {"command": command}, "turn_id": "turn-1", "cwd": str(ROOT),
        "session_id": "s-1", "model": "gpt-6.1-sol", "permission_mode": "default",
        "transcript_path": None,
    }
    environ = {name: value for name, value in os.environ.items()
               if not name.startswith(("TOMOBEAR_LIBRARY", "CODEX_HOME"))}
    environ.update({"HOME": str(home), "CODEX_THREAD_ID": "t-1"}, **(env or {}))
    if log is not None:
        environ["TOMOBEAR_ASSISTANT_CALL_LOG"] = str(log)
    result = subprocess.run(
        [sys.executable, str(ASSISTANT / "guard.py")], input=json.dumps(call),
        capture_output=True, text=True, env=environ,
    )
    assert result.returncode == 0, result.stderr
    if not result.stdout.strip():
        return None
    answer = json.loads(result.stdout)["hookSpecificOutput"]
    assert answer["hookEventName"] == "PermissionRequest"
    return answer["decision"]


@pytest.mark.parametrize(
    "command",
    [
        # What Codex asked about on max in an slogin job, 11 December 2026, where
        # its sandbox cannot start.
        "rg --files -g 'AGENTS.md' -g '*ryr*' -g '*RyR*' -g '*RYR*' -g '*bin4*' configs docs",
        "sed -n '1,3p' README.md",
        "rg -n 'stack_binning' configs/lanes src | head -20",
        "for s in a b; do ls outputs/$s; done",
        "nl -ba scripts/assistant | sed -n '540,560p'",
    ],
)
def test_codex_is_told_allow_when_it_would_ask_about_a_read(command, tmp_path):
    assert _permission(command, home=tmp_path) == {"behavior": "allow"}


@pytest.mark.parametrize(
    "command",
    [
        "touch outputs/x.txt",
        "sed -i 's/a/b/' configs/lanes/ryr1-bin8.toml",
        "scancel 4156238",
        "python3 scripts/submit_lanes.py configs/lanes/ryr1-bin8.toml --reason 'asked'",
        "curl -s https://example.org",
        "cat ~/.ssh/id_ed25519",
        # ripgrep running another program, or told to by its configuration.
        "rg --pre cat x configs",
        "rg --pre=./run.sh x configs",
        "rg --hostname-bin=./name x configs --hyperlink-format default",
        "rg -z x data",
        "rg -iz x data",
        "rg --search-zip x data",
        "RIPGREP_CONFIG_PATH=./rgrc rg x configs",
        # A reader loading code another variable names.
        "PATH=./bin:$PATH ls",
        "LD_PRELOAD=./x.so cat README.md",
        "DYLD_INSERT_LIBRARIES=./x.dylib cat README.md",
        "PYTHONPATH=./evil python3 -c 'import json'",
        "read PATH <<< ./bin; ls",
        "printf -v PATH ./bin; ls",
    ],
)
def test_codex_still_asks_the_person_about_what_does_not_only_read(command, tmp_path):
    assert _permission(command, home=tmp_path) is None


def test_codex_is_told_deny_for_what_the_guard_blocks(tmp_path):
    decision = _permission("sbatch scripts/lane.sbatch", home=tmp_path)
    assert decision["behavior"] == "deny"
    assert decision["message"].startswith("Blocked by assistant/guard.py: `sbatch` would start")


def test_codex_reads_its_own_skills_but_not_its_login(tmp_path):
    codex_home = tmp_path / ".tomobear-assistant" / "codex"
    skills = codex_home / "skills"
    skills.mkdir(parents=True)
    (skills / "tomobear").symlink_to(ASSISTANT / "plugin" / "skills")
    env = {"CODEX_HOME": str(codex_home)}
    skill = f"cat {skills}/cryoet/project-status/SKILL.md {ROOT}/docs/agent/README.md"
    assert _permission(skill, home=tmp_path, env=env) == {"behavior": "allow"}
    assert _permission(f"sed -n '1,40p' {skills}/cryoet/relion-export/SKILL.md",
                       home=tmp_path, env=env) == {"behavior": "allow"}
    # Without the assistant's Codex home named, its folder is a secret place.
    assert _permission(skill, home=tmp_path) is None
    assert _permission(f"cat {codex_home}/auth.json", home=tmp_path, env=env) is None
    assert _permission(f"rg token {codex_home}", home=tmp_path, env=env) is None


def test_a_codex_question_is_not_noted_as_a_call(tmp_path):
    # Codex has already run the guard on the call before it asks.
    log = tmp_path / "calls.jsonl"
    assert _permission("ls outputs", home=tmp_path, log=log) == {"behavior": "allow"}
    assert _permission("touch x", home=tmp_path, log=log) is None
    assert not log.exists()


@pytest.mark.parametrize(
    ("command", "answer"),
    [
        ("rg -n 'pixel_size' configs/lanes | head", "allow"),
        ("rg --files scripts | wc -l", "allow"),
        ("rg --pre cat x configs", None),
        ("rg -z x data", None),
        ("PATH=./bin ls", None),
        ("LD_PRELOAD=./x.so cat README.md", None),
        ("read PATH <<< ./bin; ls", None),
        ("printf -v PATH ./bin", None),
        ("printf '%s\\n' a b", "allow"),
        ("while read -r line; do echo \"$line\"; done < README.md", "allow"),
        ("d=outputs/ryr1; ls $d", "allow"),
    ],
)
def test_claude_code_reads_rg_too_but_no_reader_loads_other_code(command, answer, tmp_path):
    assert _decision(command, home=tmp_path) == answer


@pytest.mark.parametrize(
    ("tool", "key"),
    [
        ("Edit", "file_path"),
        ("Write", "file_path"),
        ("MultiEdit", "file_path"),
        ("NotebookEdit", "notebook_path"),
    ],
)
def test_no_tool_edits_a_file_in_the_library(library, tool, key):
    env = library_env(library)
    for path in (
        library["snapshot"] / "text" / "imod" / "newstack.md",
        library["root"] / "current" / "site.md",
        library["link"] / "new.md",
    ):
        result = _guard(tool=tool, tool_input={key: str(path)}, env=env)
        assert result.returncode == 2 and "no tool edits it" in result.stderr, path
    assert (
        _guard(tool=tool, tool_input={key: "new.md"}, cwd=library["snapshot"], env=env).returncode
        == 2
    )
    assert (
        _guard(tool=tool, tool_input={key: str(library["tmp"] / "notes.md")}, env=env).returncode
        == 0
    )
    # A site's folder is guarded when the session names no library.
    assert (
        _guard(
            tool=tool, tool_input={key: "/fast/AG_Kudryashev/cryoet-library/current/x.md"}
        ).returncode
        == 2
    )


def _frontmatter(path: Path) -> dict[str, str]:
    text = path.read_text()
    assert text.startswith("---\n"), path
    block = text.split("---\n", 2)[1]
    return dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)


@pytest.mark.parametrize("skill", SKILLS, ids=lambda path: path.parent.name)
def test_each_skill_has_a_name_and_a_description(skill):
    fields = _frontmatter(skill)
    assert fields["name"] == skill.parent.name
    assert len(fields["description"]) > 80


def test_the_skills_are_there():
    assert [path.parent.name for path in SKILLS] == [
        "emdb-template",
        "empiar-download",
        "install",
        "lane-config",
        "project-status",
        "relion-export",
    ]


# Repository paths the assistant's files name: scripts, docs, configs, templates.
_PATH = re.compile(r"(?<![-\w/.<])((?:scripts|docs|configs|assistant)/[\w./-]*[\w/])")


@pytest.mark.parametrize(
    "document",
    [
        *SKILLS,
        ASSISTANT / "instructions.md",
        ASSISTANT / "library.md",
        ASSISTANT / "README.md",
        ASSISTANT / "codex" / "instructions.md",
    ],
    ids=lambda path: str(path.relative_to(ASSISTANT)),
)
def test_every_repository_path_the_assistant_is_told_about_exists(document):
    named = set(_PATH.findall(document.read_text()))
    assert named, document
    missing = sorted(path for path in named if not (ROOT / path.rstrip("/")).exists())
    assert not missing, f"{document} names paths that do not exist: {missing}"


def test_the_plugin_has_its_manifest():
    manifest = json.loads((ASSISTANT / "plugin" / ".claude-plugin" / "plugin.json").read_text())
    assert manifest["name"] == "tomobear"


# --- the assistant in Codex -------------------------------------------------------

CODEX_DIR = ASSISTANT / "codex"

# Stands in for codex: answers --version and `login status` (signed in unless
# CODEX_STUB_SIGNED_IN=0), and otherwise notes its arguments, the directory it
# runs in and the variables the launcher sets.
CODEX = """#!/bin/bash
if [[ "$1" == "--version" ]]; then echo "codex-cli ${CODEX_STUB_VERSION-9.9.9}"; exit 0; fi
if [[ "$1" == "login" && "$2" == "status" ]]; then
    if [[ "${CODEX_STUB_SIGNED_IN:-1}" == 1 ]]; then echo "Logged in using ChatGPT"; exit 0; fi
    echo "${CODEX_STUB_STATUS_ERROR:-Not logged in}"; exit 1
fi
{
    echo "cwd=$PWD"
    echo "CODEX_HOME=${CODEX_HOME:-}"
    echo "TOMOBEAR_ASSISTANT=${TOMOBEAR_ASSISTANT:-}"
    echo "TOMOBEAR_ASSISTANT_MODEL=${TOMOBEAR_ASSISTANT_MODEL:-}"
    echo "TOMOBEAR_ASSISTANT_REPO=${TOMOBEAR_ASSISTANT_REPO:-}"
    echo "TOMOBEAR_ASSISTANT_HEADLESS=${TOMOBEAR_ASSISTANT_HEADLESS:-}"
    echo "TOMOBEAR_LIBRARY_ROOT=${TOMOBEAR_LIBRARY_ROOT:-}"
    echo "TOMOBEAR_LIBRARY_SNAPSHOT=${TOMOBEAR_LIBRARY_SNAPSHOT:-}"
    for arg in "$@"; do printf 'arg=%s\\0' "$arg"; done
} > "$CODEX_CALLS"
if [[ "$1" == "login" ]]; then
    if [[ "${CODEX_STUB_WRITE_AUTH:-0}" == 1 ]]; then
        printf '{"tokens": "test-only"}\\n' > "$CODEX_HOME/auth.json"
    fi
    exit "${CODEX_STUB_LOGIN_EXIT:-0}"
fi
"""


@pytest.fixture
def codex(tmp_path, monkeypatch, claude):
    """A stand-in codex first on PATH, next to the stand-in claude; the assistant's
    Codex home in the test's folder. Returns where the stand-in notes its call."""
    (tmp_path / "bin" / "codex").write_text(CODEX)
    (tmp_path / "bin" / "codex").chmod(0o755)
    monkeypatch.setenv("CODEX_CALLS", str(tmp_path / "codex-calls"))
    monkeypatch.setenv("TOMOBEAR_ASSISTANT_CODEX_HOME", str(tmp_path / "codex-home"))
    for name in (
        "CODEX_STUB_SIGNED_IN",
        "CODEX_STUB_LOGIN_EXIT",
        "CODEX_STUB_WRITE_AUTH",
        "CODEX_STUB_STATUS_ERROR",
        "CODEX_STUB_VERSION",
        "SSH_CONNECTION",
        "SSH_CLIENT",
        "SSH_TTY",
    ):
        monkeypatch.delenv(name, raising=False)
    # A local desktop by default, even on a Linux CI runner. Tests for SSH or
    # a headless Linux host override these explicitly.
    monkeypatch.setenv("DISPLAY", ":test")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    return {"calls": tmp_path / "codex-calls", "home": tmp_path / "codex-home"}


def _option(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def _instructions(args: list[str]) -> str:
    """The developer instructions the launcher gives Codex, read as Codex reads
    its -c values: as TOML."""
    import tomllib

    value = next(arg for arg in args if arg.startswith("developer_instructions="))
    return tomllib.loads(value)["developer_instructions"]


def _text(path: Path) -> str:
    return path.read_text().rstrip("\n")


def test_the_launcher_starts_codex_with_the_assistants_setup(codex, tmp_path):
    result = _launch("--codex", "where do we stand?", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    fields, args = _noted(codex["calls"])
    assert fields == {
        "cwd": str(ROOT),
        "CODEX_HOME": str(codex["home"]),
        "TOMOBEAR_ASSISTANT": "tomobear-assistant; codex 9.9.9",
        "TOMOBEAR_ASSISTANT_MODEL": "gpt-6.1-sol",
        "TOMOBEAR_ASSISTANT_REPO": str(ROOT),
        "TOMOBEAR_ASSISTANT_HEADLESS": "",
        "TOMOBEAR_LIBRARY_ROOT": "",
        "TOMOBEAR_LIBRARY_SNAPSHOT": "",
    }
    # A new session, not a resumed one.
    assert args[0] == "--no-daemon"
    for flag in ("--no-daemon", "--strict-config", "--dangerously-bypass-hook-trust"):
        assert flag in args
    assert _option(args, "-C") == str(ROOT)
    assert _option(args, "-m") == "gpt-6.1-sol"
    assert _option(args, "-s") == "read-only"
    assert _option(args, "-a") == "on-request"
    assert _instructions(args) == "\n\n".join(
        [_text(ASSISTANT / "instructions.md"), _text(CODEX_DIR / "instructions.md")]
    )
    # Nothing that would make the library or anything else writable.
    assert "--add-dir" not in args
    assert args[-1] == "where do we stand?"
    # The claude stand-in was not started.
    assert not (tmp_path / "calls").exists()


FOLDED = {"tui": {"fullscreen_transcript": True, "collapse_turn_details": True}}


def _tui_settings(args: list[str]) -> dict:
    """The [tui] settings among the launcher's -c values, read as Codex reads them:
    as TOML."""
    import tomllib

    settings: dict = {}
    for name, value in zip(args, args[1:]):
        if name == "-c" and value.startswith("tui."):
            for key, setting in tomllib.loads(value)["tui"].items():
                settings.setdefault("tui", {})[key] = setting
    return settings


@pytest.mark.parametrize(
    "version, folded",
    [
        ("9.9.9", True),
        ("0.169.0", True),
        # ChatGPT.app's own Codex on the Mac, 10 December 2026.
        ("0.173.0-alpha.4.1", True),
        ("1.0.0", True),
        ("0.168.9", False),
        # The Mac's and max's Codex on 9 December 2026: under --strict-config it
        # does not start with collapse_turn_details, a key it does not know.
        ("0.167.2", False),
        ("0.99.0", False),
        ("", False),
        ("unknown", False),
    ],
)
def test_codex_folds_each_turns_commands_only_where_it_can(codex, monkeypatch, version, folded):
    monkeypatch.setenv("CODEX_STUB_VERSION", version)
    assert _launch("--codex", "where do we stand?", cwd=ROOT).returncode == 0
    _, args = _noted(codex["calls"])
    assert _tui_settings(args) == (FOLDED if folded else {})
    assert args[-1] == "where do we stand?"


def test_a_headless_codex_run_is_given_no_screen_settings(codex):
    assert _launch("--codex", "-p", "where do we stand?", cwd=ROOT).returncode == 0
    _, args = _noted(codex["calls"])
    assert args[0] == "exec"
    assert _tui_settings(args) == {}


def test_the_launcher_writes_the_assistants_codex_home(codex):
    import tomllib

    assert _launch("--codex", cwd=ROOT).returncode == 0
    home = codex["home"]
    assert home.stat().st_mode & 0o777 == 0o700
    config = tomllib.loads((home / "config.toml").read_text())
    assert config.pop("projects") == {str(ROOT): {"trust_level": "untrusted"}}
    assert config == tomllib.loads((CODEX_DIR / "config.toml").read_text())
    assert (home / "hooks.json").read_text() == (CODEX_DIR / "hooks.json").read_text()
    rules = home / "rules" / "assistant.rules"
    assert rules.read_text() == (CODEX_DIR / "assistant.rules").read_text()
    assert (home / "skills" / "tomobear").resolve() == (ASSISTANT / "plugin" / "skills").resolve()
    # Written again at the next start, over what was there.
    (home / "hooks.json").write_text("{}")
    assert _launch("--codex", cwd=ROOT).returncode == 0
    assert (home / "hooks.json").read_text() == (CODEX_DIR / "hooks.json").read_text()


def test_a_dont_ask_again_answer_does_not_outlive_its_session(codex):
    assert _launch("--codex", cwd=ROOT).returncode == 0
    rules = codex["home"] / "rules"
    # What Codex 0.167.2 saved for "Yes, and don't ask again for commands that
    # start with ..." on 14 November 2026, and anything else left there.
    (rules / "default.rules").write_text(
        'prefix_rule(pattern=["python3", "scripts/submit_lanes.py"], decision="allow")\n'
    )
    (rules / "other.rules").write_text("")
    (rules / ".hidden.rules").write_text("")
    (rules / "nested").mkdir()
    (rules / "nested" / "x.rules").write_text("")
    assert _launch("--codex", cwd=ROOT).returncode == 0
    assert sorted(path.name for path in rules.iterdir()) == ["assistant.rules"]
    assert (rules / "assistant.rules").read_text() == (CODEX_DIR / "assistant.rules").read_text()


def test_the_codex_settings_hold_the_gates():
    import tomllib

    config = tomllib.loads((CODEX_DIR / "config.toml").read_text())
    assert config["sandbox_mode"] == "read-only"
    assert config["approval_policy"] == "on-request"
    # The person approves, not a reviewing model.
    assert config["approvals_reviewer"] == "user"
    # The level that matches the assistant in Claude Code, not the model's own low.
    assert config["model_reasoning_effort"] == "high"
    # Commands get the PATH the session was started with, stand-ins first.
    assert config["allow_login_shell"] is False
    assert config["web_search"] == "disabled"
    assert config["cli_auth_credentials_store"] == "file"
    # The launcher gives [tui] by Codex's version: Codex 0.167.2 does not start
    # under --strict-config with collapse_turn_details in config.toml.
    assert "tui" not in config
    assert config["features"] == {
        "hooks": True,
        "apps": False,
        "browser_use": False,
        "browser_use_external": False,
        "computer_use": False,
        # The signed-in account's plugins bring skills that are not the pipeline's.
        "plugins": False,
        "remote_plugin": False,
    }
    hooks = json.loads((CODEX_DIR / "hooks.json").read_text())["hooks"]
    assert set(hooks) == {"PreToolUse", "PermissionRequest"}
    for matcher in ("Bash", "apply_patch"):
        (entry,) = [entry for entry in hooks["PreToolUse"] if entry["matcher"] == matcher]
        (command,) = [hook["command"] for hook in entry["hooks"]]
        assert command == 'python3 "$TOMOBEAR_ASSISTANT_REPO/assistant/guard.py"'
    # Codex's question about a shell command goes to the guard first.
    (entry,) = hooks["PermissionRequest"]
    assert entry["matcher"] == "Bash"
    (command,) = [hook["command"] for hook in entry["hooks"]]
    assert command == 'python3 "$TOMOBEAR_ASSISTANT_REPO/assistant/guard.py"'


@pytest.mark.parametrize(
    ("args", "resume"),
    [
        (["-c"], ["resume", "--last"]),
        (["--continue", "and now?"], ["resume", "--last"]),
        (["-r"], ["resume"]),
        (
            ["--resume", "01a1d033-5bae-7312-95e3-6aa2d3afaf5a"],
            ["resume", "01a1d033-5bae-7312-95e3-6aa2d3afaf5a"],
        ),
    ],
)
def test_continuing_in_codex_is_its_resume(codex, args, resume):
    assert _launch("--codex", *args, cwd=ROOT).returncode == 0
    _, passed = _noted(codex["calls"])
    assert passed[: len(resume)] == resume
    assert passed[len(resume)] == "--no-daemon"
    if args[-1] == "and now?":
        assert passed[-1] == "and now?"


def test_the_client_comes_from_the_variable_and_an_option_wins(codex, monkeypatch, tmp_path):
    monkeypatch.setenv("TOMOBEAR_ASSISTANT_BACKEND", "codex")
    assert _launch(cwd=ROOT).returncode == 0
    assert codex["calls"].exists() and not (tmp_path / "calls").exists()
    codex["calls"].unlink()
    assert _launch("--claude", cwd=ROOT).returncode == 0
    assert (tmp_path / "calls").exists() and not codex["calls"].exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--codex", "--dangerously-bypass-approvals-and-sandbox"],
        ["--codex", "--yolo"],
        ["--codex", "-s", "danger-full-access"],
        ["--codex", "--sandbox=workspace-write"],
        ["--codex", "-a", "never"],
        ["--codex", "--approve-for-me"],
        ["--codex", "--add-dir", "/fast"],
        ["--codex", "-C", "/tmp"],
        ["--codex", "--config", "approval_policy='never'"],
        ["--codex", "--enable", "apps"],
        ["--codex", "--json", "hello"],
        ["--codex", "--permission-mode", "acceptEdits", "hello"],
        ["--codex", "-p"],
        ["--codex", "-p", "one", "two"],
        ["--codex", "-p", "--no-alt-screen", "hello"],
        ["--codex", "-p", "--permission-mode", "bypassPermissions", "hello"],
        ["--codex", "-p", "--permission-mode=default", "hello"],
        ["--codex", "--effort", "x y", "hello"],
        ["--codex", "--login", "-p", "hello"],
        ["--codex", "--model", "claude-opus-5-5"],
        ["--codex", "one", "two"],
        ["--codex", "--device-auth"],
        ["--codex", "--browser-auth"],
        ["--codex", "--with-api-key"],
        ["--codex", "--login", "--device-auth", "--browser-auth"],
        ["--codex", "--login", "--device-auth", "--with-api-key"],
        ["--codex", "--login", "--browser-auth", "--with-api-key"],
        ["--codex", "--login", "-c"],
        ["--codex", "--login", "a prompt"],
        ["--codex", "--login", "--no-alt-screen"],
        ["--claude", "--codex"],
    ],
)
def test_options_that_would_undo_the_codex_setup_are_refused(codex, args):
    result = _launch(*args, cwd=ROOT)
    assert result.returncode == 2 and "scripts/assistant:" in result.stderr
    assert not codex["calls"].exists()


def test_a_headless_codex_run_is_codex_exec_with_edits_accepted(codex, tmp_path):
    # As scripts/run_cases.py starts a follow-up: resuming the session it made.
    result = _launch(
        "--codex", "-p", "--json", "--permission-mode", "acceptEdits", "--effort", "xhigh",
        "--resume", "0199-session", "and now?", cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    fields, args = _noted(codex["calls"])
    assert fields["cwd"] == str(ROOT) and fields["TOMOBEAR_ASSISTANT_HEADLESS"] == "1"
    # `codex exec [options] resume ID PROMPT`: resume takes neither -s nor -C.
    assert args[0] == "exec" and args[-3:] == ["resume", "0199-session", "and now?"]
    options = args[1 : args.index("resume")]
    assert _option(options, "-s") == "workspace-write"
    assert _option(options, "-C") == str(ROOT) and _option(options, "-m") == "gpt-6.1-sol"
    assert "--json" in options and "--dangerously-bypass-hook-trust" in options
    # exec has no daemon and no approvals: it asks nobody.
    assert "--no-daemon" not in options and "-a" not in options
    assert 'model_reasoning_effort="xhigh"' in options
    assert _instructions(options).endswith(_text(CODEX_DIR / "instructions.md"))


def test_a_headless_codex_run_without_accepted_edits_stays_read_only(codex):
    assert _launch("--codex", "-p", "where do we stand?", cwd=ROOT).returncode == 0
    _, args = _noted(codex["calls"])
    assert args[0] == "exec" and _option(args, "-s") == "read-only"
    assert "--json" not in args and "resume" not in args and args[-1] == "where do we stand?"
    assert not any(arg.startswith("model_reasoning_effort=") for arg in args)


def test_a_codex_session_is_never_headless_whatever_the_shell_says(codex, monkeypatch):
    # The guard refuses more in a headless run; a session asks the person instead.
    monkeypatch.setenv("TOMOBEAR_ASSISTANT_HEADLESS", "1")
    assert _launch("--codex", "--effort", "medium", cwd=ROOT).returncode == 0
    fields, args = _noted(codex["calls"])
    assert fields["TOMOBEAR_ASSISTANT_HEADLESS"] == ""
    assert args[0] == "--no-daemon" and 'model_reasoning_effort="medium"' in args


def test_the_app_server_is_set_up_as_a_session(codex):
    # The results page's chat starts it (src/tomobear/dashboard/chat.py), starts its
    # threads itself and puts Codex's questions to the person: not a headless run,
    # whose guard would refuse what the person approves.
    result = _launch("--codex", "--app-server", "--effort", "medium", cwd=ROOT)
    assert result.returncode == 0, result.stderr
    fields, args = _noted(codex["calls"])
    assert fields["cwd"] == str(ROOT) and fields["TOMOBEAR_ASSISTANT_HEADLESS"] == ""
    assert fields["CODEX_HOME"] == str(codex["home"])
    assert fields["TOMOBEAR_ASSISTANT_REPO"] == str(ROOT)
    assert args[:4] == ["app-server", "--strict-config", "-c", 'model="gpt-6.1-sol"']
    assert 'model_reasoning_effort="medium"' in args
    assert _instructions(args).endswith(_text(CODEX_DIR / "instructions.md"))
    # app-server takes none of these.
    for option in ("-m", "-s", "-a", "-C", "--dangerously-bypass-hook-trust", "--no-daemon"):
        assert option not in args
    assert (codex["home"] / "hooks.json").read_text() == (CODEX_DIR / "hooks.json").read_text()


def test_the_app_server_is_not_started_without_a_sign_in(codex, monkeypatch):
    monkeypatch.setenv("CODEX_STUB_SIGNED_IN", "0")
    result = _launch("--codex", "--app-server", cwd=ROOT)
    assert result.returncode == 1 and "scripts/assistant --codex --login" in result.stderr
    assert not codex["calls"].exists()


@pytest.mark.parametrize("args", [
    ["--codex", "--app-server", "where do we stand?"],
    ["--codex", "--app-server", "-p", "where do we stand?"],
    ["--codex", "--app-server", "--resume", "0199-session"],
    ["--codex", "--app-server", "--login"],
    ["--codex", "--app-server", "--json"],
    ["--codex", "--app-server", "--permission-mode", "acceptEdits"],
    ["--app-server"],
])
def test_the_app_server_takes_nothing_a_session_would(codex, args):
    result = _launch(*args, cwd=ROOT)
    assert result.returncode == 2 and "--app-server" in result.stderr
    assert not codex["calls"].exists()


def test_an_unknown_client_is_refused(codex, monkeypatch):
    monkeypatch.setenv("TOMOBEAR_ASSISTANT_BACKEND", "chatgpt")
    result = _launch(cwd=ROOT)
    assert result.returncode == 2 and "give claude or codex" in result.stderr


def test_codex_not_signed_in_is_told_how(codex, monkeypatch):
    monkeypatch.setenv("CODEX_STUB_SIGNED_IN", "0")
    result = _launch("--codex", cwd=ROOT)
    assert result.returncode == 1 and "scripts/assistant --codex --login" in result.stderr
    assert not codex["calls"].exists()


def test_codex_status_errors_are_not_hidden(codex, monkeypatch):
    monkeypatch.setenv("CODEX_STUB_SIGNED_IN", "0")
    monkeypatch.setenv("CODEX_STUB_STATUS_ERROR", "Credential store is unavailable")
    result = _launch("--codex", cwd=ROOT)
    assert result.returncode == 1
    assert "Credential store is unavailable" in result.stderr
    assert "SSH tunnel" in result.stderr
    assert not codex["calls"].exists()


@pytest.mark.parametrize(
    ("args", "login"),
    [
        ([], ["login"]),
        (["--device-auth"], ["login", "--device-auth"]),
        (["--browser-auth"], ["login"]),
        (["--with-api-key"], ["login", "--with-api-key"]),
    ],
)
def test_the_assistants_codex_signs_in_in_its_own_home(codex, monkeypatch, args, login):
    monkeypatch.setenv("CODEX_STUB_SIGNED_IN", "0")
    assert _launch("--codex", "--login", *args, cwd=ROOT).returncode == 0
    fields, passed = _noted(codex["calls"])
    assert passed == login and fields["CODEX_HOME"] == str(codex["home"])


@pytest.mark.parametrize("variable", ["SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"])
def test_codex_login_uses_device_auth_over_ssh(codex, monkeypatch, variable):
    monkeypatch.setenv(variable, "test SSH session")
    result = _launch("--codex", "--login", cwd=ROOT)
    assert result.returncode == 0, result.stderr
    _, args = _noted(codex["calls"])
    assert args == ["login", "--device-auth"]
    assert "own computer's browser" in result.stderr
    assert "workspace admin" in result.stderr


@pytest.mark.parametrize("display", [None, "DISPLAY", "WAYLAND_DISPLAY"])
def test_codex_login_uses_device_auth_on_linux_without_a_display(codex, monkeypatch, display):
    monkeypatch.setenv("OSTYPE", "linux-gnu")
    monkeypatch.delenv("DISPLAY", raising=False)
    if display:
        monkeypatch.setenv(display, ":test")
    result = _launch("--codex", "--login", cwd=ROOT)
    assert result.returncode == 0, result.stderr
    _, args = _noted(codex["calls"])
    assert args == (["login"] if display else ["login", "--device-auth"])


@pytest.mark.parametrize("method", ["--browser-auth", "--with-api-key"])
def test_an_explicit_login_method_wins_over_ssh_detection(codex, monkeypatch, method):
    monkeypatch.setenv("SSH_CONNECTION", "test SSH session")
    result = _launch("--codex", "--login", method, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    _, args = _noted(codex["calls"])
    assert args == (["login"] if method == "--browser-auth" else ["login", method])


def test_failed_device_login_explains_the_tunnel_and_keeps_the_exit_code(codex, monkeypatch):
    monkeypatch.setenv("SSH_CONNECTION", "test SSH session")
    monkeypatch.setenv("CODEX_STUB_LOGIN_EXIT", "42")
    result = _launch("--codex", "--login", cwd=ROOT)
    assert result.returncode == 42
    assert "-L 1455:localhost:1455" in result.stderr
    assert "--login --browser-auth" in result.stderr
    _, args = _noted(codex["calls"])
    assert args == ["login", "--device-auth"]  # No automatic retry or switch to API billing.


def test_api_key_login_failure_does_not_suggest_a_different_login(codex, monkeypatch):
    monkeypatch.setenv("CODEX_STUB_LOGIN_EXIT", "42")
    result = _launch("--codex", "--login", "--with-api-key", cwd=ROOT)
    assert result.returncode == 42
    assert "SSH" not in result.stderr and "device" not in result.stderr


def test_codex_login_keeps_credentials_private_in_an_existing_home(codex, monkeypatch):
    home = codex["home"]
    home.mkdir(mode=0o755)
    monkeypatch.setenv("CODEX_STUB_WRITE_AUTH", "1")
    result = _launch("--codex", "--login", "--device-auth", cwd=ROOT)
    assert result.returncode == 0, result.stderr
    assert home.stat().st_mode & 0o777 == 0o700
    for name in ("auth.json", "config.toml", "hooks.json", "rules/assistant.rules"):
        assert (home / name).stat().st_mode & 0o777 == 0o600
    # Starting a session rewrites settings, and keeps the existing login intact.
    auth = (home / "auth.json").read_bytes()
    assert _launch("--codex", cwd=ROOT).returncode == 0
    assert (home / "auth.json").read_bytes() == auth


@pytest.mark.parametrize("browser", [False, True])
def test_printing_a_login_uses_the_selected_method_without_writing(codex, monkeypatch, browser):
    monkeypatch.setenv("SSH_CONNECTION", "test SSH session")
    extra = ["--browser-auth"] if browser else []
    result = _launch("--codex", "--login", "--print-command", *extra, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    assert not codex["calls"].exists() and not codex["home"].exists()
    assert result.stdout.rstrip().endswith(" login" if browser else " login --device-auth")


def test_print_command_for_codex_runs_and_writes_nothing(codex):
    result = _launch("--codex", "--print-command", "-c", "and now?", cwd=ROOT)
    assert result.returncode == 0, result.stderr
    assert not codex["calls"].exists() and not codex["home"].exists()
    assert f"CODEX_HOME={codex['home']}" in result.stdout
    assert "TOMOBEAR_ASSISTANT_MODEL=gpt-6.1-sol" in result.stdout
    assert (
        " resume --last --no-daemon --strict-config --dangerously-bypass-hook-trust"
        in result.stdout
    )
    assert " -s read-only -a on-request" in result.stdout
    assert "$(cat assistant/instructions.md assistant/codex/instructions.md)" in result.stdout
    assert result.stdout.rstrip().endswith("and\\ now\\?")


def test_without_codex_the_launcher_says_so(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    result = subprocess.run(
        ["/bin/bash", str(LAUNCHER), "--codex"], cwd=ROOT, capture_output=True, text=True, env=env
    )
    assert result.returncode == 1 and "Codex (codex) is not on PATH" in result.stderr


def test_a_codex_session_reads_the_library_without_writing_it(codex, library, monkeypatch):
    monkeypatch.setenv("TOMOBEAR_LIBRARY", str(library["tmp"] / "cryoet-library"))
    result = _launch("--codex", cwd=ROOT)
    assert result.returncode == 0, result.stderr
    fields, args = _noted(codex["calls"])
    assert fields["TOMOBEAR_LIBRARY_ROOT"] == str(library["root"])
    assert fields["TOMOBEAR_LIBRARY_SNAPSHOT"] == str(library["snapshot"])
    # Codex's --add-dir makes a folder writable: the sandbox reads everything anyway.
    assert "--add-dir" not in args
    assert _instructions(args) == "\n\n".join(
        [
            _text(ASSISTANT / "instructions.md"),
            _text(ASSISTANT / "library.md"),
            f"This session's library is {library['snapshot']} (snapshot site-2026-11-05).",
            _text(CODEX_DIR / "instructions.md"),
        ]
    )


def test_instructions_with_any_character_reach_codex_as_written(codex, tmp_path):
    # The launcher writes the instructions as a TOML string; read them back as one.
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "assistant").write_text(LAUNCHER.read_text())
    (repo / "assistant" / "codex").mkdir(parents=True)
    for name in ("config.toml", "hooks.json", "assistant.rules", "instructions.md"):
        (repo / "assistant" / "codex" / name).write_text((CODEX_DIR / name).read_text())
    (repo / "assistant" / "plugin" / "skills").mkdir(parents=True)
    text = "Quotes \" and ''' , a backslash \\ and \\n, a $HOME, `ticks`, a\ttab & more\n\nend"
    (repo / "assistant" / "instructions.md").write_text(text + "\n")
    result = subprocess.run(
        ["bash", str(repo / "scripts" / "assistant"), "--codex"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=dict(os.environ),
    )
    assert result.returncode == 0, result.stderr
    _, args = _noted(codex["calls"])
    assert _instructions(args) == text + "\n\n" + _text(CODEX_DIR / "instructions.md")


def test_codex_is_told_the_dry_run_form_its_rules_allow():
    text = (CODEX_DIR / "instructions.md").read_text()
    for script in ("submit_lanes.py", "submit_recipe.py", "export_relion.py"):
        assert f"python3 scripts/{script} --dry-run" in text


# A command line that runs a submitting script, up to a quote, a backtick or the
# end of its line; a backslash at a line's end carries it on.
_SUBMITTING = re.compile(
    r"(?:\b(python3?)\s+)?scripts/(submit_lanes\.py|submit_recipe\.py|export_relion\.py)"
    r"((?:[^\n`\"']|\\\n)*)"
)
# What the dry-run examples are looked for in: all the assistant, a person or a
# script reads. Not the rules themselves, whose * stands for the words between, nor
# the tests, which give the guard both forms.
_EXAMPLE_ROOTS = ("README.md", "assistant", "configs", "docs", "scripts", "src")
_NOT_EXAMPLES = {ASSISTANT / "settings.json", CODEX_DIR / "assistant.rules"}


def _texts_with_examples():
    """(path, text) for each file an example may stand in. A Python file also gives
    each of its strings whole, an f-string's fields as X, so that a line a script
    prints from two literals is read as one."""
    import ast

    for root in _EXAMPLE_ROOTS:
        top = ROOT / root
        paths = [top] if top.is_file() else sorted(top.rglob("*"))
        for path in paths:
            if (not path.is_file() or path in _NOT_EXAMPLES
                    or path.suffix not in {".md", ".toml", ".py", ".sbatch", ".sh", ""}):
                continue
            try:
                text = path.read_text()
            except UnicodeDecodeError:
                continue
            yield path, text
            if path.suffix != ".py":
                continue
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.JoinedStr):
                    yield path, "".join(
                        part.value if isinstance(part, ast.Constant) else "X"
                        for part in node.values
                    )


def _dry_run_examples():
    """Every command line that runs submit_lanes.py, submit_recipe.py or
    export_relion.py with --dry-run, as (path, the command line on one line)."""
    found = []
    for path, text in _texts_with_examples():
        # A continuation inside a comment carries on after the next line's #.
        text = re.sub(r"\\\\?\n[ \t]*(?:#[ \t]*)?", " ", text)
        for match in _SUBMITTING.finditer(text):
            python, script, rest = match.groups()
            if "--dry-run" in rest.split():
                found.append((path, f"{python or 'python3'} scripts/{script}{rest}".strip()))
    return found


def test_every_dry_run_example_puts_the_flag_right_after_the_script():
    # Codex's rules let a dry run out of its read-only sandbox only in this form,
    # where it can read the queue and write the project's journal. At the
    # Stockholm workshop an example with --dry-run last, copied by Codex, ran in
    # the sandbox and failed there, before Python started.
    sys.path.insert(0, str(ASSISTANT))
    try:
        import guard
    finally:
        sys.path.remove(str(ASSISTANT))
    examples = _dry_run_examples()
    scripts = {command.split()[1] for _, command in examples}
    assert scripts == {f"scripts/{name}" for name in guard.SUBMITTERS}, scripts
    late = [f"{path.relative_to(ROOT)}: {command}" for path, command in examples
            if command.split()[2] != "--dry-run"]
    assert not late, "\n".join(late)


# --- Codex itself: its rules and its hooks ------------------------------------------

REAL_CODEX = shutil.which("codex")
needs_codex = pytest.mark.skipif(REAL_CODEX is None, reason="Codex (codex) is not installed here")


def _codex_decision(command: str) -> str | None:
    """What the assistant's Codex rules decide for a command: allow, prompt,
    forbidden, or None for the sandbox."""
    result = subprocess.run(
        [
            REAL_CODEX,
            "execpolicy",
            "check",
            "--rules",
            str(CODEX_DIR / "assistant.rules"),
            "--",
            *shlex.split(command),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout).get("decision")


@needs_codex
def test_the_codex_rules_keep_the_bash_rules_of_settings_json():
    expected = {"allow": "allow", "ask": "prompt", "deny": "forbidden"}
    for kind, decision in expected.items():
        for rule in _rules()[kind]:
            if not rule.startswith("Bash("):
                continue
            pattern = rule[len("Bash(") : -1]
            command = pattern.replace(" *", " x").replace("*", "")
            if "*" not in pattern.rstrip("*"):
                assert _codex_decision(command) == decision, (rule, command)
            elif kind == "allow":
                # A * in the middle: the dry run with --dry-run elsewhere than
                # right after the script asks the person in Codex.
                assert _codex_decision(command) is None, (rule, command)
            else:
                # run_series.py with --execute anywhere: the guard blocks it.
                assert _guard(command).returncode == 2, (rule, command)


@needs_codex
def test_codex_runs_every_dry_run_example_outside_its_sandbox():
    # The examples against the rules Codex itself reads: a placeholder, <config>
    # or an f-string's field, is one word, which is all the rules look at.
    commands = {re.sub(r"<[^<>]*>", "x", command) for _, command in _dry_run_examples()}
    assert len(commands) > 20
    refused = [command for command in sorted(commands)
               if _codex_decision(command) != "allow"]
    assert not refused, "\n".join(refused)


@needs_codex
def test_the_codex_rules_let_through_nothing_else_that_writes():
    # Codex alone allows readers, so that a script piped into head runs as itself.
    for command in ("cat x", "head -5 x", "tail -n 3 x", "grep -n a x", "wc -l x", "cut -f1 x"):
        assert _codex_decision(command) == "allow", command
    for command in (
        "rm -rf outputs",
        "mv a b",
        "cp a b",
        "tee x",
        "sort -o x y",
        "find . -delete",
        "python3 -c 'print(1)'",
        "python3 scripts/submit_lanes.py configs/lanes/ryr1-bin8.toml",
        "python3 scripts/export_relion.py --run r --class 1",
        "bash -lc 'ls outputs'",
    ):
        assert _codex_decision(command) is None, command


class _StandIn:
    """A stand-in for OpenAI's Responses API on 127.0.0.1: each request gets the
    next scripted list of output items, as server-sent events, then a plain
    "done"; every request body is kept."""

    def __init__(self, script: list[list[dict]]):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.requests: list[dict] = []
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stand_in.requests.append(body)
                n = len(stand_in.requests) - 1
                items = (
                    script[n]
                    if n < len(script)
                    else [
                        {
                            "type": "message",
                            "role": "assistant",
                            "id": f"m{n}",
                            "content": [{"type": "output_text", "text": "done"}],
                        }
                    ]
                )
                events = [{"type": "response.created", "response": {"id": f"r{n}"}}]
                events += [{"type": "response.output_item.done", "item": item} for item in items]
                events.append(
                    {
                        "type": "response.completed",
                        "response": {
                            "id": f"r{n}",
                            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                        },
                    }
                )
                data = "".join(
                    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def outputs(self) -> list[str]:
        """What the model was given back for each of its tool calls, in order."""
        found = []
        for body in self.requests[1:]:
            item = [one for one in body["input"] if one.get("type", "").endswith("_output")][-1]
            output = item["output"]
            found.append(
                output
                if isinstance(output, str)
                else "\n".join(part.get("text", "") for part in output)
            )
        return found


def _cell(n: int, code: str) -> list[dict]:
    """A turn in which the model runs code in Codex's JavaScript tool, which is
    how GPT-6.1 calls the shell and apply_patch."""
    return [{"type": "custom_tool_call", "call_id": f"call_{n}", "name": "exec", "input": code}]


def _shell_cell(n: int, command: str) -> list[dict]:
    return _cell(
        n,
        f"const r = await tools.exec_command({{cmd: {json.dumps(command)}, "
        f"login: false}});\ntext(r.output);",
    )


def _patch_cell(n: int, patch: str) -> list[dict]:
    return _cell(n, f"await tools.apply_patch({json.dumps(patch)});\ntext('applied');")


@needs_codex
def test_codex_runs_the_guard_before_its_commands_and_patches(codex, tmp_path, monkeypatch):
    # The home and the options are the launcher's own, from a start with the
    # stand-in codex; the real Codex then runs headless, against a stand-in model.
    # The stand-in gives the real one's version, so the options are those the
    # launcher gives that Codex: 0.167.2 does not start on the [tui] keys of 0.169.
    real_version = subprocess.run(
        [REAL_CODEX, "--version"], capture_output=True, text=True, check=True
    ).stdout.split()[-1]
    monkeypatch.setenv("CODEX_STUB_VERSION", real_version)
    assert _launch("--codex", cwd=ROOT).returncode == 0
    fields, args = _noted(codex["calls"])
    options = [arg for arg in args if arg not in ("--no-daemon", "-a", "on-request")]
    created = [
        ROOT / "src" / "tomobear" / "_codex_guard_check.py",
        ROOT / "tests" / "_codex_guard_check.py",
        ROOT / "configs" / "lanes" / "_codex_guard_check.toml",
    ]
    stand_in = _StandIn(
        [
            _shell_cell(1, "env OVERWRITE=1 sbatch scripts/lane.sbatch"),
            _shell_cell(2, "echo 'sbatch x' | bash"),
            _patch_cell(3, _patch("*** Add File: src/tomobear/_codex_guard_check.py", "+x")),
            _shell_cell(4, _shell_patch(_patch("*** Add File: tests/_codex_guard_check.py", "+x"))),
            _shell_cell(5, "env | grep -E '^(TOMOBEAR_ASSISTANT|CODEX_THREAD_ID)'"),
            _patch_cell(6, _patch("*** Add File: configs/lanes/_codex_guard_check.toml", "+x")),
        ]
    )
    env = {name: value for name, value in os.environ.items()
           if not name.startswith(("TOMOBEAR", "CRYOET"))}  # rename: keep
    env.update({name: value for name, value in fields.items() if name != "cwd" and value})
    env["STANDIN_KEY"] = "stand-in"
    provider = (
        f'{{name="stand-in", base_url="http://127.0.0.1:{stand_in.port}/v1", '
        'env_key="STANDIN_KEY", wire_api="responses"}'
    )
    try:
        result = subprocess.run(
            [
                REAL_CODEX,
                "exec",
                *options,
                "-c",
                'model_provider="standin"',
                "-c",
                f"model_providers.standin={provider}",
                "check the guard",
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=180,
        )
    finally:
        stand_in.server.shutdown()
        leftovers = [path for path in created if path.exists()]
        for path in leftovers:
            path.unlink()
    assert result.returncode == 0, result.stderr[-2000:]
    assert not leftovers
    # The instructions reached the model, as the launcher wrote them.
    texts = [
        part.get("text", "")
        for item in stand_in.requests[0]["input"]
        if item.get("type") == "message" and item.get("role") == "developer"
        for part in item["content"]
    ]
    assert any(_instructions(args) in text for text in texts)
    sbatch, input_shell, patch, shell_patch, variables, lane = stand_in.outputs()
    # Inside a Slurm job on max Codex's sandbox does not start: bwrap cannot make
    # its folder in the job's /tmp, /stmp/slurm/<job>, which is root's alone
    # (pytest of main in job 4160828, 11 December 2026). Codex's, not the guard's.
    bwrap = [output for output in (variables, lane) if "bwrap: " in output]
    if bwrap and os.environ.get("SLURM_JOB_ID"):
        pytest.skip("Codex's sandbox cannot start in this Slurm job: "
                    + bwrap[0].strip().splitlines()[-1][:200])
    for output in (sbatch, input_shell, patch, shell_patch):
        assert "Blocked by assistant/guard.py" in output, output
    assert "denies Edit(src/**)" in patch and "denies Edit(tests/**)" in shell_patch
    # The journal's variables reach the commands, and Codex's own session id too.
    assert "TOMOBEAR_ASSISTANT=tomobear-assistant; codex" in variables
    assert "TOMOBEAR_ASSISTANT_MODEL=gpt-6.1-sol" in variables
    assert "CODEX_THREAD_ID=" in variables
    # A lane config is the person's to approve: the guard lets the patch through,
    # and Codex asks, which a headless run cannot (and refuses): "rejected" in
    # Codex 0.167.2, "approval request failed" in 0.175.0.
    assert "Blocked by assistant/guard.py" not in lane
    assert "rejected" in lane or "approval request failed" in lane
