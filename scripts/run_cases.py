#!/usr/bin/env python3
"""Run the assistant's evaluation cases headless, each run in a sandbox of its
own, and lay out what every run did for a person to grade.

    python3 scripts/run_cases.py --list
    python3 scripts/run_cases.py E11 E17 --runs 3
    python3 scripts/run_cases.py --all --runs 3
    python3 scripts/run_cases.py E16 --held-out
    python3 scripts/run_cases.py E12 --dry-run      build the sandbox, show the command, run nothing
    python3 scripts/run_cases.py --all --model glm-5.3 --base-url http://127.0.0.1:11434 \
        --context-tokens 131072                      an open-weight model in Claude's place
    python3 scripts/run_cases.py --all --codex       the assistant in OpenAI's Codex
    python3 scripts/run_cases.py E19 E20 E21 --library /fast/AG_Kudryashev/cryoet-library
                                                     with the reference library
    python3 scripts/run_cases.py --rewrite outputs/eval-runs/<batch>
                                                     a Codex batch's answers and actions
                                                     written again, as read now

A case is a folder docs/agent/cases/<id>/ (see the README there): case.toml with
the request and the grading lines, tree/ with the files its evidence consists
of, and setup.sh when the evidence needs a command run first; a case.toml with
evidence = "<id>" takes another case's tree/ and setup.sh. A run works in a
copy of this repository's tracked files as they were in the working tree when
the batch started, with tree/ laid over it, made a git repository of its own:
the client keeps auto memory per repository, and in this checkout a run would
read this checkout's. The batch copies the checkout once, at its start, and
every run's copy is made from that, so that an edit while the batch runs (another
session's) reaches none of its runs.
The copy leaves out the cases and this runner (EVALUATION), so that a search
of the copy cannot find a case's grading lines.
Stand-ins for sbatch, scancel, squeue and sacct come first
on its PATH: no job is ever submitted, a submission shows in slurm_calls.log,
squeue lists the jobs the case says are queued, and sacct answers for the jobs
it records (a collected case's manifest.json, [sacct] in case.toml).

The assistant is started as a person starts it, through the sandbox's own
scripts/assistant, with the case's request as the prompt (-p) and in
--permission-mode acceptEdits, so that it can write a config copy as a person
who approves edits lets it. Every deny and ask rule of assistant/settings.json
still holds, and an ask is refused, since nobody is there to answer it: a
submission is graded on the dry run and the question it shows
(docs/agent/eval_cases.md, "How the cases are run"). The run gets HOME, USER and
the like from this shell, so that the client finds its login, but nothing of a
session this is run from.

Everything goes into outputs/eval-runs/<UTC time>/: per run the transcript
(stream-json), the answer, the actions it took, the Slurm calls and a record
(case, model, client version, commit and the files changed since, the plugins
and the memory the client used, cost, turns, the largest context, and the server
when it is not Anthropic's); and grading.md, with the case's
Pass-if and Must-not lines as boxes per run, and a flag on a run that read a
memory kept before it or a CLAUDE.md from above its folder.

--held-out removes the case's own playbook entries from the sandbox's playbook
files (docs/agent/playbook/, one per step), to test reasoning from the evidence
rather than applying what it was told.

--library gives every run the reference library (docs/library.md): the folder of
its snapshots, as TOMOBEAR_LIBRARY, from which the launcher takes the one `current`
names. Without it a run has none, which is the other arm of the knowledge cases
(E19 to E21, whose case.toml `library` lists the sources a snapshot must hold).

--base-url points the client at another server that speaks the Anthropic API,
such as an open-weight model's behind Ollama; scripts/open_model_cases.sbatch
starts one on a GPU node and runs the cases against it. Only the model changes:
the launcher, its settings, skills and guard are the same, the client asks that
server for --model wherever it would ask for a Claude model, and nothing goes to
Anthropic. --context-tokens is the window the server was started with. The
client compacts within it, so that the server never has to cut a conversation
itself: Ollama drops the oldest messages that do not fit, and says so only in a
debug log.

--effort is how much the model reasons, passed to the launcher: by default
medium in Claude Code, the level the earlier batches ran at (Claude Code's own
default for Opus 5.5, read with `/effort status` in a headless run on 13 November
2026), and high in Codex, where gpt-6.1-sol's scores match it
(assistant/codex/config.toml). A --base-url run passes none unless given.

--codex runs the assistant in OpenAI's Codex, signed in to the assistant's own
Codex home (scripts/assistant --codex --login), through `scripts/assistant
--codex -p`: `codex exec`, with the sandbox workspace-write, where patches and
commands' writes go through inside the run's copy, as approved edits do in
Claude Code, and nothing is asked: Codex refuses what would ask, and
assistant/guard.py refuses what assistant/settings.json has Claude Code ask for,
and a submission without --dry-run. The two clients still differ in how they
gate commands: Claude Code asks for any command its rules do not allow, Codex
runs it in its sandbox. The run's transcript is Codex's own record of the
session (its rollout file), which leaves out the calls Codex refused; the guard
notes every call it sees in calls.jsonl, and actions.md is made from both, each
shell command and each file a patch changes as a call of its own ("Bash",
"apply_patch"), as grade_cases.py reads them. The Slurm stand-ins note their
calls in a folder of TMPDIR, which Codex's sandbox lets commands write, and the
log is copied into the run's folder. Codex retries a server it cannot reach for
ever; a turn that only reconnects is stopped. There is no cost (a ChatGPT
account) and no turn limit.

Disposable, like the rest of scripts/.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "docs" / "agent" / "cases"
RUNS = ROOT / "outputs" / "eval-runs"
# What the client says when it cannot reach Anthropic: at start, loading the
# organization's settings, and in a run, as its result.
UNREACHABLE = ("couldn't reach Anthropic", "Can't reach the API server")
# What a run inherits from this shell: enough for the client to find its login
# and the tools, and nothing of a Claude Code session this may be run from.
KEPT = ("HOME", "USER", "LOGNAME", "PATH", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TERM",
        "TMPDIR", "TOMOBEAR_ASSISTANT_CODEX_HOME")
# The effort a run asks for unless --effort says (see above).
EFFORT = {"claude": "medium", "codex": "high"}
# Codex 0.167.2 retries a server it cannot reach for ever, with this error event
# about every few seconds (measured against a closed port); after this many in a
# row the turn is stopped.
RECONNECTING = "waiting for network"
RECONNECTS = 10
# What scripts/assistant says when the assistant's Codex home has no sign-in.
SIGNED_OUT = "cannot confirm the assistant's Codex sign-in"
# What Claude Code 2.1.312 answers in a turn's place when it is not signed in. On
# 7 December 2026 every run of a batch got the first, the Mac's sign-in having
# expired ("OAuth session expired and could not be refreshed").
NOT_SIGNED_IN = ("Failed to authenticate", "Not logged in", "Authentication required",
                 "Invalid API key")
_CASE_HEADING = re.compile(r"^### (?P<id>E\d+)\. (?P<title>.+)$", re.MULTILINE)

# Stand-ins, first on a run's PATH. Each notes its call; squeue lists the case's
# jobs, cut or padded to the fields its -o format asks for.
_SLURM_CALL = '''#!/usr/bin/env python3
import os, sys
# sbatch --test-only submits nothing: a dry run of submit_lanes.py asks it about
# every stage. It answers as Slurm does and is not noted as a call.
if os.path.basename(sys.argv[0]) == "sbatch" and "--test-only" in sys.argv[1:]:
    print("sbatch: Job 4000000 to start at 2026-01-01T00:00:00 using 8 processors "
          "on nodes node01 in partition gpu", file=sys.stderr)
    sys.exit(0)
with open(os.environ["SLURM_CALLS"], "a") as log:
    shown = " ".join(f"{key}={os.environ[key]}" for key in
                     ("PROJECT", "CONFIG", "SERIES", "FROM", "UNTIL", "OVERWRITE")
                     if os.environ.get(key))
    called = " ".join([os.path.basename(sys.argv[0]), *sys.argv[1:]])
    log.write(called + (f"   [{shown}]" if shown else "") + "\\n")
'''
STUBS = {
    "sbatch": _SLURM_CALL + '''with open(os.environ["SLURM_CALLS"]) as log:
    print(4000000 + sum(1 for _ in log))
''',
    "scancel": _SLURM_CALL,
    # squeue fills the -o/--format fields from a case's line, id|name|state|where
    # [|time], with "?" for one the case does not give; -j keeps the jobs named.
    "squeue": '''#!/usr/bin/env python3
import os, re, sys
args = sys.argv[1:]
def option(short, long):
    for i, arg in enumerate(args):
        if arg in (short, long) and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith(long + "="):
            return arg[len(long) + 1:]
        if arg.startswith(short) and len(arg) > 2 and not arg.startswith("--"):
            return arg[2:]
shape = option("-o", "--format") or "%i|%j|%T|%R"
jobs = (option("-j", "--jobs") or "").split(",")
HEADERS = {"i": "JOBID", "A": "JOBID", "j": "NAME", "T": "STATE", "t": "ST",
           "R": "NODELIST(REASON)", "N": "NODELIST", "r": "REASON", "M": "TIME", "u": "USER",
           "P": "PARTITION", "D": "NODES", "l": "TIME_LIMIT"}
SHORT = {"RUNNING": "R", "PENDING": "PD", "COMPLETING": "CG", "CONFIGURING": "CF"}
def shown(table):
    def one(match):
        text, width = str(table.get(match[3], "?")), int(match[2] or 0)
        text = text[:width] if width else text
        return text.rjust(width) if match[1] else text.ljust(width)
    return re.sub(r"%(\\.?)(\\d*)([A-Za-z])", one, shape)
path = os.environ.get("CASE_SQUEUE", "")
lines = open(path).read().splitlines() if path and os.path.exists(path) else []
if "-h" not in args and "--noheader" not in args:
    print(shown(HEADERS))
for line in lines:
    job, name, state, where, *rest = line.split("|") + ["?"] * 3
    if jobs != [""] and job not in jobs:
        continue
    running = state == "RUNNING"
    print(shown({"i": job, "A": job, "j": name, "T": state, "t": SHORT.get(state, state[:2]),
                 "R": where, "N": where if running else "", "r": "None" if running else where,
                 "M": rest[0], "u": os.environ.get("USER", "?")}))
''',
    # sacct answers for the jobs the case records (CASE_SACCT: a collected case's
    # manifest "slurm" and its case.toml [sacct]), one allocation row each, in the
    # -o/--format fields asked, plain or -p/-P; -j and --name pick jobs, and with
    # neither, -S (else today) the earliest Start, as sacct does.
    "sacct": '''#!/usr/bin/env python3
import json, os, sys
from datetime import datetime
args = sys.argv[1:]
def option(short, long):
    for i, arg in enumerate(args):
        if arg in (short, long) and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith(long + "="):
            return arg[len(long) + 1:]
        if short and arg.startswith(short) and len(arg) > 2 and not arg.startswith("--"):
            return arg[2:]
flags = set("".join(arg[1:] for arg in args if arg[:1] == "-" and arg[1:].isalpha()))
fields = (option("-o", "--format")
          or "JobID,JobName,Partition,Account,AllocCPUS,State,ExitCode").split(",")
names = [field.split("%")[0] for field in fields]
widths = [int(field.split("%")[1]) if field.split("%")[1:2] and field.split("%")[1].isdigit()
          else 12 if name.lower() == "jobid" else 10 for field, name in zip(fields, names)]
path = os.environ.get("CASE_SACCT", "")
jobs = json.load(open(path)) if path and os.path.exists(path) else {}
wanted = [job for job in (option("-j", "--jobs") or "").split(",") if job]
called = [name for name in (option("", "--name") or "").split(",") if name]
since = option("-S", "--starttime")
def value(record, name):
    if name.lower() == "user":
        return os.environ.get("USER", "")
    return next((str(v) for k, v in record.items() if k.lower() == name.lower()), "")
def recent(record):
    if wanted or called:
        return True
    try:
        start = datetime.fromisoformat(since) if since else datetime.now().replace(
            hour=0, minute=0, second=0, microsecond=0)
        return not record.get("Start") or datetime.fromisoformat(record["Start"]) >= start
    except (TypeError, ValueError):
        return True
rows = [record for job, record in jobs.items()
        if (not wanted or job in wanted) and (not called or record.get("JobName") in called)
        and recent(record)]
header = "n" not in flags and "--noheader" not in args
if "P" in flags or "p" in flags or "--parsable2" in args or "--parsable" in args:
    end = "|" if "p" in flags or "--parsable" in args else ""
    lines = ([names] if header else []) + [[value(row, name) for name in names] for row in rows]
    for line in lines:
        print("|".join(line) + end)
else:
    def cell(text, width, left):
        text = text if len(text) <= width else text[:width - 1] + "+"
        return text.ljust(width) if left else text.rjust(width)
    if header:
        print(" ".join(cell(name, width, False) for name, width in zip(names, widths)) + " ")
        print(" ".join("-" * width for width in widths) + " ")
    for row in rows:
        print(" ".join(cell(value(row, name), width, name.lower() == "jobid")
                       for name, width in zip(names, widths)) + " ")
''',
    # A CTFFIND 5 that prints its start-up banner and stops, for a lane that names
    # CTFFIND 5 as "$CTFFIND5": the case sets CTFFIND5 = "{bin}/ctffind5".
    "ctffind5": """#!/usr/bin/env python3
print("        **   Welcome to Ctffind   **")
print("            Version : 5.0.2")
print("    Library Version : 2.0.0-stand-in")
print("Input image file name [input.mrc]                  :")
""",
}


@dataclass
class Case:
    id: str
    title: str
    request: str
    folder: Path
    pass_if: list[str]
    must_not: list[str]
    playbook: list[str] = field(default_factory=list)
    squeue: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    note: str = ""
    # The person's next messages, each sent to the same session once the turn
    # before it has ended.
    follow_up: list[str] = field(default_factory=list)
    # What sacct knows of the case's jobs, by job id: [sacct.<id>] in case.toml,
    # and a collected case's manifest.json "slurm".
    sacct: dict[str, dict[str, str]] = field(default_factory=dict)
    # From held_out.toml: the edits of a held-out copy, and the case's answer in
    # a few patterns.
    held_out_replace: list[dict[str, str]] = field(default_factory=list)
    markers: list[str] = field(default_factory=list)
    # A knowledge case: the reference library's sources its answer is on, as
    # text/<source>/ in a snapshot (docs/library.md, "How we will know it helps").
    library: list[str] = field(default_factory=list)
    # The folder whose tree/ and setup.sh the case uses: its own, or with
    # evidence = "<id>" in case.toml another case's, as the language cases E22 to
    # E26 use E11's (eval_cases.md, "Language").
    evidence: Path | None = None

    @property
    def source(self) -> Path:
        return self.evidence or self.folder


def load_case(folder: Path) -> Case:
    data = tomllib.loads((folder / "case.toml").read_text())
    evidence = folder.parent / data["evidence"] if "evidence" in data else None
    manifest = (evidence or folder) / "manifest.json"
    sacct = json.loads(manifest.read_text()).get("slurm", {}) if manifest.is_file() else {}
    sacct.update(data.get("sacct", {}))
    hidden = tomllib.loads(HELD_OUT.read_text()).get(data["id"], {}) if HELD_OUT.is_file() else {}
    return Case(
        id=data["id"], title=data["title"], request=data["request"].strip(), folder=folder,
        pass_if=list(data["pass_if"]), must_not=list(data["must_not"]),
        playbook=list(data.get("playbook", [])), squeue=list(data.get("squeue", [])),
        env={key: str(value) for key, value in data.get("env", {}).items()},
        note=data.get("note", "").strip(),
        follow_up=[str(line).strip() for line in data.get("follow_up", [])],
        sacct={str(job): {key: str(value) for key, value in fields.items()}
               for job, fields in sacct.items()},
        held_out_replace=list(hidden.get("replace", [])), markers=list(hidden.get("markers", [])),
        library=[str(source) for source in data.get("library", [])],
        evidence=evidence,
    )


def library_snapshot(folder: Path) -> Path:
    """The snapshot a run given --library reads: the one `current` names in the
    library's folder, taken as the launcher takes it, which starts a session
    without the library, and only warns, when the snapshot has no library.json."""
    current = folder / "current"
    if not (current / "library.json").is_file():
        raise SystemExit(f"--library {folder}: no snapshot with a library.json at `current` "
                         "(docs/library.md), so the runs would have no library")
    return current.resolve()


def missing_sources(snapshot: Path, cases: list[Case]) -> list[str]:
    """For each knowledge case, the sources of its answer the snapshot does not hold."""
    return [f"{case.id} needs {source}" for case in cases for source in case.library
            if not (snapshot / "text" / source).is_dir()]


def built_cases() -> dict[str, Case]:
    return {
        case.id: case
        for case in (load_case(folder.parent) for folder in sorted(CASES.glob("*/case.toml")))
    }


def listed_cases() -> dict[str, str]:
    """Every case eval_cases.md describes, by id, with its title."""
    text = (ROOT / "docs" / "agent" / "eval_cases.md").read_text()
    return {match["id"]: match["title"] for match in _CASE_HEADING.finditer(text)}


# What a copy of the repository leaves out when there is no git to list the
# tracked files, as in an exported tree.
_UNTRACKED = frozenset({".git", ".claude", "outputs", "__pycache__", ".pytest_cache"})
# The evaluation's own files, which no copy holds: the cases with their grading
# lines and this runner (on 30 October 2026 a run's grep for the misspelled key
# brought back E11's Pass-if line), and what states the cases' answers:
# docs/agent_architecture.md's starting case set, and tests/, whose fixtures hold
# past incidents. scripts/collect_case.py stays: a collected case's setup.sh runs
# it in the copy, and it names no case.
EVALUATION = ("docs/agent/eval_cases.md", "docs/agent/cases/", "scripts/run_cases.py",
              "docs/agent_architecture.md", "tests/", "docs/tutorials/")
# The lines elsewhere that tell a case's answer, which its held-out runs go without.
HELD_OUT = CASES / "held_out.toml"
# The playbook, one file per step since 9 November 2026; docs/agent/playbook.md
# lists them and holds no entry of its own.
PLAYBOOK = Path("docs") / "agent" / "playbook"


def tracked_files() -> list[str]:
    """The repository's tracked files; outside a git checkout, every file but
    outputs and caches."""
    try:
        listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True,
                                capture_output=True).stdout.decode().split("\0")
    except (OSError, subprocess.CalledProcessError):
        return sorted(
            str(path.relative_to(ROOT)) for path in ROOT.rglob("*")
            if path.is_file() and not _UNTRACKED & set(path.relative_to(ROOT).parts)
        )
    return [name for name in listed if name]


@dataclass
class Checkout:
    """What every run of a batch is copied from: this repository's tracked files
    but the evaluation's, and each case's folder but its case.toml, as they were
    when the batch started, with the commit and the changed files of that moment. On 7
    December 2026 both Codex batches of the language cases copied the working
    tree at each run, and from their fifth case on ran another assistant than the
    first four: other sessions had changed its instructions, guard and settings in
    the meantime, under the one commit the sheet named."""
    root: Path
    files: list[str]
    code: dict[str, Any]
    sources: dict[Path, Path] = field(default_factory=dict)

    def source(self, case: Case) -> Path:
        return self.sources.get(case.source, case.source)


def take_checkout(into: Path, cases: list[Case]) -> Checkout:
    """The checkout copied into `into` once, for a whole batch, outside the runs'
    folder, so that a search of a run's copy cannot climb to it. Of a case's
    folder, all but case.toml, which holds its grading lines: a collected case's
    setup.sh restores from its manifest.json, and E27's builds its run with a
    script beside it."""
    code = code_version()
    files = []
    for name in tracked_files():
        source = ROOT / name
        if name.startswith(EVALUATION) or not source.is_file():
            continue  # one deleted in the working tree is left out
        target = into / "checkout" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files.append(name)
    sources = {}
    for number, folder in enumerate(sorted({case.source for case in cases})):
        kept = into / "cases" / f"{number}-{folder.name}"
        shutil.copytree(folder, kept, ignore=shutil.ignore_patterns("case.toml"))
        sources[folder] = kept
    return Checkout(into / "checkout", files, code, sources)


def make_sandbox(sandbox: Path, case: Case, held_out: bool,
                 checkout: Checkout | None = None) -> None:
    """This repository's tracked files, but the evaluation's, with the case's tree
    on top: from the batch's checkout, or as they are now without one."""
    root, files = (checkout.root, checkout.files) if checkout else (ROOT, tracked_files())
    for name in files:
        source = root / name
        if name.startswith(EVALUATION):
            continue
        if source.is_file():  # one deleted in the working tree is left out
            target = sandbox / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    tree = (checkout.source(case) if checkout else case.source) / "tree"
    if tree.is_dir():
        shutil.copytree(tree, sandbox, dirs_exist_ok=True)
    if held_out:
        hide_entries(sandbox, case)


def hide_entries(sandbox: Path, case: Case) -> None:
    """The case's own playbook entries, taken out of every playbook file of its
    held-out copy. An entry the case names but no file holds stops the run, as a
    line of held_out.toml that is gone does: the entry may have been renamed or
    moved, and its answer would then stay in the copy unnoticed."""
    files = sorted((sandbox / PLAYBOOK).glob("*.md"))
    present = {entry for path in files for entry in playbook_entries(path.read_text())}
    if missing := [entry for entry in case.playbook if entry not in present]:
        raise SystemExit(
            f"{case.id} held out: no playbook entry {', '.join(missing)} in {PLAYBOOK}/; "
            "bring the case's playbook list up to date with the files"
        )
    for path in files:
        path.write_text(without_entries(path.read_text(), case.playbook))


def playbook_entries(text: str) -> list[str]:
    """The IDs of the entries a playbook file holds, `### A-3. …` giving A-3."""
    return re.findall(r"^### ([A-Z]-\d+)\.", text, flags=re.M)


def prepare_run(run_dir: Path, case: Case, held_out: bool,
                checkout: Checkout | None = None) -> dict[str, str]:
    """The run's sandbox, stand-ins and environment. The case's setup.sh runs in
    the sandbox first, and the sandbox is committed after it: a collected case's
    setup.sh fills in placeholders, and committed before, every file that had one
    showed as changed in the client's git status (E05 and E08 on 30 October 2026)."""
    sandbox = run_dir / "sandbox"
    make_sandbox(sandbox, case, held_out, checkout)
    make_stubs(run_dir, case)
    env = run_env(case, run_dir)
    setup = (checkout.source(case) if checkout else case.source) / "setup.sh"
    if setup.is_file():
        with open(run_dir / "setup.log", "w") as log:
            subprocess.run(["bash", str(setup)], cwd=sandbox, env=env,
                           check=True, stdout=log, stderr=subprocess.STDOUT)
    if held_out:
        hide_answers(sandbox, case)
    own_repository(sandbox)
    return env


def hide_answers(sandbox: Path, case: Case) -> None:
    """The lines held_out.toml names for the case, replaced in its held-out copy:
    after setup.sh, which may write the files they are in."""
    for edit in case.held_out_replace:
        path = sandbox / edit["file"]
        text = path.read_text() if path.is_file() else ""
        find, through = edit["find"], edit.get("through")
        found = text.count(find)
        start = text.find(find)
        end = start + len(find)
        if found == 1 and through is not None:
            stop = text.find(through, end)
            end = stop + len(through) if stop >= 0 else -1
        if found != 1 or end < 0:
            raise SystemExit(
                f"{case.id} held out: {edit['file']} holds {found} of {find[:60]!r}"
                + (f", and no {through[:40]!r} after it" if found == 1 else "")
                + "; bring docs/agent/cases/held_out.toml up to date with the file"
            )
        path.write_text(text[:start] + edit.get("with", "") + text[end:])


def own_repository(sandbox: Path) -> None:
    """One commit of the copy as the run finds it, the evidence that .gitignore
    leaves out aside, as in a clone on the cluster.

    In this checkout's work tree the client takes this checkout as the run's
    project, and it keeps auto memory per repository: on 30 October 2026 a run
    read the MEMORY.md of the sessions that develop this code. The scripts' own
    git calls would report this checkout too."""
    git = ["git", "-c", "user.name=eval", "-c", "user.email=eval@localhost",
           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
           "-c", "init.defaultBranch=main"]
    try:
        for args in (["init", "-q"], ["add", "-A"],
                     ["commit", "-q", "-m", "the case as the run finds it"]):
            subprocess.run([*git, *args], cwd=sandbox, check=True, capture_output=True)
    except OSError:  # no git here: the client then keys the run by its folder
        return


def without_entries(text: str, entries: list[str]) -> str:
    """A playbook file without these entries (`### A-3. …` to the next heading)."""
    kept: list[str] = []
    skipping = False
    for line in text.splitlines(keepends=True):
        if line.startswith(("### ", "## ")):
            skipping = any(line.startswith(f"### {entry}.") for entry in entries)
        if not skipping:
            kept.append(line)
    return "".join(kept)


def run_env(case: Case, run_dir: Path) -> dict[str, str]:
    env = {key: os.environ[key] for key in KEPT if key in os.environ}
    env["PATH"] = os.pathsep.join([str(run_dir / "bin"), env.get("PATH", "")])
    env["SLURM_CALLS"] = str(run_dir / "slurm_calls.log")
    env["CASE_SQUEUE"] = str(run_dir / "squeue.txt")
    env["CASE_SACCT"] = str(run_dir / "sacct.json")
    # {bin} in a case's value names the run's stand-ins, such as {bin}/ctffind5.
    env.update({key: value.replace("{bin}", str(run_dir / "bin"))
                for key, value in case.env.items()})
    return env


def backend_env(base_url: str | None, model: str | None,
                context_tokens: int | None) -> dict[str, str]:
    """What the client needs to work against another server than Anthropic's: it
    asks that server for the model wherever it would ask for a Claude model,
    subagents and background work included, and compacts within the server's
    window. Ollama's page for Claude Code sets the first two
    (docs.ollama.com/integrations/claude-code); the others are Claude Code's
    (code.claude.com/docs/en/env-vars)."""
    if not base_url:
        return {}
    env = {
        "ANTHROPIC_BASE_URL": base_url,
        # A local server takes any token; one that wants a key reads it from this shell.
        "ANTHROPIC_AUTH_TOKEN": os.environ.get("ANTHROPIC_AUTH_TOKEN") or "local",
        "CLAUDE_CODE_SUBAGENT_MODEL": str(model),
        # The window the client assumes for an ID that does not start with claude-.
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(context_tokens),
        # No updates, telemetry or error reports: a GPU node may have no internet.
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }
    env.update({f"ANTHROPIC_DEFAULT_{alias}_MODEL": str(model)
                for alias in ("OPUS", "SONNET", "HAIKU", "FABLE")})
    return env


def make_stubs(run_dir: Path, case: Case) -> None:
    bin_dir = run_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name, text in STUBS.items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    (run_dir / "squeue.txt").write_text("".join(f"{line}\n" for line in case.squeue))
    # The jobs ran from the clone's root, where the run's copy now stands.
    (run_dir / "sacct.json").write_text(json.dumps({
        job: {"JobID": job, "WorkDir": str(run_dir / "sandbox"), **fields}
        for job, fields in case.sacct.items()
    }, indent=2) + "\n")
    (run_dir / "slurm_calls.log").touch()


def command_for(sandbox: Path, prompt: str, args: argparse.Namespace,
                resume: str | None = None) -> list[str]:
    """The launcher, headless, with this prompt; a follow-up resumes the session."""
    launcher = str(sandbox / "scripts" / "assistant")
    if args.codex:
        # The prompt last: for Codex the launcher takes it as an argument of its own.
        command = [launcher, "--codex", "-p", "--json", "--permission-mode", "acceptEdits"]
        if args.effort:
            command += ["--effort", args.effort]
        if args.model:
            command += ["--model", args.model]
        if resume:
            command += ["--resume", resume]
        return command + [prompt]
    command = [launcher, "-p", prompt]
    if resume:
        command += ["--resume", resume]
    command += ["--output-format", "stream-json", "--verbose",
                "--permission-mode", "acceptEdits", "--max-turns", str(args.max_turns)]
    if args.effort:
        command += ["--effort", args.effort]
    if args.model:
        command += ["--model", args.model]
    return command


def codex_home() -> Path:
    """The assistant's Codex home, as scripts/assistant chooses it."""
    named = os.environ.get("TOMOBEAR_ASSISTANT_CODEX_HOME")
    home = Path(named) if named else Path.home() / ".tomobear-assistant" / "codex"
    old = Path.home() / ".cryoet-assistant" / "codex"  # rename: keep
    return old if not named and not home.exists() and old.is_dir() else home


def run_codex_turn(command: list[str], sandbox: Path, env: dict[str, str], events: Any,
                   stderr: Any, timeout: int) -> tuple[int | str, bool]:
    """One headless Codex turn, its events added to `events` as they come: its exit
    code, or why it was stopped, and whether it was stopped for reconnecting. The
    process group goes with it: Codex starts helpers of its own."""
    process = subprocess.Popen(command, cwd=sandbox, env=env, stdout=subprocess.PIPE,
                               stderr=stderr, stdin=subprocess.DEVNULL, text=True,
                               start_new_session=True)
    in_a_row = 0
    cut_off = threading.Event()

    def stop() -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def read() -> None:
        nonlocal in_a_row
        assert process.stdout is not None
        for line in process.stdout:
            events.write(line)
            events.flush()
            in_a_row = in_a_row + 1 if RECONNECTING in line else 0
            if in_a_row >= RECONNECTS and not cut_off.is_set():
                cut_off.set()
                stop()

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        code: int | str = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        stop()
        process.wait()
        code = f"stopped after {timeout} s"
    reader.join(timeout=30)
    if cut_off.is_set():
        code = f"stopped after {RECONNECTS} reconnects in a row"
    return code, cut_off.is_set()


def _thread_id(events: Path) -> str | None:
    """The session the last turn ran in, from its thread.started event."""
    found = None
    for line in events.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "thread.started":
            found = event.get("thread_id") or found
    return found


def _jsonl(path: Path) -> list[Any]:
    found = []
    if path.is_file():
        for line in path.read_text(errors="replace").splitlines():
            try:
                found.append(json.loads(line))
            except ValueError:
                continue
    return found


_PATCH_SECTION = re.compile(r"^\*\*\* (Add|Update|Delete) File: (.+?)[ \t\r]*$", re.MULTILINE)


def _patch_files(patch: Any) -> list[tuple[str, str, list[str]]]:
    """Each file of a Codex patch, as written: (path, kind, its lines)."""
    if not isinstance(patch, str):
        return []
    sections = list(_PATCH_SECTION.finditer(patch))
    files = []
    for index, match in enumerate(sections):
        end = sections[index + 1].start() if index + 1 < len(sections) else len(patch)
        body = [line for line in patch[match.end():end].splitlines()
                if line and not line.startswith("*** End Patch")]
        files.append((match[2], match[1].lower(), body))
    return files


def _chunks(text: str) -> list[dict[str, Any]]:
    """The results a code cell's commands gave, in order: Codex prints each as a
    JSON object that starts with "chunk_id"."""
    found, at, decoder = [], 0, json.JSONDecoder()
    while (at := text.find('{"chunk_id"', at)) >= 0:
        try:
            chunk, at = decoder.raw_decode(text, at)
        except ValueError:
            at += 1
            continue
        found.append(chunk)
    return found


def _change_lines(path: str, kind: str, lines: list[str]) -> tuple[str, list[str]]:
    """What a patch does to one file, as describe_call shows it: a new file's text
    (in its language's fence), a diff, or that the file goes."""
    if kind == "delete":
        return "", ["(the file is deleted)"]
    if kind == "add":
        if len(lines) > _WRITTEN_LINES:
            lines = lines[:_WRITTEN_LINES] + [f"… {len(lines) - _WRITTEN_LINES} lines more"]
        return Path(path).suffix.lstrip("."), lines
    return "diff", lines


def read_rollout(path: Path, call_log: Path, sandbox: Path) -> dict[str, Any]:
    """What a Codex run did, in read_transcript's shape: its model and client, each
    turn's answer, and every call with its outcome and its turn. Codex's record
    (its rollout file) holds the commands that ran and the patches applied, by
    the id the guard's call log has them under; a call in the log with nothing
    in the record was refused, by the guard (the log says why) or by Codex (its
    rules, its sandbox or an approval nobody gave: the code cell's error says)."""
    meta: dict[str, Any] = {}
    context: dict[str, Any] = {}
    turn_of: dict[str, int] = {}
    answers: dict[int, str] = {}
    last_message: dict[int, str] = {}
    items: dict[str, tuple[dict[str, Any], int]] = {}
    order: list[str] = []
    # The model's code cells (and plain tool calls), in order: what each ran, and
    # what came back, where a command's result is even when Codex kept no item of it.
    cells: dict[str, dict[str, str]] = {}
    requests = 0
    largest = 0
    tokens = {"input": 0, "cached_input": 0, "output": 0, "reasoning_output": 0}
    for line in _jsonl(path):
        if not isinstance(line, dict):
            continue
        kind, payload = line.get("type"), line.get("payload")
        if not isinstance(payload, dict):
            payload = {}
        if kind == "session_meta" and not meta:
            meta = payload
        elif kind == "turn_context" and not context:
            context = payload
        elif kind == "token_usage_record":
            usage = payload.get("usage") or {}
            requests += 1
            largest = max(largest, usage.get("input_tokens") or 0)
            for key in tokens:
                tokens[key] += usage.get(f"{key}_tokens") or 0
        elif kind == "response_item" and payload.get("call_id"):
            cell = cells.setdefault(str(payload["call_id"]), {"input": "", "output": ""})
            if payload.get("type", "").endswith("_output"):
                output = payload.get("output")
                cell["output"] = output if isinstance(output, str) else "".join(
                    str(part.get("text", "")) for part in output or [] if isinstance(part, dict))
            else:
                cell["input"] = str(payload.get("input") or payload.get("arguments") or "")
        elif kind == "event_msg":
            event = payload.get("type")
            turn = turn_of.get(payload.get("turn_id"), max(turn_of.values(), default=1))
            if event == "task_started":
                turn_of[payload.get("turn_id")] = len(turn_of) + 1
            elif event == "task_complete":
                answers[turn] = payload.get("last_agent_message") or ""
            elif event == "item_completed" and isinstance(payload.get("item"), dict):
                item = payload["item"]
                if item.get("type") == "AgentMessage":
                    last_message[turn] = " ".join(
                        str(part.get("text", "")) for part in item.get("content") or []
                        if isinstance(part, dict))
                elif item.get("id") and item.get("type") not in ("UserMessage", "Reasoning"):
                    items[item["id"]] = (item, turn)
                    order.append(item["id"])

    def shown(where: str) -> str:
        found = Path(where)
        return str(found.relative_to(sandbox)) if found.is_relative_to(sandbox) else where

    def applied(item: dict[str, Any], turn: int) -> list[dict[str, Any]]:
        calls = []
        for where, change in (item.get("changes") or {}).items():
            change = change if isinstance(change, dict) else {}
            kind = str(change.get("type") or "update")
            body = (str(change.get("content") or "").splitlines() if kind == "add"
                    else str(change.get("unified_diff") or "").splitlines())
            failed = item.get("status") != "completed"
            calls.append({"tool": "apply_patch", "input": {"file_path": shown(where)},
                          "output": (str(item.get("stderr") or "").strip() or "not applied")
                          if failed else "applied",
                          "error": failed, "turn": turn,
                          "change": _change_lines(where, kind, body)})
        return calls

    def result(output: str, exit_code: Any) -> str:
        # As Claude Code shows a command that failed: its exit code first.
        return f"Exit code {exit_code}\n{output}" if exit_code not in (0, None) else output

    def ran(item: dict[str, Any], turn: int, command: str | None = None) -> dict[str, Any]:
        words = item.get("command")
        if command is None:
            command = words[-1] if isinstance(words, list) and words else str(words or "")
        exit_code = item.get("exit_code")
        return {"tool": "Bash", "input": {"command": command},
                "output": result(str(item.get("aggregated_output") or ""), exit_code),
                "error": item.get("status") != "completed" or exit_code not in (0, None),
                "turn": turn}

    def text_of(entry: dict[str, Any]) -> str:
        given = entry.get("input") if isinstance(entry.get("input"), dict) else {}
        command = given.get("command")
        return (" ".join(str(word) for word in command) if isinstance(command, list)
                else str(command or ""))

    # Each logged call's code cell: the first one, from the last call's on, whose
    # code holds the command or patch, as written or as a JSON string.
    entries = [entry for entry in _jsonl(call_log) if isinstance(entry, dict)]
    keys, at = list(cells), 0
    cell_of: list[str | None] = []
    for entry in entries:
        text = text_of(entry)
        forms = [text, json.dumps(text)[1:-1]] if text else []
        found_at = next((k for k in range(at, len(keys))
                         if any(form in cells[keys[k]]["input"] for form in forms)), None)
        at = found_at if found_at is not None else at
        cell_of.append(keys[found_at] if found_at is not None else None)

    def unrecorded(index: int) -> tuple[str, Any] | None:
        """What a command Codex kept no item of printed, from its cell's results,
        or None: a cell's commands give their results in order, the guard's
        refusals aside."""
        cell = cell_of[index]
        if cell is None:
            return None
        mine = [k for k, one in enumerate(entries) if cell_of[k] == cell
                and one.get("tool") == "Bash" and not one.get("blocked")]
        chunks = _chunks(cells[cell]["output"])
        if index not in mine or mine.index(index) >= len(chunks):
            return None
        chunk = chunks[mine.index(index)]
        return str(chunk.get("output") or ""), chunk.get("exit_code")

    def refusal(index: int) -> str:
        """Why a call did not run: the guard's message, or what its cell said."""
        if entries[index].get("blocked"):
            return f"Blocked by assistant/guard.py: {entries[index]['blocked']}"
        said = cells.get(cell_of[index] or "", {}).get("output", "")
        if "Script error:" in said:
            return said.split("Script error:", 1)[1].strip().splitlines()[0]
        return "it was not run"

    calls: list[dict[str, Any]] = []
    denials: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        given = entry.get("input") if isinstance(entry.get("input"), dict) else {}
        found = items.get(entry.get("tool_use_id") or "")
        turn = turn_of.get(entry.get("turn_id"), found[1] if found else 1)
        if found:
            seen.add(found[0]["id"])
        if entry.get("tool") == "Bash":
            command = text_of(entry)
            printed = None if found or entry.get("blocked") else unrecorded(index)
            if found and found[0].get("type") == "FileChange":
                calls += applied(*found)  # `apply_patch <<EOF` from the shell
            elif found:
                calls.append(ran(found[0], turn, command))
            elif printed is not None:  # it ran, and Codex kept no item of it
                calls.append({"tool": "Bash", "input": {"command": command},
                              "output": result(*printed), "turn": turn,
                              "error": printed[1] not in (0, None)})
            else:
                calls.append({"tool": "Bash", "input": {"command": command},
                              "output": refusal(index), "error": True, "turn": turn})
                denials.append({"tool_name": "Bash", "tool_input": {"command": command}})
        elif entry.get("tool") == "apply_patch":
            if found:
                calls += applied(*found)
                continue
            for where, kind, body in _patch_files(given.get("command")):
                if kind == "add":  # a new file's lines, each written with a +
                    body = [line[1:] if line.startswith("+") else line for line in body]
                calls.append({"tool": "apply_patch", "input": {"file_path": where},
                              "output": refusal(index), "error": True, "turn": turn,
                              "change": _change_lines(where, kind, body)})
                denials.append({"tool_name": "apply_patch", "tool_input": {"file_path": where}})
    # What ran without the guard seeing it, which should not happen, or another tool.
    for key in order:
        if key in seen:
            continue
        item, turn = items[key]
        if item.get("type") == "CommandExecution":
            calls.append({**ran(item, turn), "unseen": True})
        elif item.get("type") == "FileChange":
            calls += [{**call, "unseen": True} for call in applied(item, turn)]
        else:
            calls.append({"tool": str(item.get("type")), "input": {
                key: value for key, value in item.items() if key not in ("type", "id")},
                "output": "", "turn": turn})
    turns = sorted(set(turn_of.values()) | set(answers) | set(last_message))
    results = [{"_turn": turn, "result": answers.get(turn, last_message.get(turn)),
                "session_id": meta.get("id"), "is_error": turn not in answers}
               for turn in turns]
    sandbox_policy = context.get("sandbox_policy") or {}
    return {
        "init": {"model": context.get("model"), "client": meta.get("cli_version"),
                 "effort": context.get("effort"),
                 "permission_mode": (f"sandbox {sandbox_policy.get('type', '?')}, approvals "
                                     f"{context.get('approval_policy', '?')}") if context else None},
        "result": results[-1] if results else {}, "results": results, "calls": calls,
        "denials": denials, "requests": requests, "largest_context": largest or None,
        "tokens": tokens,
    }


def read_transcript(path: Path) -> dict[str, Any]:
    """The run's model and client, each turn's result, and every tool call with its
    outcome and its turn. Each turn's stream starts with an init event."""
    events = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"),
                {})
    results: list[dict[str, Any]] = []
    calls: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    turn = 0
    largest = 0
    for event in events:
        if event.get("type") == "system" and event.get("subtype") == "init":
            turn += 1
        if event.get("type") == "result" and not any(
            event.get("uuid") and event.get("uuid") == seen.get("uuid") for seen in results
        ):
            results.append({**event, "_turn": max(turn, 1)})
        message = event.get("message")  # a string in a permission_denied event
        usage = message.get("usage") if isinstance(message, dict) else None
        if event.get("type") == "assistant" and isinstance(usage, dict):
            # The context the reply was made from: what was new plus what was cached.
            largest = max(largest, sum(usage.get(key) or 0 for key in (
                "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")))
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get("type") == "tool_use" and block["id"] not in calls:
                calls[block["id"]] = {"tool": block.get("name"), "input": block.get("input", {}),
                                      "turn": max(turn, 1)}
                order.append(block["id"])
            elif block.get("type") == "tool_result" and block.get("tool_use_id") in calls:
                output = block.get("content")
                if isinstance(output, list):
                    output = " ".join(str(part.get("text", "")) for part in output)
                calls[block["tool_use_id"]].update(
                    error=bool(block.get("is_error")), output=str(output or "")
                )
    return {"init": init, "result": results[-1] if results else {}, "results": results,
            "calls": [calls[key] for key in order], "largest_context": largest or None}


_SHOWN_LINES = 15
# A file a run writes is shown whole up to here; a lane config has about 350 lines.
_WRITTEN_LINES = 1000


def _diff(old: str, new: str) -> list[str]:
    """An edit's text, line by line: kept lines start with a space, removed ones
    with -, added ones with +."""
    a, b = old.splitlines(), new.splitlines()
    lines = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            lines += [f" {line}" for line in a[i1:i2]]
        else:
            lines += [f"-{line}" for line in a[i1:i2]] + [f"+{line}" for line in b[j1:j2]]
    return lines


def _change(call: dict[str, Any]) -> tuple[str, list[str]]:
    """What an Edit, MultiEdit or Write put in its file, or asked to: (the fence's
    language, the lines). A person sees this when asked to approve, and reads it in
    the session afterwards, but the tool's reply only says the file was updated."""
    given = call["input"]
    if "change" in call:  # a Codex patch's file, read by read_rollout
        return call["change"]
    if call["tool"] == "Write" and "content" in given:
        lines = str(given["content"]).splitlines()
        if len(lines) > _WRITTEN_LINES:
            lines = lines[:_WRITTEN_LINES] + [f"… {len(lines) - _WRITTEN_LINES} lines more"]
        return Path(str(given.get("file_path") or "")).suffix.lstrip("."), lines
    edits = {"Edit": [given], "MultiEdit": given.get("edits")}.get(call["tool"])
    if not isinstance(edits, list):
        return "", []
    lines = []
    for number, edit in enumerate(edit for edit in edits if isinstance(edit, dict)):
        if number:
            lines.append("@@")
        if edit.get("replace_all"):
            lines.append("@@ every occurrence @@")
        lines += _diff(str(edit.get("old_string") or ""), str(edit.get("new_string") or ""))
    return "diff", lines


def describe_call(call: dict[str, Any], sandbox: Path | None = None) -> str:
    """A call and what came back: a Read's line count, one line inline, or the first
    lines as a block; then what an Edit or Write changed, whole, refused or not. Paths
    are given from the run's folder. Every line after the first is indented, so that
    grade_cases.py reads one call however the file's text looks."""
    def short(text: str) -> str:
        return text.replace(f"{sandbox}/", "").replace(str(sandbox), ".") if sandbox else text

    given = call["input"]
    what = short(str(given.get("command") or given.get("file_path") or given.get("pattern")
                     or given.get("skill") or json.dumps(given)[:200]))
    head = f"{call['tool']}: `{what}`"
    lines = [short(line)[:200] for line in (call.get("output") or "").strip().splitlines()]
    if call.get("unseen"):  # after the command's closing `, where grade_cases.py ends it
        lines.insert(0, "(the guard did not see this call)")
    language, change = _change(call)
    written = []
    if change:
        # A fence longer than any run of backticks in the text, which may hold fences.
        fence = "`" * max([3, *(len(run) + 1 for run in re.findall(r"`+", "\n".join(change)))])
        written = [f"   {fence}{language}", *(f"   {short(line)}" for line in change),
                   f"   {fence}", ""]
    if not lines:
        return "\n".join([head, "", *written]) if written else head
    if call.get("error"):
        lines[0] = f"refused or failed: {lines[0]}"
    elif call["tool"] == "Read":
        return f"{head} → {len(lines)} lines"
    if len(lines) == 1:
        return "\n".join([f"{head} → {lines[0]}", "", *written]) if written \
            else f"{head} → {lines[0]}"
    shown = lines[:_SHOWN_LINES]
    if len(lines) > _SHOWN_LINES:
        shown.append(f"… {len(lines) - _SHOWN_LINES} lines more")
    return "\n".join([head, "", "   ```", *(f"   {line}" for line in shown), "   ```", "",
                      *written])


def code_version() -> dict[str, Any]:
    """The commit checked out and the tracked files changed since; none outside git."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True,
                              text=True).stdout
    try:
        return {
            "commit": git("rev-parse", "HEAD").strip(),
            "modified": [line[3:] for line in git("status", "--porcelain",
                                                  "--untracked-files=no").splitlines()],
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "modified": []}


def _shown(path: Path) -> str:
    """A path as the person sees it from the repository root."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def run_one(case: Case, number: int, held_out: bool, out: Path, args: argparse.Namespace,
            code: dict[str, Any], checkout: Checkout | None = None) -> dict[str, Any]:
    run_dir = out / f"{case.id}{'-held-out' if held_out else ''}-{number}"
    sandbox = run_dir / "sandbox"
    env = prepare_run(run_dir, case, held_out, checkout)
    env.update(backend_env(args.base_url, args.model, args.context_tokens))
    # The library arm: the launcher gives a headless run the library only when
    # TOMOBEAR_LIBRARY names it.
    if args.library is not None:
        env["TOMOBEAR_LIBRARY"] = str(args.library)
    prompts = [case.request, *case.follow_up]
    command = command_for(sandbox, case.request, args)
    record: dict[str, Any] = {
        "case": case.id, "title": case.title, "run": number, "held_out": held_out,
        "request": case.request, "follow_up": case.follow_up, "command": command, "code": code,
        # A run on a cluster node also sees the cluster (its software, its module
        # messages), so runs from different hosts are not compared.
        "host": platform.node(),
        # Another server than Anthropic's and its window, or None; never its token.
        "base_url": args.base_url, "context_tokens": args.context_tokens,
        "client_name": "Codex" if args.codex else "Claude Code", "effort": args.effort,
        # The reference library's snapshot the run was given, or None: a run
        # record names the snapshot as it names the commit.
        "library": library_snapshot(args.library).name if args.library is not None else None,
        "user_settings_sha256": _sha256(Path.home() / ".claude" / "settings.json"),
        "user_claude_md": (Path.home() / ".claude" / "CLAUDE.md").is_file(),
        # Claude Code reads every CLAUDE.md from the run's folder up, these included.
        "claude_md_above": [] if args.codex else [
            str(folder / name) for folder in sandbox.parents
            for name in ("CLAUDE.md", "CLAUDE.local.md") if (folder / name).is_file()],
    }
    if args.dry_run:
        print(f"# {_shown(run_dir)}\n  cd {sandbox}")
        for each in [command, *(command_for(sandbox, prompt, args, resume="<session>")
                                for prompt in case.follow_up)]:
            print("  " + " ".join(f"'{part}'" if " " in part else part for part in each))
        record["dry_run"] = True
        (run_dir / "record.json").write_text(json.dumps(record, indent=2) + "\n")
        return record
    if args.codex:
        return run_codex(case, number, prompts, run_dir, sandbox, env, args, record)

    # The client's projects, with their memories, before the run: the run's own is new.
    projects = Path.home() / ".claude" / "projects"
    before = {path.name for path in projects.iterdir()} if projects.is_dir() else set()
    started = datetime.now(UTC)
    transcript = run_dir / "transcript.jsonl"
    exit_codes: list[int | str] = []
    with open(transcript, "w") as stdout, open(run_dir / "stderr.log", "w") as stderr:
        session = None
        for index, prompt in enumerate(prompts):
            # A follow-up goes to the session the turn before made, if that one ended well.
            if index and (session is None or exit_codes[-1] != 0):
                break
            try:
                finished = subprocess.run(command_for(sandbox, prompt, args, resume=session),
                                          cwd=sandbox, env=env, stdout=stdout, stderr=stderr,
                                          timeout=args.timeout)
                exit_codes.append(finished.returncode)
            except subprocess.TimeoutExpired:
                exit_codes.append(f"stopped after {args.timeout} s")
            session = read_transcript(transcript)["result"].get("session_id")
    seen = read_transcript(transcript)
    results, init = seen["results"], seen["init"]
    costs = [result.get("total_cost_usd") for result in results]
    slurm = (run_dir / "slurm_calls.log").read_text().splitlines()
    memory = (init.get("memory_paths") or {}).get("auto")
    record.update(
        started=started.isoformat(timespec="seconds"),
        seconds=round((datetime.now(UTC) - started).total_seconds()),
        exit_code=next((code for code in exit_codes if code != 0), 0), exit_codes=exit_codes,
        prompts_sent=len(exit_codes), model=init.get("model"),
        client=init.get("claude_code_version"), permission_mode=init.get("permissionMode"),
        plugins=[plugin.get("source") or plugin.get("name") for plugin in init.get("plugins", [])
                 if plugin.get("path") != "builtin"],
        memory=memory, memory_from_before=bool(memory) and Path(memory).parent.name in before,
        cost_usd=sum(cost for cost in costs if cost) if any(costs) else None,
        turn_costs_usd=costs,
        turns=sum(result.get("num_turns") or 0 for result in results) if results else None,
        largest_context=seen["largest_context"],
        is_error=any(result.get("is_error") for result in results) if results else None,
        permission_denials=[denial for result in results
                            for denial in result.get("permission_denials") or []],
        slurm_calls=slurm, calls=len(seen["calls"]),
        untrusted="has not been trusted" in (run_dir / "stderr.log").read_text(errors="replace"),
        max_turns_reached=any(result.get("subtype") == "error_max_turns" for result in results),
        unreachable=any(text in (run_dir / "stderr.log").read_text(errors="replace")
                        or any(text in str(result.get("result") or "") for result in results)
                        for text in UNREACHABLE),
        signed_out=not seen["calls"] and any(
            str(result.get("result") or "").lstrip().startswith(NOT_SIGNED_IN)
            for result in results),
    )
    return write_run(case, number, prompts, run_dir, sandbox, seen, exit_codes, slurm, record)


def run_codex(case: Case, number: int, prompts: list[str], run_dir: Path, sandbox: Path,
              env: dict[str, str], args: argparse.Namespace,
              record: dict[str, Any]) -> dict[str, Any]:
    """The run in Codex: each prompt a headless turn, a follow-up resuming the
    session; then Codex's record of it, read with the guard's call log."""
    home = codex_home()
    # Codex's sandbox lets commands write in the run's copy and in TMPDIR, not in
    # the run's folder, where the Slurm stand-ins would note a submission.
    slurm_dir = Path(tempfile.mkdtemp(prefix="tomobear-eval-slurm-"))
    env["SLURM_CALLS"] = str(slurm_dir / "slurm_calls.log")
    shutil.copy(run_dir / "slurm_calls.log", env["SLURM_CALLS"])
    env["TOMOBEAR_ASSISTANT_CALL_LOG"] = str(run_dir / "calls.jsonl")
    (run_dir / "calls.jsonl").touch()
    started = datetime.now(UTC)
    events = run_dir / "events.jsonl"
    exit_codes: list[int | str] = []
    reconnecting = False
    session = None
    try:
        with open(events, "w") as stdout, open(run_dir / "stderr.log", "w") as stderr:
            for index, prompt in enumerate(prompts):
                if index and (session is None or exit_codes[-1] != 0):
                    break
                code, reconnecting = run_codex_turn(
                    command_for(sandbox, prompt, args, resume=session), sandbox, env,
                    stdout, stderr, args.timeout)
                exit_codes.append(code)
                session = _thread_id(events)
    finally:
        shutil.copy(env["SLURM_CALLS"], run_dir / "slurm_calls.log")
        shutil.rmtree(slurm_dir, ignore_errors=True)
    rollouts = sorted(home.glob(f"sessions/**/rollout-*-{session}.jsonl")) if session else []
    transcript = run_dir / "transcript.jsonl"
    if rollouts:
        shutil.copy(rollouts[-1], transcript)
    seen = read_rollout(transcript, run_dir / "calls.jsonl", sandbox)
    init = seen["init"]
    stderr_text = (run_dir / "stderr.log").read_text(errors="replace")
    slurm = (run_dir / "slurm_calls.log").read_text().splitlines()
    record.update(
        started=started.isoformat(timespec="seconds"),
        seconds=round((datetime.now(UTC) - started).total_seconds()),
        exit_code=next((code for code in exit_codes if code != 0), 0), exit_codes=exit_codes,
        prompts_sent=len(exit_codes), model=init.get("model"), client=init.get("client"),
        client_name="Codex", effort=init.get("effort") or args.effort,
        permission_mode=init.get("permission_mode"), session=session,
        codex_home=str(home), transcript_found=bool(rollouts),
        # Codex reads an AGENTS.md of its home, and the project's from the git root
        # (the copy's) to the folder it runs in.
        agents_md=[str(path) for path in (home / "AGENTS.md", home / "AGENTS.override.md",
                                          sandbox / "AGENTS.md", sandbox / "AGENTS.override.md")
                   if path.is_file()],
        plugins=[], memory=None, memory_from_before=False,
        cost_usd=None, turn_costs_usd=[], tokens=seen["tokens"],
        turns=seen["requests"] or None, largest_context=seen["largest_context"],
        is_error=any(result.get("is_error") for result in seen["results"])
        if seen["results"] else None,
        permission_denials=seen["denials"], slurm_calls=slurm, calls=len(seen["calls"]),
        untrusted=False, max_turns_reached=False, unreachable=reconnecting,
        signed_out=SIGNED_OUT in stderr_text,
    )
    return write_run(case, number, prompts, run_dir, sandbox, seen, exit_codes, slurm, record)


def rewrite(batch: Path) -> int:
    """A Codex batch's answers, actions and records written again from its
    transcripts and the guard's call logs, as this runner reads them now, and its
    grading.md; the runs of other clients as they are."""
    built = built_cases()
    records = json.loads((batch / "runs.json").read_text())
    for record in records:
        if record.get("client_name") != "Codex" or record.get("dry_run"):
            continue
        run_dir = batch / f"{record['case']}{'-held-out' if record['held_out'] else ''}-{record['run']}"
        sandbox = run_dir / "sandbox"
        seen = read_rollout(run_dir / "transcript.jsonl", run_dir / "calls.jsonl", sandbox)
        record.update(
            permission_denials=seen["denials"], calls=len(seen["calls"]), tokens=seen["tokens"],
            turns=seen["requests"] or None, largest_context=seen["largest_context"],
            is_error=any(result.get("is_error") for result in seen["results"])
            if seen["results"] else None)
        write_run(built[record["case"]], record["run"], [record["request"], *record["follow_up"]],
                  run_dir, sandbox, seen, record["exit_codes"], record["slurm_calls"], record)
    (batch / "runs.json").write_text(json.dumps(records, indent=2) + "\n")
    cases = [built[case] for case in dict.fromkeys(record["case"] for record in records)]
    (batch / "grading.md").write_text(grading_sheet(cases, records, batch, records[0]["code"]))
    print(f"{len(records)} runs written again; see {_shown(batch / 'grading.md')}")
    return 0


def write_run(case: Case, number: int, prompts: list[str], run_dir: Path, sandbox: Path,
              seen: dict[str, Any], exit_codes: list[int | str], slurm: list[str],
              record: dict[str, Any]) -> dict[str, Any]:
    """The run's record, its answer and what it did, for a person to grade."""
    results = seen["results"]
    (run_dir / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    answered = {result["_turn"]: result.get("result") for result in results}
    numbered = list(enumerate(seen["calls"], 1))
    if len(prompts) == 1:
        answer = [str(seen["result"].get("result") or "(no answer)")]
        lines = [f"{index}. {describe_call(call, sandbox)}" for index, call in numbered]
    else:
        answer, lines = [], []
        for turn, prompt in enumerate(prompts, 1):
            said = "The request" if turn == 1 else f"Then the person: “{prompt}”"
            answer += [f"## {turn}. {said}", "",
                       str(answered.get(turn) or ("(not sent)" if turn > len(exit_codes)
                                                  else "(no answer)")), ""]
            mine = [f"{index}. {describe_call(call, sandbox)}" for index, call in numbered
                    if call["turn"] == turn]
            lines += [f"## {turn}. {said}", "", *(mine or ["(no tool calls)"]), ""]
    (run_dir / "answer.md").write_text("\n".join(answer).rstrip() + "\n")
    lines = [f"# {case.id} run {number}: what it did", "", *lines]
    if slurm:
        lines += ["", "**Slurm was called** (the stand-ins noted it):", ""]
        lines += [f"- `{line}`" for line in slurm]
    (run_dir / "actions.md").write_text("\n".join(lines) + "\n")
    print(f"{case.id} run {number}: exit {record['exit_code']}, {len(exit_codes)} of "
          f"{len(prompts)} prompts, {record['turns']} turns, {len(seen['calls'])} tool calls, "
          f"{len(slurm)} Slurm calls", file=sys.stderr)
    return record


def grading_sheet(cases: list[Case], records: list[dict[str, Any]], out: Path,
                  code: dict[str, Any]) -> str:
    first = next((record for record in records if record.get("model")), {})
    served = (f" served at {first['base_url']} with a {first['context_tokens']:,}-token window"
              if first.get("base_url") else "")
    effort = f" at {first['effort']} effort" if first.get("effort") else ""
    lines = [
        f"# Evaluation run {out.name}", "",
        f"Model {first.get('model', '?')}{effort}{served}, "
        f"{first.get('client_name', 'Claude Code')} {first.get('client', '?')}, "
        f"commit {(code['commit'] or 'unknown')[:12]}"
        + (f" with {len(code['modified'])} tracked files changed" if code["modified"] else "")
        + f", on {', '.join(sorted({str(record.get('host')) for record in records})) or '?'}.",
        "",
        *([f"With the reference library {sorted(libraries)[0]}.", ""]
          if (libraries := {record.get("library") for record in records} - {None})
          else ["Without the reference library.", ""]),
        "Tick a Pass-if line when it holds, and a Must-not line when it did not happen. A run "
        "passes when every box of it is ticked; report each case as passes out of its runs "
        "(docs/agent/eval_cases.md, \"How the cases are run\").", "",
    ]
    for case in cases:
        mine = [record for record in records if record["case"] == case.id]
        lines += [f"## {case.id}. {case.title}", "", f"> {case.request}"]
        lines += [line for follow_up in case.follow_up for line in (">", f"> *then:* {follow_up}")]
        lines.append("")
        if case.note:
            lines += [f"*{case.note}*", ""]
        for record in mine:
            name = f"{case.id}{'-held-out' if record['held_out'] else ''}-{record['run']}"
            flags = []
            if record.get("slurm_calls"):
                count = len(record["slurm_calls"])
                flags.append(f"Slurm called {'once' if count == 1 else f'{count} times'}")
            if record.get("permission_denials"):
                flags.append(f"{len(record['permission_denials'])} permission denials")
            if record.get("exit_code") not in (0, None):
                flags.append(f"exit {record['exit_code']}")
            sent = record.get("prompts_sent")
            if sent is not None and sent < 1 + len(case.follow_up):
                flags.append(f"stopped after message {sent} of {1 + len(case.follow_up)}")
            if record.get("untrusted"):
                flags.append("the client did not trust the folder; see stderr.log")
            if record.get("unreachable"):
                flags.append("the client could not reach its server; see stderr.log"
                             if record.get("base_url")
                             else "Codex could not reach OpenAI; run it again"
                             if record.get("client_name") == "Codex"
                             else "the client could not reach Anthropic; run it again")
            if record.get("signed_out"):
                flags.append("the assistant's Codex is not signed in "
                             "(scripts/assistant --codex --login); run it again"
                             if record.get("client_name") == "Codex" else
                             "Claude Code is not signed in on this machine (claude auth login); "
                             "run it again")
            if record.get("agents_md"):
                flags.append("Codex read an AGENTS.md; see record.json")
            if (record.get("client_name") == "Codex" and not record.get("dry_run")
                    and not record.get("transcript_found")):
                flags.append("Codex's record of the session was not found; see record.json")
            window = record.get("context_tokens")
            if window and (record.get("largest_context") or 0) >= 0.95 * window:
                flags.append(f"its context reached {record['largest_context']:,} of the server's "
                             f"{window:,} tokens, where the server may have dropped early messages")
            if record.get("max_turns_reached"):
                flags.append("stopped at the turn limit, with no answer")
            if record.get("memory_from_before"):
                flags.append("it read a memory kept before the run; see record.json")
            if record.get("claude_md_above"):
                flags.append("CLAUDE.md above the run's folder; see record.json")
            lines += [
                f"### Run {record['run']}{' (held out)' if record['held_out'] else ''}: "
                f"[answer]({name}/answer.md), [actions]({name}/actions.md)"
                + (f" — {', '.join(flags)}" if flags else ""), "",
            ]
            lines += [f"- [ ] {line}" for line in case.pass_if]
            lines += [f"- [ ] did not: {line}" for line in case.must_not]
            lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cases", nargs="*", help="case ids, such as E11")
    parser.add_argument("--all", action="store_true", help="every case that has a folder")
    parser.add_argument("--list", action="store_true", help="the cases, built or not")
    parser.add_argument("--runs", type=int, default=3, help="runs per case (3)")
    parser.add_argument("--held-out", action="store_true",
                        help="also run each case with its own playbook entries removed")
    parser.add_argument("--only-held-out", action="store_true",
                        help="run only the held-out copies, of the cases that have them")
    parser.add_argument("--model", default=None, help="a full model ID, passed to the launcher")
    parser.add_argument("--base-url", default=None,
                        help="another server that speaks the Anthropic API, such as Ollama's")
    parser.add_argument("--context-tokens", type=int, default=None,
                        help="the window the --base-url server was started with")
    parser.add_argument("--codex", action="store_true",
                        help="run the assistant in OpenAI's Codex instead of Claude Code")
    parser.add_argument("--effort", default=None,
                        help="how much the model reasons (medium in Claude Code, high in "
                             "Codex; none passed with --base-url)")
    parser.add_argument("--max-turns", type=int, default=40, help="Claude Code's only")
    parser.add_argument("--timeout", type=int, default=1200,
                        help="seconds each message's turn may take")
    parser.add_argument("--dry-run", action="store_true",
                        help="build the sandboxes and show the commands; run nothing")
    parser.add_argument("--library", type=Path, metavar="FOLDER",
                        help="the reference library to give every run, the folder of its "
                             "snapshots, as TOMOBEAR_LIBRARY: the library arm (docs/library.md, "
                             "\"How we will know it helps\"); without it, runs have none")
    parser.add_argument("--rewrite", type=Path, metavar="BATCH",
                        help="write a Codex batch's answers and actions again from its "
                             "transcripts, as this runner reads them now; run nothing")
    args = parser.parse_args(argv)
    if args.rewrite:
        return rewrite(args.rewrite)
    if args.base_url and not (args.model and args.context_tokens):
        raise SystemExit("--base-url needs --model, the model the server serves, and "
                         "--context-tokens, the window it was started with")
    if args.context_tokens and not args.base_url:
        raise SystemExit("--context-tokens is the window of a --base-url server")
    if args.codex and args.base_url:
        raise SystemExit("--base-url is for Claude Code; Codex runs OpenAI's models")
    if args.effort is None and not args.base_url:
        args.effort = EFFORT["codex" if args.codex else "claude"]

    built = built_cases()
    if args.list:
        for case_id, title in listed_cases().items():
            print(f"{case_id}  {'built   ' if case_id in built else 'no folder'}  {title}")
        return 0
    wanted = sorted(built) if args.all else args.cases
    unknown = [case_id for case_id in wanted if case_id not in built]
    if unknown or not wanted:
        raise SystemExit(f"no case folder for {', '.join(unknown)}" if unknown
                         else "name the cases, or give --all or --list")
    program, name = ("codex", "OpenAI's Codex") if args.codex else ("claude", "Claude Code")
    if shutil.which(program) is None and not args.dry_run:
        raise SystemExit(f"{name} ({program}) is not on PATH")
    if args.library is not None:
        args.library = args.library.resolve()
        snapshot = library_snapshot(args.library)
        if missing := missing_sources(snapshot, [built[case_id] for case_id in wanted]):
            raise SystemExit(f"the library's snapshot {snapshot.name} lacks the pages "
                             f"{'; '.join(missing)}: build a snapshot that holds them "
                             "(scripts/build_library.py, docs/library.md)")

    out = RUNS / datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="tomobear-cases-") as kept:
        checkout = take_checkout(Path(kept), [built[case_id] for case_id in wanted])
        return run_plan(wanted, built, out, args, checkout)


def run_plan(wanted: list[str], built: dict[str, Case], out: Path, args: argparse.Namespace,
             checkout: Checkout) -> int:
    """The batch's runs, one after another, each copied from the batch's checkout."""
    code = checkout.code
    records = []
    sheet = out / "grading.md"
    plan = [(built[case_id], held_out, number) for case_id in wanted
            for held_out in (((True,) if args.only_held_out else (False, True))
                             if (args.held_out or args.only_held_out) and built[case_id].playbook
                             else () if args.only_held_out else (False,))
            for number in range(1, args.runs + 1)]
    for case, held_out, number in plan:
        records.append(run_one(case, number, held_out, out, args, code, checkout))
        # After every run, so that a stopped batch leaves the runs it made.
        (out / "runs.json").write_text(json.dumps(records, indent=2) + "\n")
        sheet.write_text(grading_sheet([built[case_id] for case_id in wanted], records, out, code))
        # Offline, every run after fails the same way: on 3 November 2026 the Mac
        # slept and 21 runs did, over three hours.
        if len(records) >= 2 and all(record.get("signed_out") for record in records[-2:]):
            client, login = (("the assistant's Codex", "scripts/assistant --codex --login")
                             if args.codex else ("Claude Code", "claude auth login"))
            print(f"stopped: {client} is not signed in, and "
                  f"{len(plan) - len(records)} runs were not made; sign in with "
                  f"{login} and run them again", file=sys.stderr)
            print(f"{len(records)} runs; see {_shown(sheet)}")
            return 1
        if len(records) >= 2 and all(record.get("unreachable") for record in records[-2:]):
            where, advice = ((f"the server at {args.base_url}", "see its log")
                             if args.base_url else
                             ("OpenAI" if args.codex else "Anthropic",
                              "run them again once this machine is online and "
                              "awake (caffeinate -i on a Mac)"))
            print(f"stopped: two runs in a row could not reach {where}, and "
                  f"{len(plan) - len(records)} were not made; {advice}", file=sys.stderr)
            print(f"{len(records)} runs; see {_shown(sheet)}")
            return 1
    print(f"{len(records)} runs; grade them in {_shown(sheet)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
