#!/usr/bin/env python3
"""Rename cryoet-pipeline to TomoBEAR 2.0 in this clone: package, command, variables.

    python3 scripts/rename_to_tomobear.py               # report only, changes nothing
    python3 scripts/rename_to_tomobear.py --apply move  # git mv of the package folder
    python3 scripts/rename_to_tomobear.py --apply text  # the replacements below

The rename day's other steps, on GitHub, the sites and the Mac, and the transition
that keeps the old names working for a while: docs/tomobear_rename.md.

Without --apply it reads every tracked text file, applies the table in memory and
says what would change, rule by rule, and what would still say "cryoet" afterwards
and why. The two steps of --apply are meant to be two commits, the move first, so
that history follows the files and the second commit can go in
.git-blame-ignore-revs. --apply refuses a clone with uncommitted changes to
tracked files. It never commits, and it does not touch other clones, environments
or sites: those are the steps of the rename day.

The names, decided on 14 December 2026: the repository peng-lab/TomoBEAR2; the
package, the command, the environment, the clone folder and the variables all
`tomobear`.

What stays, and why:
- Folders and files the sites made, which this repository does not create and the
  rename does not move: /fast/AG_Kudryashev/cryoet-library and cryoet-tools.sh at
  MDC, Munich's cryoet-runs link, and the Stockholm course's ~/cryoet/ and library,
  which its tutorials name.
- The benchmarking repository, cryoet-pipeline-benchmarking, archived under its
  own name.
- What the eval cases recorded from real runs (docs/agent/cases/*/tree/): logs
  and registries are evidence of what ran, under the names it ran with.
- The backend name of scripts/consensus_halves.py's split, "cryoet-pipeline",
  which its runs' fingerprints contain: renamed, every split already made would
  look like another run.
- Any line holding the marker `rename: keep`, such as the old command kept as a
  second name for a while.
- cryoet_data_portal, CZII's package, and the prose names CryoET and cryo-ET,
  which the rules never match.

The clone folders on the sites are renamed on the rename day (mv cryoet-pipeline
tomobear && ln -s tomobear cryoet-pipeline), so the registries' absolute paths into
them keep working through the link; the texts name the new folder.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OLD_PACKAGE = "src/cryoet_pipeline"
NEW_PACKAGE = "src/tomobear"

MARKER = "rename: keep"

# Files this script never rewrites: itself, its test and the rename's description,
# which name the old names on purpose, and the commits list that names the rename's
# own commit.
SKIPPED_FILES = frozenset({
    "scripts/rename_to_tomobear.py",
    "tests/test_rename_to_tomobear.py",
    "docs/tomobear_rename.md",
    ".git-blame-ignore-revs",
})
# Recorded runs: evidence, kept under the names they ran with.
SKIPPED_FOLDERS = (re.compile(r"^docs/agent/cases/[^/]+/tree/"),)


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    replacement: str


def _rule(name: str, pattern: str, replacement: str) -> Rule:
    return Rule(name, re.compile(pattern), replacement)


# What stays, matched before the renames and put back after them.
KEEP = (
    _rule("benchmarking repository", r"cryoet-pipeline-benchmarking", ""),
    _rule("site library folders (cryoet-library, cryoet-lib*)", r"cryoet-lib", ""),
    _rule("MDC's cryoet-tools.sh", r"cryoet-tools", ""),
    _rule("Munich's cryoet-runs link", r"cryoet-runs", ""),
    _rule("CZII's cryoet_data_portal", r"cryoet_data_portal", ""),
    _rule("fingerprinted backend name", r'backend="cryoet-pipeline"', ""),
    # A folder named cryoet in a path: ~/cryoet/ in Stockholm, host:cryoet/...; not
    # the assistant's skills/cryoet link, which is named after the plugin.
    _rule("site folder cryoet/ in a path",
          r"(?<![A-Za-z0-9_.-])cryoet(?=/)|(?<=/)(?<!skills/)cryoet(?![A-Za-z0-9_-])", ""),
)

# The renames, in order: the longer and more particular forms first.
RENAMES = (
    _rule("git clone line",
          r"git clone https://github\.com/aberdichevskaia/cryoet-pipeline\.git(?![ \t]+\S)",
          "git clone https://github.com/peng-lab/TomoBEAR2.git tomobear"),
    _rule("repository address",
          r"github\.com([/:])aberdichevskaia/cryoet-pipeline",
          r"github.com\1peng-lab/TomoBEAR2"),
    _rule("package cryoet_pipeline", r"cryoet_pipeline", "tomobear"),
    _rule("variables CRYOET_*", r"(?<![A-Z0-9_])CRYOET_", "TOMOBEAR_"),
    _rule("cryoet-pipeline (distribution, environment, clone folder)",
          r"cryoet-pipeline", "tomobear"),
    _rule("cryoet-assistant (journal label, ~/.cryoet-assistant)",
          r"cryoet-assistant", "tomobear-assistant"),
    _rule("other cryoet- names (temporary folders, user agent)",
          r"(?<![A-Za-z0-9_])cryoet-(?=[a-z])", "tomobear-"),
    _rule("other cryoet_ names", r"(?<![A-Za-z0-9_])cryoet_(?=[a-z])", "tomobear_"),
    _rule("command and plugin cryoet",
          r"(?<![A-Za-z0-9_.-])cryoet(?![A-Za-z0-9_-])", "tomobear"),
)

OLD_NAME = re.compile(r"cryoet", re.IGNORECASE)
# Prose names of the field, which no rule is meant to change.
FOREIGN = re.compile(r"cryoET|CryoET")


@dataclass
class FileResult:
    path: str
    text: str
    renamed: Counter[str]
    kept: Counter[str]
    leftovers: list[tuple[int, str]]


def rename_line(line: str, renamed: Counter[str], kept: Counter[str]) -> str:
    """One line with the renames applied outside the kept spans."""

    if MARKER in line:
        if OLD_NAME.search(line):
            kept[f"lines marked '{MARKER}'"] += 1
        return line
    held: list[str] = []

    def hold(rule: Rule):
        def replace(match: re.Match[str]) -> str:
            kept[rule.name] += 1
            held.append(match.group(0))
            return f"\0{len(held) - 1}\0"
        return replace

    for rule in KEEP:
        line = rule.pattern.sub(hold(rule), line)
    for rule in RENAMES:
        line, count = rule.pattern.subn(rule.replacement, line)
        if count:
            renamed[rule.name] += count
    return re.sub(r"\0(\d+)\0", lambda match: held[int(match.group(1))], line)


def leftovers_of(line: str) -> bool:
    """Whether a line still says cryoet outside what is kept on purpose."""

    if MARKER in line:
        return False
    for rule in KEEP:
        line = rule.pattern.sub("", line)
    line = FOREIGN.sub("", line)
    return bool(OLD_NAME.search(line))


# pyproject.toml after the renames: the version, and the old command kept as a second
# name of the same program for the time the transition lasts (docs/tomobear_rename.md).
VERSION = re.compile(r'^version = "[^"]*"$', re.MULTILINE)
COMMAND = re.compile(r'^tomobear = "tomobear\.cli:app"\n', re.MULTILINE)
OLD_COMMAND = ('cryoet = "tomobear.cli:app"  # the command\'s name before TomoBEAR 2.0, '
               f"{MARKER}\n")


def pyproject_after(text: str, renamed: Counter[str]) -> str:
    # Counted only when it changes, so that a renamed clone reports nothing to do.
    version = VERSION.search(text)
    if version and version.group(0) != 'version = "2.0.0"':
        text = text[:version.start()] + 'version = "2.0.0"' + text[version.end():]
        renamed["pyproject.toml: version 2.0.0"] += 1
    if OLD_COMMAND not in text:
        text, count = COMMAND.subn(lambda match: match.group(0) + OLD_COMMAND, text, count=1)
        renamed["pyproject.toml: the old command kept as a second name"] += count
    return text


def rename_text(path: str, text: str) -> FileResult:
    renamed: Counter[str] = Counter()
    kept: Counter[str] = Counter()
    lines = [rename_line(line, renamed, kept) for line in text.splitlines(keepends=True)]
    new = "".join(lines)
    if path == "pyproject.toml":
        new = pyproject_after(new, renamed)
    leftovers = [(number, line.rstrip("\n")) for number, line in
                 enumerate(new.splitlines(), start=1) if leftovers_of(line)]
    return FileResult(path, new, renamed, kept, leftovers)


def skipped(path: str) -> bool:
    return path in SKIPPED_FILES or any(folder.match(path) for folder in SKIPPED_FOLDERS)


def git(*args: str, root: Path = ROOT) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True,
                          capture_output=True, text=True).stdout


def tracked_files(root: Path) -> list[str]:
    listing = git("ls-files", "-s", "-z", root=root).split("\0")
    paths = []
    for entry in listing:
        if not entry:
            continue
        mode, _, rest = entry.partition(" ")
        if mode == "120000":  # a symbolic link: its target is not this file's text
            continue
        paths.append(rest.split("\t", 1)[1])
    return paths


def read_text(path: Path) -> str | None:
    """The file's text, or None for binary files."""

    data = path.read_bytes()
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def survey(root: Path) -> tuple[list[FileResult], list[str]]:
    """Every tracked text file renamed in memory, and the tracked paths that still
    hold the old package folder."""

    results, paths_to_move = [], []
    for path in tracked_files(root):
        if path.startswith(OLD_PACKAGE + "/"):
            paths_to_move.append(path)
        if skipped(path):
            continue
        text = read_text(root / path)
        if text is None or not OLD_NAME.search(text):
            continue
        results.append(rename_text(path, text))
    return results, paths_to_move


def report(results: list[FileResult], paths_to_move: list[str], out=None) -> None:
    out = out or sys.stdout
    renamed: Counter[str] = Counter()
    kept: Counter[str] = Counter()
    for result in results:
        renamed.update(result.renamed)
        kept.update(result.kept)
    changed = [result for result in results if result.renamed]
    print(f"package folder: {len(paths_to_move)} tracked files under {OLD_PACKAGE}"
          + (f" -> {NEW_PACKAGE}" if paths_to_move else " (already moved)"), file=out)
    print(f"text: {sum(renamed.values())} replacements in {len(changed)} files", file=out)
    for name in [rule.name for rule in RENAMES] + sorted(
            name for name in renamed if name.startswith("pyproject.toml")):
        if renamed[name]:
            print(f"  {renamed[name]:6d}  {name}", file=out)
    print("kept on purpose:", file=out)
    for name, count in sorted(kept.items(), key=lambda item: -item[1]):
        print(f"  {count:6d}  {name}", file=out)
    print("not read: " + ", ".join(sorted(SKIPPED_FILES))
          + "; the recorded runs under docs/agent/cases/*/tree/", file=out)
    left = [(result.path, number, line) for result in results
            for number, line in result.leftovers]
    print(f"still saying cryoet after the renames, for a hand to decide: {len(left)}",
          file=out)
    for path, number, line in left:
        print(f"  {path}:{number}: {line.strip()[:160]}", file=out)


def require_clean(root: Path) -> None:
    status = git("status", "--porcelain", "--untracked-files=no", root=root)
    if status.strip():
        sys.exit("uncommitted changes to tracked files; commit or set them aside first:\n"
                 + status)


def apply_move(root: Path) -> None:
    if not (root / OLD_PACKAGE).is_dir():
        sys.exit(f"{OLD_PACKAGE} is not here: the move is done already")
    if (root / NEW_PACKAGE).exists():
        sys.exit(f"{NEW_PACKAGE} exists already")
    git("mv", OLD_PACKAGE, NEW_PACKAGE, root=root)
    print(f"git mv {OLD_PACKAGE} {NEW_PACKAGE}: done, not committed")


def apply_text(root: Path) -> None:
    if (root / OLD_PACKAGE).is_dir():
        sys.exit(f"{OLD_PACKAGE} is still here: run --apply move and commit it first")
    results, _ = survey(root)
    for result in results:
        if result.renamed:
            (root / result.path).write_text(result.text, encoding="utf-8")
    report(results, [])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--apply", choices=("move", "text"),
                        help="make the change in this clone; without it, only report")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.apply:
        require_clean(root)
    if args.apply == "move":
        apply_move(root)
    elif args.apply == "text":
        apply_text(root)
    else:
        report(*survey(root))


if __name__ == "__main__":
    main()
