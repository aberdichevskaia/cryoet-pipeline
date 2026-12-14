#!/usr/bin/env python3
"""A second guard on what the assistant's tools change.

Claude Code runs this, with the call as JSON on stdin, before every Bash call,
every Edit, Write, MultiEdit and NotebookEdit call, and every Read, Grep and
Glob call of a session that scripts/assistant started (assistant/settings.json,
PreToolUse). Codex runs it before every shell command and every apply_patch of a
session that `scripts/assistant --codex` started (assistant/codex/hooks.json),
with the same fields. Exit 2 blocks the call and shows the assistant the message
on stderr. Exit 0 leaves the call to the session's permission rules, except that
in Claude Code it also lets through, without asking the person, a call that only
reads (see "What only reads" below). Codex also runs it when it is about to ask
the person to approve a shell command (PermissionRequest), and there it answers
"allow" for a command that only reads, the same way (see "Codex's questions").

It blocks what the assistant must never do itself, wherever it sits in a command
line, including after `&&`, `|`, `$(`, `env`, `nohup` or `bash -c` (or -lc):

* starting a Slurm job (sbatch, srun, salloc), which would skip the checks and
  the journal of scripts/submit_lanes.py and scripts/submit_recipe.py;
* running a batch script (*.sbatch) directly;
* writing a project's journal.jsonl, which only those two scripts and
  scripts/export_relion.py write;
* running RELION itself: a relion_* program, an export's relion_commands.sh, or
  mpirun/mpiexec, which would compute in this shell. RELION runs in a job on the
  cluster, which scripts/export_relion.py --submit submits;
* running scripts/build_library.py, which writes the reference library;
* running scripts/run_series.py with --execute, which computes in this shell, on a
  login node or in an interactive job;
* a shell with nothing to run (a bare `bash`, or `... | bash`), which reads its
  commands from its input, where this guard never sees them. Codex can start one
  and type into it later;
* changing the reference library (docs/library.md). A command line that names
  the library, or runs inside it, may run only commands that read. An edit of a
  file in the library is refused, whatever the tool;
* a Codex patch (apply_patch, as its own tool or as a shell command) of a file
  the Edit rules of assistant/settings.json deny. Claude Code applies those rules
  itself; Codex has no rules for files, so they are read from there. A patch
  whose files cannot be read is refused.

In a headless Codex run (TOMOBEAR_ASSISTANT_HEADLESS=1, which `scripts/assistant
--codex -p` sets), nobody is there to ask, so it also refuses what a person
would have to approve first: a patch of a file the Edit rules of
assistant/settings.json ask for, and submit_lanes.py, submit_recipe.py or
export_relion.py without --dry-run (submit_recipe.py --list only lists). Claude
Code refuses an ask in a headless run itself; in a Codex session the read-only
sandbox makes the person approve every patch and every submission.

With TOMOBEAR_ASSISTANT_CALL_LOG set, it adds a line for every call it sees to that
file: the call's id, its turn, the tool, its input, and the message it blocked
the call with, if it did. scripts/run_cases.py reads it for a Codex run, whose
own record leaves out the calls Codex refused.

What only reads. Biologists at the December tutorials found the questions
before each command, and the commands themselves, frightening. Of 402 calls that
asked in 245 evaluation runs (to 8 December 2026), at least 341 only read, and
only 34 were one plain command: the rest chained readers (`for ... do grep`,
`cd x; ls`, `$(ls ...)`), which Claude Code cannot prove harmless and so asks
about, or read outside the clone. In a Claude Code session this guard answers
"allow" for a command line in which every command reads (cat, grep, ls, find
without -exec or -delete, sed -n with p, rg without --pre, --hostname-bin or -z,
our show_*.py scripts, squeue and the like, in loops, pipes and substitutions
too), nothing is written but to /dev/null, no variable is set that changes the
code a command loads (PATH, LD_*, DYLD_*, PYTHONPATH, RIPGREP_CONFIG_PATH...),
and no word names a secret place: a dot-folder or dot-file in the home folder
(~/.ssh, ~/.netrc, the clients' logins), a key file, a variable named like a
token, or a search through the home folder or above it. It also
answers "allow" for a Read, Grep or Glob of any such path, so the data folders,
the outputs and the library read without asking. awk counts when its program
runs nothing and writes no file (no system(), no pipe, no print > file), and
Python given its code with -c or in a quoted here-document (`python3 - <<'EOF'`)
when that code imports only modules that compute and read (json, re, glob, csv,
os and sys with their reading names only...), opens files only to read and
calls nothing that runs code; python_code_reads() reads the code to tell. A line
it cannot read, or reads differently from a shell, is left to the rules, which
ask.

Codex's questions. Codex runs a command that its rules (assistant.rules) do not
allow in its read-only sandbox, which reads without asking. But in a Slurm job
on max (an slogin session, where biologists work) the sandbox cannot start:
the job's /tmp lies under a root-only folder, and bwrap cannot make the path
Codex hides from commands (measured with Codex 0.167.2 on 9 December 2026 and
0.177.1 on 11 December). Every command then fails, the model asks to run it
outside the sandbox, and the person is asked about each read ("May I read ...?
The sandbox could not start."). Codex cannot be told "allow" before a command
(its PreToolUse takes only deny), so this guard answers its PermissionRequest
instead: "allow" for a shell command that only reads, as above, which then runs
outside the sandbox as it would in Claude Code; "deny" for a command it blocks;
nothing for the rest, which Codex asks the person about. The assistant's own
skills, in its Codex home, read as any other file. A run, with or without the
person's yes in the chat, still asks there: the chat is read from Claude Code's
transcript only.

It also answers "allow" for the dry run of submit_lanes.py, submit_recipe.py or
export_relion.py in any such line (settings.json allows one alone), and for the
run itself, with --reason, when the person wrote in the chat after its dry run
and the run is the one the dry run showed. The assistant asks for that yes in
words, with the reason the journal will keep; a second question with the
command line, after the person has answered, frightened biologists more than it
protected them. The scripts still run only what their last dry run showed.

Like the permission rules, this is a second layer and not a sandbox: a command
that hides the call (a Python one-liner that runs sbatch, say) gets past it.
Such a command is not on the session's allow list, so the person is asked for
it; under Codex it runs in its read-only sandbox, without the network, or asks
where the sandbox cannot start. The first
layer is the scripts' own checks, and for the library its file permissions,
since a snapshot is written read-only.

Written for the python3 of a login node, which may be old: standard library only,
nothing newer than Python 3.6.
"""

import ast
import fnmatch
import glob
import importlib
import itertools
import json
import os
import re
import shlex
import sys
import types

SLURM_JOBS = {"sbatch", "srun", "salloc"}
# Words that run the command after them: the word after one of these is a
# command too.
WRAPPERS = {
    "env", "nohup", "exec", "time", "nice", "timeout", "xargs", "sudo", "command",
    "builtin", "stdbuf", "setsid", "watch", "eval",
}
SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
# RELION's programs and how they are started: never by the assistant.
RELION_PREFIX = "relion_"
MPI_LAUNCHERS = {"mpirun", "mpiexec"}
# Tokens after which a new command starts. A newline separates commands, as ; does.
SEPARATORS = {
    ";", "&&", "||", "|", "|&", "&", "(", "{", "!", "then", "do", "else", "elif", "\n",
}
# The characters of the shell's operators, and the operators they make, longest
# first. shlex runs neighbouring ones together (`);`, `<(`, `;` and a newline),
# so tokens() splits such a run into its operators.
OPERATOR_CHARS = "();<>|&\n"
OPERATORS = (
    "&>>", "<<<", "&&", "||", ";;", "|&", ">>", ">|", ">&", "&>", "<<", "<&", "<>",
    ";", "|", "&", "(", ")", "<", ">", "\n",
)
REDIRECTS = {">", ">>", ">|", "&>", "&>>"}
# Commands that change any file named in their arguments, and commands that
# change only the last one (their destination).
WRITERS = {"tee", "rm", "mv", "truncate", "dd", "chmod"}
COPIERS = {"cp", "ln", "install", "rsync"}
# What a wrapper takes before the command it runs: options, env's VAR=value, a
# duration (timeout) or a count (nice, watch).
_WRAPPER_ARGUMENT = re.compile(r"^(-.*|[A-Za-z_][A-Za-z0-9_]*=.*|\d+(\.\d+)?[smhd]?)$")
JOURNAL = "journal.jsonl"
_SLURM_WORD = re.compile(r"(?:^|[\s;&|(`])(?:\S*/)?(sbatch|srun|salloc)(?=$|[\s;&|)`])")

# The reference library's folders on the sites; scripts/assistant has the same
# list. A session's own library comes in TOMOBEAR_LIBRARY_ROOT.
LIBRARY_SITES = ("/fast/AG_Kudryashev/cryoet-library",)
LIBRARY_VARIABLES = ("TOMOBEAR_LIBRARY", "TOMOBEAR_LIBRARY_ROOT", "TOMOBEAR_LIBRARY_SNAPSHOT")
# What may run in a command line that names the library: commands that only read.
READERS = {
    "cat", "head", "tail", "grep", "egrep", "fgrep", "zgrep", "ls", "find", "wc", "stat",
    "file", "du", "diff", "cmp", "cut", "tr", "nl", "column", "jq", "readlink", "realpath",
    "basename", "dirname", "cd", "pwd", "echo", "printf", "test", "[", "true", "false",
    "sha256sum", "shasum", "md5sum",
}
# find's actions that run or write something.
FIND_ACTIONS = {
    "-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls",
}
BUILDER = "build_library.py"
FILE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
# The library's own search, which only reads: run as `python3 <it>`, it counts
# as a reader even when its command line names the library. Only this file
# counts, not another script that happens to have its name.
SEARCH = os.path.realpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "search_library.py")
)
# A shell's -c, alone or among other one-letter options (-lc, -ec): the word
# after it is the script the shell runs.
_SHELL_C = re.compile(r"^-[A-Za-z]*c[A-Za-z]*$")
# What a shell takes that runs nothing: its version or its help.
SHELL_INFO = {"--version", "--help"}
# Redirections that give a shell its input, and those that take its output; the
# word after each is a file, not a script for the shell to run.
INPUTS = {"<", "<<", "<<<", "<<-"}
RUNNER = "run_series.py"
EXECUTE = "--execute"
# Codex's tool for edits: its patch comes in tool_input["command"], each file on
# a line of its own. Codex also takes `apply_patch <<'EOF' ...` as a shell
# command and applies it, and then the guard sees it as a shell command.
PATCH_TOOL = "apply_patch"
_PATCH_FILE = re.compile(
    r"^[ \t]*\*\*\* (?:Add File|Update File|Delete File|Move to):[ \t]*(.*?)[ \t\r]*$",
    re.MULTILINE,
)
_PATCH_COMMAND = re.compile(r"(?:^|[\s;&|(])(?:\S*/)?apply_?patch\b")
REPOSITORY = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
# The client rules that Claude Code reads; the guard reads their Edit rules for
# Codex's patches.
SETTINGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")
# A run that asks nobody: `scripts/assistant --codex -p`.
HEADLESS = "TOMOBEAR_ASSISTANT_HEADLESS"
# Where to note every call, for scripts/run_cases.py.
CALL_LOG = "TOMOBEAR_ASSISTANT_CALL_LOG"
# The hook Codex runs when it is about to ask the person to approve a call.
PERMISSION_REQUEST = "PermissionRequest"
# The scripts that submit, or export with the journal, unless given --dry-run.
SUBMITTERS = {"submit_lanes.py", "submit_recipe.py", "export_relion.py"}
DRY_RUN = "--dry-run"


def tokens(command):
    """A command line's words and operators, quotes taken off. A newline is an
    operator of its own, since it ends a command, and # starts no comment: shlex
    would drop the rest of the line after the # of `ls a#b; sbatch x`, where a
    shell reads a word and then a second command."""
    lexer = shlex.shlex(
        without_heredocs(command), posix=True, punctuation_chars=OPERATOR_CHARS
    )
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    lexer.commenters = ""
    words = []
    for word in lexer:
        if word and all(char in OPERATOR_CHARS for char in word):
            words.extend(operators(word))
        else:
            words.append(word)
    return words


_HEREDOC = re.compile(r"<<(-?)[ \t]*(?:'([^'\n]*)'|\"([^\"\n]*)\"|\\?([^\s;&|<>()'\"]+))")


def without_heredocs(command):
    """The command line without the lines of its here-documents, which are the
    input of a command, not commands: a patch given to apply_patch, say. Only a
    `<<` outside quotes starts one, and only one that ends on its own line is
    taken out; a line that does not end it is left whole."""
    spans = heredoc_spans(command)
    if not spans:
        return command
    kept, at = [], 0
    for _, start, end in spans:
        kept.append(command[at:start])
        at = end
    kept.append(command[at:])
    return "".join(kept)


def heredoc_spans(command):
    """Each here-document a command line starts outside quotes: the match of its
    `<<`, where its lines start and where the line after its delimiter's starts.
    None when one never ends, or a `<<` starts none. `<<<` gives a word, not
    lines: `cat <<< x` followed by `sbatch job` on the next line runs both."""
    spans, pending, quote, i = [], [], None, 0
    while i < len(command):
        char = command[i]
        if quote == "'":
            quote = None if char == "'" else quote
        elif char == "\\":
            i += 2
            continue
        elif char in "'\"" and quote in (None, char):
            quote = None if quote else char
        elif quote is None and command.startswith("<<<", i):
            i += 3
            continue
        elif quote is None and command.startswith("<<", i):
            match = _HEREDOC.match(command, i)
            if match is None:
                return None
            pending.append(match)
            i = match.end()
            continue
        elif quote is None and char == "\n" and pending:
            end = i + 1
            for match in pending:
                delimiter = next(one for one in match.groups()[1:] if one is not None)
                start = end
                end = heredoc_end(command, start, delimiter, bool(match.group(1)))
                if end is None:
                    return None
                spans.append((match, start, end))
            pending, i = [], end
            continue
        i += 1
    return None if pending else spans


def heredoc_end(command, start, delimiter, tabs):
    """Where the line after a here-document's last line starts, or None."""
    at = start
    while at <= len(command):
        newline = command.find("\n", at)
        line = command[at:] if newline == -1 else command[at:newline]
        if (line.lstrip("\t") if tabs else line) == delimiter:
            return len(command) if newline == -1 else newline + 1
        if newline == -1:
            return None
        at = newline + 1
    return None


def operators(run):
    """A run of operator characters, split into the shell's operators."""
    found = []
    while run:
        operator = next(one for one in OPERATORS if run.startswith(one))
        found.append(operator)
        run = run[len(operator):]
    return found


def substitutions(command):
    """The commands that `$(...)`, backquotes, `<(...)` and `>(...)` run inside a
    command line, inside double quotes too, where tokens() sees one word; and the
    line with each of them replaced by the word SUBSTITUTED. None for a line where
    one does not close, or that does arithmetic with `$((`."""
    outer, inner = [], []
    quote = None
    i = 0
    while i < len(command):
        char = command[i]
        if quote == "'":
            if char == "'":
                quote = None
            outer.append(char)
            i += 1
            continue
        if char == "\\":
            outer.append(command[i:i + 2])
            i += 2
            continue
        if char == "'" and quote is None:
            quote = "'"
        elif char == '"':
            quote = None if quote == '"' else '"'
        elif char == "`":
            end = command.find("`", i + 1)
            while end != -1 and command[end - 1] == "\\":
                end = command.find("`", end + 1)
            if end == -1:
                return None
            inner.append(command[i + 1:end])
            outer.append(SUBSTITUTED)
            i = end + 1
            continue
        elif command.startswith(("$(", "<(", ">("), i) and not (
            char != "$" and quote == '"'
        ):
            if command.startswith("$((", i):
                return None
            end = closing(command, i + 2)
            if end is None:
                return None
            inner.append(command[i + 2:end])
            outer.append(SUBSTITUTED if char == "$" else " " + SUBSTITUTED + " ")
            i = end + 1
            continue
        outer.append(char)
        i += 1
    return "".join(outer), inner


def closing(command, start):
    """Where the parenthesis that closes the one before command[start] stands."""
    depth, quote, i = 1, None, start
    while i < len(command):
        char = command[i]
        if quote:
            if char == "\\" and quote == '"':
                i += 2
                continue
            if char == quote:
                quote = None
        elif char == "\\":
            i += 2
            continue
        elif char in "'\"":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


SUBSTITUTED = "__substituted__"


def problem(command, depth=0):
    """Why the command must not run, or None."""
    found = substitutions(command)
    if found is not None and depth < 3:
        for inner in found[1]:
            inside = problem(inner, depth + 1)
            if inside:
                return inside
    try:
        words = tokens(command)
    except ValueError:
        # Quotes that do not close: read the raw text for a Slurm command instead.
        match = _SLURM_WORD.search(command)
        if match:
            return slurm_message(match.group(1))
        return None

    starts = True  # whether the next word is in command position
    previous = None
    i = 0
    while i < len(words):
        word = words[i]
        if word.startswith("`"):
            word, starts = word.lstrip("`"), True
        if word in SEPARATORS:
            starts, previous = True, word
            i += 1
            continue
        if previous in REDIRECTS and JOURNAL in word:
            return journal_message()
        if starts:
            name = os.path.basename(word)
            if "=" in word and not word.startswith("-") and previous not in WRAPPERS:
                # VAR=value before the command
                previous = word
                i += 1
                continue
            if name in SLURM_JOBS:
                return slurm_message(name)
            if name.endswith(".sbatch"):
                return batch_message(word)
            if name.startswith(RELION_PREFIX) or name in MPI_LAUNCHERS:
                return relion_message(name)
            if name in WRAPPERS:
                previous = name
                i += 1
                options = []
                while i < len(words) and _WRAPPER_ARGUMENT.match(words[i]):
                    options.append(words[i])
                    i += 1
                # `command -v` and `command -V` only say what a name is: the name
                # after them is not run.
                if name == "command" and any(
                    option.startswith("-") and ("v" in option or "V" in option)
                    for option in options
                ):
                    starts = False
                continue
            if name in SHELLS or name in ("source", "."):
                rest = words[i + 1:]
                script = shell_script(rest)
                if script is not None and depth < 3:
                    found = problem(script, depth + 1)
                    if found:
                        return found
                if name in SHELLS and runs_its_input(words, i):
                    return input_shell_message(name)
                operands = [one for one in rest if not one.startswith("-")]
                if operands and os.path.basename(operands[0]).endswith(".sbatch"):
                    return batch_message(operands[0])
                if operands and os.path.basename(operands[0]).startswith(RELION_PREFIX):
                    return relion_message(os.path.basename(operands[0]))
            end = next(
                (j for j in range(i + 1, len(words)) if words[j] in SEPARATORS), len(words)
            )
            arguments = [one for one in words[i + 1:end] if one not in REDIRECTS]
            in_place = name in ("sed", "perl") and any(one.startswith("-i") for one in arguments)
            if name in WRITERS or in_place:
                if any(JOURNAL in one for one in arguments):
                    return journal_message()
            elif name in COPIERS and arguments and JOURNAL in arguments[-1]:
                return journal_message()
            starts = False
        previous = word
        i += 1
    return None


def shell_script(rest):
    """The script a shell runs with -c (or -lc, -ec and the like), or None."""
    for at, word in enumerate(rest):
        if _SHELL_C.match(word):
            return rest[at + 1] if at + 1 < len(rest) else ""
    return None


def runs_its_input(words, at):
    """Whether the shell at words[at] has nothing to run but what comes on its
    input: no -c, no script file, nor only its version or help. Its input may be
    a pipe, a redirection, a here-document or a terminal that Codex types into
    later; the guard sees none of it."""
    j = at + 1
    while j < len(words) and words[j] not in SEPARATORS:
        word = words[j]
        if word in INPUTS:
            return True
        if word in REDIRECTS:
            j += 2
            continue
        if word in SHELL_INFO or _SHELL_C.match(word):
            return False
        if word in ("-o", "-O", "+o", "+O", "--rcfile", "--init-file"):
            j += 2
            continue
        if not word.startswith(("-", "+")):
            return False
        j += 1
    return True


def input_shell_message(name):
    return (
        f"`{name}` with nothing to run reads its commands from its input, which this "
        "guard never sees. Run the command itself, or the script as `bash <file>`."
    )


def slurm_message(name):
    return (
        f"`{name}` would start a Slurm job without the pipeline's checks and journal. "
        "Submit a lane with scripts/submit_lanes.py, or a recipe with "
        "scripts/submit_recipe.py: dry run, show it, and submit after an explicit yes."
    )


def batch_message(path):
    return (
        f"{path} is a batch script; it is never run directly. A lane goes through "
        "scripts/submit_lanes.py, and a recipe through scripts/submit_recipe.py."
    )


def journal_message():
    return (
        "a project's journal.jsonl is written by scripts/submit_lanes.py, "
        "scripts/submit_recipe.py and scripts/export_relion.py only. Read it, but never "
        "change it."
    )


def relion_message(name):
    return (
        f"`{name}` would run RELION here, in this shell (a login node or an interactive "
        "job). RELION runs in a job on the cluster: submit the export's relion_commands.sh "
        "with scripts/export_relion.py --submit <export folder> --config <lane config>, "
        "after its dry run and the person's yes."
    )


def commands_in(command, depth=0):
    """Every command a line runs, as (its name, the words after it up to the
    next separator), the commands of a `bash -c` script among them. None for a
    line that cannot be read, such as one with a quote that does not close."""
    try:
        words = tokens(command)
    except ValueError:
        return None
    found = []
    # The commands inside a substitution in double quotes, which tokens() keeps
    # in one word; those outside quotes come again below, which does no harm.
    split = substitutions(command)
    if split is not None and depth < 3:
        for inner in split[1]:
            inside = commands_in(inner, depth + 1)
            if inside is None:
                return None
            found.extend(inside)
    starts, previous, i = True, None, 0
    while i < len(words):
        word = words[i]
        if word.startswith("`"):
            word, starts = word.lstrip("`"), True
        if word in SEPARATORS:
            starts, previous = True, word
            i += 1
            continue
        if not starts or ("=" in word and not word.startswith("-") and previous not in WRAPPERS):
            previous = word
            i += 1
            continue
        name = os.path.basename(word)
        if name in WRAPPERS:
            previous = name
            i += 1
            while i < len(words) and _WRAPPER_ARGUMENT.match(words[i]):
                i += 1
            continue
        end = i + 1
        while end < len(words) and words[end] not in SEPARATORS and not words[end].startswith("`"):
            end += 1
        rest = words[i + 1:end]
        found.append((name, rest))
        script = shell_script(rest) if name in SHELLS else None
        if script is not None and depth < 3:
            inner = commands_in(script, depth + 1)
            if inner is None:
                return None
            found.extend(inner)
        starts, previous, i = False, word, end
    return found


def builder_problem(command):
    """scripts/build_library.py run in any form: it writes the library."""
    commands = commands_in(command)
    if commands is None:
        return builder_message() if re.search(r"\bbuild_library\.py\b", command) else None
    for name, rest in commands:
        script = name
        if name.startswith("python"):
            script = next((one for one in rest if not one.startswith("-")), "")
        if os.path.basename(script) == BUILDER:
            return builder_message()
    return None


def builder_message():
    return (
        "scripts/build_library.py writes the reference library. The person builds "
        "it; the assistant only reads it."
    )


def runner_problem(command):
    """scripts/run_series.py with --execute, in any form. argparse takes any
    beginning of an option for it (--exe, say), and --execute is its only option
    that starts with --e."""
    commands = commands_in(command)
    if commands is None:
        return runner_message() if re.search(r"\brun_series\.py\b.*\s--e", command) else None
    for name, rest in commands:
        script, arguments = name, rest
        if name.startswith("python"):
            at = next((k for k, one in enumerate(rest) if not one.startswith("-")), None)
            if at is None:
                continue
            script, arguments = rest[at], rest[at + 1:]
        if os.path.basename(script) != RUNNER:
            continue
        for one in arguments:
            option = one.split("=", 1)[0]
            if len(option) > 2 and EXECUTE.startswith(option):
                return runner_message()
    return None


def runner_message():
    return (
        "scripts/run_series.py --execute would run pipeline steps here, in this shell (a "
        "login node or an interactive job). Without --execute it prints them; a run goes "
        "to the cluster through "
        "scripts/submit_lanes.py."
    )


def patch_paths(patch):
    """The files a Codex patch adds, changes, deletes or moves to."""
    return [path for path in _PATCH_FILE.findall(patch) if path]


def edit_rules(kind):
    """The Edit rules assistant/settings.json lists under kind ("deny" or "ask"),
    as written inside Edit(...), or None when the file cannot be read."""
    try:
        with open(SETTINGS) as handle:
            listed = json.load(handle)["permissions"][kind]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return [
        rule[len("Edit("):-1]
        for rule in listed
        if rule.startswith("Edit(") and rule.endswith(")")
    ]


def denied_edits():
    """The Edit rules assistant/settings.json denies, or None."""
    return edit_rules("deny")


def _match(pattern, parts):
    """Whether path parts match pattern parts: ** is any number of folders, and
    each other part a name with * and ? in it."""
    if not pattern:
        return not parts
    if pattern[0] == "**":
        return any(_match(pattern[1:], parts[k:]) for k in range(len(parts) + 1))
    return (
        bool(parts)
        and fnmatch.fnmatchcase(parts[0], pattern[0])
        and _match(pattern[1:], parts[1:])
    )


def rule_matches(rule, path):
    """Whether the Edit rule (as Claude Code reads it) names the file at path, an
    absolute, resolved path. //x is the absolute path /x; ~/x is in the home
    folder; /x is next to settings.json; anything else is in the repository,
    where the assistant runs. A rule that starts with ** names the file wherever
    the rest of it matches."""
    if rule.startswith("//"):
        base, pattern = os.sep, rule[2:]
    elif rule.startswith("~/"):
        base, pattern = os.path.expanduser("~"), rule[2:]
    elif rule.startswith("/"):
        base, pattern = os.path.dirname(SETTINGS), rule[1:]
    else:
        base, pattern = REPOSITORY, rule[2:] if rule.startswith("./") else rule
    parts = [one for one in pattern.split("/") if one]
    if parts and parts[0] == "**":
        return _match(parts, [one for one in path.split(os.sep) if one])
    base = os.path.realpath(base)
    if not inside(path, {base}):
        return False
    return _match(parts, [one for one in os.path.relpath(path, base).split(os.sep) if one])


def library_file_message(path):
    return (
        f"{path} is in the reference library, which is read-only (docs/library.md): "
        "no tool edits it."
    )


def patch_problem(patch, cwd, environ):
    """A Codex patch that changes a file in the library, or a file the Edit rules
    of assistant/settings.json deny; and a patch whose files cannot be read."""
    if not isinstance(patch, str):
        return (
            "this patch came in a form the guard cannot read, so it cannot tell "
            "which files it changes."
        )
    paths = patch_paths(patch)
    if not paths:
        return (
            "the guard cannot tell which files this patch changes, so it does not "
            "let it through."
        )
    rules = denied_edits()
    asked = edit_rules("ask") if environ.get(HEADLESS) == "1" else []
    if rules is None or asked is None:
        return "assistant/settings.json cannot be read, so the guard cannot check this patch."
    roots = library_roots(environ)
    resolved = [os.path.realpath(os.path.join(cwd, os.path.expanduser(path))) for path in paths]
    for path, where in zip(paths, resolved):
        if inside(where, roots):
            return library_file_message(path)
        rule = next((one for one in rules if rule_matches(one, where)), None)
        if rule is not None:
            return (
                f"{path} is not the assistant's to change: assistant/settings.json denies "
                f"Edit({rule})."
            )
    for path, where in zip(paths, resolved):
        rule = next((one for one in asked if rule_matches(one, where)), None)
        if rule is not None:
            return (
                f"the person has not approved this edit of {path} (assistant/settings.json "
                f"asks before Edit({rule}))."
            )
    return None


def submission_problem(command, environ):
    """In a run that asks nobody: a submitting script run without --dry-run, which
    the person approves first. submit_recipe.py --list only lists."""
    if environ.get(HEADLESS) != "1":
        return None
    commands = commands_in(command)
    if commands is None:
        found = re.search(r"\b(?:submit_lanes|submit_recipe|export_relion)\.py\b", command)
        if found and DRY_RUN not in command.split():
            return submission_message(found.group(0))
        return None
    for name, rest in commands:
        script, arguments = name, rest
        if name.startswith("python"):
            at = next((k for k, one in enumerate(rest) if not one.startswith("-")), None)
            if at is None:
                continue
            script, arguments = rest[at], rest[at + 1:]
        base = os.path.basename(script)
        if base not in SUBMITTERS or DRY_RUN in arguments:
            continue
        if base == "submit_recipe.py" and "--list" in arguments:
            continue
        return submission_message(base)
    return None


def submission_message(name):
    return f"the person has not approved running {name} without --dry-run, which submits."


def shell_patch_problem(command, cwd, environ):
    """A patch given to apply_patch as a shell command, which Codex applies itself."""
    if "*** Begin Patch" not in command or not _PATCH_COMMAND.search(command):
        return None
    return patch_problem(command, cwd, environ)


def library_roots(environ):
    """The folders that hold the library, as named and as resolved."""
    named = [environ.get(name) for name in ("TOMOBEAR_LIBRARY", "TOMOBEAR_LIBRARY_ROOT")]
    roots = set()
    for one in named + list(LIBRARY_SITES):
        if one and one != "none":
            for form in (os.path.normpath(one), os.path.realpath(one)):
                if form != os.sep:
                    roots.add(form)
    return roots


def inside(path, roots):
    return any(path == root or path.startswith(root.rstrip(os.sep) + os.sep) for root in roots)


def resolve(word, cwd):
    return os.path.realpath(os.path.join(cwd, os.path.expanduser(os.path.expandvars(word))))


def names_library(command, cwd, roots):
    """Whether a command line names the library or runs inside it. Read from its
    text, its variables, and each word as the path it resolves to: globs
    expanded, links followed, a relative path taken from the call's folder."""
    if inside(os.path.realpath(cwd), roots):
        return True
    if any(root in command for root in roots):
        return True
    if any("$" + name in command or "${" + name in command for name in LIBRARY_VARIABLES):
        return True
    try:
        words = tokens(command)
    except ValueError:
        return False
    for word in words:
        word = word.strip("`")
        if not word or word in SEPARATORS:
            continue
        if any(char in word for char in "*?["):
            paths = glob.glob(os.path.join(cwd, os.path.expanduser(word))) or [resolve(word, cwd)]
        else:
            paths = [resolve(word, cwd)]
        if any(inside(os.path.realpath(path), roots) for path in paths):
            return True
    return False


def library_problem(command, cwd, environ):
    """A command line that names the library and does more than read it."""
    roots = library_roots(environ)
    if not names_library(command, cwd, roots):
        return None
    commands = commands_in(command)
    if commands is None:
        return library_message("a command line that cannot be read")
    for name, rest in commands:
        if name not in READERS and not runs_search(name, rest, cwd):
            return library_message(f"`{name}`")
        if name == "find":
            action = next((one for one in rest if one in FIND_ACTIONS), None)
            if action:
                return library_message(f"`find {action}`")
        for at, one in enumerate(rest[:-1]):
            if one in REDIRECTS and inside(resolve(rest[at + 1], cwd), roots):
                return library_message("writing to " + rest[at + 1])
    return None


# Python's options that change nothing about which code runs.
QUIET_FLAGS = {"-I", "-u", "-B", "-E", "-s", "-S", "-O", "-OO", "-q", "-b", "-bb", "-P"}


def runs_search(name, rest, cwd):
    """Whether a command is Python running scripts/search_library.py, this
    repository's own, with no option before it that runs other code (-c, -m)."""
    if not name.startswith("python"):
        return False
    words = list(rest)
    while words and words[0] in QUIET_FLAGS:
        words.pop(0)
    return bool(words) and not words[0].startswith("-") and resolve(words[0], cwd) == SEARCH


def library_message(what):
    return (
        what + " in a command line that names the reference library, which is read-only "
        "(docs/library.md). Search it with scripts/search_library.py and read it with "
        "Read, or with cat, head, grep, ls and find; never write, move or delete anything in it."
    )


# --- What only reads -------------------------------------------------------------

# Commands that read and write nothing, whatever their arguments, but for the
# few that command_reads() checks further. READERS are those the library allows.
# Not here: awk, which awk_reads() checks, tee, tree (-o), xxd (-r), env and set
# (they print every variable), sleep and watch (they wait).
READ_COMMANDS = READERS | {
    "sort", "uniq", "comm", "paste", "join", "fold", "rev", "od", "hexdump", "strings",
    "seq", "date", "whoami", "id", "groups", "uname", "nproc", "free", "which", "type",
    "printenv", "sed", "zcat", "squeue", "sacct", "sinfo", "scontrol", "tomobear", "df", "md5",
    "hostname", "read", "rg",
}
# ripgrep's options that run another program: --pre COMMAND on every file,
# --hostname-bin COMMAND for its links, -z/--search-zip a decompressor.
RG_RUNS = ("--pre", "--hostname-bin", "--search-zip")
# Variables that change which code a command loads or runs, set before it on the
# line (`PATH=x ls`, `LD_PRELOAD=x cat`): a reader then runs what the variable names.
LOADER_VARIABLES = {
    "PATH", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE", "RIPGREP_CONFIG_PATH",
    "BASH_ENV", "ENV", "AWKPATH", "GCONV_PATH", "PERL5LIB", "PERL5OPT", "IFS",
}
LOADER_PREFIXES = ("LD_", "DYLD_")
# The pipeline's scripts that only read: those the allow rules of settings.json
# name, but the dry runs, which write the journal.
READ_SCRIPTS = {
    "show_project.py", "show_failure.py", "show_series.py", "show_folder.py",
    "show_tilts.py", "show_imports.py", "show_empiar.py", "show_emdb.py", "show_setup.py",
    "show_mra.py", "show_relion.py", "search_library.py", "run_series.py",
}
PYTHON_NAME = re.compile(r"^python(\d+(\.\d+)?)?$")
# Words before a command that run it and change nothing themselves.
QUIET_WRAPPERS = {"time", "nice", "timeout", "stdbuf", "xargs"}
# Words in command position that keep it there, and those that end a compound.
KEYWORDS = {"if", "then", "else", "elif", "do", "while", "until", "!", "{", "time"}
ENDS = {"done", "fi", "}"}
REDIRECTIONS = {">", ">>", ">|", "&>", "&>>", ">&", "<&", "<", "<>", "<<<"}
WRITING_REDIRECTIONS = {">", ">>", ">|", "&>", "&>>", "<>"}
QUIET_TARGETS = {"/dev/null", "/dev/stdout", "/dev/stderr"}
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
# What holds a login, a key or a token, wherever it is, and variables named so.
SECRET_NAMES = {
    ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".netrc", ".git-credentials",
    ".pgpass", ".password-store", ".codex", ".claude", ".claude.json",
    "auth.json", ".credentials.json", "environ",
    # The assistant's own home under both names (docs/tomobear_rename.md). rename: keep
    ".tomobear-assistant", ".cryoet-assistant",  # rename: keep
}
_SECRET_FILE = re.compile(r"^(id_(rsa|dsa|ecdsa|ed25519)\b.*|.*\.(pem|key|p12|pfx|kdbx))$")
_SECRET_WORD = r"[A-Za-z0-9_]*(KEY|TOKEN|SECRET|PASSW|CREDENTIAL|COOKIE|AUTH)"
_SECRET_VARIABLE = re.compile(r"\$\{?" + _SECRET_WORD, re.IGNORECASE)
_SECRET_NAME = re.compile("^" + _SECRET_WORD, re.IGNORECASE)
# A variable named by another one: ${!name} in bash, ${(P)name} in zsh.
_INDIRECT = re.compile(r"\$\{(!|\([^)]*P)")
# What Claude Code is told for a call that only reads.
ALLOW = {
    "hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "allow",
        "permissionDecisionReason": "only reads, or runs what the person answered "
                                    "(assistant/guard.py)",
    }
}


def reads_only(command, cwd, depth=0, own=(), stdin_code=None, answered=None):
    """Whether every command of a line only reads, writes nothing but to
    /dev/null, and names no secret place (private_word); or is a dry run of the
    scripts that submit, which settings.json allows on its own, or the run
    whose dry run the person answered (`answered`, from answered_dry_runs()).
    Anything this cannot read the way a shell does counts as not only reading:
    arithmetic, `case`, functions, a command named by a path, a `cd` to where it
    cannot tell, a here-document but the code of one Python. `own` are folders
    read freely although they are secret places: the session's own saved tool
    output. `stdin_code` is that Python's code, which STDIN_PYTHON stands for."""
    if depth > 3 or not command.strip():
        return False
    if _SECRET_VARIABLE.search(command) or _INDIRECT.search(command):
        return False
    spans = heredoc_spans(command)
    if spans is None:
        return False
    if spans:
        split = python_heredoc(command, spans)
        if split is None or stdin_code is not None:
            return False
        line, code = split
        return reads_only(line, cwd, depth + 1, own, code, answered)
    split = substitutions(command)
    if split is None:
        return False
    outer, inner = split
    if not all(reads_only(one, cwd, depth + 1, own) for one in inner):
        return False
    try:
        words = tokens(outer)
    except ValueError:
        return False
    homes = home_folders()
    # Variables this line sets to a plain word on their own (`d=outputs/x;`),
    # put into the words after them; a variable set as a command's prefix
    # (`d=x cat $d`) holds its old value in that command, so it is not kept.
    assigned = {}

    def private(word, where):
        return private_word(shell_values(word, assigned), where, homes, own)

    here, starts, i = cwd, True, 0
    while i < len(words):
        word = words[i]
        if word in SEPARATORS or word in ("(", ")"):
            starts = word != ")"
            i += 1
            continue
        if word in REDIRECTIONS:
            if i + 1 >= len(words):
                return False
            target = words[i + 1]
            if word in WRITING_REDIRECTIONS and target not in QUIET_TARGETS:
                return False
            if word == ">&" and not (target.isdigit() or target == "-" or target in QUIET_TARGETS):
                return False
            if word in ("<", "<>") and private(target, here):
                return False
            i += 2
            continue
        if not starts:
            if private(word, here):
                return False
            i += 1
            continue
        if word in KEYWORDS:
            i += 1
            continue
        if word in ENDS:
            starts, i = False, i + 1
            continue
        if word == "for":
            # for NAME in WORDS: the words are read below as arguments.
            i += 2
            if i < len(words) and words[i] == "in":
                i += 1
            starts = False
            continue
        if _ASSIGNMENT.match(word):
            name, value = word.split("=", 1)
            if loader_variable(name):
                return False
            if private(value, here):
                return False
            if i + 1 == len(words) or words[i + 1] in SEPARATORS:
                value = shell_values(value, assigned)
                if any(char in value for char in "$`") or SUBSTITUTED in value:
                    assigned.pop(name, None)
                else:
                    assigned[name] = value
            i += 1
            continue
        if word in QUIET_WRAPPERS:
            i += 1
            while i < len(words) and _WRAPPER_ARGUMENT.match(words[i]):
                i += 1
            continue
        if word == "command":
            i += 1
            options = []
            while i < len(words) and words[i].startswith("-"):
                options.append(words[i])
                i += 1
            # `command -v NAME` names what NAME is and runs nothing.
            starts = not any("v" in one or "V" in one for one in options)
            continue
        end = i + 1
        while end < len(words) and words[end] not in SEPARATORS and words[end] not in ("(", ")"):
            end += 1
        rest = arguments(words[i + 1:end])
        if not command_reads(word, rest, here, depth, own, stdin_code, answered):
            return False
        if word == "cd":
            if private(rest[0], here):
                return False
            here = resolve(rest[0], here)
        starts, i = False, i + 1
    return True


def arguments(words):
    """A command's words without its redirections and their targets."""
    kept, i = [], 0
    while i < len(words):
        if words[i] in REDIRECTIONS:
            i += 2
            continue
        if words[i].isdigit() and i + 1 < len(words) and words[i + 1] in REDIRECTIONS:
            i += 1
            continue
        kept.append(words[i])
        i += 1
    return kept


def command_reads(name, rest, here, depth, own, stdin_code=None, answered=None):
    """Whether a command with these arguments only reads."""
    if "/" in name or name == SUBSTITUTED:
        return False
    if name == STDIN_PYTHON:
        return stdin_code is not None and python_code_reads(stdin_code, here, own)
    if PYTHON_NAME.match(name):
        return python_reads(rest, here, own, answered)
    if name in SHELLS:
        script = shell_script(rest)
        return script is not None and reads_only(script, here, depth + 1, own)
    if name in AWKS:
        return awk_reads(rest, here, own)
    if name not in READ_COMMANDS:
        return False
    singles = [one for one in rest if one.startswith("-") and not one.startswith("--")]
    operands = [one for one in rest if not one.startswith("-")]
    if name == "cd":
        if len(operands) > 1 or "-" in rest:
            return False
        if not operands:
            return False  # home, where a relative path reaches the secrets
        target = os.path.expandvars(os.path.expanduser(operands[0]))
        return "$" not in target and SUBSTITUTED not in target
    if name == "find":
        return not any(one in FIND_ACTIONS for one in rest)
    if name == "sed":
        return sed_reads(rest)
    if name == "sort":
        return not any(
            "o" in one[1:] or one.startswith(("--output", "--compress-program"))
            for one in singles + [one for one in rest if one.startswith("--")]
        )
    if name == "uniq":
        return len(operands) <= 1
    if name == "tail":
        return not any(
            one.startswith("--follow") or one == "--retry" for one in rest
        ) and not any(("f" in one or "F" in one) for one in singles)
    if name == "file":
        return not any("C" in one for one in singles)
    if name == "printenv":
        return bool(operands) and not any(_SECRET_NAME.match(one) for one in operands)
    if name == "hostname":
        return not operands
    if name == "scontrol":
        return bool(operands) and operands[0] == "show"
    if name == "tomobear":
        return "--help" in rest or "-h" in rest
    if name == "rg":
        return not any(one.startswith(RG_RUNS) for one in rest) and not any(
            "z" in one for one in singles
        )
    if name == "read":
        # `read PATH <<< x` sets the variable as an assignment would.
        return not any(loader_variable(one) for one in operands)
    if name == "printf":
        return not any(one.startswith("-v") for one in singles)
    return True


def loader_variable(name):
    """Whether a variable changes which code a command loads or runs."""
    return name in LOADER_VARIABLES or name.startswith(LOADER_PREFIXES)


_SED_ADDRESS = re.compile(
    r"^\s*(\d+|\$|/(?:[^/\\]|\\.)*/)(\s*,\s*(\d+|\$|\+\d+|/(?:[^/\\]|\\.)*/))?\s*"
)


def sed_command_reads(part):
    """One sed command that prints, quits, deletes from its output or
    substitutes, with an address or none: `1,40p`, `/^#/d`, `s#a#b#g`. A
    substitution's flags may not write (w) or run (e) anything."""
    match = _SED_ADDRESS.match(part)
    command = (part[match.end():] if match else part).strip()
    if command in ("p", "q", "=", "d"):
        return True
    if len(command) < 2 or command[0] != "s" or command[1].isalnum() or command[1] in "\\ \n":
        return False
    delimiter, pieces, piece, i = command[1], [], "", 2
    while i < len(command) and len(pieces) < 2:
        char = command[i]
        if char == "\\":
            piece += command[i:i + 2]
            i += 2
            continue
        if char == delimiter:
            pieces.append(piece)
            piece = ""
        else:
            piece += char
        i += 1
    return len(pieces) == 2 and all(flag in "gpI0123456789" for flag in command[i:])


def sed_reads(rest):
    """sed printing lines or substitutions to its output: no -i, no script file,
    and no command that writes (w) or runs (e) anything."""
    scripts, i, given = [], 0, False
    while i < len(rest):
        one = rest[i]
        if one in ("-e", "--expression"):
            if i + 1 >= len(rest):
                return False
            scripts.append(rest[i + 1])
            given, i = True, i + 2
            continue
        if one.startswith("--expression="):
            scripts.append(one.split("=", 1)[1])
            given, i = True, i + 1
            continue
        if one.startswith("-"):
            if one.startswith("--"):
                if one not in ("--quiet", "--silent", "--regexp-extended", "--posix"):
                    return False
            elif any(char not in "nErsuz" for char in one[1:]):
                return False
            i += 1
            continue
        if not given:
            scripts.append(one)
            given = True
        i += 1
    if not scripts:
        return False
    return all(
        sed_command_reads(part) for script in scripts for part in script.split(";") if part.strip()
    )


def python_reads(rest, here, own=(), answered=None):
    """Python running code given with -c that only reads (python_code_reads),
    one of this repository's scripts that only read, any of its scripts with
    --help alone, json.tool printing one file, a dry run of a script that
    submits, or its run with --reason after the person answered its dry run."""
    words = list(rest)
    while words and words[0] in QUIET_FLAGS:
        words.pop(0)
    if words[:2] == ["-m", "json.tool"]:
        return len([one for one in words[2:] if not one.startswith("-")]) <= 1
    if words[:1] == ["-c"]:
        # In double quotes the shell would put a variable's value into the code.
        return (
            len(words) > 1
            and not any(char in words[1] for char in "$`")
            and SUBSTITUTED not in words[1]
            and python_code_reads(words[1], here, own)
        )
    if not words or words[0].startswith("-"):
        return False
    script = resolve(words[0], here)
    if os.path.dirname(script) != os.path.join(REPOSITORY, "scripts"):
        return False
    after, name = words[1:], os.path.basename(script)
    if name in READ_SCRIPTS:
        return not any(one.startswith("--e") for one in after)
    if name in SUBMITTERS:
        if DRY_RUN in after or after in (["--help"], ["-h"]):
            return True
        if name == "submit_recipe.py" and after == ["--list"]:
            return True
        has_reason = any(one == "--reason" or one.startswith("--reason=") for one in after)
        return has_reason and (answered or {}).get(name) == run_key(after)
    return after in (["--help"], ["-h"])


# The word python_heredoc() puts where a Python reads its code from a
# here-document, so that reads_only() checks that code where the Python runs.
STDIN_PYTHON = "__python_reads_its_here_document__"
# Its words after `-` are sys.argv: `python3 -I - a.json "$d/b.star" <<'EOF'`. A
# word holds plain characters, variables by their names and quoted parts that run
# nothing: '...' as it is, "..." with variables only; reads_only() checks each.
_ARGV_VARIABLE = r"\$(?:[A-Za-z_][A-Za-z0-9_]*|\{[A-Za-z_][A-Za-z0-9_]*\})"
_ARGV_WORD = (
    r"(?:[^\s;&|<>()'\"`$\\]|" + _ARGV_VARIABLE + r"|'[^']*'|\"(?:[^\"`$\\]|"
    + _ARGV_VARIABLE + r")*\")+"
)
_PYTHON_STDIN = re.compile(
    r"(?:^|(?<=[\s;&|(]))python(?:\d+(?:\.\d+)?)?(?:[ \t]+-[IuBEsSOqbP]+)*"
    r"(?:[ \t]+-(?P<argv>(?:[ \t]+" + _ARGV_WORD + r")*))?[ \t]*$"
)


def python_heredoc(command, spans):
    """A command line whose one here-document is the code of `python3 -` (or
    `python3` alone): the line with that Python replaced by STDIN_PYTHON, its
    words after `-` kept, and its lines left out; and the code. None for any
    other here-document, and for one whose delimiter is not quoted and whose
    lines have $, ` or \\, which the shell would change."""
    if len(spans) != 1:
        return None
    match, start, end = spans[0]
    quoted = match.group(4) is None or command[match.start(4) - 1] == "\\"
    lines = command[start:end]
    if lines.endswith("\n"):
        lines = lines[:-1]
    last = lines.rfind("\n")
    code = lines[:last] if last != -1 else ""
    if match.group(1):
        code = "\n".join(line.lstrip("\t") for line in code.split("\n"))
    if not quoted and any(char in code for char in "$`\\"):
        return None
    head = command[:match.start()]
    python = _PYTHON_STDIN.search(head)
    if python is None:
        return None
    argv = python.group("argv") or ""
    line = (head[:python.start()] + STDIN_PYTHON + argv + " " + command[match.end():start]
            + command[end:])
    return line, code


# Modules that inline Python may import: they compute, parse and read, and
# write or run nothing but through open(), which is checked. os and sys only
# with the names below. Not here: pathlib (write_text), shutil, subprocess,
# io, numpy (np.load runs pickles), string and operator (they reach attributes
# by name), time (sleep).
PYTHON_MODULES = {
    "json", "re", "math", "glob", "fnmatch", "collections", "statistics", "csv",
    "itertools", "functools", "datetime", "tomllib", "tomli", "textwrap", "pprint",
    "decimal", "fractions", "difflib", "heapq", "bisect", "copy", "os", "os.path",
    "posixpath", "sys",
}
PYTHON_LIMITED = {
    "os": {
        "path", "listdir", "scandir", "walk", "getcwd", "stat", "lstat", "sep", "linesep",
        "curdir", "pardir", "extsep", "fspath", "cpu_count",
    },
    "sys": {
        "argv", "stdin", "stdout", "stderr", "exit", "version", "version_info", "maxsize",
        "platform", "byteorder", "float_info",
    },
}
# Built-ins that run code, reach any attribute by name or wait. An attribute
# never counts by these names (re.compile), but os.path.expandvars, which reads
# the environment.
PYTHON_UNSAFE = {
    "exec", "eval", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars",
    "input", "breakpoint", "help", "expandvars",
}
# Attributes that reach a function's globals or a frame's: from there any module.
_PYTHON_HIDDEN = re.compile(r"^(_|gi_|f_|tb_|cr_|ag_|co_|func_)")
_MISSING = object()


def python_string(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if sys.version_info < (3, 8) and isinstance(node, ast.Str):
        return node.s
    return None


def python_module(name):
    """The module, if inline Python may import it."""
    if name not in PYTHON_MODULES:
        return None
    try:
        module = importlib.import_module(name)
    except ImportError:
        return None
    return module if module.__name__ in PYTHON_MODULES else None


def python_attribute(module, name):
    """A module's attribute as inline Python may reach it: no hidden one, only
    the names PYTHON_LIMITED lists of os and sys, and a module only if it may
    be imported (glob.os is os, and as limited)."""
    if _PYTHON_HIDDEN.match(name):
        return _MISSING
    if name not in PYTHON_LIMITED.get(module.__name__, {name}):
        return _MISSING
    value = getattr(module, name, _MISSING)
    if isinstance(value, types.ModuleType) and value.__name__ not in PYTHON_MODULES:
        return _MISSING
    return value


def python_code_reads(code, here, own=()):
    """Whether Python code only reads: it imports nothing but PYTHON_MODULES,
    uses a module only to reach its attributes (python_attribute), opens files
    only to read, calls nothing that runs code or reaches attributes by name,
    and names no secret place in its strings (private_word). Code it cannot
    parse does not count. This reads names, as the rest of the guard does: it
    tells code that only reads from code that writes or runs something, and
    does not stop code written to hide a path from it."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    homes = home_folders()
    parents, modules = {}, {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                module = python_module(alias.name)
                bound = alias.asname or alias.name.split(".")[0]
                if module is None or python_module(alias.name.split(".")[0]) is None:
                    return False
                modules[bound] = module if alias.asname else python_module(bound)
        elif isinstance(node, ast.ImportFrom):
            module = python_module(node.module or "") if not node.level else None
            if module is None:
                return False
            for alias in node.names:
                value = _MISSING if alias.name == "*" else python_attribute(module, alias.name)
                if value is _MISSING:
                    return False
                if isinstance(value, types.ModuleType):
                    modules[alias.asname or alias.name] = value
        elif isinstance(node, ast.Attribute):
            if _PYTHON_HIDDEN.match(node.attr) or node.attr == "expandvars":
                return False
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in PYTHON_UNSAFE:
                return False
        else:
            text = python_string(node)
            if text is not None:
                if "__" in text:
                    return False
                named = text.strip("/ ") or python_path_argument(node, parents)
                if named and private_word(text, here, homes, own):
                    return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name):
            continue
        if node.id in modules and not python_module_use(node, modules[node.id], parents):
            return False
        if node.id == "open" and not python_open_reads(node, parents):
            return False
    return True


# str's methods, whose arguments are text, not paths: '/'.join(parts), x.split('/').
STR_METHODS = {
    "join", "split", "rsplit", "replace", "strip", "lstrip", "rstrip", "startswith",
    "endswith", "partition", "rpartition", "count", "find", "rfind", "index", "rindex",
}


def python_path_argument(node, parents):
    """Whether a string is given to a call, other than a method of str's: '/'
    in os.walk('/') names the root folder, in a + '/' + b or '/'.join(x) it
    does not."""
    call = parents.get(node)
    if not isinstance(call, ast.Call) or not any(one is node for one in call.args):
        return False
    return not (isinstance(call.func, ast.Attribute) and call.func.attr in STR_METHODS)


def python_module_use(node, module, parents):
    """Whether a module's name only reaches its attributes, to a value that is
    not a module: `os.path.join`, never `x = os` or `glob.os.system`."""
    child, parent = node, parents.get(node)
    while isinstance(parent, ast.Attribute) and parent.value is child:
        value = python_attribute(module, parent.attr)
        if value is _MISSING:
            return False
        if not isinstance(value, types.ModuleType):
            return True
        module, child, parent = value, parent, parents.get(parent)
    return False


def python_open_reads(node, parents):
    """Whether open() is called, to read: a mode with none of w, a, x, +; no
    opener, no * or ** that could give either."""
    call = parents.get(node)
    if not isinstance(call, ast.Call) or call.func is not node:
        return False
    starred = getattr(ast, "Starred", ())
    if any(isinstance(one, starred) for one in call.args) or len(call.args) > 2:
        return False
    mode = call.args[1] if len(call.args) > 1 else None
    for keyword in call.keywords:
        if keyword.arg is None or keyword.arg == "opener":
            return False
        if keyword.arg == "mode":
            mode = keyword.value
    if mode is None:
        return True
    text = python_string(mode)
    return text is not None and all(char in "rbtU" for char in text)


AWKS = {"awk", "gawk", "mawk", "nawk"}
# What in an awk program runs a command or writes: system(), a pipe to or from
# a command, print or printf into a file; and what reads the environment or
# loads code (gawk's @include, @load, indirect calls). The pipe and the file
# count outside strings and regular expressions: /iterations|early_stop/ reads.
_AWK_RUNS = re.compile(r"\bsystem\b|\bENVIRON\b|@")
_AWK_WRITES = re.compile(r"\b(print|printf)\b[^;{}\n]*>")
# After these a / starts a regular expression, where awk expects an operand;
# after anything else (a name, a number, `)`) it divides.
_AWK_OPERAND = set("(,{};!~&|=?:\n") | {""}


def awk_reads(rest, here, own=()):
    """awk printing what it reads: options -F and -v only, a program given on
    the line that runs nothing, writes no file and names no secret place."""
    i = 0
    while i < len(rest):
        one = rest[i]
        if one == "--":
            i += 1
            break
        if one in ("-F", "-v"):
            i += 2
            continue
        if one.startswith(("-F", "-v")):
            i += 1
            continue
        if one.startswith("-") and one != "-":
            return False
        break
    if i >= len(rest):
        return False
    program = rest[i]
    parts = awk_parts(program)
    if parts is None or _AWK_RUNS.search(program):
        return False
    code, strings = parts
    if "|" in code.replace("||", "") or _AWK_WRITES.search(code):
        return False
    homes = home_folders()
    return not any(
        private_word(text, here, homes, own) for text in strings if text.strip("/ ")
    )


def awk_parts(program):
    """An awk program's code with its strings and regular expressions blanked
    out, and its strings; None for one that does not close."""
    code, strings, previous, i = [], [], "", 0
    while i < len(program):
        char = program[i]
        if char == '"' or (char == "/" and previous in _AWK_OPERAND):
            end = i + 1
            while end < len(program) and program[end] != char:
                end += 2 if program[end] == "\\" else 1
            if end >= len(program):
                return None
            if char == '"':
                strings.append(program[i + 1:end])
            code.append(" ")
            previous, i = "x", end + 1
            continue
        code.append(char)
        if char == "\n" or not char.isspace():
            previous = char
        i += 1
    return "".join(code), strings


def home_folders():
    """The home folder, as named and as resolved; the first is where `cd` goes."""
    named = os.path.expanduser("~")
    homes = []
    for one in (named, os.path.realpath(named), os.environ.get("HOME") or named):
        one = os.path.normpath(one)
        if one != os.sep and one not in homes:
            homes.append(one)
    return homes


def private_word(word, here, homes, own=()):
    """Whether a word, read as a path from `here`, is a secret place: the home
    folder itself or a folder above it (a search there reaches everything in
    it), a dot-folder or dot-file in it (~/.ssh, ~/.netrc, the clients' logins),
    or anything named like a key or a login. A glob counts by what it matches."""
    value = word
    if "=" in word and (_ASSIGNMENT.match(word) or word.startswith("-")):
        value = word.split("=", 1)[1]
    if not value:
        return False
    expanded = os.path.expandvars(os.path.expanduser(value))
    path = os.path.normpath(os.path.join(here, expanded))
    paths = {path, os.path.realpath(path)}
    unknown = _SHELL_VARIABLE.search(expanded)
    if unknown:
        # A variable neither the line nor the environment sets: where a `..`
        # after it leads cannot be told, and empty it makes the path absolute.
        if ".." in expanded[unknown.start():].split(os.sep):
            return True
        empty = os.path.normpath(os.path.join(here, _SHELL_VARIABLE.sub("", expanded)))
        paths.update((empty, os.path.realpath(empty)))
    if any(char in expanded for char in "*?["):
        for match in itertools.islice(glob.iglob(path), 200):
            paths.update((os.path.normpath(match), os.path.realpath(match)))
    return any(private_path(one, homes, own) for one in paths)


_SHELL_VARIABLE = re.compile(r"\$(?:([A-Za-z_][A-Za-z0-9_]*)|\{([A-Za-z_][A-Za-z0-9_]*)\})")


def shell_values(word, assigned):
    """A word with the variables in `assigned` replaced by their values."""
    if not assigned or "$" not in word:
        return word

    def value(match):
        return assigned.get(match.group(1) or match.group(2), match.group(0))

    return _SHELL_VARIABLE.sub(value, word)


def private_path(path, homes, own=()):
    if inside(path, own):
        return False
    if path == os.sep:
        return True
    for home in homes:
        if path == home or home.startswith(path.rstrip(os.sep) + os.sep):
            return True
        if path.startswith(home + os.sep):
            first = path[len(home) + 1:].split(os.sep, 1)[0]
            if first.startswith((".", "$")):
                return True
    return any(part in SECRET_NAMES or _SECRET_FILE.match(part) for part in path.split(os.sep))


def file_reads(tool, tool_input, cwd, own=()):
    """Whether a Read, Grep or Glob call reads no secret place."""
    homes = home_folders()
    if tool == "Read":
        path = tool_input.get("file_path") or ""
        return bool(path) and not private_word(path, cwd, homes, own)
    if tool in ("Grep", "Glob"):
        path = tool_input.get("path") or cwd
        if private_word(path, cwd, homes, own):
            return False
        pattern = tool_input.get("pattern" if tool == "Glob" else "glob") or ""
        return not (pattern and private_word(os.path.join(path, pattern), cwd, homes, own))
    return False


def own_folders(call):
    """Where Claude Code saves this session's long tool output, next to its
    transcript (~/.claude/projects/<project>/<session>/tool-results): a secret
    place by its folder, but the session's own, which it reads back."""
    transcript = call.get("transcript_path")
    if not isinstance(transcript, str) or not transcript.endswith(".jsonl"):
        return ()
    folder = os.path.join(transcript[: -len(".jsonl")], "tool-results")
    return tuple({os.path.normpath(folder), os.path.realpath(folder)})


def from_claude_code(call, environ):
    """Whether Claude Code made the call. Codex sends a turn_id and sets
    CODEX_THREAD_ID, and its read-only sandbox runs readers without asking."""
    return (
        "turn_id" not in call
        and not environ.get("CODEX_THREAD_ID")
        and "codex" not in environ.get("TOMOBEAR_ASSISTANT", "")
    )


_SUBMITTER_WORD = re.compile(r"\b(?:submit_lanes|submit_recipe|export_relion)\.py\b")


def answered_dry_runs(call):
    """The runs the person answered, by script: for each script that submits,
    its run_key as its last dry run in this session showed it, if the person
    wrote in the chat after it. The dry run ends with the assistant's question
    in words; the person's answer, not a second question with the command,
    lets that run go, and only that one. Whether the answer was a yes is the
    assistant's reading, which goes into the journal with --reason. Read from
    Claude Code's transcript, where the message that makes the call is not yet
    when the guard runs: a dry run beside the run in one message is unseen, and
    run_key is how a run that differs from what the person saw still asks."""
    path = call.get("transcript_path")
    if not isinstance(path, str):
        return {}
    shown, answered = {}, {}
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = transcript_row(line)
                if row is None:
                    continue
                kind, content = row
                if kind == "typed":
                    answered.update(shown)
                    shown = {}
                    continue
                for block in content:
                    if block.get("type") != "tool_use" or block.get("name") != "Bash":
                        continue
                    command = (block.get("input") or {}).get("command")
                    for name, key in dry_runs_in(command):
                        shown[name] = key
                        answered.pop(name, None)
    except (OSError, UnicodeDecodeError):
        return {}
    return answered


def run_key(words):
    """A run of a script that submits, as its dry run and its run share it: its
    words without redirections, --dry-run and --reason."""
    kept, skip = [], False
    for one in arguments(words):
        if skip:
            skip = False
        elif one == "--reason":
            skip = True
        elif one != DRY_RUN and not one.startswith("--reason="):
            kept.append(one)
    return tuple(kept)


def transcript_row(line):
    """A transcript line as ("typed", text) for what the person wrote in the
    chat, ("assistant", content blocks) for the assistant's message, or None.
    Tool results, notes the client adds (isMeta), the summary of a compacted
    session, slash commands and an interruption are not the person's words."""
    if '"user"' not in line and '"assistant"' not in line:
        return None
    try:
        row = json.loads(line)
    except ValueError:
        return None
    if not isinstance(row, dict) or row.get("isSidechain"):
        return None
    message = row.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if row.get("type") == "assistant":
        return ("assistant", [one for one in content if isinstance(one, dict)]) \
            if isinstance(content, list) else None
    if row.get("type") != "user" or row.get("isMeta") or row.get("isCompactSummary"):
        return None
    if isinstance(content, str):
        texts = [content]
    elif isinstance(content, list) and all(isinstance(one, dict) for one in content):
        if any(one.get("type") == "tool_result" for one in content):
            return None
        texts = [one.get("text") or "" for one in content if one.get("type") == "text"]
    else:
        return None
    words = " ".join(texts).strip()
    if not words or words.startswith(("<command-", "<local-command-", "[Request interrupted")):
        return None
    return ("typed", words)


def dry_runs_in(command):
    """The dry runs of scripts that submit a command line runs, as (the
    script's name, run_key of its words after it)."""
    if not isinstance(command, str) or DRY_RUN not in command:
        return []
    found = []
    for name, rest in commands_in(command) or []:
        if not PYTHON_NAME.match(name):
            continue
        rest = arguments(rest)
        at = next((k for k, one in enumerate(rest) if not one.startswith("-")), None)
        if at is None:
            continue
        script = os.path.basename(rest[at])
        if script in SUBMITTERS and DRY_RUN in rest[at + 1:]:
            found.append((script, run_key(rest[at + 1:])))
    return found


def only_reads(call, tool, tool_input, cwd):
    own = own_folders(call)
    if tool == "Bash":
        command = tool_input.get("command") or ""
        if not isinstance(command, str):
            return False
        answered = answered_dry_runs(call) if _SUBMITTER_WORD.search(command) else {}
        return reads_only(command, cwd, own=own, answered=answered)
    if tool in ("Read", "Grep", "Glob"):
        return file_reads(tool, tool_input, cwd, own)
    return False


def file_problem(tool_input, cwd, environ):
    """An edit, by any tool, of a file in the library."""
    path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    if path and inside(resolve(path, cwd), library_roots(environ)):
        return library_file_message(path)
    return None


def main():
    try:
        call = json.load(sys.stdin)
    except ValueError:
        return 0
    if not isinstance(call, dict):
        return 0
    tool = call.get("tool_name")
    tool_input = call.get("tool_input") or {}
    cwd = call.get("cwd") or os.getcwd()
    found = None
    if tool == "Bash":
        command = shell_command(tool_input)
        found = (problem(command) or builder_problem(command) or runner_problem(command)
                 or library_problem(command, cwd, os.environ)
                 or shell_patch_problem(command, cwd, os.environ)
                 or submission_problem(command, os.environ))
    elif tool in FILE_TOOLS:
        found = file_problem(tool_input, cwd, os.environ)
    elif tool == PATCH_TOOL:
        found = patch_problem(tool_input.get("command"), cwd, os.environ)
    if call.get("hook_event_name") == PERMISSION_REQUEST:
        # Codex is about to ask the person; not a new call, so not noted.
        answer = permission_answer(found, tool, tool_input, cwd, os.environ)
        if answer:
            print(json.dumps(answer))
        return 0
    note_call(call, found)
    if found:
        print(f"Blocked by assistant/guard.py: {found}", file=sys.stderr)
        return 2
    if from_claude_code(call, os.environ) and only_reads(call, tool, tool_input, cwd):
        print(json.dumps(ALLOW))
    return 0


def permission_answer(found, tool, tool_input, cwd, environ):
    """Codex's PermissionRequest answered: "deny" for what the guard blocks,
    "allow" for a shell command that only reads, None to ask the person."""
    if found:
        decision = {"behavior": "deny", "message": f"Blocked by assistant/guard.py: {found}"}
    elif tool == "Bash" and reads_only(
        shell_command(tool_input), cwd, own=codex_skills(environ)
    ):
        decision = {"behavior": "allow"}
    else:
        return None
    return {"hookSpecificOutput": {"hookEventName": PERMISSION_REQUEST, "decision": decision}}


def shell_command(tool_input):
    """A shell call's command line, as text."""
    command = tool_input.get("command") or ""
    if isinstance(command, list):
        command = " ".join(shlex.quote(str(word)) for word in command)
    return command if isinstance(command, str) else ""


def codex_skills(environ):
    """The skills in the assistant's Codex home (CODEX_HOME/skills), which the
    model reads: inside a secret place by their folder, but read like any file."""
    home = environ.get("CODEX_HOME")
    if not home:
        return ()
    folder = os.path.join(home, "skills")
    return tuple({os.path.normpath(folder), os.path.realpath(folder)})


def note_call(call, found):
    """The call, and what blocked it, added to TOMOBEAR_ASSISTANT_CALL_LOG if set. A
    log that cannot be written changes nothing about the call."""
    path = os.environ.get(CALL_LOG)
    if not path:
        return
    entry = {
        "tool_use_id": call.get("tool_use_id"),
        "turn_id": call.get("turn_id"),
        "tool": call.get("tool_name"),
        "input": call.get("tool_input"),
        "blocked": found or None,
    }
    try:
        with open(path, "a") as handle:
            handle.write(json.dumps(entry) + "\n")
    except (OSError, TypeError, ValueError):
        pass


if __name__ == "__main__":
    sys.exit(main())
