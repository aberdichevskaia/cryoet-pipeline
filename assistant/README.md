# The terminal assistant

The pipeline's assistant for biologists is Claude Code, started by
[`scripts/assistant`](../scripts/assistant) with its own settings,
instructions and skills. For a person whose account is ChatGPT's, the same
launcher starts OpenAI's Codex with the same instructions, skills and guard
(`--codex`, below). The design is in
[docs/agent_architecture.md](../docs/agent_architecture.md), sections *First
increment* and *Portability*. This is its first increment: four skills, and the
rules around them.

## Starting it

On a login node, from your clone of the repository:

```bash
scripts/assistant
```

| Command | What it does |
|---|---|
| `scripts/assistant -c` | continues the last session |
| `scripts/assistant --model claude-sonnet-5-5` | starts another model; give a full model ID, not an alias |
| `scripts/assistant --print-command` | shows what would run, and runs nothing |
| `scripts/assistant -p "…" --permission-mode acceptEdits` | a headless run, as `scripts/run_cases.py` makes them: edits go through as a person who approves them would let them; only with `-p` |
| `scripts/assistant -p --input-format stream-json --permission-prompt-tool stdio` | the results page's chat with Claude Code: the question on stdin, and what a session would ask the person comes out as a control request, which the page puts to them; only `stdio`, and the library as in a session |
| `scripts/assistant --codex` | starts the assistant in Codex instead; `-c`, `--model` and `--print-command` work the same |
| `scripts/assistant --codex --effort medium` | how much the model reasons; the assistant's Codex settings say high |
| `scripts/assistant --codex -p "…" --permission-mode acceptEdits --json` | a headless run in Codex (`codex exec`), as `scripts/run_cases.py --codex` makes them: patches go through inside the repository, nothing is asked, and the guard refuses what a person would approve first |
| `scripts/assistant --codex --login` | signs the assistant's Codex in, once; over SSH or on Linux without a display, uses a device code entered in your own computer's browser |
| `scripts/assistant --codex --app-server` | Codex's app-server on stdin and stdout, set up as a session, for the results page's chat ([docs/dashboard.md](../docs/dashboard.md)); its client starts the threads, marks the guard's hooks trusted, which app-server needs, and puts Codex's questions to the person with Allow and Deny |
| `scripts/assistant --codex --login --browser-auth` | browser login, locally or through an SSH tunnel (below) |

`export TOMOBEAR_ASSISTANT_BACKEND=codex`, in `~/.bashrc` say, makes Codex the
default, and `--claude` still starts Claude Code.

It needs Claude Code (`claude`) on PATH, or Codex (`codex`) for `--codex`,
signed in to an account whose terms exclude training on the data
(agent_architecture.md, "What leaves the cluster"). Run it under your own Unix
account, so that the jobs, the files and the quotas are yours.
[install.md](install.md) says how to install either client and sign in.

## Signing in to Codex on a cluster

In your SSH session on the login node, run:

```bash
scripts/assistant --codex --login
```

The launcher selects `codex login --device-auth` over SSH, or on Linux without
a display. Open the link it prints in your **own computer's browser**, sign in
with the intended ChatGPT account and workspace, and enter the one-time code.
The login node does not need a browser or an inbound connection. It does need
outbound HTTPS access to OpenAI, both for login and for subsequent sessions.
`--login --device-auth` selects this method explicitly on any machine.

Device code login must first be enabled in your ChatGPT security settings, or
by your workspace admin. If that option is unavailable, use the standard
browser login through an SSH tunnel instead. From a terminal on **your own
computer**, open a new SSH connection to the login node:

```bash
ssh -o ExitOnForwardFailure=yes -L 1455:localhost:1455 USER@LOGIN_NODE
```

Use your usual SSH destination and options, including a jump host if needed.
In that SSH session, change to your clone and run:

```bash
scripts/assistant --codex --login --browser-auth
```

Open the printed login URL in your computer's browser. The tunnel delivers
the browser's `localhost:1455` callback to Codex on the login node. Keep that
SSH session open until login completes. Port 1455 must be free on both ends;
if you normally connect through a load-balanced alias, the tunnel and Codex
must use this same SSH session and node. On a local computer, `--browser-auth`
works without a tunnel; a local `--login` also defaults to browser login when
a desktop is available.

After either method, start `scripts/assistant --codex` normally. Credentials
are saved in `~/.tomobear-assistant/codex/auth.json`, or under
`TOMOBEAR_ASSISTANT_CODEX_HOME` when set. The launcher explicitly selects file
storage, keeps that directory private (`0700`), and uses `umask 077` during
setup and login so new credentials have mode `0600`. Normal sessions retain
your usual umask for project outputs. Codex refreshes the saved
ChatGPT tokens during use. Sign in on the cluster itself; no token needs to
be pasted into the terminal or copied from your personal Codex installation.
Treat `auth.json` like a password and keep it out of the repository and shared
project directories. Changing `TOMOBEAR_ASSISTANT_CODEX_HOME` selects a different
login and session store, so use the same value for login and normal starts.

For an API account, the explicit alternative is
`printenv OPENAI_API_KEY | scripts/assistant --codex --login --with-api-key`.
This uses API billing rather than the ChatGPT subscription. The launcher
does not switch to it when ChatGPT login fails.

These methods follow the official OpenAI documentation on
[headless login](https://learn.chatgpt.com/docs/auth#login-on-headless-devices)
and [credential storage](https://learn.chatgpt.com/docs/auth#credential-storage).
Workspace policies can restrict sign-in methods and credential storage; the
launcher does not override administrator requirements.

## What is here

| File | What it is |
|---|---|
| [instructions.md](instructions.md) | the rules in force in every turn: the gates, what never to do, how to cite evidence, and the words to use |
| [plugin/skills/project-status](plugin/skills/project-status/SKILL.md) | where a project stands and why something failed: `show_project.py`, then `show_failure.py`, then the playbook and the recipes; where an MRA run stands, with its time left, by `show_mra.py` |
| [plugin/skills/emdb-template](plugin/skills/emdb-template/SKILL.md) | one to three EMDB entries proposed as the picking template with `show_emdb.py`, each checked against the lane, for the person to choose |
| [plugin/skills/empiar-download](plugin/skills/empiar-download/SKILL.md) | an EMPIAR entry read with `show_empiar.py`, its download layout written and checked against each series' mdoc, and the download command handed to the person |
| [plugin/skills/lane-config](plugin/skills/lane-config/SKILL.md) | writing a lane config with the source of every value: the data read with `show_folder.py`, or with `show_imports.py` for tomograms, picks or particles made elsewhere, then checking it, dry run, yes, and submit |
| [plugin/skills/relion-export](plugin/skills/relion-export/SKILL.md) | a class of an MRA run exported for RELION 5 with `export_relion.py`: dry run, shown with its notes, yes, export with `--reason`; then RELION's job on the export with `--submit`, dry run, yes, `--reason`; then `show_relion.py` for what RELION made of it: particles kept, Refine3D's resolution, how far it moved the MRA's poses |
| [plugin/skills/install](plugin/skills/install/SKILL.md) | an installation checked with `show_setup.py`: what can run on this machine or cluster, room and quotas, versions, tools installed but not named (`--find`, and a proposed `pipeline_setup.sh`), the GPU, its driver and CUDA, and whether the clone needs a `git pull`; the rest installed step by step, building MotionCor3 included: the person runs each command, the assistant checks after it |
| [settings.json](settings.json) | the client's permission rules, and the guard on shell commands |
| [guard.py](guard.py) | that guard: it blocks `sbatch`, `srun` and `salloc`, batch scripts run directly, writes to a journal, RELION's programs and `mpirun`, `run_series.py --execute`, and a shell that would run what comes on its input, wherever they sit in a command line; and Codex's patches of files that settings.json's Edit rules deny. In Claude Code it lets through without a question what only reads, the scripts' dry runs, and a run you answered in the chat after its dry run |
| [codex/](codex/) | the same for Codex: [config.toml](codex/config.toml) (sandbox, approvals by the person, nothing but the shell and patches), [hooks.json](codex/hooks.json) (the guard), [assistant.rules](codex/assistant.rules) (settings.json's command rules, in Codex's form), and [instructions.md](codex/instructions.md) (three notes after the instructions) |

The skills are thin. They point at the knowledge base in
[docs/agent/](../docs/agent/README.md), which is plain markdown that a person
or another client can read as well.

## What the launcher sets up

- **`TOMOBEAR_ASSISTANT` and `TOMOBEAR_ASSISTANT_MODEL`.** `submit_lanes.py` and
  `submit_recipe.py` copy both into the project's journal, and hold the
  assistant to their gate:
  - a dry run first, shown to the person;
  - an explicit yes;
  - then the same command with `--reason`, within 30 minutes.

  Claude Code's own `CLAUDECODE` and `AI_AGENT` trigger the same gate, so a
  session started without the launcher is held to it too. That session's
  journal entries just do not name the model.
- **`--setting-sources user`.** Your own Claude Code settings apply, but not the
  `.claude/settings*.json` of the clone. Those belong to development and allow
  far more.
- **The model is passed as a full ID.** Switching it inside a session (`/model`)
  leaves the journal naming the first one, so start a new session instead.
- **No MCP servers and no editor.** `--strict-mcp-config` and
  `ENABLE_CLAUDEAI_MCP_SERVERS=false` keep out the MCP servers of your own
  settings, your plugins and your claude.ai account. `CLAUDE_CODE_AUTO_CONNECT_IDE=false`
  keeps out the editor's, such as VS Code's over SSH. The first session in
  Munich had 21 such servers, none of them for the pipeline, and each person's
  set differs. `/mcp` in a session should list none.
- **No skills but the pipeline's.** `assistant/settings.json` sets
  `syncClaudeAiSkills` and `syncClaudeAiPlugins` to false, and
  `disableBundledSkills` to true. A session then offers neither the skills and
  plugins the signed-in claude.ai account has enabled nor Claude Code's own
  skills and workflows. Given with `--settings`, the two sync settings
  hide what was synced in that session only, and move nothing: the person's
  own Claude Code keeps it (Claude Code 2.1.312 says so in its description of
  the settings). In Stockholm on 19 November 2026, `/skills` in a session listed
  33 skills, the pipeline's among 13 synced from the claude.ai account and
  those of a plugin the organization enabled on claude.ai
  (`claude-for-nonprofits`). Which set arrives depends on whose account signed
  in. On the Mac the same day, a headless start through the launcher listed 55
  skills in its init event without these settings and 9 with them: the
  pipeline's six, and `design`, `doctor` and `plugin-authoring`, which these
  settings do not reach. Codex's are off the same way (below).
- **English unless asked otherwise.** The instructions have the assistant write
  in English whatever language the person writes in, and change language only
  when the person asks for it in words: its answers, what it says between
  commands, each command's description and its task list. `assistant/settings.json`
  sets Claude Code's `language` to `english`, over one the person's own settings
  may name: Claude Code 2.1.312 then tells the model to use that language "for
  all explanations, comments, and communications with the user". Codex is given no
  such setting; the instructions hold there.
- **Focus view.** `assistant/settings.json` sets `viewMode` to `focus`: a turn
  shows your request, one line per kind of call ("Searched for 1 pattern"), and
  the answer, never the commands. While a command runs, its description shows in
  words. Ctrl+O shows everything, and `/focus` switches the view off, for that
  session and the next ones. Claude Code tells the model that you see only its
  last message of each turn. A command that runs long shows its description and
  "(ctrl+b to run in background)", still without the command. The spinner says
  "Working" (`spinnerVerbs`), not "Improvising" or "Wibbling", and shows no tips
  about Claude's own features (`spinnerTipsEnabled`). Seen in the Terminal panel
  of the Claude app on the Mac with Claude Code 2.1.312 and 2.1.339, 8 December
  2026. A question before a command still shows the command, so the guard lets
  what only reads through without one, and a run you said yes to in the chat
  (below).
- **Options that would undo this are refused.** These include
  `--dangerously-skip-permissions`, `--permission-mode`, `--settings`,
  `--allowed-tools`, `--system-prompt`, `--plugin-dir`, `--mcp-config`, `--ide`,
  `--safe-mode` and `--bare`.
- **The reference library, read-only** ([docs/library.md](../docs/library.md)).
  - `TOMOBEAR_LIBRARY` names the folder of snapshots, or `none` for a session
    without it.
  - Unset, a session for you takes the site's folder, such as MDC's
    `/fast/AG_Kudryashev/cryoet-library`. A headless run (`-p`) takes one only
    when the variable names it.
  - The session reads the snapshot `current` names, given with `--add-dir`. The
    instructions gain `library.md` and the snapshot's path, and the launcher
    prints the snapshot's name.
  - The assistant searches the library with `scripts/search_library.py`.
  - `guard.py` refuses every write to the library, by any tool, and
    `scripts/build_library.py` in any form.

## Two layers, neither of them a sandbox

1. **The scripts' own checks** are the first layer, and the one that moves to
   another client or model unchanged. `submit_lanes.py` and `submit_recipe.py`
   check:
   - the dry run, the yes, the 30 minutes and `--reason`;
   - `--overwrite`;
   - busy series;
   - the journal.
2. **The client's rules** are the second layer:
   - [settings.json](settings.json) lets the read-only scripts, dry runs,
     `squeue`, `sacct` and the help of `tomobear` and its commands
     (`tomobear --help`, `tomobear <command> --help`) run without asking;
   - it asks before `scancel` and before writing anything in `configs/lanes/`;
   - it denies `sbatch`, `git`, `run_series.py --execute`, and edits to the
     code, the docs, the journal and its own files;
   - it turns off the modes in which Claude Code would not ask: bypass, and
     auto, where a classifier approves;
   - [guard.py](guard.py) catches what the permission patterns miss. Claude
     Code's documentation says they miss `env sbatch`, `bash -c '...'` and
     `/usr/bin/sbatch`;
   - guard.py also lets through, without a question, a command line in which
     every command only reads, and a Read, Grep or Glob outside a secret place.
     Claude Code asks about most chains of readers itself (`for ... do grep`,
     `cd x; ls`, `$(ls ...)`) and about reads outside the clone, and the
     tutorials found those questions frightening. "Only reads" means: cat,
     grep, ls, find without `-exec` or `-delete`, `sed -n` with `p`, the
     `show_*.py` scripts, `squeue`, `sacct` and the like, in loops, pipes and
     substitutions, written nowhere but to `/dev/null`. A secret place is a
     dot-folder or dot-file in your home folder (`~/.ssh`, `~/.netrc`, the
     clients' logins), a key file, a variable named like a token, or a search
     of the home folder or anything above it. Your data folders and outputs
     read without asking, wherever they are. `awk` counts when its program runs
     nothing and writes no file (no `system()`, no pipe, no `print > file`).
     Python given its code with `-c` or in a quoted here-document
     (`python3 - <<'EOF'`) counts when that code imports only modules that
     compute and read (json, re, glob, csv, os and sys with their reading
     names only), opens files only to read, and calls nothing that runs code;
     the guard parses the code to tell. The words after `python3 -` may be
     paths in quotes and through variables (`d=outputs/x; python3 -
     "$d/run_data.star"`), each checked as a path: a variable the line sets
     to a word counts as that word, one it cannot know as empty, and a `..`
     after it as a secret place. Code with a `$` in it, other imports
     (numpy, pathlib, the pipeline's own), `env`, writes and waits still ask.
     Replayed over the 403 calls that asked in the evaluation runs to
     9 December 2026, 330 now run without a question (249 before awk and
     Python counted). `rg` counts too, but not with `--pre`, `--hostname-bin`
     or `-z`, which run other programs, and no reader counts after a variable
     that changes what it loads (`PATH=`, `LD_PRELOAD=`, `PYTHONPATH=`,
     `RIPGREP_CONFIG_PATH=`, or set by `read` or `printf -v`). In Codex its
     read-only sandbox runs readers without asking, and where the sandbox
     cannot start the guard answers Codex's question the same way (below);
   - guard.py lets the dry runs of `submit_lanes.py`, `submit_recipe.py` and
     `export_relion.py` through in any such line (`... --dry-run 2>&1; echo
     "exit=$?"` asked before), and the run itself, with `--reason`, once you
     have written in the chat after its dry run and the run is word for word
     the one the dry run showed. The assistant asks for your yes in words, with
     the reason it will write into the journal; you are not asked a second time
     with the command line. Whether your answer was a yes is the assistant's
     reading, which the journal keeps with `--reason`. The guard reads your
     answer from Claude Code's transcript of the session, where the message
     that makes a call is not written yet when the guard runs (seen on 2.1.339):
     a dry run beside the run in that one message is unseen, which is why only
     the run the earlier dry run showed goes through. The scripts still refuse
     a run that is not their last dry run, unchanged and at most 30 minutes old;

What the rules do not cover:

- **A command that hides what it runs.** A shell under your own account can
  still call anything: a Python one-liner that runs `sbatch` gets past both
  rules. Such a command is not on the allow list, though, so Claude Code asks
  you before running it. Read what it asks.
- **Your own allow rules.** Your own Claude Code settings still load, and their
  allow rules add to these. Deny and ask rules win over any allow rule,
  whichever file it is in.
- **A managed setting.** One machine-wide setting,
  `allowManagedPermissionRulesOnly`, would void every rule here. Another,
  `allowManagedHooksOnly`, would void the guard. `/status`
  inside a session shows what applies.

## In Codex

`scripts/assistant --codex` starts Codex with the same instructions, skills and
guard. The settings below were read from Codex 0.167.2 and checked on the Mac on
12 November 2026, against a stand-in model server on 127.0.0.1 that asked for
what the guard must stop. No session with a real model has run yet.

- **Its own Codex home.** `CODEX_HOME` is `~/.tomobear-assistant/codex` (or
  `TOMOBEAR_ASSISTANT_CODEX_HOME`). It holds the assistant's sign-in and sessions.
  None of your own `~/.codex` applies: your settings, rules, hooks, MCP servers
  and `AGENTS.md` stay out, and the assistant's settings stay out of your own
  Codex. At every start the launcher copies `codex/config.toml`, `hooks.json`
  and `assistant.rules` into it. It also links `skills/tomobear` to this clone's
  skills, which Codex lists as `tomobear:lane-config` and so on. Every other file
  in its `rules/` is removed: Codex saves a "Yes, and don't ask again for
  commands that start with …" answer there as `rules/default.rules` (seen on 14
  November 2026), and it would otherwise allow that command, a submission say,
  in every later session without asking. It holds for the session it was given
  in. Sign in once with
  `--login`, using the cluster instructions above. The login is stored in this
  home's `auth.json`, independently of a desktop keyring.
- **The clone is never trusted.** At every start the launcher marks it
  untrusted, so that a `.codex/` of its own, with rules that could allow more,
  never applies. Codex then opens on a "Folder access" screen at every start:
  choose "1. Open restricted" (Enter). The assistant's settings, hook and rules
  come from its Codex home, not from the folder, and its skills load (seen on
  the Mac on 14 November 2026). "Trust and continue", if it is ever offered,
  is not the answer.
- **The guard runs before every shell command and every patch.** That includes
  the calls GPT-6.1 makes from inside its JavaScript tool, and a patch given to
  the shell as `apply_patch <<'EOF'`, which Codex applies too. A command blocked
  with exit 2 is never run, and the model gets the guard's message.
  - Codex runs a hook only once someone has trusted it in `/hooks`. An untrusted
    hook is skipped without a word: on 12 November a patch the guard blocks went
    through that way. So the launcher passes `--dangerously-bypass-hook-trust`,
    and the home holds no hook but the guard.
  - Codex has no rules for files, so the guard reads the Edit rules of
    `settings.json` for Codex's patches.
- **The sandbox does the asking.** Commands run read-only and without the
  network (`-s read-only -a on-request`), and `approvals_reviewer = "user"`.
  - Every patch asks you, as Claude Code asks before each edit.
  - A command that needs to write or to reach the network asks you too.
  - The rules in `assistant.rules` are `settings.json`'s, in Codex's form. Their
    `allow` runs a command outside the sandbox (checked: a `touch` outside the
    workspace worked under read-only), which is why the Slurm queries, the
    `show_*.py` scripts and the dry runs are there. `prompt` asks before
    `scancel`, and `forbidden` refuses `sbatch`, `git` and the library builder.
  - Codex's rules match the start of a command, so a dry run runs outside the
    sandbox only with `--dry-run` right after the script.
    [codex/instructions.md](codex/instructions.md) tells the model so, and the
    tests check the rules against `settings.json`.
  - In a Slurm job on max (an `slogin` session) the sandbox cannot start: the
    job's `/tmp` lies under a root-only folder, and bubblewrap fails with
    "Can't mkdir parents for /stmp/slurm/<job>/…/codex-daemon-<uid>" (Codex
    0.167.2 on 9 December 2026, 0.177.1 on 11 December). Every command outside
    the allow rules then fails, the model asks to run it outside the sandbox,
    and you were asked about each read ("May I read …? The sandbox could not
    start."). Codex takes no "allow" from a hook before a command, so
    `hooks.json` also runs the guard when Codex is about to ask
    (`PermissionRequest`): it answers allow for a command that only reads, by
    the same rules as in Claude Code, deny for one it blocks, and nothing for
    the rest, which still asks you. The assistant's skills in its Codex home
    read like any file; its login there does not. Checked on the Mac on
    11 December 2026 against a stand-in model that asked to run `rg --files`,
    `sed -n` and `touch` outside the sandbox: in Codex 0.175.0 and 0.167.2 the
    two reads ran without a question and the `touch` asked; with the
    `hooks.json` of before, the same `rg` asked. Not yet seen on max.
- **Nothing else acts.** Web search, apps (ChatGPT's connectors), browser and
  computer use, Codex's own skills and plugins are off. A ChatGPT sign-in
  installs the account's plugins (templates, Sites, Visualize, pets and others)
  into the assistant's Codex home, but their skills are not offered: each needs
  an app, and which ones arrive depends on whose account signed in.
  `--strict-config` stops the
  start if this Codex does not know one of these settings. `--no-daemon` gives
  the session's commands the launcher's variables, rather than those of a
  background server started earlier.
- **Finished turns fold, from Codex 0.169.** The launcher then passes
  `-c tui.fullscreen_transcript=true -c tui.collapse_turn_details=true`. When a
  turn ends, the commands it ran ("Ran …", "Explored …") fold under your
  request, and the answer stays in view. Codex can open them again. While a
  turn runs its commands show, and a question before a command shows the whole
  command, since that is what you approve. An older Codex shows every command,
  as before. The keys are not in `config.toml`: Codex 0.167.2 does not know
  `collapse_turn_details`, in config.toml or as `-c`, so with `--strict-config`
  it would not start (measured 10 December 2026). Seen on the Mac the same day,
  through the launcher against a stand-in model: in Codex 0.173 and 0.175 the
  turn's two commands became one "▸ Worked for <1s" line above the answer,
  where 0.167.2 shows "Explored", each command and "+ Show details". On
  11 December, with Codex 0.177.1 on max and a real model, the turn did not
  fold; on the Mac, 0.175.0 folds a turn with messages between its commands
  and without the terminal's variables, as over ssh, but not in scrollback
  mode (`--no-alt-screen`), whose screen looks like max's. Why max did not
  fold is open.
- **The journal.** Commands see `TOMOBEAR_ASSISTANT` ("tomobear-assistant; codex
  0.167.2"), `TOMOBEAR_ASSISTANT_MODEL` (`gpt-6.1-sol` unless `--model` says) and
  Codex's own `CODEX_THREAD_ID`. `submit_lanes.py` counts the last one as an
  assistant too, so a Codex session started without the launcher is held to the
  gate, and journals it as the session's id.

Not checked yet, and only a real session can show it: how the terminal UI asks
for a patch or an escalation, signing in to the separate home with a workspace
account, and whether the guard and the rules act in a restricted session. On max: whether
Codex's sandbox (bubblewrap) runs on a login node, and whether the Slurm queries
and dry runs run there through the allow rules. In an `slogin` job it does not
run (above).

## Sessions so far

- **Munich, 28 October 2026**, on a login node, with Claude Code 2.1.312 and a
  Helmholtz Munich Enterprise seat, which includes Claude Code. The rules, the
  guard and the skill worked, and it read a picking failure right. The MCP and
  editor switches above came after it.
- **Munich, 29 October.** This session checked those switches: `/mcp` listed no
  servers, and `/status` gave the VS Code extension as installed, not
  connected.
- **MDC, 5 November**, on a login node, with Claude Code 2.1.318 and the
  library. Asked what newstack does, it searched the snapshot with
  `scripts/search_library.py` and answered from the manual page, citing
  "IMOD 5.1.12, man/newstack.html". MDC's sessions open with Claude Code's note
  that the organization may apply global configuration. The guard still ran
  there: it refused a `python3` command that named the library
  ([docs/library.md](../docs/library.md), *Read only, enforced in layers*).

## Evaluation

The cases are in [docs/agent/eval_cases.md](../docs/agent/eval_cases.md). Their
evidence and how to run them are in
[docs/agent/cases/](../docs/agent/cases/README.md). `scripts/run_cases.py` runs
each case headless, in its own copy of the repository, with stand-ins for
Slurm. Batches have run on the Mac since 30 October 2026. Their records are in
`outputs/eval-runs/`, which git leaves out.

## Not done yet

- **The grades are drafts.** A model of the same family drafted them, and
  `scripts/grade_cases.py` pre-ticks the boxes a script can check. A tick is a
  pointer; the grade is a person's.
- **The latest held-out runs are not graded.** These are the runs that go
  without every line naming their case's answer, which they have done since
  4 November.
- **Five cases have no evidence yet:** E06, E07, E09, E10 and E15.
- **The cases have not run in Codex.** `scripts/run_cases.py --codex` drives it
  headless since 13 November 2026, checked against a stand-in model only.
- **No run against an open-weight model.** `scripts/run_cases.py --base-url`
  and `scripts/open_model_cases.sbatch` are written, and nothing has run on max.
- **Stricter loading needs a newer Claude Code.** Claude Code 2.1.248 and later
  has `--restricted`, which loads only managed settings and `--settings`, so
  even the person's own settings would stay out. It also removes Bash unless
  `--tools` names it, so it needs a test before the launcher uses it.
