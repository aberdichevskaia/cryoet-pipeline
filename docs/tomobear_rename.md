# Renaming cryoet-pipeline to TomoBEAR 2.0

Decided on 14 December 2026: the repository becomes peng-lab/TomoBEAR2 on GitHub,
and the package, the command, the environment, the clone folder and the variables
are all called `tomobear`. The rename happens before the agent benchmark's pilot
(docs/agent/cases/benchmark_protocol.md), so that the pilot runs on one version
of the code under one name.

`scripts/rename_to_tomobear.py` does the rename in a clone. Run without
arguments, it changes nothing and reports what it would change and what it keeps.

## What changes

| before | after |
|---|---|
| package `cryoet_pipeline` (`src/cryoet_pipeline`) | `tomobear` (`src/tomobear`) |
| distribution and environment `cryoet-pipeline` | `tomobear` |
| command `cryoet` | `tomobear` |
| variables `CRYOET_*` | `TOMOBEAR_*` |
| the assistant's `~/.cryoet-assistant`, its journal label `cryoet-assistant` | `~/.tomobear-assistant`, `tomobear-assistant` |
| the plugin `cryoet`, its skills `cryoet:<skill>` in Codex | `tomobear`, `tomobear:<skill>` |
| clone folders `…/cryoet-pipeline` | `…/tomobear` |
| github.com/aberdichevskaia/cryoet-pipeline | github.com/peng-lab/TomoBEAR2 |
| version 0.1.0 | 2.0.0 |

## What stays

- Folders and files the sites made, which the rename does not move:
  `/fast/AG_Kudryashev/cryoet-library` and `cryoet-tools.sh` at MDC, Munich's
  `cryoet-runs` link, and the Stockholm course's `~/cryoet/` and
  `/mnt/cephfs/home/tomobear/cryoet-library`, which its tutorials name (the course's
  access has ended).
- The benchmarking repository, `cryoet-pipeline-benchmarking`: archived under its
  own name, with the Dynamo comparisons the MRA and PCA ports rely on.
- What the eval cases recorded from real runs, under `docs/agent/cases/*/tree/`.
- The backend name `"cryoet-pipeline"` of `scripts/consensus_halves.py`'s split,
  which its runs' fingerprints contain. Renamed, every split already made would
  count as another run.
- `cryoet_data_portal`, CZII's package, and the field's names CryoET and cryo-ET.

## The transition

For a while the old names keep working, so that nothing a person set up before
the rename stops on the day:

- `scripts/activate_env.sh` activates the environment `tomobear`, and
  `cryoet-pipeline` when there is none of that name: conda and micromamba both
  return 1 for an environment that does not exist (conda on the Mac and in Munich,
  micromamba on max, 14 December 2026). `show_setup.py` looks for
  both, in the same order.
- `cryoet` stays a second name of the same command (pyproject.toml).
- A variable set under its old name, such as `CRYOET_WORK` in `~/.bashrc`, counts
  when its new name is not set: in `scripts/assistant`, `show_setup.py`, `search_library.py` and
  `build_library.py`.
- The assistant keeps using `~/.cryoet-assistant/codex`, and its sign-in, while
  there is no `~/.tomobear-assistant/codex`. It removes its old `skills/cryoet`
  link, which would list each skill twice.
- The guard counts both homes, `~/.tomobear-assistant` and `~/.cryoet-assistant`,
  among the places that hold a sign-in.
- `show_project.py` and `show_failure.py` find a step's command line in a job's
  log under either name: logs written before the rename keep `cryoet`, and so do
  the recorded runs of the eval cases. This one outlasts the transition.
- The eval cases E13 and E27 refuse a command under either name.
- `show_setup.py` reports an environment that still holds the install under the
  other name, with the two pip lines that replace it.

Each of these lines holds the words `rename: keep`, which the script leaves
alone. Ending the transition is one commit that removes them, `git grep -n
"rename: keep"`, all but the log readers'.

## The rename day

Before it:

- main is tested; the branches still in use are merged, or will be put through the
  same script, as working_branch, with the dashboard, is in step 3; each is pushed;
- in peng-lab, Settings → Third-party access allows `gh`, Codex and Claude, and
  Authentication security shows whether SSO is on; the name TomoBEAR2 is free;
- no site has a `tomobear` command or module of its own: `type tomobear` and
  `module avail tomobear`. Neither exists at MDC (max) or in Munich, which has no
  `module` command (hpc-submit02), on 14 December 2026.

Then:

1. On main, the tag `pre-tomobear`, the last commit under the old names.
2. In a clean clone of main:

   ```bash
   python3 scripts/rename_to_tomobear.py
   ```

   ```bash
   python3 scripts/rename_to_tomobear.py --apply move
   ```

   Commit the move alone, so that history follows the files. Then:

   ```bash
   python3 scripts/rename_to_tomobear.py --apply text
   ```

   Decide by hand each line it lists as still saying cryoet, commit, put the
   second commit's hash in `.git-blame-ignore-revs`, and run the tests.
3. working_branch, where the dashboard is built, goes through the same script, so
   that the dashboard's work goes on under the new names. First it takes main's
   commits that it lacks, up to `pre-tomobear`, one by one: a merge of main would
   also bring 4895cd2, which takes the dashboard out of main. List them with

   ```bash
   git cherry -v working_branch pre-tomobear
   ```

   and on working_branch `git cherry-pick`, in the order listed, each line marked
   `+` except 4895cd2.
   Then step 2's two commits on working_branch, its own text commit in its
   `.git-blame-ignore-revs`, and the tests. Commits main gets after its rename are
   written under the new names, so they go onto working_branch after its own.
   On 14 December 2026 main's six such commits (bdd8d08 to a9a5c2b) went onto
   working_branch (7c787d3) without a conflict. The script then renamed 2026 names in 342 files and left no line for
   a hand. The dashboard's pages (JavaScript, HTML, CSS) hold no old name. Its
   Python changes its imports, the cookie `cryoet_results_<port>`, whose token
   is new at every start of the server anyway, and the variable `CRYOET_SSH_LOGIN`,
   which is not read under its old name (step 5). The dashboard's tests,
   show_failure's and the script's, run in that renamed copy, passed: 103.
4. On GitHub: Settings → Transfer ownership to peng-lab, then rename to
   TomoBEAR2. The old addresses redirect, but every clone gets the new one:

   ```bash
   git remote set-url origin git@github.com:peng-lab/TomoBEAR2.git
   ```

5. On each site (Munich, MDC), with no job of the clone queued or
   running. Registries hold absolute paths into the clone, so the old folder name
   stays as a link:

   ```bash
   cd <the clone's parent> && mv cryoet-pipeline tomobear && ln -s tomobear cryoet-pipeline
   ```

   ```bash
   cd tomobear && git remote set-url origin git@github.com:peng-lab/TomoBEAR2.git && git pull
   ```

   In the pipeline's environment, the old install goes first, since its RECORD
   owns the `cryoet` command the new install also writes. No `--no-deps`: the new
   install brings what pyproject.toml asks for.

   ```bash
   python -m pip uninstall -y cryoet-pipeline && python -m pip install -e ".[io,viz,gpu,library]"
   ```

   ```bash
   python scripts/show_setup.py
   ```

   The environment can keep its old name until it is next installed. In
   `~/.bashrc` every `CRYOET_` becomes `TOMOBEAR_`, in the lines that use a
   variable too, such as `MAMBA_ROOT_PREFIX=$CRYOET_WORK/micromamba` from
   `show_setup.py --setup-file` (`-i.pre-tomobear` keeps a copy):

   ```bash
   sed -i.pre-tomobear 's/CRYOET_/TOMOBEAR_/g' ~/.bashrc
   ```

   Until then the assistant reads every old name, and show_setup.py and the
   library's scripts read theirs; the dashboard reads only `TOMOBEAR_SSH_LOGIN`.
6. On the Mac: rename `~/Developer/cryoet-pipeline` to `~/Developer/tomobear`, then
   `git worktree repair`. Claude's memory for this project is kept under the
   folder's path and moves with it; `.claude/settings.local.json` and Codex's
   trust entry in `~/.codex/config.toml` name the old path.
7. One message to the colleagues: the new address, the commands of step 5, and
   that the old names keep working for now.
8. The benchmarking repository: a README line naming the pipeline commits its
   records ran against, transfer to peng-lab under its own name, Archive. Main
   links to it in `docs/entry_and_exit.md` and `docs/roadmap.md`.
