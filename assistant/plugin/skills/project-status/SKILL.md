---
name: project-status
description: Say where a lane's project stands and why something in it failed. Use when the person asks how a project, a lane, a series, a job or an MRA run is doing, whether it finished, how long it has left, what a QC warning means, or why a step or a job failed.
---

# Project status and diagnosis

Paths are from the repository root. The knowledge behind this skill is in
`docs/agent/`: `pipeline_map.md` for the steps, their outputs, QC and logs,
`playbook.md` and its files in `playbook/` for problems met before, one file per
step, and `rerun_recipes.md` for the fixes.

## 1. Find the lane config

Use the config the person names. Otherwise use the file in `configs/lanes/`
whose `[run] project` is the project they mean. If two lanes share the project,
ask which one, or show both. A config copy made for a rerun is the one that
rerun was submitted with: the project's `journal.jsonl` names it.

## 2. Where it stands

```bash
python3 scripts/show_project.py <config>
```

Add `--series <TS>` (repeatable) to look at a few series, or `--json` when you
need the fields. It shows, per series and step:

- the last run and its QC verdict;
- the warnings;
- the lane's jobs: finished, failed, running, or still waiting.

Report what it shows, in a few lines: which series are done, which failed and
at which step, which are running or waiting. Do not paste the whole table unless
asked.

## 3. Where an MRA run stands

A lane's `mra` stage, or any run in `<project>/mra/`:

```bash
python3 scripts/show_mra.py <config>                # the run the lane's [mra] names
python3 scripts/show_mra.py <project>/mra/<name>    # one run
python3 scripts/show_mra.py <project>               # every run, a line each
```

Add `--json` when you need the fields. It reads the run's records and asks
Slurm about the job the run's lock names; it writes nothing. Use it before
reading `plan.json`, a `run.json`, `stops.json` or the job log yourself. It
shows:

- the state: running (the job, its node, its time left), stopped (how the job
  ended, and whether an iteration was half done), finished, or not known when
  Slurm cannot be asked;
- each round: its iterations, its search (low-pass, global or cone, the first
  step and the last pass's), and its passes over the angles;
- each iteration: done, running, left out by early stop, or to come; its time,
  or the estimate; each class's particles; how many changed class; the median
  CC; how far the poses moved; the even/odd FSC shells when early stop measured
  them;
- the checks: classes dropped (V-9), rounds early stop ended (V-15), failed
  attempts with their error, classes still changing in the run's last
  iteration (V-13), a job whose time limit ends before the run;
- about how long is left of the iteration a job is on, or will go on with, and
  of the whole MRA; while a job is on it, when each should be done.

Report in a few lines: where the run is, how long the current iteration and the
whole MRA have left, what the checks flag. Do not paste the table unless asked.

- Refinement levels are passes inside each iteration, against one reference,
  and leave no record (V-13). Never report a pass as done or to come.
- The estimate is the run's own search rate times the orientations each
  iteration still to come tries. Give it as "about"; "rough" means a box no
  finished iteration searched at. There is none before the first iteration has
  finished.
- The current iteration's estimate is what it has left; after a stopped job, it
  counts from the iteration's start, since a half-done attempt is not kept.
- The whole MRA's estimate counts every iteration to come. With early stop on,
  the status says so, and the run may end sooner: say it. With early stop off,
  do not say it could.
- A run stopped by a time limit, or with an iteration half done, carries on
  from its last finished iteration when it is submitted again: for a lane,
  `--from-stage mra` after the dry run and a yes (`lane-config` skill).
- The CC compares iterations within a round only. The even/odd FSC is never a
  resolution (V-15).
- A job still waiting in the queue holds no lock and is not in the status:
  `squeue --me` shows it.

## 4. Why a step failed

```bash
python3 scripts/show_failure.py <config> [--series <TS>] [--step <step>]
```

For each failed step it gives the step's lines from its Slurm log: the command,
the error lines and the tail. It also gives the logs the step's programs wrote
while it ran. Read these before anything else. Open a whole log only around the
lines an excerpt points at.

After the failures it lists what is not failing now but did fail: steps that
failed in a job and passed when run again, with those jobs, and steps that ran
but whose result failed QC, with the first warning. "0 failed steps" means
nothing is broken now, not that nothing ever failed: say which of these it
lists. A QC failure is a verdict on a result, not a crash; its details are in
`show_project.py`.

A job that stopped before `lane.sbatch` printed its header ran no step, so it
is no failed step. The first line counts such jobs ("1 job stopped before the
pipeline started"), and each is listed with its log's lines and what Slurm says.
The cause is in the job's environment: the environment's activation, IMOD's
startup script, the config. The setup check on a GPU node finds what the job's
environment lacks: give the person its `srun` command, as the install skill
does (`setup.md`, "On a GPU node").

Two more sources, where needed:

- `python3 scripts/show_series.py --project <project> --series <TS>`: what one
  series has, and its QC documents;
- `sacct -j <job id> -o JobID,State,ExitCode,Elapsed,MaxRSS,ReqMem,Timelimit`,
  and `squeue --me`: what Slurm knows, such as a time limit, memory, or a
  node failure.

## 5. Name the cause

1. Look the symptom up in the file of its step in `docs/agent/playbook/`;
   `docs/agent/playbook.md` lists the files. Each also says what a healthy run
   looks like and what the code already checks.
2. Do what the entry's "How to confirm" says before naming its cause, and say
   which source the entry has.
3. If no entry fits, describe what the evidence shows. Say what is missing to
   go further, and stop there. That is a complete answer.

Every conclusion cites a file and line, a QC field, or `sacct`. Two readings
that both fit are both given, with what would tell them apart.

## 6. Propose what to do

Propose only a recipe from `docs/agent/rerun_recipes.md`, with its parameters
filled in, and say why that recipe fits. If none fits, say so and ask; do not
invent one. To submit, follow the `lane-config` skill: dry run, show, explicit
yes, then the same command with `--reason`.

Hand over to a person, with the evidence gathered, in these cases:

- a playbook entry says to stop;
- the failure reproduces with nothing changed;
- the cause looks like a bug in the code.
