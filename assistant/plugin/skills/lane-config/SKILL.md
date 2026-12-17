---
name: lane-config
description: Write or change a lane config (a TOML file in the format of configs/lanes/example.toml), check it, and submit it after a dry run and an explicit yes. Use when the person describes data to process, wants a new lane, a changed parameter, a rerun with other settings, an MRA classification (also of one class of an earlier MRA again), or one of the recipes.
---

# Lane config: write, check, submit

Paths are from the repository root. The keys, and how to choose them, are in
`configs/lanes/example.toml` and `docs/agent/pipeline_map.md`. The safe ways to
rerun are in `docs/agent/rerun_recipes.md`.

## 1. A rerun: first, is a job on the series?

A rerun is anything submitted to a project that already exists: a changed
parameter, a resume, a recipe, a new lane on the same project. Follow "Before
any rerun" in `docs/agent/rerun_recipes.md`. Do its first step before you ask a
question or propose a plan: check that no job is working on the series.

```bash
squeue --me                                # your queued and running jobs
python3 scripts/show_project.py <config>   # the project's jobs and their logs
```

The `series` line at the top of a job's log names the series it works on.
`show_project.py` prints the log's path from the repository root. A job still
queued has no log yet: the `submitted` entry of `<project>/journal.jsonl` that
holds its ID names its series. Count a job of the project whose series nothing
names as working on all of them.

If a job is working on a series the request touches:

- An MRA run (`--from-stage mra`, or a config copy with `from_run`) beside an
  MRA job of another run may go now. Both only read the extracted particles, and
  each writes its own run, `<project>/mra/<name>`, so the dry run does not count
  that job as busy. Give the new run its own `name`, show the dry run, and say
  that the two share the GPUs, so the new one may queue. The dry run still
  refuses an MRA job of the same run, a run on the classes of a run that has not
  finished, and any job that writes the series' files.
- Steps that all write under labels of their own, such as a branch from its own
  alignment on (`[lane] alignment_variant`, submitted from the stage after the
  shared ones), beside an MRA job whose particles neither carry those labels nor
  descend from them, may go now, and so may that MRA beside such steps. Neither
  writes what the other reads. The dry run lists the job under "not waiting for
  these jobs", with the labels on each side; show that line. It still refuses
  steps every lane shares (motion correction, the coarse alignment, and the
  alignment and CTF fit of a lane that does not align on its own), steps under
  the particles' label or one they descend from, and a job of steps whose config
  changed after it was submitted.
- A job of another project is not on these series, even when its name begins
  with this project's (`ryr1-tutorial-2-mra` beside `outputs/ryr1-tutorial`):
  the dry run tells them apart by the journal, the job's log, the folder it was
  submitted from and the project folders beside this one.
- Anything else:
  - Do not submit now. Name the job: its ID, name, state and series.
  - Say why as what would happen, not only as a rule. Both jobs would write the
    same files, and the registry refuses the later of their two commits: that
    step fails with nothing registered, and has to run again once the other job
    has ended.
  - Offer to prepare the config copy now. The dry run, the yes and the
    submission come once the job has ended, when the person comes back: the
    dry run refuses a busy series, and a submission must follow its dry run
    within 30 minutes. Never wait for it here, even when asked to: the
    instructions' Never section says what to do instead.
  - Cancelling the job needs its own explicit yes. Say first what it stops:
    everything the job has left, on every series, not only this one.

## 2. Start from the closest config

| The person wants | Start from | Written to |
|---|---|---|
| a new dataset | `configs/lanes/example.toml`, with the rows marked *site* copied from the closest lane at the same site (`docs/agent/lane_questions.md`, step 2). Never another lane's other values: they are that lane's choices | `configs/lanes/<name>.toml`; the client asks the person to approve the new file |
| a one-off rerun or a test | a copy of the lane's own file | the project space or the site's scratch, never `/tmp` |
| a permanent change to a lane | nothing written: propose the edit | the person makes it, with a comment saying what changed, when and why |

Never edit an existing file in `configs/lanes/`. A lane file is the record of
how the lane's results were made. Paths inside a config copy stay relative to
the repository root.

## 3. Fill it in

- **A new dataset.** Follow `docs/agent/lane_questions.md`. It says, for every
  key, whether the value comes from the data, a card, the site, a rule or the
  person, and which questions to ask.
  - First read what can be read: the folder (below), the closest lane at the
    same site, and any instrument or sample card.
  - Then show the person what was read, and ask what is left in one message,
    each question with its default. Do not ask for a value that was read.
  - The goal ("up to particle picking") sets the last stage's `until`.
  - Say whether the lane's combination of input, alignment and membranes has
    run on real data.
- **The data.** For `[lane] input`, `[data]` and `[run] series`, read the folder
  with `scripts/show_folder.py`, never with Python of your own. The tool's verdict
  comes from the pipeline's own functions, which `init` and `import-tilt-stack`
  run:

  ```bash
  python3 scripts/show_folder.py <folder>                        # tree, names, mdocs
  python3 scripts/show_folder.py <frames folder> --pattern '<re>' # names, no mdocs
  ```

  Without mdocs, write the pattern from the fields the tool prints, as
  `docs/agent/data_folders.md` says (the main naming schemes first). Then run the
  tool again with `--pattern`, until every series is accepted. Show the person
  the table of series, tilts, angles, frames and pixel size, and its warnings.
  Ask them to confirm that this is what was collected, and compare it with the
  tilt scheme they describe or the instrument card. Only then copy the tool's
  config fragment into the config. If the tool says there is no entry, or
  refuses, say so and stop. Do not bend the data into another input.
- **Beads and the axis.** When no card or person says whether there are gold
  beads (question 3), or nothing gives the tilt axis (question 7), draw the
  tilts with the arguments `show_folder.py` accepted:

  ```bash
  python3 scripts/show_tilts.py <frames folder> --pattern '<re>'   # or --mdocs <folder>
  python3 scripts/show_tilts.py --stack <stack.mrc> --mdoc <mdoc>
  ```

  It reads one series unless `--series` or `--all` says more, writes a PDF
  under `outputs/tilt-previews/`, and prints the bead-like spots, their size and
  the axis. Give the person the PDF's path and those lines as defaults to
  confirm. The axis is a line without a sign: say that its two signs give
  tomograms of opposite hand. It does not read EER movies.
- **Data made elsewhere.** Tomograms, picks or particles from another program
  make a lane of input `tomograms`, `picks` or `particles`: the import is its
  first step, and `[data]` answers the import's questions
  (`docs/entry_and_exit.md`, "Same questions, listed answers"). Read the files
  with `scripts/show_imports.py`, never with Python of your own:

  ```bash
  python3 scripts/show_imports.py tomograms <folder or volumes>
  python3 scripts/show_imports.py picks <file> --tomogram <the volume picked in>
  python3 scripts/show_imports.py particles <Dynamo data folder> [--table <.tbl>]
  ```

  It gives each answer with what it rests on (the header's history, the wedge
  measured in the volume, pytom's job file, the table's columns) and leaves the
  rest as commented questions in its fragment. A commented line that already
  holds a value is a proposal: ask it with that value as the default. Show the
  person both, and ask the questions in one message. What was done to the
  volumes (`processing`) and the series of each tomogram number are always
  theirs to say: the history can show IMOD's CTF correction, but not a denoising
  or a wedge filling done after the reconstruction. An orientation or
  a format not on the list is refused: say what measuring it needs, as the tool
  does, and stop. A picks lane needs the tomogram's answers too: read the volume
  with `tomograms` as well.
- **The source of every value.** Next to every value you set or change, write a
  comment saying where it came from:
  - the person (who, and when);
  - a header (the movie, the mdoc, the EMDB entry);
  - a rule (the documented default, or the comment in `example.toml`);
  - a guess, labelled as one.

  An instrument card or a sample card, in the form of
  `docs/agent/templates/instrument_card.md` and `sample_card.md`, counts as a
  source.
- **Defaults stay unless there is a reason.** The code's defaults for the mask,
  the box, the low-pass and the angular step already follow the lab's rules.
  Change one only with a reason, and write the reason.
- **The template.** Ask the person for the EMDB entry or the map. If they know
  none, the `emdb-template` skill proposes one to three for them to choose.
- **A membrane particle.** When question 4 is yes, always tell the person that
  the membrane filter exists and that it is not safe, as question 4a says, and
  write `[membrane_filter]` only if they ask for it: it is off by default. Say
  what it does in one line: it keeps the picks near a segmented membrane whose
  template axis lies within 30° of the membrane normal, which random
  orientations do 13% of the time. Say what it cost on RyR1 (P-11 in
  `docs/agent/playbook/picking.md`): it dropped the particles seen from the top,
  whose membrane, flat in the lamella, the missing wedge removes and MemBrain
  never segments; and a template with membrane in it matches a bare membrane
  with its axis along the normal, so those picks pass it (G-4 in
  `docs/agent/playbook/membranes.md`) and the target's share did not rise. Say
  where it can still help: a membrane protein whose alignment does not converge
  without an orientation prior. If they want it, write it as `example.toml`
  does: `max_distance_angstrom` from question 4, and `normal_angle_deg = 0` for a
  particle that crosses the membrane or lies in a layer on it. The axis is z,
  the symmetry axis when `[pick] z_axis_symmetry` is set. For a map without
  symmetry, say the z axis may not be the normal and the filter's QC will show
  it. Suggest a dry run first, and `scripts/compare_filter_classes.py` once an
  MRA run exists.
- **The MRA.** Once the lane is filled in up to picking, ask question 10 of
  `docs/agent/lane_questions.md`: the MRA right after picking, or the picks
  looked at first? Either way write the `mra` stage of `example.toml`, with the
  partition, GPUs and time of the site's GPU stage. Write `[mra]` only for what
  the person changes, each with its source: the defaults are the lab's rules,
  and the dry run shows them. The answer decides the submission (section 5).
  With no MRA at all, leave the stage out.
- **Values you cannot fill in.** Ask. Do not leave a placeholder from
  `example.toml` in a config you submit.

## 4. Check it

```bash
python3 scripts/run_series.py --project <project> --config <config> --series <TS> --list-steps
```

This lists the steps the config's choices give. It also refuses any key the
pipeline does not read, names it, and suggests what it was probably meant to
be. Fix every key it names.

## 5. Dry run, yes, submit

A lane:

```bash
python3 scripts/submit_lanes.py --dry-run <config> [--from-stage <stage>] [--overwrite]
```

A lane with an `mra` stage:

| The person said | Submit |
|---|---|
| the MRA right after picking | the whole lane: the MRA job waits for the extraction |
| look at the picks first | `--until-stage <the stage that ends at extract-particles>`; later, when the person asks for the MRA, `--from-stage mra` |
| another MRA of the same particles | a config copy with another `[mra] name` and the changed keys, `--from-stage mra` |
| "class x looks good: run only its particles again", with other settings or not | a config copy with `[mra] from_run` (the earlier run's name), `from_classes` (its class numbers, from its report), a new `name` if the default does not suit, and the changed keys; `--from-stage mra` |
| "refine class x locally", "align class x against its own average", one class without classifying | a class run as above with `seeds = ["map"]`, `reference` = that run's average of class x after the iteration the particles come from (`<project>/mra/<run>/ite_<NNNN>/average_<x>.mrc`), and `global_rounds = 0`; the shift limit stays the rule's 3 px unless the person names another (`shift_limit_px`); `--from-stage mra` |
| "a mask without the membrane", "mask the membrane out" | first the mask: `python3 scripts/make_mra_mask.py --box <the particles' box> --pixel <their A/px> --diameter <[pick] particle_diameter_angstrom> --z-from <px> --z-to <px> --average <the class average> --out <project>/masks/<name>.mrc`. Show the person the PNG it writes beside the mask, and change `--z-from` and `--z-to` until the bilayer lies outside the contour and the protein inside. Then the run's config copy names it in `[mra] mask_file` |
| "filter the picks again", another angle tolerance or distance, "the filter dropped too many" | a config copy with the changed `[membrane_filter]` keys, each with its reason (the filter's QC, P-10 in `docs/agent/playbook/picking.md`), and its stages replaced by one CPU stage `from = "filter-picks"`, `until = "extract-particles"`, then the `mra` stage if the person wants the MRA again; `--from-stage` that stage and `--overwrite`, which replaces the filtered picks and the particles. The filter itself takes seconds |
| "more rounds", "more iterations", "run the last round longer", "a finer angular search" | a config copy with another `[mra] name` and only the keys the person named: `rounds` (how many steps from the first low-pass to the last, at least 2), `iterations` (one number, or one per round), `refine_levels` (0 or more: how often each iteration halves its angular step around a particle's best angle, against the same reference; more iterations are not more refinement); `cone_steps` and `global_rounds` must still fit the rounds; `angular_step_deg` (one or one per round) only when the person gives the steps in degrees, in place of the atan step, refined `refine_levels` times from it. Show the dry run's rounds before the yes; `--from-stage mra` |
| Dynamo's own round settings by name: "low", "high", "inplane_range", "inplane_sampling", "refine_factor", "dim", "area_search", "area_search_modus", "mask_classification", "sym" | a config copy with another `[mra] name` and only the keys the person named, each one value or one per round: `lowpass_angstrom` (or `lowpass_nyquist`) for low, in place of first to last; `highpass_px` for high; `inplane_range_deg`, `inplane_step_deg`; `refine_factor`; `search_box_px` for dim; `shift_limit_px` for area_search; `shift_centre` ("box" = modus 1, "previous" = modus 2). A classification mask ("mask_classification", "cmask", "classify on the head only") is `classification_mask_file`, a mask in the particles' box made as `mask_file`'s is; the search and the averages keep the alignment mask. A symmetry ("sym", "C4", "symmetrize") is `symmetry`, "cN" one or one per round: the references are symmetrized, the class averages are not. A helix ("helical", "h", "twist and rise") is "h[dphi,rise]": the twist in deg and the rise in px of the particles' box per copy, with `global_full_box = true` (Dynamo takes the rise in px of the box it symmetrizes); a third number is Dynamo's repetitions, never a C order for the helix, which Dynamo drops and the lane refuses. An axis off the box centre ("axis_offset", "the axis is not centred") is `symmetry_axis_offset_px = [ox, oy]` beside `symmetry`, only from a measurement the person has (`scripts/rotational_symmetry.py --order <N>` on the average the run starts from); the particles are moved onto the box's axis, as Dynamo's setup moved them. Dynamo's "dN" is refused (it is not dihedral), as are icosahedral operators and "cbo". Dynamo's other area_search_modus values, flips and thresholds are not ported: say so, never map them onto a key. Show the dry run's rounds before the yes; `--from-stage mra` |
| "stop when the classes settle", "end early when it converges", "don't run iterations that change nothing" | a config copy with another `[mra] name`, `early_stop = "fsc"`, and `stop_patience` only when the person names one (else RELION's 1). A round ends once no class's even/odd FSC at 0.5 reaches a finer shell than its best for that many iterations in a row, so it shortens only rounds of more than one iteration: with the default one per round, say so and ask how many `iterations` the person wants. That FSC is a convergence signal, never a resolution: both halves were aligned to one reference. Show the dry run's early stop line before the yes; `--from-stage mra` |
| "symmetry expansion", "C4 expansion", "each subunit on its own" | the local class run above with `symmetry_expansion = <N>` (4 for RyR1); `global_rounds = 0` is required. `symmetry_axis_offset_px = [ox, oy]` only from a measurement the person has, `scripts/rotational_symmetry.py --order <N>` on the class average; otherwise leave it out |

For a class run again, name the earlier run and its iteration as the report
shows them. `from_iteration` is its last unless the person names another, and the
particles start at the poses that iteration gave them unless `start_poses =
"picked"`. The dry run says how many particles the classes hold. A class smaller
than two subsets of 300 needs `subset_particles`, or other seeds: say so when
the dry run refuses it.

A local run of one class is the control of the same run with a mask or with
symmetry expansion: when the person asks for one of those and the plain run of
that class is not there, offer it first, and give each run its own `name` (the
dry run refuses a second run under one name with other settings). Before an
expanded run, tell the person two things. The copies are the same particles
turned, so their average at the start is the N-fold symmetrised map by
construction, and a fourfold average afterwards shows nothing by itself. After
the run, `python3 scripts/symmetry_copies.py <the run's folder>` says whether
the copies kept their own turns (docs/symmetry_expansion.md).

A recipe, which is one of the experiments written in advance:

```bash
python3 scripts/submit_recipe.py --list
python3 scripts/submit_recipe.py --dry-run <recipe> <config> [--series <TS>] [--set NAME=VALUE] [--overwrite]
```

Then:

1. Show the person what the dry run printed:
   - the jobs and their stages;
   - for an MRA, its run folder, its particles, and the settings that are not
     the lab's rules;
   - every "would refuse" line, and what it means;
   - every value under "set where the lab's rules leave the key unset", and
     where each came from: the person's request or a reason in the lane's
     comments. Take out one with neither before asking;
   - with `--overwrite`, the outputs it may replace.
2. If it refused anything, fix the cause and run the dry run again. If it
   refused a busy series, stop there until the job has ended, as section 1
   says.
3. Ask whether to submit, in words, naming `--overwrite` if it is there (that
   needs its own yes) and quoting the reason the journal will keep; never with
   the command line.
4. After an explicit yes, run the same command, word for word, without
   `--dry-run`, within 30 minutes. Add `--reason "<what was asked, by whom>"`:
   the reason you quoted.
5. Report the job IDs it printed, and the command that shows how the jobs are
   doing: `python3 scripts/show_project.py <config>`, and for an `mra` stage
   `python3 scripts/show_mra.py <config>`, which also says about how long the
   MRA has left once its first iteration has finished.

If anything changes after the yes, the yes no longer covers it: run the dry run
again and ask again. The config, the series, the stages, `--overwrite` and the
parameters all count as changes. The scripts refuse a submission that differs
from the last dry run. When they refuse, show the refusal and follow it.
