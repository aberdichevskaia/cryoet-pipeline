# Pipeline map

Every step of a lane, in the order the code runs them. For each step: the lane
keys that set it, the `tomobear` flags they become, where the outputs, QC records,
and logs land, and what the QC checks.

The sources of truth are [`scripts/run_series.py`](../../scripts/run_series.py)
(the step order and the mapping from keys to flags) and
[`configs/lanes/example.toml`](../../configs/lanes/example.toml) (the keys, with
comments on how to choose them). If this file disagrees with them, they are
right; fix this file.

## How a lane runs

```text
lane TOML
  → scripts/submit_lanes.py   checks every config, runs `tomobear init` for a new
                               frames project, submits one Slurm job per
                               [[run.stage]], chained with afterok
  → scripts/lane.sbatch        activates the environment and IMOD, runs the
                               preflight checks, then run_series.py --execute
  → scripts/run_series.py      for each series in turn, one `tomobear <step>` per
                               step from..until; stops at the first failure
```

- **The order is code.** The config chooses three things only: `[lane] input`
  (`frames` or `stack`), the alignment method (`[fiducials]`: beads or patches),
  and whether membranes are segmented (`[segment]` present or not). A lane of
  files made elsewhere, `[lane] input` `tomograms`, `picks` or `particles`,
  begins at their import instead (step 1″): it has no alignment, and the
  sections of the steps before its import are refused. List a
  lane's steps with
  `python3 scripts/run_series.py --project P --config C --series X --list-steps`.
- **Stages** are consecutive slices of that chain, each one Slurm job over every
  series, with its own resources. A gap or an overlap between stages is refused
  before anything is submitted. A stage may start mid-chain:
  `ryr1-bin8.toml` starts its CPU stage at `build-ctf-stack`.
- **When a step fails**, the job stops and the Slurm log says
  `FAILED at <step> (exit N) for <series>` with the `--from` to resume from.
  Steps after the failure, and series after the failed one, do not run.
- **Unknown keys are refused.** A key that no step reads stops `run_series.py`
  and `submit_lanes.py` before anything runs: a misspelling, a key in the wrong
  section, an unknown section. The refusal names every such key at once, with the
  key it was probably meant to be. The table of keys is `LANE_KEYS` in
  `run_series.py`. Before 27 October 2026 such keys were ignored, and the step ran
  with its default.
- **Submitting leaves a record.** Since 28 October 2026 every dry run and every
  submission of `submit_lanes.py` is appended to `<project>/journal.jsonl`. An
  entry holds the plan, the user and the client. A submission also stores the
  config text, its diff against the lane file it was copied from, the commit,
  `--reason` and the job IDs. Since 24 November 2026 a dry run that would
  refuse, for a project folder not made yet, is not recorded: it says so and
  leaves no folder behind.
- **Recipe scripts go through `scripts/submit_recipe.py`,** with the same checks
  and the same journal: `ctf-window`, `pick-ablation`, `null-decoys`, `repick` and
  `average` (`--list` says what each runs). One recipe is one job, named
  `<project>-<recipe>`, on the partition of the lane's stage that runs the step it
  repeats, with the recipe's own CPUs, memory and time. Its parameters come from
  `--set NAME=VALUE` only; one left in the shell is refused. Outputs already under
  its labels are a problem without `--overwrite`.
- **Outputs are replaced only with `--overwrite`,** for that one submission.
  `OVERWRITE` set in the shell is refused.
- **A series that is busy is refused.** If a queued or running job of the same
  project works on a series the lane would run, the dry run and the submission
  both refuse it. The job's series come from the journal or its log. A job named
  `<project>-<stage>` that neither accounts for counts as being on every series.
  Only the user's own jobs are asked about.
- **A submission from the assistant has to be the dry run it showed.** It needs
  `--reason`, and it is refused unless the config's latest journal entry is the
  same person's dry run of exactly this plan: no problems, at most 30 minutes old.
  For a recipe, the latest entry of the same recipe on the same series counts,
  so dry runs of the lane and of recipes on one config do not stand in for each
  other.
- **`[lane] variant`** labels the outputs from `build-final-aligned-stack` on.
  Everything before it is shared by every lane in the project and unlabelled.
  So is the CTF fit stack and the CTF model, so that any lane can use them.
- **`[lane] alignment_variant`**, set, makes a branch: a lane that aligns its
  series on its own, beside the alignment the project's other lanes share, such
  as AreTomo2 beside the beads (since 24 November 2026).
  - Its fiducial steps, fine alignment, CTF fit stack and CTF fit carry this
    label, as their `--variant`. Its steps from `build-final-aligned-stack` on
    carry `[lane] variant` and read the alignment and the CTF fit with
    `--alignment-variant`, which never falls back to the shared ones: the shared
    CTF fit holds the shared alignment's tilt angles, which `correct-ctf`
    refuses for another alignment's stack.
  - Motion correction and the coarse alignment stay shared. The branch's lane
    file has stages for them, because stages cover the whole chain, but they
    are never submitted from it.
  - The shared lane's unlabelled steps take the shared fiducials and alignment
    beside the branch's labelled ones. `show_project.py`, `show_failure.py` and
    the overwrite check of `submit_lanes.py` count a run for the lane whose
    label it carried: timing rows record the label since 24 November 2026, and a
    job's log has it in each step's command.
  - It must differ from `[lane] variant`, and a lane of imported input refuses
    it. The RyR1 tutorial's branch is
    `docs/tutorials/ryr1/ryr1-tutorial-161-aretomo.toml`, not run yet.
- **`[lane] tomogram_variant`**, set, picks another particle in tomograms the
  project already holds: the ones another lane reconstructed or imported under
  that label, such as a second species beside the ribosomes (since
  18 December 2026). Nothing before picking is run again.
  - It needs `[lane] input = "tomograms"` and its own `[lane] variant`. It
    reads `[template]`, `[pick]`, `[membrane_filter]`, `[extract]`,
    `[executables]` (pytom's four) and `[mra]`. `[data]`, `[segment]` and the
    sections of the steps before picking are refused: they belong to the lane
    that made the tomograms. A copy of that lane's file is told all of them at
    once.
  - Its chain is `prepare-template`, `pick-particles`, `[membrane_filter]` if
    present, `visualize-picks`, `extract-particles`, and its stages start at
    `prepare-template`. The template and the search read the tomogram (and the
    search its membranes) with `--variant <tomogram_variant>` and write with
    `--output-variant <variant>`; the search takes its own template by
    `--template-variant <variant>`. The steps after them find the tomogram from
    the picks' own record. Every output carries the lane's own label, and its
    MRA reads its particles as any lane's.
  - The other lane's membranes bound the search only with `[pick]
    use_segmentation_mask = true`; left out, it renders
    `--no-use-segmentation-mask`, since they were segmented for that lane's
    particle. Without `[segment]` of its own, that is the one way it uses
    membranes.
  - `submit_lanes.py` looks in the registry before the queue: a series with no
    full tomogram under the label, membranes asked for and none under the label,
    and, for tomograms that lane imported, a missing `[pick] low_pass_angstrom`
    or `ctf_weighting = true` are refused. Without `[run] series` the lane takes
    every series that has a tomogram under the label. A job of the other lane
    on the same series is busy for it, as any job is.
  - Its combination is "tomograms of another lane", which has not run on real
    data.

### Which combinations have run on real data

Of the eight combinations of input, alignment and membranes, two had run on
real data as of 27 October 2026:

- **stack + patches, no membranes:** `ribo-bin8.toml`, EMPIAR-11538.
- **frames + beads + membranes:**
  - `gag-bin8.toml`, EMPIAR-10164, MRC movies;
  - the RyR1 lanes at MDC, TIFF movies.

The other six produce valid commands but have not been run. Nor has any lane
of EER movies, which `tomobear init` has read since 5 November 2026. A frames
lane whose `[data] frames` folder holds EER movies counts as an input of its
own, "EER frames", in each of its four combinations.

Of the lanes of files made elsewhere (since 17 November 2026), one has run on
real data:

- **tomograms + membranes:** the test of a tomograms lane
  (`scripts/tomograms_lane_test.py`) on `gag-bin8.toml`'s TS_01, in Munich on
  19 November 2026, from the import to the extraction. The volume was that
  series' tomogram as IMOD's tilt wrote it, turned by `clip rotx` as etomo hands
  one over; it came from this pipeline, so no colleague's volume has run yet.

`tomograms, no membranes`, `picks` and `particles` have not, nor has a lane in
another lane's tomograms (`[lane] tomogram_variant`). `import-picks` has
run by hand on the Mac (EMPIAR-10164 TS_01 and its Gag picks), and
`import-particles` only on synthetic particles.

`scripts/submit_lanes.py` warns a lane of any combination not listed here that
it is the first, in its dry run and when it submits. The list is
`RUN_ON_REAL_DATA` in `scripts/run_series.py`, and a test holds this one to it.
Keep the README in step too.

### Where things are

Paths are relative to the project directory (`[run] project`), with `<TS>` for
the series id.

```text
artifacts.json              the registry: every artifact, its path and parameters
manifests/<TS>.json         per series: tilt images, angles, raw pixel size, notes
step_timings.jsonl          one line per step run: seconds, disk delta, exit code,
                            and (from 27 October 2026) the lane that ran it
emdb-cache/                 maps fetched from EMDB
reports/                    PDF reports (`tomobear report`)
qc/<TS>/<step>/             QC records (JSON) for most steps, see below
```

The Slurm log of a lane job is `slurm-<project name>-<stage>-<job id>.log` in
the directory the job was submitted from: the repository root, for the jobs
`submit_lanes.py` submits. A job submitted by hand from another folder logs
there, under the job name it was given; `sacct -j <job id> -o WorkDir` says
where, and `show_project.py` and `show_failure.py` look there too. The log holds
the job header (node, GPU, environment, the config, the steps), the preflight
result, a `# ---- <TS> (<lane>) ----` line for each series with every command as
run under it, the time and disk used per step, and the failure line.

External programs write their own logs next to the step's outputs, named after
the program: `<TS>_..._beadtrack.log`, `<TS>_fine_tiltalign.log`,
`<TS>_..._newstack.log`, and so on. The real error is often in these, not in the
Slurm log.

### Reading results

- `python3 scripts/show_project.py <lane config>` shows every series of the lane
  at once.
  - Per step: the last run and its exit code (from `step_timings.jsonl`), and
    the QC verdict.
  - Below the table: the crashes with the Slurm log that holds them, the QC
    records that did not pass with their warnings, and the lane's jobs. Where
    `sacct` and `squeue` can be run, it adds their state and the jobs still
    waiting.
  - Shared steps count whichever lane ran them. Labelled steps count only
    under the lane's variant, so experiments under other labels are left out.
    A job's failure of a labelled step counts only for the lane the job ran,
    which its log names. Lanes of one project share job names, so the jobs list
    gives each job's lane.
  - `--json` gives the same for a program; `--series` narrows it.
- `python3 scripts/show_failure.py <lane config>` shows, for every step that
  failed, the lines that matter.
  - From the step's part of the Slurm log: the step's command, the lines that
    look like errors, and its last lines.
  - From the logs its programs wrote while it ran: each command that exited
    non-zero, with its error output and exit code.
  - A job that stopped in its preflight, or stopped in the middle of a step,
    counts as a failure too. A failure fixed by a later run does not. Another
    lane's preflight stop counts only if every step that job was to run is
    shared.
  - After the failures, without excerpts: each step that failed in a job and
    passed when run again since, with those jobs; and each step that ran but
    whose result failed QC, with its QC file and first warning. "0 failed steps"
    means nothing is broken now, not that nothing ever failed.
  - The output is bounded and carries line numbers. `--series`, `--step` and
    `--json` work as above.
- `python3 scripts/show_series.py --project P --series TS` — the series'
  artifacts, its alignments, every QC record with status and warnings, and what
  to open in 3dmod or ChimeraX. `--kind` narrows the artifact table.
- `python3 scripts/show_timings.py` over `step_timings.jsonl` — time and disk
  per step.
- `tomobear report` — the PDF report for biologists.

Every QC record has a `status` (`pass`, `warning`, `fail`) and a list of
`warnings` in free text. A QC failure does not stop the chain by itself; the
step exits 0 and the next step runs.

## The steps

Required keys are marked with `*`. The arrow shows the flag a key becomes. A key
that is absent adds no flag, and the command's own default applies.

### 0. `tomobear init` — frames lanes only, project-level

Run by `submit_lanes.py` on the submit node for a frames lane whose project does
not exist yet. On a folder that holds a registry, plain `init` refuses, since it
would start the registry empty. Series join an existing frames project with
`--add-series`, which writes manifests for the series it has none for and keeps
its registry and other manifests; `submit_lanes.py` refuses a lane naming such
series and prints that command, for the person to run.

- Keys: `[data] frames`* → `--frames`; exactly one of `mdocs` → `--mdocs` and
  `frames_pattern` → `--frames-pattern`; `pixel_size_angstrom` →
  `--pixel-size`; `[run] series` → `--tilt-series`, once per series.
- Writes: `manifests/<TS>.json`, a new `artifacts.json`; with `--add-series`,
  only the new series' manifests, and `project.json` lists the additions.
- Prints the tilts and angle range found per series. Check them before the jobs
  run, especially with `frames_pattern`.

### 1. `prepare-tilt-series` — frames lanes

Motion correction, then the tilt stack from the corrected sums.

- Keys: `[motion] backend`* → `--motion-backend`; `storage_policy` →
  `--storage-policy`; `gpu` → `--motioncor3-gpu`; `patch_x`, `patch_y` →
  `--motioncor3-patch-x`, `--motioncor3-patch-y`; `pixel_size_angstrom` →
  `--motioncor3-pixel-size`; `gain_reference`, `gain_rotation`, `gain_flip` →
  `--motioncor3-gain`, `--motioncor3-gain-rotation`, `--motioncor3-gain-flip`;
  `ftbin` → `--motioncor3-ftbin`; `[executables] motioncor3` →
  `--motioncor3-executable`. With MotionCor3, `--device cuda` is always added.
- Writes: `corrected/<TS>/` (one sum per tilt), `stacks/<TS>/` (the tilt
  stack). MotionCor3's working files are in `motion/motioncor3/<TS>/`, its logs in
  `logs/motioncor3/<TS>/`.
- QC: `qc/<TS>/motion/<TS>_motion_qc.json`, when MotionCor3 aligned patches.
  `fail` names the tilts where at least half the patches moved more than 1.5 nm
  against the whole frame: their sums are cut into displaced tiles. Per tilt,
  the corrected sum's `patch_alignment` in the registry. It stops nothing.
- Preflight in `lane.sbatch`: `$MOTIONCOR3` is executable, its libraries load
  (`ldd`), and it has code the job's GPU can run (`cuobjdump`).
- `storage_policy`: `working` keeps Zarr; `debug` (the command's default) writes
  one float32 MRC per tilt and fills disks.

### 1′. `import-tilt-stack` — stack lanes

- Keys: `[data] mdoc`*, `stack`*, with `{series}` replaced by the id →
  `--mdoc`, `--stack`; the id → `--tilt-series-id`.
- Writes: the manifest, the registry entries, and `stacks/<TS>/`. Refuses if the
  stack or the manifest exists already.

### 1″. The imports — lanes of files made elsewhere

The import is the lane's first step, and `[data]` holds the answers it asks for
([entry_and_exit.md](../entry_and_exit.md)). Every import takes `--variant` from
`[lane] variant`, and every step after it finds what it entered by that label.
`--overwrite` is never given to an import: the same files with the same answers
are imported once, and other answers go under another variant. `submit_lanes.py`
checks the files and the answers on the imports' lists before the queue.
`scripts/show_imports.py` reads the files and proposes the answers.

- `tomograms`: `import-tomogram`, then `[segment]` if present, `prepare-template`,
  `pick-particles`, `[membrane_filter]` if present, `visualize-picks`,
  `extract-particles`. Keys: `[data]
  tomogram`*, `tilt_angles`* (with `{series}`) → `--volume`, `--tilt-angles`;
  `orientation`* → `--orientation`; `processing`* (a word or a list) →
  `--processing`; `tomogram_pixel_size_angstrom` → `--pixel-size`. `[pick]
  low_pass_angstrom` is required, since there is no fine alignment to derive it
  from, and `ctf_weighting = true` is refused: the tomograms have no CTF fit here.
- `picks`: `import-tomogram` as above, `import-picks`, `visualize-picks`,
  `extract-particles`. Keys: `[data] picks`* → `--picks`; `picks_format`* →
  `--format`; one key per format (`template_box_px`, `csv_columns`,
  `coordinate_units`, `coordinate_origin`, `relion_tomo_name`,
  `relion_tomograms_star`, `relion_tilt_series_pixel_size_angstrom`,
  `imod_object`, `dynamo_tomograms` → `--dynamo-tomogram` of the series),
  each refused with another format; `picked_in` → `--picked-in`; `[pick]
  particle_diameter_angstrom`*, its one key here → `--particle-diameter`.
- `particles`: `import-particles` alone, then the `mra` stage. Keys: `[data]
  particles_folder`*, `particles_table`* → `--folder`, `--table`;
  `particles_series`* (`{TS_01 = 1}`) → one `--series 1=TS_01` per series, and
  `--only-series` this one; `particles_pixel_size_angstrom` → `--pixel-size`.
  The MRA's diameter is `[pick] particle_diameter_angstrom` or `[mra]
  diameter_angstrom`.

### 2. `align-tilt-series` — coarse alignment

- Keys: `[align] binning`* → `--binning`; `min_std_ratio`* →
  `--min-std-ratio`; `tilt_axis_angle` → `--tilt-axis-angle`. That last key is
  required with `frames_pattern`, since nothing else gives the axis.
- Writes: `alignments/<TS>/` (transforms; `tiltxcorr` and `xftoxg` logs).
- Views with too little variance (`min_std_ratio`) are excluded and listed.

### 3. `qc-coarse-alignment`

- Keys: `[qc_coarse] preview_binning`* → `--preview-binning`;
  `residual_warning_px`* → `--residual-warning-px`.
- Writes: `qc/<TS>/coarse_alignment/` (QC record, a coarse-aligned preview stack
  at the preview binning, logs).
- QC: residual shift, 95th percentile above `residual_warning_px` (2 preview
  px by default) → warning; maximum above 5 preview px → failure. The failure
  threshold is not a lane key. One preview pixel is `preview_binning` stack
  pixels.
- A failure here does not stop the chain, and a later step can recover it: on
  RyR1 097 the coarse QC failed and fine alignment on the beads was fine.

### 4. `generate-fiducial-seed`

- Keys: `[fiducials] seed_backend`* → `--backend` (`imod-autofidseed` for
  beads, `imod-patch-seed` for patches).
  - Beads: `tracking_binning` → `--tracking-binning`; `fiducial_diameter_nm` →
    `--fiducial-diameter-nm`; `raw_pixel_spacing_angstrom` →
    `--raw-pixel-spacing`; `target_beads` → `--target-beads`; `seed_views` →
    `--seed-views`, `autofidseed`'s `-views`, 5 by default (playbook A-2).
  - Patches: `pre_binning` → `--pre-binning`; `num_patches_x`,
    `num_patches_y` → `--num-patches-x`, `--num-patches-y`; `patch_overlap` →
    `--patch-overlap`; `patch_margin_px` → `--patch-margin-px`. Unset, the
    margin is 5% of the binned size on each axis, which is etomo's rule. That is
    the default since 27 October 2026; before, it was 100 px.
  - `[lane] alignment_variant` → `--variant`, in a branch (steps 4 to 8).
- Writes: `fiducials/<TS>/` (seed model, `<TS>_seed_qc.json`, `autofidseed`
  log).
- Both seeds track on a binned, prealigned stack. Until 27 October 2026 the
  patch seed did not prealign it, so the coarse shift was applied twice (playbook
  A-3).
- The seed backend and the tracking backend must be a pair (beads with beads,
  patches with patches). `run_series.py` refuses a mixed pair.

### 5. `track-fiducials`

- Keys: `[fiducials] track_backend`* → `--backend`; `min_tracked_fiducials` →
  `--min-tracked-fiducials`; `coverage_warning`, `coverage_failure` →
  `--coverage-warning`, `--coverage-failure`.
  - Beads only: `rounds` → `--rounds`.
  - Patches only: `patch_filter_sigma1`, `patch_filter_radius2`,
    `patch_filter_sigma2` → the `--patch-filter-*` flags.
  - Each backend refuses the other's flags.
  - `[lane] alignment_variant` → `--variant`, in a branch.
- Writes: `fiducials/<TS>/` (tracked model, `<TS>_tracking_qc.json`,
  `beadtrack` log).
- QC: fewer fiducials than the minimum (10 by default) → failure. Coverage (the
  share of views in which they are tracked) below 0.8 → warning, below 0.5 →
  failure.
- Refuses a patch seed made before 27 October 2026, saying "rerun
  generate-fiducial-seed".

### 6. `fine-align-tilt-series`

- Keys: `[fine_align] robust_fitting` → `--robust-fitting`;
  `auto_prune_outliers` → `--auto-prune-outliers`; `max_pruned_fraction` →
  `--max-pruned-fraction` (0.02 by default, sized for beads; 0.08 for a 5 × 5
  patch grid); `surfaces_to_analyze` → `--surfaces-to-analyze` (2 for beads, 1
  for patches); `[lane] alignment_variant` → `--variant`, in a branch.
- Writes: `alignments/<TS>/fine/` (`<TS>_fine_alignment_qc.json`, the
  `tiltalign` logs, the outlier-pruning log).
- QC: mean residual above 0.8 nm → warning, above 1.5 nm → failure. Largest
  point residual above 5 tracking px → warning, above 20 → failure. Also warned:
  large post-positioning tilt-angle or Z corrections, and a two-surface analysis
  that put too few points on one surface.

### 7. `build-ctf-stack` — `build-final-aligned-stack`, unlabelled

- Keys: `[binning] ctf_fit`* → `--output-binning`. No variant: every lane of
  the project shares this stack. A branch labels it: `[lane] alignment_variant`
  → `--variant`.
- Writes: `aligned/<TS>/` (the aligned stack, `newstack` log).

### 8. `estimate-ctf` — unlabelled

- Keys: `[ctf] voltage_kv`* → `--ctf-voltage-kv`;
  `spherical_aberration_mm`* → `--ctf-spherical-aberration-mm`;
  `amplitude_contrast` → `--ctf-amplitude-contrast`; `min_defocus_angstrom`,
  `max_defocus_angstrom` → `--ctffind-min-defocus-angstrom`,
  `--ctffind-max-defocus-angstrom`; `defocus_search_window_angstrom` →
  `--ctffind-defocus-search-window-angstrom` (per view, either side of the
  0-degree fit; ±1000 Å by default); `defocus_step_angstrom` →
  `--ctffind-defocus-step-angstrom`; `max_excluded_views` →
  `--ctf-max-excluded-views`; `determine_sample_tilt` →
  `--ctffind-determine-sample-tilt` or its `--no-` form; `[executables]
  ctffind` → `--ctffind-executable`; in a branch, `[lane] alignment_variant` →
  `--variant`.
- Without `[executables] ctffind`, the step takes `ctffind5`, then `ctffind`,
  from `PATH`. At MDC `ctffind` can be CTFFIND 4.1.14, which the step refuses;
  name CTFFIND 5 through `$CTFFIND5` there. Since 28 October 2026 the dry run
  of a lane or recipe that runs this step without naming a CTFFIND asks the one
  on `PATH` for its version, and refuses CTFFIND 4. One it cannot find or ask is
  noted, not refused.
- Writes: `ctf/<TS>/` (the IMOD `.defocus` model and a diagnostic stack of
  measured against fitted Thon rings); QC in `qc/<TS>/ctf/`.
- QC: every view whose fit stops at the low-resolution end of the fit range
  counts as unfitted. Any unfitted view → warning, listed with its angle. Up to
  `max_excluded_views` (5 by default) of them are left out at correction.
- The command also takes `--variant`. That is how a CTF experiment writes
  alongside the lane's model without touching it (see
  [rerun_recipes.md](rerun_recipes.md)).

### 9. `build-final-aligned-stack` — labelled

- Keys: `[binning] tomogram`* → `--output-binning`; `[lane] variant`* →
  `--variant`; in a branch, `[lane] alignment_variant` → `--alignment-variant`.
- Writes: `aligned/<TS>/`.

### 10. `correct-ctf`

- Keys: `[lane] variant` → `--variant`; in a branch, `[lane]
  alignment_variant` → `--alignment-variant`.
- Writes: `ctf/<TS>/`; QC in `qc/<TS>/ctf/`.
- QC: the views left out as unfitted (by z); a warning when the model was fitted
  at a pixel size other than the stack's.

### 11. `reconstruct-tomogram`

- Keys: `[reconstruct] thickness` → `--thickness` (in binned pixels);
  `[lane] variant` → `--variant`; in a branch, `[lane] alignment_variant` →
  `--alignment-variant`.
- Thickness, if unset, is derived from the beads, which sit on both faces.
  With patches it is required: `run_series.py` refuses a patch lane without it,
  because patches cannot measure the sample depth.
- Writes: `tomograms/<TS>/` (canonical Zarr in ZYX order, and an IMOD `.rec` in
  YZX section order for 3dmod; the `tilt` log); QC with central slices in
  `qc/<TS>/reconstruction/`.

### 12. `segment-tomogram` — only with `[segment]`

- Keys: `[segment] model`* → `--membrain-model`; `executable` →
  `--membrain-executable`; `sliding_window_size` →
  `--membrain-sliding-window-size`; `test_time_augmentation` →
  `--membrain-test-time-augmentation` or its `--no-` form; `[lane] variant` →
  `--variant`.
- Writes: `segmentations/<TS>/`; QC in `qc/<TS>/segmentation/`.
- Preflight: `$MEMBRAIN_EXE` and `$MEMBRAIN_CKPT` exist, and the GPU has
  compute capability 7.5 or newer.

### 13. `prepare-template`

- Keys: `[template]` exactly one of `emdb_id` → `--emdb-id` and `source_map` →
  `--source-map`; `low_pass_angstrom`* → `--template-low-pass-angstrom`;
  `particle_diameter_angstrom` (else `[pick] particle_diameter_angstrom`) →
  `--template-particle-diameter-angstrom`; `mask_radius_px`, `mask_sigma_px`,
  `box_size_px` → `--template-mask-radius-px`, `--template-mask-sigma-px`,
  `--template-box-size-px`; `[executables] pytom_create_template`*,
  `pytom_create_mask`* → the `--pytom-create-*-executable` flags; `[lane]
  variant` → `--variant`. With `[lane] tomogram_variant`, that label →
  `--variant`, which the tomogram is read by, and `[lane] variant` →
  `--output-variant`.
- Mask and box follow from the particle diameter at its widest: the mask radius
  is half of it plus 3 px, with a 1 px soft edge, and the box is twice the
  diameter.
- Writes: `templates/<TS>/`; QC in `qc/<TS>/template/`. The fetched map is
  cached in `emdb-cache/emd_<id>.map`. Without it in the cache, the job node needs
  outbound access to download it, and the preflight warns.
- QC warns when the template's contrast does not look as expected after the
  inversion, when the mask is much wider or narrower than the density, when the
  mask had to be derived from the map, and when the density is anisotropic but
  the mask is a sphere.

### 14. `pick-particles` — template matching with pytom

- Keys, all in `[pick]` unless stated:
  - `particle_diameter_angstrom`* → `--pytom-particle-diameter`;
  - `extract_particle_diameter_angstrom` → `--pytom-extract-particle-diameter`;
  - `min_separation_angstrom` → `--pytom-min-separation`: of two picks closer
    than that, the lower-scoring one is dropped after extraction. Left out,
    off: pytom's picks as they are, half the extraction diameter apart;
  - `z_axis_symmetry` → `--pytom-z-axis-symmetry`;
  - `number_of_particles` → `--pytom-number-of-particles`. Left out, it is
    twice what pytom recommends;
  - `expected_particles_per_tomogram` → `--pytom-expected-particles`: twice that
    many of the best peaks, with no score floor unless `cut_off` or
    `number_of_false_positives` sets one. Refused together with
    `number_of_particles`;
  - `number_of_false_positives` → `--pytom-number-of-false-positives`;
  - `cut_off` → `--pytom-cut-off`. 0 keeps the best `number_of_particles` peaks
    with no score floor. Setting both `cut_off` and `number_of_false_positives`
    is refused;
  - `low_pass_angstrom` → `--pytom-low-pass`;
  - `tophat_filter`, `random_phase_correction`, `per_tilt_weighting`,
    `spectral_whitening` → the matching `--pytom-*` flags;
  - `ctf_weighting` → `--pytom-ctf-weighting` or its `--no-` form;
  - `gpu_ids`* → `--pytom-gpu-ids`;
  - `volume_split` → `--pytom-volume-split` (e.g. `"2,2,1"`);
  - `use_segmentation_mask` → `--use-segmentation-mask` or its `--no-` form.
    It needs `[segment]`, except with `[lane] tomogram_variant`, where it
    means the other lane's membranes and, left out, renders the `--no-` form;
  - `segmentation_mask_dilation_px` → `--segmentation-mask-dilation-px`;
  - `[executables] pytom_match_template`*, `pytom_extract_candidates`* → the
    executable flags;
  - `[lane] variant` → `--variant`. With `[lane] tomogram_variant`, that
    label → `--variant`, which the tomogram and membranes are read by, and
    `[lane] variant` → `--output-variant` and `--template-variant`, the
    template prepared under it.
- `--device cuda` is always added.
- Writes: `picks/<TS>/`, pytom's own list beside the picks as
  `*_pytom_candidates.star`; QC in `qc/<TS>/picking/`.
- QC records how many picks there are, how many of pytom's were dropped for
  sitting closer than the minimum separation to a better one and how far from
  it (the median), their scores against the noise of the search (read from
  pytom's list: where one false positive is expected, how many picks sit above that),
  and whether the picks are confined in z or spread through the volume. A
  doubtful significance or a doubtful z spread gives a warning. The z spread is
  read against a uniform fill of the depth pytom searched, less one particle
  radius at each face, where its extraction drops peaks, and counts as
  confined three of that fill's own standard errors below it. A spread wider
  than that is named as such: more picks near the top and bottom of the volume.

### 14′. `filter-picks` — only with `[membrane_filter]`

- Off unless the person asks for it (question 4a of `lane_questions.md`): it
  judges side views only. A membrane flat in the lamella is not segmented, so
  the particles seen from the top are dropped, and a template that carries
  membrane keeps bare-membrane hits (P-11 in the playbook, measured on RyR1).
- Needs `[pick] use_segmentation_mask = true`: the picks are measured against the
  membranes their search was restricted to.
- Keys, all in `[membrane_filter]`:
  - `max_distance_angstrom` → `--max-membrane-distance-angstrom`;
  - `min_distance_angstrom` → `--min-membrane-distance-angstrom`;
  - `normal_angle_deg` → `--normal-angle-deg`: the expected angle between the
    template axis and the membrane normal, 0 for a particle whose axis crosses
    the membrane;
  - `angle_tolerance_deg` → `--angle-tolerance-deg`. Left out, 30°;
  - `template_axis` → `--template-axis`. Left out, z;
  - `axis_direction` → `--axis-direction`: toward, away or either (the default);
  - `normal_patch_radius_angstrom` → `--normal-patch-radius-angstrom`. Left out,
    100 Å;
  - `[lane] variant` → `--variant`, and `<variant>-membrane` → `--output-variant`.
  A section that would keep every pick, or a tolerance without an angle, is
  refused before the queue.
- The normal at a pick is fitted as a plane to the membrane within the patch
  radius of its nearest membrane voxel, so a pick inside the bilayer has one.
- Writes: `picks/<TS>/` under `<variant>-membrane`; the per-pick table and QC in
  `qc/<TS>/picking/`.
- QC: the distance and angle histograms; beside the angle histogram, what it
  would be if each pick's axis met another pick's normal, and the excess within
  the rule's angle in standard errors. Fewer than 10% kept, no clear excess
  (under 2 standard errors), or more than half the picks without a normal →
  warning (P-10 in the playbook).

### 15. `visualize-picks`

- Keys: `[lane] variant` → `--variant`; with `[membrane_filter]`, the filtered
  picks' label, `<variant>-membrane`.
- Writes `<TS>_open_in_chimerax.cxc`, `<TS>.mrc`, and `<TS>_picks.mod`: picks
  over the tomogram for ChimeraX and 3dmod. It registers nothing, so it can be
  rerun at any time without changing what later steps see. It still refuses to
  replace its own files without `--overwrite`.

### 16. `extract-particles`

- Keys: `[extract] box_size_px`* → `--box-size-px` (about twice the particle
  diameter in tomogram pixels, even); `pad_edges` → `--pad-edges`;
  `[lane] variant` → `--variant`. With `[membrane_filter]`, `--picks-variant
  <variant>-membrane`: the filtered picks are cut, and the particles still carry
  the lane's label, which the MRA reads.
- Writes: `particles/<TS>/`; QC in `qc/<TS>/particle_extraction/`.
- QC: more than half the particles dropped at the tomogram edge → warning; none
  survived → failure.

### 17. `mra` — the stage that classifies all the series at once

- A stage with `from` and `until` both `mra`, after the one that ends at
  `extract-particles`. It is one job of
  [`scripts/mra_port_run.sbatch`](../../scripts/mra_port_run.sbatch) on GPUs over
  every series of the lane, not a step of `run_series.py`. Without such a stage a
  lane runs no MRA. Design and defaults: [mra_in_lanes.md](../mra_in_lanes.md).
- Keys, all in `[mra]`, each only to change a default (the dry run shows every
  value and its source): `name`; `seeds`, `subset_particles`, `reference`;
  `schedule`, `rounds`, `iterations`, `refine_levels`, `early_stop`,
  `stop_patience`, `first_lowpass_nyquist`,
  `last_lowpass_nyquist` (or
  `first_lowpass_angstrom`, `last_lowpass_angstrom`), `lowpass_steps`;
  `diameter_angstrom` (else `[pick] particle_diameter_angstrom`);
  `global_rounds`, `global_step_deg`, `angular_step_deg`, `global_full_box`,
  `cone_steps`, `antialias`, `shift_limit_px`; `mask_radius_px`, `mask_edge_px`, `mask_file`;
  `decoy_label`; and, to run classes of an earlier run again, `from_run`,
  `from_classes`, `from_iteration`, `start_poses`.
- Defaults: seeds subset, subset, noise; five rounds from 2 × to 1.1 × the
  particles' Nyquist, the first two over every orientation and the last three in
  cones three steps wide, each step atan(resolution / diameter); a sphere of the
  particle's radius + 3 px with a 2 px soft edge; shifts up to 3 px.
- Submitted with the lane: it waits for the extraction (afterok). To look at the
  picks first, `submit_lanes.py <config> --until-stage <extraction stage>`, then
  `--from-stage mra`. A copy of the lane with another `[mra]` and `name`, with
  `--from-stage mra`, runs another MRA of the same particles, or of an earlier
  run's classes.
- Writes: `<project>/mra/<name>/` (plan.json, `setup/`, `ite_0001/`, ...) and
  `<project>/mra/<name>_classification_report.pdf`.
- Status while it runs and after: `python3 scripts/show_mra.py <config>` (or the
  run's folder, or the project for all its runs): rounds, iterations done and to
  come, what each gave, checks per round, the job on it, and about how long the
  current iteration and the whole MRA have left (early stop not counted).

### After the MRA: `visualize-classes`

- Not a lane step: a command run by hand on a finished MRA run,
  `tomobear visualize-classes --run <project>/mra/<name> --class C [--class D ...]`,
  one `--class` per class, numbered as in the run's report.
- What `visualize-picks` writes for the picks, for the particles of those
  classes: per series that holds any, in
  `<project>/classes_view/<name>-ite<N>-class<C>+<D>/<TS>/`, the tomogram as
  `<TS>.mrc`, a `<TS>_open_in_chimerax.cxc` for ChimeraX with ArtiaX, and
  `<TS>_classes.mod` for 3dmod. In ChimeraX each class is a particle list,
  drawn as its class average at the position and pose the iteration found; in
  3dmod each class is an object. Each class has its own colour in both. The
  folder holds everything the `.cxc` opens, so it can be copied whole.
- `--iteration` names the iteration, else the last finished one; `--series`,
  once per series, narrows the series; `--out` puts the folder elsewhere than
  the project.
- The averages' sign is flipped when the template the particles were picked
  with was inverted to match dark particles; it prints which way and why. The
  spheres of 3dmod take the template mask's radius when every template of the
  particles has one mask and they agree, else 5 px; `--sphere-radius-px` sets
  it.
- Refuses: a class the run does not have, a series that holds no particles of
  those classes, a symmetry-expanded run, and its own folder unless
  `--overwrite`. Decoys are left out. It registers nothing, and
  `import-picks --derived-from` refuses its model: its points are refined
  centres of several classes, not picks.
- It writes each series' tomogram again, as large as the tomogram (some
  300–400 MB a series for RyR1 at bin8, measured at MDC).
- Opening it, usually on the person's own computer, with the series' folder
  copied whole:
  - ChimeraX: `chimerax <TS>_open_in_chimerax.cxc`, in a fresh session. Each
    class is a particle list of ArtiaX, its average drawn at every particle;
    the Model Panel (Tools → Models) turns a class on and off. The `.cxc`'s
    `surfaceLevel` lines set each class's level at its average's mean + 2 sd;
    the same command, typed in ChimeraX, changes it.
  - 3dmod: `3dmod <TS>.mrc <TS>_classes.mod`. Each class is an object named
    "class C (n)". Page Up and Page Down move through z. A particle is a circle
    on every slice its sphere crosses, or only on its central slice with "Show
    spheres on-section only" (Edit → Object → Type, one object at a time). `v`
    opens the Model View, the spheres in 3D; its Edit → Object List turns
    classes on and off. Each particle's MRA correlation is stored in the
    model: in the Model View, Edit → Objects, panel Values, "Show stored
    values", then "Turn off Low" hides the particles below the Black and White
    levels, or "False color" colours them by correlation in place of their
    class's colour.
  - The 3dmod menus are from IMOD 5.1.12's manual; nobody has clicked through
    them on this export yet.
- What to look at, as questions for the person, who sees it and you do not:
  - Does each average sit on its particle's density in the tomogram? One off
    the density is a wrong shift, or a pick on something else.
  - Does a class keep to some series, or to some places: the membranes, the
    lamella's edge, empty ice? A class away from where the particle can be is
    worth a look as noise or a contaminant.
  - Do two averages overlap? Two picks of one particle are two particles to
    the MRA, each with its own class, which may differ;
    `scripts/check_class_repeats.py` counts such close pairs and how many are
    split between classes.
  - Are two classes one particle seen two ways? The missing wedge can split a
    particle by its orientation to z: such classes mix in space, their
    averages turned differently, and for a membrane protein they sit on
    membranes facing different ways (top views where a membrane lies flat in
    the tomogram, side views where it runs through its depth).
- First run on real data on 7 December 2026, on max: ribo-mdc's
  `bin8-g2-60a-sbn`, classes 1 and 2, five series, 2109 particles.

### After the lane: averaging

[`scripts/average_lane.sbatch`](../../scripts/average_lane.sbatch) runs after
the pick review, submitted as the recipe `average` (`submit_recipe.py average
<config> --overwrite --set THRESHOLDS=... --set MASK=...`). It re-extracts every
series at its threshold, then refines them together with independent halves. The
new extraction replaces the lane's, under the lane's label unless `--set VARIANT`
names another, so it needs `--overwrite`; since 28 October 2026 it no longer
re-extracts with `--overwrite` by default.

- Writes: `averages/<scope>/`; QC in `qc/<scope>/subtomogram_averaging/`.
- QC warns when:
  - the smaller half-set has fewer than 10 particles;
  - the halves never cross FSC 0.143, so no resolution is measured;
  - refinement did not improve the mean correlation;
  - some particles end with a negative correlation;
  - fewer than 10% of particles correlate above 0.3 with the starting
    reference.

## Rules every step follows

- **A step refuses to overwrite** its own outputs unless given `--overwrite`.
  `submit_lanes.py --overwrite` gives it to every step of the submitted stages,
  and its dry run lists the recorded runs it may replace. `submit_recipe.py
  --overwrite` gives it to the recipe's job, and its dry run lists what is
  registered under the recipe's labels. Replacing outputs is a decision, not a
  default.
- **Every input is resolved from the registry**, so a step can be run alone once
  the steps before it have run. Typing fewer steps is how work is skipped. Nothing
  inspects state to skip work by itself.
- **Two jobs must not work on the same series at the same time.** They write the
  same files, and the later registry commit is refused. Jobs on different series
  of one project may overlap: each commits its own entries under a lock.
