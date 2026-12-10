# Export to RELION 5

## Purpose

After MRA or a Dynamo-style refinement a person says which class looks right.
`export-relion` is to write one folder from that class that RELION 5 can run as
it is, for the high-resolution refinement this pipeline does not do: Refine3D on
pseudo-subtomograms, then CtfRefine and Bayesian polishing. RELION extracts the
pseudo-subtomograms from the tilt images itself, so the export carries the tilt
series and their geometry, not the pipeline's subtomograms. A RELION 3.1-style
export of our own subtomograms with 3D CTF volumes would need no geometry, but
it would cap the resolution at our tomogram's and allow neither CtfRefine nor
polishing.

Agreed on 9 November 2026: RELION 5, the geometry first, checked by RELION.

## The step

```bash
python scripts/export_relion.py --dry-run --run <project>/mra/<NAME> --class 1
python scripts/export_relion.py --run <project>/mra/<NAME> --class 1
```

It reads a run of the registry (`<project>/mra/<NAME>`, the run-record layout), or
since 10 November a run in an export folder of scripts/export_dynamo.py (a Dynamo
project, or a run of the port beside it, either layout): the class's members after
the last finished iteration (`--iteration` for another), decoys left out, with
`--agree RUN:CLASS` only those also in another run's class (as the consensus split
takes them), and their poses of that iteration, all through the classification
report's reader; their picks from the setup's table, or for an export folder from
its `export_manifest.json` (each tag's series, source stack and pick, and the
registry project). The export's particles are the extraction's own boxes, copied,
so the box corner is the same. The class average and the alignment mask come
through the same reader (MRC or Dynamo's EM). Each particle's tomogram is its particle stack's parent in
the registry. A particle whose centre (box corner + N/2 + the MRA shift) came within
`--min-distance` (a quarter of the box) of a better-scoring one of its series is a
duplicate and left out. Halves: particles of a series within a box of each other are
linked and a linked group goes to one half, so no half holds the other's density.
The groups of all series, shuffled with `--seed`, are dealt largest first, each to
the half with fewer particles so far (a tie by the seed), and the dry run names the
largest group: halves can differ by no more than what one group forces. Until 11
November 2026 they were dealt series by series, and RyR1's class 1 came out 782
against 404: a series that is mostly one group keeps its excess, and the excesses
add up.

The dry run prints those numbers and every series' stack (views, binning, size)
and writes nothing; the person confirms the numbers. Then:

```text
<project>/relion/<NAME>-class<C>/
  README.md              the numbers, the frame, what the rows fall back on, the commands
  run.json               the step's record (run_records.md), written last
  tomograms.star         per series: optics, size, hand, its tilt_series/<TS>.star
  tilt_series/<TS>.star  per tilt image: geometry, CTF, pre-exposure
  tilt_series/<TS>.mrcs  the raw tilt images the tomogram used, unaligned, not phase-flipped
  particles.star         the class: positions, poses, rlnRandomSubset
  optimisation_set.star
  reference/             the class average and the MRA mask, mirrored in z, at RELION's pixel
  relion_commands.sh     Extract at the MRA's pixel and box (or --binning's), Refine3D local
                         from the poses, C1
  selection.json         each particle's tag, RELION name and half; duplicates and what they duplicate
```

The folder is the RELION project: paths in it are relative, RELION runs from it.
The step submits nothing. The tilt images are binned to 1 A per pixel or coarser by
default (`--stack-binning`): super-resolution sums are written at the camera's pixel.
RELION's first round extracts at the MRA's pixel and box, so the reference fits as it
is (relion_refine refuses a reference of another size), or with `--binning` at
another pixel, the reference and mask resampled to it; finer pixels after a
Refine3D are later rounds (`--submit --binning`, below).
`--relion-check` has RELION reconstruct the exported class and compares it with the
exported reference. The export ends by printing the `sbatch` line that runs
relion_commands.sh on one node with `--chdir` set to its folder (the README holds
it too; `--nodes=1`, since `--gres` counts GPUs per node and mpirun's ranks would
follow tasks Slurm spread over several): on
10 November 2026 a RELION job sent with a guessed folder, before any export,
failed at once with exit 127 (job 3914512).

### Tried (10 November 2026)

On a registry run made locally from TS_01: 640 picks on structured parts of the
tomogram with random orientations, extracted at 48 voxels (`cryoet extract-particles
--picks-star`), one MRA iteration of two channels (`scripts/mra_port_run.py --source`,
28 minutes on the Mac's CPU). Class 1 held 319 particles. The export took 19 s: no
duplicates, halves 160 and 159 with 34 groups of neighbours kept together, the tilt
images binned 2 (1.35 A, 2.3 GB), RELION at --bin 4 for the MRA's 5.4 A. With
`--relion-check`, RELION's reconstruction of the class from the tilt images was the
exported reference: NCC 0.749 against 0.088 for the next reversal, offset 0.01 voxel
(0.80 against its weighted map). RELION read `optimisation_set.star` there, and its
Extract (`relion_tomo_subtomo`, the first line of relion_commands.sh) ran on the
folder as written. relion_refine without MPI refuses `--split_random_halves`, as it
should; the script runs `relion_refine_mpi` under mpirun.

The gold-standard Refine3D itself was not run on the Mac: there an Open MPI program
hangs at its start (`mpirun -n 2 relion_refine_mpi` sits at 0% CPU and prints
nothing, while `mpirun -n 2 hostname` runs), and without MPI RELION 5.0 refuses half
sets ("Mixing gold-standard separation"; the `--debug_split_random_half` its message
suggests is no option of 5.0). Up to that refusal Refine3D read the Extract's
optimisation set, the pseudo-subtomograms, the reference and the mask, set its local
searches (3.75 deg, 100 orientations) and began its first expectation. Without half
sets (`--K 1 --iter 2`, the script's arguments otherwise) two whole iterations ran on
the exported particles (318 of 319; Extract left one out). They moved the poses by a
median 11 deg, which says nothing either way: these picks hold no particle for poses
to converge on. The gold-standard command is for max (or any machine with a working
MPI), with a real class.

### RELION 5.1.1 on cryoem.se (26 November 2026)

The first run of relion_commands.sh on a real class: class 1 of the Stockholm
tutorial lane's `bin8-ssn` MRA, from the course's clone, with the module
`relion/5.1` (RELION `5.1.1-commit-afdd81`, Open MPI 4.1.8), one A5000, 3 ranks of 8
threads. Extract wrote 3D pseudo-subtomograms for all five tomograms (2 particles
left out at the edges). Refine3D read them, estimated the noise spectra, set its
local searches (3.75 deg, 105 orientations, at 41 A) and stopped at its first
expectation, in every thread: "subtomo multiplicity correction only applies to
ctf_premultiplied data" (`ml_optimiser.cpp` line 10615).

RELION's source says why. At tag 5.1.1, `relion_tomo_subtomo` writes
`rlnCtfDataAreCtfPremultiplied` as `do_ctf` for 2D stacks and as false for 3D
pseudo-subtomograms, though its 3D path still multiplies each tilt image by its CTF
and writes the CTF-squared and multiplicity volume; 5.0 (7f45a71) writes true for
them. Refine3D's `get3DCTFAndMulti` refuses a multiplicity volume on data not marked
premultiplied, so 5.1.1 refuses its own 3D extraction. An export run by RELION 5.0
(the Mac, MDC's 5.0.1) does not meet this.

relion_commands.sh now extracts with `--stack2d`, the format RELION's GUI writes by
default since 4.1 (5.1.1: "Subtomogram format: 2D stacks"), which 5.0 and 5.1.1
both mark premultiplied. The step's version is 3. On cryoem.se on 26 November
2026 the same class, exported again into a new folder, ran through in 5.1.1:
Extract wrote 2D stacks (`rlnTomoSubTomosAre2DStacks` 1 in its particles.star;
a particle of series 125 is 26 views of 52 x 52 pixels) and Refine3D ran to its
end, 9 minutes in all on one A5000 (job 628711). In RELION 5.0.1 they ran on max
on 7 December 2026 (next section).

### RELION 5.0.1 on max (7 December 2026)

The first RELION run on max: class 1 of the ribo-mdc MRA run `bin8-g2-60a-sbn`
(EMPIAR-11538, five series), exported to `outputs/ribo-mdc/relion/bin8-g2-60a-sbn-class1`
and run by its relion_commands.sh in job 4101023 (`--nodes=1 --ntasks=3
--cpus-per-task=8 --partition=gpu --gres=gpu:a40:2`), with
`RELION5_MODULE=openmpi/v5.0.5-xchu` and `RELION5_HOME` set to the group's 5.0.1
build in the shell it was submitted from. RELION started in the batch job
(`5.0.1-commit-cad71b`, `CUDA-ACC=single`), and mpirun took its 3 ranks from Slurm on
one node, each follower on an A40 of its own. Extract wrote 2D stacks
(`_rlnTomoSubTomosAre2DStacks 1` in its particles.star) for all five tomograms,
leaving out 6 particles at the edges. Refine3D converged after 11 iterations and
wrote its final `run_class001.mrc`, `run_model.star` and `run_data.star`; the job
took 33 min 33 s (sacct). Its resolution, 36.1 A without a mask, stayed at 39.1 A from
the first iteration, next to the 40 A up to which the halves are joined
(`--low_resol_join_halves 40`). It is not judged here: the run checks the export and
RELION on max.

### Reading what RELION made of it (9 December 2026)

`python3 scripts/show_relion.py <project>/relion/<NAME>-class<C>` reads an export
after RELION has run in it, or while it runs, and writes nothing: the particles
Extract kept, whether each Refine3D finished and converged, the resolution it
reports iteration by iteration (`rlnCurrentResolution`, without a mask), and how far
it moved each pose from the export's. A pose in the tomogram is taken as RELION 5's
ParticleSet takes it: the rotation A_subtomogram A_particle, the position
`rlnCenteredCoordinate*Angst` minus A_subtomogram times `rlnOrigin*Angst`.
Iteration 0 must give zero turns and shifts, or RELION did not read the export as
written; the last iteration gives the turns and shifts, by tomogram, and the move
against position, in which a pixel size that differs between the export and RELION
shows as a slope. Its checks name a resolution where the halves are still joined
or at Nyquist. It was written after the assistant, asked on max whether RELION had
improved on the MRA, wrote the same comparison twice in Python of its own; its tests
use made-up STAR files, and it has not yet read a real Refine3D.

### Did RELION improve on the export? (9 December 2026)

Asked on max whether RELION had improved on RyR1's class (export
`bin8-ssn-i5-fsc-class1`), the assistant could only say that nothing showed it had:
RELION's 38.8 A has no number of the MRA to stand beside, since the MRA's halves
were aligned to one shared reference and their FSC is not independent; and RELION
had moved almost every particle 2 to 3 pixels, in no common direction, which fits
noise at a 40 A limit and an export that misplaces particles alike. Telling the two
apart needed RELION, which the assistant left to Anna.

`scripts/export_relion.py --submit <export> --config <lane> --before-after` submits a
short job (one task of 8 CPUs, no GPU, two hours at most, where the lane's stage
without a GPU runs) that measures it. RELION reconstructs the particles of the
export's last Refine3D twice from the tilt images with
`relion_tomo_reconstruct_particle`, the same way: at the poses Refine3D started from,
`run_it000_optimisation_set.star` (the export's, the MRA's), and at those it ended
with, `run_optimisation_set.star`, each with the box, binning and symmetry Refine3D
used (`--b` twice the optics' `rlnImageSize`, `--crop` it, `--bin`
`rlnTomoSubtomogramBinning`, `--sym` from `run_sampling.star`), into
`before_after/<job>/mra/` and `relion/`. The particles, halves and CTF are the same;
only the poses differ. Then `scripts/relion_particle_check.py` runs on the series
with most particles, with its tomogram and the export's stack binning, into
`before_after/<job>/export_check/`. The job's script, `before_after.sh`, is written
only when the submission passes its gate, as the journal's `relion-before-after`.

`scripts/show_relion.py` then takes the FSC of each pair of half maps
(`cryoet_pipeline.fsc`) with the export's `reference/mask.mrc` and judges by the
0.143 crossings: two shells or more finer at Refine3D's poses is a gain, which the
shared reference cannot have made, since it raises the export's curve if anything;
within one shell is no clear change; two shells or more coarser is no gain, and how
much of it is the shared reference cannot be told. The margin of two shells is
chosen, not measured. Beside it: the FSC of Refine3D's own half maps and what RELION
reported, and whether the export's check passed. Its tests make half maps to a
known signal-to-noise decay, whose crossing the measure finds within a shell (6, 10,
14 and 18 shells of a 48 box), and run the job's script with stand-ins for RELION.
Not yet run on max.

### Another binning: at the export, or a round after Refine3D (9 December 2026)

Asked on max for RELION at bin 4 on RyR1's class (MRA at bin 8, 13.44 A), the
assistant answered, rightly by the code, that the export could not: RELION's
`--bin` was the tomogram's binning over the stack's, so `--stack-binning` only moved
where the binning happened, and the reference stayed at the MRA's pixel and box,
which relion_refine requires of a reference. The "finer pixels are later rounds"
above had no command. Anna asked for both ways in:

- `scripts/export_relion.py ... --binning N` exports at bin N of the raw tilt images,
  as a lane counts binning: Extract's `--bin` is N over the stack binning (which by
  default now divides N), the box is the MRA's rescaled (52 at bin 8 is 104 at
  bin 4; a binning that gives no even whole box is refused, naming those that do),
  and `reference/` holds the class average resampled by its spectrum
  (`relion_export.resample_map`) and the mask by linear interpolation
  (`resample_mask`, which stays within 0 and 1, as relion_refine requires of a
  solvent mask, where a spectrum's resampling rings past both). `--relion-check`
  works at that pixel and box too.
- `scripts/export_relion.py --submit <export> --config <lane> --binning N` goes on
  from the export's last finished Refine3D: Extract again from its
  `run_optimisation_set.star`, at the poses it ended with, at bin N, then a
  gold-standard Refine3D with the same searches and symmetry, from its
  `run_class001.mrc` low-passed to the resolution it reached (`--ini-high` to
  choose), with the export's mask, both resampled to the new box. The script, the
  two maps and `round.json` go to `rounds/<Extract job>/` once the gate has passed,
  as the journal's `relion-round`, on the lane's GPU stage with RELION's first job's
  tasks and time. It refuses a Refine3D that has not finished, a later job (a round
  started already), a binning the export's tilt images cannot reach (they are
  binned already: multiples of their binning only) and a mask that does not
  resample to the new box.

`resample_map` was held to RELION 5.0.1's `relion_image_handler --rescale_angpix
--new_box` on a Mac: a map of six off-centre blobs at 52 voxels agrees to 3e-7 of
its peak at 104 voxels and 8e-5 at 26, with the same centre of mass; the tests hold
it, and the mask's resampling, to where a blob must go by RELION's box centre
int(N/2). For a round, `scripts/show_relion.py` reads `round.json`: the round's
Refine3D is held to the poses of the one it went on from (iteration 0 must be them;
without the link it would read as the export misread), its last iteration to the
export's too, and its before-and-after job measures it against where it started,
with the round's mask; both ends being RELION's gold-standard poses, that verdict
may say worse. Tested with stand-ins for RELION; neither way has run on a cluster.

### The assistant (10 November 2026)

The terminal assistant exports on request with the skill `relion-export`
(assistant/plugin/skills/relion-export): the run and class the person names, the
dry run shown with each series' notes, an explicit yes, then the export with
`--reason`. As for submissions, the gate is in the script: every dry run and export
goes into the project's journal.jsonl (scripts/submit_lanes.py's journal), and an
export from an agentic client must be the same person's last dry run of the same run
and class, unchanged, at most 30 minutes old, or it is refused. The dry run prints
what each series' rows fall back on (no dose, no CTF model, order from z values), so
a missing dose is given with `--dose-per-tilt` before anything is written. The
client allows the dry run alone; the export asks the person. The guard blocks RELION
itself in the assistant's shell (relion_* programs, an export's relion_commands.sh,
mpirun, mpiexec), where it would take a login node or an interactive job. Tried in a
live session on cryoem.se in Stockholm, where it worked. Since 7 December 2026 the
assistant also submits RELION's job on the export, with `--submit` (next section),
under the same gate.

### Submitting RELION (7 December 2026)

`scripts/export_relion.py --submit <export folder> --config <lane config>` submits
an export's relion_commands.sh as a Slurm job. Until then the export printed an
sbatch line with a placeholder for the GPU options, which the person filled in and
ran; the assistant, which may not call sbatch, could only hand it over.

- **Where it runs.** From a stage of the lane config, as a recipe's job runs where
  the lane's step does (scripts/submit_recipe.py): `--stage`, or else of the stages
  that ask for a GPU (for a class) or for none (for picks or particles) the one that
  runs the MRA, or the last, nearest to RELION's work (the RyR1 frame lanes' motion
  stage asks for a GPU as well). Of its sbatch options the job takes
  the partition, QOS, account, reservation, constraint, clusters, GPUs and memory.
  Its tasks, CPUs and time are relion_commands.sh's: 3 tasks of 8 CPUs on one node
  and a day for a class, 1 task and 12 hours for picks or particles (`--time`
  changes the limit). It runs in the export's folder (`--chdir`), named
  `relion-<folder>`, with `--export=ALL`.
- **RELION** comes from the submitting shell's environment, as relion_commands.sh
  reads it in the job: `RELION5_MODULE`, `RELION5_HOME`, `RELION5_MPI_TMPDIR`,
  `USE_GPU`. The dry run prints them and the submission must find them unchanged.
- **Refused**, in the dry run as at the submission: a folder that holds no finished
  export; a relion_commands.sh that is missing or not executable; a folder RELION
  has run in (`Extract/`, `Refine3D/`, `Reconstruct/`), which relion_commands.sh
  would write over; a job of the same export still queued or running (by the
  journal, or by its name and work folder in squeue); for a class, a stage that asks
  for no GPU; `MPI` or `THREADS` set in the shell, which would reach the job and
  change the ranks or threads it asked for; `$RELION5_HOME` without
  `bin/relion_refine`, or no `RELION5_HOME`, `RELION5_MODULE` or `relion_refine` on
  PATH; and whatever Slurm refuses, asked with `sbatch --test-only`. A module is
  only named: whether it starts RELION is relion_commands.sh's first check, in the
  job, before anything runs.
- **Journal.** Every dry run and submission goes into the export's project's
  journal.jsonl under `relion`, with the job's ID once sbatch has given it. From the
  assistant a submission needs `--reason` and must be the same person's last dry run
  of the same export, unchanged (sbatch options, lane config, stage, the variables,
  relion_commands.sh), at most 30 minutes old.
- **Beside the series' jobs.** The job reads and writes only the export's folder:
  the export wrote its own binned tilt images there. So it waits for no job of the
  project, and scripts/submit_lanes.py's check for busy series lets it by
  (`APART`): lanes, recipes and MRA runs do not wait for it either.

Tested on stand-ins (tests/test_export_relion_script.py); not yet submitted this way
on a cluster.

## Built: the tilt geometry

`cryoet_pipeline.relion_export` writes RELION's five numbers per tilt image
(rlnTomoXTilt, YTilt, ZRot, X/YShiftAngst) from the fine alignment's transforms
and what IMOD's tilt was given (thickness, -XAXISTILT, -SHIFT 0,z). The module's
docstring has the formulas, from RELION 5.0's `Tomogram::setProjectionMatrix`
(7f45a71) and IMOD's newstack and tilt. It also writes tomograms.star and the
per-series tables, and computes pre-exposures and the astigmatism angle in the
raw image's frame.

RELION is given IMOD's standard orientation (`clip rotx`), as RELION's own IMOD
import gives it (ytilt is the .tlt angle there too). The pipeline's canonical
tomogram is that orientation reversed in z, a mirror image (`transpose(1, 0, 2)`
in the reconstruction backend, measured 15 October). Particle positions, poses
and maps from the pipeline therefore go through a z mirror on their way out.

### Measured (9 November 2026)

`scripts/relion_geometry_check.py` has RELION's own
`relion_tomo_reconstruct_tomogram` rebuild a series from the export and compares
it with the pipeline's tomogram. On EMPIAR-10164 TS_01 (outputs/dev-ts01-registry,
bin8, 40 views, XAXISTILT -1.62) with RELION 5.0 built on a Mac:

| ytilt | xtilt | best match to the pipeline's tomogram | NCC | next |
|---|---|---|---|---|
| +tilt | -XAXISTILT | reversed in z (the standard orientation) | 0.681 | 0.027 |
| -tilt | +XAXISTILT | as it is (the pipeline's mirror frame) | 0.681 | 0.027 |
| +tilt | +XAXISTILT | reversed in z | 0.108 | 0.023 |
| -tilt | -XAXISTILT | as it is | 0.108 | 0.023 |

The first row is what the module writes. Shift against the pipeline's tomogram in
128-voxel boxes: 0.00 voxel at the centre, at most 0.07 voxel (0.4 A) at the
four quarter positions. A reconstruction with `-SHIFT 0,20` (local IMOD) lands as
well, which fixed the z shift's sign: in the standard orientation IMOD's centre
of rotation is at (Nz - 1)/2 - shift.

The continuous parts (centres, the transform's inverse, its shift, the z shift)
were derived and then predicted the 0.00 voxel; only the two discrete signs were
chosen by the data, and the wrong choices fail by a factor of six or more.

`series_sources` finds what a registry tomogram was made from (fine alignment,
raw stack, final stack, CTF model, manifest) and `export_series` writes the raw
tilt images the tomogram used, binned as the final stack bins them, with each
view's row: CTF from the CTF model (CTFFIND's U, V and azimuth, paired by z
value), pre-exposure in acquisition order (the mdoc's DateTime, else z order),
the mdoc's dose or a given one. Every fallback is listed in its `notes`. The
geometry check runs through this code.

## Built: particles

A particle the pipeline aligned is a box cut from the canonical tomogram at
`start` (extraction: round(pick) - N//2) with Dynamo's angles and shift about
N/2, as MRA records them: reference point r lies at `start + N/2 + A (r - N/2) + d`,
A = M^T of the Dynamo matrix. RELION 5 puts it at `pos + E (r - int(N/2))`
(ParticleSet::getMatrix4x4), E the classic RELION Euler matrix (the same rows as
`rotations.relion_euler_to_matrix`), pos = centred / pixel + size / 2. Into
IMOD's standard orientation:

- position: z reversed, `(Nz - 1) - z`; a voxel of a tomogram b times coarser
  than the stack RELION reads sits at `b u + (b - 1)/2`; centred on size / 2
  (`TomogramPlacement.centred_angstrom`);
- pose: `E = F A F`, F = diag(1, 1, -1) (`standard_frame_matrix`), as
  rlnAngleRot/Tilt/Psi;
- reference: mirrored in z about int(N/2), index k to N - k for an even box
  (`standard_frame_reference`; np.flip alone would move the centre one voxel).

Boxes must be even, as MRA's are (dynamo_search refuses odd ones); an odd box
puts half a voxel between Dynamo's centre and RELION's that nothing has checked,
so `relion_pose` refuses it. `write_particles` writes `data_particles` as RELION
reads it straight after picking (RELION makes the optics table from
tomograms.star), with rlnRandomSubset for all or none.

### Measured (10 November 2026)

`scripts/relion_particle_check.py` places 8 particles on structured parts of
TS_01 (no beads), gives each a random orientation and a shift of up to 2 voxels,
and compares RELION's `relion_tomo_reconstruct_particle` at the exported pose with
the pipeline's own `average_class` (what makes the MRA class averages) of the
same box at the same pose, mirrored as above:

| stack RELION reads | per particle: NCC, next reversal | all 8 | offsets |
|---|---|---|---|
| bin8 (as the tomogram) | 0.51-0.77, at most 0.14 | 0.68 (next 0.10) | at most 0.17 voxel |
| bin4 (RELION at --bin 2) | 0.51-0.73, at most 0.14 | 0.66 (next 0.09) | at most 0.14 voxel |

The first run, before the comparison was fixed, failed everywhere (NCC 0.02);
the cause was RELION's map, not the export (below).

### Picks or particle stacks, without an MRA run (16 November 2026)

```bash
python scripts/export_relion.py --dry-run --project <project> --particles TS_01:picks:pytom \
    TS_02:picks:pytom --box 48
```

For someone who goes on in RELION after picking (docs/entry_and_exit.md, Exits).
`--particles` takes picks or particle stacks of the registry, one per series.
`relion_export.read_particle_set` gives each particle the pose an MRA run of its
stack would start from:

- a stack's particle is the row `registry_particles` gives a run;
- a pick is what extraction would record: the pick less its centre offset, and
  its angles.

From there the conversion, the dry run and the gate are the class export's.

- **What is written.** No `reference/`. The commands extract and, when the picks
  have poses, reconstruct the average at them. Picks without poses, or with
  only some, go as positions only.
- **Where a particle lands** does not depend on the box: the rounded pick plus
  the shift, for every even box. So `--box` is only what RELION extracts.
- **The check.** `--relion-check` sets RELION's reconstruction against the
  pipeline's own average of the same boxes at the same poses. On the 407 Gag
  picks of TS_01 (404 exported, box 32, bin8) the map as written correlated
  best:

  | NCC as written | next of the eight reversals | offset |
  |---|---|---|
  | 0.514 | 0.100 | 0.04 voxel |

### RELION facts found on the way

- `reconstruct_particle` writes `data_merged.mrc` (the backprojected data) and
  `merged.mrc` (the data divided by its Fourier weights). A few particles' weights
  are a few planes, so `merged` is mostly noise: on a gold bead `data_merged`
  held the bead at the centre and `merged` only streaks. It also inverts the
  contrast (`flip_value` is true in 5.0). The check compares `-data_merged`.
- `--no_ctf` fills the weights with 1; nothing else changes.
- `reconstruct_tomogram` with `--x0/--y0` put a region at twice its origin
  (found by correlating it against the whole tomogram, NCC 0.88). Not used.
- `reconstruct_tomogram --bin 2` from a bin4 stack of odd-sized images is not on
  IMOD's grid: 0.2-0.7 voxel, with a scale along the images' odd axis. Its
  particles at the same binning are exact (bin4 row above), so the geometry
  check runs at the tomogram's binning and binning is checked on particles.

### What RELION's model drops

A rotation and a shift per image: tiltalign's per-view magnification (MagOption 1
here), stretch and skew are not representable, and RELION's own IMOD import
drops them too. The export reports how far that moves the aligned image's
corners (`RelionTilt.dropped_px`): on TS_01, magnifications 0.9996-1.0013, up to
0.88 bin8 pixel, 4.8 A. Polishing absorbs some of it. To keep it, the exported
images would have to be resampled by each view's magnification, or the
alignment solved without one; not decided.

## Open

- **Hand (rlnTomoHand).** RELION's documentation: it "has to be determined
  experimentally. In our experiments, it has always been -1." The check writes
  -1; nothing here measures it. It does not matter for geometry or at ~20 A, it
  matters for the defocus gradient at high tilt and high resolution.
- **Astigmatism angle.** CTFFIND fits on the aligned stack
  (`astigmatism_frame: aligned_stack`); `defocus_angle_in_raw_frame` turns the
  angle back by the alignment's rotation. Not checked against a fit on raw images.
- **Dose.** rlnMicrographPreExposure counts every acquired view in acquisition
  order, the left-out ones too. Some mdocs give no dose (10164: ExposureDose 0),
  so the lane has to give one. Without an mdoc the order falls back on the z
  values; for RyR1's frames that is the angle order, and a dose given there would
  weight the wrong views if they were taken dose-symmetrically, so RyR1 is
  exported without one.
- **Beads** are not looked for: a class with gold beads in it exports them. MRA
  usually puts them in a class of their own; the fiducial model would say where
  they are on bead-aligned series.
- **Runs in export folders** are read through their manifest (unit-tested on a
  synthetic Dynamo project, and RyR1's class below was one); no export of one has
  been checked by RELION yet.
- **CTF from a CTF model** is unit-tested only: the local TS_01 project has no
  CTF model, so no RELION run has read a fitted defocus from this export yet.
- **A real class.** RyR1's class 1 of `mra_pad_ssn_g2atan_port` (iteration 5) was
  exported on max on 10 November 2026 with `--stack-binning 2`: 1,235 particles, 49
  duplicates left out, 1,186 exported from 5 series of 24 to 26 views, RELION at
  `--bin 4` for 13.44 A. Its halves came out 782 and 404 (53 groups of neighbours,
  dealt series by series), the reason the halves are now dealt over the class; that
  export is to be written again. Every series noted no dose, the order from z
  values, and a CTF model fitted on another final stack of the series. RELION has
  not run on it yet; at 13.44 A its Refine3D cannot pass Nyquist, 27 A: a check of
  the export before finer rounds.
- **RELION at MDC.** Found 10 November 2026: Environment Modules (no `module
  spider`) list `relion/v5/gpu/sm86-cu11.7` (an A40 build; the group's
  `/fast/AG_Kudryashev/software/relion-5.0.1`), `relion/v4/gpu/sm86-cu11.7` and
  someone's `relion/xchu/v4`, `/v5`; nothing on PATH. `relion_commands.sh` loads the
  module `RELION5_MODULE` names, stops if RELION is not found, and gives Refine3D
  the job's GPUs. `module show`: RELION 5.0.1 (`build-gpu_sm86_cu11.7`), with
  `openmpi/v5.0.10` loaded as a requirement. On max023, a node of an interactive
  A40 job (job 3914387, one task), its `relion_refine --version` fails:
  `libucp.so.0` (UCX, Open MPI 5's network library) is not found (`ldd`: libucp,
  libucs, libucm, libuct, libxpmem not found; none of them under the group's
  software, /usr/lib64 or /opt). With the group's other Open MPI, `openmpi/v5.0.5-xchu` (the same
  libmpi.so.40), the same RELION starts: `5.0.1-commit-cad71b`, `CUDA-ACC=single`,
  nothing missing. relion_commands.sh therefore takes `RELION5_MODULE` as one or more
  modules and `RELION5_HOME` as an installation whose bin/ and lib/ go first, and at
  MDC: `RELION5_MODULE=openmpi/v5.0.5-xchu`,
  `RELION5_HOME=/fast/AG_Kudryashev/software/relion-5.0.1/build-gpu_sm86_cu11.7`.
  It runs `relion_refine --version` first and stops, naming what is missing, if it
  fails. In that one-task job `mpirun` of 5.0.5 refused two ranks (`not enough
  slots`, it takes its slots from Slurm; a second `srun --ntasks=2` inside the job
  is refused too); with `--map-by :OVERSUBSCRIBE` both ranks started
  `relion_refine_mpi --version` (5.0.1, CUDA-ACC=single), after which prterun called
  rank 0's exit improper, as RELION exits after `--version` without `MPI_Finalize`.
  A real Extract and Refine3D ran there on 7 December 2026, in a batch job with these
  two variables ([RELION 5.0.1 on max](#relion-501-on-max-7-december-2026)). PRTE had also warned that its session directory, with the ranks' shared memory,
  sat on GPFS (TMPDIR on /fast). relion_commands.sh now stops when the job has fewer
  Slurm tasks than MPI ranks, and puts that directory in /dev/shm unless
  `RELION5_MPI_TMPDIR` names another.
  (`relion/xchu/v5` loads but puts no relion_refine on PATH.)

## RELION 5 on a Mac, for checks

CPU only, no GUI, built 9 November 2026 in `~/Developer/relion5` (source at
ver5.0 7f45a71, conda env `~/Developer/relion5/env` from conda-forge: cmake 3.31
(4.x rejects RELION's CMakeLists), openmpi, llvm-openmp, c-compiler, cxx-compiler,
fftw, libtiff, libpng, libjpeg-turbo, zlib, python 3.11):

```bash
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DGUI=OFF -DCUDA=OFF -DFETCH_WEIGHTS=OFF \
  -DPYTHON_EXE_PATH=$PWD/env/bin/python3 -DCMAKE_PREFIX_PATH=$PWD/env
cmake --build build -j 8 --target reconstruct_tomogram reconstruct_particle image_handler
```

`--o` of relion_tomo_reconstruct_tomogram is a folder: the volume is written to
`<o>tomograms/rec_<name>.mrc`.
