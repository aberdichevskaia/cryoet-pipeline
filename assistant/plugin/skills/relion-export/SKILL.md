---
name: relion-export
description: Export a class of an MRA run to a folder RELION 5 runs as it is, for high-resolution refinement, at the MRA's pixel or another binning, submit RELION's job on it, go on at a finer binning from a finished Refine3D, and measure whether RELION improved on it. Use when the person says a class of an MRA run looks right and wants it in RELION, asks to send particles or a class to RELION, asks for RELION at bin 4 or another binning, asks to run RELION on an export or to refine further at a smaller pixel, asks what RELION made of an export or whether it improved on the MRA, or asks how to go on from MRA to RELION.
---

# A class of an MRA run, for RELION 5

Paths are from the repository root. What the export writes, its frame and how it
was checked: `docs/relion_export.md`.

## 1. The run and the class

- A project's MRA runs are in `<project>/mra/<NAME>/` (`plan.json`, `setup/`,
  `ite_0001/`, ...); the project is the lane config's `[run] project`. Use the run
  and the class the person names. If they name a class but not the run and the
  project has more than one run, list them (`ls <project>/mra`) and ask.
- A class is a channel of the run: `ite_<n>/average_<c>.mrc` are its classes after
  iteration n. The choice of class is the person's. Asked which looks best, say what
  the run shows (class sizes, decoys per class) and leave the choice to them.
- Two kinds of run can be exported: a run of the registry (`<project>/mra/<NAME>`,
  from a lane's MRA stage or `--source`), and a run in an export folder of
  `scripts/export_dynamo.py` (a Dynamo project or a run of the port beside it, such
  as `<project>/dynamo/<export>/<NAME>`), whose `export_manifest.json` says where its
  particles came from. The script refuses a run that neither traces, and says why.
- Unless the person names an iteration, the last finished one is exported. Say
  which. A run with early stop (`stops.json` in its folder) left some iterations
  out: they have no `ite_` folder and cannot be exported, and the last one it
  computed is its last (`docs/agent/playbook/averaging.md`, V-15).
- One class per export. Two classes asked for in one RELION job can be one
  population: run them again as one class first, then export that run
  (`docs/agent/playbook/averaging.md`, V-14).

## 2. Dry run, shown

```bash
python3 scripts/export_relion.py --dry-run --run <project>/mra/<NAME> --class <C>
```

Add only what the person asks for, to the dry run and the export alike:

- `--agree <project>/mra/<OTHER>:<C2>`: only the particles also in that run's class;
- `--iteration <n>`; `--stack-binning <b>`, when the default (tilt images binned to
  1 A per pixel or more) is not what they want;
- `--binning <N>`, when they want RELION at another pixel than the MRA's from the
  start ("RELION at bin 4"). N counts raw pixels of the tilt images, as a lane's
  binning does: bin 4 of RyR1's 1.68 A is 6.72 A. Extract and Refine3D run there,
  the box rescaled (52 voxels at bin 8 are 104 at bin 4, eight times the voxels per
  particle) and the class average and mask resampled to it. The dry run says so in a
  line; a binning that gives no even whole box is refused, naming those that do. The
  binning is the person's choice: never refuse it for being finer than the MRA's;
  after a Refine3D has finished, a finer pixel is section 6 instead;
- `--dose-per-tilt <e/A^2>`, when a note says the mdoc gives no dose (below);
- `--relion-check $(command -v relion_tomo_reconstruct_particle)`: RELION
  reconstructs the exported class and the script compares it with the exported
  reference. It runs RELION on this node: only when the person asks, RELION 5 is
  found, and the class is a few hundred particles.

Show the person what it printed, in a few lines:

- the class's particles, the decoys left out (decoys in a class mean it holds noise
  too), the duplicates left out, the two halves. Neighbours closer than a box stay in
  one half and the halves are balanced over the class, so they differ only when one
  group of neighbours is too large to balance: say so, with the largest group the
  dry run names;
- each series: views, the tilt images' binning, the stack's size in GB, and its
  notes. A note "no dose" means RELION would weight no tilt by dose: ask the person
  for the dose per tilt and dry-run again with `--dose-per-tilt`. The other notes
  (no CTF model, optics assumed, order from z values) go to the person as they are;
- where it will write, `<project>/relion/<NAME>-class<C>`.

Then ask whether to export, in words, quoting the reason the journal will keep;
never with the command line.

## 3. Export

After an explicit yes, within 30 minutes of the dry run, the same command, word for
word, without `--dry-run` and with `--reason "<what was asked, and by whom, in
English>"`: the reason you quoted. The person's answer lets that command run
without another question; any other command asks them again.
The script checks that it is the dry run you showed: a changed option, a newly
finished iteration, another person's dry run or an older one is refused. Show the
refusal, dry-run again and ask again; never get round it. Every dry run and export
goes into the project's journal.

Tell the person:

- the folder, and how many particles went in;
- its notes: what the rows fall back on;
- that maps RELION makes from it are the mirror of the pipeline's MRA maps (RELION
  is given IMOD's standard orientation, the pipeline's tomograms are its mirror);
- that rlnTomoHand is -1, not measured for their data;
- the next step: `relion_commands.sh` in the folder, Extract at the MRA's pixel (or
  at `--binning`'s), then a gold-standard Refine3D from the MRA poses. The folder's
  README.md says why. Offer to submit it (section 4).

## 4. RELION in a job

Never run RELION, `relion_commands.sh` or `mpirun` in this shell; the guard blocks
them. On a login node or in an interactive job they would take the node, and
Refine3D needs MPI. The export's job is submitted with `--submit`, as a lane is: the
dry run, shown, an explicit yes, then the submission with `--reason`.

```bash
python3 scripts/export_relion.py --dry-run --submit <project>/relion/<NAME>-class<C> \
    --config <a lane config of the project>
```

- `--submit` takes the folder the export wrote, as it printed it; never a folder
  made up. `--config` is a lane config of the export's project, the one whose MRA
  the class came from when there is one. The job runs where the lane's MRA stage
  runs, or else its last GPU stage, with that stage's memory; `--stage <name>` only
  when the person wants another. The job asks for its own tasks, CPUs
  and time: 3 tasks of 8 CPUs and a day for a class (`--time` when the person wants
  another limit), 1 task and 12 hours for picks or particles.
- RELION comes from the environment of the shell you run in, which the job
  inherits: `RELION5_MODULE`, `RELION5_HOME`, or PATH. When the dry run says RELION
  would not be found, tell the person to set them in their own terminal and start
  the assistant again from it; do not set them yourself. At MDC:
  `RELION5_MODULE=openmpi/v5.0.5-xchu` and
  `RELION5_HOME=/fast/AG_Kudryashev/software/relion-5.0.1/build-gpu_sm86_cu11.7`.
  On cryoem.se: `RELION5_MODULE=relion/5.1`.

Show the person what the dry run printed: the sbatch command (partition, GPUs,
memory, time), the stage it came from and what was not taken from it, RELION's
variables, Slurm's answer, and every problem. It refuses:

- a folder RELION has run in (`Extract/`, `Refine3D/` or `Reconstruct/` there),
  which RELION would write over: another run needs a new export (`--out`), or the
  person moves those folders away themselves;
- a second job on the same export while one is queued or running;
- for a class, a stage that asks for no GPU;
- `MPI` or `THREADS` set in the shell, which would change the job's ranks or threads;
- a RELION the job would not find, and what Slurm refuses.

Then ask whether to submit, in words, quoting the reason. After an explicit yes,
within 30 minutes of the dry run, the same command, word for word, without
`--dry-run` and with `--reason "<what was asked, and by whom, in English>"`. A changed option, lane, variable or relion_commands.sh, or
another person's or an older dry run, is refused: show the refusal, dry-run again
and ask again. It prints the job's ID and its log, `slurm-<job id>.out` in the
export's folder, which you can read for the person.

The job reads and writes only the export's folder, so it neither waits for the
project's jobs nor holds them up. Measured: a ribosome class at bin8 took 34 minutes
on two A40s at MDC (job 4101023), and the course's RyR1 class 9 minutes on one A5000
on cryoem.se. When it has ended, or while it runs, read it with

```bash
python3 scripts/show_relion.py <project>/relion/<NAME>-class<C>
```

and not with Python of your own. It says how many particles Extract kept, whether
Refine3D finished and converged, the resolution it reports iteration by iteration,
and how far it moved the poses from the export's: iteration 0 must be zero (else the
export was misread), then the turn and shift of the last iteration, by tomogram, and
the move against position, where a slope of some percent with r near 1 is a pixel
size that differs between the export and RELION. Its `!` lines are the checks: a
resolution where the halves are still joined or at Nyquist measures nothing. Say
that at the MRA's pixel the run checks the export; it does not measure what the
particle can reach. Whether RELION improved on the export is section 5, never the
poses' moves; going on at a finer pixel is section 6.

## 5. Did RELION improve on the export?

RELION's resolution cannot answer it: the MRA has none to set beside it (its halves
were aligned to one shared reference), and how far RELION moved the poses says
nothing of whether it moved them the right way. Never answer it from those, nor with
Python of your own. A short job measures it once Refine3D has finished:

```bash
python3 scripts/export_relion.py --dry-run --submit <project>/relion/<NAME>-class<C> \
    --config <a lane config of the project> --before-after
```

In it RELION reconstructs Refine3D's particles twice from the tilt images, the same
way: at the poses Refine3D started from (the export's, the MRA's) and at those it
ended with, into `before_after/<Refine3D job>/` in the export. Then
`scripts/relion_particle_check.py` checks the export's geometry on the series with
most particles: RELION must see test particles where the pipeline puts them. The
job is one task of 8 CPUs without a GPU, two hours at most, where the lane's stage
without a GPU runs (`--stage` takes another stage's partition and memory, never its
GPU).

Show the dry run as in section 4 and ask in words, quoting the reason; after an
explicit yes, the same command without `--dry-run` and with `--reason`. It refuses a
Refine3D that has not finished, a `before_after/` folder already there for that job
(show_relion.py reads it; to make it again the person moves it away), and a job of
this export queued or running. Do not wait for it: say when to ask again. Once it
has ended, `scripts/show_relion.py <export>` measures it under the Refine3D job:

- the FSC of each pair of half maps at 0.5 and 0.143, with the export's mask
  (`reference/mask.mrc`), and beside them the FSC of Refine3D's own halves and what
  RELION reported, which should agree;
- the verdict, its `=` line. Give it as it stands: *better*, Refine3D's poses reach
  0.143 two shells or more finer, a real gain, since the export's halves share one
  reference, which raises their curve if anything; *no clear change*, within one
  shell; *no gain*, two shells or more coarser: RELION brought no gain, and how much
  of the difference is the shared reference cannot be told, so never say that
  RELION made the map worse; *not to be told*, both at Nyquist or neither reaching
  0.143;
- the export's check: passed, or FAILED with the test particles' offsets. A failure
  is a fault of the export, which RELION's moves may be making up for: say so, with
  the numbers, as a suspected bug of ours.

Its `!` lines are checks: a map at Refine3D's poses coarser than where RELION's
halves are still joined (40 A) has no independent curve either, and a
reconstruction that failed names its log.

For a round (section 6) the same job measures the round's last Refine3D against
the poses it started from, the earlier Refine3D's, with the round's mask. Both ends
are RELION's gold-standard poses there, so its verdict goes both ways: *better*,
*no clear change*, or *worse*, which may be said as it stands.

## 6. Another pixel after a Refine3D: the next round

Once a Refine3D on the export has finished, RELION goes on from it at another
binning, as RELION's own tutorials go from bin 8 to 4 to 2, in a job of its own:

```bash
python3 scripts/export_relion.py --dry-run --submit <project>/relion/<NAME>-class<C> \
    --config <a lane config of the project> --binning <N>
```

The job extracts the last Refine3D's particles again at bin N, at the poses it
ended with (`Extract/job<next>`), then refines them (`Refine3D/job<next+1>`):
gold-standard, the same local searches and symmetry, from that Refine3D's map
low-passed to the resolution it reached (`--ini-high` when the person wants
another), with the export's mask; both maps resampled to the new box in
`rounds/<Extract job>/`, with the job's script and `round.json`. It takes the place
and resources of RELION's first job (section 4: a GPU stage, 3 tasks of 8 CPUs, a
day; `--time` for more, as a finer pixel takes longer).

Which of the two the person means, when they ask for bin 4: before any RELION on the
class it is the export's `--binning` (section 2); after a finished Refine3D it is a
round from RELION's poses. If a Refine3D has finished and they could mean either, say
in a line what each does (a round goes on from RELION's poses; a new export to
another `--out` starts again from the MRA's) and let them choose.

Show the dry run as in section 4: the round's start (its binning, pixel, box), the
new binning, pixel and box, the Extract and Refine3D jobs, the low-pass and where it
comes from, the sbatch command and every problem. It refuses a Refine3D that has not
finished, a job after it (a round has started already), a binning that gives no
even whole box or that the export's tilt images cannot reach (they were written
binned: a multiple of their binning only), a missing or mismatched
`reference/mask.mrc`, a class of picks or particles (no mask; their refinement is
the person's), and what section 4 refuses. Then ask in words, quoting the reason;
after an explicit yes, the same command without `--dry-run` and with `--reason`. Do
not wait for it: say when to ask again.

`scripts/show_relion.py <export>` reads a round under its Refine3D job: "a round from
Refine3D/job<n>", the poses held to that Refine3D's final ones (iteration 0 must be
zero), and the last iteration also against the export's. Whether the round improved
the map is the before-and-after job of section 5 on it.

## 7. What it does not do

- It does not look for gold beads: a class that holds beads takes them to RELION.
- It writes over nothing: a folder already there is refused; another export goes
  to another `--out`.
- Its geometry and particle conversion were checked with RELION's own programs on
  EMPIAR-10164 (docs/relion_export.md). On a new dataset the before-and-after job
  (section 5) runs `scripts/relion_particle_check.py` on one of its series;
  `scripts/relion_geometry_check.py` stays the person's to run.
- An export at `--binning` and a round have not yet run on a cluster: their
  resampling matches RELION's own `relion_image_handler`, and their commands were
  checked with stand-ins for RELION only. Say so when the person runs the first.
