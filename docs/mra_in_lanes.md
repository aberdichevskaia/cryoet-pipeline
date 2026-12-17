# MRA in lanes

## Purpose

Until now an MRA run was one `sbatch` of `scripts/mra_port_run.sbatch` with about
ten variables in the environment, typed by hand: no dry run, no journal, no check
of the queue, and nothing the assistant could submit. This document makes the MRA a
stage of a lane, submitted by `scripts/submit_lanes.py` like every other stage,
with defaults that follow the lab's rules, so that a lane can classify its
particles right after picking or after the picks have been looked at. Agreed with
Anna on 2026-11-09 (the decisions at the end).

## What a lane says

**The stage turns it on.** A lane runs an MRA when one of its `[[run.stage]]`
tables runs the step `mra`:

```toml
[[run.stage]]
name = "mra"
from = "mra"
until = "mra"
time = "1-00:00:00"
sbatch = ["--partition=gpu", "--gres=gpu:a40:4", "--cpus-per-task=8", "--mem=64G"]
```

`mra` is the last step of every lane's chain, after `extract-particles`. It is not
a step of `scripts/run_series.py`, which renders one series at a time: the MRA
classifies the particles of all the lane's series together, in one job of
`scripts/mra_port_run.sbatch`. Its stage therefore runs nothing else, and like any
stage it must follow the one before it without a gap: the stage that ends at
`extract-particles`. A lane without such a stage runs no MRA, as every lane written
before this did.

**`[mra]` holds only what differs from the defaults.** Left out, the MRA follows
the rules below. A key set here replaces one default, and the dry run says which
values are the lane's and which the rules'. `[mra]` without a stage that runs `mra`
is refused, like any key nothing reads.

| Key | Default | What it is |
|---|---|---|
| `name` | `<[lane] variant>-<one letter per seed>`, e.g. `bin8-ssn`; for a class run `<from_run>-c<classes>-<letters>`; `-x<N>` after either with `symmetry_expansion` | the run, `<project>/mra/<name>` |
| `seeds` | `["subset", "subset", "noise"]` | one kind per channel; or `["map"]` with `reference` |
| `subset_particles` | 300 | the particles a `subset` or `blob` seed averages |
| `reference` | none | the map a `map` seed refines from, in the particles' box |
| `schedule` | `"coarse_to_fine"` | or `"fixed"` |
| `rounds` | 5 (1 for `fixed`) | how many rounds; `coarse_to_fine` steps from the first low-pass to the last in this many (at least 2); `fixed` has one band, so one round |
| `iterations` | 1 per round (5 for `fixed`) | each round's iterations, one number or one per round; each iteration averages its classes once |
| `refine_levels` | 2 | how often each iteration refines its angular grid around a particle's best angle, halving the step: 2 is three passes over the angles, all against that iteration's one reference; 0 or more, one number or one per round. A global round from `global_step_deg` refines at least as often as it takes to reach its own step |
| `early_stop` | `"off"` | or `"fsc"`: a round ends early when its classes stop gaining, by the even/odd FSC of each class (below); off, every iteration of every round is computed |
| `stop_patience` | 1 | with `early_stop = "fsc"`: how many iterations in a row without a gain end a round; RELION's auto-refine waits one |
| `first_lowpass_nyquist`, `last_lowpass_nyquist` | 2.0 and 1.1 | the first and last round's low-pass, in multiples of the particles' Nyquist (2 × their pixel) |
| `first_lowpass_angstrom`, `last_lowpass_angstrom` | none | the same in Å, instead of the multiples |
| `lowpass_angstrom` | none | every round's low-pass in Å, one number or one per round, in any order, in place of first to last (and of `fixed`'s 16 Fourier px); each round's atan step follows its own. Dynamo's `low`. Not with the first and last keys or `lowpass_steps` |
| `lowpass_nyquist` | none | the same in multiples of the particles' Nyquist; not with `lowpass_angstrom` |
| `highpass_px` | 2 | each round's high-pass in Fourier px of the particles' box, one number or one per round. Dynamo's `high` |
| `lowpass_steps` | `"angstrom"` | rounds in equal steps of resolution, or `"fourier"` |
| `diameter_angstrom` | `[pick] particle_diameter_angstrom` | the particle where it is widest: each round's angular step and the mask |
| `global_rounds` | 2 (none for `fixed`) | the first rounds, which search every orientation |
| `global_step_deg` | none | a coarser grid for the global rounds, refined down to their step |
| `angular_step_deg` | atan(resolution / diameter); 5 for `fixed` | each round's angular step in degrees, one number or one per round: a global round searches every orientation on it, a cone is `cone_steps` of it wide, and each refines `refine_levels` times from it, no more; not with `global_step_deg` (not Dynamo's) |
| `global_full_box` | false | search the global rounds at the full box |
| `cone_steps` | 3 | each cone's width in angular steps; one number, or one per round (of `rounds`). 0 searches no cone: each particle keeps its axis, and with the in-plane range left at the cone's, its orientation |
| `inplane_range_deg` | the cone's width; 360 in a global round | how far each round turns a particle about its axis, in degrees, one number or one per round. Dynamo's `inplane_range` |
| `inplane_step_deg` | the round's angular step | the in-plane step in degrees, one number or one per round. Dynamo's `inplane_sampling` |
| `refine_factor` | 2 | each refinement level searches this many steps of the level before around the best angle, one number or one per round; the step halves at every level whatever it is. Dynamo's `refine_factor` |
| `search_box_px` | the particles' box; a global round's smaller one | the box each round searches at, in px, even, one number or one per round: smaller than the particles' box downsamples, and a box that divides it is refused (Dynamo bins then, which is not ported) unless `antialias`. Dynamo's `dim`. Not with `global_full_box` |
| `antialias` | false | low-pass every map to a global round's smaller box before shrinking it (not Dynamo's) |
| `shift_limit_px` | 3 | how far a particle may move from its shift centre, in px of its box, one number or one per round. Dynamo's `area_search` |
| `shift_centre` | `"box"` | where the shift limit is measured from, one or one per round: `"box"`, the box centre (Dynamo's `area_search_modus` 1), or `"previous"`, the shift the iteration starts from (modus 2), so a particle can move further over the iterations |
| `mask_radius_px`, `mask_edge_px` | the particle's radius + 3 px, 2 px | the sphere that aligns, classifies and averages |
| `mask_file` | none | a mask of any shape in the particles' box, instead of the sphere |
| `classification_mask_file` | the mask | a second mask in the particles' box: after each search, every particle's CC with every channel is computed again under it, and its class chosen by that CC; searches and averages keep the mask. Dynamo's `mask_classification` (table column 11). Not with `seeds = ["map"]` |
| `symmetry` | none | `"cN"`, like `"c4"`, or helical `"h[dphi,rise]"` / `"h[dphi,rise,repetitions]"` (deg and px of the particles' box per copy; needs `global_full_box = true` when there are global rounds), one or one per round: each channel's reference symmetrized about the box's z axis, through its centre, before it is searched with, with its average's Fourier coverage; the classification CCs' reference too, without it; the class averages are not. Dynamo's `sym`; its `dN` is refused (below) |
| `decoy_label` | none | the label of decoy stacks of the same series, classified after the particles |
| `from_run` | none | an earlier run of the project, whose classes are run again (below) |
| `from_classes` | none | its classes, by number, as its report shows them |
| `from_iteration` | its last | the iteration whose classes they are; it must have finished |
| `start_poses` | `"run"` | the poses that iteration gave the particles, or `"picked"`: their picks' |
| `symmetry_expansion` | none | read every particle N times, turned by k × 360° / N about the reference's N-fold z axis ([symmetry_expansion.md](symmetry_expansion.md)); needs `global_rounds = 0` (not Dynamo's) |
| `symmetry_axis_offset_px` | through the box centre | `[ox, oy]`: the axis through the box centre + (ox, oy, 0) px, as `scripts/rotational_symmetry.py` reports it. With `symmetry_expansion` the copies turn about it; with `symmetry` every particle is moved so that it lands on the box's z axis, which Dynamo's operators turn about (`dynamo_mra_setup.m`'s `axis_offset`, below). Not with both |

`rounds`, `iterations` and `refine_levels` (2026-12-07) are not dynamo_mra_setup.m's,
which fixed them. Left out they are None in the lane's request, so a run asked for
before them compares as it did. They change what the iterations search and how many
there are, never the setup's seeds or mask, so they are not among the setup's
variables either: each iteration's record holds its search, and plan.json's
`setup.derived.rounds` names every round's iterations and refinement. A run made by
hand (`mra_port_run.py --rounds`, `--iterations-per-round`, `--refine-levels`, or
`ROUNDS`, `ITERATIONS_PER_ROUND`, `REFINE_LEVELS` for the sbatch) and asked for again
with more iterations in its last round carries on from where it stopped; other
rounds change an earlier iteration's search and are refused under the same name. A
lane's run of the same name with other values is refused like any other change.

`angular_step_deg` (2026-12-08, `mra_port_run.py --angular-step`, `ANGULAR_STEP` for
the sbatch) sets each round's angular step by hand, where the lab's rule takes
atan(resolution / diameter): a colleague asked for a de novo search of 360° in 18°
steps refined to 9°, then cones of 16° and 14° in 8° and 7° steps refined to 4° and
3.5°, which `global_step_deg` cannot give, since it refines the global grid down to
the round's atan step (8.4° for RyR1 at 50 Å). Like `global_step_deg` it is one of the
setup's variables, and only when given, so the runs asked for before it keep their
fingerprints.

The keys of 2026-12-15 (`lowpass_angstrom` or `lowpass_nyquist`, `highpass_px`,
`inplane_range_deg`, `inplane_step_deg`, `refine_factor`, `search_box_px`,
`shift_centre`, and `shift_limit_px` round by round) are what Dynamo sets in every
round and dynamo_mra_setup.m fixed. Left out, each is the value the runs before it
used, None in the lane's request, so they compare as they did and keep their
fingerprints. The low-pass list is one of the setup's variables when given, in Å as
`lowpass_angstrom`, and then `first_lowpass_angstrom`, `last_lowpass_angstrom` and
`lowpass_steps` are empty; the rest change only the search, so each iteration's record
holds them and plan.json's `setup.derived.rounds` names them in a round when they are
not the rule's. By hand they are `mra_port_run.py --lowpass`, `--highpass`,
`--inplane-range`, `--inplane-step`, `--refine-factor`, `--search-box`,
`--shift-centre` and `--shift-limit` ("3 3 2 2 2"), or `LOWPASS`, `HIGHPASS`,
`INPLANE_RANGE`, `INPLANE_STEP`, `REFINE_FACTOR`, `SEARCH_BOX`, `SHIFT_CENTRE` and
`SHIFT_LIMIT` for the sbatch; a Dynamo project refuses them, its search being
Dynamo's own. `refine_levels` has no upper limit any more (4 was the port's first
draft's, not Dynamo's) and `cone_steps` may be 0.

A refinement level searches as Dynamo's `dynamo__multigrid_convention.m` does (the
same in 1.1.511 and 1.1.591): the step halves, the range becomes `refine_factor` of
the level before's steps, and a range of 0 stays 0. Until 2026-12-15 the port divided
the step by `refine_factor` and opened a range of 0, which is the same only at the
default factor 2 with both ranges open, as every run before had them. Measured the same
day with the installed Dynamo 1.1.511 (`scripts/dynamo_refine_check.py`): its
`dynamo_align` printed, level by level, the triplets and ranges the new rule gives in
five cases (the default; a closed cone; factor 1.5; a closed in-plane range at factor 3;
Dynamo's own default factor 1.8 over three levels), four of them unlike the old rule's,
and a closed cone gave the particle back its starting axis. The project's
`pipeline_align_one_particle.m` refines through the same function in the source; it was
not run.

`classification_mask_file` (2026-12-16) is Dynamo's classification mask. When a
project's `mask_classification` is not its alignment mask voxel for voxel, Dynamo's
MRA plugin (`dynamo_plugin_post_multireference_tutorial.m`) calls
`dpkproject.recomputeCC` after the searches: each particle, at the pose a channel found
for it, is correlated again with that channel's starting reference under the
classification mask (`dynamo_data_CC`: the particle turned back into the reference's
frame, the reference filtered by the particle's turned wedge, Pearson's correlation
over the mask's nonzero voxels), table column 11, and the classes are chosen by it.
The searches, the poses and the averages keep the alignment mask. The port computes
the same (`dynamo_search.classification_cc`), writes it as column 11 of a Dynamo-layout
run and as `classification_cc` in an iteration's particles.parquet, and records the
mask as the setup's input and its `classification_mask.mrc`; left out, nothing changes.
By hand it is `mra_port_run.py --classification-mask` or `CLASSIFICATION_MASK`;
`dynamo_mra_setup.m` takes `classification_mask_file` too, and a Dynamo project
classifies under its own `settings/mask_classification.em`. Measured with the
installed Dynamo 1.1.511 on the Mac: `scripts/dynamo_classification_cc_check.py` set
the CC beside `dynamo_data_CC`'s on 8 particles under 3 masks (largest difference
4e-10, the particle read only inside the box's sphere, as Dynamo reads it), and
`scripts/dynamo_classification_mask_check.py` had Dynamo compute a phantom project of
two classes, 80 particles and 2 iterations with a block for a classification mask,
which `scripts/port_acceptance.py` replayed: the same classes as Dynamo's for all 80
in both iterations, where the block had moved 18 and 10 particles from the classes
the search's CC gave. One difference remains: `recomputeCC` reads the refined table
back from its file, whose poses are rounded to 5 significant digits, so Dynamo's
column 11 is computed at poses up to 0.005 deg off the ones its search found. At
those rounded poses the port's CC is column 11 to its own 5 digits (5e-6); at the
exact poses it differed by up to 1.6e-4. The port does not round, as it does not
round the poses between iterations either.

`symmetry` (2026-12-16) is Dynamo's `sym`, which a project applies round by round in
two places. The iteration setup (`+dpkproject/preprocessReferences.m`) puts each
starting reference through `dim`, then `dynamo_sym`, then the band and the
normalization, and symmetrizes it with the Fourier coverage of the average it is
(`symmetrize_with_fmask`, on by default; a project's seeds start with a full one,
which divides nothing); `recomputeCC` symmetrizes the classification CCs' reference
without it. The MRA plugin's class averages are not symmetrized. The port does the
same (`dynamo_search.symmetrize`): a Cn map is the map plus its copies turned by
k × 360° / N about z through the box centre, over N, each copy turned as `dynamo_rot`
turns it, 0 outside the box's sphere, so out there the map over N; when the coverage,
turned and averaged the same way, varies inside the sphere of radius N/2 − 2, the
spectrum is divided by it where it reaches 1 / (2N) and zeroed elsewhere. A plan that
symmetrizes keeps every class's coverage beside its average (`fmask_<channel>.mrc`,
kind `fourier_mask`; `fmask_average_ref_K_ite_N.em` in Dynamo's layout), and an
iteration's record holds its `symmetry` and `fourier_masks`; a plan without symmetry
records neither, so the runs before it keep their fingerprints. By hand it is
`mra_port_run.py --symmetry "c1 c1 c4 c4 c4"` or `SYMMETRY`; a Dynamo project
symmetrizes as its cards say.

Dynamo's `dN` is refused, here and by `dynamo_mra_setup.m`: `dynamo_dsym` averages the
map with itself turned by [0, 90, 90], a 120° turn about a body diagonal and not a
2-fold, before the Cn. Measured with Dynamo 1.1.511: its `d2` and `d3` maps keep the
z axis's C2 and C3 (correlation 1.000 and 0.995 inside the sphere) and have no 2-fold
perpendicular to it (at best 0.28 and 0.34 over every azimuth, where a D2 average
gives 1.000). Not ported either: icosahedral operators, `cbo` and multisymmetry files.

Dynamo turns every operator about the z axis through voxel N/2 (zero-based). The
particles of a registry or an export start at their picks with the template's centre
on (N − 1)/2 (`native_to_dynamo` keeps their pull map), half a voxel off along each
axis, and an axis through the template's centre comes out there too: RyR1's C4 axis
sat at the centre + (−0.45, −0.45) px (`scripts/rotational_symmetry.py --order 4`,
2026-10-20). Symmetrized about the box's axis, its four copies would lie up to 1.3 px
apart. `dynamo_mra_setup.m`'s `axis_offset` moved the particles onto it, and since
2026-12-17 the port's setup does the same (`mra_setup.onto_axis`, `[mra]
symmetry_axis_offset_px` with `symmetry`, `--axis-offset`, `AXIS_OFFSET`): each
particle's shift grows by the offset turned into its frame, s + Mᵀo, before the seeds
and the starting table are made, so their average is the map moved by −o. The offset
is measured on the average at the poses the run starts from, its picks' or an earlier
run's. It is a setup variable (`axis_offset_px`), recorded only when given and not 0.
Checked on 2026-12-17 with Dynamo 1.1.511 on the Mac: `dynamo_mra_setup.m` set up two
projects on a phantom export of 600 particles of 24 px, two subset seeds with
`axis_offset = [-0.45 -0.45]` and a subset and a blob seed with `[0.6 -0.3 0.8]`, and
`scripts/compare_mra_setup.py` found the port's starting tables the same in all 600
rows and its seeds the same bit for bit. Without the offset, or with it negated, all
600 rows differed and the seeds correlated 0.81 to 0.99 with Dynamo's.

A symmetrized project of `dynamo_mra_setup.m` with subset or blob seeds is read since
2026-12-17 (`plan_from_dynamo`): the script gives such a seed the coverage of its own
average, 0 past Nyquist, where Dynamo's own setup writes a full one and the port starts
from a full one. Iteration 1 symmetrizes the seed with it, and `dynamo_sym` divides by a
coverage only when, turned, it varies inside the sphere of radius N/2 − 2
(`coverage_divides`, the test `symmetrize` applies); 0 past Nyquist is outside it. A
starting coverage Dynamo would divide by is still refused. On the projects above, set
up again in c4 and c3 (the same tables and seeds, file for file), Dynamo's
`dynamo_sym` gave each seed the same map with its coverage and without, bit for bit,
and the port's, from a full coverage, was within 5e-8 of the largest value; and
`compare_mra_setup.py` read both projects and found them the port's plans, the
symmetry of each of their five iterations included.

Helical symmetry (2026-12-17) is Dynamo's `h[dphi,rise]` or `h[dphi,rise,repetitions]`
(`dynamo_hsym`, read as `dynamo_zaux_parse_sym` reads it: brackets or not, commas or
spaces). Copy i, i from −k to k, is the map turned by i × dphi about z and moved by
i × rise px along it, as `dynamo_shift_rot` makes it, times `dynamo_hsym`'s cylinder
(radius N/2 − 1, half height N/2 − 2) moved the same way; where that falls below 0.99
the copy counts for nothing, and each voxel is the mean of the copies that count
there, 0 outside the cylinder. Dynamo's default repetitions are 2 floor((N / rise −
2) / 2) + 1; it caps them at 2 floor(N / rise), and averages 2 floor(repetitions / 2)
+ 1 copies, so an even number gets one more. The coverage goes through the same with
a rise of 0 and the same repetitions, uncapped, and the spectrum is divided where it
reaches 1 / (2 copies). Dynamo takes the rise in px of the box it symmetrizes: the
search box of the round for the search, the particles' box for the classification
CCs, so at a smaller search box one rise is two. The port replays that in a Dynamo
project, and refuses it in a plan of its own: a helical round is searched at the
particles' box (`global_full_box = true` in a lane with global rounds). A fourth
number, which Dynamo reads as a C order for the helix and then drops (`dynamo_sym`
sets it to 1, `dynamo_hsym` never reads its own), is refused, as are a rise of 0 or
less and repetitions that are not whole.

Measured with the installed Dynamo 1.1.511 on the Mac. `scripts/dynamo_symmetry_check.py`
set the port's maps beside Dynamo's: `dynamo_rot` bit for bit; c2 to c7 to 6e-8 of
the map; with wedge and cone coverages to 9.4e-8, where the coverage had changed
Dynamo's map by 0.25 to 0.55 of its largest value, so the division had to be right. In
`scripts/dynamo_symmetry_project_check.py` Dynamo computed two phantom projects of 80
nearly upright particles, whose coverages vary when turned (std 0.13 to 0.18 inside
the sphere): two channels with a classification mask, c3 at the full box and then c2
at a dim of 16 of 24, and one channel without MRA in c4 for two iterations.
`scripts/port_acceptance.py` replayed every iteration of both: the references
prepared to 4e-7 of their std, the searches to 0.008° and the CCs to 5e-6, the same
classes for all 80, and every class's coverage voxel for voxel. On the way it found
that a project without MRA writes the coverage of its average at a merged weight of
1 / (N + 1) for N particles (`dynamo_average`), not at the 0.1 it compensates at,
which the port had (376 and 408 voxels apart); fixed the same day. The helical
operators were set beside Dynamo's the same way on 2026-12-17: six of them in
`dynamo_symmetry_check.py` (Dynamo's default repetitions, a rise of 2.5 px, an even
number of repetitions, 40 asked on 24 px of which `dynamo_hsym` took 33, no turn,
numbers by spaces) to 8e-8 of the map, three with the three coverages, which changed
Dynamo's map by 0.18 to 0.75 of its largest value; the copies counted as Dynamo
counted them, its cylinder voxel for voxel, and a fourth number left Dynamo's map
unchanged bit for bit. In `dynamo_symmetry_project_check.py` two more projects of the
same particles: two channels with the classification mask, `h[-40,3,3]` at the full
box and then `h[25,2.5]` at a dim of 16 of 24 (five copies for the search, seven for
the classification CCs), and one channel without MRA in `h[-40,3,3]` for two
iterations, coverages varying by std 0.16 to 0.18. Replayed: references to 3.5e-7 of
their std, searches to 0.010°, the same classes for all 80 in both iterations, every
coverage voxel for voxel. Nothing of it has run on a cluster.

**Early stop** (2026-12-08, `early_stop = "fsc"`, off by default) ends a round
when its classes stop gaining, so its remaining iterations are not computed and the
next round goes on. After each iteration every class is split into its odd and even
particles, each half averaged at the poses the iteration gave it, and the two
averages give an FSC under the run's mask. A class gains when that FSC holds at 0.5
to a finer shell than its best so far in the run; `stop_patience` iterations in a
row in which no class gains end the round (an iteration where no class has two
particles counts as a gain). The count starts again in every round, a round's last
iteration never ends it, and every round computes its first iteration, so a run with
one iteration per round, the default, is never shortened: early stop needs
`iterations` above 1, and the dry run says so. Both halves were aligned against the
same reference, so this FSC is not gold-standard and never a resolution to report:
it says only whether the classes still change. The halves cost about as much as one
more averaging, a fraction of a percent of an iteration's search (12 ms a particle
against 3.6 s a particle and channel on the Mac at box 48). The colleagues asked for
the option beside a run without it and for a patience as RELION's (2026-12-08);
Dynamo's `convergence_type` skips to the next round the same way but by its own
measures, and our port leaves it out. Each measured iteration keeps
`class_<k>_fsc_shells` in its run.json, and the rounds ended early are in the run's
`stops.json`; the report names them. Neither key is a setup variable. A run asked
for again with another patience, or with early stop on or off, carries on only while
its path stays the one it took; one that would have stopped elsewhere is refused
under the same name.

`scripts/early_stop_replay.py <project>/mra/<run>` measures a finished run again
as the runner does and writes nothing into it: each class's even/odd shells after
every iteration the run computed, beside the report's Changed class, and where a
stop patience of 1, 2 or 3 would have ended each round (`--patience`, `--json`). On a
run without early stop it is the only way to see the measure; on a run with it, it
says whether it got the numbers the run kept. A patience's verdicts are exact up to
its first stop and read from the full run after it. CPU only, about as long as
averaging every particle once; it holds every particle in memory, so on a cluster it
runs in a job (2000 particles of a 52 px box are about 1 GB). The test it was written
for: one lane run with more than one iteration in its last round and early stop off,
the same with `early_stop = "fsc"` beside it, and the replay over the first, which
should foresee the second's stop and show whether the measure settles where Changed
class falls towards zero.

The defaults are Anna's (2026-11-09): seeds subset, subset, noise; five rounds of
one iteration from 2 × to 1.1 × Nyquist, the first two over every orientation and
the last three in cones three steps wide; every round's angular step
atan(resolution / diameter), the rule since 2026-10-24. The low-pass is relative to
the particles' Nyquist, so it is known only once the particles are: the job reads
their pixel size from the stacks, and the dry run shows the values in Å when the
stacks exist already. At RyR1 bin8 (52 px at 13.44 Å) the defaults give the rounds
of `mra_pad_ssn_g2atan`, the run that agreed with Dynamo: low-pass 13, 15, 17, 20
and 24 Fourier px, the global rounds at 30 and 34 px.

**The particles are the picks.** The MRA takes every particle the lane extracted,
so how many is decided at picking: twice what pytom recommends (the rule since
2026-10-19), or, new here, twice the number the person expects in a tomogram,
`[pick] expected_particles_per_tomogram`. Either way the doubtful half is there for
the noise channel to take. Twice the expected number is taken without a score floor
unless `cut_off` or `number_of_false_positives` sets one, as twice the
recommendation is. `number_of_particles` stays what it was, an exact count, and is
refused beside `expected_particles_per_tomogram`.

## When it runs

| The person wants | Submission |
|---|---|
| the MRA right after picking | `submit_lanes.py <lane>`: the MRA job waits for the extraction stage (afterok) |
| to look at the picks first | `submit_lanes.py <lane> --until-stage <the extraction stage>`, then later `submit_lanes.py <lane> --from-stage mra` |
| another MRA of the same particles | a copy of the lane with another `[mra]` (and `name`), `--from-stage mra` |

The lane says what MRA to run; when to run it is the submission's choice, and the
journal records it with the rest of the plan. `--until-stage` is new, the mirror of
`--from-stage`.

The dry run of a lane with an MRA stage shows the run's folder, its particles and
every setting with its source, and refuses:

- a stage that runs `mra` together with other steps;
- an MRA submitted without the extraction before it, when a series has no particle
  stack under the lane's label (or the decoys' label);
- an existing run folder of the same name, when the extraction runs again in the
  same submission: the run could not carry on with new particles;
- an existing run of the same name with other settings, when the MRA runs alone; an
  existing run with the same settings is carried on, as `mra_port_run.sbatch` always
  carries a run on.

**An MRA job reads, it does not write, the series.** The check of the queue counts
it as busy on its series for anything that would run steps on them, since a new
extraction would change the particles under it. It does not count it against
another MRA of the same series under another name, so that two designs can run side
by side; one of the same name is refused, as the run's lock would refuse it.

## Again on a class

After a run, a class may look worth more: "class 2 looks good; run only its
particles again, perhaps with other settings". Where its particles lie, and at
which poses, `tomobear visualize-classes --run <project>/mra/<name> --class 2` shows
in ChimeraX and 3dmod, beside other classes if more are named. A run again is a
config copy whose `[mra]`
names the run and its classes, and anything else to change, submitted with
`--from-stage mra`:

```toml
[mra]
from_run = "bin8-ssn"
from_classes = [2]
global_rounds = 0          # for instance: only cones, from the poses it found
```

The particles are those the run's iteration (its last unless `from_iteration`
names another) put in the classes, read from the registry as the run read them,
decoys among them as it read them; each starts at the pose that iteration gave it
in its class, or at its pick with `start_poses = "picked"`. Classes are already
selections in a run's records ([run_records.md](run_records.md)), so the new run's
setup names the iteration's record as its input, as a consensus half names its
split ([halves_from_runs.md](halves_from_runs.md)); the run, its iteration, the
classes and where the poses come from are among its variables
(`mra_setup.plan_from_classes`). Every other setting is the copy's `[mra]` over the
defaults, as for any run: the label, the series and the decoys are the earlier
run's, and refused if the lane's differ.

The dry run names the run, the iteration and the particles in each of its classes,
and refuses an iteration that has not finished, a class with no particle, a lane of
other particles, and classes whose particles were extracted again since the run
read them. A class smaller than two subsets of 300 particles needs
`subset_particles` or other seeds; the setup says so.

## The job

`submit_lanes.py` submits the stage as `scripts/mra_port_run.sbatch` with `CONFIG`,
`SOURCE` (the lane's project), `SERIES`, `NAME` and `CONFIG_SHA256`, and passes none
of the MRA variables a shell may hold (`SEEDS`, `EXPORT`, `PROJECT`, ...): the
dry run lists any it leaves out. The job reads `[mra]` through
`tomobear.mra_lane`, the function the dry run uses, and refuses a lane file
that changed since the submission, so that what runs is what was shown. The run is
`<project>/mra/<name>`, made by `mra_setup.plan_from_registry` as before, with the
lane's prepared template drawn in its report.

**Provenance.** The setup's variables, and so the run's fingerprint, are the numbers
in Å: a run requested by a lane and one requested by hand with the same numbers are
the same plan. How the numbers were asked for goes beside them in `plan.json`
(`setup.request`): the lane file and its sha256, `[mra]` as written, and every value
with its source (the lane, or the rule it was derived by). The journal holds the
lane's text, the submission's options and who submitted it, as for every stage.

**Where it stands.** `python3 scripts/show_mra.py <config>` (or `<project>/mra/<name>`,
or `<project>` for every run there, a line each) reads the run's records and asks Slurm
about the job the run's lock names, and writes nothing. It gives each round (its
iterations, search and passes over the angles), each iteration (done, running, left out
by early stop or to come; its time or estimate; class sizes, changed class, median CC,
how far the poses moved, the even/odd FSC when measured), checks per round (a class
dropped, a round early stop ended, a failed attempt, classes still changing at the run's
end, a time limit the run will not fit in) and about how long is left: of the iteration
a job is on, or will go on with, from its start after a stopped job, and of the whole
MRA, which counts every iteration to come and says so when early stop is on. The
estimate is the run's own search rate per orientation, card, particle and class, times
what each iteration still to come searches: on max one rate held across both global rounds of
g2full (177.9 and 268.4 min of search for 21,561 and 32,583 orientations a search). Its
header says the rest.

**For the database and a GUI.** `tomobear.mra_lane.MraSettings` is the step's
parameter schema in pydantic, as [database_design.md](database_design.md) asks of
every step: typed, with defaults and limits, content parameters apart from where
the job runs (the stage). A form can be drawn from it, and `create_run` can take it
when the controller exists; the TOML is its file form.

## The assistant

When a lane is filled in up to picking, the `lane-config` skill asks: "MRA right
after picking, or look at the picks first?" Either way it writes the MRA stage, from
the site's GPU stage, and `[mra]` only for what the person changes. "Right after"
submits the whole lane; "first look" submits with `--until-stage`, and the MRA later
with `--from-stage mra`, each after its own dry run and yes. Among the questions it
also offers `expected_particles_per_tomogram`, with twice pytom's recommendation as
the default. When the person says a class looks good and wants its particles run
again, it writes a config copy with `from_run`, `from_classes` and the changes they
ask for, and submits it with `--from-stage mra` in the same way.

## Not in this step

Consensus halves from a lane's run, a score cut of a run as the particles of the
next (classes are in), decoy picking as a lane step, and the database itself.

## Decided on 2026-11-09

1. The MRA is set in the lane's TOML, not submitted as a recipe: a typed schema the
   database and a GUI can take, one file form the person and the assistant already
   write, and a recipe's placement, queue check and outputs fit the MRA badly.
2. A stage that runs `mra` turns it on; `[mra]` holds only changes to the defaults.
   New lanes get the stage from `example.toml` and from the assistant; the lane files
   there are unchanged.
3. The defaults above (Anna).
4. The particles: twice the expected number per tomogram, or twice pytom's
   recommendation (Anna).
5. The assistant asks whether to run the MRA right after picking or after the picks
   are looked at (Anna).
6. `antialias` is off by default. With the low-pass relative to Nyquist the global
   rounds shrink the box about 1.5-1.8 times at any binning, as `mra_pad_ssn_g2atan`
   did at bin8 and agreed with Dynamo. The bin4 halves whose global round failed
   (2026-11-07) started at bin8's 53.76 Å, shrinking 102 px to 30.
7. When the MRA runs is an option of the submission (`--until-stage`), not a key of
   the lane.
8. A run on some classes of an earlier run, with any settings, is an MRA like any
   other: `[mra] from_run` and `from_classes` in a config copy (Anna, 2026-11-10).

## Status

2026-11-10: built and tested locally, not yet run on a cluster.
