# Symmetry expansion

## Purpose

Asked for by Misha on 2 December 2026 for RyR1, a C4 tetramer: each particle is read
four times, each copy turned by 0, 90, 180 and 270 deg about the reference's fourfold
axis. RyR1 has been refined without symmetry so far (the PI's decision of
28 October 2026), and in C1 the particles' quadrant is fixed in no view
(project notes, 2026-10-28). Expansion makes that explicit: every particle stands in
all four quadrants. A local refinement in C1, or a classification with a mask on one
subunit, can then treat the four subunits of one channel apart.

## What it does

`[mra] symmetry_expansion = N` in a lane, `--symmetry-expansion N` by hand, or
`SYMMETRY_EXPANSION=N` in `scripts/mra_port_run.sbatch` reads every particle of a
registry or of a split N times (`RegistryParticles.expanded`,
`cryoet_pipeline.symmetry_expansion`):

- **Tags.** Copy k of tag t is tag t + k * stride, the stride being the power of ten
  above every tag (10,000 for up to 9,999 particles). Copy 0 keeps the particle's tag;
  `tag % stride` names the particle, `tag // stride` the copy. The stride is even, so
  an odd/even split by tag keeps a particle's copies together.
- **Voxels.** Every copy reads its particle's stack and index, and keeps its wedge,
  series number and pick. Reports and galleries find the voxels by stack and index,
  as before.
- **Poses.** In Dynamo's convention (M = euler_matrix(tdrot, tilt, narot), centre
  N / 2), copy k is at M_k = S_k M, with S_k the turn by k * 360 / N about the
  reference's z axis. That turn is narot + k * 360 / N; tdrot would turn the
  particle about the tomogram's z instead. With the axis through the box centre +
  (ox, oy, 0), each copy's shift also gets M^T (I - S_k^T) (ox, oy, 0).
- **The start.** A `map` seed, such as a split's `start_reference.mrc`, is averaged
  over the same N turns (`symmetrized`). That is what the copies average to at their
  starting poses.
- **The record.** The setup's variables hold
  `symmetry_expansion: {order, axis_offset_px}`. They hold it only when it is given,
  so runs made before keep their fingerprints. An expanded half and a plain half of
  one split are two different runs.

## What it is not

The copies are not new data. Averaged at their starting poses they give the
N-fold symmetrised map, exactly (the identity tests/test_symmetry_expansion.py
checks). Any asymmetry comes back only where a refinement moves copies apart, or
where a classification sorts them. Four times the rows is not four times the
information. An FSC of expanded halves is the FSC of a symmetrised map and should
not be compared with C1 halves as if it were the same measurement. The copies of a
particle stay in its half, because a split is expanded half by half.

## Refused

- **Global rounds.** A 360 deg search would carry each copy onto one of the
  equivalent poses of a symmetric reference, so copies would collapse onto each
  other.
- **Cones that reach a neighbour's turn.** A round whose in-plane reach (half its
  cone range plus one step for the refinement) is at least 180 / N deg is refused
  (45 deg for C4). Fewer `CONE_STEPS` fixes it.
- **Export folders.** Only registry particles and splits are expanded.
- **In a lane, without `global_rounds = 0`.** The rule gives a lane two global
  rounds, so the key has to be said; the dry run refuses cones that reach a
  neighbour's turn. In a lane it comes from `[mra]` alone: `--config` refuses
  `--symmetry-expansion`, and `submit_lanes.py` keeps `SYMMETRY_EXPANSION` and
  `SYMMETRY_AXIS_OFFSET` out of a lane's MRA job.
- **A run on the classes of an expanded run** (`class_selection`). The registry does
  not hold the copies' tags.
- **`consensus_halves.py maps` on two halves expanded differently.**

## In a lane: one class, locally

The course's way, through the assistant (added 2 December 2026). A copy of the lane
whose `[mra]` refines one class of a finished run locally:

```toml
[mra]
from_run = "bin8-ssn-g17"
from_classes = [2]
seeds = ["map"]
reference = "outputs/ryr1-tutorial/mra/bin8-ssn-g17/ite_0005/average_2.mrc"
global_rounds = 0
symmetry_expansion = 4
```

Without `symmetry_expansion` it is the plain local run, which is the control. Its
default name is `bin8-ssn-g17-c2-m`, and with the key `bin8-ssn-g17-c2-m-x4`. A
run with a mask without the membrane (`mask_file`, made by
`scripts/make_mra_mask.py`) needs a name of its own. The dry run shows the copies'
number, and the map seed averaged over the turns.

## On max: RyR1 bin4

1. **Where the axis is.** Run `scripts/rotational_symmetry.py --order 4` on the split's
   start, with a sphere mask about the centre. It prints the fitted axis
   "through centre + (ox, oy)" and its tilt. The bin8 start was fourfold with the axis
   at about (−0.45, −0.45) px from Dynamo's centre, where the export centres particles
   (2026-10-20). A tilt of a degree or more means the start is not aligned to its
   axis; expansion does not take a tilted axis.
2. **Both halves, expanded.** Run with `SPLIT=outputs/ryr1/mra/ryr1-consensus-bin4`,
   `HALF=1` (then 2), `NAME=…-c4x`, `SYMMETRY_EXPANSION=4` and
   `SYMMETRY_AXIS_OFFSET="ox oy"` from step 1, plus the halves' schedule without
   `GLOBAL_ROUNDS`. Four times the particles means about four times the time per
   iteration.
3. **Did the copies keep their turns?** Run `scripts/symmetry_copies.py <run>`. For each
   iteration it counts the copies whose pose, turned back by their own turn, lies
   nearest copy 0's, and those that went over to another copy's turn. Near singular
   directions, Dynamo's in-plane seed formula can propose turns far outside the cone
   (`dynamo_search.angle_list`), so a few jumps are possible even with a narrow cone.
4. **The FSC.** Run `scripts/consensus_halves.py maps` on the two expanded halves, as
   for any halves.

## Status

**Built on 2 December 2026, not run on max.**

tests/test_symmetry_expansion.py checks the expansion against fourfold turns made by
moving voxels (`np.rot90` and a roll), not by the module's own resampling:

- **The symmetrised map** equals the array-turned average to 1e-5.
- **Twelve particles of an asymmetric phantom**, expanded, average to the fourfold
  average of their plain average: correlation 0.9999999999. Two controls show the
  test can fail:
  - the copies turned by tdrot instead give 0.81;
  - the plain average itself gives 0.64.
- **A phantom fourfold about an axis off the centre**, at (1, −2) and (−1, 0) px.
  Its copies average back to it only with the offset given:

  | Copies made with | (1, −2) px | (−1, 0) px |
  |---|---|---|
  | the offset | 0.9998 | 0.9998 |
  | no offset | 0.59 | 0.84 |
  | the offset's sign flipped | 0.61 | 0.61 |

tests/test_halves_from_runs.py refines an expanded half of a split, both from Python
and through `mra_port_run.py`. It checks the tags, poses, voxels, start and record,
and the refusals above.

In lanes, tests/test_mra_lane.py checks the keys, the names, the refusals and the
reach check. tests/test_mra_class_runs.py runs an expanded local class run of a
lane through `mra_port_run.py --config`.
