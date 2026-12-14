# AreTomo fine-alignment backend (AreTomo2, AreTomo3)

## Why it exists

Lamellae carry no gold, so the pipeline aligned them by IMOD patch tracking. On
the first EER lamella series it met, EMPIAR-11830
`01082023_BrnoKrios_Arctis_WebUI_Position_1`, patch tracking did not hold:
fine alignment ended with a mean residual of 18.5 nm (job 3901834, 7 November
2026), and 17.7 nm when the same route was repeated off the cluster, against a
1.5 nm QC limit. Leaving out the views the authors left out did not change that
(16.4 nm). The patches wander one by one, worst on stacked membranes. The mdoc
tilt angles fit as well as any tiltalign solves.

The authors aligned the same series with AreTomo and reconstructed it with IMOD.
Their deposited `AreTomo/` folder holds one global `.xf`, the `.tlt` with the
+8 deg tilt offset AreTomo measured, and the `newst.com` and `tilt.com` that
used them (bin 8, thickness 2048 unbinned pixels, no X-axis tilt, no shift).
This backend is that route.

## What it does

`fine-align-tilt-series --backend aretomo` replaces the two fiducial steps and
tiltalign. `align-tilt-series` still runs first: it decides which views are
left out, and gives the starting tilt axis. Then the backend:

1. writes the included views, at full resolution and sorted by tilt, into one
   MRC, with their nominal angles in an angle file;
2. runs AreTomo2 with `-VolZ 0` (align only), `-TiltAxis <axis> 1` (refine
   within 6 deg), `-AlignZ`, `-TiltCor`, `-DarkTol` and `-Gpu`;
3. reads its `.aln`: per view the tilt axis, the shift and the tilt angle, and
   the views it dropped as dark, which are then left out of every later step
   too;
4. turns each view into the IMOD transform AreTomo2 itself writes for RELION 4,
   A = R(-ROT) with the shift A (-TX, -TY), at the `.aln`'s precision;
5. registers a fine alignment with the same id, folder and canonical files as
   tiltalign's, so that `build-final-aligned-stack`, the CTF steps and
   `reconstruct-tomogram` run unchanged.

AreTomo2 solves no X-axis tilt and no thickness. Reconstruction takes X-axis
tilt 0 and no Z shift, as the authors' `tilt.com` did, and needs the thickness
from the lane: `[reconstruct] thickness` is required, and the runner refuses a
lane without it.

## QC

There are no fiducials, so there is no residual in tiltalign's sense. AreTomo2's
projection matching measures each view against a reprojection of the others
and prints the shift it gives each view; the reference view, the one nearest
0 deg after the tilt offset, is never printed. It works in rounds
(`CProcessThread::mAlign`): with a tilt axis given and refined, three rounds,
and a common-line search of the axis before the second and third (within 6 and
then 3 deg). Within a round (`mProjAlign`) it makes passes until the largest
shift is under 2 px, which ends the round with that pass kept, or until a pass
moves a view further than the last kept one, which is undone, though its table
is printed; at most 10 passes. On Position_1 (10 November 2026) that was 6
passes in 3 rounds of 2, the axis 86.73, then 83.70, then 83.21 deg, and the
first pass of round 2 large again after the axis moved. The QC
(`AretomoAlignmentQc`, qc_type `fine_alignment`) reports the last pass:

- `last_pass_correction_mean_nm` against the fine-alignment thresholds
  (warning 0.8 nm, failure 1.5 nm);
- `converged`: whether AreTomo2's own 2 px rule was met; a warning if not;
- the tilt axis it solved, the tilt offset it applied, the views it found dark,
  and its rotation scores.

The last pass is what AreTomo2 still wanted to move, not a residual after
moving. It is the closest number its output gives. Its relation to tiltalign's
residual has not been measured.

The tilt offset is the best of 31 whole degrees from -15 to +15
(`CTiltOffsetMain::mSearch`), with no finer step: Position_1's +12.00 is good
to half a degree, and an offset beyond 15 deg cannot be found.

`tomobear report` draws the same numbers on the tilt-alignment page, read back
from the AreTomo2 log kept beside the alignment: the last pass's shift on each
tilt (paired with the aligned views by tilt, either as printed or moved by the
measured offset, else not drawn), the mean and largest shift of every pass on
a log scale against the 2 px stop, with the rounds shaded and named by the
axis each started from and an undone pass drawn hollow, and the QC's numbers.
The aligned-tilts page names the tilt with the largest last-pass shift, and
the summary table puts the last pass's mean in the residual column, marked
with an asterisk. Before 2026-11-10 the page said only that tiltalign's files
could not be read.

### Comparing alignments on the beads

Where the series has gold beads that beadtrack followed (a lane with
`[fiducials]` run through `fine-align-tilt-series`), `scripts/bead_residual.py`
measures every fine alignment of the series on them, the same way for all: the
tracked positions are taken back to the tilt stack, each alignment's transforms
bring them into its aligned frame, and the residual is what remains after the
best rigid 3D position of each bead is fitted under that alignment's tilt axis
and angles. A tilt-angle offset common to all views changes nothing in it, a
turned axis or a shifted view does. The bead alignment was fitted to these
beads, so its residual is a floor; tiltalign's leave-out error is the number to
set beside the others. The script first checks itself: on the model tiltalign
was given, its residual for the bead alignment must come within 10% of the mean
tiltalign reported (exit status 1 otherwise).

Each alignment is then also turned by the one angle, the same on every view,
that fits the beads best: a turn of the aligned frame about its centre, which is
what another tilt axis angle would do. The turn is solved exactly, not searched
(the residual is linear in the cosine and sine of the turn, so its sum of
squares is least on an eigenvector of a 2×2 matrix). The report gives the
rotation of each alignment's transforms (mean over the views; for AreTomo it is
minus the `.aln` ROT), the beads' choice and the residual left after the turn,
overall. When an alignment's residual falls to about tiltalign's leave-out
error after the turn, the tilt axis angle was what set it apart.

The axis is then also moved across the aligned frame, every view by the same
distance along x, with the turn, both solved exactly (the move by least squares
for any turn, the turn from what is left once the move is taken out). A tilt
axis that does not pass through the frame's centre is an error no bead's
position takes up: after each bead's fit it leaves the most at the highest
tilts, about half that at 0 deg and nothing near 24 deg (views to 42 deg). A
move along y changes nothing. The report gives the turn, the move in nm and
the residual left, overall and view by view.

```bash
python scripts/bead_residual.py --project outputs/ryr1-tutorial --series 161
```

On the five RyR1 series aligned by beads at MDC it gave back tiltalign's mean
residual within 1% (0.305 against 0.304 nm on 161, every point matched,
correlation 0.99 point by point); with the coarse shifts left out it gave 29 nm,
and turning 161's axis by 0.3 deg raised it from 0.305 to 0.354 nm (10 December
2026, on a Mac, from the series' files). The turn found the axis turned by +0.3,
+1.0 and −2.0 deg there to the thousandth of a degree and gave back 0.305 nm each
time; the bead alignment's own turn was 0.000 deg, its rotation −84.06 deg. Every
view moved by +40 or −60 px along x (0.591 and 0.819 nm), or turned 0.7 deg and
moved 40 px (0.763 nm), was found to the thousandth and gave back 0.305 nm; the
bead alignment's own move was −0.001 px (11 December 2026).

On max, on 161 in `outputs/ryr1-tutorial` (11 December 2026; 29 views, 49
beads, 1373 points), the bead alignment left 0.327 nm (tiltalign reported 0.329,
leave-out error 0.424), AreTomo2 1.1.3 0.504 nm and AreTomo3 2.3.0 0.776 nm, the
opposite order from the two programs' own last projection-matching passes (0.013
and 0.008 nm). View by view the three are close near ±20 deg (0.24 to 0.35 nm);
AreTomo3 is furthest off at 0 deg (0.97 nm) and at the ends (1.69 nm at −42 deg,
1.51 at +42), AreTomo2 at the same views by less (0.62, 0.91, 1.00). One series
and one run of each.

The tilt axis angle is not what sets them apart: the best turn was +0.01 deg for
the bead alignment, −0.22 for AreTomo3 and −0.04 for AreTomo2, the beads' choice
of rotation −84.04, −84.02 and −84.11 deg, and AreTomo3's rms fell only from
0.950 to 0.936 nm (its mean rose from 0.776 to 0.781: the turn makes the squares
least, not the mean), the views as before. What each AreTomo leaves above the
bead alignment, view by view (taken in quadrature), follows the shape of an axis
off the centre: correlation 0.97 for AreTomo3 at about 8.7 nm, 0.85 for AreTomo2
at about 4.5 nm, read from the printed means.

Measured (max, the same day): the axis moved across the aligned frame is what
sets them apart. The best turn and move were +0.01 deg and −0.02 nm for the
bead alignment, −0.33 deg and +8.92 nm for AreTomo3 and −0.09 deg and +3.37 nm
for AreTomo2, which then leave 0.425 and 0.439 nm (rms 0.505 and 0.523): about
tiltalign's leave-out error, 0.424. View by view the humps at 0 deg and at the
ends go (AreTomo3 at 0 deg 0.97 → 0.51 nm, at −42 deg 1.69 → 0.80); what is
left is within about 0.1 nm of the bead alignment on most views, more at the
ends. So on 161 AreTomo3's view-to-view alignment is as good as the beads', and
its tilt axis runs 8.9 nm off where the beads put it; AreTomo2's 3.4 nm.

It is AreTomo's own, as far as its source shows: our transform is the one its
RELION writer computes (CSaveXF::mSaveForRelion, A = R(−ROT) and the shift
A (−TX, −TY), read again in AreTomo3 2.3.3), and a conversion error in the
views' shifts would not go with one move common to all views. In AreTomo3 2.3.3
projection matching starts from the view nearest 0 deg, whose shift it does not
measure, and adds the others outward (CProjAlignMain::mDoAll); it fits the
rotation centre in z (FitRotCenterZ, RemoveOffsetZ) but FitRotCenterX is never
called, and that fits the cos t part, which moves the specimen, not the axis.
Nothing in it solves where the axis runs across the frame. Why AreTomo2's is
smaller is not known. Without beads nothing in the pipeline measures it: one
series, the RyR1 K3 data at bin 8, 11 December 2026.

## Lane config

```toml
[align]
binning = 8
min_std_ratio = 0.2
tilt_axis_angle = 84.1
# Optional: views to leave out of every step, by nominal angle (within 0.5 deg).
exclude_tilt_angles = [-75, -72, -69, -66, -12, -9, 6]

# No [fiducials] section.

[fine_align]
backend = "aretomo"
# aretomo_align_z_nm = 200    # default: AreTomo2's 600 px; AreTomo3 measures it
# aretomo_tilt_cor = true     # default: measure the tilt offset and apply it
#                             # (AreTomo2 only; off with AreTomo3, true refused)
# aretomo_dark_tol = 0.7      # both programs' default
# aretomo_gpu = 0

[reconstruct]
thickness = 250               # required with either

[executables]
aretomo = "$ARETOMO"          # AreTomo2 or AreTomo3; else AreTomo2 on PATH
```

The stage that runs `fine-align-tilt-series` needs a GPU (`--partition=gpu`,
`--gres=gpu:...`); `submit_lanes.py` refuses the lane otherwise.

## AreTomo3

Since 10 December 2026 the same backend drives AreTomo3 when the executable is
AreTomo3. Its `--version` gives no name ("version 2.3.3, built on Sept. 11,
2026"), so the program is named by `--help`, whose first line is
`Usage: AreTomo3 Tags`; the registry records `AreTomo3 2.3.3`. AreTomo3 is a
pipeline from movies to tomograms (MotionCor3, AreTomo2's alignment, its own
CTF fit, reconstruction). Here it only aligns one stack, as AreTomo2 does, and
the pipeline's own steps do the rest. What it does was read from its source
(czimaginginstitute/AreTomo3 main, 2.3.3, checked against 2.2.2), not run:

- `-InPrefix <stack>.mrc -Serial 0 -Cmd 1`: one stack, from the alignment on.
  An MRC input skips motion correction (`CProcessThread::mProcessTsPackage`).
  The tilt angles are read from `<stem>.rawtlt` beside the stack, the pixel
  size from the stack's header. The `.aln` goes to `-OutDir`, which the
  backend makes, since AreTomo3 does not;
- no `-kV`, so no CTF: kV defaults to 0, and the CTF fit runs only with kV and
  Cs set (`CFindCtfMain::bCheckInput`). Without it AreTomo3 never turns the
  tilt axis by 180 deg for a defocus handedness of -1 (`mFindCtf`), and
  measures no tilt offset: that comes only from the CTF fit (`mCorrAngOffset`),
  and the correlation search AreTomo2 used is no longer called. So
  `-TiltCor 0`, the nominal angles stay, and `aretomo_tilt_cor = true` is
  refused;
- `-TiltAxis <axis> 1` refines the axis within ±5 deg during coarse
  alignment, then within ±30 and ±15 deg between pairs of projection-matching
  passes (`mCoarseAlign`, `mRefineAlign`), far wider than AreTomo2's 6 and 3 deg;
- left without `aretomo_align_z_nm`, it measures the specimen's thickness
  and aligns a slab that thick, at least 200 px (`mCalcThickness`). The
  `.aln`'s `# Thickness` is kept in the QC as `measured_thickness_px`, and
  `align_z_px` is the slab it used. The lane still needs
  `[reconstruct] thickness`;
- its `.aln` table is AreTomo2's, but sections are counted from 1
  (`CAlignParam::Create`; `CSaveXF::mSaveForRelion` subtracts 1). The
  backend checks that every view given is named once, counted from 1;
- projection matching runs in pairs of passes. The second pass of a pair is
  undone when its largest shift is larger than the first's (`mProjAlign`).
  There are three pairs with an axis search between them, then three more
  after it measures the thickness again. There is no 2 px rule, so the QC's
  `converged` is None and only the thresholds on the last pass judge it. The
  report shades each pair as a round and draws no stop line;
- it reconstructs whatever it is told. With `-VolZ 0 -AtBin 8 -Wbp 1` that is
  a 100-slice volume at bin 8, thrown away with the rest of its folder;
- its file names live in 256-byte buffers. The backend refuses a project
  whose paths would not fit, rather than let AreTomo3 cut them short.

For both programs the QC warns when the solved tilt axis lies more than
90 deg from the coarse alignment's. A turned axis mirrors the tomogram, and
every chiral structure in it.

## What was read, not run

AreTomo2's behaviour here comes from its source (czimaginginstitute/AreTomo2,
main, 1.1.3), and has not run in the pipeline yet:

- the `.aln` format and its section numbering (`MrcUtil/CSaveAlnFile.cpp`,
  `CLoadMain.cpp`): views by their section in the stack it read, sorted by tilt;
- the `.aln` goes next to the output, named after the input with `.mrc`
  replaced by `.aln` (`CSaveAlnFile::DoIt`);
- `-VolZ` is 1200 in the code although the help says 0;
- the RELION `.xf` (`ImodUtil/CSaveXF.cpp`, `mSaveForRelion`). The rotation
  part is checked against the authors' deposited `.xf` (axis -84.6 deg on
  their Y-mirrored stack). The shift part is unchecked;
- the projection-matching table and the 2 px rule (`ProjAlign/
  CProjAlignMain.cpp`, `CProcessThread.cpp`);
- `--version` prints `AreTomo2 version 1.1.3`. AreTomo3, read separately
  above, is driven since 10 December 2026; until then it was refused, on the
  belief that it read only movies and mdocs by prefix.

Expected on Position_1, from the authors' files: a tilt axis near +84.6 deg (our
stack is not Y-mirrored), a tilt offset near 8 deg in magnitude, and a
lamella that lies flat in the reconstruction.
