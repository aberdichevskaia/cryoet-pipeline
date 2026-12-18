# Results in a browser: from PDF reports to pages

Drafted 2026-11-26 from a discussion with Anna on 2026-11-25 and 2026-11-26. A
prototype of step 1, with Mol\* for the template, the classification runs and
their FSC, was built the same day (Status, at the end).
What was agreed and what is only proposed are listed apart, at
the end, with the open questions.

## From a Mac: one command

    ./scripts/open_dashboard --ssh <host> --repo <clone on the cluster> --lane configs/lanes/<lane>.toml

`<host>` is what `ssh <host>` reaches on this Mac (a Host of `~/.ssh/config` or a
name), `<clone>` the repository on the cluster, the lane a path inside it. The
command signs in once (one ssh connection shared by every step), asks the clone's
`scripts/dashboard_server.py` for this lane's server, which submits
`scripts/serve_results.sbatch` (2 CPUs, 16 GB, 12 h, no GPU) when none runs, opens
a tunnel from 127.0.0.1 on the Mac to the node through the login node, checks that
the page answers through it, prints the link and opens the browser. Anything a
site needs is passed on: `--sbatch-arg=--partition=cpu_p --sbatch-arg=--qos=cpu_normal`
in Munich.

- The settings are remembered per host in `~/.config/tomobear/open_dashboard.json`,
  so the next time `./scripts/open_dashboard --ssh <host>` is enough, and with one
  host, `./scripts/open_dashboard`.
- `--no-open` prints the link only. `--port N` asks for a port on the Mac; a taken
  one is replaced by a free one, said so.
- Ctrl-C closes the tunnel; the server job keeps running, and the same command
  opens it again, with a new tunnel and the same token. A dropped tunnel is
  reopened on the same port while the command runs; the open page says it lost the
  server and carries on when it is back. When the tunnel will not open again, the
  command asks the login node about the server's job, and once Slurm says it ended
  (its time limit, `--stop`, a failure) it stops and says how, with its log; the
  same command then starts a new server.
- `--stop` cancels this lane's server job and nothing else; `--list` shows the
  servers recorded in the clone. Pipeline jobs are never touched.
- When it stops, it says why: the sign-in (exit 255 and ssh's own words), the
  server job (its Slurm state and the last lines of its log), the tunnel, or the
  page (another program on the port, a server restarted with another token).

What it leaves where: a record per server in `<clone>/outputs/.dashboard/` (0600,
the token in it; the folder 0700), the job's log as
`<clone>/slurm-tomobear-dashboard-<job>.log`, the images the server cuts in its
cache; on the Mac, the node's host keys in `~/.cache/tomobear/known_hosts` and the
shared connection's socket in `~/.cache/tomobear/ssh` or, where that path is too
long for a socket, `/tmp/tomobear-<uid>`. Nothing in the home on the cluster and
nothing in the project: a lane that has not run yet gets no project folder.

**Asking the assistant from the page.** "Ask the assistant" opens a chat with the
terminal assistant, in Claude Code or in Codex, each under your own account on the
cluster: sign in once in a terminal there (`claude auth login` with a Claude plan;
`scripts/assistant --codex --login` with ChatGPT), and the chat spends that
subscription, never an API key (the server removes `ANTHROPIC_API_KEY`,
`ANTHROPIC_AUTH_TOKEN`, `OPENAI_API_KEY` and `CODEX_API_KEY` from the clients'
environment, and stops Claude Code if it would use a key all the same). Each
question goes with a note of what the page shows (the lane, the series or run, the
figures on screen), so the answer can name the figure and the file behind it. Both
run with `scripts/assistant`'s setup, its rules, skills and guard, and only read:
what would need a yes in a terminal is refused, and the chat says so. A chat
continues the same Claude Code session or Codex thread; Stop ends the answer;
earlier chats are in the list and kept as `<clone>/outputs/.dashboard/chats/`
(0600 files, 0700 folders). `--no-chat` on `scripts/serve_results.py` leaves it out.

## Purpose

The reports are PDFs: `tomobear report` for a series, the classification report for
an MRA, `scripts/show_tilts.py` for raw tilts. They show fixed pictures chosen in
advance: a tomogram at three depths, picks in score bands, an MRA's classes as
runs of z sections. What a PDF cannot do is let the reader page through a
tomogram, move a score threshold and watch which picks stay, or turn a map.

The aim is pages that show what the reports show, interactively. In the long run
they grow into the GUI for lanes, which is an existing goal; the way there is a
series of steps, each useful on its own.

Work happens on the cluster, the only place with NVIDIA GPUs, and the results
live there. So the pages are read from the cluster, not from copies downloaded
after each run.

## What exists

**What the PDF draws, and with what.** `reports/collect.py` reads the registry
into one `SeriesReport` per series (artifacts, QC records, picks, CTF, alignment,
template). `reports/imaging.py` makes the pictures: `slab_mean` over slabs
`SLAB_ANGSTROM` (100 Å) thick, `display_range`, `block_mean` down to
`MAX_DRAWN_PX` (512), `sphere_sections`, `central_views`, `crop_centered`. The
sections use them: `sections/tomogram.py` shows the tomogram at three depths and
from two sides, `sections/picking.py` the picks by score band,
`sections/gallery.py` picks turned into the template's frame by their angles,
each the mean of a slab about 10 nm thick. `reports/classification.py` draws an
MRA from `ClassificationRun`, which `reports/classification_reader.py` fills from
a Dynamo project or from run records.

**Slab stacks already exist for one volume.** `score_preview.py` keeps pytom's
score map as maxima over slabs one particle diameter thick: megabytes in place of
a gigabyte per series at bin8, read one slab at a time through a memory map. The
tomogram pages here would do the same with means.

**Viewers outside the pipeline.** `picks_visualization.py` writes one folder for
ChimeraX with ArtiaX (the whole set, each pick drawn as the template at its
orientation) and for 3dmod (one slice, to see whether a pick sits on density). Its
docstring records two silent coordinate disagreements: ArtiaX's two `.star`
readers, and IMOD models adding half a voxel in X and Y but not in Z.

**The state of a lane, as data.** `scripts/show_project.py --json` gives, for
every series of a lane, each step's last run and QC verdict, the warnings and the
lane's Slurm jobs, from `step_timings.jsonl`, the registry and the Slurm logs, with
sacct and squeue where they can run. `scripts/show_failure.py --json` gives the
lines that matter from the logs of failed steps. Both are read-only, and both are
what the terminal assistant reads. `show_project.py` calls itself a stand-in until
the run entity of [roadmap.md](roadmap.md) section 7 records all of this.

**How a project is changed.** `submit_lanes.py` and `submit_recipe.py` show a dry
run, submit on a yes, take a `--reason`, and append to the project's
`journal.jsonl` ([agent_architecture.md](agent_architecture.md), "The journal").
The registry is written under `fcntl.lockf` (`artifacts.py`).

## The ladder

1. **Results of one series.** Tomogram slabs, picks over them with a score
   threshold, the template and the averages in 3D. Read-only.
2. **Pages that follow a running lane.** The result pages update as artifacts
   appear, and a lane page shows `show_project` and `show_failure`. Read-only.
3. **Actions.** Rerun a step, change a threshold, submit a lane. This is where the
   GUI begins.

Steps 1 and 2 only read, so the large jump is step 3, not monitoring. Nothing in a
later step requires redoing an earlier one, provided one decision is taken now:
**the page draws itself from data** (JSON and images) produced by Python, and is
never HTML with values written into it. Then step 2 is the same data, fetched
again, plus one more page over JSON that already exists.

## Where the pages live

**A server on the cluster is the main way.** It runs in the pipeline's
environment, in a slogin job or a small sbatch job of its own when it should
outlive a session (a running lane takes hours), and prints the line to open it
from a laptop (`ssh -L` with the node and the port). With a server, the page
fetches its data, nothing is copied, and following a lane costs nothing extra.

- **Access.** A port open on a compute node can be reached by every user of the
  cluster, and the data are unpublished. Either a token in the URL, as Jupyter
  does, or listening on 127.0.0.1 only and tunnelling to the node itself through
  the login node (`ssh -J`), where the site lets a user ssh to a node running
  their job.
- **Perhaps no tunnel.** Where a site runs JupyterHub or Open OnDemand, the server
  could be reached through their proxy, behind their sign-in. Whether max or
  cryoem.se has either is not known (open question 1). VS Code Remote-SSH forwards
  ports by itself, for whoever uses it.
- **In steps 1 and 2 the server writes nothing in the project** but its own cache
  of images, and never takes the registry lock.

**A static export is the copy.** The same pages and data in one folder that opens
from disk: for the PI, for the archive, for a site where no tunnel can be had. A
page opened from disk (`file://`) may load `<img>` and `<script src>`, but the
browser refuses `fetch()`; so the export writes its data as `.js` files that set a
variable, and the images as files. The PDF stays as it is for now (open question
7).

## Libraries, and a node without internet

Every node used so far has had internet, but a fallback is needed. The proposal
is to have no CDN path at all: the installation fetches each library once, at a
pinned version with its sha256 (as the reference library checks its sources
against `configs/library.toml`, [library.md](library.md)), and
the server serves its own copies. The laptop then needs no internet, there is one
code path rather than a primary and a fallback, and the version in use is the one
tested. Where the node has no internet at installation, the install checklist
gets one item: copy the folder of libraries. The static export copies them into
itself.

Candidates; Mol\* was chosen and is in the prototype (Status):

- **Mol\*** for maps. It reads MRC/CCP4/MAP directly and shows isosurfaces, slices
  and volume rendering; EMDB's entry pages use it. One JS bundle of a few MB, no
  build step. Fit for templates, masks, averages and classes (a 60³ box in
  float32 is under 1 MB); not for whole tomograms, which at bin8 in float32 are
  hundreds of MB. Its API loads from a URL; loading from bytes, which the static
  export needs, is to be checked in the prototype.
- **NGL**, lighter, also reads MRC.
- **A chart library** for residuals, defocus, class sizes, FSC, score histograms
  (open question 2).
- **Neuroglancer**, later and only if bin8 slabs fall short: full-resolution
  browsing of bin4 with picks as annotations; the CZII data portal is built on it.
  It reads OME-Zarr over HTTP, and zarr is already a dependency here.

## Step 1: what the pages show

**One component does most of it: a stack of images, a slider, points on top.** It
serves the tomogram slabs, the score map's slabs, the raw tilts (as
`show_tilts.py` reads them), the CTF power spectra per tilt, and an MRA's classes
over the iterations.

- **Tomogram.** A stack of slab means through the whole depth, drawn by
  `reports/imaging.py` as the PDF draws its three, so a slab on the page and the
  same slab in the PDF are one picture. Slab thickness about a particle radius
  when the lane has a particle, `SLAB_ANGSTROM` otherwise, with the step equal to
  the thickness so that every particle lies whole in at least one slab (open
  question 4). Side views (XZ, YZ) as well: they show the lamella and the depth of
  the picks, an interactive form of the z-spread check. Brightness and contrast
  can be moved in the browser on top of the stored range; a caption says what was
  done (filter, slab, range) so that a slab is not taken for a raw slice.
- **Picks.** Circles where the particle's sphere cuts the slab
  (`sphere_sections`), coloured by score. A histogram of scores with a threshold
  slider, tied to the circles and to a count of picks above it. A click on a pick
  shows its central views turned into the template's frame, as the gallery does,
  with score and coordinates. The page writes nothing: a chosen threshold is
  shown as the line for the lane's TOML, which a person pastes, or hands to the
  assistant with its dry run, so that the journal stays the one record of changes.
- **Score map.** The slabs `score_preview.py` already keeps, on the same slider.
- **Template and mask.** Central sections and Mol\*, the mask translucent.
- **Alignment and CTF.** Residuals per view, defocus per tilt as charts; spectra
  per tilt on the slider.
- **MRA.** Classes per iteration on the slider, class sizes over iterations, Mol\*
  per class, FSC with its 0.143 crossing.
- **Run times.** From `step_timings.jsonl`, read by `reports/timing.py` as for
  the PDF.

**Where the images come from.** Step 1 needs no change to the pipeline: the
server cuts a series' images on first request from the artifacts the registry
names, keeps them in a cache, and cuts again when an artifact is newer than its
images. Reading a bin8 tomogram slab by slab through a memory map takes seconds.
Where the cache lives, and under which storage class, is open question 3.

**Sizes.** Estimated first: a 5760×4092 tilt at bin8 gives about 720×512 in the
plane; for a tomogram 300 sections deep, slabs of 10 sections are 30 images,
about 1.5 MB at ~50 KB each; every section is about 15 MB; the volume itself in
uint8 about 110 MB, which no page should carry. Measured on 2026-11-26 on the
Mac, with the prototype's PNGs on dev-ts01 (TS_01 fine, 296×928×960 at 5.4 Å,
about 1 GB in float32): 16 XY slabs of 19 voxels and 49 XZ slabs, 65 pictures,
23 MB, about 350 KB each, cut in 3.9 s and read from the cache in 0.01 s. PNG is
seven times the JPEG guess; JPEG or WebP is the obvious change if a tunnel finds
23 MB slow.

## Checks before believing a page

- **The coordinate frame of the circles.** The project has had mirrored
  tomograms (transpose equal to `tilt -PARALLEL`) and a half-voxel offset, and a
  wrong overlay fails silently. The circles use the same transform as the PDF's
  picking pages, and are checked against a truth that does not come from them: a
  phantom with a bead at a known voxel, and CZII ground truth with its known
  offset of about one voxel in z. Circles agreeing with the PDF's circles is not
  that check.
- **Mol\* and our headers.** That it honours the axis order (`mapc/mapr/maps`;
  EMD-4805 has 3,2,1), the origin, the modes we write, and the hand: an
  asymmetric phantom map, opened in Mol\* and in ChimeraX, must look the same.
- **Contrast.** The caption on every stack says what was done to it.

## Step 2: following a lane

The server notices new or newer artifacts and the open pages fetch a small status
document and refresh what changed. A lane page draws `show_project.py --json`; a
failed step opens `show_failure.py --json`. Both call sacct and squeue, so the
server caches their answer and asks at most once a minute, whatever the number of
open pages. When the run entity replaces `show_project.py`, only the source behind
the lane page changes.

## Step 3: actions, direction only

Every action is an existing command: the page shows its dry run, submits on a
confirmation with a reason, and the journal gets the entry the terminal would
have written. The page never edits a TOML or the registry itself, so the project
keeps one way of being changed, whoever changes it: a person in a terminal, the
assistant, a button. The server then writes, so access matters more than in steps
1 and 2: one user per server. Not designed further here.

## Agreed

On 2026-11-25 and 2026-11-26:

1. **Iterative.** Results first, then following a lane, then actions; each step
   useful on its own.
2. **Read from the cluster.** Results are not downloaded to be looked at.
3. **Internet is usually there**, on every node so far, **but a fallback is
   needed** for where it is not.

## Proposed, not yet agreed

1. A server on the cluster as the main way; a static export as the copy.
2. Pages drawn from data, never HTML with values written in.
3. No CDN: libraries pinned with sha256, fetched at installation, served by the
   server.
4. In steps 1 and 2 the server writes nothing in the project but its image cache.
5. Images made by `reports/imaging.py`, the PDF's functions, not by new ones.
6. A threshold or any other choice made on a page leaves it as a line to paste,
   until step 3; in step 3 every action goes through the existing commands, dry
   run first.

## Open questions

1. Does max, or cryoem.se, run JupyterHub or Open OnDemand? At MDC, where from
   outside neither VS Code nor X11 gets through, it may be the only way besides
   the static export.
2. Which chart library: Plotly (large, complete), uPlot (small, line charts),
   Vega-Lite (declarative, moderate)?
3. Where the image cache lives and its storage class
   ([storage_policy.md](storage_policy.md)).
4. Slab thickness: about a particle radius, or `SLAB_ANGSTROM` everywhere?
5. One server per user for all their projects, or one per project?
6. A placed-back view in the browser (the average at every pick's pose, as ArtiaX
   shows it), for lattices such as Gag's: after step 1, with its own check of the
   angle convention, a turned average compared with the particle's crop.
7. The PDF: kept for now; once pages exist, see whether anyone still opens it.

## Status

**2026-11-26: a prototype of step 1, without Mol\*.** `scripts/serve_results.py`
starts the server, from a lane config (`--lane`, its [run] project and [lane]
variant, as `show_project.py` takes one) or from `--project` and `--variant`; a
--project that holds no registry is answered with the project of a lane of that
name and the folders beside it that hold one, after the first try on max gave
the lane's name, outputs/ryr1-bin8, as the project (`src/tomobear/dashboard/`: `data.py` cuts and places,
`server.py` serves with the token, `static/` is the page). For each series: XY
slabs through z and XZ slabs through y on sliders, each view marking where the
other's slab cuts it; the picks as sphere sections coloured by score; a score
histogram (in σ where the search recorded its noise) with the one-false-peak
height, a threshold slider, and the `[pick] cut_off` line with its count; picks
stepped through by score or clicked, each shown as the PDF gallery's tile, beside
the template's. No library: plain JS and canvas.

The tomogram, picks and template are resolved by the report command's own
`_report_artifacts`, a private function of `cli.py` imported as it is (since
2026-12-17 in `artifact_lookups.py`, moved there unchanged); an
unlabelled registry with two tomograms (dev-ts01: coarse and fine) is refused as
the PDF refuses it.

Checked: on test_report's synthetic project, whose first 24 picks are dark blobs
written into the volume, every circle cut through its centre sits within a
pixel of its blob's darkness centroid in the PNG, with no common shift (mean
under 0.02 px), at full size and reduced three times, in XY and XZ
(tests/test_dashboard.py, 13 tests; 7 of 7 mutants caught: either half voxel,
either flip, rows counted from the volume after reduction, a slab band's edge,
any token accepted). In the browser, the canvas under those circles' centres
read 0 of 255 at all 18 on view, the decoys' about 200 against a picture mean of
about 180. Not
checked on real picks: there are none on the Mac; the first run on the cluster
is the test.

**Mol\*, the same day.** Mol\* 5.13.1 (MIT, on npm since 2026-10-08), its viewer
build only: `molstar.js` (5.3 MB) and `molstar.css`, pinned in
`configs/viewer_assets.toml` by the sha256 jsdelivr's package listing gave, and
fetched by `scripts/fetch_viewer_assets.py` into `vendor/` (git-ignored), whose
downloads matched those hashes. `--from <folder>` copies them on a node without
internet, under the same check. The server serves them and the page loads them
only when asked (a button), so slicing never waits for 5 MB. It shows the
template's own file at 1σ on the protein's side and the mask at 0.5,
translucent; Mol\*'s own panel changes the levels. The protein's side was
measured, the template's mean inside its mask against outside it, and fell back
to prepare-template's record of inverting it only without a mask of the same
shape (since 2026-11-27 the record comes first: see Munich below). The server hands out only the template and mask files the series
resolves to, by those two names.

Checked against the MRC format's own definition rather than another viewer: a
tripod phantom, box X 16, Y 14, Z 12 at 10 Å, arms along +x (long), +y and +z
(short) ending in voxels of 10, 20 and 30, written once in the standard axis
order and once with X slowest (mapc, mapr, maps = 3, 2, 1, as EMD-4805). Read
back from Mol\*'s parsed volume in the browser, both files gave a grid of
16 × 14 × 12 along X, Y, Z, a cell of 160 × 140 × 120 Å from origin 0, and the
three markers at (13, 4, 3), (4, 10, 3) and (4, 4, 7), where they were written.
Drawn, the long arm points right, the medium one up and the short one at the
viewer, as Mol\*'s axis indicator has x, y and z: a right-handed reading. Not
checked: a map with a non-zero origin or start, and the same file in ChimeraX.
Tests: 17 in test_dashboard; 10 of 11 mutants caught, the eleventh equivalent
(a map name outside the two is refused a second time further on).

**Classification and FSC, 2026-11-26.** The page's choice of what to show lists
the tilt-series, then the classification runs in `<project>/mra` (folders with a
plan.json, the run-record layout; `--mra` names another folder), then the FSC
curves beside them (`<out>_fsc.json` from `scripts/consensus_halves.py maps`).
`dashboard/mra.py` reads a run with the classification report's own reader
(`read_classification`, without the initial average) and gives, per run: the
class sizes over the iterations as a chart whose click picks an iteration, the
particles that changed class (`class_changes`), and for each class of the chosen
iteration, the starting references as iteration 0, its members, decoys and
median CC, every z section on a shared slider and its central XY, XZ and YZ
sections, one grey scale per map, values as they are, y and z upwards, in the
report's channel colours. A class goes to Mol\* in its colour at 1σ on the
protein's side, with the alignment mask translucent if asked; the side is
measured once per run, on the last iteration's largest class inside the mask
against outside it. The map handed to Mol\* is the reader's array written back
as a standard MRC at the run's pixel size, so Mol\* draws what the pictures show
in either layout. The FSC view draws the curve against spatial frequency, with
0.5 and 0.143 and where it falls through them as consensus_halves reads it (a/b
for more than one fall); the curve without the mask only behind a check box, as
the slides show the masked one alone; facts on the halves, their start, the
pixel size and any rise toward Nyquist; and the mean of the halves in Mol\* with
their mask. Old Dynamo-layout projects are not listed: the folder of runs lists
only plan.json runs.

Checked: the pictures against marker voxels placed by hand in a 9-voxel box,
read back from the PNGs (every section, and XY, XZ, YZ each in its place); the
maps for Mol\* against the reader's arrays (class, reference and mask, header
1, 2, 3, the pixel size); the run against `read_classification` on a real short
MRA computed by `run_plan` (test_mra_setup's twelve particles, three
iterations), sizes and changes included. In the browser, the drawn z section 5
of that run's last class correlates 1.000 with the run's own
`ite_0003/average_1.mrc` read with y upwards, 0.686 with y downwards, 0.489
transposed. The FSC view's 0.5 at 29.2 Å and "never crossed" at 0.143 match the
file (its last point 0.1487 at Nyquist). Tests: 11 in test_dashboard_mra; 14 of
14 mutants caught on the new and changed code (flips, order of sections,
transposed views, a transposed or unscaled map, file names, the reference of
iteration 0, frequency, the protein's side).

**2026-11-27: the first try from a laptop, at MDC.** The link was refused on a
laptop outside MDC: no tunnel was open there, and the line the server printed
could not have opened one. It named the login node by Slurm's name, max-login2,
which that laptop reaches only through MDC's ssh gateway under a Host of its
`~/.ssh/config`, and it named no user, while the laptop's user name is not the
cluster's. `ssh -G` on that laptop's config, which connects nowhere, resolves the
old line to max-login2 directly under the laptop's name, and the new one, with
`--login`, to the cluster's name through the gateway. The line now names the
cluster's user for the node and, by default, for the login node; it takes the
laptop's name for the login node from `--login` or `TOMOBEAR_SSH_LOGIN`, says so
when it falls back to Slurm's name, and, when the server listens on 127.0.0.1,
says that `--host 0.0.0.0` gives a tunnel that ends on the login node. Whether MDC
lets any tunnel through from outside is not measured: neither VS Code Remote-SSH
nor X11 gets through there from outside (Anna), so MDC is parked and the next
test is on the Munich cluster, which the same laptop reaches directly. Tests:
2 new in test_dashboard and one changed; 9 of 9 mutants caught.

**2026-11-27, Munich.** The server ran under srun on cpusrv83.scidom.de, with
`--lane configs/lanes/gag-bin8.toml --host 0.0.0.0 --login hpc-submit02.scidom.de`;
Mol\* was fetched on hpc-submit02, which has internet, and both hashes matched.
The printed tunnel ran on the laptop as it was and reached hpc-submit02, which
answered `connect failed: No route to host` for the node's port: there the login
node did not reach a port on a node, by a firewall or by routing, not told apart.
The tunnel through to the node, `ssh -N -L 37425:localhost:37425 -J
hpc-submit02.scidom.de <user>@cpusrv83.scidom.de`, worked with the same server,
whose 0.0.0.0 takes in the node's own localhost: the page, its scripts and its
style arrived, from 127.0.0.1 in the server's log. A server on 0.0.0.0 now
offers that line as well. VS Code, connected to hpc-submit02, had forwarded port
37425 from hpc-submit02, where the server was not, and held 127.0.0.1:37425 on the
laptop (`lsof`): the laptop's own tunnel bound only [::1], and VS Code's browser
answered ERR_CONNECTION_RESET. The printed lines now say what to do about it.

The page then stayed empty: its first request, `/api/project`, had no answer in
the log while the page's scripts had been served. That request is the first to
import the pipeline's commands (`tomobear.cli`: 1416 modules, torch, scipy
and matplotlib among them; 6.9 s on the Mac in a fresh process); whether it was
slow there or stuck is not known. The server now reads the project once before it
prints the link and says what it found and how long the modules, the series and
the classification runs took; the page says it is reading the project while it
waits; and each line of the log gives the clock and the time its answer took.
Tests: 5 new in test_dashboard and one changed; 15 of 15 mutants caught.

With that change the page opened in Munich, through the tunnel to the node: TS_01
of gag-bin8 with its slabs, and the template in Mol\*, which Anna saw reversed.
The page had drawn EMD-2638 at +1σ, the side its mean inside the mask against
outside it gave; but prepare-template inverts a map by default and the lane does
not change that, and the Gag picks had matched, so the template's protein was the
dark side. That map is a box filled with lattice (the lane's own comment), so the
mask's inside and outside both hold protein and solvent, and the comparison has no
particle to find; why it came out on the bright side is not measured. The
template's side is now prepare-template's record of inverting it, an EMDB map's
protein being positive; the mask's means decide only without a record, and where
the two disagree the note under the view says so. The series cache's format is
raised, so a cached page is cut again with the new side. The classification views
and the FSC still take a map's side from its mean inside the alignment mask
against outside it, with the tomograms' dark protein only as the fallback; a
lattice's averages fill their box as well, so a Gag run may be drawn reversed
there too: no Gag run has been shown yet. Tests: test_dashboard's sign test
rewritten for the new order; 6 of 6 mutants caught.

Unverified so far: a tunnel at MDC; how long the first import and the first look
at a series take on a node in Munich; the template drawn on the record's side
there; the page with 600 picks, and every classification view on a real run.

**2026-12-15: a branch of its own.** `main` had been cut without the dashboard
(2026-12-11). The dashboard was taken from `working_branch` onto `dashboard`, made
from `main` at 6987ec1 (after the rename to `tomobear`), with its tests, the Mol\*
pins and `fetch_viewer_assets.py`; its 37 tests passed there unchanged. The test
material, chosen for being on the Munich cluster already: `outputs/hiv` through
`configs/lanes/gag-bin8.toml` (TS_01 and TS_43 at bin8, both with picks), and
`outputs/ribo2` through `ribo-bin8.toml`. Munich holds no run-record MRA or FSC
curve; `outputs/hiv/dynamo` holds Dynamo-layout folders, which the PDF's reader
can read and the page does not list (below).

What the PDF has and the page shows, by `reports/pdf.py` (`series_pages` and the
project pages before and after them):

| PDF page | on the page |
|---|---|
| title, contents | the choice of series and runs at the top |
| summary table, picks per tomogram, scores by tomogram | no |
| warnings | in part: the lane panel's QC per step and its warnings |
| tilt alignment (residuals; AreTomo's own page) | no |
| aligned tilts | no |
| CTF | yes (2026-12-15): both charts, every tilt's diagnostic on a slider, the corner's numbers, QC |
| tomogram (three depths, two sides) | yes: every XY slab and every XZ slab |
| membranes | no |
| picks | yes: circles over the slabs, coloured by score |
| pick scores (score bands) | yes, otherwise: histogram, threshold, count, `cut_off` line |
| correlation map | no |
| gallery: high and middle, low and random | one pick at a time, chosen or stepped through by score; no bands |
| empty series | the series listed as "no tomogram" |
| appendix (artifacts), configuration | no |
| classification report (separate PDF) | runs in the run-record layout; Dynamo's layout not listed |
| FSC (slides, `consensus_halves.py maps`) | yes |

**2026-12-15: one command from the Mac** (quick start above). Pieces:
`scripts/open_dashboard` (the Mac's side, standard library only, Python 3.9 on),
`scripts/dashboard_server.py` (the cluster's side: ensure, stop, list, status; it
answers with one `TOMOBEAR-DASHBOARD <json>` line and prints its progress prefixed,
so the Mac shows that and not the site's banner), `scripts/serve_results.sbatch`, and
`dashboard/records.py` (where a server is recorded). `serve_results.py` now
listens before it reads the project: it writes its record and prints the link at
once, reads in a thread, and `/api/project` waits for the reading while
`/healthz` (no token) says `reading` or `ready`. A lane whose project has no
registry yet is served as waiting, and the page fills in when the first step
writes one. On SIGTERM (Slurm's end, `--stop`) the record says `stopped`.

The tunnel: `ssh -L 127.0.0.1:<port>:127.0.0.1:<server port> <user>@<node>` with
a ProxyCommand through the login node over the shared connection, the server
listening on the node's 127.0.0.1 only (`--host 127.0.0.1`), the node's host key
taken from the job's record (read by the job from `/etc/ssh`) into a known_hosts
of the launcher's own with `StrictHostKeyChecking=yes`. Two faults met on the way
and fixed: the socket path under `~/.cache` was too long for a Unix socket once
ssh adds its 17-character suffix (now counted, `/tmp/tomobear-<uid>` the
fallback), and `%C` in the hop's options must be written `%%C` inside a
ProxyCommand. Tests: `tests/test_dashboard_launch.py`, 23, with fake ssh, sbatch,
squeue, sacct and scancel.

Munich, from this Mac, in a copy of the clone in the agreed scratch
(`/lustre/groups/shared/users/peng_marr/a.berdichevskaia/tmp/tomobear-dashboard-test`,
`outputs/hiv` and `outputs/ribo2` linked in), partition `cpu_p`:

- A new server for a lane that had not run (its project absent): submitted at
  10.6 s, running at 12.6 s, listening at 57.6 s, the link answering through the
  tunnel at 61.9 s; no project folder was made. The 45 s between running and
  listening are `serve_results.py`'s imports on a cold node.
- A new server for gag-bin8: submitted at 40.4 s (that sign-in was slow), running
  at 46.9 s, listening at 89.6 s. The same lane again, the server found: link at
  29.7 s, and at 22.0 s once more with the remembered port taken (a free one
  taken, said so). Signing in to hpc-submit02 took 2.2 to 6.7 s each time.
- **The first reading of a project took 165.3 s** on cpusrv14, 165.0 s of them
  importing the pipeline's modules (`tomobear.cli`, which imports torch from
  `/ictstr01`), 0.3 s reading two series. On the Mac it is 2 s. This is the
  likely cause of 27 November's empty page; the page now says it is reading. torch
  is imported at the top of 13 modules the reading reaches (`reports/sections/
  gallery.py` among them), so no small change removes it. (2026-12-17: the
  overview no longer reaches them; the pictures still do, after it.)
- The page opened in the app's browser: TS_01's slabs with the Gag VLPs and the
  picks. The tunnel's ssh killed: reopened on the same port 2 s later, the page
  carried on. Stopped with SIGTERM: no tunnel or ssh left on the Mac, the server
  job still running; `--stop` cancelled both test servers and nothing else
  (Anna's interactive job untouched), and `--list` showed them stopped.

MAX, not run end to end. From this Mac `ssh mdcjail` signs in without a password,
max-login2 is reached through it, and a node running a job of Anna's (max021)
through both, with the node's key from max's published
`/etc/ssh/ssh_known_hosts`; a one-request HTTP server on max021's 127.0.0.1
answered through `-L` in 4 s. So the route the launcher uses exists at MDC
(three hops: `--ssh` names a Host whose ProxyJump is mdcjail). The launcher itself
needs this branch in a clone on max, and its test copy a scratch folder at MDC,
which is not agreed yet.

**2026-12-15: following a lane (step 2).** The page polls `/api/status` every 5 s
(30 s in a hidden tab): the registry's revision (artifacts.json and the
manifests, modification times and sizes; every commit replaces artifacts.json, so
each commit moves it), the classification folder's revision, and the lane's last
`show_project.py --json`, which `dashboard/status.py` runs in a thread at most
once a minute whatever the number of pages, keeping the last good answer when a
run fails and saying when it failed. A changed revision makes the page read the
project again and the view on screen in place: same series, slab, threshold (by
its score) and pick (by its place), a note when the pick is gone or the series
left the project, nothing redrawn when the series' sources did not change. Images
are only of committed artifacts, since the page reads only what the registry
names. A lane panel shows, for the series on view, each step's state from
`step_timings.jsonl` and the QC records, the step run last and the furthest step
(they differ after a rerun or a crash), the next in the lane's order, the jobs
queued and logged; a crashed step, or a failed step in a job, opens
`show_failure.py --json` for that step, with "failed, passed since" when it
passed again. A classification run on view shows `show_mra.py --json`: the
iteration and round a job is on, the job, and the time left of the iteration and
of the whole MRA from the run's own search rate, its basis on hover, and the
warnings; no percentages. When the server does not answer, the page keeps what
it shows and says since when; a server restarted with another token is told
apart and points to `open_dashboard`.

Checked on this Mac, in the app's browser, on synthetic projects in the
scratchpad: a lane that had not run (the page waiting, the lane panel checked),
the first registry arriving (the first series opened by itself), steps
appearing as their rows were written, a step that exited 1 (crashed, the summary
naming it, its failure view saying that no log of it was found, which is true
there), a registry commit with replaced picks (slab, threshold and pick kept; the
pick, when removed, named as gone), the tunnel stand-in stopped and started
(note, then "connected again", the view unchanged), the server restarted with a
new token (view kept, and the note says the server was replaced and to run
`open_dashboard` again), and two classification runs, one finished and
one cut after 3 of 5 iterations (next iteration 4 of 5, round 4, with an
estimate). The failed steps in the job list, which need Slurm logs, were tried
in Munich (below).
Two faults found that way and fixed: the threshold crept up by one
pick on each refresh (the slider's rounding), and failed steps in the job list
were printed as `[object Object]`. Tests: `tests/test_dashboard_status.py`, 6.

In Munich the same afternoon (below), once the login node resolved again.

**2026-12-15: the CTF of a series (step 3 of the plan, its first item).** A tab
beside "Tomogram and picks" shows the PDF's CTF page per tilt
(`dashboard/ctf.py`, `static/ctf.js`): the table is `reports.collect.load_ctf`'s,
the PDF's own; defocus per tilt with the bar between the two values of an
astigmatic fit and the estimate at 0°, how far the fit reached on the fitted
tilts' scale with the Nyquist line and the tilts without rings as triangles at the
top, colours by dose (amber and red for tilts without rings, kept or left out);
a slider over the tilts in angle order (a click on either chart picks one), the
tilt's values, and CTFFIND's diagnostic image of that tilt, every one of them
where the PDF shows three; the corner's numbers and the QC verdict with its
warnings. The CTF has a key of its own (the model, its summary, its diagnostic
file and its parents), so a new fit is read again without cutting the slabs, and
a page on view picks it up keeping its tilt. Tests: `tests/test_dashboard_ctf.py`,
5 (the table row for row against the PDF's, the corner's lines in the PDF's
corner, a diagnostic pixel for pixel with the first row at the bottom, the key,
the routes); 5 of 5 mutants caught. Compared with the PDF on Munich's gag-bin8
(below).

**2026-12-15, Munich, steps 2 and 3 on gag-bin8.** The test copy as above, the
launcher from this Mac, three servers in turn (cpusrv37, cpusrv26, cpusrv36):

- The link through the tunnel at 69.5 s, 34.0 s and 65.6 s from the command; the
  project read in 170.9 s, 149.4 s and 120.8 s, all but 0.3 s of it the pipeline's
  modules. So from the command to the first tomogram on screen is about four
  minutes on a cold node, three of them that import.
- The lane panel, through the tunnel: every step of TS_01 with its last run and
  QC (warnings on coarse alignment, fine alignment, picking and CTF correction,
  word for word as the PDF's warnings page), "every step has run", and 16 Slurm
  jobs, three of them failed at TS_01 prepare-tilt-series on 7 October.
  `show_project.py` took 2.5 to 3.7 s on the node.
- Those three jobs, opened from the job list: the step had passed since, so
  `show_failure.py` listed them as "rerun since" without their lines, and the page
  said "0 failures" over them. `show_failure.py --earlier-excerpts` (new, opt-in;
  the terminal's answer is unchanged without it) now cuts each such job's Slurm
  log with the same `slurm_window` and `slurm_excerpt` as a failure's, and the page
  asks with it: three causes in 1 s, a manifest not yet written (41051519),
  `libnvToolsExt.so.1` missing (41074288), and MotionCor3 unable to open
  `TS_01_000_0.0.mrc` (41074613). The heading now says "failed before, and passed
  when run again", times are local, and a log's box shows the whole excerpt (at
  most 20 lines), where it had cut off the error lines at its end.
- The lane panel had stayed empty during the read, as the page asked
  `/api/status` only once the project was read. It now asks while it waits: the
  lane, its series count and its jobs 3 s after the page opened, two minutes before
  the first picture.
- The CTF of TS_01 and TS_43 next to `reports/report-bin8-membrane.pdf` (pages 9
  and 18): the corner's numbers equal line for line (TS_01: mean defocus 3.93 µm,
  range 3.77 to 4.38, astigmatism 137 nm, best fit 7.6 Å at −3°, 8.0 Å at 0°; TS_43:
  2.56, 2.39 to 2.85, 80 nm, 6.2 Å at −2°, 7.4 Å at +1°), and so the sampling, the
  microscope and the QC verdict. The three tilts the PDF shows (−0°, −31°, +62°) are
  on the slider at −0.3°, −30.8° and +62.5° with the PDF's fit limits (8.0, 29.4,
  15.2 Å). Their diagnostic images against the PDF's embedded ones (215 px there,
  512 here): correlation 0.98 at a quarter of the size, 0.08 turned upside down,
  −0.3 mirrored, 0.6 against another tilt; the grey scale the same (PDF = 1.00 ×
  page + 0, 3% saturated in both). One fault seen and fixed: the estimate at 0°
  was printed unrounded (3.9020185546499997 µm).
- A fault of the launcher, met by stopping a server and running the command at
  once: Slurm still showed the cancelled job COMPLETING, the launcher waited for
  it, and said it had "ended without listening". A job on its way out (COMPLETING,
  or its record says stopped) is now not waited for: another is submitted, and the
  launcher says why; seen so in Munich on the third server. A server that ends
  marks its record stopped only while the record is still its own, so it cannot
  overwrite the next server's. Tests: 2 new in test_dashboard_launch (25 there),
  3 of 3 mutants caught; 1 new in test_show_failure for `--earlier-excerpts`, 4 of
  4 mutants caught.

Not checked in Munich: a classification run's progress (no run-record MRA there),
a lane running while the page follows it, and a step crashing now rather than
in October.

**2026-12-15: the token out of the job's log.** A server the launcher starts
printed its link with the token, and its request log wrote `GET /?token=…` when a
page opened: both go to `slurm-tomobear-dashboard-<job>.log` in the clone's root,
which others in the group may read (its mode on Munich's /lustre not yet looked
at). The link is now printed without the token when the server has a launcher's
record (`--handshake`), and the request log masks `token=` in every request line.
Started by hand, the server prints the whole link to its terminal as before. The
logs of the servers stopped earlier today in the Munich test copy still hold their
tokens, which no server accepts any more. Tests: 3 assertions in test_dashboard and
test_dashboard_launch; 3 of 3 mutants caught.

**2026-12-15, Munich: the two clients before any chat (step 4 of the plan).** Each
person signs in to Claude Code and to Codex with their own account, in the CLI's
own flow in a terminal, and the chat spends that subscription: no API keys, and
the server never sees a credential. In `claude -p` an API key in the environment
wins over the sign-in, so the server removes `ANTHROPIC_API_KEY`,
`ANTHROPIC_AUTH_TOKEN`, `OPENAI_API_KEY` and `CODEX_API_KEY` from the clients'
environment. All runs on compute nodes under srun (cpu_p), in the test copy:

- From cpusrv75, api.anthropic.com, claude.ai, chatgpt.com and api.openai.com all
  answer. `codex sandbox` there reads, and refuses writes ("Read-only file
  system").
- Claude Code 2.1.339, `claude auth status`: signed in through claude.ai, the
  institute's Enterprise plan; `apiKeySource` none in every run below. A plain
  `claude -p` also connects the person's claude.ai connectors (here Google Drive,
  Gmail and Calendar, from a plugin): the chat runs `scripts/assistant -p` instead,
  whose `--strict-mcp-config` and `ENABLE_CLAUDEAI_MCP_SERVERS=false` leave no MCP
  server and 27 tools.
- `scripts/assistant -p` with `--output-format stream-json --verbose
  --include-partial-messages`: "which step is TS_01 at, and which of its steps have
  QC warnings" answered right from `show_project.py` and the QC files, each warning
  with its file, first text after 23.9 s, 27 s in all; the follow-up with `--resume`
  ("which tilt did coarse alignment exclude") answered −60° (section 39) from the QC
  JSON and the manifest, in 41 s, two of its commands refused by the assistant's
  permission rules on the way.
- Codex 0.175.0, signed in with `scripts/assistant --codex --login` (ChatGPT, a
  personal Plus plan: consumer terms, so whether its chats train models is the
  person's ChatGPT setting). `codex app-server` with the same `CODEX_HOME`
  (`~/.tomobear-assistant/codex`) found that sign-in without another login. Its
  thread took the assistant's `config.toml`: read-only sandbox without network,
  approval on request. Two turns in one thread (the second quoted the first, 1.6 s);
  `turn/interrupt` after the first delta of a third ended it as "interrupted" in
  2.4 s. With the assistant's instructions as `developerInstructions`, the TS_01
  question: extract-particles, the four QC warnings each with its file and line,
  first text after 4.6 s, 62 s in all; the follow-up "tilt 39, low variance" in
  2.3 s. The nodes have no bubblewrap on PATH: Codex says so at every start and uses
  its own.
- **The guard does not run under app-server.** `hooks/list` shows the three hooks of
  the assistant's `hooks.json` (`assistant/guard.py` before shell commands and
  patches, and on permission requests) as "untrusted", and Codex skips untrusted
  hooks. `scripts/assistant` passes `--dangerously-bypass-hook-trust`, which
  `codex app-server` does not take; `codex --dangerously-bypass-hook-trust
  app-server` starts but changes nothing. `echo echo probe-ok | bash`, which the
  guard refuses (exit 2, run on the Mac), ran and printed probe-ok both ways.
  `srun --version` was refused, by `assistant.rules` (forbidden), not by the guard.
  The control, the same probe through `scripts/assistant --codex -p` in Munich, was
  cut off by the VPN; `tests/test_assistant.py` covers that route.
- Trust can be written: `config/batchWrite` of
  `hooks.state."<hook key>".trusted_hash = <currentHash>` (what Codex's own `/hooks`
  writes) shows the hooks "trusted", and a new app-server reads them back so
  (Codex 0.175.0 on the Mac, a scratch `CODEX_HOME`). The hashes equal Munich's:
  they follow the hook, not the path. `scripts/assistant` copies `config.toml`
  afresh at every start, which drops that trust again.
- Trusted, the guard runs (on the Mac, the assistant's Codex home there, after
  `scripts/assistant --codex -p` had prepared it): the probe was refused, with
  `hook/started` and `hook/completed` ("blocked", the guard's message) before it,
  and `ls configs/lanes | head -3` ran after a `preToolUse` hook that completed.
  The control, the same probe through `scripts/assistant --codex -p` (`codex exec`
  with the bypass), was refused by the guard too. So the chat writes that trust for
  the hooks of the home's own `hooks.json` before each turn, and can see, from those
  notifications, that the guard looked at every command.

**2026-12-15: the chat (step 4), built, checked on this Mac.** `src/tomobear/dashboard/chat.py`
with `POST /api/chat` (the answer streamed as JSON lines), `POST /api/chat/<id>/stop`,
`GET /api/chat/<id>/events?after=n` to take a stream up again, `/api/chats` and
`/api/chat/providers` (each client's sign-in: Claude Code's `auth status`, Codex's
`account/read`, the plan without the email); `static/chat.js` the panel.
`scripts/assistant --codex --app-server` (new) sets Codex up as a headless run
(the library and the guard's rules a headless run's, the sign-in checked) and starts
`codex app-server --strict-config -c model=... -c developer_instructions=...`;
`config/read` showed both settings taken, and the thread the model and effort.
Claude Code runs as `scripts/assistant -p ... --output-format stream-json
--include-partial-messages [--resume]`, one process per question. Against
`outputs/dev-ts01-registry` of the main clone, in the app's browser:

- Claude Code (Enterprise): "why is no tomogram shown for TS_01" answered in 37 s,
  naming the two unlabelled tomograms in artifacts.json and the lines of
  `cli.py` that refuse them; the follow-up in the same session ("which of the two
  was written later") in 4 s; Stop after 9 s ended it ("stopped"), with no claude
  process left behind; the next question in the same session in 4.6 s.
- Codex (Plus): the same question in 57 s, naming the figures 'XY slab' and 'XZ
  slab' and the same two files; the follow-up in 5.6 s; Stop after 7 s; `echo echo
  probe-ok | bash` refused by the guard, its message shown in the chat. 31 commands
  in the first turn, each after a guard hook that let it through (the chat stops a
  turn in which a command starts without one).
- A reload reopens the last chat and lists both; the chat files 0600 in a 0700
  folder; the server's log holds the requests, not the questions.
- Tests: tests/test_dashboard_chat.py (21) against stand-ins for both clients (the
  stream-json and the app-server protocol as measured), and 9 in test_assistant for
  `--app-server`; 13 of 13 mutants caught, the last after the test got the case it
  lacked (keys passed on, an API key ignored, no
  trust written, foreign hooks trusted, an unguarded command let through, an
  approval accepted, the backlog of early notifications dropped, no note, a
  writable sandbox, no resume, a chat file readable by others, the Origin unchecked,
  an unknown series named); in scripts/assistant, 3 of 3 (not headless, a prompt
  taken, no model).

**2026-12-16, Munich: the chat through the launcher (step 4 done there).** The test
copy as above, `./scripts/open_dashboard` from the Mac, job 45087268 on cpusrv14
(cpu_p), the link after 53 s; the page on `#ctf/TS_01` of gag-bin8 (project hiv).
The first `/api/chat/providers` took 35.3 s on the node (both clients asked one
after the other, Codex's app-server started cold); both signed in, Claude Code
Enterprise, Codex ChatGPT Plus. The same question to each: "How good is the CTF fit
of this series, and is there a QC warning on it? Name the figure and the file each
number comes from."

- Claude Code: answered in 60 s (6 commands), naming 'Defocus per tilt' and 'How far
  the CTF fit reached', each with its file (`TS_01_ctffind5_estimation_qc.json`,
  column 7 of `TS_01_ctffind5_ctffind.txt`) and the correction QC's warning
  (fitted at 2.7 Å/pixel, applied at 5.4); the follow-up in the same session in
  4.7 s; Stop after 8.5 s, no claude process left on the node.
- Codex: answered in 115 s (15 commands), the same figures and files; the follow-up
  in the same thread in 3.1 s; Stop after 10.3 s; the next question (`echo echo
  probe-ok | bash`) refused by the guard under app-server, its message shown, in
  7.8 s.
- Both found the same two tilts (1st and 9th in the file) at 29.4 Å, the edge of
  the 30 Å search, each on its own.
- The chat files 0600 in a 0700 folder; the job's log holds the requests, the
  token as `token=<hidden>`, no question or answer.

Two faults seen there and fixed after the run: after Stop, Claude Code reports the
interrupted call as "The user doesn't want to proceed with this tool use", which the
chat showed as a note (now left out once Stop is pressed; the stand-in now answers
SIGINT the same way, and the test fails on the old code). And text that came after
a note was added to the answer block above the note; the page now starts a new
block after a note or an error. The page fix was checked on the same server, with
the chat reopened from its history; the chat.py fix only in the tests, the server
having been started before it.

Not run: one client failing on the cluster (tests only), and the chat on MAX.
Codex's questions are answered no for now; answering them from the page would be
the next step, and needs the person's yes in the page.

**2026-12-16: the page asks what a terminal would (Allow and Deny).** Anna, trying the
chat in Munich, asked for an SSN MRA of the TS_01 picks: the assistant could not
write the copy of the lane config (in the test copy `outputs/hiv` is a link to the
project in `cryoet-runs`, outside the clone), told her to type `/add-dir` in the
chat, where it does nothing, and spoke of an approval the page could not show. The
rules were the terminal's all along; what the page lacked was a way to ask her.
Claude Code under `-p` refuses what it would ask, and the chat answered Codex's
questions no, and ran Codex's guard as a headless run's (no submission without
`--dry-run`). Now:

- Claude Code: `scripts/assistant -p --input-format stream-json
  --permission-prompt-tool stdio`; the question goes in on stdin, and what a
  session would ask comes out as a `can_use_tool` control request with the tool,
  its input, Claude's description and the path outside the folders. Measured on
  this Mac with 2.1.339 through `scripts/assistant`: an allowed `touch` outside the
  repository ran, a denied one did not and Claude got the page's message; `git
  --version` (a deny rule) and `echo echo probe-ok | bash` (the guard) were refused
  with no question at all. `scripts/assistant` takes `--permission-prompt-tool`
  with `stdio` only (an MCP tool could answer in the person's place), and a run
  with it, like `--app-server`, gets the library as a session does.
- Codex: `--app-server` is set up as a session (no `TOMOBEAR_ASSISTANT_HEADLESS`),
  and `item/commandExecution/requestApproval`, `item/fileChange/requestApproval`
  and `item/permissions/requestApproval` go to the person; the answer is sent
  when they click (`accept`/`decline`; permissions for the turn only). The reader
  of app-server's output never waits for them. Measured on this Mac: the guard's
  hook, then the command's item, then the question, then `declined`; the guard
  tripwire did not fire.
- The page: a box with what the client asks to do (the command, or the file and
  what changes), why, and where, with Allow and Deny; `POST
  /api/chat/<id>/permission` with the cookie, JSON and this page's Origin, as the
  question; an answer is taken once. Stop, or the end of the turn, says no to a
  question still open, and the box says which. The note to the assistant now says
  it is read in the page: no slash commands, permissions asked with Allow and Deny.
- A command that failed or was refused is said under it in the list ("ran 6
  commands, 1 failed or refused"); only the guard's refusals stay in the chat as
  notes. The "Exit code 2" Anna saw was `ls` of a folder not yet there, at the end
  of a line of four commands.

Checked on this Mac (both clients: a question, Deny, Stop with a question open, a
reload) and in Munich through the launcher (job 45091171 on cpusrv05, both
clients: a question about a file in the scratch folder outside the clone, Deny, no
file written). Allow was pressed by nobody in the page: it approves the client's
request in the person's name, so it is for the person to press; Allow itself was
measured with Claude Code directly, as above, and is in the tests for both.
Tests: tests/test_dashboard_chat.py 33, test_assistant 4 new (601 with the
dashboard's other files); 19 of 19 mutants caught, one after a test got the
Deny case it lacked; a line another mutant showed dead (`answered=1` for
`--app-server`, which is no longer headless) removed.

**2026-12-17: the launcher stops when the server's job has ended.** On 16 December
job 45091171 reached its 2 hours (`TIMEOUT 0:0 02:00:04` in sacct), and the
launcher went on opening the tunnel every 30 s for hours, the node answering
`Access denied by pam_slurm_adopt: you have no active jobs on this node` each time.
Now, when the tunnel will not open again, the launcher asks the login node about
the job (`dashboard_server.py status --job <id>`: squeue's state, or sacct's and the
end of its log once the job left the queue). Ended: it stops and says how, with
the log's path, and its last lines unless Slurm's state says enough (`TIMEOUT`,
`CANCELLED`); the same command then starts a new server. Running, or not to be
asked (the network, a server outside Slurm): it tries again as before and says
which. The question has a hard limit of 60 s: on 17 December from 13:28, ssh to
hpc-submit02 connected and then hung for minutes (cause not known: the login node
or the network; a plain `ssh true` answered again before 13:57), which
`ConnectTimeout` does not stop, and the first check in Munich sat in that question
until it was stopped by hand.

Checked in Munich from this Mac, with a separate server (lane `dashboard-waiting`,
`--time=00:04:00`, job 45113119 on cpusrv84) beside Anna's own, and without the
shared ssh connection, so that the check's closing `ssh -O exit` could not close
hers: the server listened at 58 s, the job reached its limit, the tunnel dropped at
288 s, and at 319 s the launcher stopped with "the server's job 45113119 ended:
TIMEOUT 0:0 00:04:15, its time limit". Tests: tests/test_dashboard_launch.py 32
(7 new, with a stand-in node that turns the tunnel away as pam_slurm_adopt does and
a login node that hangs); 14 of 14 mutants caught, one of them only after the
stand-in's hang was bounded (without the limit the test hung instead of failing).

**2026-12-17: where a slow page and a slow answer spend their time (measured).**
Anna found the page slow to come up and the assistant slow to answer. Every event of
a chat turn now carries `t`, its seconds since the question, with two new events:
`started` (the client is up and has the question: Claude Code's init, Codex's
`turn/start` answered) and `tool-done` (a command finished; a failed one still ends
in `tool-error`). The page shows each command's seconds beside it and, at the end,
how much of the answer went on starting the client. Measured in Munich with a server
of its own (job 45115354 on cpusrv82, gag-bin8, beside Anna's 45110467):

- The page: the server's first reading took 167.7 s, 167.1 s of it importing
  `tomobear.cli` (Anna's server that morning: 171.5 s and 171.4 s). On the same node
  afterwards the import took 4.3 s (torch 2.4 s, alone): the time is the first read
  of the environment's files from `/ictstr01`, not Python's work. Of the warm 3.9 s,
  `tomobear.rotations` → torch is 1.9 s, reached through `backends.picking`,
  `pick_spacing` and `pick_geometry`. What torch costs cold was not measured (it
  needs a node the environment has not been read on). (Measured the same day, two
  entries below: 140.8 s.) The first picture of a
  tomogram then took 10.6 s, the next ones 0.2 to 0.4 s.
- Claude Code, a first question ("which series, how far, any failed job"):
  32.7 s: 8.1 s until the client was up, two commands of 7.8 and 2.0 s, the rest the
  model. Run directly on the node, the same `show_project.py` took 0.17 s and the
  guard hook 0.07 s, so a command's time in the chat is mostly the shell the client
  starts for it. A follow-up in the same chat: 12.0 s, 1.1 s to start, one `ls` of
  6.0 s.
- Codex, the same question: 60.0 s: 9.3 s to start (app-server, the guard's trust,
  the thread), seven commands of 1.0 to 2.4 s each (`pwd` 1.7 s) with model steps
  between them, most of the time the model's.
- A login shell on the node, `bash -lc true`, takes 1.6 s against 0.002 s for
  `bash -c true`: about 1.45 s of it is the conda block of the person's `~/.bashrc`
  (`conda shell.bash hook` and `conda activate base`, about 0.7 s each). How each
  client starts its shell for a command, and whether that can skip the login
  profile, is not checked yet. (Checked the same day, in the next entry: neither
  client runs a login shell per command; Claude Code ran one per question.)
- Anna's own answers that morning (218 s with 10 commands and two permission
  questions, 274 s with 3 commands) had no times but the question's, so they cannot
  be taken apart.

Tests: tests/test_dashboard_chat.py 34 (one new, two changed for the new events);
6 of 6 mutants caught; 594 with the dashboard's other files and test_assistant.

**2026-12-17: one Claude Code process per chat, not per question.** Anna chose the
commands' shell as the first thing to speed up. strace on Munich nodes (execve with
times, in short srun jobs: cpusrv31, cpusrv08, cpusrv122), with three commands per
question through the chat's own client classes:

- Claude Code 2.1.339 starts no login shell per command. Once per process it takes
  a snapshot of the person's shell: `bash -c -l` that sources `~/.bashrc` again,
  so Anna's conda block runs twice (`conda shell.bash hook` and `conda activate
  base`, four calls of 0.6 to 0.7 s), 2.9 to 3.5 s in all, on the process's first
  command. Each command after it is `bash -c "source <snapshot>; ..."`: 0.01 to
  0.04 s. The guard hook is `/bin/sh -c python3 .../guard.py`: 0.06 s, but 2.2 s the
  first time on a node where the environment's Python had not run yet. On a node it had not run on
  before (cpusrv09, earlier the same day) the snapshot ran past Claude Code's 10 s
  limit and was killed; a message in Claude Code's binary says it then runs each
  command in a login shell, which was not measured further.
- The chat started `scripts/assistant -p` for every question, so every question paid
  the client's start (2.6 s on a node that had run it before) and the snapshot
  again: in a second question the first command took 3.3 s, the next ones 0.2 to
  1.2 s.
- Codex 0.175.0 takes its snapshot once per thread (`bash -lc`, 2.55 s, the same
  conda calls); each command then runs as `bash -c` in its sandbox (bwrap), with
  the guard hook before it, 0.1 to 0.2 s for all of it. The 1.0 to 2.4 s per
  command in the morning's chat were not seen again (`pwd` 0.2 s, then 0.0 s); what
  they were is not known.
- In both, the commands see the environment the server was started in: `which
  python3` gives cryoet-pipeline's, and CONDA_DEFAULT_ENV is cryoet-pipeline, in
  spite of the `conda activate base` in `~/.bashrc`.

So `ClaudeCode` in `src/tomobear/dashboard/chat.py` now keeps one process per chat:
each question is the next line on its stdin (Claude Code reads questions until its
stdin closes, and sends an init for each: checked on the Mac with two questions to
one process, the second's `pwd` in 0.02 s against 3.3 s). A process ends after 20
minutes without a question (`CLAUDE_WAIT_SECONDS`), when more than three wait
(`CLAUDE_MOST_WAITING`, the one that waited longest first), on Stop, or when the
server stops (`scripts/serve_results.py` closes both clients); the chat's next
question then starts one with `--resume`, as before. A process found gone is
started again. One waiting held 99 MB.

Munich, cpusrv122, the same two questions of three commands in one chat: the second
question had its client in 0.0 s and its first command in 0.2 s (against 2.6 and
3.3 s), its third command done at 3.9 s against 11.0 s; one snapshot for both
questions. The first
question on that node, which had not run Claude Code before, still took 24.9 s to
start and 6.0 s for its first command. The page itself was not opened for this
check; Anna's server (job 45110467) runs the old code until it is started again.

Tests: tests/test_dashboard_chat.py 38 (the stand-in answers each question on its
stdin and says when it ended; four new: the waiting time, the limit, a process gone
while it waited, closing; the stop test and the resume test changed); 8 of 8
mutants caught; 598 with the dashboard's other files and test_assistant.

**2026-12-17: the page's overview without the modules that draw.** Anna chose the
page's load next. Measured first with `python -X importtime` on two Munich nodes
where the environment had not been read in 30 days (cpusrv11 and cpusrv12, at the
same time and with the same times, so one measurement under one load on the file
server):

- Python and `import serve_results`: 48.3 s; numpy 7.1 s, tomobear 6.5 s, zarr and
  what it imports 14.8 s (from `reports/collect.py`, which uses it in one function,
  to read a tomogram's size), pydantic 3.3 s.
- What the server's first reading imported next: 213 s for the modules that draw
  and read classification runs, 8.5 s more for `tomobear.cli`. Of it torch 140.8 s
  (`reports/sections/gallery.py`, which turns the picks' tiles, and the backends),
  scipy 13.6 s (`backends/__init__.py` imports every backend; picking →
  `pick_spacing` → `scipy.spatial`), matplotlib 10.2 s and fontTools 9.1 s
  (`reports/sections/tomogram.py`, which cuts the slabs).
- The same imports once more on those nodes: 3.8 to 4.5 s.

Changes:

- The lookups `tomobear report` finds a series' results with (`_report_artifacts`
  and the ten functions it calls) moved unchanged from `cli.py` to
  `src/tomobear/artifact_lookups.py`. `cli.py` imports them, so
  `cli._report_artifacts` and the rest are the same functions; `dashboard/data.py`
  takes them from there and does not import `tomobear.cli`.
- `scripts/serve_results.py`: `read_once` reads the overview only. Then
  `read_later`, in the same thread, imports the slabs' modules, then the picks'
  tiles' modules, then reads the classification runs, and says how long each took
  (`then in 193.5 s: the slabs' modules 17.0 s; ...`). Until then
  `ClassificationRuns.read` is clear: the listing names each run, marked `reading`,
  without reading it (the page shows "· being read"), and the revision changes
  once they are read, so the page asks again.

Munich, after the change: one server per node, from two copies of the code in the
scratch folder (the old one as cf7743f, the new one the same but for the changed
files), `--project` hiv (two series, no picks under the default label, one
classification run), `--no-chat`, the cache in the scratch folder. A client on the
node asked as a page would; times from when Python started, after the environment
was activated. Two nodes the environment had not been read on in 30 days, the new
code first, then the old, one at a time:

| | new, cpusrv48 | old, cpusrv58 |
|---|---|---|
| activating the environment | 41.6 s | 4.4 s |
| Python up, the server listening | 55.4 s | 33.5 s |
| the overview answered | 55.4 s (read in 0.2 s) | 142.7 s (read in 109.4 s: `tomobear.cli` 72.3 s, the run 37.1 s) |
| the first series, its slabs cut | 152.9 s (the request 97.5 s) | 164.8 s (the request 22.0 s) |
| the classification run read | 249.2 s | 142.7 s |

- The overview no longer waits for torch, scipy, matplotlib and `tomobear.cli`: it
  was answered 0.2 s after the server listened, against 109.4 s in the old code's
  run. That holds however warm the file server was.
- The two runs were not alike otherwise: activating the environment took 41.6 s in
  the first and 4.4 s in the second, so the file server was slower for the first or
  had the environment's files at hand for the second. Absolute times cannot be
  compared between the runs, nor with cpusrv11 and cpusrv12 (where the old first
  reading's imports took 222 s, against 109 s here).
- These runs do not show the first slabs coming earlier (152.9 s against 164.8 s,
  the new run the colder). A series request needs only the slabs' modules (checked
  on the Mac in a fresh process: matplotlib, no torch or scipy), which were in after
  17 s; it then ran while torch was imported beside it, on two CPUs. Whether that
  import slowed it, or the time went on reading the tomogram the first time, was
  not measured. The old run's 22.0 s came with every module in and the tomogram
  read before, by the new run.
- The picks' tiles were not timed: under the default label the hiv project shows no
  picks (they are labelled bin8).
- "listening after 0.2 s" in the server's log counts from its `main`, not from
  Python's start, so the imports before it (33.5 and 55.4 s here) are not in it.

Left as they are: `reports/collect.py` imports zarr at the top for one function
(14.8 s of the 48.3 s start on cpusrv11 and cpusrv12), and activating the
environment took 4.4 to 41.6 s, before any of the dashboard's code.

Tests: tests/test_dashboard.py, the reading test replaced by three (the overview in a
fresh interpreter imports none of torch, scipy, matplotlib or `tomobear.cli`; the
modules and runs after it, in order, and its line; a failure after it), one new (the
overview is let through before the pictures' modules are imported) and the link test
also checks that the runs are not read before the server serves;
tests/test_dashboard_mra.py one new (the listing and the revision before the runs are
read). 8 of 8 mutants caught, two of them only after the last two checks were added;
699 with test_cli, test_report, test_resolution, the dashboard's other files and
test_assistant.
