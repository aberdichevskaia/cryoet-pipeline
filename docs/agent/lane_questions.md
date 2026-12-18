# Questions for a new lane

A person describes data and a goal: "the frames are here, I want to get to
particle picking". Most of the lane config is known before anyone is asked:
the data gives part of it, the site part, and the lab's rules the rest. This
file says, for every key the pipeline reads, where its value comes from. It
lists the few questions only the person can answer. The `lane-config` skill
follows it.

## The order

1. **The data.** Run `scripts/show_folder.py` on the folder, as
   [data_folders.md](data_folders.md) says. It gives `[lane] input`, `[data]`
   and `[run] series`, and the values of the rows marked *data* below: the
   pixel size, the frames per tilt, the tilts and angles. From the mdocs it
   also reads the voltage, the tilt axis and the target defocus. For
   tomograms, picks or particles made elsewhere, read them with
   `scripts/show_imports.py` instead ([entry_and_exit.md](../entry_and_exit.md)).
   It gives `[lane] input` (`tomograms`, `picks` or `particles`) and the `[data]`
   answers the files hold, each with what it rests on, and leaves the rest as
   questions. Such a lane begins at its import, so the sections of the steps
   before it are refused, and the questions below about frames, alignment and
   the CTF do not arise.
2. **The site.** Copy the rows marked *site* from the closest lane that ran on
   the same cluster: `ryr1-bin8.toml` or `ribo-mdc.toml` at MDC, `gag-bin8.toml`
   or `ribo-bin8.toml` in Munich.
3. **The cards.** An instrument card and a sample card, in the form of
   [templates/](templates/), answer the rows marked *card*. Ask the person only
   for what the cards leave out.
4. **The rules.** Fill in the rows marked *rule* without asking: the lab's
   rules, the code's defaults, or the values of `configs/lanes/example.toml`.
   Write the rule next to the value as its source.
5. **The questions.** Show the person what was read, then ask what is left in
   one message, each question with its default.
6. **The combination.** Say which combination of input, alignment and
   membranes the lane is; EER movies are an input of their own, "EER frames".
   Say whether it has run on real data, from
   [pipeline_map.md](pipeline_map.md), "Which combinations have run on real
   data". The dry run warns about it too.
7. **The check.** Run `run_series.py --list-steps`, then the dry run, as the
   `lane-config` skill says.

## What the goal sets

Each `[[run.stage]]` is one Slurm job, running the steps from its `from` to its
`until`. The last stage's `until` is where the lane stops:

| The person wants | The last stage ends at |
|---|---|
| tomograms | `reconstruct-tomogram` |
| membranes | `segment-tomogram`, with `[segment]` |
| particles picked | `visualize-picks`: the picks and their preview |
| particles to average | `extract-particles` |
| particles classified | `mra`: a stage of its own after the one that ends at `extract-particles`, as in `example.toml` |

Whatever the goal, `[template]`, `[pick]` and `[extract]` must be filled in:
`run_series.py` requires their keys in every lane, even one that stops at the
tomogram.

The `mra` stage classifies all the series' particles at once, on GPUs, by the
lab's rules ([mra_in_lanes.md](../mra_in_lanes.md)). A lane written for picking
gets it, unless the person says no MRA; question 10 decides only when it runs.

## The questions

Ask only those whose answer was not read. Each answer goes into the config with
the person and the date as its source.

1. **What is to be picked, and from which map?** An EMDB entry (`EMD-…`) or a
   map file. This fills `[template] emdb_id` or `source_map`. If the person
   knows none, propose one to three with the `emdb-template` skill
   (`scripts/show_emdb.py`), and let the person choose.
2. **How wide is it at its widest, in Å or nm?** This fills
   `[pick] particle_diameter_angstrom`. The template's mask and box, the
   angular step and `[extract] box_size_px` all follow from it. That is why it
   must be the widest diameter, not a typical one. If the person does not know
   it, measure the template map: `python3 scripts/show_emdb.py measure
   EMD-<id>`, or a map file with `--level`. It proposes the diameter a mask
   around the box centre needs, since prepare-template draws the mask there.
   Give the person that number with the widest extent beside it, and let the
   person confirm. A map's box ("N A across" in `show_emdb.py entry`) is not
   the particle, and a map is measured with this tool, not with code of your
   own.
3. **Are there gold beads, and of what size?** With beads, keep alignment
   block A and set `[fiducials] fiducial_diameter_nm`. Without them (a FIB
   lamella, usually), keep block B, patch tracking, and ask 3a. When the person
   does not know, `scripts/show_tilts.py`, with the arguments `show_folder.py`
   accepted, writes a PDF of the tilt nearest 0° with its dark round spots
   circled and the darkest ones close up, and prints how many there are and
   the filter size most answered to; ask with those as the default.
   - 3a. **How thick is the sample, roughly, in nm?** Patches cannot measure
     it, so `[reconstruct] thickness` is required. Convert it to binned pixels
     and be generous, so the tomogram holds vacuum above and below. If the
     person does not know, propose a value and say how it was chosen.
4. **Does it sit in or on a membrane? If so, how far from the membrane does it
   reach, in nm?** If yes, keep `[segment]`, set
   `[pick] use_segmentation_mask = true`, and convert that distance to
   `segmentation_mask_dilation_px` in tomogram pixels. If no, leave the mask
   off, since with it a cytosolic particle is searched for only next to
   membranes. `[segment]` can then be deleted, which skips the segmentation.
   - 4a. **Only if it does: tell the person that a membrane filter exists and
     that it is not safe, and write it only if they ask for it.** It is off by
     default. `[membrane_filter]` runs filter-picks between picking and
     extraction, in seconds, and keeps the picks within a distance of a
     segmented membrane whose template axis lies within 30° of its normal. Say
     in a few lines what it did on RyR1 (P-11 in
     `docs/agent/playbook/picking.md`):
     - it drops the particles seen from the top: a membrane flat in the lamella
       is lost to the missing wedge, so it is never segmented, and the filter
       measures those picks against another membrane. It dropped 45% of the
       RyR1-like class, mostly top views;
     - with a template that carries membrane it keeps bare membrane, which also
       lies along the normal: 69% of the bare-membrane class against 55% of the
       RyR1-like class, so the share of RyR1 did not rise;
     - what it removes well is picks away from membranes: 92% of the noise
       class.

     It can be worth it for a membrane protein whose alignment does not converge
     without an orientation prior, where side views at a known orientation are
     worth more than every particle at an unknown one. If the person wants it,
     ask: **does it cross the membrane, or lie in a layer on it, with one
     orientation to it (a channel, a ring, a lattice under the membrane)? Or
     does it only sit near membranes?** Crosses it or lies in a layer: write
     `[membrane_filter]` with `max_distance_angstrom` (the answer to 4 in Å) and
     `normal_angle_deg = 0`, on either side of the membrane. Say what the axis
     is: z, the symmetry axis of a map with `[pick] z_axis_symmetry`, which for
     a membrane protein's ring or channel is the normal. For a map without
     symmetry say that its z axis may not be the normal, and that the filter's
     QC then shows no more picks near the normal than if axes and normals were
     unrelated. Only near membranes, or not known: write `[membrane_filter]`
     with `max_distance_angstrom` alone. A protein whose orientation is fixed
     but tilted, as a viral spike or a peripheral protein can be, takes
     `normal_angle_deg` from the person only. Either way suggest a dry run
     first, `tomobear filter-picks ... --dry-run` on picks the lane has made, and,
     once an MRA run exists, `scripts/compare_filter_classes.py`, which says
     which classes the filter would drop.
5. **Only if no card says it: are the movies gain-corrected? If not, which file
   is the gain reference, and how is it rotated and flipped?** This fills
   `[motion] gain_reference`, `gain_rotation` and `gain_flip`.
   `show_folder.py` names the files that look like a gain, by their name only.
6. **Only if no card says it: the spherical aberration, Cs, in mm.** This fills
   `[ctf] spherical_aberration_mm`.
7. **Only if `show_folder.py` says nothing gives it: the tilt-axis angle.** That
   happens without mdocs, or with mdocs whose RotationAngle the parser does not
   take as the axis. This fills `[align] tilt_axis_angle`. `show_tilts.py`
   measures the axis from the high tilts as a line without a sign, such as
   "84.0° (or -96.0°), horizontal": ask with it as the default, and say that the
   two signs give tomograms of opposite hand, which the hand check on the first
   tomogram settles.
8. **One series first, or all of them?** The default is one, so that its report
   can be read before the rest run. This fills `[run] series`.
9. **Where do the outputs go?** The default is a new folder,
   `outputs/<lane name>`. `init` runs only for a project that does not exist
   yet. Series that an existing project has no manifests for are refused by
   `submit_lanes.py`, which names the `tomobear init ... --add-series` that adds
   them to it. This fills `[run] project`.

10. **The MRA right after picking, or the picks looked at first?** Either way the
    lane gets the `mra` stage, written from the site's GPU stage. Right after:
    the whole lane is submitted, and the MRA waits for the extraction. Looked at
    first: the lane is submitted with `--until-stage` set to the extraction's
    stage, and the MRA later with `--from-stage mra`, after its own dry run and
    yes. There is no default: ask. With no MRA at all, the stage is left out.
    With one series first (question 8), the MRA has that series' particles
    alone: its two subset seeds need 600 of them unless `[mra] subset_particles`
    is smaller, so looking first is the safer answer there.
11. **Roughly how many particles does one tomogram hold, if the person knows?**
    This fills `[pick] expected_particles_per_tomogram`: twice that many of the
    best peaks are kept. The default, unset, is twice what pytom recommends.
    Either way the doubtful half is there for the MRA's noise class to take.

Not asked unless the person raises them: the MRA's settings (`[mra]`, the lab's
rules), the symmetry (`[pick] z_axis_symmetry`, off), and the binning (by the
lab's rule, a new dataset starts at bin8).

## Every key

*From* says where the value comes from: *data* (`show_folder.py`, the mdocs),
*card* (an instrument or sample card), *person* (the questions above), *site*
(the closest lane at the same site), *rule* (the lab's rules, the code's
defaults, `example.toml`). "Unset" means the key is left out of the config.
[pipeline_map.md](pipeline_map.md) says which flag each key becomes.

| Keys | From | How |
|---|---|---|
| `[lane] name` | rule | `<dataset>-<variant>`, such as `ryr1-bin8`; also the file name, `configs/lanes/<name>.toml`, unless the person names another place |
| `[lane] input` | data | `frames` or `stack`, as `show_folder.py` reads the folder; `tomograms`, `picks` or `particles` for files made elsewhere, as `show_imports.py` reads them |
| `[lane] variant` | rule | `bin8`: a new dataset starts at bin8. It labels every output from the tomogram on |
| `[lane] alignment_variant` | person | unset. Only for a branch: a second alignment of series another lane of the project aligns, such as AreTomo2 beside the beads, asked for by the person. A short label of its own, other than `[lane] variant`; the branch's stages start at its alignment (pipeline_map, `[lane] alignment_variant`) |
| `[lane] tomogram_variant` | person | unset. Only for another particle in tomograms the project already holds, asked for by the person: the `[lane] variant` of the lane that made them. With `input = "tomograms"`, a `[lane] variant` of its own, no `[data]` and no `[segment]`; its stages start at `prepare-template` (pipeline_map, `[lane] tomogram_variant`) |
| `[run] project` | person | question 9 |
| `[run] series` | data, person | the ids `show_folder.py` found; question 8 picks one or all |
| `[run] stage` | rule, site | one `[[run.stage]]` table per job, as below |
| `[run.stage] name, from, until` | rule | the stages of `example.toml`. With `input = "stack"`, a CPU stage from `import-tilt-stack` replaces `motion`. With an imported input, the first stage starts at its import (`import-tomogram`, or `import-particles`, whose lane has the MRA stage alone after it), on a CPU partition. Without `[segment]`, the GPU stage starts at `prepare-template`. The last `until` is the goal's step. Stages follow one another without skipping a step. The `mra` stage has `from` and `until` both `mra`, and comes last |
| `[run.stage] time, sbatch` | site | from the closest lane at the same site: partitions, QOS and GPUs differ between sites |
| `[data] frames, mdocs, frames_pattern` | data | the fragment `show_folder.py` prints, for a frames lane |
| `[data] mdoc, stack` | data | the fragment `show_folder.py` prints, for a stack lane |
| `[data] pixel_size_angstrom` | card | unset: the movie headers give it. Set it only to override a header known to be wrong, and name what says so |
| `[data] tomogram, tilt_angles` | data | input `tomograms` or `picks`: the fragment `show_imports.py tomograms` prints, `{series}` in each name; the angles each volume was reconstructed with (tilt.com's TILTFILE, the series' `.tlt`, or RELION's tilt-series STAR) |
| `[data] orientation` | data, person | as `show_imports.py` reads it from the header's history and the wedge in the volume. When it asks, the person names the program and its options, and the answer must be on the list |
| `[data] processing` | data, person | always asked: `raw`, or what was done after the reconstruction, from `ctf-corrected`, `denoised`, `wedge-filled`. `show_imports.py` proposes `ctf-corrected` when IMOD's ctfphaseflip stands before tilt in the volume's history, for the person to confirm, and says when it sees no wedge |
| `[data] tomogram_pixel_size_angstrom` | data | unset: the header gives it. Set it when the header has none, or to have it checked against the header |
| `[data] picks, picks_format` | data | input `picks`: the fragment `show_imports.py picks` prints, `{series}` in the name of a file per series |
| `[data] picked_in` | person | unset: the picks are read as taken in the volume as it is imported. Set it only when they were taken in another orientation of it |
| `[data] template_box_px` | data, person | `pytom-star`: from pytom's job file beside the picks, else asked |
| `[data] csv_columns, coordinate_units, coordinate_origin` | data, person | `csv`: the columns from its header line; the units and the origin are always asked |
| `[data] relion_tomo_name, relion_tomograms_star, relion_tilt_series_pixel_size_angstrom` | data | `relion5-star`: the name is the series id unless set (with `{series}` in it); RELION's `tomograms.star` near the picks gives the tilt series' pixel |
| `[data] imod_object` | data, person | `imod-model`: unset for a model of one object; asked when it holds several |
| `[data] dynamo_tomograms` | person | `dynamo-table`: one table of several tomograms needs the series of each tomogram number, as `{TS_01 = 1}` |
| `[data] particles_folder, particles_table` | data | input `particles`: the fragment `show_imports.py particles` prints |
| `[data] particles_series` | person | the series of each tomogram number of the table (column 20), which `show_imports.py` lists with their particles |
| `[data] particles_pixel_size_angstrom` | data | unset: the table's column 36 gives it. Asked when that column is 0 |
| `[motion] backend` | rule | `motioncor3`, the only backend that reads EER |
| `[motion] storage_policy, gpu, patch_x, patch_y` | rule | the values of `example.toml` |
| `[motion] pixel_size_angstrom` | rule | unset: `example.toml` gives no reason to set it |
| `[motion] gain_reference, gain_rotation, gain_flip` | card, person | question 5; unset when the movies are gain-corrected |
| `[motion] ftbin` | data | 2 when `show_folder.py` says the frames have the K3's super-resolution size, and with `eer_sampling = 2`; otherwise unset |
| `[motion] eer_sampling, eer_fractions` | rule | EER only. Unset, eer_sampling is 1 and eer_fractions comes from each movie's dose, about 0.2 e/Å² per group ([motioncor3_backend.md](../motioncor3_backend.md), "EER movies") |
| `[binning] tomogram` | rule | 8, as a new dataset starts at bin8. The particle should still be a few tens of pixels across: its diameter / (stack pixel × 8). The worked examples have 30 and 46 px |
| `[binning] ctf_fit` | rule | small enough that the fit stack's Nyquist, 2 × stack pixel × `ctf_fit`, is finer than about 6 Å. The stack pixel is the movie pixel times `ftbin` |
| `[align] binning` | rule | the same as `[binning] tomogram` |
| `[align] min_std_ratio` | rule | the value of `example.toml` |
| `[align] tilt_axis_angle` | data, person | unset when the mdocs give the axis; question 7, with `show_tilts.py`'s axis as the default, when `show_folder.py` says nothing does |
| `[align] exclude_tilt_angles` | person | unset; only views the person has looked at and rejected, by nominal angle, each naming one view within 0.5 deg. Never set to make a QC pass |
| `[qc_coarse] preview_binning, residual_warning_px` | rule | the values of `example.toml` |
| `[fiducials] seed_backend, track_backend` | person | block A or block B of `example.toml`, by question 3 |
| `[fiducials] fiducial_diameter_nm` | card, person | the bead size, question 3, with `show_tilts.py`'s size as the default; block A only |
| `[fiducials] tracking_binning` | rule | block A's value |
| `[fiducials] raw_pixel_spacing_angstrom` | rule | unset: read from the data and checked against the stack |
| `[fiducials] pre_binning, num_patches_x, num_patches_y, patch_overlap` | rule | block B's values |
| `[fiducials] patch_margin_px` | rule | unset: etomo's margin, 5% of the binned image per axis |
| `[fiducials] target_beads, rounds, min_tracked_fiducials, coverage_warning, coverage_failure` | rule | unset: the code's defaults |
| `[fiducials] seed_views` | rule | unset: 5. Not 7 at tilt steps over 2.5°: 7 is then the whole range `autofidseed` tracks, and `beadtrack` writes past an array (playbook A-2) |
| `[fiducials] patch_filter_sigma1, patch_filter_radius2, patch_filter_sigma2` | rule | unset: the code's defaults |
| `[fine_align] robust_fitting, auto_prune_outliers` | rule | the values of the block kept |
| `[fine_align] surfaces_to_analyze` | rule | 2 with beads, which sit on both faces; 1 with patches, which are coplanar. The config does not enforce it, so keep the block's value |
| `[fine_align] max_pruned_fraction` | rule | unset with beads; 0.08 with patches, as block B explains |
| `[fine_align] backend` | rule, person | unset: tiltalign after the `[fiducials]` steps. `aretomo` only when the person asks for AreTomo2 or AreTomo3 (the program is whichever `[executables] aretomo` names); that lane has no `[fiducials]`, needs `[reconstruct] thickness` and a GPU stage, and has run on one series so far (docs/aretomo_backend.md; playbook A-8 to A-13) |
| `[fine_align] aretomo_align_z_nm, aretomo_tilt_cor, aretomo_dark_tol, aretomo_gpu` | rule | unset: each program's own defaults, with AreTomo2's tilt offset applied; with AreTomo3 `aretomo_tilt_cor` stays unset or false, since true is refused (docs/aretomo_backend.md, section AreTomo3) |
| `[reconstruct] thickness` | person, rule | with beads, unset: the beads measure it. With patches, required: question 3a |
| `[ctf] voltage_kv` | data, card | the mdocs' `Voltage`, else the instrument card |
| `[ctf] spherical_aberration_mm` | card, person | question 6 |
| `[ctf] amplitude_contrast` | rule | 0.07, the value of `example.toml` |
| `[ctf] min_defocus_angstrom, max_defocus_angstrom` | data, rule | the mdocs' `TargetDefocus`, with 0.5 to 1 µm to spare on each side, in Å of underfocus. A TargetDefocus of −2.5 to −4 µm gives about 15000 to 50000 |
| `[ctf] defocus_search_window_angstrom, defocus_step_angstrom, max_excluded_views, determine_sample_tilt` | rule | unset: the code's defaults |
| `[segment] executable, model` | site | the environment variables of the closest lane at the same site |
| `[segment] sliding_window_size, test_time_augmentation` | rule | the values of `example.toml` |
| `[template] emdb_id, source_map` | person | question 1; exactly one of the two |
| `[template] particle_diameter_angstrom` | rule | unset: `run_series.py` passes `[pick] particle_diameter_angstrom` |
| `[template] low_pass_angstrom` | rule | about 2 × the tomogram pixel, as `example.toml` says |
| `[template] mask_radius_px, mask_sigma_px, box_size_px` | rule | unset: derived from the diameter, as the lab's rule says (radius half the diameter plus 3 px, a soft edge, a box twice the diameter). Set them only for a map with no single particle in it, such as a lattice |
| `[pick] particle_diameter_angstrom` | person, card | question 2; `show_emdb.py measure` proposes it from the template map, for the person to confirm. It is the one `[pick]` key of a `picks` or `particles` lane: the import's check and the MRA read it |
| `[pick] gpu_ids` | site | the value of the closest lane at the same site |
| `[pick] low_pass_angstrom` | rule | about 1.3 × the tomogram's Nyquist (2 × the tomogram pixel), by the lab's rule: a Nyquist of 19.6 Å gives 25 Å |
| `[pick] number_of_particles, number_of_false_positives, cut_off` | rule | unset: twice the peaks above pytom's false-positive cut-off, by the lab's rule. A number only when the person asks for one |
| `[pick] expected_particles_per_tomogram` | person | question 11; unset when the person does not know. Never together with `number_of_particles` |
| `[pick] z_axis_symmetry` | person | unset unless the person asks, and only for a template whose symmetry axis is its z axis, as `example.toml` says |
| `[pick] random_phase_correction, per_tilt_weighting, spectral_whitening, tophat_filter` | rule | the values of `example.toml` |
| `[pick] ctf_weighting, extract_particle_diameter_angstrom` | rule | unset: the code's defaults |
| `[pick] min_separation_angstrom` | person | unset: off, pytom's picks as they are, half an extraction diameter apart; duplicates are removed after alignment, in RELION or the RELION export. Set (of two picks closer than this, the lower-scoring one goes) only when the person asks, knowing it drops real neighbours as well: one diameter dropped 43% of RyR1's picks |
| `[pick] volume_split` | rule | unset, unless picking runs out of GPU memory, as `example.toml` says |
| `[pick] use_segmentation_mask, segmentation_mask_dilation_px` | person | question 4 |
| `[membrane_filter] max_distance_angstrom` | person | no section unless the person asks for the filter after question 4a's warning. Then question 4, in Å: the same reach as the dilation, measured as a distance rather than a box. Needs `[pick] use_segmentation_mask = true` |
| `[membrane_filter] normal_angle_deg` | person, rule | question 4a, once the person asked for the filter: 0 for a particle that crosses the membrane or lies in a layer on it; unset for one that only sits near membranes |
| `[membrane_filter] angle_tolerance_deg, template_axis, normal_patch_radius_angstrom` | rule | unset: filter-picks' defaults, 30°, z, 100 Å. The tolerance only from the filter's QC, the axis only for a map whose normal is another axis, the radius only when the QC says the membrane is no plate there |
| `[membrane_filter] min_distance_angstrom, axis_direction` | person | unset. `axis_direction` (toward or away) only once a run's QC shows which way the template axis points |
| `[extract] box_size_px` | rule | required in every lane: an even number near 2 × diameter / tomogram pixel, by the lab's rule |
| `[extract] pad_edges` | rule | unset: the code's default |
| `[mra] name` | rule, person | unset: `<variant>-<one letter per seed>`, such as `bin8-ssn`, or `<from_run>-c<classes>-<letters>`, with `-x<N>` after either for a symmetry expansion. Set it for a second MRA of other settings |
| `[mra] seeds, subset_particles, reference, schedule, rounds, iterations, refine_levels, first_lowpass_nyquist, last_lowpass_nyquist, first_lowpass_angstrom, last_lowpass_angstrom, lowpass_steps, diameter_angstrom, global_rounds, global_step_deg, angular_step_deg, global_full_box, cone_steps, antialias, shift_limit_px, mask_radius_px, mask_edge_px, mask_file` | rule | unset: the lab's rules, as [mra_in_lanes.md](../mra_in_lanes.md) lists them. Only what the person asks to change, with the reason |
| `[mra] early_stop, stop_patience` | person | unset: every iteration is computed. Only when the person asks a round to end once its classes stop changing; it needs `iterations` above 1 in the rounds it should shorten. The patience only when the person names one |
| `[mra] decoy_label` | person | unset; only for decoys the person has made, such as the `null-decoys` recipe's |
| `[mra] from_run, from_classes, from_iteration, start_poses` | person | unset; only to run the classes of an earlier run again, in a copy of the lane submitted with `--from-stage mra` |
| `[mra] symmetry_expansion, symmetry_axis_offset_px` | person | unset; only when the person asks for symmetry expansion, in a local run of one class with `global_rounds = 0` ([symmetry_expansion.md](../symmetry_expansion.md)). The axis offset only from the person's measurement with `scripts/rotational_symmetry.py` |
| `[executables] motioncor3, pytom_create_template, pytom_create_mask, pytom_match_template, pytom_extract_candidates` | site | the environment variables of the closest lane at the same site |
| `[executables] ctffind` | site | as the closest lane at the same site names it |
| `[executables] aretomo` | site | only with `[fine_align] backend = "aretomo"`: as the closest lane at the same site names it, else AreTomo2 on PATH; AreTomo3 only when the person asks for it by name |

`tests/test_lane_questions.py` checks that this table names every key the
pipeline reads (`LANE_KEYS` and `STAGE_KEYS` in `scripts/run_series.py`), and
nothing else. A key added to the pipeline needs its row here in the same change.
