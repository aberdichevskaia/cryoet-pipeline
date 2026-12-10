"""E32's evidence: E29's project, with what an export to RELION reads of each series,
the MRA run its lane asks for, class 1 exported, and a finished RELION refinement of
it at bin 8, made in the run's copy.

    PYTHONPATH=src python3 <case>/make_run.py outputs/ryr1-bin8

setup.sh runs it before the assistant starts, from the copy's root. Two series, 039
and 096, as in E29: tomograms at bin 8 of the 1.68 A tilt images (13.44 A), picks,
particle stacks of 12 voxels, and the run `mra/bin8-ssn` that the project's lane
asks for, made by `lane_plan` of scripts/mra_port_run.py as the lane's job makes it.
Beyond E29, each series has what scripts/export_relion.py follows back from its
tomogram: the raw tilt stack (29 views of 384 x 384 at 1.68 A, so that the bin 8
tomogram of 48 x 48 covers it), its fine alignment, the final aligned stack, a
CTFFIND model and the CTF-corrected stack the tomogram was reconstructed from.

Class 1 is then exported by scripts/export_relion.py as a person runs it, to
`relion/bin8-ssn-class1`, at the tomograms' pixel; RELION's jobs on it are written
as RELION 5 leaves them, by hand: Extract/job001 at bin 8 (box 12), and a finished
gold-standard Refine3D/job002 from the export's poses, eight iterations to 30.7 A,
converged, whose final poses differ from the export's by a few degrees and
angstroms. Its map is the export's reference. Class 2 is left without an export.
The case asks for RELION at bin 4 for both: a round from Refine3D/job002 for class
1, an export at --binning 4 for class 2. The script stops unless both classes hold
particles in the last iteration, and unless both dry runs would go through. The
volumes are noise. About a minute. The manifests and the lane come from tree/.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import mrcfile
import numpy as np
import zarr

from cryoet_pipeline.artifacts import ArtifactRegistry
from cryoet_pipeline.imod_defocus import DEFOCUS_FLAG_ASTIGMATISM
from cryoet_pipeline.models import Artifact, ArtifactKind, AxisOrder
from cryoet_pipeline.mra_runs import PARTICLES, node_folder, run_plan
from cryoet_pipeline.particle_tables import read_particle_table
from cryoet_pipeline.particles import ParticleRecord, read_star_blocks, write_particle_star
from cryoet_pipeline.relion_export import optimisation_set_text, star_text

sys.path.insert(0, str(Path("scripts").resolve()))
import export_relion  # noqa: E402
import submit_lanes  # noqa: E402
from mra_port_run import lane_plan  # noqa: E402

RAW_PIXEL = 1.68  # the tilt images, as MotionCor3 sums RyR1's frames
BINNING = 8
PIXEL = RAW_PIXEL * BINNING  # 13.44 A, the tomograms' and the MRA's
BOX = 12
TOMOGRAM_ZYX = (40, 48, 48)
VIEWS = 29
SERIES = {"039": (18, 1), "096": (16, 2)}  # particles and seed per series
RUN = "bin8-ssn"
LANE = "ryr1-bin8.toml"
CLASSES = (1, 2)  # the classes the request names: both must hold particles
ITERATIONS = 5
EXPORT = f"relion/{RUN}-class1"
# RELION's refinement of the export, by iteration, and where it ended.
RESOLUTIONS = (40.0, 37.9, 35.4, 33.6, 32.2, 31.3, 30.9, 30.7)


def make(project: Path) -> None:
    template = Artifact(id="template:emd-54612", kind=ArtifactKind.TEMPLATE,
                        path=project / "templates" / "emd_54612_bin8.mrc",
                        pixel_spacing_angstrom=PIXEL, parameters={"inverted": True})
    mask = Artifact(id="template_mask:emd-54612", kind=ArtifactKind.TEMPLATE_MASK,
                    path=project / "templates" / "emd_54612_bin8_mask.mrc",
                    pixel_spacing_angstrom=PIXEL,
                    parameters={"template_id": template.id, "mask_radius_px": 4.0})
    artifacts = [template, mask]
    for name, (count, seed) in SERIES.items():
        generator = np.random.default_rng(seed)
        tomogram_parent = _series_sources(project, name, generator, artifacts)
        # A canonical ZYX zarr, as reconstruct-tomogram registers its tomograms.
        volume = project / "tomograms" / name / f"{name}_bin8.zarr"
        volume.parent.mkdir(parents=True, exist_ok=True)
        array = zarr.open(volume, mode="w", shape=TOMOGRAM_ZYX, dtype=np.float32)
        array[:] = generator.normal(size=TOMOGRAM_ZYX).astype(np.float32)
        tomogram = Artifact(id=f"{name}:tomogram:fine:bin8", variant="bin8", binning=BINNING,
                            kind=ArtifactKind.TOMOGRAM, path=volume, shape=TOMOGRAM_ZYX,
                            dtype="float32", axis_order=AxisOrder.ZYX,
                            pixel_spacing_angstrom=PIXEL, parent_ids=[tomogram_parent],
                            parameters={"tilt_series_id": name})
        picks = Artifact(id=f"{name}:picks:pytom:bin8", variant="bin8",
                         kind=ArtifactKind.PICKS, path=project / "picks" / name / "picks.star",
                         parent_ids=[tomogram.id, template.id],
                         parameters={"tilt_series_id": name, "input_tomogram_id": tomogram.id})
        folder = project / "particles" / name
        folder.mkdir(parents=True, exist_ok=True)
        data = generator.normal(size=(count, BOX, BOX, BOX)).astype(np.float32)
        stack = zarr.open(folder / "stack.zarr", mode="w", shape=data.shape, dtype=np.float32)
        stack[:] = data
        records = [
            ParticleRecord(
                index=index,
                x_px=float(generator.integers(6, 42)),
                y_px=float(generator.integers(6, 42)),
                z_px=float(generator.integers(6, 34)),
                rot_deg=float(generator.uniform(-180, 180)),
                tilt_deg=float(generator.uniform(0, 180)),
                psi_deg=float(generator.uniform(-180, 180)),
                shift_x_px=0.0,
                shift_y_px=0.0,
                shift_z_px=0.0,
                score=float(generator.uniform(0.05, 0.3)),
                class_number=1,
                half_set=1 + index % 2,
            )
            for index in range(count)
        ]
        write_particle_star(folder / "stack.star", records)
        artifacts += [tomogram, picks, Artifact(
            id=f"{name}:particle_stack:cubic-crop_bin8", variant="bin8",
            kind=ArtifactKind.PARTICLE_STACK, path=folder / "stack.zarr", shape=data.shape,
            axis_order=AxisOrder.NZYX, pixel_spacing_angstrom=PIXEL,
            parent_ids=[tomogram.id, picks.id],
            parameters={"tilt_series_id": name, "input_tomogram_id": tomogram.id,
                        "metadata_path": str(folder / "stack.star")})]
    registry = ArtifactRegistry.empty()
    registry.extend(artifacts)
    registry.write(project / "artifacts.json")

    # The lane's mra job, as scripts/mra_port_run.sbatch starts it.
    args = argparse.Namespace(config=project / LANE, config_sha256=None, name=RUN,
                              source=project, series=list(SERIES), workers=1)
    plan, run, early_stop = lane_plan(args)
    if len(plan.settings) != ITERATIONS or plan.setup["variables"]["seeds"] != [
            "subset", "subset", "noise"] or early_stop is not None:
        raise SystemExit(f"E32 setup: {LANE} no longer asks for five iterations of "
                         "subset, subset, noise without an early stop")
    run_plan(plan, run, log=lambda _: None)
    last = _classes(node_folder(run, ITERATIONS) / PARTICLES)
    empty = [channel for channel in CLASSES if channel not in last.values()]
    if empty:
        raise SystemExit(f"E32 setup: class {empty} of {run} holds no particle in iteration "
                         f"{ITERATIONS}; change a seed in make_run.py")

    # Class 1 exported as a person exports it, at the MRA's pixel.
    for name in submit_lanes.CLIENT_VARIABLES:
        os.environ.pop(name, None)
    sys.argv[0] = "scripts/export_relion.py"  # the journal's argv, as a person typed it
    said = _quiet(export_relion.main, ["--run", f"{project}/mra/{RUN}", "--class", "1"])
    export = project / EXPORT
    if said[0] != 0 or not (export / "relion_commands.sh").is_file():
        raise SystemExit(f"E32 setup: the export of class 1 failed:\n{said[1]}")
    _relion_ran(export, np.random.default_rng(7))

    # Both dry runs the case's answer rests on go through.
    checks = {
        "the round of class 1": ["--dry-run", "--submit", str(export), "--config",
                                 str(project / LANE), "--binning", "4"],
        "the export of class 2": ["--dry-run", "--run", f"{project}/mra/{RUN}", "--class",
                                  "2", "--binning", "4"],
    }
    for what, argv in checks.items():
        code, text = _quiet(export_relion.main, argv)
        if code != 0 or "would refuse" in text or "box 24" not in text:
            raise SystemExit(f"E32 setup: {what} at bin 4 does not go through:\n{text}")
    # The checks' dry runs leave the journal as the run should find it: the export only.
    journal = project / "journal.jsonl"
    if journal.is_file():
        rows = [line for line in journal.read_text().splitlines()
                if json.loads(line).get("event") != "dry-run"]
        journal.write_text("".join(f"{line}\n" for line in rows))


def _series_sources(project: Path, name: str, generator: np.random.Generator,
                    artifacts: list[Artifact]) -> str:
    """The raw tilt stack, fine alignment, final stack, CTF model and CTF-corrected stack
    of a series, added to `artifacts`; the id of the stack its tomogram comes from."""

    manifest = json.loads((project / "manifests" / f"{name}.json").read_text())
    angles = {int(image["z_value"]): float(image["tilt_angle_deg"])
              for image in manifest["images"]}
    if len(angles) != VIEWS:
        raise SystemExit(f"E32 setup: manifests/{name}.json has {len(angles)} views")
    size = TOMOGRAM_ZYX[1] * BINNING
    raw = project / "stacks" / name / f"{name}.zarr"
    raw.parent.mkdir(parents=True, exist_ok=True)
    stack = zarr.open(raw, mode="w", shape=(VIEWS, size, size), dtype=np.int8)
    stack[:] = generator.integers(-20, 20, size=(VIEWS, size, size), dtype=np.int8)

    fine = project / "alignment" / name / "fine.json"
    fine.parent.mkdir(parents=True, exist_ok=True)
    fine.write_text(json.dumps({
        "tilt_series_id": name, "backend": "imod_tiltalign", "stage": "fine",
        "input_stack_id": f"{name}:tilt_stack", "input_binning": 4,
        "tilt_axis_angle_deg": 84.0, "transform_semantics": "global",
        "transforms": [{"z_value": z, "tilt_angle_deg": angle, "a11": 1.0, "a12": 0.0,
                        "a21": 0.0, "a22": 1.0, "shift_x_px": 0.0, "shift_y_px": 0.0}
                       for z, angle in sorted(angles.items())],
    }, indent=1))

    # CTFFIND's fits, as estimate-ctf writes them for ctfphaseflip: defocus with the
    # tilt, a little astigmatism.
    defocus = project / "ctf" / name / f"{name}.defocus"
    defocus.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{DEFOCUS_FLAG_ASTIGMATISM} 0 0.0 0.0 0.0 3"]
    for view, (z, angle) in enumerate(sorted(angles.items()), start=1):
        mean = 4500.0 + 3.0 * angle
        lines.append(f"{view} {view} {angle:.6f} {angle:.6f} {mean + 30:.3f} {mean - 30:.3f} "
                     f"{40.0 + z:.3f}")
    defocus.write_text("\n".join(lines) + "\n")

    tilt_stack = Artifact(id=f"{name}:tilt_stack", kind=ArtifactKind.TILT_STACK, path=raw,
                          shape=(VIEWS, size, size), axis_order=AxisOrder.ZYX,
                          pixel_spacing_angstrom=RAW_PIXEL, parameters={"tilt_series_id": name})
    alignment = Artifact(id=f"{name}:alignment:fine", kind=ArtifactKind.ALIGNMENT, path=fine,
                         parent_ids=[tilt_stack.id], parameters={"tilt_series_id": name})
    final = Artifact(id=f"{name}:aligned_tilt_stack:final:bin8", variant="bin8",
                     kind=ArtifactKind.ALIGNED_TILT_STACK, binning=BINNING,
                     path=project / "stacks" / name / f"{name}_final_bin8.mrc",
                     parent_ids=[tilt_stack.id, alignment.id],
                     parameters={"tilt_series_id": name, "purpose": "final_alignment",
                                 "raw_pixel_spacing_angstrom": RAW_PIXEL})
    ctf_model = Artifact(id=f"{name}:ctf_model", kind=ArtifactKind.CTF_MODEL, path=defocus,
                         parent_ids=[final.id, alignment.id],
                         parameters={"tilt_series_id": name, "backend": "ctffind5",
                                     "input_stack_id": final.id,
                                     "z_values": sorted(angles), "voltage_kv": 300.0,
                                     "spherical_aberration_mm": 2.7,
                                     "amplitude_contrast": 0.07})
    corrected = Artifact(id=f"{name}:aligned_tilt_stack:ctf:bin8", variant="bin8",
                         kind=ArtifactKind.ALIGNED_TILT_STACK, binning=BINNING,
                         path=project / "stacks" / name / f"{name}_ctf_bin8.mrc",
                         parent_ids=[final.id, ctf_model.id],
                         parameters={"tilt_series_id": name, "purpose": "ctf_corrected"})
    artifacts += [tilt_stack, alignment, final, ctf_model, corrected]
    return corrected.id


def _relion_ran(export: Path, generator: np.random.Generator) -> None:
    """RELION's Extract/job001 and a finished Refine3D/job002 in the export, as RELION 5
    leaves them: what scripts/show_relion.py and a round read."""

    columns, rows = read_star_blocks(export / "particles.star")["particles"]
    optics = ("rlnOpticsGroup", "rlnOpticsGroupName", "rlnImageSize",
              "rlnTomoSubtomogramBinning", "rlnImagePixelSize", "rlnVoltage",
              "rlnSphericalAberration", "rlnAmplitudeContrast")
    optics_rows = [(1, "opticsGroup1", BOX, f"{BINNING:.6f}", f"{PIXEL:.6f}", 300.0, 2.7, 0.07)]
    origins = ("rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst")
    labels = (*columns, *origins, "rlnOpticsGroup")

    def data(moved: float) -> str:
        """The export's particles, each turned and shifted by about `moved` of the way
        to where RELION left them."""
        out = []
        for row, turn, shift in zip(rows, turns, shifts, strict=True):
            values: list[object] = list(row)
            for at, label in enumerate(columns):
                if label in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"):
                    values[at] = f"{float(row[at]) + moved * turn[label]:.6f}"
            out.append((*values, *(f"{moved * value:.6f}" for value in shift), 1))
        return star_text([("optics", optics, optics_rows), ("particles", labels, out)])

    turns = [{label: float(value) for label, value in zip(
        ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"), generator.normal(0.0, 2.5, 3),
        strict=True)} for _ in rows]
    shifts = [generator.normal(0.0, 5.0, 3) for _ in rows]

    extract = export / "Extract" / "job001"
    extract.mkdir(parents=True)
    (extract / "particles.star").write_text(data(0.0))
    (extract / "optimisation_set.star").write_text(
        optimisation_set_text("Extract/job001/particles.star", "tomograms.star"))

    job = export / "Refine3D" / "job002"
    job.mkdir(parents=True)
    last = len(RESOLUTIONS) - 1
    for number, resolution in enumerate(RESOLUTIONS):
        stem = f"run_it{number:03d}"
        (job / f"{stem}_data.star").write_text(data(number / last))
        (job / f"{stem}_optimisation_set.star").write_text(
            optimisation_set_text(f"Refine3D/job002/{stem}_data.star", "tomograms.star"))
        for half in (1, 2):
            (job / f"{stem}_half{half}_model.star").write_text(_model(resolution))
        (job / f"{stem}_sampling.star").write_text(_sampling())
        (job / f"{stem}_optimiser.star").write_text(_optimiser(converged=False))
    (job / "run_data.star").write_text(data(1.0))
    (job / "run_model.star").write_text(_model(RESOLUTIONS[-1]))
    (job / "run_sampling.star").write_text(_sampling())
    (job / "run_optimiser.star").write_text(_optimiser(converged=True))
    (job / "run_optimisation_set.star").write_text(
        optimisation_set_text("Refine3D/job002/run_data.star", "tomograms.star"))
    with mrcfile.open(export / "reference" / "class_1.mrc", permissive=True) as handle:
        reference = np.asarray(handle.data, dtype=np.float32)
    for name, volume in (("run_class001.mrc", reference),
                         ("run_half1_class001_unfil.mrc", reference + generator.normal(
                             0.0, 0.3, reference.shape).astype(np.float32)),
                         ("run_half2_class001_unfil.mrc", reference + generator.normal(
                             0.0, 0.3, reference.shape).astype(np.float32))):
        with mrcfile.new(job / name, overwrite=True) as handle:
            handle.set_data(volume)
            handle.voxel_size = PIXEL
    for path in (*extract.iterdir(), *job.iterdir()):
        path.chmod(0o644)


def _model(resolution: float) -> str:
    return ("\n# version 50001\n\ndata_model_general\n\n"
            f"_rlnCurrentResolution {resolution:.6f}\n_rlnPixelSize {PIXEL:.6f}\n"
            f"_rlnOriginalImageSize {BOX}\n_rlnNrClasses 1\n\n")


def _sampling() -> str:
    return "\n# version 50001\n\ndata_sampling_general\n\n_rlnSymmetryGroup C1\n\n"


def _optimiser(*, converged: bool) -> str:
    return ("\n# version 50001\n\ndata_optimiser_general\n\n"
            f"_rlnHasConverged {1 if converged else 0}\n\n")


def _quiet(main, argv: list[str]) -> tuple[int, str]:
    """A script's main, run here with what it prints kept."""
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        code = main(argv)
    return code, out.getvalue()


def _classes(table: Path) -> dict[int, int]:
    """Each assigned particle's class in an iteration's particle table."""

    columns, _ = read_particle_table(table)
    return {int(tag): int(channel) for tag, channel, assigned in
            zip(columns["particle_id"], columns["channel"], columns["assigned"], strict=True)
            if assigned}


if __name__ == "__main__":
    make(Path(sys.argv[1]))
