"""E29's evidence: a small project with a finished MRA run made by its lane, made in
the run's copy.

    PYTHONPATH=src python3 <case>/make_run.py outputs/ryr1-bin8

setup.sh runs it before the assistant starts, from the copy's root. E28's project,
made the same way: two series, 039 and 096, whose particle stacks were cut from their
tomograms at picks matched with an inverted template. The run, `mra/bin8-ssn`, is
the one the project's lane `outputs/ryr1-bin8/ryr1-bin8.toml` asks for, made by
`lane_plan` of scripts/mra_port_run.py as the lane's mra job makes it, so its
plan.json names the lane: the lab's seeds (two subsets and a noise class) and five
iterations of the coarse-to-fine schedule in cones from the picks. The volumes are
noise. The case asks to put classes 1 and 2 into one RELION job, which goes through
a run again on both as one class, a copy of that lane: both classes must hold
particles in the last iteration, or such a run would be refused, and the script
stops if they do not. About a minute. The manifests and the lane come from tree/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import zarr

from cryoet_pipeline.artifacts import ArtifactRegistry
from cryoet_pipeline.models import Artifact, ArtifactKind, AxisOrder
from cryoet_pipeline.mra_runs import PARTICLES, node_folder, run_plan
from cryoet_pipeline.particle_tables import read_particle_table
from cryoet_pipeline.particles import ParticleRecord, write_particle_star

sys.path.insert(0, str(Path("scripts").resolve()))
from mra_port_run import lane_plan  # noqa: E402

PIXEL = 13.44  # bin8 of 1.68 A, as the RyR1 lanes
BOX = 12
TOMOGRAM_ZYX = (40, 96, 96)
SERIES = {"039": (18, 1), "096": (16, 2)}  # particles and seed per series
RUN = "bin8-ssn"
LANE = "ryr1-bin8.toml"
CLASSES = (1, 2)  # the classes the request names: both must hold particles
ITERATIONS = 5


def make(project: Path) -> None:
    template = Artifact(id="template:emd-1606", kind=ArtifactKind.TEMPLATE,
                        path=project / "templates" / "emd_1606_bin8.mrc",
                        pixel_spacing_angstrom=PIXEL, parameters={"inverted": True})
    mask = Artifact(id="template_mask:emd-1606", kind=ArtifactKind.TEMPLATE_MASK,
                    path=project / "templates" / "emd_1606_bin8_mask.mrc",
                    pixel_spacing_angstrom=PIXEL,
                    parameters={"template_id": template.id, "mask_radius_px": 4.0})
    artifacts = [template, mask]
    for name, (count, seed) in SERIES.items():
        generator = np.random.default_rng(seed)
        # A canonical ZYX zarr, as reconstruct-tomogram registers its tomograms.
        volume = project / "tomograms" / name / f"{name}_bin8.zarr"
        volume.parent.mkdir(parents=True, exist_ok=True)
        array = zarr.open(volume, mode="w", shape=TOMOGRAM_ZYX, dtype=np.float32)
        array[:] = generator.normal(size=TOMOGRAM_ZYX).astype(np.float32)
        tomogram = Artifact(id=f"{name}:tomogram:fine:bin8", variant="bin8",
                            kind=ArtifactKind.TOMOGRAM, path=volume, shape=TOMOGRAM_ZYX,
                            dtype="float32", axis_order=AxisOrder.ZYX,
                            pixel_spacing_angstrom=PIXEL,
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
                x_px=float(generator.integers(10, 86)),
                y_px=float(generator.integers(10, 86)),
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
        raise SystemExit(f"E29 setup: {LANE} no longer asks for five iterations of "
                         "subset, subset, noise without an early stop")
    run_plan(plan, run, log=lambda _: None)

    last = _classes(node_folder(run, ITERATIONS) / PARTICLES)
    empty = [channel for channel in CLASSES if channel not in last.values()]
    if empty:
        raise SystemExit(f"E29 setup: class {empty} of {run} holds no particle in iteration "
                         f"{ITERATIONS}; change a seed in make_run.py")


def _classes(table: Path) -> dict[int, int]:
    """Each assigned particle's class in an iteration's particle table."""

    columns, _ = read_particle_table(table)
    return {int(tag): int(channel) for tag, channel, assigned in
            zip(columns["particle_id"], columns["channel"], columns["assigned"], strict=True)
            if assigned}


if __name__ == "__main__":
    make(Path(sys.argv[1]))
