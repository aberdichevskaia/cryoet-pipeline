"""Classes of an MRA run over their tomograms, for ChimeraX and for 3dmod.

`visualize-picks` shows what a search found. After an MRA run the question is
about one class, or a few side by side: where their particles lie, whether they
sit on the membrane, and whether the orientations the run settled on make
sense. This writes, for each tomogram the chosen classes have particles in, what
`visualize-picks` writes for picks (`picks_visualization`, whose module
docstring holds the coordinate conventions of both viewers), with each class's
particles where the run's iteration put them, each drawn in ArtiaX as its own
class average, and one IMOD model with an object for each class.

Where a particle is. The run records each particle's pick and, per iteration, a
Dynamo pose about the box centre N/2: angles and a shift in box voxels. The
reference's voxel N/2 then lies in the tomogram at the corner extraction cut the
box at, plus N/2, plus the shift (`relion_export.particle_centre`, the position
the RELION export writes too). ArtiaX puts a map attached to a particle list
with its origin at -N/2 voxels (`ParticleList.attach_display_model`, ArtiaX
0.7.0), so the same voxel N/2 of the class average lands on the particle's
coordinate and nothing is added for the box centre.

How it is turned. The STAR carries RELION's rlnAngleRot/Tilt/Psi in the
pipeline's own frame: the rotation A = M^T that takes the reference into the
particle's box (`dynamo_search.dynamo_to_native`), as `rotations.
matrix_to_relion_euler` writes it. That is the inverse of the turn extraction
makes from a pick's angles (`relion_export.extraction_pose`), so a class average
is drawn at its particles' poses in the frame the picks' template is drawn in.
The tomogram is the canonical volume, not mirrored, so no mirror either: that
one belongs to the RELION export, whose RELION works in IMOD's standard frame.

Which way up the density is. A class average has the tomogram's contrast, and
ChimeraX contours the high tail, so a tomogram with dark particles needs its
average's sign flipped, as `visualize-picks` flips an inverted template. Whether
it has them comes from the template the picks were matched with: an inverted
template was inverted to match dark particles. Without a template in the
particles' lineage the average is written as it is, and the script says so.

The particles are the members `read_run_class` gives the RELION export: decoys
left out, poses of the chosen iteration (the run's last finished by default).
Symmetry-expanded runs are refused: their particles are copies, which the
registry does not trace.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cryoet_pipeline.artifacts import ArtifactRegistry
from cryoet_pipeline.backends.alignment import (
    CommandRunner,
    imod_environment,
    resolve_imod_executable,
    run_command,
)
from cryoet_pipeline.backends.command_log import write_command_log
from cryoet_pipeline.backends.dynamo_search import euler_matrix
from cryoet_pipeline.backends.protocols import BackendContext
from cryoet_pipeline.models import Artifact, ArtifactKind
from cryoet_pipeline.picks_visualization import (
    CHIMERAX_STAR_FORMAT,
    CLASSES_RECORD,
    IMOD_XY_VOXEL_CENTRE_OFFSET,
    SphereRadius,
    _VolumeStatistics,
    _write_tomogram_mrc,
    write_volume_mrc,
)
from cryoet_pipeline.relion_export import RunClass, particle_centre, read_run_class, star_text
from cryoet_pipeline.rotations import matrix_to_relion_euler

CLASS_COLOURS: tuple[tuple[int, int, int], ...] = (
    (230, 159, 0),
    (86, 180, 233),
    (0, 158, 115),
    (240, 228, 66),
    (0, 114, 178),
    (213, 94, 0),
    (204, 121, 167),
)
"""One colour per chosen class, in the order the classes were given: the
Okabe-Ito colours, told apart with the common colour-vision deficiencies. The
same class has the same colour in every tomogram of one export."""

STAR_LABELS = (
    "rlnCoordinateX",
    "rlnCoordinateY",
    "rlnCoordinateZ",
    "rlnAngleRot",
    "rlnAngleTilt",
    "rlnAnglePsi",
    "rlnClassNumber",
    "mraTag",
    "mraCrossCorrelation",
)
"""RELION 3.1 coordinates in tomogram voxels, as pytom's picks have them, so the
script opens them exactly as visualize-picks opens picks. ArtiaX keeps a column it
does not know as a particle attribute, as it keeps pytom's rlnLCCmax, so the run's
tag and the iteration's correlation can colour or label particles there."""

_VOXEL_TOLERANCE = 1e-3
"""Relative: the run's pixel and the tomogram's voxel are one number from one record."""


@dataclass(frozen=True)
class ClassParticle:
    """One particle of a class, as the export writes it."""

    tag: int
    centre_xyz: tuple[float, float, float]  # canonical tomogram voxels, zero-based
    angles_deg: tuple[float, float, float]  # RELION rot, tilt, psi in the pipeline's frame
    cc: float


@dataclass(frozen=True)
class SeriesClasses:
    """The chosen classes' particles in one tomogram."""

    series: str
    tomogram: Artifact
    segmentation: Artifact | None
    particles: dict[int, tuple[ClassParticle, ...]]  # class -> its particles here, by tag


@dataclass(frozen=True)
class ChosenClasses:
    """Classes of one iteration of an MRA run, with what drawing them needs."""

    run: Path
    project: Path
    iteration: int
    classes: tuple[int, ...]
    box: int
    pixel_angstrom: float
    averages: dict[int, np.ndarray]
    sizes: dict[int, int]  # particles of each class, decoys left out
    decoys_left_out: dict[int, int]
    series: tuple[SeriesClasses, ...]
    negate: bool | None  # None: nothing recorded the tomograms' contrast
    sign_source: str
    template_mask: Artifact | None
    record_fingerprints: dict[int, dict[str, str]]

    @property
    def name(self) -> str:
        """The export folder's name: the run, its iteration and the classes."""

        classes = "+".join(str(channel) for channel in self.classes)
        return f"{self.run.name}-ite{self.iteration}-class{classes}"


@dataclass(frozen=True)
class ClassesVisualization:
    """Files written for one tomogram's classes."""

    series: str
    directory: Path
    tomogram_path: Path
    star_paths: dict[int, Path]
    average_paths: dict[int, Path]
    chimerax_script_path: Path
    imod_points_path: Path
    imod_model_path: Path
    imod_log_path: Path
    counts: dict[int, int]
    segmentation_path: Path | None = None


def relion_angles(dynamo_angles_deg: Sequence[float]) -> tuple[float, float, float]:
    """RELION's (rot, tilt, psi) of a Dynamo pose, in the same frame: the rotation
    A = M^T that takes the reference into the particle (module docstring)."""

    # dynamo_search is untyped; euler_matrix returns Dynamo's 3 x 3 float matrix M.
    matrix: np.ndarray = euler_matrix(np.asarray(dynamo_angles_deg, dtype=float))  # type: ignore[no-untyped-call]
    return matrix_to_relion_euler(matrix.T)


def _symmetry_expanded(run: Path) -> bool:
    plan = run / "plan.json"
    if not plan.is_file():
        return False
    document = json.loads(plan.read_text())
    variables = (document.get("setup") or {}).get("variables") or {}
    return bool(variables.get("symmetry_expansion"))


def _tomogram_of_stack(registry: ArtifactRegistry, stack_id: str) -> Artifact:
    """The volume a stack was cut from: its one tomogram parent, as extraction records it."""

    try:
        stack = registry.get(stack_id)
    except KeyError as exc:
        raise ValueError(f"particle stack {stack_id} is not in the registry") from exc
    parents = [registry.get(parent) for parent in stack.parent_ids]
    volumes = [
        parent
        for parent in parents
        if parent.kind in {ArtifactKind.TOMOGRAM, ArtifactKind.DENOISED_TOMOGRAM}
    ]
    if len(volumes) != 1:
        raise ValueError(f"particle stack {stack_id} has {len(volumes)} tomograms as parents")
    return volumes[0]


def _contrast(
    registry: ArtifactRegistry, stack_ids: Sequence[str]
) -> tuple[bool | None, str, Artifact | None]:
    """Whether to flip the averages, why, and the template mask a sphere radius can
    come from: from the templates in the stacks' lineage (module docstring)."""

    templates: dict[str, Artifact] = {}
    for stack_id in stack_ids:
        for template in registry.ancestors_of_kind(stack_id, ArtifactKind.TEMPLATE):
            templates[template.id] = template
    masks_of: dict[str, list[Artifact]] = {template_id: [] for template_id in templates}
    for artifact in registry.by_kind(ArtifactKind.TEMPLATE_MASK):
        template_id = artifact.parameters.get("template_id")
        if template_id in masks_of:
            masks_of[template_id].append(artifact)
    mask = _common_mask(masks_of)
    if not templates:
        return None, "no template in the particles' lineage records the contrast", mask
    values = {template.parameters.get("inverted") for template in templates.values()}
    names = ", ".join(sorted(templates))
    if len(templates) == 1:
        if values == {True}:
            return True, f"the template {names} was inverted to match dark particles", mask
        if values == {False}:
            return False, f"the template {names} was not inverted: bright particles", mask
        return None, f"the template {names} does not record the contrast", mask
    if values == {True}:
        return True, (
            f"all {len(templates)} templates of these particles were inverted to match "
            f"dark particles ({names})"
        ), mask
    if values == {False}:
        return False, (
            f"none of the {len(templates)} templates of these particles was inverted: "
            f"bright particles ({names})"
        ), mask
    return None, (
        f"the {len(templates)} templates of these particles do not agree on the "
        f"contrast ({names})"
    ), mask


def _common_mask(masks_of: dict[str, list[Artifact]]) -> Artifact | None:
    """The template mask a sphere radius can come from.

    A lane picks with one template per series, usually all made from one
    reference, so the particles of a run descend from several templates, each
    with its own mask. When every template has exactly one mask and the masks give the same
    radius at the same pixel, any of them is the particles' radius; otherwise
    none is."""

    if not masks_of or any(len(masks) != 1 for masks in masks_of.values()):
        return None
    masks = [masks[0] for _, masks in sorted(masks_of.items())]
    sizes = {
        (mask.parameters.get("mask_radius_px"), mask.pixel_spacing_angstrom) for mask in masks
    }
    return masks[0] if len(sizes) == 1 else None


def read_chosen_classes(
    run: Path,
    classes: Sequence[int],
    *,
    iteration: int | None = None,
    series: Sequence[str] | None = None,
) -> ChosenClasses:
    """`classes` of `iteration` of `run` (its last finished by default), each
    particle placed and turned for drawing, grouped by tomogram."""

    run = Path(run)
    chosen = tuple(int(channel) for channel in classes)
    if not chosen or len(set(chosen)) != len(chosen):
        raise ValueError(f"name each class once, at least one; got {list(chosen)}")
    if _symmetry_expanded(run):
        raise ValueError(
            f"{run}: its particles are the copies of a symmetry expansion, which the "
            "registry does not trace to picks (docs/symmetry_expansion.md)"
        )
    read: dict[int, RunClass] = {}
    for channel in chosen:
        number = iteration if not read else next(iter(read.values())).iteration
        read[channel] = read_run_class(run, channel, iteration=number)
    first = read[chosen[0]]
    registry_path = first.project / "artifacts.json"
    if not registry_path.is_file():
        raise ValueError(
            f"{run} was run on the project {first.project}, which has no registry here "
            f"({registry_path})"
        )
    registry = ArtifactRegistry.load(registry_path)

    tomogram_of_stack: dict[str, Artifact] = {}
    for member in (member for one in read.values() for member in one.members):
        if member.stack_id not in tomogram_of_stack:
            tomogram_of_stack[member.stack_id] = _tomogram_of_stack(registry, member.stack_id)
    tomogram_of_series: dict[str, Artifact] = {}
    stacks_of_series: dict[str, set[str]] = {}
    for one in read.values():
        for member in one.members:
            tomogram = tomogram_of_stack[member.stack_id]
            known = tomogram_of_series.setdefault(member.series, tomogram)
            if known.id != tomogram.id:
                raise ValueError(f"{member.series}'s particles come from two tomograms")
            stacks_of_series.setdefault(member.series, set()).add(member.stack_id)
    for name, tomogram in tomogram_of_series.items():
        voxel = tomogram.pixel_spacing_angstrom
        if voxel is None or not math.isclose(
            voxel, first.pixel_angstrom, rel_tol=_VOXEL_TOLERANCE
        ):
            raise ValueError(
                f"{name}: the run's particles are {first.pixel_angstrom} A/px and their "
                f"tomogram {tomogram.id} is {voxel} A/px; the shifts are in box voxels, so "
                "they place particles only in a tomogram of the same voxel"
            )

    wanted = sorted(tomogram_of_series)
    if series:
        unknown = sorted(set(series) - set(tomogram_of_series))
        if unknown:
            raise ValueError(
                f"no particle of class {'+'.join(map(str, chosen))} in {', '.join(unknown)}; "
                f"they are in {', '.join(wanted)}"
            )
        wanted = [name for name in wanted if name in set(series)]

    grouped: list[SeriesClasses] = []
    for name in wanted:
        particles: dict[int, tuple[ClassParticle, ...]] = {}
        for channel in chosen:
            here = [member for member in read[channel].members if member.series == name]
            if not here:
                continue
            particles[channel] = tuple(
                ClassParticle(
                    tag=member.tag,
                    centre_xyz=tuple(  # type: ignore[arg-type]
                        float(value) for value in particle_centre(member, first.box)
                    ),
                    angles_deg=relion_angles(member.angles_deg),
                    cc=member.cc,
                )
                for member in here
            )
        segmentations: dict[str, Artifact] = {}
        for stack_id in stacks_of_series[name]:
            for segmentation in registry.ancestors_of_kind(stack_id, ArtifactKind.SEGMENTATION):
                segmentations[segmentation.id] = segmentation
        grouped.append(
            SeriesClasses(
                series=name,
                tomogram=tomogram_of_series[name],
                segmentation=next(iter(segmentations.values()))
                if len(segmentations) == 1
                else None,
                particles=particles,
            )
        )

    negate, sign_source, mask = _contrast(registry, sorted(tomogram_of_stack))
    return ChosenClasses(
        run=run,
        project=first.project,
        iteration=first.iteration,
        classes=chosen,
        box=first.box,
        pixel_angstrom=first.pixel_angstrom,
        averages={channel: read[channel].average for channel in chosen},
        sizes={channel: len(read[channel].members) for channel in chosen},
        decoys_left_out={channel: read[channel].decoys_left_out for channel in chosen},
        series=tuple(grouped),
        negate=negate,
        sign_source=sign_source,
        template_mask=mask,
        record_fingerprints={
            channel: dict(read[channel].record_fingerprints) for channel in chosen
        },
    )


def _colour(chosen: ChosenClasses, channel: int) -> tuple[int, int, int]:
    return CLASS_COLOURS[chosen.classes.index(channel) % len(CLASS_COLOURS)]


def _hex(colour: tuple[int, int, int]) -> str:
    return "#" + "".join(f"{value:02x}" for value in colour)


def write_classes_visualization(
    chosen: ChosenClasses,
    *,
    out: Path,
    context: BackendContext,
    sphere_radius: SphereRadius,
    overwrite: bool = False,
    command_runner: CommandRunner | None = None,
) -> list[ClassesVisualization]:
    """Write one folder per tomogram under `out`/classes_view/<chosen.name>.

    Every target is checked before anything is written, and point2model is found
    first, for the reason `write_picks_visualization` gives: a half-written
    export looks finished.
    """

    if not chosen.series:
        raise ValueError("no tomogram holds a particle of these classes")
    runner = command_runner or run_command
    point2model = resolve_imod_executable("point2model", context)
    root = out / "classes_view" / chosen.name

    def targets(part: SeriesClasses) -> dict[str, Path]:
        directory = root / part.series
        files = {
            "tomogram": directory / f"{part.series}.mrc",
            "script": directory / f"{part.series}_open_in_chimerax.cxc",
            "points": directory / f"{part.series}_classes.txt",
            "model": directory / f"{part.series}_classes.mod",
            "record": directory / CLASSES_RECORD,
        }
        for channel in part.particles:
            files[f"star {channel}"] = directory / f"{part.series}_class{channel}.star"
            files[f"average {channel}"] = directory / f"{part.series}_class{channel}_average.mrc"
        if part.segmentation is not None:
            files["segmentation"] = directory / f"{part.series}_segmentation.mrc"
        return files

    existing = [
        path for part in chosen.series for path in targets(part).values() if path.exists()
    ]
    if existing and not overwrite:
        shown = ", ".join(str(path) for path in existing[:5])
        more = f" and {len(existing) - 5} more" if len(existing) > 5 else ""
        raise FileExistsError(f"classes visualization already exists: {shown}{more}")

    written = []
    for part in chosen.series:
        files = targets(part)
        directory = files["tomogram"].parent
        directory.mkdir(parents=True, exist_ok=True)
        voxel = float(part.tomogram.pixel_spacing_angstrom or chosen.pixel_angstrom)
        _write_tomogram_mrc(part.tomogram.path, files["tomogram"], voxel_size_angstrom=voxel)
        statistics: dict[int, _VolumeStatistics] = {}
        for channel, particles in part.particles.items():
            files[f"star {channel}"].write_text(_star(channel, particles))
            statistics[channel] = write_volume_mrc(
                chosen.averages[channel],
                files[f"average {channel}"],
                voxel_size_angstrom=chosen.pixel_angstrom,
                negate=chosen.negate is True,
            )
        if part.segmentation is not None:
            _write_tomogram_mrc(
                part.segmentation.path, files["segmentation"], voxel_size_angstrom=voxel
            )
        files["script"].write_text(
            _chimerax_script(
                chosen,
                part,
                files,
                voxel_size_angstrom=voxel,
                statistics=statistics,
            )
        )
        files["points"].write_text(_imod_point_file(part))
        log_path = directory / f"{part.series}_point2model.log"
        command = _point2model_command(
            point2model,
            chosen,
            part,
            points_name=files["points"].name,
            model_name=files["model"].name,
            tomogram_name=files["tomogram"].name,
            sphere_radius_px=sphere_radius.px,
        )
        result = runner(command, cwd=directory, env=imod_environment(point2model, context))
        write_command_log(log_path, (command, result))
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "no process output").strip()
            raise RuntimeError(
                f"point2model failed with exit code {result.returncode}: {detail}; "
                f"see {log_path}"
            )
        if not files["model"].is_file():
            raise RuntimeError(
                f"point2model exited 0 but wrote no model at {files['model']}; see {log_path}"
            )
        files["record"].write_text(
            json.dumps(
                {
                    "run": str(chosen.run.resolve()),
                    "iteration": chosen.iteration,
                    "classes": list(part.particles),
                    "particles": {
                        str(channel): [particle.tag for particle in particles]
                        for channel, particles in part.particles.items()
                    },
                    "tomogram_id": part.tomogram.id,
                    "segmentation_id": part.segmentation.id if part.segmentation else None,
                    "averages_negated": chosen.negate is True,
                    "contrast": chosen.sign_source,
                    "model": files["model"].name,
                    "model_objects": [f"class {channel}" for channel in part.particles],
                    "tomogram_mrc": files["tomogram"].name,
                    "orientation": "pipeline",
                    "model_xy_offset_px": IMOD_XY_VOXEL_CENTRE_OFFSET,
                    "position": "box corner + N/2 + the iteration's shift",
                    "record_fingerprints": {
                        str(channel): chosen.record_fingerprints[channel]
                        for channel in part.particles
                    },
                },
                indent=2,
            )
            + "\n"
        )
        written.append(
            ClassesVisualization(
                series=part.series,
                directory=directory,
                tomogram_path=files["tomogram"],
                star_paths={channel: files[f"star {channel}"] for channel in part.particles},
                average_paths={
                    channel: files[f"average {channel}"] for channel in part.particles
                },
                chimerax_script_path=files["script"],
                imod_points_path=files["points"],
                imod_model_path=files["model"],
                imod_log_path=log_path,
                counts={channel: len(particles) for channel, particles in part.particles.items()},
                segmentation_path=files.get("segmentation"),
            )
        )
    return written


def _star(channel: int, particles: Sequence[ClassParticle]) -> str:
    rows = [
        (
            *particle.centre_xyz,
            *particle.angles_deg,
            channel,
            particle.tag,
            particle.cc,
        )
        for particle in particles
    ]
    return star_text([("particles", STAR_LABELS, rows)])


def _imod_point_file(part: SeriesClasses) -> str:
    """One object per class, numbered from 1 in the order of the classes, one
    scattered contour each, the correlation last on the line as its value.

    Half a voxel goes onto X and Y and none onto Z, as for picks
    (`picks_visualization`'s module docstring).
    """

    lines = []
    for number, particles in enumerate(part.particles.values(), start=1):
        for particle in particles:
            x, y, z = particle.centre_xyz
            lines.append(
                f"{number} 1 {x + IMOD_XY_VOXEL_CENTRE_OFFSET:.3f} "
                f"{y + IMOD_XY_VOXEL_CENTRE_OFFSET:.3f} {z:.3f} {particle.cc:.6f}"
            )
    return "\n".join(lines) + "\n"


def _point2model_command(
    executable: Path,
    chosen: ChosenClasses,
    part: SeriesClasses,
    *,
    points_name: str,
    model_name: str,
    tomogram_name: str,
    sphere_radius_px: int,
) -> list[str]:
    """The conversion, with `_point2model_command`'s options for picks, and a name
    and a colour per object (both accumulate in point2model, one per object).

    The correlation is stored with `-values 1` but not displayed: `-flags 3` would
    draw every object in false colour by value, and the classes would no longer be
    told apart. 3dmod shows the values on request (Edit > Object > Values).
    """

    command = [
        str(executable),
        "-input",
        points_name,
        "-output",
        model_name,
        "-scat",
        "-sphere",
        str(sphere_radius_px),
        "-image",
        tomogram_name,
        "-values",
        "1",
    ]
    for channel, particles in part.particles.items():
        command += ["-name", f"class {channel} ({len(particles)})"]
    for channel in part.particles:
        command += ["-color", ",".join(str(value) for value in _colour(chosen, channel))]
    return command


def _chimerax_script(
    chosen: ChosenClasses,
    part: SeriesClasses,
    files: dict[str, Path],
    *,
    voxel_size_angstrom: float,
    statistics: dict[int, _VolumeStatistics],
) -> str:
    """Open the tomogram, a particle list per class, and each class's average on
    its list: `picks_visualization._chimerax_script` with one list per class.

    The maps are opened first, into an empty session, so they are #1, #2, ...
    in the order of the classes and the segmentation after them; ArtiaX then
    takes the next number, and each list opened gets the next child of its
    particle lists, #A.2.1, #A.2.2, ... The rest is what the picks' script says:
    the 'star' reader, the scale factor, the level set on the list after the
    attach, and the surfaces shown in place of the markers.
    """

    channels = list(part.particles)
    maps = [files[f"average {channel}"].name for channel in channels]
    if part.segmentation is not None:
        maps.append(files["segmentation"].name)
    artiax = len(maps) + 1
    lists = {channel: f"#{artiax}.2.{index}" for index, channel in enumerate(channels, start=1)}

    lines = [
        "# Open with: chimerax <this file>, in a fresh session: the model numbers",
        "# below assume nothing else is open.",
        "# Requires the ArtiaX bundle (toolshed install ArtiaX).",
        f"# Classes {', '.join(map(str, channels))} of {chosen.run.name}, iteration "
        f"{chosen.iteration}, in {part.series}: each particle where that iteration put it,",
        "# drawn as its class's average at the pose the iteration found.",
    ]
    lines += [f"open {name}" for name in maps]
    lines += [
        "artiax start",
        f"artiax open tomo {files['tomogram'].name}",
        "# 'star' names ArtiaX's RELION 3.1 reader; the coordinates are tomogram",
        "# voxels, scaled by originScaleFactor, which defaults to one.",
    ]
    for channel in channels:
        lines += [
            f"open {files[f'star {channel}'].name} format {CHIMERAX_STAR_FORMAT}",
            f"artiax particles {lists[channel]} originScaleFactor {voxel_size_angstrom:.6f}",
        ]
    if part.segmentation is not None:
        lines += [
            "",
            "# The membranes as a surface, so the particles have something to sit on",
            "# or miss.",
            f"volume #{len(maps)} level 0.5 style surface transparency 0.5",
        ]
    lines += [""]
    if chosen.negate is True:
        lines += [
            "# The averages have their sign flipped: they have the tomogram's dark",
            "# particles, and ChimeraX contours the high tail. Dark because",
            f"# {chosen.sign_source}.",
        ]
    elif chosen.negate is None:
        lines += [
            "# The averages are written as the run made them, since",
            f"# {chosen.sign_source}.",
            "# If a surface wraps the background instead of the particle, the",
            "# particles are dark: try a level below the mean on the list.",
        ]
    for number, channel in enumerate(channels, start=1):
        level = statistics[channel]
        colour = _colour(chosen, channel)
        lines += [
            "",
            f"# Class {channel}: {len(part.particles[channel])} particles here, "
            f"{chosen.sizes[channel]} in the class.",
            f"artiax attach #{number} toParticleList {lists[channel]}",
            f"#   average values run {level.minimum:.5g} to {level.maximum:.5g},",
            f"#   mean {level.mean:.5g}, sd {level.sd:.5g}; level = mean + 2 sd",
            f"artiax particles {lists[channel]} surfaceLevel {level.level:.5g}",
            f"artiax particles {lists[channel]} color {_hex(colour)}",
            f"artiax show {lists[channel]} surfaces",
            f"artiax hide {lists[channel]} markers",
            f"artiax hide {lists[channel]} axes",
        ]
    lines += [
        "",
        "# To try another level, run a surfaceLevel line again with a new value;",
        "# higher shows less of the particle, lower shows background.",
        "",
    ]
    return "\n".join(lines)
