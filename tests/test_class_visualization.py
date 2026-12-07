"""Classes of an MRA run over their tomograms (`cryoet visualize-classes`)."""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from pathlib import Path

import mrcfile
import numpy as np
import pytest
from typer.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_export_dynamo_script import BOX, _series  # noqa: E402
from test_mra_from_registry import QUIET, SERIES, _short  # noqa: E402

from cryoet_pipeline.artifacts import ArtifactRegistry  # noqa: E402
from cryoet_pipeline.backends.dynamo_search import dynamo_to_native  # noqa: E402
from cryoet_pipeline.class_visualization import _contrast, read_chosen_classes  # noqa: E402
from cryoet_pipeline.cli import app  # noqa: E402
from cryoet_pipeline.models import Artifact, ArtifactKind, AxisOrder  # noqa: E402
from cryoet_pipeline.mra_runs import PARTICLES, node_folder, run_plan  # noqa: E402
from cryoet_pipeline.mra_setup import plan_from_registry  # noqa: E402
from cryoet_pipeline.particle_tables import read_particle_table  # noqa: E402
from cryoet_pipeline.particles import read_star_loop  # noqa: E402
from cryoet_pipeline.picks_import import ImportRefused, import_edited_picks  # noqa: E402
from cryoet_pipeline.picks_visualization import resolve_sphere_radius  # noqa: E402
from cryoet_pipeline.reports.classification_reader import read_classification  # noqa: E402
from cryoet_pipeline.rotations import relion_euler_to_matrix  # noqa: E402

SETUP = {"subset": 3, "mask_radius": 3, "mask_edge": 2, "schedule": "coarse_to_fine",
         "first_lowpass": 30.0, "last_lowpass": 22.0}
VOXEL = 9.784  # the stacks' pixel in test_export_dynamo_script
TOMOGRAM_ZYX = (100, 216, 216)  # holds every pick _series draws (x, y < 200, z < 80)


def _project(root: Path, *, inverted: bool | None = True,
             radii_per_series: tuple[float, float] | None = None) -> Path:
    """Two series whose stacks were cut from tomograms, picked with one template, or
    with one per series and masks of these radii, as a lane picks."""

    project = root / "project"
    stacks = [_series(project, name, count, seed)[0]
              for name, count, seed in (("TS_A", 7, 1), ("TS_B", 6, 2))]
    artifacts: list[Artifact] = []
    template_ids: list[str] = []
    if inverted is not None and radii_per_series is None:
        template = Artifact(id="template:emd-1", kind=ArtifactKind.TEMPLATE,
                            path=project / "template.mrc", pixel_spacing_angstrom=VOXEL,
                            parameters={"inverted": inverted})
        mask = Artifact(id="template_mask:emd-1", kind=ArtifactKind.TEMPLATE_MASK,
                        path=project / "mask.mrc", pixel_spacing_angstrom=VOXEL,
                        parameters={"template_id": template.id, "mask_radius_px": 4.0})
        artifacts += [template, mask]
        template_ids = [template.id]
    generator = np.random.default_rng(7)
    for index, stack in enumerate(stacks):
        name = stack.parameters["tilt_series_id"]
        path = project / "tomograms" / f"{name}.mrc"
        path.parent.mkdir(parents=True, exist_ok=True)
        with mrcfile.new(path) as mrc:
            mrc.set_data(generator.normal(size=TOMOGRAM_ZYX).astype(np.float32))
            mrc.voxel_size = VOXEL
        tomogram = Artifact(id=f"{name}:tomogram:fine", kind=ArtifactKind.TOMOGRAM, path=path,
                            shape=TOMOGRAM_ZYX, axis_order=AxisOrder.ZYX,
                            pixel_spacing_angstrom=VOXEL, parameters={"tilt_series_id": name})
        if radii_per_series is not None:
            own = Artifact(id=f"{name}:template:pytom:bin8", kind=ArtifactKind.TEMPLATE,
                           path=project / f"{name}_template.mrc",
                           pixel_spacing_angstrom=VOXEL, parameters={"inverted": True})
            artifacts += [own, Artifact(
                id=f"{name}:template_mask:pytom:bin8", kind=ArtifactKind.TEMPLATE_MASK,
                path=project / f"{name}_mask.mrc", pixel_spacing_angstrom=VOXEL,
                parameters={"template_id": own.id,
                            "mask_radius_px": radii_per_series[index]})]
            template_ids = [own.id]
        picks = Artifact(id=f"{name}:picks:pytom", kind=ArtifactKind.PICKS,
                         path=project / f"{name}_picks.star",
                         parent_ids=[tomogram.id, *template_ids],
                         parameters={"tilt_series_id": name, "input_tomogram_id": tomogram.id})
        artifacts += [tomogram, picks,
                      stack.model_copy(update={"parent_ids": [tomogram.id, picks.id]})]
    registry = ArtifactRegistry.empty()
    registry.extend(artifacts)
    registry.write(project / "artifacts.json")
    return project


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    project = _project(tmp_path_factory.mktemp("classes"))
    plan = _short(plan_from_registry(project, "bin8", SERIES, ["subset", "noise"], **SETUP,
                                     **QUIET))
    folder = project / "mra" / "first"
    run_plan(plan, folder, **QUIET)
    return folder


def _classes(run: Path) -> dict[int, list[int]]:
    """Each class of the last iteration and its tags, read from the particle table."""

    columns, _ = read_particle_table(node_folder(run, 2) / PARTICLES)
    held: dict[int, list[int]] = {}
    for tag, channel, assigned in zip(columns["particle_id"], columns["channel"],
                                      columns["assigned"], strict=True):
        if assigned:
            held.setdefault(int(channel), []).append(int(tag))
    return held


def _fake_point2model(folder: Path) -> Path:
    """A point2model that writes the model it is asked for and keeps its argv."""

    executable = folder / "bin" / "point2model"
    executable.parent.mkdir(parents=True, exist_ok=True)
    executable.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$@" > argv.txt\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "-output" ]; then echo model > "$2"; fi\n'
        "  shift\n"
        "done\n"
    )
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
    return executable


def _invoke(run: Path, *arguments: str, executable: Path) -> object:
    return CliRunner().invoke(
        app,
        ["visualize-classes", "--run", str(run), *arguments,
         "--point2model-executable", str(executable)],
    )


def test_each_class_is_drawn_where_its_iteration_put_it(run: Path, tmp_path: Path) -> None:
    held = _classes(run)
    channels = sorted(held, key=lambda channel: -len(held[channel]))[:2]
    result = _invoke(run, *[word for channel in channels for word in ("--class", str(channel))],
                     "--out", str(tmp_path), executable=_fake_point2model(tmp_path))
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]

    root = tmp_path / "classes_view" / f"first-ite2-class{channels[0]}+{channels[1]}"
    setup, _ = read_particle_table(node_folder(run, 0) / PARTICLES)
    last, _ = read_particle_table(node_folder(run, 2) / PARTICLES)
    pick = {int(tag): (str(series), np.array([setup[f"position_{axis}_px"][row]
                                              for axis in "xyz"]))
            for row, (tag, series) in enumerate(zip(setup["particle_id"],
                                                     setup["tilt_series_id"], strict=True))}
    # One row per particle and channel; the channel it went to is the one that searched it
    # into the class.
    row_of = {(int(tag), int(channel)): row for row, (tag, channel) in enumerate(
        zip(last["particle_id"], last["channel"], strict=True))}
    seen: dict[int, list[int]] = {channel: [] for channel in channels}
    for folder in sorted(path for path in root.iterdir()):
        series = folder.name
        record = json.loads((folder / "classes_view.json").read_text())
        assert record["iteration"] == 2 and record["tomogram_id"] == f"{series}:tomogram:fine"
        for channel in record["classes"]:
            columns, rows = read_star_loop(folder / f"{series}_class{channel}.star")
            for fields in rows:
                values = dict(zip(columns, fields, strict=True))
                tag = int(values["mraTag"])
                seen[channel].append(tag)
                assert pick[tag][0] == series and int(values["rlnClassNumber"]) == channel
                row = row_of[(tag, channel)]
                assert last["assigned"][row]
                angles = [last[name][row] for name in ("tdrot_deg", "tilt_deg", "narot_deg")]
                shift = np.array([last[f"shift_{axis}_px"][row] for axis in "xyz"])
                # The box was cut at the rounded pick less half the box, and the
                # reference's centre N/2 lies at that corner + N/2 + the shift.
                expected = np.round(pick[tag][1]) - BOX // 2 + BOX // 2 + shift
                found = [float(values[f"rlnCoordinate{axis}"]) for axis in "XYZ"]
                np.testing.assert_allclose(found, expected, atol=2e-6)
                # The angles turn the reference into the particle's box as the
                # run's pose does: A of x_in = c + A (x_out - c) + s.
                matrix, _ = dynamo_to_native(angles, shift, BOX)
                written = relion_euler_to_matrix(
                    *(float(values[f"rlnAngle{name}"]) for name in ("Rot", "Tilt", "Psi")))
                np.testing.assert_allclose(written, matrix, atol=1e-5)
                assert float(values["mraCrossCorrelation"]) == pytest.approx(
                    float(last["cc"][row]), abs=1e-6)
    assert {channel: sorted(tags) for channel, tags in seen.items()} == {
        channel: sorted(held[channel]) for channel in channels}


def test_the_averages_are_the_runs_with_the_tomograms_contrast_turned_up(
    run: Path, tmp_path: Path
) -> None:
    held = _classes(run)
    channel = max(held, key=lambda one: len(held[one]))
    result = _invoke(run, "--class", str(channel), "--out", str(tmp_path),
                     executable=_fake_point2model(tmp_path))
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
    assert "averages' sign flipped: the template template:emd-1 was inverted" in (
        result.output)  # type: ignore[attr-defined]
    classification = read_classification(run, compute_initial_average=False)
    average = classification.iterations[-1].classes[channel].average.load()
    root = tmp_path / "classes_view" / f"first-ite2-class{channel}"
    for folder in root.iterdir():
        written = mrcfile.read(folder / f"{folder.name}_class{channel}_average.mrc")
        np.testing.assert_array_equal(written, -np.asarray(average, dtype=np.float32))
        with mrcfile.open(folder / f"{folder.name}.mrc") as mrc:
            assert mrc.data.shape == TOMOGRAM_ZYX
            assert float(mrc.voxel_size.x) == pytest.approx(VOXEL, rel=1e-6)


def test_the_script_puts_each_class_on_its_own_list(run: Path, tmp_path: Path) -> None:
    held = _classes(run)
    channels = sorted(held)[:2]
    if len(channels) < 2:
        pytest.skip("the run kept one class")
    result = _invoke(run, *[word for channel in channels for word in ("--class", str(channel))],
                     "--series", "TS_A", "--out", str(tmp_path),
                     executable=_fake_point2model(tmp_path))
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
    root = tmp_path / "classes_view" / f"first-ite2-class{channels[0]}+{channels[1]}"
    assert [path.name for path in root.iterdir()] == ["TS_A"]
    folder = root / "TS_A"
    record = json.loads((folder / "classes_view.json").read_text())
    here = record["classes"]
    lines = (folder / "TS_A_open_in_chimerax.cxc").read_text().splitlines()
    commands = [line for line in lines if line and not line.startswith("#")]
    opened = [line.split()[1] for line in commands if line.startswith("open ")]
    # The averages first, into an empty session (#1, #2), then ArtiaX (#3).
    assert opened[: len(here)] == [f"TS_A_class{channel}_average.mrc" for channel in here]
    artiax = len(here) + 1
    for number, channel in enumerate(here, start=1):
        assert f"open TS_A_class{channel}.star format star" in commands
        assert f"artiax attach #{number} toParticleList #{artiax}.2.{number}" in commands
        assert f"artiax particles #{artiax}.2.{number} originScaleFactor {VOXEL:.6f}" in commands
    for line in commands:
        name = line.split()[1] if line.startswith(("open ", "artiax open tomo")) else None
        if line.startswith("artiax open tomo"):
            name = line.split()[3]
        if name is not None:
            assert (folder / name).is_file(), line

    points = (folder / "TS_A_classes.txt").read_text().splitlines()
    objects = sorted({int(line.split()[0]) for line in points})
    assert objects == list(range(1, len(here) + 1))
    argv = (folder / "argv.txt").read_text().splitlines()
    names = [argv[index + 1] for index, word in enumerate(argv) if word == "-name"]
    assert names == [f"class {channel} ({len(record['particles'][str(channel)])})"
                     for channel in here]
    assert "-flags" not in argv
    # A colour of its own for each class, the same in 3dmod as in ChimeraX.
    colours = [argv[index + 1] for index, word in enumerate(argv) if word == "-color"]
    assert len(colours) == len(set(colours)) == len(here)
    for channel, colour in zip(here, colours, strict=True):
        red, green, blue = (int(value) for value in colour.split(","))
        assert (f"artiax particles #{artiax}.2.{here.index(channel) + 1} color "
                f"#{red:02x}{green:02x}{blue:02x}") in commands


def test_what_cannot_be_drawn_is_refused(run: Path, tmp_path: Path) -> None:
    executable = _fake_point2model(tmp_path)
    absent = max(_classes(run)) + 5
    result = _invoke(run, "--class", str(absent), executable=executable)
    assert result.exit_code == 2 and f"has no class {absent}" in result.output  # type: ignore[attr-defined]
    channel = max(_classes(run))
    result = _invoke(run, "--class", str(channel), "--series", "TS_Z", executable=executable)
    assert result.exit_code == 2 and "TS_Z" in result.output  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="each class once"):
        read_chosen_classes(run, [channel, channel])

    expanded = tmp_path / "expanded"
    expanded.mkdir()
    (expanded / "plan.json").write_text(json.dumps(
        {"particles": {}, "setup": {"variables": {"symmetry_expansion": {"order": 4}}}}))
    with pytest.raises(ValueError, match="symmetry expansion"):
        read_chosen_classes(expanded, [1])


def test_an_existing_export_is_kept_unless_overwritten(run: Path, tmp_path: Path) -> None:
    executable = _fake_point2model(tmp_path)
    channel = max(_classes(run))
    arguments = ("--class", str(channel), "--out", str(tmp_path))
    assert _invoke(run, *arguments, executable=executable).exit_code == 0  # type: ignore[attr-defined]
    again = _invoke(run, *arguments, executable=executable)
    assert again.exit_code == 2 and "--overwrite" in again.output  # type: ignore[attr-defined]
    assert _invoke(run, *arguments, "--overwrite",
                   executable=executable).exit_code == 0  # type: ignore[attr-defined]


def test_without_a_template_the_averages_keep_their_sign(tmp_path: Path) -> None:
    project = _project(tmp_path, inverted=None)
    plan = _short(plan_from_registry(project, "bin8", SERIES, ["subset", "noise"], **SETUP,
                                     **QUIET))
    folder = project / "mra" / "plain"
    run_plan(plan, folder, **QUIET)
    channel = max(_classes(folder))
    chosen = read_chosen_classes(folder, [channel])
    assert chosen.negate is None and "no template" in chosen.sign_source
    result = _invoke(folder, "--class", str(channel), executable=_fake_point2model(tmp_path))
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
    view = project / "classes_view" / f"plain-ite2-class{channel}"
    for series in view.iterdir():
        written = mrcfile.read(series / f"{series.name}_class{channel}_average.mrc")
        np.testing.assert_array_equal(written, np.asarray(chosen.averages[channel], np.float32))
        assert "written as the run made them, since" in (
            series / f"{series.name}_open_in_chimerax.cxc").read_text()


def test_a_template_per_series_gives_the_radius_their_masks_agree_on(tmp_path: Path) -> None:
    for radii, expected in (((4.0, 4.0), 4), ((4.0, 6.0), None)):
        project = _project(tmp_path / str(radii[1]), radii_per_series=radii)
        registry = ArtifactRegistry.load(project / "artifacts.json")
        stacks = sorted(artifact.id for artifact in registry.artifacts
                        if artifact.kind is ArtifactKind.PARTICLE_STACK)
        negate, sign_source, mask = _contrast(registry, stacks)
        assert negate is True
        assert sign_source.startswith("all 2 templates of these particles were inverted")
        radius = resolve_sphere_radius(requested_px=None, template_mask=mask,
                                       voxel_size_angstrom=VOXEL)
        if expected is None:
            assert mask is None
        else:
            assert radius.px == expected and "template mask radius" in radius.source


def test_a_class_model_is_not_taken_back_as_an_edit_of_picks(tmp_path: Path) -> None:
    (tmp_path / "classes_view.json").write_text("{}")
    model = tmp_path / "TS_A_classes.mod"
    model.write_text("model")
    with pytest.raises(ImportRefused, match="model of MRA classes"):
        import_edited_picks(picks_path=model, derived_from="TS_A:picks:pytom",
                            tilt_series_id="TS_A", out=tmp_path,
                            particle_diameter_angstrom=250.0)


def _imod(program: str) -> str | None:
    found = shutil.which(program)
    if found:
        return found
    bundled = Path("/Applications/IMOD/bin") / program
    return str(bundled) if bundled.is_file() else None


@pytest.mark.skipif(_imod("point2model") is None or _imod("imodinfo") is None,
                    reason="IMOD's point2model and imodinfo are not installed")
def test_imod_makes_an_object_per_class_with_its_colour(run: Path, tmp_path: Path) -> None:
    import subprocess

    held = _classes(run)
    channels = sorted(held)
    program = _imod("point2model")
    assert program is not None
    result = CliRunner().invoke(
        app,
        ["visualize-classes", "--run", str(run),
         *[word for channel in channels for word in ("--class", str(channel))],
         "--series", "TS_A", "--out", str(tmp_path), "--point2model-executable", program,
         "--imod-dir", str(Path(program).parent.parent)],
    )
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
    folder = tmp_path / "classes_view" / f"first-ite2-class{'+'.join(map(str, channels))}" / "TS_A"
    record = json.loads((folder / "classes_view.json").read_text())
    info = subprocess.run(
        [str(Path(program).parent / "imodinfo"), "-a", str(folder / "TS_A_classes.mod")],
        check=True, capture_output=True, text=True,
        env={**os.environ, "IMOD_DIR": str(Path(program).parent.parent)},
    ).stdout
    names = [line.split(" ", 1)[1] for line in info.splitlines() if line.startswith("name ")]
    assert names == [f"class {channel} ({len(record['particles'][str(channel)])})"
                     for channel in record["classes"]]
    assert info.count("scattered") == len(record["classes"])
    assert "valcolor" not in info  # coloured by class, not by value
    # Each point is the STAR's centre, half a voxel up in X and Y, as for picks.
    points = [line.split() for line in info.splitlines()
              if len(line.split()) == 5 and line.split()[3] == "-1"]
    star_columns, star_rows = read_star_loop(folder / f"TS_A_class{record['classes'][0]}.star")
    first = dict(zip(star_columns, star_rows[0], strict=True))
    assert [float(value) for value in points[0][:3]] == pytest.approx(
        [float(first["rlnCoordinateX"]) + 0.5, float(first["rlnCoordinateY"]) + 0.5,
         float(first["rlnCoordinateZ"])], abs=1e-3)
