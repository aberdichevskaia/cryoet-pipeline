from __future__ import annotations

import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import mrcfile
import numpy as np
import pytest
import zarr
from typer.testing import CliRunner

from tomobear import cli
from tomobear.artifacts import ArtifactRegistry
from tomobear.backends.protocols import BackendContext
from tomobear.backends.reconstruction import (
    ImodTiltHalvesBackend,
    _write_canonical_zarr,
    reconstruct_halves_and_register,
    split_views_by_angle,
)
from tomobear.models import (
    Artifact,
    ArtifactKind,
    AxisOrder,
    TiltImage,
    TiltSeriesManifest,
)
from tomobear.runtime import DevicePreference

# A dose-symmetric stack in acquisition order: 0, +3, -3, +6, -6, ...
ANGLES = [0.0, 3.0, -3.0, 6.0, -6.0, 9.0, -9.0, 12.0, -12.0]
THICKNESS = 4


def test_halves_alternate_in_angle_order_not_stack_order() -> None:
    halves = split_views_by_angle(ANGLES)

    assert sorted(ANGLES[i] for i in halves["even"]) == [-12.0, -6.0, 0.0, 6.0, 12.0]
    assert sorted(ANGLES[i] for i in halves["odd"]) == [-9.0, -3.0, 3.0, 9.0]
    assert sorted(halves["even"] + halves["odd"]) == list(range(len(ANGLES)))
    with pytest.raises(ValueError, match="too few"):
        split_views_by_angle([0.0, 3.0, -3.0])


class FakeTilt:
    """Stands in for IMOD tilt: records the views asked for, writes a YZX volume."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def __call__(
        self, command: Sequence[str], *, cwd: Path, env: Mapping[str, str]
    ) -> subprocess.CompletedProcess[str]:
        del cwd, env
        words = list(command)
        self.commands.append(words)
        with mrcfile.open(words[words.index("-input") + 1], permissive=True) as stack:
            _, ny, nx = stack.data.shape
        views = [int(v) for v in words[words.index("-INCLUDE") + 1].split(",")]
        thickness = int(words[words.index("-THICKNESS") + 1])
        with mrcfile.new(words[words.index("-output") + 1]) as rec:
            rec.set_data(np.full((ny, thickness, nx), float(len(views)), dtype=np.float32))
        return subprocess.CompletedProcess(words, 0, stdout="tilt", stderr="")


def test_halves_use_the_tomograms_geometry_and_register_beside_it(tmp_path: Path) -> None:
    registry = ArtifactRegistry.empty()
    stack, tomogram = _register_full(tmp_path, registry)
    fake = FakeTilt()

    even, odd = reconstruct_halves_and_register(
        ImodTiltHalvesBackend(fake), tomogram, stack, _manifest(), _context(), registry
    )

    assert registry.get(even.id) == even and registry.get(odd.id) == odd
    assert even.id == "TS:tomogram:fine:even:bin4"
    assert odd.id == "TS:tomogram:fine:odd:bin4"
    assert even.variant == "bin4"
    assert even.parent_ids == [tomogram.id]
    assert even.parameters["tomogram_branch"] == "even"
    assert even.parameters["full_tomogram_id"] == tomogram.id
    assert even.parameters["ctf_corrected"] is True
    assert even.path.parent == tomogram.path.parent
    assert even.shape == (THICKNESS, 8, 6)
    # Views are numbered from 1 for IMOD; even = angle ranks 0, 2, 4, ...
    include = [int(v) for v in fake.commands[0][fake.commands[0].index("-INCLUDE") + 1].split(",")]
    assert [ANGLES[v - 1] for v in include] == [0.0, 6.0, -6.0, 12.0, -12.0]
    assert even.parameters["included_z_values"] == [10, 13, 14, 17, 18]
    assert odd.parameters["included_z_values"] == [11, 12, 15, 16]
    # The tomogram's own geometry and filter, not defaults.
    command = fake.commands[0]
    assert command[command.index("-XAXISTILT") + 1] == "1.500000"
    assert command[command.index("-SHIFT") + 1] == "0.000000,-2.000000"
    assert command[command.index("-RADIAL") + 1] == "0.300000,0.040000"
    assert command[command.index("-THICKNESS") + 1] == str(THICKNESS)
    # A half's tilt file holds its own views, for the restoration step.
    half_angles = [float(w) for w in Path(even.parameters["tilt_angles_path"]).read_text().split()]
    assert sorted(half_angles) == [-12.0, -6.0, 0.0, 6.0, 12.0]
    np.testing.assert_array_equal(np.asarray(cast(Any, zarr.open(even.path, mode="r"))[:]), 5.0)


def test_halves_refuse_a_stack_that_changed_since_the_tomogram(tmp_path: Path) -> None:
    registry = ArtifactRegistry.empty()
    stack, tomogram = _register_full(tmp_path, registry)
    Path(stack.parameters["tilt_file_path"]).write_text(
        "".join(f"{angle + 0.5:.2f}\n" for angle in ANGLES)
    )

    with pytest.raises(ValueError, match="no longer holds the views"):
        ImodTiltHalvesBackend(FakeTilt()).reconstruct_halves(
            tomogram, stack, _manifest(), _context()
        )


def test_halves_refuse_a_half(tmp_path: Path) -> None:
    registry = ArtifactRegistry.empty()
    stack, tomogram = _register_full(tmp_path, registry)
    half = tomogram.model_copy(
        update={"parameters": {**tomogram.parameters, "tomogram_branch": "even"}}
    )

    with pytest.raises(ValueError, match="itself a half"):
        ImodTiltHalvesBackend(FakeTilt()).reconstruct_halves(half, stack, _manifest(), _context())


def test_reconstruct_halves_command(tmp_path: Path, monkeypatch) -> None:
    registry = ArtifactRegistry.empty()
    _register_full(tmp_path, registry)
    registry_path = tmp_path / "artifacts.json"
    registry.write(registry_path)
    manifest_path = tmp_path / "TS.json"
    manifest_path.write_text(_manifest().model_dump_json())
    fake = FakeTilt()
    monkeypatch.setattr(cli, "ImodTiltHalvesBackend", lambda: ImodTiltHalvesBackend(fake))

    result = CliRunner().invoke(
        cli.app,
        [
            "reconstruct-halves",
            "--manifest",
            str(manifest_path),
            "--registry",
            str(registry_path),
            "--variant",
            "bin4",
            "--device",
            "cpu",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "wrote even half (5 views)" in result.output
    assert "wrote odd half (4 views)" in result.output
    updated = ArtifactRegistry.load(registry_path)
    branches = sorted(
        str(artifact.parameters["tomogram_branch"])
        for artifact in updated.by_kind(ArtifactKind.TOMOGRAM)
    )
    assert branches == ["even", "full", "odd"]
    # The full tomogram is still the one later steps take.
    assert cli._tomogram_artifact(updated, _manifest(), variant="bin4").id == (
        "TS:tomogram:fine:bin4"
    )


def _imod(program: str) -> str | None:
    found = shutil.which(program)
    if found:
        return found
    bundled = Path("/Applications/IMOD/bin") / program
    return str(bundled) if bundled.is_file() else None


@pytest.mark.skipif(_imod("tilt") is None, reason="IMOD's tilt is not installed")
def test_a_half_is_the_reconstruction_of_its_own_views(tmp_path: Path) -> None:
    """IMOD tilt -INCLUDE on the whole stack equals tilt on a stack of only those views.

    Checks that views are numbered from 1 and that nothing else (weighting by
    the local tilt step included) depends on the views left out.
    """

    tilt = _imod("tilt")
    assert tilt is not None
    rng = np.random.default_rng(5)
    registry = ArtifactRegistry.empty()
    images = rng.standard_normal((len(ANGLES), 32, 32)).astype(np.float32)
    # Zero mean per image, so the whole stack and the stack of the even views
    # share their mean, which tilt uses to fill rays that leave the images.
    images -= images.mean(axis=(1, 2), keepdims=True)
    stack, tomogram = _register_full(tmp_path, registry, images=images, thickness=16)
    context = BackendContext(
        output_dir=tmp_path,
        device=DevicePreference.CPU,
        parameters={"imod_dir": Path(tilt).parent.parent},
    )

    even, _ = ImodTiltHalvesBackend().reconstruct_halves(tomogram, stack, _manifest(), context)

    chosen = split_views_by_angle(ANGLES)["even"]
    alone = tmp_path / "alone"
    alone.mkdir()
    with mrcfile.new(alone / "even.st") as sub:
        sub.set_data(np.ascontiguousarray(images[chosen]))
        sub.voxel_size = 10.0
    (alone / "even.tlt").write_text("".join(f"{ANGLES[i]:.2f}\n" for i in chosen))
    subprocess.run(
        [
            tilt,
            "-input",
            "even.st",
            "-output",
            "even.rec",
            "-TILTFILE",
            "even.tlt",
            "-THICKNESS",
            "16",
            "-XAXISTILT",
            "1.5",
            "-SHIFT",
            "0,-2",
            "-RADIAL",
            "0.3,0.04",
            "-FalloffIsTrueSigma",
            "-MODE",
            "2",
            "-PERPENDICULAR",
            "-AdjustOrigin",
        ],
        cwd=alone,
        env={
            "IMOD_DIR": str(Path(tilt).parent.parent),
            "PATH": f"{Path(tilt).parent}:/usr/bin:/bin",
        },
        check=True,
        capture_output=True,
    )
    _write_canonical_zarr(alone / "even.rec", alone / "even.zarr", voxel_spacing_angstrom=10.0)
    expected = np.asarray(cast(Any, zarr.open(alone / "even.zarr", mode="r"))[:], dtype=float)
    got = np.asarray(cast(Any, zarr.open(even.path, mode="r"))[:], dtype=float)

    assert got.shape == expected.shape
    assert np.abs(got - expected).max() < 1e-4 * expected.std()


def _register_full(
    tmp_path: Path,
    registry: ArtifactRegistry,
    *,
    images: np.ndarray | None = None,
    thickness: int = THICKNESS,
) -> tuple[Artifact, Artifact]:
    """A CTF-corrected fine stack and the tomogram reconstructed from it."""

    folder = tmp_path / "tomograms" / "TS"
    folder.mkdir(parents=True)
    data = images if images is not None else np.zeros((len(ANGLES), 8, 6), dtype=np.float32)
    stack_path = tmp_path / "TS_ctf.mrc"
    with mrcfile.new(stack_path) as mrc:
        mrc.set_data(data)
        mrc.voxel_size = 10.0
    stack_angles = tmp_path / "TS_ctf.tlt"
    stack_angles.write_text("".join(f"{angle:.2f}\n" for angle in ANGLES))
    stack = Artifact(
        id="TS:aligned:ctf_corrected:bin4",
        variant="bin4",
        kind=ArtifactKind.ALIGNED_TILT_STACK,
        path=stack_path,
        shape=tuple(int(n) for n in data.shape),
        pixel_spacing_angstrom=10.0,
        binning=4,
        parameters={
            "tilt_series_id": "TS",
            "purpose": "ctf_corrected",
            "alignment_stage": "fine",
            "included_z_values": list(range(10, 10 + len(ANGLES))),
            "tilt_file_path": str(stack_angles),
        },
    )
    registry.add(stack)
    zarr_path = folder / "TS_fine_bin4_bin4.zarr"
    zarr.save(zarr_path, np.zeros((thickness, *data.shape[1:]), dtype=np.float32))
    used_angles = folder / "TS_fine_bin4_bin4.tlt"
    used_angles.write_text(stack_angles.read_text())
    tomogram = Artifact(
        id="TS:tomogram:fine:bin4",
        variant="bin4",
        kind=ArtifactKind.TOMOGRAM,
        path=zarr_path,
        parent_ids=[stack.id],
        shape=(thickness, *data.shape[1:]),
        dtype="float32",
        axis_order=AxisOrder.ZYX,
        pixel_spacing_angstrom=10.0,
        binning=4,
        parameters={
            "backend": "imod-tilt",
            "tilt_series_id": "TS",
            "tomogram_branch": "full",
            "alignment_stage": "fine",
            "ctf_corrected": True,
            "included_z_values": list(range(10, 10 + len(ANGLES))),
            "excluded_z_values": [],
            "thickness": thickness,
            "x_axis_tilt_deg": 1.5,
            "z_shift_px": -2.0,
            "radial_cutoff": 0.3,
            "radial_falloff": 0.04,
            "tilt_angles_path": str(used_angles),
        },
    )
    registry.add(tomogram)
    return stack, tomogram


def _context() -> BackendContext:
    return BackendContext(output_dir=Path("unused"), device=DevicePreference.CPU)


def _manifest() -> TiltSeriesManifest:
    return TiltSeriesManifest(
        tilt_series_id="TS",
        source_mdoc=Path("TS.mdoc"),
        raw_pixel_spacing_angstrom=2.5,
        images=[
            TiltImage(
                z_value=10 + index,
                tilt_angle_deg=angle,
                subframe_path=f"frames/TS_{index}.mrc",
                num_subframes=1,
                pixel_spacing_angstrom=2.5,
                binning=1,
            )
            for index, angle in enumerate(ANGLES)
        ],
    )
