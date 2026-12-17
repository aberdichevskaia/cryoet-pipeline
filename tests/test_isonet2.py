from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, cast

import mrcfile
import numpy as np
import pytest
import zarr

from tomobear.backends.isonet2 import (
    INPUT_COLUMN,
    STAR_COLUMNS,
    RefineSettings,
    StarTomogram,
    from_isonet2_orientation,
    model_file,
    predict_command,
    read_tilt_angles,
    refine_command,
    tilt_range,
    to_isonet2_orientation,
    write_tomograms_star,
    zero_tilt_defocus,
)
from tomobear.backends.reconstruction import _write_canonical_zarr


def test_orientation_reverses_z_and_back() -> None:
    canonical = np.arange(24, dtype=np.float32).reshape(2, 3, 4)

    given = to_isonet2_orientation(canonical)

    np.testing.assert_array_equal(given[0], canonical[1])
    np.testing.assert_array_equal(given[1], canonical[0])
    assert given.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(from_isonet2_orientation(given), canonical)
    with pytest.raises(ValueError, match="z, y, x"):
        to_isonet2_orientation(canonical[0])


def test_tilt_range_and_angles_file(tmp_path: Path) -> None:
    path = tmp_path / "TS.tlt"
    path.write_text("  -51.00\n  -48.00\n   54.00\n")

    angles = read_tilt_angles(path)

    assert angles == [-51.0, -48.0, 54.0]
    assert tilt_range(angles) == (-51.0, 54.0)
    with pytest.raises(ValueError, match="no tilt angles"):
        tilt_range([])
    with pytest.raises(ValueError, match="finite"):
        tilt_range([0.0, float("nan")])


def test_zero_tilt_defocus_takes_the_view_nearest_zero(tmp_path: Path) -> None:
    path = _defocus_file(tmp_path, [(-3.0, 3000.0), (1.0, 3500.0), (-0.5, 3600.0), (4.0, 4000.0)])

    nearest = zero_tilt_defocus(path)

    assert nearest.defocus_angstrom == pytest.approx(36000.0)
    assert nearest.angle_deg == pytest.approx(-0.5)


def test_zero_tilt_defocus_ignores_views_the_tomogram_left_out(tmp_path: Path) -> None:
    path = _defocus_file(tmp_path, [(-3.0, 3000.0), (1.0, 3500.0), (-0.5, 3600.0), (4.0, 4000.0)])

    nearest = zero_tilt_defocus(path, model_z_values=[0, 1, 2, 3], included_z_values=[0, 1, 3])

    assert nearest.defocus_angstrom == pytest.approx(35000.0)
    assert nearest.angle_deg == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no defocus"):
        zero_tilt_defocus(path, model_z_values=[0, 1, 2, 3], included_z_values=[9])


def test_tomograms_star_has_prepare_stars_columns_and_one_row_per_tomogram(
    tmp_path: Path,
) -> None:
    first = tmp_path / "a.mrc"
    second = tmp_path / "b.mrc"
    rows = [
        StarTomogram(
            full=first,
            pixel_size_angstrom=7.84,
            defocus_angstrom=35000.0,
            voltage_kv=300.0,
            spherical_aberration_mm=2.7,
            amplitude_contrast=0.07,
            tilt_min_deg=-51.0,
            tilt_max_deg=54.0,
            number_subtomos=1500,
        ),
        StarTomogram(
            full=second,
            pixel_size_angstrom=7.84,
            defocus_angstrom=20000.0,
            voltage_kv=300.0,
            spherical_aberration_mm=2.7,
            amplitude_contrast=0.07,
            tilt_min_deg=-60.0,
            tilt_max_deg=45.0,
            number_subtomos=1500,
        ),
    ]
    star = tmp_path / "tomograms.star"

    write_tomograms_star(rows, star)

    table = _read_star(star)
    assert list(table[0]) == list(STAR_COLUMNS)
    assert [row["rlnIndex"] for row in table] == ["1", "2"]
    assert table[0]["rlnTomoName"] == str(first.resolve())
    assert table[1]["rlnTiltMin"] == "-60.00"
    assert table[1]["rlnTiltMax"] == "45.00"
    assert table[0]["rlnDefocus"] == "35000.0"
    assert table[0]["rlnPixelSize"] == "7.840000"
    assert table[0]["rlnNumberSubtomo"] == "1500"
    assert table[0]["rlnDeconvTomoName"] == "None"
    assert table[0]["rlnTomoReconstructedTomogramHalf1"] == "None"


def test_tomograms_star_refuses_a_path_with_spaces(tmp_path: Path) -> None:
    row = StarTomogram(
        full=tmp_path / "with space.mrc",
        pixel_size_angstrom=7.84,
        defocus_angstrom=35000.0,
        voltage_kv=300.0,
        spherical_aberration_mm=2.7,
        amplitude_contrast=0.07,
        tilt_min_deg=-51.0,
        tilt_max_deg=54.0,
        number_subtomos=1,
    )

    with pytest.raises(ValueError, match="spaces"):
        write_tomograms_star([row], tmp_path / "tomograms.star")


def test_refine_settings_refuse_epochs_that_train_no_round() -> None:
    with pytest.raises(ValueError, match="multiple of save_interval"):
        RefineSettings(epochs=5, save_interval=10)
    with pytest.raises(ValueError, match="multiple of save_interval"):
        RefineSettings(epochs=25, save_interval=10)
    with pytest.raises(ValueError, match="CTF_mode"):
        RefineSettings(ctf_mode="phase")
    with pytest.raises(ValueError, match="method"):
        RefineSettings(method="isonet1")
    assert RefineSettings(epochs=10, save_interval=10).epochs == 10


def test_refine_command_states_ctf_mode_flip_and_input_column(tmp_path: Path) -> None:
    settings = RefineSettings(epochs=10, save_interval=10, gpu_ids="0", ncpus=8)

    command = refine_command(
        tmp_path / "isonet.py", tmp_path / "t.star", tmp_path / "out", settings
    )

    assert command[:3] == [str(tmp_path / "isonet.py"), "refine", str(tmp_path / "t.star")]
    assert _option(command, "--CTF_mode") == "network"
    assert _option(command, "--isCTFflipped") == "True"
    assert _option(command, "--input_column") == INPUT_COLUMN == "rlnTomoName"
    assert _option(command, "--method") == "isonet2"
    assert _option(command, "--epochs") == "10"
    assert _option(command, "--save_interval") == "10"
    assert _option(command, "--gpuID") == "0"
    assert _option(command, "--ncpus") == "8"
    assert model_file(tmp_path / "out", settings) == (
        tmp_path / "out" / "network_isonet2_unet-medium_96_full.pt"
    )


@pytest.mark.parametrize(
    ("method", "ctf_mode", "cube", "expected"),
    [
        # refine FFTs the float16 network output, and cuFFT refuses float16 at 96
        ("isonet2", "network", 96, "False"),
        ("isonet2", "wiener", 96, "False"),
        ("isonet2", "network", 64, "True"),
        ("isonet2", "network", 128, "True"),
        ("isonet2", "None", 96, "True"),
        # n2n casts to float32 before the CTF filter
        ("isonet2-n2n", "network", 96, "True"),
    ],
)
def test_refine_command_keeps_float16_only_where_refine_can_run_it(
    tmp_path: Path, method: str, ctf_mode: str, cube: int, expected: str
) -> None:
    settings = RefineSettings(
        method=method, ctf_mode=ctf_mode, cube_size=cube, epochs=10, save_interval=10
    )

    command = refine_command(
        tmp_path / "isonet.py", tmp_path / "t.star", tmp_path / "out", settings
    )

    assert _option(command, "--mixed_precision") == expected


def test_predict_command_names_the_input_column_and_the_flip(tmp_path: Path) -> None:
    command = predict_command(
        tmp_path / "isonet.py",
        tmp_path / "t.star",
        tmp_path / "model.pt",
        tmp_path / "out",
        is_ctf_flipped=False,
        gpu_ids="1",
    )

    assert command[:4] == [
        str(tmp_path / "isonet.py"),
        "predict",
        str(tmp_path / "t.star"),
        str(tmp_path / "model.pt"),
    ]
    assert _option(command, "--input_column") == "rlnTomoName"
    assert _option(command, "--isCTFflipped") == "False"
    assert _option(command, "--gpuID") == "1"


def _imod(program: str) -> str | None:
    found = shutil.which(program)
    if found:
        return found
    bundled = Path("/Applications/IMOD/bin") / program
    return str(bundled) if bundled.is_file() else None


@pytest.mark.skipif(_imod("tilt") is None, reason="IMOD's tilt is not installed")
@pytest.mark.parametrize(("tilt_min", "tilt_max"), [(-60.0, 21.0), (-21.0, 60.0)])
def test_isonet2_wedge_matches_imod_reconstruction(
    tmp_path: Path, tilt_min: float, tilt_max: float
) -> None:
    """The volume IsoNet2 is given has its power where IsoNet2 thinks the data is.

    Random tilt images over a lopsided range are reconstructed by IMOD tilt as
    reconstruction.py calls it and made canonical by reconstruction's own
    writer. IsoNet2's sampled region for [tilt_min, tilt_max] is computed from
    its source (mw2D, below). Given the volume `to_isonet2_orientation` makes,
    the power inside that region must stand well above the power inside the
    mirrored region [-tilt_max, -tilt_min]; given the canonical volume, the
    other way round. The two cases differ only in which side is right.
    """

    tilt = _imod("tilt")
    assert tilt is not None
    size = 64
    angles = np.arange(tilt_min, tilt_max + 0.01, 3.0)
    rng = np.random.default_rng(0)
    with mrcfile.new(tmp_path / "noise.st") as stack:
        stack.set_data(rng.standard_normal((len(angles), size, size)).astype(np.float32))
        stack.voxel_size = 10.0
    (tmp_path / "noise.tlt").write_text("".join(f"{angle:.2f}\n" for angle in angles))
    imod_dir = Path(tilt).parent.parent
    subprocess.run(
        [
            tilt,
            "-input",
            "noise.st",
            "-output",
            "noise.rec",
            "-TILTFILE",
            "noise.tlt",
            "-THICKNESS",
            str(size),
            "-MODE",
            "2",
            "-PERPENDICULAR",
        ],
        cwd=tmp_path,
        env={"IMOD_DIR": str(imod_dir), "PATH": f"{Path(tilt).parent}:/usr/bin:/bin"},
        check=True,
        capture_output=True,
    )
    _write_canonical_zarr(
        tmp_path / "noise.rec", tmp_path / "canonical.zarr", voxel_spacing_angstrom=10.0
    )
    canonical = np.asarray(cast(Any, zarr.open(tmp_path / "canonical.zarr", mode="r"))[:])

    low, high = tilt_range(angles.tolist())
    given = _contrast_inside(to_isonet2_orientation(canonical), low, high)
    mirrored = _contrast_inside(to_isonet2_orientation(canonical), -high, -low)
    canonical_given = _contrast_inside(canonical, low, high)
    canonical_mirrored = _contrast_inside(canonical, -high, -low)

    assert given > mirrored + 2.0, (given, mirrored)
    assert canonical_mirrored > canonical_given + 2.0, (canonical_given, canonical_mirrored)


def _isonet2_mw2d(dim: int, missing_angle: tuple[float, float]) -> np.ndarray:
    """IsoNet/utils/missing_wedge.py mw2D (2.0.0-beta and 2.1.0), tilt_step None."""

    mask = np.zeros((dim, dim), dtype=np.float32)
    missing = 90 - np.asarray(missing_angle, dtype=float)
    for i in range(dim):
        for j in range(dim):
            y = i - dim / 2
            x = j - dim / 2
            theta = 90.0 if x == 0 else float(np.rad2deg(abs(np.arctan(y / x))))
            if x > 0 and y > 0 and theta < missing[1]:
                mask[i, j] = 1
            if x < 0 and y < 0 and theta < missing[1]:
                mask[i, j] = 1
            if x > 0 and y < 0 and theta < missing[0]:
                mask[i, j] = 1
            if x < 0 and y > 0 and theta < missing[0]:
                mask[i, j] = 1
            if int(y) == 0:
                mask[i, j] = 1
    return mask


def _contrast_inside(volume_zyx: np.ndarray, tilt_min: float, tilt_max: float) -> float:
    """Mean log power inside minus outside IsoNet2's sampled region, mid frequencies.

    IsoNet2 (data_sequence.py) asks mw3D for missingAngle [90 + min, 90 - max]
    and indexes the mask as (kz, kx) of fftshift(fftn(volume)), the same along ky.
    """

    dim = volume_zyx.shape[0]
    assert volume_zyx.shape == (dim, dim, dim)
    spectrum = np.fft.fftshift(np.fft.fftn(volume_zyx - volume_zyx.mean()))
    log_power = np.log((np.abs(spectrum) ** 2).mean(axis=1) + 1e-30)
    mask = _isonet2_mw2d(dim, (90 + tilt_min, 90 - tilt_max)).astype(bool)
    rows, columns = np.mgrid[:dim, :dim]
    radius = np.hypot(rows - dim / 2, columns - dim / 2)
    ring = (radius > 0.1 * dim) & (radius < 0.4 * dim)
    return float(log_power[ring & mask].mean() - log_power[ring & ~mask].mean())


def _defocus_file(tmp_path: Path, views: list[tuple[float, float]]) -> Path:
    """An IMOD version 2 .defocus file: view, view, angle, angle, defocus (nm)."""

    lines = [
        f"{index} {index} {angle:.2f} {angle:.2f} {defocus:.1f}" + (" 2" if index == 1 else "")
        for index, (angle, defocus) in enumerate(views, start=1)
    ]
    path = tmp_path / "TS.defocus"
    path.write_text("\n".join(lines) + "\n")
    return path


def _read_star(path: Path) -> list[dict[str, str]]:
    columns: list[str] = []
    rows: list[dict[str, str]] = []
    for line in path.read_text().splitlines():
        if line.startswith("_"):
            columns.append(line.split()[0][1:])
        elif columns and line.strip():
            rows.append(dict(zip(columns, line.split(), strict=True)))
    return rows


def _option(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]
