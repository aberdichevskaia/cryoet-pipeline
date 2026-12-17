"""What IsoNet2 is given and how its commands are written, without running it.

IsoNet2 (github.com/IsoNet-cryoET/IsoNet2) trains one network per dataset and
applies it to tomograms. Everything here is pure: the volumes it reads, the
STAR file that lists them, and its `refine` and `predict` command lines. The
backend in restoration.py runs them.

Orientation. IsoNet2 reads a tomogram with mrcfile, so as (z, y, x), and builds
its missing wedge in the (kz, kx) plane (IsoNet/utils/missing_wedge.py, called
with missingAngle = [90 + tilt_min, 90 - tilt_max] in
IsoNet/models/data_sequence.py): a tilt theta of [tilt_min, tilt_max] samples
the line kz = tan(theta) kx of fftshift(fftn(volume)). The pipeline's canonical
volume is IMOD tilt's output transposed, the standard orientation reversed in z
(relion_export.py), and that reversal turns the wedge over: measured on
2026-12-15 by reconstructing random tilt images over -60..+20 with IMOD tilt
-PERPENDICULAR and our transpose, the canonical volume's sampled region is
[-20, +60] in IsoNet2's terms, and the standard orientation's is [-60, +20]
(the test `test_isonet2_wedge_matches_imod_reconstruction` repeats it). So
IsoNet2 is given the standard orientation, the canonical volume reversed in z,
with the tilt range as reconstruction used it, and its output is reversed back.
The same holds in IsoNet2 2.0.0-beta and 2.1.0: both files are identical there.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tomobear.imod_defocus import read_imod_defocus_file

STAR_COLUMNS = (
    "rlnIndex",
    "rlnTomoName",
    "rlnTomoReconstructedTomogramHalf1",
    "rlnTomoReconstructedTomogramHalf2",
    "rlnPixelSize",
    "rlnDefocus",
    "rlnVoltage",
    "rlnSphericalAberration",
    "rlnAmplitudeContrast",
    "rlnDeconvTomoName",
    "rlnMaskBoundary",
    "rlnMaskName",
    "rlnTiltMin",
    "rlnTiltMax",
    "rlnBoxFile",
    "rlnNumberSubtomo",
    "rlnCorrectedTomoName",
)
"""The columns IsoNet2's own prepare_star writes, in its order (2.0.0-beta and
2.1.0). Written here rather than by prepare_star because prepare_star takes one
tilt range for every tomogram, and each series has its own."""

INPUT_COLUMN = "rlnTomoName"
"""refine and predict default to rlnDeconvTomoName, which a STAR without
deconvolution holds as the string "None": predict would then open a file
called None. Full tomograms are named here, so this column is passed always."""


def to_isonet2_orientation(canonical_zyx: np.ndarray) -> np.ndarray:
    """The canonical volume as IsoNet2 is given it: reversed in z (module docstring)."""

    if canonical_zyx.ndim != 3:
        raise ValueError(f"expected a (z, y, x) volume, got shape {canonical_zyx.shape}")
    return np.ascontiguousarray(canonical_zyx[::-1])


def from_isonet2_orientation(isonet2_zyx: np.ndarray) -> np.ndarray:
    """IsoNet2's output back in the canonical orientation."""

    return to_isonet2_orientation(isonet2_zyx)


def tilt_range(angles: Sequence[float]) -> tuple[float, float]:
    """The lowest and highest angle reconstruction used: IsoNet2's tilt_min, tilt_max.

    Valid for the volume as `to_isonet2_orientation` gives it, not for the
    canonical one, whose wedge lies at (-tilt_max, -tilt_min).
    """

    values = [float(angle) for angle in angles]
    if not values:
        raise ValueError("no tilt angles")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("tilt angles must be finite")
    return min(values), max(values)


def read_tilt_angles(path: Path) -> list[float]:
    """The angles of an IMOD .tlt file, one per view."""

    return [float(word) for word in path.read_text().split()]


@dataclass(frozen=True)
class ZeroTiltDefocus:
    defocus_angstrom: float
    angle_deg: float
    """The angle of the view it was read from, the one nearest 0 deg."""


def zero_tilt_defocus(
    defocus_path: Path,
    *,
    model_z_values: Sequence[int] | None = None,
    included_z_values: Sequence[int] | None = None,
) -> ZeroTiltDefocus:
    """IsoNet2's rlnDefocus: the mean defocus of the view nearest 0 deg, in A.

    IsoNet2 models one defocus per tomogram ("Defocus for zero tilt in
    angstroms", prepare_star). The CTF model's rows may cover views the
    tomogram was not built from; when both lists are known, only the
    tomogram's views are considered.
    """

    entries = read_imod_defocus_file(defocus_path)
    if (
        model_z_values is not None
        and included_z_values is not None
        and len(model_z_values) == len(entries)
    ):
        kept = set(included_z_values)
        entries = [entry for entry, z in zip(entries, model_z_values, strict=True) if z in kept]
    if not entries:
        raise ValueError(f"{defocus_path}: no defocus for the tomogram's views")
    nearest = min(entries, key=lambda entry: abs(entry.angle_start_deg))
    return ZeroTiltDefocus(
        defocus_angstrom=nearest.mean_defocus_nm * 10.0,
        angle_deg=nearest.angle_start_deg,
    )


@dataclass(frozen=True)
class StarTomogram:
    """One row of IsoNet2's tomograms.star."""

    full: Path | None
    pixel_size_angstrom: float
    defocus_angstrom: float
    voltage_kv: float
    spherical_aberration_mm: float
    amplitude_contrast: float
    tilt_min_deg: float
    tilt_max_deg: float
    number_subtomos: int
    half1: Path | None = None
    half2: Path | None = None
    mask: Path | None = None


def write_tomograms_star(rows: Sequence[StarTomogram], path: Path) -> None:
    """Write IsoNet2's tomograms.star, one data block, as prepare_star does."""

    if not rows:
        raise ValueError("no tomograms to list")
    lines = ["", "data_", "", "loop_"]
    lines += [f"_{name} #{index}" for index, name in enumerate(STAR_COLUMNS, start=1)]
    for index, row in enumerate(rows, start=1):
        values = {
            "rlnIndex": str(index),
            "rlnTomoName": _path_or_none(row.full),
            "rlnTomoReconstructedTomogramHalf1": _path_or_none(row.half1),
            "rlnTomoReconstructedTomogramHalf2": _path_or_none(row.half2),
            "rlnPixelSize": f"{row.pixel_size_angstrom:.6f}",
            "rlnDefocus": f"{row.defocus_angstrom:.1f}",
            "rlnVoltage": f"{row.voltage_kv:g}",
            "rlnSphericalAberration": f"{row.spherical_aberration_mm:g}",
            "rlnAmplitudeContrast": f"{row.amplitude_contrast:g}",
            "rlnDeconvTomoName": "None",
            "rlnMaskBoundary": "None",
            "rlnMaskName": _path_or_none(row.mask),
            "rlnTiltMin": f"{row.tilt_min_deg:.2f}",
            "rlnTiltMax": f"{row.tilt_max_deg:.2f}",
            "rlnBoxFile": "None",
            "rlnNumberSubtomo": str(row.number_subtomos),
            "rlnCorrectedTomoName": "None",
        }
        lines.append(" ".join(values[name] for name in STAR_COLUMNS))
    path.write_text("\n".join(lines) + "\n")


def _path_or_none(path: Path | None) -> str:
    if path is None:
        return "None"
    text = str(path.resolve())
    if any(character.isspace() for character in text):
        raise ValueError(f"IsoNet2's STAR cannot hold a path with spaces: {text}")
    return text


@dataclass(frozen=True)
class RefineSettings:
    """The refine options this pipeline sets; IsoNet2's defaults for the rest."""

    method: str = "isonet2"
    epochs: int = 50
    save_interval: int = 10
    cube_size: int = 96
    arch: str = "unet-medium"
    ctf_mode: str = "network"
    is_ctf_flipped: bool = True
    bfactor: float = 0.0
    mw_weight: float = -1.0
    gpu_ids: str | None = None
    ncpus: int | None = None

    def __post_init__(self) -> None:
        if self.method not in {"isonet2", "isonet2-n2n"}:
            raise ValueError(f"method must be isonet2 or isonet2-n2n, not {self.method!r}")
        if self.ctf_mode not in {"None", "phase_only", "network", "wiener"}:
            raise ValueError(f"unknown CTF_mode {self.ctf_mode!r}")
        if self.epochs < 1 or self.save_interval < 1:
            raise ValueError("epochs and save_interval must be at least 1")
        # refine trains in rounds of save_interval epochs, range(save_interval,
        # epochs + 1, save_interval): with fewer epochs than that it trains none
        # and writes no model; a remainder is silently left untrained.
        if self.epochs % self.save_interval:
            raise ValueError(
                f"epochs ({self.epochs}) must be a multiple of save_interval "
                f"({self.save_interval}): IsoNet2 refine trains whole rounds only"
            )
        if self.cube_size < 16:
            raise ValueError("cube_size must be at least 16")

    @property
    def mixed_precision(self) -> bool:
        """IsoNet2's float16 training, off only where its own refine crashes.

        Method isonet2 applies the CTF filter (network or wiener) to the
        network's float16 output before casting it to float32 (models/train.py,
        2.0.0b and 2.1.0 alike), and torch's cuFFT takes float16 only on edges
        that are powers of two: cube 96 failed on max with "cuFFT only supports
        dimensions whose sizes are powers of two" (job 4188267). isonet2-n2n
        casts first, so it keeps float16 at any cube.
        """

        cube = self.cube_size
        return not (
            self.method == "isonet2"
            and self.ctf_mode in {"network", "wiener"}
            and cube & (cube - 1) != 0
        )


def refine_command(
    executable: Path,
    star_path: Path,
    output_dir: Path,
    settings: RefineSettings,
) -> list[str]:
    command = [
        str(executable),
        "refine",
        str(star_path),
        "--output_dir",
        str(output_dir),
        "--method",
        settings.method,
        "--arch",
        settings.arch,
        "--cube_size",
        str(settings.cube_size),
        "--epochs",
        str(settings.epochs),
        "--save_interval",
        str(settings.save_interval),
        # IsoNet2 2.0.0-beta defaults CTF_mode to None, 2.1.0 to network: always say it.
        "--CTF_mode",
        settings.ctf_mode,
        "--isCTFflipped",
        str(settings.is_ctf_flipped),
        "--bfactor",
        f"{settings.bfactor:g}",
        "--mw_weight",
        f"{settings.mw_weight:g}",
        "--mixed_precision",
        str(settings.mixed_precision),
    ]
    if settings.method == "isonet2":
        command += ["--input_column", INPUT_COLUMN]
    if settings.gpu_ids is not None:
        command += ["--gpuID", settings.gpu_ids]
    if settings.ncpus is not None:
        command += ["--ncpus", str(settings.ncpus)]
    return command


def model_file(output_dir: Path, settings: RefineSettings) -> Path:
    """Where refine leaves the last network: network_{method}_{arch}_{cube}_full.pt."""

    return output_dir / f"network_{settings.method}_{settings.arch}_{settings.cube_size}_full.pt"


def predict_command(
    executable: Path,
    star_path: Path,
    model_path: Path,
    output_dir: Path,
    *,
    is_ctf_flipped: bool,
    gpu_ids: str | None = None,
) -> list[str]:
    """predict reads cube size, CTF mode and method from the model; the flip it
    is told again, as training was (it is not stored with the network)."""

    command = [
        str(executable),
        "predict",
        str(star_path),
        str(model_path),
        "--output_dir",
        str(output_dir),
        "--input_column",
        INPUT_COLUMN,
        "--isCTFflipped",
        str(is_ctf_flipped),
        "--save_slices",
        "False",
    ]
    if gpu_ids is not None:
        command += ["--gpuID", gpu_ids]
    return command
