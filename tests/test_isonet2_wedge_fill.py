from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import mrcfile
import numpy as np
import pytest
import zarr

from tomobear.backends.isonet2 import to_isonet2_orientation
from tomobear.backends.reconstruction import _write_canonical_zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import isonet2_wedge_fill  # noqa: E402
from test_isonet2 import _isonet2_mw2d  # noqa: E402


def test_sampled_regions_are_isonet2s_own_mask() -> None:
    """The script's 'sampled' is the region IsoNet2's mw2D keeps, in the band."""

    dim = 64
    for tilt_min, tilt_max in ((-60.0, 21.0), (-45.0, 54.0)):
        masks = isonet2_wedge_fill.region_masks((dim, dim), tilt_min, tilt_max)
        band = masks["both"] | masks["recorded"] | masks["missing"] | masks["neither"]
        ours = masks["both"] | masks["recorded"]
        theirs = _isonet2_mw2d(dim, (90 + tilt_min, 90 - tilt_max)).astype(bool)
        disagree = (ours != theirs) & band
        assert disagree.sum() == 0, np.argwhere(disagree)


def _imod(program: str) -> str | None:
    found = shutil.which(program)
    if found:
        return found
    bundled = Path("/Applications/IMOD/bin") / program
    return str(bundled) if bundled.is_file() else None


@pytest.mark.skipif(_imod("tilt") is None, reason="IMOD's tilt is not installed")
def test_power_added_on_the_unrecorded_side_reads_as_missing(tmp_path: Path) -> None:
    """A stand-in for a correct fill: the same noise reconstructed over the mirrored range.

    IMOD reconstructs random images over -60..+21, and again over +60..-21 (the
    angles negated). Adding the second to the first puts power where the first
    recorded none, as a correct fill would; the script must call that side
    'missing'. Adding the first to itself must change neither side.
    """

    size = 64
    angles = np.arange(-60.0, 21.01, 3.0)
    rng = np.random.default_rng(1)
    images = rng.standard_normal((len(angles), size, size)).astype(np.float32)
    recorded = _reconstruct(tmp_path / "a", images, angles)
    mirrored = _reconstruct(tmp_path / "b", images, -angles)

    filled = isonet2_wedge_fill.compare(
        recorded, recorded + mirrored, float(angles.min()), float(angles.max())
    )
    doubled = isonet2_wedge_fill.compare(
        recorded, 2 * recorded, float(angles.min()), float(angles.max())
    )

    assert filled["missing"]["change"] > filled["recorded"]["change"] + 2.0, filled
    assert abs(doubled["missing"]["change"]) < 0.01
    assert abs(doubled["recorded"]["change"]) < 0.01


def _reconstruct(folder: Path, images: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """IMOD tilt as reconstruction.py calls it, made canonical, then given to IsoNet2."""

    tilt = _imod("tilt")
    assert tilt is not None
    folder.mkdir()
    order = np.argsort(angles)
    with mrcfile.new(folder / "noise.st") as stack:
        stack.set_data(np.ascontiguousarray(images[order]))
        stack.voxel_size = 10.0
    (folder / "noise.tlt").write_text("".join(f"{a:.2f}\n" for a in angles[order]))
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
            str(images.shape[1]),
            "-MODE",
            "2",
            "-PERPENDICULAR",
        ],
        cwd=folder,
        env={
            "IMOD_DIR": str(Path(tilt).parent.parent),
            "PATH": f"{Path(tilt).parent}:/usr/bin:/bin",
        },
        check=True,
        capture_output=True,
    )
    _write_canonical_zarr(folder / "noise.rec", folder / "c.zarr", voxel_spacing_angstrom=10.0)
    canonical = np.asarray(cast(Any, zarr.open(folder / "c.zarr", mode="r"))[:])
    return to_isonet2_orientation(canonical)
