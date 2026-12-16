"""Which side of the missing wedge did IsoNet2 fill, on a real tomogram?

Usage:
    python scripts/isonet2_wedge_fill.py --registry outputs/chlamy/artifacts.json \\
        --model isonet2_model:<name>       # every tomogram that model restored
    python scripts/isonet2_wedge_fill.py --registry outputs/chlamy/artifacts.json \\
        --restored '<series>:tomogram:full:isonet2:<name>:<variant>'

The goal: after a trial run, to see that IsoNet2 put power where the tilt series
recorded none, not in the mirror of that region. The orientation it is given
was measured with IMOD on random images (docs/isonet2_backend.md). This repeats
the question on real data, against the IsoNet2 that actually ran.

Both volumes, the tomogram and its restored version, are taken in the
orientation IsoNet2 was given (the canonical one reversed in z). Their power
spectra are averaged over ky. In the (kz, kx) plane, a tilt theta of
[tilt_min, tilt_max] samples the line kz = tan(theta) kx. The plane is then
split by that range and by its mirror [-tilt_max, -tilt_min]:

    both       sampled, and so is the mirror: a reference
    recorded   sampled; the mirror says missing
    missing    not sampled; the mirror says sampled  <- the true wedge side
    neither    missing either way

The table gives each region's mean log power before and after, at 0.05 to 0.2
cycles per voxel, relative to `both`. That cancels IsoNet2's own
normalisation. If IsoNet2 filled the true wedge, `missing` rises well above
`recorded`. If it had been given the mirror, `recorded` would rise instead.
When the tilt range is nearly symmetric, the two side regions are thin and the
check cannot tell the sides apart: the script says so.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import zarr

REGIONS = ("both", "recorded", "missing", "neither")
LOW, HIGH = 0.05, 0.2
"""The frequency band, in cycles per voxel."""
MIN_PIXELS = 200
"""Fewest (kz, kx) samples a side region needs before its mean is read."""


def region_masks(shape_zx: tuple[int, int], tilt_min: float, tilt_max: float) -> dict[str, Any]:
    """Boolean masks over the fftshifted (kz, kx) plane, restricted to the band."""

    kz = np.fft.fftshift(np.fft.fftfreq(shape_zx[0]))[:, None]
    kx = np.fft.fftshift(np.fft.fftfreq(shape_zx[1]))[None, :]
    radius = np.hypot(kz, kx)
    band = (radius >= LOW) & (radius <= HIGH)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.degrees(np.arctan(kz / kx))
    phi = np.where(kx == 0, 90.0, phi)
    # Strict, as IsoNet2's mw2D is: a line exactly at a range end counts as missing.
    sampled = (phi > tilt_min) & (phi < tilt_max)
    mirror = (phi > -tilt_max) & (phi < -tilt_min)
    return {
        "both": band & sampled & mirror,
        "recorded": band & sampled & ~mirror,
        "missing": band & ~sampled & mirror,
        "neither": band & ~sampled & ~mirror,
    }


def log_power_zx(volume_zyx: np.ndarray) -> np.ndarray:
    data = np.asarray(volume_zyx, dtype=np.float64)
    spectrum = np.fft.fftshift(np.fft.fftn(data - data.mean()))
    return cast(np.ndarray, np.log((np.abs(spectrum) ** 2).mean(axis=1) + 1e-30))


def region_means(volume_zyx: np.ndarray, masks: dict[str, Any]) -> dict[str, float]:
    power = log_power_zx(volume_zyx)
    return {
        name: float(power[mask].mean()) if mask.any() else float("nan")
        for name, mask in masks.items()
    }


def compare(
    before_zyx: np.ndarray, after_zyx: np.ndarray, tilt_min: float, tilt_max: float
) -> dict[str, dict[str, float]]:
    """Per region: log power before and after, each relative to `both`, and the change."""

    masks = region_masks((before_zyx.shape[0], before_zyx.shape[2]), tilt_min, tilt_max)
    before = region_means(before_zyx, masks)
    after = region_means(after_zyx, masks)
    table = {}
    for name in REGIONS:
        b = before[name] - before["both"]
        a = after[name] - after["both"]
        table[name] = {
            "pixels": float(masks[name].sum()),
            "before": b,
            "after": a,
            "change": a - b,
        }
    return table


def _crop_yx(volume: Any, size: int) -> np.ndarray:
    _, ny, nx = volume.shape
    y0 = max((ny - size) // 2, 0)
    x0 = max((nx - size) // 2, 0)
    return np.asarray(volume[:, y0 : y0 + size, x0 : x0 + size], dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--registry", type=Path, required=True)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--restored", help="id of one denoised_tomogram")
    which.add_argument("--model", help="id of a restoration_model: every tomogram it restored")
    parser.add_argument(
        "--crop", type=int, default=256, help="central y, x extent to read (default 256)"
    )
    args = parser.parse_args(argv)

    from tomobear.artifacts import ArtifactRegistry
    from tomobear.models import ArtifactKind

    registry = ArtifactRegistry.load(args.registry)
    if args.restored is not None:
        restored = [registry.get(args.restored)]
    else:
        restored = [
            artifact
            for artifact in registry.by_kind(ArtifactKind.DENOISED_TOMOGRAM)
            if artifact.parameters.get("restoration_model_id") == args.model
        ]
        if not restored:
            print(f"no tomogram restored by {args.model} in {args.registry}", file=sys.stderr)
            return 1
    for index, artifact in enumerate(restored):
        if index:
            print()
        _report(registry, artifact, args.crop)
    return 0


def _report(registry: Any, restored: Any, crop: int) -> None:
    from tomobear.backends.isonet2 import to_isonet2_orientation

    source = registry.get(str(restored.parameters["input_tomogram_id"]))
    tilt_min = float(restored.parameters["tilt_min_deg"])
    tilt_max = float(restored.parameters["tilt_max_deg"])
    before = to_isonet2_orientation(_crop_yx(cast(Any, zarr.open(source.path, mode="r")), crop))
    after = to_isonet2_orientation(_crop_yx(cast(Any, zarr.open(restored.path, mode="r")), crop))
    table = compare(before, after, tilt_min, tilt_max)

    print(f"restored:   {restored.id}")
    print(f"tomogram:   {source.id}")
    print(
        f"tilt range: {tilt_min:+.1f} .. {tilt_max:+.1f} "
        f"(mirror {-tilt_max:+.1f} .. {-tilt_min:+.1f})"
    )
    print(f"band:       {LOW}-{HIGH} cycles/voxel; log power relative to 'both'")
    print(f"{'region':10s} {'pixels':>7s} {'before':>8s} {'after':>8s} {'change':>8s}")
    for name in REGIONS:
        row = table[name]
        print(
            f"{name:10s} {int(row['pixels']):7d} {row['before']:+8.2f} {row['after']:+8.2f} "
            f"{row['change']:+8.2f}"
        )
    thin = [name for name in ("recorded", "missing") if table[name]["pixels"] < MIN_PIXELS]
    if thin:
        print(
            f"The range is nearly symmetric: {', '.join(thin)} has under {MIN_PIXELS} "
            "samples, so this tomogram cannot tell the two sides apart."
        )
        return
    rose = "missing" if table["missing"]["change"] > table["recorded"]["change"] else "recorded"
    print(
        f"More power was added on the '{rose}' side "
        f"({table['missing']['change']:+.2f} on 'missing' vs "
        f"{table['recorded']['change']:+.2f} on 'recorded'). 'missing' is the side the "
        "tilt series did not record."
    )


if __name__ == "__main__":
    sys.exit(main())
