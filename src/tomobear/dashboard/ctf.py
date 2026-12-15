"""A series' CTF for the page: the PDF's CTF page (reports/sections/ctf.py) as data.

The values are `reports.collect.load_ctf`'s, the table the PDF draws: one row per tilt
the CTF was fitted on, paired with its view by z value, with the dose from the
manifest, the tilts without Thon rings (kept with an interpolated defocus, or left out
of the tomogram) and the angles as aligned. The numbers under the charts follow the
PDF's corner (`_numbers` there): means over the tilts the tomogram kept, astigmatism
only where it was fitted.

CTFFIND's diagnostic images, one per fitted tilt in the table's order, are cut one at
a time when a page asks, on the PDF's scale (1st to 99th percentile) and drawn with
the first row at the bottom, as the PDF draws them.

The CTF has a key of its own, so a new fit cuts these again and nothing else: the
tomogram's slabs keep theirs.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from tomobear.artifacts import ArtifactRegistry
from tomobear.models import Artifact, TiltSeriesManifest
from tomobear.reports.collect import CtfTable, SeriesArtifacts, lineage_qc, load_ctf

CTF_FORMAT = 1
"""Raised whenever what the CTF cache holds changes."""

PICTURE = re.compile(r"^ctf_(\d{3})\.png$")


def _stamp(path: str | Path | None) -> list[Any] | None:
    if not path:
        return None
    file = Path(path)
    if not file.exists():
        return [str(file), None]
    stat = file.stat()
    return [str(file), stat.st_mtime_ns, stat.st_size]


def ctf_key(registry: ArtifactRegistry, artifacts: SeriesArtifacts) -> str | None:
    """A hash of what the CTF view is read from; None when the series has no CTF."""

    model = artifacts.ctf_model
    if model is None:
        return None
    by_id = {artifact.id: artifact for artifact in registry.artifacts}
    parents = [by_id[one] for one in model.parent_ids if one in by_id]
    source = [
        CTF_FORMAT,
        model.id,
        _stamp(model.path),
        _stamp(model.parameters.get("summary_path")),
        _stamp(model.parameters.get("diagnostic_path")),
        [[parent.id, _stamp(parent.path)] for parent in parents],
        model.parameters.get("interpolated_z_values"),
        model.parameters.get("excluded_z_values"),
    ]
    return hashlib.sha1(json.dumps(source, default=str).encode()).hexdigest()[:16]


def read_ctf(registry: ArtifactRegistry, artifacts: SeriesArtifacts,
             manifest: TiltSeriesManifest) -> tuple[CtfTable, dict[str, Any]]:
    """The PDF's table, and the QC record of the CTF estimation as the PDF reads it."""

    model: Artifact | None = artifacts.ctf_model
    if model is None:
        raise KeyError(f"{manifest.tilt_series_id} has no CTF model")
    qc = lineage_qc(registry, artifacts.roots())
    table = load_ctf(registry, model, manifest, qc)
    record = qc.get("ctf_estimation")
    verdict = {"status": record.status, "warnings": list(record.warnings)} if record else None
    return table, {"qc": verdict}


def _number(value: Any) -> float | None:
    number = float(value)
    return number if np.isfinite(number) else None


def ctf_document(table: CtfTable, extra: dict[str, Any]) -> dict[str, Any]:
    from tomobear.reports.sections.ctf import fit_sampling

    count = len(table.z_value)
    no_rings = table.no_rings
    left_out = (np.asarray(table.left_out, bool) if table.left_out is not None
                else np.zeros(count, bool))
    fit = table.fit_resolution_angstrom
    views = []
    for row in range(count):
        views.append({
            "row": row,
            "z": int(table.z_value[row]),
            "tilt_deg": float(table.tilt_angle_deg[row]),
            "collected_deg": (float(table.collected_angle_deg[row])
                              if table.collected_angle_deg is not None else None),
            "defocus1_um": float(table.defocus1_um[row]),
            "defocus2_um": float(table.defocus2_um[row]),
            "fit_angstrom": _number(fit[row]) if fit is not None else None,
            "dose": float(table.dose[row]) if table.dose is not None else None,
            "no_rings": bool(no_rings[row]),
            "left_out": bool(left_out[row]),
        })
    return {
        "backend": table.backend,
        "sampling": fit_sampling(table),
        "voltage_kv": table.voltage_kv,
        "spherical_aberration_mm": table.spherical_aberration_mm,
        "amplitude_contrast": table.amplitude_contrast,
        "hint_defocus_um": table.hint_defocus_um,
        "nyquist_angstrom": table.nyquist_angstrom,
        "views": views,
        "diagnostics": diagnostic_count(table),
        "diagnostic_path": str(table.diagnostic_path) if table.diagnostic_path else None,
        "numbers": numbers(table),
        **extra,
    }


def numbers(table: CtfTable) -> list[str]:
    """The PDF corner's lines (reports/sections/ctf.py `_numbers`), without the run time
    and the QC, which the page shows apart."""

    kept = ~np.asarray(table.left_out, bool) if table.left_out is not None \
        else np.ones(len(table.z_value), bool)
    mean = table.mean_defocus_um[kept]
    fitted = kept & ~np.asarray(table.interpolated, bool) if table.interpolated is not None \
        else kept
    astigmatism_nm = np.abs(table.defocus1_um - table.defocus2_um)[fitted] * 1000.0
    lines = []
    if mean.size:
        lines += [f"Mean defocus {float(np.mean(mean)):.2f} µm, range "
                  f"{float(np.min(mean)):.2f} to {float(np.max(mean)):.2f} µm"]
    if astigmatism_nm.size:
        lines.append(f"Mean astigmatism {float(np.mean(astigmatism_nm)):.0f} nm")
    if table.fit_resolution_angstrom is not None:
        fit = table.fit_resolution_angstrom
        reached = np.where(table.no_rings, np.nan, fit)
        near_zero = table.nearest_view(0.0)
        if np.isfinite(reached).any():
            best = int(np.nanargmin(reached))
            lines.append(f"Best fit {fit[best]:.1f} Å, at {table.tilt_angle_deg[best]:+.0f}°")
        at_zero = ("no Thon rings" if table.no_rings[near_zero]
                   else f"{fit[near_zero]:.1f} Å")
        lines.append(f"At {table.tilt_angle_deg[near_zero]:+.0f}°: {at_zero}")
    if table.dose is not None:
        lines.append(f"Dose {float(np.min(table.dose)):.0f} to "
                     f"{float(np.max(table.dose)):.0f} e⁻/Å²")
    return lines


def diagnostic_count(table: CtfTable) -> int:
    path = table.diagnostic_path
    if path is None or not Path(path).is_file():
        return 0
    import mrcfile  # type: ignore[import-untyped]

    with mrcfile.mmap(path, mode="r", permissive=True) as handle:
        data = handle.data
        return int(data.shape[0]) if data.ndim == 3 else 1


def diagnostic_image(path: str | None, row: int) -> tuple[np.ndarray, tuple[float, float]]:
    """CTFFIND's diagnostic for one row, and the PDF's scale for it."""

    import mrcfile

    if not path:
        raise KeyError("this CTF has no diagnostic images")
    with mrcfile.mmap(path, mode="r", permissive=True) as handle:
        stack = handle.data
        if stack.ndim == 3:
            if not 0 <= row < stack.shape[0]:
                raise KeyError(f"no diagnostic image {row}")
            image = np.asarray(stack[row], dtype=np.float32)
        else:
            if row != 0:
                raise KeyError(f"no diagnostic image {row}")
            image = np.asarray(stack, dtype=np.float32)
    low, high = np.percentile(image, [1, 99])
    return image, (float(low), float(high))
