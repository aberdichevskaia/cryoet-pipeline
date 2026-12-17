"""IsoNet2 restoration: train one network on a set of tomograms, apply it to each.

Training is dataset-scoped: `IsoNet2Trainer.train` takes the tomograms of
several series, writes them as IsoNet2 reads them (backends/isonet2.py: the
standard orientation, the tilt range reconstruction used, the defocus of the
view nearest 0 deg) and runs `isonet.py refine`. The network is registered as a
`restoration_model` artifact scoped to every series it saw.

Prediction is per series: `IsoNet2RestorationBackend.denoise` applies such a
model to one tomogram and registers the result as a `denoised_tomogram`, beside
the tomogram it came from, which stays the one the pipeline's later steps take
by default.

Two methods. `isonet2` trains and predicts on full tomograms. `isonet2-n2n`
(Noise2Noise) trains on the even and odd half tomograms of each series
(reconstruct-halves); its prediction is IsoNet2's average of the two halves'
predictions, registered as the restored version of the full tomogram.

Whether the input was phase flipped is not a setting: it is what reconstruction
recorded on the tomogram (`ctf_corrected`), handed to IsoNet2 as isCTFflipped at
training and again at prediction, which must agree.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import mrcfile  # type: ignore[import-untyped]
import numpy as np
import zarr

from tomobear.artifacts import ArtifactRegistry
from tomobear.backends.alignment import CommandRunner, run_command
from tomobear.backends.command_log import write_command_log
from tomobear.backends.isonet2 import (
    RefineSettings,
    StarTomogram,
    ZeroTiltDefocus,
    from_isonet2_orientation,
    model_file,
    predict_command,
    refine_command,
    tilt_range,
    to_isonet2_orientation,
    write_tomograms_star,
)
from tomobear.backends.protocols import (
    BackendContext,
    DenoisingBackend,
    variant_label,
    variant_suffix,
)
from tomobear.models import (
    Artifact,
    ArtifactKind,
    AxisOrder,
    QcStatus,
    RetentionPolicy,
    StorageRole,
    TiltSeriesManifest,
    TomogramBranch,
    TomogramRestorationQc,
)

ORIENTATION_NOTE = "IMOD standard orientation: the canonical volume reversed in z"
PIXEL_TOLERANCE = 1e-3
"""Relative: a network is applied only at the pixel size it was trained at."""


@dataclass(frozen=True)
class RestorationInput:
    """One series' tomogram and what IsoNet2 needs besides its voxels.

    Resolved from the registry by the command line: the angles the tomogram was
    reconstructed from, the CTF model behind it, and whether it was phase flipped.
    """

    tomogram: Artifact
    tilt_series_id: str
    tilt_angles: tuple[float, ...]
    defocus: ZeroTiltDefocus
    voltage_kv: float
    spherical_aberration_mm: float
    amplitude_contrast: float
    ctf_corrected: bool
    halves: tuple[Artifact, Artifact] | None = None
    """The even and odd half tomograms of `tomogram`, for isonet2-n2n."""


class IsoNet2Trainer:
    """Train an IsoNet2 network on the tomograms of several series."""

    name = "isonet2"

    def __init__(self, command_runner: CommandRunner | None = None) -> None:
        self._command_runner = command_runner or run_command

    def train(
        self,
        inputs: Sequence[RestorationInput],
        context: BackendContext,
        *,
        model_name: str,
        settings: RefineSettings,
        subtomos_per_tomogram: int,
    ) -> Artifact:
        if not inputs:
            raise ValueError("training needs at least one tomogram")
        if subtomos_per_tomogram < 1:
            raise ValueError("subtomos_per_tomogram must be at least 1")
        n2n = settings.method == "isonet2-n2n"
        if n2n:
            for item in inputs:
                _check_halves(item)
        _check_model_name(model_name)
        series = [item.tilt_series_id for item in inputs]
        if len(set(series)) != len(series):
            raise ValueError(f"a series is listed twice: {series}")
        flipped = {item.ctf_corrected for item in inputs}
        if len(flipped) != 1:
            raise ValueError(
                "some tomograms are phase flipped and some are not; IsoNet2 takes one "
                "isCTFflipped for all of them"
            )
        is_flipped = flipped.pop()
        if settings.is_ctf_flipped != is_flipped:
            raise ValueError(
                f"isCTFflipped {settings.is_ctf_flipped} contradicts the tomograms, "
                f"which are {'' if is_flipped else 'not '}phase flipped"
            )
        pixel = _common_pixel_size(
            [item.tomogram for item in inputs]
            + [half for item in inputs for half in (item.halves or ()) if n2n]
        )
        shapes = {
            item.tilt_series_id: _validate_input_tomogram(item.tomogram, item.tilt_series_id)
            for item in inputs
        }

        overwrite = _bool_parameter(context, "overwrite", default=False)
        executable = _resolve_isonet2_executable(context)
        models_dir = context.output_dir / "restoration_models"
        run_dir = models_dir / model_name
        if run_dir.exists() and not overwrite:
            raise FileExistsError(f"a restoration model is already there: {run_dir}")
        models_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix=f".{model_name}-", dir=models_dir.resolve()) as tmp:
            work = Path(tmp)
            tomogram_dir = work / "tomograms"
            refine_dir = work / "refine"
            tomogram_dir.mkdir()
            rows: list[StarTomogram] = []
            summary_rows: list[dict[str, Any]] = []
            for item in inputs:
                full, half1, half2 = _write_inputs(item, tomogram_dir, pixel, n2n=n2n)
                low, high = tilt_range(item.tilt_angles)
                rows.append(
                    StarTomogram(
                        full=full,
                        half1=half1,
                        half2=half2,
                        pixel_size_angstrom=pixel,
                        defocus_angstrom=item.defocus.defocus_angstrom,
                        voltage_kv=item.voltage_kv,
                        spherical_aberration_mm=item.spherical_aberration_mm,
                        amplitude_contrast=item.amplitude_contrast,
                        tilt_min_deg=low,
                        tilt_max_deg=high,
                        number_subtomos=subtomos_per_tomogram,
                    )
                )
                summary_rows.append(
                    {
                        "tilt_series_id": item.tilt_series_id,
                        "tomogram_id": item.tomogram.id,
                        "shape": list(shapes[item.tilt_series_id]),
                        "tilt_min_deg": low,
                        "tilt_max_deg": high,
                        "defocus_angstrom": item.defocus.defocus_angstrom,
                        "defocus_view_angle_deg": item.defocus.angle_deg,
                        "half_tomogram_ids": [half.id for half in item.halves or () if n2n],
                    }
                )
            # The STAR names the tomograms by absolute path, so it is written
            # for where they will be, after the move below.
            final_rows = [_relocated(row, work, run_dir) for row in rows]
            star = work / "tomograms.star"
            write_tomograms_star(final_rows, star)
            # refine reads the STAR now, from the temporary folder: point it there.
            temporary_star = work / "tomograms_for_refine.star"
            write_tomograms_star(rows, temporary_star)

            command = refine_command(executable, temporary_star, refine_dir, settings)
            log = work / "refine.log"
            result = self._command_runner(command, cwd=work, env=dict(os.environ))
            write_command_log(log, (command, result))
            if result.returncode != 0:
                kept = models_dir / f"{model_name}.failed"
                if kept.exists():
                    _remove_path(kept)
                shutil.copytree(work, kept, ignore=shutil.ignore_patterns("tomograms"))
                raise RuntimeError(
                    f"IsoNet2 refine failed with exit code {result.returncode}; see "
                    f"{kept / 'refine.log'}"
                )
            network = model_file(refine_dir, settings)
            if not network.is_file():
                raise RuntimeError(f"IsoNet2 refine wrote no network at {network}")
            temporary_star.unlink()
            summary = work / "training.json"
            summary.write_text(
                json.dumps(
                    {
                        "model_name": model_name,
                        "orientation": ORIENTATION_NOTE,
                        "settings": settings.__dict__,
                        "subtomos_per_tomogram": subtomos_per_tomogram,
                        "pixel_size_angstrom": pixel,
                        "tomograms": summary_rows,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
            if run_dir.exists():
                _remove_path(run_dir)
            work.replace(run_dir)
            # TemporaryDirectory's cleanup finds nothing left to remove.
            work.mkdir()

        network_path = run_dir / network.relative_to(work)
        return Artifact(
            id=f"isonet2_model:{model_name}",
            kind=ArtifactKind.RESTORATION_MODEL,
            path=network_path,
            parent_ids=[item.tomogram.id for item in inputs]
            + [half.id for item in inputs for half in (item.halves or ()) if n2n],
            pixel_spacing_angstrom=pixel,
            parameters={
                "backend": self.name,
                "tilt_series_ids": sorted(series),
                "model_name": model_name,
                "method": settings.method,
                "arch": settings.arch,
                "cube_size": settings.cube_size,
                "epochs": settings.epochs,
                "save_interval": settings.save_interval,
                "ctf_mode": settings.ctf_mode,
                "is_ctf_flipped": settings.is_ctf_flipped,
                "bfactor": settings.bfactor,
                "mw_weight": settings.mw_weight,
                "mixed_precision": settings.mixed_precision,
                "subtomos_per_tomogram": subtomos_per_tomogram,
                "input_tomogram_ids": [item.tomogram.id for item in inputs],
                "half_tomogram_ids": [
                    half.id for item in inputs for half in (item.halves or ()) if n2n
                ],
                "orientation": ORIENTATION_NOTE,
                "star_path": str(run_dir / "tomograms.star"),
                "summary_path": str(run_dir / "training.json"),
                "command_log_path": str(run_dir / "refine.log"),
            },
            software_versions={"isonet2": "external"},
            storage_role=StorageRole.CANONICAL,
            retention_policy=RetentionPolicy.KEEP,
            can_recompute=True,
            size_bytes=_path_size_bytes(run_dir),
        )


def train_and_register(
    trainer: IsoNet2Trainer,
    inputs: Sequence[RestorationInput],
    context: BackendContext,
    registry: ArtifactRegistry,
    *,
    model_name: str,
    settings: RefineSettings,
    subtomos_per_tomogram: int,
    replace_existing: bool = False,
) -> Artifact:
    model = trainer.train(
        inputs,
        context,
        model_name=model_name,
        settings=settings,
        subtomos_per_tomogram=subtomos_per_tomogram,
    )
    registry.add(model, replace=replace_existing)
    return model


class IsoNet2RestorationBackend:
    """Apply a trained IsoNet2 network to one tomogram.

    The context carries the model (`isonet2_model_artifact`) and the series'
    `restoration_input`, both resolved by the command line.
    """

    name = "isonet2"

    def __init__(self, command_runner: CommandRunner | None = None) -> None:
        self._command_runner = command_runner or run_command

    def denoise(
        self,
        tomogram: Artifact,
        manifest: TiltSeriesManifest,
        context: BackendContext,
    ) -> Artifact:
        """Return a canonical restored Zarr tomogram artifact."""

        voxel_spacing = _voxel_spacing(tomogram)
        shape = _validate_input_tomogram(tomogram, manifest.tilt_series_id)
        model = _model_parameter(context)
        item = _input_parameter(context)
        if item.tomogram.id != tomogram.id:
            raise ValueError("restoration_input describes another tomogram")
        _check_model_fits(model, item, voxel_spacing)
        model_name = str(model.parameters["model_name"])
        method = str(model.parameters.get("method", "isonet2"))
        n2n = method == "isonet2-n2n"
        if n2n:
            _check_halves(item)
        branch = _tomogram_branch(tomogram)
        overwrite = _bool_parameter(context, "overwrite", default=False)
        paths = _restoration_paths(
            context.output_dir,
            manifest,
            backend_name=self.name,
            branch=branch,
            model_name=model_name,
            label=variant_label(context),
        )
        _require_available_paths(paths.outputs, overwrite=overwrite)
        executable = _resolve_isonet2_executable(context)
        gpu_ids = _optional_string_parameter(context, "isonet2_gpu_id")
        is_flipped = bool(model.parameters["is_ctf_flipped"])

        paths.restoration_dir.mkdir(parents=True, exist_ok=True)
        paths.qc_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{manifest.tilt_series_id}-isonet2-",
            dir=paths.restoration_dir.resolve(),
        ) as temporary_directory:
            temporary_root = Path(temporary_directory)
            isonet_input_dir = temporary_root / "isonet_input"
            isonet_output_dir = temporary_root / "isonet_output"
            temporary_star = temporary_root / "tomograms.star"
            temporary_zarr = temporary_root / f"{manifest.tilt_series_id}_restored.zarr"
            temporary_report = temporary_root / "isonet2_qc.json"
            isonet_input_dir.mkdir()
            isonet_output_dir.mkdir()

            # n2n predicts each half and averages them (IsoNet2's own predict).
            full, half1, half2 = _write_inputs(item, isonet_input_dir, voxel_spacing, n2n=n2n)
            low, high = tilt_range(item.tilt_angles)
            write_tomograms_star(
                [
                    StarTomogram(
                        full=full,
                        half1=half1,
                        half2=half2,
                        pixel_size_angstrom=voxel_spacing,
                        defocus_angstrom=item.defocus.defocus_angstrom,
                        voltage_kv=item.voltage_kv,
                        spherical_aberration_mm=item.spherical_aberration_mm,
                        amplitude_contrast=item.amplitude_contrast,
                        tilt_min_deg=low,
                        tilt_max_deg=high,
                        number_subtomos=1,
                    )
                ],
                temporary_star,
            )
            # predict runs in temporary_root, so a path relative to the project's
            # folder would not open there (max, PROJECT=outputs/chlamy).
            command = predict_command(
                executable,
                temporary_star,
                model.path.resolve(),
                isonet_output_dir,
                is_ctf_flipped=is_flipped,
                gpu_ids=gpu_ids,
            )
            result = self._command_runner(command, cwd=temporary_root, env=dict(os.environ))
            write_command_log(paths.log, (command, result))
            if result.returncode != 0:
                raise RuntimeError(
                    f"IsoNet2 predict failed with exit code {result.returncode}; see {paths.log}"
                )

            restored_mrc = _find_isonet2_restored_mrc(isonet_output_dir)
            statistics = _write_isonet2_output_to_canonical_zarr(
                restored_mrc,
                temporary_zarr,
                expected_shape=shape,
                voxel_spacing_angstrom=voxel_spacing,
            )
            restored_id = (
                f"{manifest.tilt_series_id}:tomogram:{branch.value}:isonet2:{model_name}"
                f"{variant_suffix(context)}"
            )
            report = TomogramRestorationQc(
                tilt_series_id=manifest.tilt_series_id,
                backend=self.name,
                input_tomogram_id=tomogram.id,
                restored_tomogram_id=restored_id,
                tomogram_branch=branch,
                shape=shape,
                voxel_spacing_angstrom=voxel_spacing,
                minimum=statistics.minimum,
                maximum=statistics.maximum,
                mean=statistics.mean,
                standard_deviation=statistics.standard_deviation,
                finite=True,
                command_log_path=paths.log,
                status=QcStatus.PASS,
            )
            temporary_report.write_text(
                json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
            )
            _replace_output(temporary_zarr, paths.restored_zarr)
            _replace_output(temporary_report, paths.report)

        return Artifact(
            id=restored_id,
            variant=variant_label(context),
            kind=ArtifactKind.DENOISED_TOMOGRAM,
            path=paths.restored_zarr,
            parent_ids=[tomogram.id, *(half.id for half in item.halves or () if n2n), model.id],
            shape=shape,
            dtype="float32",
            axis_order=AxisOrder.ZYX,
            pixel_spacing_angstrom=voxel_spacing,
            binning=tomogram.binning,
            parameters={
                "backend": self.name,
                "tilt_series_id": manifest.tilt_series_id,
                "tomogram_branch": branch.value,
                "input_tomogram_id": tomogram.id,
                "restoration_method": method,
                "half_tomogram_ids": [half.id for half in item.halves or () if n2n],
                "restoration_model_id": model.id,
                "isonet2_model_path": str(model.path),
                "is_ctf_flipped": is_flipped,
                "tilt_min_deg": low,
                "tilt_max_deg": high,
                "defocus_angstrom": item.defocus.defocus_angstrom,
                "orientation": ORIENTATION_NOTE,
                "isonet2_output_mrc_name": restored_mrc.name,
                "command_log_path": str(paths.log),
                "qc_path": str(paths.report),
            },
            software_versions={
                "isonet2": "external",
                "zarr": _package_version("zarr"),
            },
            storage_role=StorageRole.CANONICAL,
            retention_policy=RetentionPolicy.KEEP,
            can_recompute=True,
            size_bytes=_path_size_bytes(paths.restored_zarr) + paths.report.stat().st_size,
        )


def restore_and_register(
    backend: DenoisingBackend,
    tomogram: Artifact,
    manifest: TiltSeriesManifest,
    context: BackendContext,
    registry: ArtifactRegistry,
    *,
    replace_existing: bool = False,
) -> list[Artifact]:
    """Restore a tomogram and register restored tomogram plus QC artifacts."""

    restored = backend.denoise(tomogram, manifest, context)
    qc_path = restored.parameters.get("qc_path")
    if not isinstance(qc_path, str):
        raise ValueError("restoration backend must record qc_path")
    model_name = restored.parameters.get("restoration_model_id")
    qc = Artifact(
        id=(
            f"{manifest.tilt_series_id}:qc:restoration:{restored.parameters['backend']}"
            + (f":{str(model_name).split(':', 1)[-1]}" if model_name else "")
            + variant_suffix(context)
        ),
        variant=variant_label(context),
        kind=ArtifactKind.QC,
        path=Path(qc_path),
        parent_ids=[restored.id],
        parameters={
            "qc_type": "tomogram_restoration",
            "backend": restored.parameters["backend"],
            "tilt_series_id": manifest.tilt_series_id,
            "tomogram_branch": restored.parameters.get("tomogram_branch", "full"),
            "status": QcStatus.PASS.value,
        },
        storage_role=StorageRole.QC,
        retention_policy=RetentionPolicy.KEEP,
        can_recompute=True,
        size_bytes=Path(qc_path).stat().st_size,
    )
    artifacts = [restored, qc]
    registry.extend(artifacts, replace=replace_existing)
    return artifacts


class _RestorationPaths:
    def __init__(
        self,
        *,
        restoration_dir: Path,
        qc_dir: Path,
        restored_zarr: Path,
        report: Path,
        log: Path,
    ) -> None:
        self.restoration_dir = restoration_dir
        self.qc_dir = qc_dir
        self.restored_zarr = restored_zarr
        self.report = report
        self.log = log

    @property
    def outputs(self) -> tuple[Path, ...]:
        return (self.restored_zarr, self.report, self.log)


@dataclass(frozen=True)
class _VolumeStatistics:
    minimum: float
    maximum: float
    mean: float
    standard_deviation: float


def _restoration_paths(
    output_root: Path,
    manifest: TiltSeriesManifest,
    *,
    backend_name: str,
    branch: TomogramBranch,
    model_name: str,
    label: str | None = None,
) -> _RestorationPaths:
    restoration_dir = output_root / "tomograms" / manifest.tilt_series_id
    qc_dir = output_root / "qc" / manifest.tilt_series_id / "restoration"
    prefix = f"{manifest.tilt_series_id}_{branch.value}_{backend_name}_{model_name}" + (
        f"_{label}" if label else ""
    )
    return _RestorationPaths(
        restoration_dir=restoration_dir,
        qc_dir=qc_dir,
        restored_zarr=restoration_dir / f"{prefix}.zarr",
        report=qc_dir / f"{prefix}_qc.json",
        log=restoration_dir / f"{prefix}.log",
    )


def _check_model_name(name: str) -> None:
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
    if not name or not set(name) <= allowed or name[0] in "._-":
        raise ValueError(
            f"model name {name!r}: use letters, digits, '.', '_' and '-', starting "
            "with a letter or digit"
        )


def _relocated(row: StarTomogram, old_root: Path, new_root: Path) -> StarTomogram:
    moved = {
        key: new_root / value.relative_to(old_root)
        for key in ("full", "half1", "half2", "mask")
        if isinstance(value := getattr(row, key), Path) and value.is_relative_to(old_root)
    }
    return StarTomogram(**{**row.__dict__, **moved})


def _write_inputs(
    item: RestorationInput, folder: Path, pixel: float, *, n2n: bool
) -> tuple[Path | None, Path | None, Path | None]:
    """The volumes of one series as IsoNet2 reads them: the full one, or the halves."""

    if not n2n:
        path = folder / f"{item.tilt_series_id}.mrc"
        _write_isonet2_input(item.tomogram.path, path, voxel_spacing_angstrom=pixel)
        return path, None, None
    assert item.halves is not None
    paths = []
    for half in item.halves:
        path = folder / f"{item.tilt_series_id}_{half.parameters['tomogram_branch']}.mrc"
        _write_isonet2_input(half.path, path, voxel_spacing_angstrom=pixel)
        paths.append(path)
    return None, paths[0], paths[1]


def _check_halves(item: RestorationInput) -> None:
    """The halves are the even and odd split of this very tomogram, in its frame."""

    if item.halves is None:
        raise ValueError(
            f"{item.tomogram.id} has no half tomograms: isonet2-n2n trains on the even "
            "and odd halves (reconstruct-halves)"
        )
    branches = [half.parameters.get("tomogram_branch") for half in item.halves]
    if branches != ["even", "odd"]:
        raise ValueError(f"expected the even then the odd half, got {branches}")
    shape = _validate_input_tomogram(item.tomogram, item.tilt_series_id)
    for half in item.halves:
        if half.parameters.get("full_tomogram_id") != item.tomogram.id:
            raise ValueError(f"{half.id} is not a half of {item.tomogram.id}")
        half_shape = _validate_input_tomogram(half, item.tilt_series_id)
        if half_shape != shape:
            raise ValueError(f"{half.id} is {half_shape}, {item.tomogram.id} {shape}")


def _common_pixel_size(tomograms: Sequence[Artifact]) -> float:
    sizes = [_voxel_spacing(tomogram) for tomogram in tomograms]
    first = sizes[0]
    for tomogram, size in zip(tomograms, sizes, strict=True):
        if abs(size - first) > PIXEL_TOLERANCE * first:
            raise ValueError(
                f"{tomogram.id} is at {size:g} A/px and {tomograms[0].id} at {first:g}: "
                "one network is trained at one pixel size"
            )
    return first


def _model_parameter(context: BackendContext) -> Artifact:
    model = context.parameters.get("isonet2_model_artifact")
    if not isinstance(model, Artifact):
        raise TypeError("context parameter 'isonet2_model_artifact' must be an Artifact")
    if model.kind is not ArtifactKind.RESTORATION_MODEL:
        raise ValueError(f"{model.id} is a {model.kind}, not a restoration model")
    if not model.path.is_file():
        raise FileNotFoundError(f"IsoNet2 network not found: {model.path}")
    return model


def _input_parameter(context: BackendContext) -> RestorationInput:
    item = context.parameters.get("restoration_input")
    if not isinstance(item, RestorationInput):
        raise TypeError("context parameter 'restoration_input' must be a RestorationInput")
    return item


def _check_model_fits(model: Artifact, item: RestorationInput, voxel_spacing: float) -> None:
    if bool(model.parameters.get("is_ctf_flipped")) != item.ctf_corrected:
        raise ValueError(
            f"{model.id} was trained on {'' if model.parameters.get('is_ctf_flipped') else 'un'}"
            f"flipped tomograms, and {item.tomogram.id} is "
            f"{'' if item.ctf_corrected else 'not '}phase flipped"
        )
    trained = model.pixel_spacing_angstrom
    if trained is None or abs(trained - voxel_spacing) > PIXEL_TOLERANCE * trained:
        raise ValueError(
            f"{model.id} was trained at {trained} A/px; {item.tomogram.id} is at "
            f"{voxel_spacing:g} A/px"
        )


def _validate_input_tomogram(tomogram: Artifact, tilt_series_id: str) -> tuple[int, int, int]:
    if tomogram.kind is not ArtifactKind.TOMOGRAM:
        raise ValueError(f"expected tomogram artifact, got {tomogram.kind}")
    if not tomogram.covers(tilt_series_id):
        raise ValueError(
            f"tomogram is for {tomogram.parameters.get('tilt_series_id')}, "
            f"expected {tilt_series_id}"
        )
    if tomogram.axis_order is not AxisOrder.ZYX:
        raise ValueError("restoration requires a canonical ZYX tomogram")
    if not tomogram.path.is_dir():
        raise FileNotFoundError(f"canonical tomogram Zarr not found: {tomogram.path}")
    zarr_array = cast(Any, zarr.open(tomogram.path, mode="r"))
    shape = tuple(int(axis_size) for axis_size in zarr_array.shape)
    if len(shape) != 3:
        raise ValueError(f"expected tomogram shape (z, y, x), got {shape}")
    if tomogram.shape is not None and tuple(tomogram.shape) != shape:
        raise ValueError(f"tomogram artifact shape {tomogram.shape} does not match {shape}")
    return cast(tuple[int, int, int], shape)


def _voxel_spacing(tomogram: Artifact) -> float:
    if tomogram.pixel_spacing_angstrom is None:
        raise ValueError("tomogram voxel spacing is required for IsoNet2 restoration")
    if not math.isfinite(tomogram.pixel_spacing_angstrom) or tomogram.pixel_spacing_angstrom <= 0:
        raise ValueError("tomogram voxel spacing must be finite and positive")
    return tomogram.pixel_spacing_angstrom


def _tomogram_branch(tomogram: Artifact) -> TomogramBranch:
    value = tomogram.parameters.get("tomogram_branch", TomogramBranch.FULL.value)
    return TomogramBranch(value)


def _resolve_isonet2_executable(context: BackendContext) -> Path:
    configured = context.parameters.get("isonet2_executable")
    if configured is not None:
        if not isinstance(configured, Path):
            raise TypeError("context parameter 'isonet2_executable' must be a Path")
        if not configured.is_file():
            raise FileNotFoundError(
                f"IsoNet2 executable not found: {configured} (from --isonet2-executable)"
            )
        return configured
    resolved = shutil.which("isonet.py")
    if resolved is not None:
        return Path(resolved)
    raise FileNotFoundError(
        "IsoNet2's isonet.py is not on PATH: load its module (on max: module load "
        "envs/isonet/v2.0-cu12.1) or pass --isonet2-executable"
    )


def _find_isonet2_restored_mrc(output_dir: Path) -> Path:
    candidates = sorted(
        path
        for path in output_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".mrc", ".rec"}
    )
    if not candidates:
        raise RuntimeError(f"IsoNet2 did not write a restored .mrc/.rec in {output_dir}")
    if len(candidates) > 1:
        joined = ", ".join(path.name for path in candidates)
        raise RuntimeError(f"IsoNet2 wrote multiple restored volumes in {output_dir}: {joined}")
    return candidates[0]


def _write_isonet2_input(
    zarr_path: Path,
    output_path: Path,
    *,
    voxel_spacing_angstrom: float,
) -> None:
    """The canonical tomogram as IsoNet2 is given it (backends/isonet2.py)."""

    source = cast(Any, zarr.open(zarr_path, mode="r"))
    data = np.asarray(source[:], dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("input tomogram contains nonfinite values")
    with mrcfile.new(output_path, overwrite=True) as mrc:
        mrc.set_data(to_isonet2_orientation(data))
        mrc.voxel_size = voxel_spacing_angstrom


def _write_isonet2_output_to_canonical_zarr(
    mrc_path: Path,
    output_path: Path,
    *,
    expected_shape: tuple[int, int, int],
    voxel_spacing_angstrom: float,
) -> _VolumeStatistics:
    with mrcfile.open(mrc_path, permissive=True) as mrc:
        data = from_isonet2_orientation(np.asarray(mrc.data, dtype=np.float32))
    if data.shape != expected_shape:
        raise ValueError(f"restored tomogram shape {data.shape} does not match {expected_shape}")
    if not np.isfinite(data).all():
        raise ValueError("restored tomogram contains nonfinite values")
    output = cast(
        Any,
        zarr.open(
            output_path,
            mode="w",
            shape=expected_shape,
            chunks=(
                min(expected_shape[0], 16),
                min(expected_shape[1], 64),
                min(expected_shape[2], 256),
            ),
            dtype=np.float32,
        ),
    )
    output[:] = data
    output.attrs.update(
        {
            "axis_order": "zyx",
            "voxel_spacing_angstrom": voxel_spacing_angstrom,
            "restoration_backend": "isonet2",
        }
    )
    data64 = data.astype(np.float64, copy=False)
    return _VolumeStatistics(
        minimum=float(data64.min()),
        maximum=float(data64.max()),
        mean=float(data64.mean()),
        standard_deviation=float(data64.std()),
    )


def _replace_output(source: Path, destination: Path) -> None:
    if destination.exists():
        _remove_path(destination)
    source.replace(destination)


def _require_available_paths(paths: Sequence[Path], *, overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"restoration outputs already exist: {joined}")


def _bool_parameter(context: BackendContext, key: str, *, default: bool) -> bool:
    value = context.parameters.get(key, default)
    if not isinstance(value, bool):
        raise TypeError(f"context parameter {key!r} must be a bool")
    return value


def _optional_string_parameter(context: BackendContext, key: str) -> str | None:
    value = context.parameters.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"context parameter {key!r} must be a string")
    if not value:
        raise ValueError(f"context parameter {key!r} must not be empty")
    return value


def _path_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(child.stat().st_size for child in path.rglob("*") if child.is_file())


def _remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def _package_version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"
