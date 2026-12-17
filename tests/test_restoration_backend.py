from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import mrcfile
import numpy as np
import pytest
import typer
import zarr
from typer.testing import CliRunner

from tomobear import cli
from tomobear.artifacts import ArtifactRegistry
from tomobear.backends.isonet2 import RefineSettings, ZeroTiltDefocus
from tomobear.backends.protocols import BackendContext
from tomobear.backends.restoration import (
    IsoNet2RestorationBackend,
    IsoNet2Trainer,
    RestorationInput,
    restore_and_register,
    train_and_register,
)
from tomobear.models import (
    Artifact,
    ArtifactKind,
    AxisOrder,
    QcStatus,
    TiltImage,
    TiltSeriesManifest,
    TomogramRestorationQc,
)
from tomobear.runtime import DevicePreference

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import isonet2_wedge_fill  # noqa: E402

SHAPE = (2, 3, 4)


class FakeIsoNet2:
    """Stands in for isonet.py: checks what it is given, writes what it would.

    refine writes a network file where IsoNet2 2.0.0-beta does. predict doubles
    the volume it reads, in the orientation it reads it, so a test can tell
    whether the result was turned back; given halves, it doubles each and
    averages them, as IsoNet2's n2n predict averages its two predictions.
    """

    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.inputs: dict[str, np.ndarray] = {}
        self.stars: list[list[dict[str, str]]] = []

    def __call__(
        self,
        command: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
    ) -> subprocess.CompletedProcess[str]:
        # isonet.py opens every path it is given from the folder it runs in.
        assert "PATH" in env
        words = list(command)
        self.commands.append(words)
        table = _read_star(cwd / words[2])
        self.stars.append(table)
        for row in table:
            for column in _VOLUME_COLUMNS:
                if row[column] != "None":
                    with mrcfile.open(cwd / row[column], permissive=True) as mrc:
                        self.inputs[Path(row[column]).stem] = np.array(mrc.data)
        output_dir = cwd / _option(words, "--output_dir")
        output_dir.mkdir(parents=True, exist_ok=True)
        if words[1] == "refine":
            name = (
                f"network_{_option(words, '--method')}_{_option(words, '--arch')}_"
                f"{_option(words, '--cube_size')}_full.pt"
            )
            (output_dir / name).write_bytes(b"weights")
            return subprocess.CompletedProcess(words, 0, stdout="trained", stderr="")
        assert words[1] == "predict"
        if not (cwd / words[3]).is_file():
            return subprocess.CompletedProcess(
                words, 1, stdout="", stderr=f"FileNotFoundError: {words[3]}"
            )
        row = table[0]
        sources = [
            Path(row[column])
            for column in _VOLUME_COLUMNS
            if row[column] != "None" and (column == "rlnTomoName") == (row["rlnTomoName"] != "None")
        ]
        predicted = sum(2 * self.inputs[source.stem] for source in sources) / len(sources)
        with mrcfile.new(output_dir / f"_isonet2_unet-medium_{sources[0].stem}.mrc") as mrc:
            mrc.set_data(predicted.astype(np.float32))
        return subprocess.CompletedProcess(words, 0, stdout="predicted", stderr="")


_VOLUME_COLUMNS = (
    "rlnTomoName",
    "rlnTomoReconstructedTomogramHalf1",
    "rlnTomoReconstructedTomogramHalf2",
)


def test_training_writes_the_standard_orientation_and_registers_the_model(
    tmp_path: Path,
) -> None:
    fake = FakeIsoNet2()
    inputs = [_input(tmp_path, "TS_01", (-51.0, 0.0, 54.0)), _input(tmp_path, "TS_02")]
    registry = ArtifactRegistry.empty()
    for item in inputs:
        registry.add(item.tomogram)

    model = train_and_register(
        IsoNet2Trainer(fake),
        inputs,
        _context(tmp_path),
        registry,
        model_name="trial",
        settings=RefineSettings(epochs=10, save_interval=10, gpu_ids="0"),
        subtomos_per_tomogram=1500,
    )

    assert registry.get(model.id) == model
    assert model.id == "isonet2_model:trial"
    assert model.kind is ArtifactKind.RESTORATION_MODEL
    assert model.tilt_series_ids == ["TS_01", "TS_02"]
    assert model.covers("TS_01") and model.covers("TS_02")
    assert model.parent_ids == ["TS_01:tomogram:fine", "TS_02:tomogram:fine"]
    assert model.path.read_bytes() == b"weights"
    assert model.path.parent.parent == tmp_path / "outputs" / "restoration_models" / "trial"
    assert model.parameters["is_ctf_flipped"] is True
    assert model.pixel_spacing_angstrom == pytest.approx(13.5)
    np.testing.assert_array_equal(fake.inputs["TS_01"], _canonical("TS_01")[::-1])

    refine = fake.commands[0]
    assert refine[1] == "refine"
    assert _option(refine, "--isCTFflipped") == "True"
    assert _option(refine, "--CTF_mode") == "network"
    assert _option(refine, "--input_column") == "rlnTomoName"
    star = {row["rlnTomoName"].rsplit("/", 1)[-1]: row for row in fake.stars[0]}
    assert star["TS_01.mrc"]["rlnTiltMin"] == "-51.00"
    assert star["TS_01.mrc"]["rlnTiltMax"] == "54.00"
    assert star["TS_01.mrc"]["rlnDefocus"] == "35000.0"
    assert star["TS_01.mrc"]["rlnNumberSubtomo"] == "1500"

    # The kept STAR names the tomograms where they now are.
    kept = _read_star(Path(model.parameters["star_path"]))
    assert all(Path(row["rlnTomoName"]).is_file() for row in kept)
    assert Path(model.parameters["summary_path"]).is_file()
    assert Path(model.parameters["command_log_path"]).is_file()
    assert not list((tmp_path / "outputs" / "restoration_models").glob(".trial-*"))


def test_training_refuses_a_mix_of_flipped_and_unflipped_tomograms(tmp_path: Path) -> None:
    inputs = [_input(tmp_path, "TS_01"), _input(tmp_path, "TS_02", flipped=False)]

    with pytest.raises(ValueError, match="some tomograms are phase flipped"):
        IsoNet2Trainer(FakeIsoNet2()).train(
            inputs,
            _context(tmp_path),
            model_name="trial",
            settings=RefineSettings(epochs=10, save_interval=10),
            subtomos_per_tomogram=10,
        )


def test_training_refuses_a_flip_the_tomograms_contradict(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="contradicts the tomograms"):
        IsoNet2Trainer(FakeIsoNet2()).train(
            [_input(tmp_path, "TS_01", flipped=False)],
            _context(tmp_path),
            model_name="trial",
            settings=RefineSettings(epochs=10, save_interval=10, is_ctf_flipped=True),
            subtomos_per_tomogram=10,
        )


def test_training_refuses_half_tomogram_training_until_the_split_exists(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="has no half tomograms"):
        IsoNet2Trainer(FakeIsoNet2()).train(
            [_input(tmp_path, "TS_01")],
            _context(tmp_path),
            model_name="trial",
            settings=RefineSettings(method="isonet2-n2n", epochs=10, save_interval=10),
            subtomos_per_tomogram=10,
        )


def test_failed_training_keeps_the_log_and_registers_nothing(tmp_path: Path) -> None:
    def failing(command, *, cwd, env):  # type: ignore[no-untyped-def]
        del cwd, env
        return subprocess.CompletedProcess(list(command), 1, stdout="", stderr="CUDA error")

    registry = ArtifactRegistry.empty()
    with pytest.raises(RuntimeError, match="refine failed"):
        train_and_register(
            IsoNet2Trainer(failing),
            [_input(tmp_path, "TS_01")],
            _context(tmp_path),
            registry,
            model_name="trial",
            settings=RefineSettings(epochs=10, save_interval=10),
            subtomos_per_tomogram=10,
        )

    kept = tmp_path / "outputs" / "restoration_models" / "trial.failed"
    assert "CUDA error" in (kept / "refine.log").read_text()
    assert not (kept / "tomograms").exists()
    assert not registry.by_kind(ArtifactKind.RESTORATION_MODEL)


def test_n2n_training_gives_isonet2_the_halves_and_not_the_full_tomogram(
    tmp_path: Path,
) -> None:
    fake = FakeIsoNet2()
    item = _with_halves(tmp_path, _input(tmp_path, "TS_01", (-51.0, 0.0, 54.0)))

    model = IsoNet2Trainer(fake).train(
        [item],
        _context(tmp_path),
        model_name="paper",
        settings=RefineSettings(method="isonet2-n2n", epochs=10, save_interval=10, mw_weight=20.0),
        subtomos_per_tomogram=100,
    )

    [row] = fake.stars[0]
    assert row["rlnTomoName"] == "None"
    assert Path(row["rlnTomoReconstructedTomogramHalf1"]).stem == "TS_01_even"
    assert Path(row["rlnTomoReconstructedTomogramHalf2"]).stem == "TS_01_odd"
    # The halves are reversed in z like the full tomogram, each its own volume.
    np.testing.assert_array_equal(fake.inputs["TS_01_even"], _half_values("TS_01", "even")[::-1])
    np.testing.assert_array_equal(fake.inputs["TS_01_odd"], _half_values("TS_01", "odd")[::-1])
    # Both halves share the full tomogram's wedge and defocus.
    assert row["rlnTiltMin"] == "-51.00" and row["rlnTiltMax"] == "54.00"
    assert row["rlnDefocus"] == "35000.0"
    refine = fake.commands[0]
    assert _option(refine, "--method") == "isonet2-n2n"
    assert _option(refine, "--mw_weight") == "20"
    assert "--input_column" not in refine
    assert model.path.name == "network_isonet2-n2n_unet-medium_96_full.pt"
    assert model.parameters["method"] == "isonet2-n2n"
    assert model.parameters["half_tomogram_ids"] == [
        "TS_01:tomogram:fine:even",
        "TS_01:tomogram:fine:odd",
    ]
    assert model.parent_ids == [
        "TS_01:tomogram:fine",
        "TS_01:tomogram:fine:even",
        "TS_01:tomogram:fine:odd",
    ]
    kept = _read_star(Path(model.parameters["star_path"]))
    assert all(Path(row[column]).is_file() for row in kept for column in _VOLUME_COLUMNS[1:])


def test_n2n_refuses_halves_of_another_tomogram(tmp_path: Path) -> None:
    item = _with_halves(tmp_path, _input(tmp_path, "TS_01"))
    even, odd = item.halves or ()
    stranger = even.model_copy(
        update={"parameters": {**even.parameters, "full_tomogram_id": "TS_09:tomogram:fine"}}
    )

    for halves, message in (((stranger, odd), "not a half of"), ((odd, even), "even then the odd")):
        with pytest.raises(ValueError, match=message):
            IsoNet2Trainer(FakeIsoNet2()).train(
                [RestorationInput(**{**item.__dict__, "halves": halves})],
                _context(tmp_path),
                model_name="paper",
                settings=RefineSettings(method="isonet2-n2n", epochs=10, save_interval=10),
                subtomos_per_tomogram=10,
            )


def test_n2n_prediction_averages_the_halves_into_the_full_tomogram(tmp_path: Path) -> None:
    fake = FakeIsoNet2()
    item = _with_halves(tmp_path, _input(tmp_path, "TS_01"))
    registry = ArtifactRegistry.empty()
    for artifact in (item.tomogram, *(item.halves or ())):
        registry.add(artifact)
    model = train_and_register(
        IsoNet2Trainer(fake),
        [item],
        _context(tmp_path),
        registry,
        model_name="paper",
        settings=RefineSettings(method="isonet2-n2n", epochs=10, save_interval=10),
        subtomos_per_tomogram=10,
    )

    restored, _ = restore_and_register(
        IsoNet2RestorationBackend(fake),
        item.tomogram,
        _manifest("TS_01"),
        _context(tmp_path, isonet2_model_artifact=model, restoration_input=item),
        registry,
    )

    [row] = fake.stars[-1]
    assert row["rlnTomoName"] == "None"
    np.testing.assert_array_equal(
        np.asarray(zarr.open(restored.path, mode="r")[:]),
        _half_values("TS_01", "even") + _half_values("TS_01", "odd"),
    )
    assert restored.id == "TS_01:tomogram:full:isonet2:paper"
    assert restored.parent_ids == [
        "TS_01:tomogram:fine",
        "TS_01:tomogram:fine:even",
        "TS_01:tomogram:fine:odd",
        model.id,
    ]
    assert restored.parameters["restoration_method"] == "isonet2-n2n"
    assert restored.parameters["input_tomogram_id"] == "TS_01:tomogram:fine"

    # An n2n model is not applied to a tomogram whose halves are not given.
    with pytest.raises(ValueError, match="has no half tomograms"):
        IsoNet2RestorationBackend(fake).denoise(
            item.tomogram,
            _manifest("TS_01"),
            _context(
                tmp_path,
                isonet2_model_artifact=model,
                restoration_input=RestorationInput(**{**item.__dict__, "halves": None}),
                overwrite=True,
            ),
        )


def test_prediction_turns_the_result_back_and_registers_it_beside_the_tomogram(
    tmp_path: Path,
) -> None:
    fake = FakeIsoNet2()
    item = _input(tmp_path, "TS_01", (-51.0, 0.0, 54.0))
    registry = ArtifactRegistry.empty()
    registry.add(item.tomogram)
    model = train_and_register(
        IsoNet2Trainer(fake),
        [item],
        _context(tmp_path),
        registry,
        model_name="trial",
        settings=RefineSettings(epochs=10, save_interval=10),
        subtomos_per_tomogram=10,
    )

    restored, qc = restore_and_register(
        IsoNet2RestorationBackend(fake),
        item.tomogram,
        _manifest("TS_01"),
        _context(
            tmp_path,
            isonet2_model_artifact=model,
            restoration_input=item,
            isonet2_gpu_id="0",
        ),
        registry,
    )

    np.testing.assert_array_equal(
        np.asarray(zarr.open(restored.path, mode="r")[:]), 2 * _canonical("TS_01")
    )
    assert restored.id == "TS_01:tomogram:full:isonet2:trial"
    assert restored.kind is ArtifactKind.DENOISED_TOMOGRAM
    assert restored.parent_ids == [item.tomogram.id, model.id]
    assert restored.axis_order is AxisOrder.ZYX
    assert restored.parameters["restoration_model_id"] == model.id
    assert restored.parameters["tilt_min_deg"] == -51.0
    assert qc.id == "TS_01:qc:restoration:isonet2:trial"
    assert registry.get(qc.id) == qc
    predict = fake.commands[-1]
    assert predict[1] == "predict"
    assert predict[3] == str(model.path)
    assert _option(predict, "--isCTFflipped") == "True"
    assert _option(predict, "--input_column") == "rlnTomoName"
    assert _option(predict, "--gpuID") == "0"
    report = TomogramRestorationQc.model_validate_json(qc.path.read_text())
    assert report.status is QcStatus.PASS
    assert report.shape == SHAPE


def test_prediction_refuses_a_model_trained_on_other_flipping(tmp_path: Path) -> None:
    fake = FakeIsoNet2()
    flipped = _input(tmp_path, "TS_01")
    unflipped = _input(tmp_path, "TS_02", flipped=False)
    model = IsoNet2Trainer(fake).train(
        [flipped],
        _context(tmp_path),
        model_name="trial",
        settings=RefineSettings(epochs=10, save_interval=10),
        subtomos_per_tomogram=10,
    )

    with pytest.raises(ValueError, match="phase flipped"):
        IsoNet2RestorationBackend(fake).denoise(
            unflipped.tomogram,
            _manifest("TS_02"),
            _context(tmp_path, isonet2_model_artifact=model, restoration_input=unflipped),
        )


def test_prediction_refuses_a_model_trained_at_another_pixel_size(tmp_path: Path) -> None:
    fake = FakeIsoNet2()
    item = _input(tmp_path, "TS_01")
    model = IsoNet2Trainer(fake).train(
        [item],
        _context(tmp_path),
        model_name="trial",
        settings=RefineSettings(epochs=10, save_interval=10),
        subtomos_per_tomogram=10,
    )
    coarser = item.tomogram.model_copy(update={"pixel_spacing_angstrom": 27.0})

    with pytest.raises(ValueError, match="trained at 13.5"):
        IsoNet2RestorationBackend(fake).denoise(
            coarser,
            _manifest("TS_01"),
            _context(
                tmp_path,
                isonet2_model_artifact=model,
                restoration_input=RestorationInput(**{**item.__dict__, "tomogram": coarser}),
            ),
        )


def test_train_then_restore_from_the_command_line(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """The trial's path: train on two series, restore one, everything read from lineage."""

    fake = FakeIsoNet2()
    registry = ArtifactRegistry.empty()
    manifests = []
    for series in ("TS_01", "TS_02"):
        _register_lineage(tmp_path, registry, series)
        path = tmp_path / f"{series}.json"
        path.write_text(_manifest(series).model_dump_json())
        manifests.append(path)
    registry_path = tmp_path / "artifacts.json"
    registry.write(registry_path)
    executable = tmp_path / "isonet.py"
    executable.touch()
    monkeypatch.setattr(cli, "IsoNet2Trainer", lambda: IsoNet2Trainer(fake))
    monkeypatch.setattr(cli, "_restoration_backend", lambda name: IsoNet2RestorationBackend(fake))
    # A project named relative to the clone, as on max (PROJECT=outputs/chlamy).
    monkeypatch.chdir(tmp_path)
    out = Path("outputs")

    trained = CliRunner().invoke(
        cli.app,
        [
            "train-restoration",
            "--manifest",
            str(manifests[0]),
            "--manifest",
            str(manifests[1]),
            "--registry",
            str(registry_path),
            "--out",
            str(out),
            "--name",
            "trial",
            "--epochs",
            "10",
            "--save-interval",
            "10",
            "--isonet2-executable",
            str(executable),
            "--device",
            "cpu",
        ],
    )
    assert trained.exit_code == 0, trained.output
    assert "trained isonet2_model:trial on TS_01, TS_02" in trained.output
    assert "isCTFflipped: True" in trained.output
    refine = fake.commands[0]
    assert _option(refine, "--isCTFflipped") == "True"
    rows = {Path(row["rlnTomoName"]).stem: row for row in fake.stars[0]}
    assert rows["TS_01"]["rlnTiltMin"] == "-45.00"
    assert rows["TS_01"]["rlnTiltMax"] == "60.00"
    # The views the tomogram kept: z 1 (0 deg) was left out, so z 2 (+3 deg).
    assert rows["TS_01"]["rlnDefocus"] == "36000.0"
    assert rows["TS_01"]["rlnVoltage"] == "300"
    assert rows["TS_01"]["rlnNumberSubtomo"] == "1500"

    restored = CliRunner().invoke(
        cli.app,
        [
            "restore-tomogram",
            "--manifest",
            str(manifests[0]),
            "--registry",
            str(registry_path),
            "--out",
            str(out),
            "--isonet2-executable",
            str(executable),
            "--device",
            "cpu",
        ],
    )
    assert restored.exit_code == 0, restored.output
    assert "QC status: pass" in restored.output
    updated = ArtifactRegistry.load(registry_path)
    [denoised] = updated.by_kind(ArtifactKind.DENOISED_TOMOGRAM)
    assert denoised.parent_ids == ["TS_01:tomogram:fine", "isonet2_model:trial"]
    np.testing.assert_array_equal(
        np.asarray(zarr.open(denoised.path, mode="r")[:]), 2 * _canonical("TS_01")
    )

    # The trial's last look: the wedge-fill report finds what the model restored.
    capsys.readouterr()
    assert isonet2_wedge_fill.main(
        ["--registry", str(registry_path), "--model", "isonet2_model:trial"]
    ) == 0
    report = capsys.readouterr().out
    assert "restored:   TS_01:tomogram:full:isonet2:trial" in report
    assert "tomogram:   TS_01:tomogram:fine" in report


def test_n2n_from_the_command_line_finds_the_halves_and_refuses_stale_ones(
    tmp_path: Path, monkeypatch
) -> None:
    fake = FakeIsoNet2()
    registry = ArtifactRegistry.empty()
    tomogram = _register_lineage(tmp_path, registry, "TS_01")
    manifest = tmp_path / "TS_01.json"
    manifest.write_text(_manifest("TS_01").model_dump_json())
    registry_path = tmp_path / "artifacts.json"
    registry.write(registry_path)
    executable = tmp_path / "isonet.py"
    executable.touch()
    monkeypatch.setattr(cli, "IsoNet2Trainer", lambda: IsoNet2Trainer(fake))
    monkeypatch.setattr(cli, "_restoration_backend", lambda name: IsoNet2RestorationBackend(fake))
    out = tmp_path / "outputs"
    common = ["--registry", str(registry_path), "--out", str(out), "--device", "cpu"]
    train = [
        "train-restoration",
        "--manifest",
        str(manifest),
        "--name",
        "paper",
        "--method",
        "isonet2-n2n",
        "--mw-weight",
        "20",
        "--epochs",
        "10",
        "--save-interval",
        "10",
        "--isonet2-executable",
        str(executable),
        *common,
    ]

    refused = CliRunner().invoke(cli.app, train)
    assert refused.exit_code != 0
    assert "run reconstruct-halves first" in refused.output
    assert not fake.commands

    registry = ArtifactRegistry.load(registry_path)
    for branch in ("even", "odd"):
        registry.add(_half(tmp_path, tomogram, branch))
    registry.commit(registry_path)
    trained = CliRunner().invoke(cli.app, train)
    assert trained.exit_code == 0, trained.output
    assert "method: isonet2-n2n; mw_weight: 20" in trained.output
    [row] = fake.stars[0]
    assert row["rlnTomoName"] == "None"
    assert row["rlnTiltMin"] == "-45.00" and row["rlnDefocus"] == "36000.0"
    assert _option(fake.commands[0], "--mw_weight") == "20"

    restored = CliRunner().invoke(
        cli.app,
        [
            "restore-tomogram",
            "--manifest",
            str(manifest),
            "--isonet2-executable",
            str(executable),
            *common,
        ],
    )
    assert restored.exit_code == 0, restored.output
    [denoised] = ArtifactRegistry.load(registry_path).by_kind(ArtifactKind.DENOISED_TOMOGRAM)
    assert denoised.parameters["half_tomogram_ids"] == [
        "TS_01:tomogram:fine:even",
        "TS_01:tomogram:fine:odd",
    ]

    # The full tomogram reconstructed again after its halves: they are refused.
    later = tomogram.path.stat().st_mtime + 3600
    os.utime(tomogram.path, (later, later))
    stale = CliRunner().invoke(
        cli.app,
        [
            "restore-tomogram",
            "--manifest",
            str(manifest),
            "--isonet2-executable",
            str(executable),
            "--overwrite",
            *common,
        ],
    )
    assert stale.exit_code != 0
    assert "reconstructed again after its halves" in stale.output


def test_restoration_input_of_an_uncorrected_tomogram_uses_the_series_ctf_model(
    tmp_path: Path,
) -> None:
    registry = ArtifactRegistry.empty()
    tomogram = _register_lineage(tmp_path, registry, "TS_01", flipped=False)

    item = cli._restoration_input(registry, _manifest("TS_01"), tomogram)

    assert item.ctf_corrected is False
    assert item.defocus.defocus_angstrom == pytest.approx(36000.0)
    assert item.tilt_angles == (-45.0, 3.0, 60.0)
    assert item.spherical_aberration_mm == pytest.approx(2.7)


def test_restoration_input_refuses_a_corrected_tomogram_without_its_ctf_model(
    tmp_path: Path,
) -> None:
    registry = ArtifactRegistry.empty()
    tomogram = _register_lineage(tmp_path, registry, "TS_01")
    (tmp_path / "TS_01" / "TS_01.defocus").unlink()

    with pytest.raises(typer.BadParameter, match="cannot be read"):
        cli._restoration_input(registry, _manifest("TS_01"), tomogram)


def test_restore_needs_the_model_named_when_two_cover_the_series(tmp_path: Path) -> None:
    registry = ArtifactRegistry.empty()
    for name in ("a", "b"):
        path = tmp_path / f"{name}.pt"
        path.touch()
        registry.add(
            Artifact(
                id=f"isonet2_model:{name}",
                kind=ArtifactKind.RESTORATION_MODEL,
                path=path,
                parameters={"tilt_series_ids": ["TS_01"]},
            )
        )

    with pytest.raises(typer.BadParameter, match="2 restoration models"):
        cli._restoration_model(registry, _manifest("TS_01"), None)
    assert cli._restoration_model(registry, _manifest("TS_01"), "isonet2_model:b").id == (
        "isonet2_model:b"
    )


def _canonical(series: str) -> np.ndarray:
    offset = 100.0 if series == "TS_02" else 0.0
    return np.arange(24, dtype=np.float32).reshape(SHAPE) + offset


def _tomogram(tmp_path: Path, series: str, **parameters: object) -> Artifact:
    path = tmp_path / f"{series}.zarr"
    zarr.save(path, _canonical(series))
    return Artifact(
        id=f"{series}:tomogram:fine",
        kind=ArtifactKind.TOMOGRAM,
        path=path,
        shape=SHAPE,
        dtype="float32",
        axis_order=AxisOrder.ZYX,
        pixel_spacing_angstrom=13.5,
        binning=10,
        parameters={"tilt_series_id": series, "tomogram_branch": "full", **parameters},
    )


def _input(
    tmp_path: Path,
    series: str,
    angles: tuple[float, ...] = (-60.0, 0.0, 60.0),
    *,
    flipped: bool = True,
) -> RestorationInput:
    return RestorationInput(
        tomogram=_tomogram(tmp_path, series),
        tilt_series_id=series,
        tilt_angles=angles,
        defocus=ZeroTiltDefocus(defocus_angstrom=35000.0, angle_deg=0.0),
        voltage_kv=300.0,
        spherical_aberration_mm=2.7,
        amplitude_contrast=0.07,
        ctf_corrected=flipped,
    )


def _half_values(series: str, branch: str) -> np.ndarray:
    return _canonical(series) + (1000.0 if branch == "even" else 2000.0)


def _half(tmp_path: Path, tomogram: Artifact, branch: str) -> Artifact:
    series = tomogram.parameters["tilt_series_id"]
    path = tmp_path / f"{series}_{branch}.zarr"
    zarr.save(path, _half_values(series, branch))
    return tomogram.model_copy(
        update={
            "id": f"{tomogram.id}:{branch}",
            "path": path,
            "parent_ids": [tomogram.id],
            "parameters": {
                **tomogram.parameters,
                "tomogram_branch": branch,
                "full_tomogram_id": tomogram.id,
            },
        }
    )


def _with_halves(tmp_path: Path, item: RestorationInput) -> RestorationInput:
    halves = (_half(tmp_path, item.tomogram, "even"), _half(tmp_path, item.tomogram, "odd"))
    return RestorationInput(**{**item.__dict__, "halves": halves})


def _register_lineage(
    tmp_path: Path, registry: ArtifactRegistry, series: str, *, flipped: bool = True
) -> Artifact:
    """A CTF model, the corrected stack it made, and a tomogram built from that.

    The tomogram kept z 0 and 2: z 1, the 0 deg view, was left out.
    """

    folder = tmp_path / series
    folder.mkdir()
    defocus = folder / f"{series}.defocus"
    defocus.write_text(
        "1 1 -45.00 -45.00 3000.0 2\n2 2 0.00 0.00 3500.0\n3 3 3.00 3.00 3600.0\n"
        "4 4 60.00 60.00 4000.0\n"
    )
    angles = folder / f"{series}.tlt"
    angles.write_text("-45.00\n3.00\n60.00\n")
    stack = folder / f"{series}_ctf.mrc"
    stack.touch()
    model = Artifact(
        id=f"{series}:ctf_model",
        kind=ArtifactKind.CTF_MODEL,
        path=defocus,
        parameters={
            "tilt_series_id": series,
            "backend": "ctffind5",
            "voltage_kv": 300.0,
            "spherical_aberration_mm": 2.7,
            "amplitude_contrast": 0.07,
            "z_values": [0, 1, 2, 3],
        },
    )
    registry.add(model)
    parents: list[str] = []
    if flipped:
        corrected = Artifact(
            id=f"{series}:aligned:ctf_corrected",
            kind=ArtifactKind.ALIGNED_TILT_STACK,
            path=stack,
            parent_ids=[model.id],
            parameters={
                "tilt_series_id": series,
                "purpose": "ctf_corrected",
                "ctf_model_id": model.id,
            },
        )
        registry.add(corrected)
        parents = [corrected.id]
    tomogram = _tomogram(
        tmp_path,
        series,
        ctf_corrected=flipped,
        tilt_angles_path=str(angles),
        included_z_values=[0, 2, 3],
    ).model_copy(update={"parent_ids": parents})
    registry.add(tomogram)
    return tomogram


def _context(tmp_path: Path, **parameters: object) -> BackendContext:
    executable = tmp_path / "isonet.py"
    executable.touch()
    return BackendContext(
        output_dir=tmp_path / "outputs",
        device=DevicePreference.CPU,
        parameters={"isonet2_executable": executable, **parameters},
    )


def _manifest(series: str) -> TiltSeriesManifest:
    return TiltSeriesManifest(
        tilt_series_id=series,
        source_mdoc=Path(f"{series}.mdoc"),
        raw_pixel_spacing_angstrom=1.35,
        images=[
            TiltImage(
                z_value=0,
                tilt_angle_deg=0.0,
                subframe_path="frame.mrc",
                num_subframes=1,
                pixel_spacing_angstrom=1.35,
                binning=1,
            )
        ],
    )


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
