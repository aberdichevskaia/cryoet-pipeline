"""scripts/show_relion.py says what RELION made of an export: the particles Extract kept,
how far Refine3D went and the resolution it reports, and how far it moved each pose from
the export's. The pose in the tomogram follows RELION 5's ParticleSet::getMatrix3x3
(A_subtomogram A_particle) and getPosition (coordinate minus A_subtomogram origin)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cryoet_pipeline.relion_export import RelionParticle, star_text, write_particles
from cryoet_pipeline.rotations import matrix_to_relion_euler, relion_euler_to_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import show_relion  # noqa: E402

SCRIPT = ROOT / "scripts" / "show_relion.py"
PIXEL = 13.44
LABELS = (
    "rlnTomoName", "rlnTomoParticleName",
    "rlnCenteredCoordinateXAngst", "rlnCenteredCoordinateYAngst", "rlnCenteredCoordinateZAngst",
    "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi",
    "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst",
)
SUBTOMOGRAM = ("rlnTomoSubtomogramRot", "rlnTomoSubtomogramTilt", "rlnTomoSubtomogramPsi")


def _particles() -> list[RelionParticle]:
    rng = np.random.default_rng(3)
    return [
        RelionParticle(
            tomogram=tomogram, number=number,
            centred_angstrom=tuple(float(v) for v in rng.uniform(-2000, 2000, 3)),
            angles_deg=(float(rng.uniform(-180, 180)), float(rng.uniform(5, 175)),
                        float(rng.uniform(-180, 180))),
            half_set=1 + number % 2,
        )
        for tomogram in ("039", "096") for number in range(1, 21)
    ]


def _relion_star(path: Path, particles: list[RelionParticle], *, turn=None,
                 shift=(0.0, 0.0, 0.0), scale=1.0, subtomogram=False) -> None:
    """A Refine3D data.star: each pose turned by `turn` in the particle's own frame,
    its position scaled and shifted. With `subtomogram`, the pose is split as after
    Extract --apply_orientations and a refinement: part of the rotation in
    rlnTomoSubtomogram*, the rest in rlnAngle*, and an origin the coordinate makes
    up for."""
    turn = np.eye(3) if turn is None else turn
    split = relion_euler_to_matrix(20.0, 30.0, 40.0)
    rows = []
    for particle in particles:
        rotation = relion_euler_to_matrix(*particle.angles_deg) @ turn
        position = scale * np.array(particle.centred_angstrom) + np.array(shift)
        if subtomogram:
            # RELION's pose is A_subtomogram A_particle: here (A split)(split^T turn).
            outer = relion_euler_to_matrix(*particle.angles_deg) @ split
            inner = split.T @ turn
            origin = np.array([7.0, -3.0, 5.0])
            centred = position + outer @ origin
            row = [*centred, *matrix_to_relion_euler(inner), *origin,
                   *matrix_to_relion_euler(outer)]
        else:
            row = [*position, *matrix_to_relion_euler(rotation), 0.0, 0.0, 0.0]
        rows.append((particle.tomogram, f"{particle.tomogram}/{particle.number}", *row))
    labels = LABELS + (SUBTOMOGRAM if subtomogram else ())
    optics = ("optics", ("rlnOpticsGroup", "rlnImagePixelSize"), [(1, PIXEL)])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(star_text([optics, ("particles", labels, rows)]))


def _values(path: Path, block: str, values: dict[str, object]) -> None:
    lines = ["", f"data_{block}", ""] + [f"_{key} {value}" for key, value in values.items()]
    path.write_text("\n".join(lines) + "\n\n")


def _model(path: Path, resolution: float) -> None:
    _values(path, "model_general", {"rlnReferenceDimensionality": 3,
                                    "rlnCurrentResolution": resolution, "rlnPixelSize": PIXEL})


def _export(tmp_path: Path, particles: list[RelionParticle]) -> Path:
    export = tmp_path / "ryr1" / "relion" / "run-class1"
    write_particles(export / "particles.star", particles)
    _relion_star(export / "Extract" / "job001" / "particles.star", particles[:-2])
    return export


def _refine(export: Path, particles: list[RelionParticle], *, finished=True,
            resolutions=(39.1, 38.0, 36.1), symmetry="C1", job_name="job002",
            start: dict | None = None, **last) -> Path:
    job = export / "Refine3D" / job_name
    kept = particles[:-2]
    _relion_star(job / "run_it000_data.star", kept, **(start or {}))
    for number, resolution in enumerate(resolutions):
        _model(job / f"run_it{number:03d}_half1_model.star", resolution)
        _values(job / f"run_it{number:03d}_sampling.star", "sampling_general",
                {"rlnSymmetryGroup": symmetry})
        _values(job / f"run_it{number:03d}_optimiser.star", "optimiser_general",
                {"rlnHasConverged": 0, "rlnJoinHalvesUntilThisResolution": 40.0})
        if number:
            _relion_star(job / f"run_it{number:03d}_data.star", kept, **last)
    if finished:
        _relion_star(job / "run_data.star", kept, **last)
        _model(job / "run_model.star", resolutions[-1])
        _values(job / "run_sampling.star", "sampling_general", {"rlnSymmetryGroup": symmetry})
        _values(job / "run_optimiser.star", "optimiser_general",
                {"rlnHasConverged": 1, "rlnJoinHalvesUntilThisResolution": 40.0})
    return job


def test_it_measures_the_turn_and_shift_refine3d_gave_each_pose(tmp_path):
    particles = _particles()
    export = _export(tmp_path, particles)
    _refine(export, particles, turn=relion_euler_to_matrix(30.0, 4.0, -30.0),
            shift=(10.0, 0.0, 0.0))
    status = show_relion.read_export(export)

    assert status["particles"] == 40 and status["tomograms"] == 2
    assert status["halves"] == {"1": 20, "2": 20}
    assert status["extract"][0]["particles"] == 38
    job = status["refine"][0]
    assert job["finished"] and job["converged"] and job["iterations"] == 2
    assert job["final_resolution_angstrom"] == pytest.approx(36.1)
    assert job["resolution_angstrom"] == [[0, 39.1], [1, 38.0], [2, 36.1]]
    assert job["halves_joined_to_angstrom"] == 40.0 and job["symmetry"] == "C1"

    start, final = job["poses"]["iteration 0"], job["poses"]["final"]
    assert start["particles"] == final["particles"] == 38
    assert start["turn_deg"]["max"] < 1e-3 and start["shift_angstrom"]["max"] < 1e-3
    assert final["turn_deg"]["median"] == pytest.approx(4.0, abs=1e-3)
    assert final["turn_deg"]["max"] == pytest.approx(4.0, abs=1e-3)
    assert final["shift_angstrom"]["median"] == pytest.approx(10.0, abs=1e-3)
    assert final["shifted_over_one_pixel"] == 0
    assert final["by_tomogram"]["096"]["particles"] == 18
    assert job["checks"] == []
    text = "\n".join(show_relion.render(status))
    assert "finished, converged, 2 iterations" in text
    assert "resolution 36.1 A without a mask (Nyquist 26.9 A, halves joined up to 40 A)" in text


def test_iteration_0_that_differs_from_the_export_is_a_fault_of_the_export(tmp_path):
    particles = _particles()
    export = _export(tmp_path, particles)
    job = _refine(export, particles)
    moved = [RelionParticle(p.tomogram, p.number, p.centred_angstrom,
                            (p.angles_deg[0] + 1.0, *p.angles_deg[1:]), p.class_number)
             for p in particles]
    _relion_star(job / "run_it000_data.star", moved[:-2])
    checks = show_relion.read_export(export)["refine"][0]["checks"]
    assert any("did not read the poses as they were written" in one for one in checks)


def test_a_scale_between_export_and_relion_shows_as_move_against_position(tmp_path):
    particles = _particles()
    export = _export(tmp_path, particles)
    _refine(export, particles, scale=1.02)
    final = show_relion.read_export(export)["refine"][0]["poses"]["final"]
    for fit in final["move_against_position"]:
        assert fit["percent"] == pytest.approx(2.0, abs=1e-3) and fit["r"] > 0.999
    assert final["shifted_over_one_pixel"] > 0
    # A shift alike for every particle is no scale.
    _refine(export, particles, shift=(30.0, -5.0, 2.0))
    final = show_relion.read_export(export)["refine"][0]["poses"]["final"]
    assert all(abs(fit["percent"]) < 1e-3 for fit in final["move_against_position"])


def test_a_pose_extract_moved_into_the_subtomogram_angles_is_the_same_pose(tmp_path):
    particles = _particles()
    export = _export(tmp_path, particles)
    _refine(export, particles, subtomogram=True)
    final = show_relion.read_export(export)["refine"][0]["poses"]["final"]
    assert final["turn_deg"]["max"] < 1e-3 and final["shift_angstrom"]["max"] < 1e-3
    _refine(export, particles, subtomogram=True, turn=relion_euler_to_matrix(30.0, 4.0, -30.0))
    final = show_relion.read_export(export)["refine"][0]["poses"]["final"]
    assert final["turn_deg"]["median"] == pytest.approx(4.0, abs=1e-3)
    assert final["turn_deg"]["max"] == pytest.approx(4.0, abs=1e-3)


def test_a_turn_about_the_symmetry_axis_is_no_turn_in_cn(tmp_path):
    particles = _particles()
    export = _export(tmp_path, particles)
    quarter = relion_euler_to_matrix(0.0, 0.0, 90.0)
    _refine(export, particles, symmetry="C4", turn=quarter)
    final = show_relion.read_export(export)["refine"][0]["poses"]["final"]
    assert final["turn_deg"]["max"] < 1e-3
    _refine(export, particles, symmetry="C1", turn=quarter)
    final = show_relion.read_export(export)["refine"][0]["poses"]["final"]
    assert final["turn_deg"]["median"] == pytest.approx(90.0, abs=1e-3)
    _refine(export, particles, symmetry="D7")
    checks = show_relion.read_export(export)["refine"][0]["checks"]
    assert any("symmetry D7: the turns are not taken over it" in one for one in checks)


def test_resolution_where_the_halves_are_joined_or_at_nyquist_is_flagged(tmp_path):
    particles = _particles()
    export = _export(tmp_path, particles)
    _refine(export, particles, resolutions=(45.0, 41.0))
    checks = show_relion.read_export(export)["refine"][0]["checks"]
    assert any("where the halves are joined" in one for one in checks)
    _refine(export, particles, resolutions=(30.0, 27.0))
    checks = show_relion.read_export(export)["refine"][0]["checks"]
    assert any("at Nyquist (26.9 A)" in one for one in checks)


def test_a_running_job_shows_its_last_iteration(tmp_path):
    particles = _particles()
    export = _export(tmp_path, particles)
    _refine(export, particles, finished=False, turn=relion_euler_to_matrix(0.0, 2.0, 0.0))
    job = show_relion.read_export(export)["refine"][0]
    assert not job["finished"] and "final_resolution_angstrom" not in job
    assert job["poses"]["iteration 2 (running)"]["turn_deg"]["median"] == pytest.approx(2.0)
    assert any("not finished" in one for one in job["checks"])


def test_the_script_reads_an_export_or_a_project(tmp_path):
    particles = _particles()
    export = _export(tmp_path, particles)
    _refine(export, particles)

    def run(*args: str) -> str:
        result = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True,
                                text=True, check=True, cwd=tmp_path)
        return result.stdout

    assert "poses against the export" in run(str(export))
    assert json.loads(run(str(export), "--json"))["refine"][0]["finished"] is True
    assert run(str(tmp_path / "ryr1")).strip() == (
        "run-class1: 40 particles, Refine3D finished at 36.1 A; before and after: not measured")
    nothing = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path)],
                             capture_output=True, text=True)
    assert nothing.returncode != 0 and "no export" in nothing.stderr


# Before and after: the two reconstructions of scripts/export_relion.py --submit
# --before-after, measured with one mask.

BOX = 48


def _field(rng: np.random.Generator, envelope) -> np.ndarray:
    frequency, half = np.fft.fftfreq(BOX) * BOX, np.fft.rfftfreq(BOX) * BOX
    z, y, x = np.meshgrid(frequency, frequency, half, indexing="ij")
    shells = np.sqrt(x * x + y * y + z * z)
    white = np.fft.rfftn(rng.normal(size=(BOX,) * 3))
    return np.fft.irfftn(white * envelope(shells), s=(BOX,) * 3, axes=(0, 1, 2))


def _halves(seed: int, last: int) -> tuple[np.ndarray, np.ndarray]:
    """Two half maps sharing a signal over independent white noise of the same power,
    the signal-to-noise ratio in shell k being A exp(-k/2), A such that SNR/(1+SNR), the
    FSC the halves should give, is 0.143 half a shell past `last`."""
    rng = np.random.default_rng(seed)
    amplitude = 0.143 / 0.857 * np.exp((last + 0.5) / 2.0)
    signal = _field(rng, lambda k: np.sqrt(amplitude * np.exp(-k / 2.0)))
    return signal + rng.normal(size=signal.shape), signal + rng.normal(size=signal.shape)


def _write_map(path: Path, volume: np.ndarray) -> None:
    import mrcfile

    path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(path, overwrite=True) as handle:
        handle.set_data(np.asarray(volume, dtype=np.float32))
        handle.voxel_size = PIXEL


def _before_after(export: Path, *, before: int | None, after: int | None,
                  codes=None, seed=0, job="job002") -> Path:
    """before_after/<job> as its job leaves it: the half maps of each reconstruction
    whose halves cross 0.143 after the given shell, and the exit codes."""
    out = export / "before_after" / job
    out.mkdir(parents=True)
    for poses, last in (("mra", before), ("relion", after)):
        if last is not None:
            for number, half in enumerate(_halves(seed + last, last), start=1):
                _write_map(out / poses / f"half{number}.mrc", half)
    codes = codes if codes is not None else {"mra": 0, "relion": 0}
    (out / "exit_codes.txt").write_text("".join(f"{k} {v}\n" for k, v in codes.items()))
    return out


def _measured(tmp_path: Path, **made) -> tuple[Path, dict]:
    particles = _particles()
    export = _export(tmp_path, particles)
    _refine(export, particles)
    _before_after(export, **made)
    return export, show_relion.read_export(export)["refine"][0]["before_after"]


def test_the_yardstick_finds_the_crossing_the_halves_were_made_with():
    """Independent of the code it checks: halves made to an SNR of known decay, whose
    FSC, SNR/(1+SNR), falls through 0.143 between two known shells."""
    for last in (6, 10, 14, 18):
        found = show_relion.fsc(*_halves(last, last), None, PIXEL)["0.143"]
        assert abs(found["shells"] - last) <= 1
        assert found["angstrom"] == pytest.approx(BOX * PIXEL / (found["shells"] + 1))


def test_poses_that_give_a_finer_map_are_an_improvement(tmp_path):
    export, found = _measured(tmp_path, before=10, after=18)
    assert found["state"] == "measured" and found["mask"] is None and found["box"] == BOX
    assert found["judgement"]["verdict"] == "better" and found["judgement"]["shells"] >= 6
    assert found["fsc"]["relion"]["0.143"]["angstrom"] < 40.0 and found["checks"] == []
    status = show_relion.read_export(export)
    text = "\n".join(show_relion.render(status))
    assert "before and after (before_after/job002)" in text and "without a mask" in text
    assert "at the export's poses" in text and "at Refine3D's poses" in text
    assert "= RELION improved the map" in text and "raises their curve if anything" in text
    assert show_relion.overview_line(status).endswith("before and after: better")


def test_poses_that_give_a_coarser_map_show_no_gain_not_how_much_worse(tmp_path):
    _, found = _measured(tmp_path, before=18, after=10)
    assert found["judgement"]["verdict"] == "coarser"
    assert "brought no gain, not how much worse" in found["judgement"]["text"]
    # At 58.6 A RELION's halves are still joined (up to 40 A): not independent either.
    assert any("still joined (up to 40 A)" in one for one in found["checks"])


def test_within_one_shell_is_no_clear_change(tmp_path):
    _, found = _measured(tmp_path, before=14, after=14, seed=1)
    assert found["judgement"]["verdict"] == "same"
    assert abs(found["judgement"]["shells"]) < show_relion.CLEAR_SHELLS


def test_halves_that_agree_to_nyquist_cannot_tell_and_none_that_never_agree():
    flat = {"correlation": [0.9] * 24, "0.143": {"shells": 24, "angstrom": None}}
    assert show_relion.judge(flat, flat, 26.9)["verdict"] == "unknown"
    assert "the pixel limits both" in show_relion.judge(flat, flat, 26.9)["text"]
    never = {"correlation": [0.0] * 24, "0.143": {"shells": 0, "angstrom": None}}
    assert "neither pair" in show_relion.judge(never, never, 26.9)["text"]


def test_the_exports_mask_is_used_when_it_fits_the_half_maps(tmp_path):
    particles = _particles()
    export = _export(tmp_path, particles)
    _refine(export, particles)
    _before_after(export, before=10, after=18)
    _write_map(export / "reference" / "mask.mrc", np.ones((BOX,) * 3))
    found = show_relion.read_export(export)["refine"][0]["before_after"]
    assert found["mask"] == "reference/mask.mrc" and found["judgement"]["verdict"] == "better"
    _write_map(export / "reference" / "mask.mrc", np.ones((BOX // 2,) * 3))
    found = show_relion.read_export(export)["refine"][0]["before_after"]
    assert found["mask"] is None
    assert any("measured without it" in one for one in found["checks"])


def test_refine3ds_own_halves_are_measured_beside_what_relion_reported(tmp_path):
    particles = _particles()
    export = _export(tmp_path, particles)
    job = _refine(export, particles)
    _before_after(export, before=10, after=18)
    for number, half in enumerate(_halves(18, 18), start=1):
        _write_map(job / f"run_half{number}_class001_unfil.mrc", half)
    status = show_relion.read_export(export)
    assert status["refine"][0]["before_after"]["refine_halves"]["shells"] == 18
    text = "\n".join(show_relion.render(status))
    assert "Refine3D own halves, unmasked" in text and "(RELION reported 36.1 A)" in text


def test_a_failed_or_unfinished_job_says_where_to_look(tmp_path):
    _, found = _measured(tmp_path, before=None, after=18, codes={"mra": 1, "relion": 0})
    assert found["state"] == "failed"
    assert any("exit 1): see before_after/job002/mra.log" in one for one in found["checks"])
    _, found = _measured(tmp_path / "b", before=None, after=None, codes={})
    assert found["state"] == "not finished"
    assert any("nothing reconstructed yet" in one for one in found["checks"])


def test_an_unmeasured_export_names_the_job_that_measures_it(tmp_path):
    particles = _particles()
    export = _export(tmp_path, particles)
    _refine(export, particles)
    text = "\n".join(show_relion.render(show_relion.read_export(export)))
    assert "did RELION improve on the export? Not measured yet" in text
    # --dry-run right after the script: the form Codex's rules let run outside its sandbox.
    assert (f"scripts/export_relion.py --dry-run --submit {export} "
            "--config <a lane config of the project> --before-after") in text
    _refine(export, particles, finished=False)
    (export / "Refine3D" / "job002" / "run_data.star").unlink()
    text = "\n".join(show_relion.render(show_relion.read_export(export)))
    assert "Not measured yet" not in text


def test_the_exports_check_says_whether_relion_sees_the_particles_where_we_put_them(tmp_path):
    export, _ = _measured(tmp_path, before=10, after=18,
                          codes={"mra": 0, "relion": 0, "export_check": 0})
    report = export / "before_after" / "job002" / "export_check" / "particle_check.json"
    report.parent.mkdir()
    passed = {"tag": {"passed": True, "shift_zyx_voxel": [0.1, -0.17, 0.0], "reasons": []}}
    report.write_text(json.dumps({"series": "039", "passed": True, "results": passed}))
    text = "\n".join(show_relion.render(show_relion.read_export(export)))
    assert "export check on series 039: passed" in text and "offsets up to 0.17 voxel" in text
    failed = {"p3": {"passed": False, "shift_zyx_voxel": [2.1, 0.0, 0.0],
                     "reasons": ["offset [2.1, 0.0, 0.0] voxel"]}}
    report.write_text(json.dumps({"series": "039", "passed": False, "results": failed}))
    text = "\n".join(show_relion.render(show_relion.read_export(export)))
    assert "export check on series 039: FAILED" in text and "p3: offset [2.1" in text
    report.unlink()
    (export / "before_after" / "job002" / "exit_codes.txt").write_text(
        "mra 0\nrelion 0\nexport_check 1\n")
    found = show_relion.read_export(export)["refine"][0]["before_after"]
    assert any("the export's check stopped (exit 1)" in one for one in found["checks"])


def test_the_mask_keeps_the_particle_and_leaves_the_noise_around_it_out():
    """A particle in the middle of its box, white noise over all of it: with the mask
    round the particle the halves agree further than without."""
    centre = np.indices((BOX,) * 3) - BOX // 2
    inside = (np.sqrt((centre**2).sum(axis=0)) <= 10).astype(np.float32)
    rng = np.random.default_rng(5)
    particle = _field(rng, lambda k: np.sqrt(40.0 * np.exp(-k / 2.0))) * inside
    a, b = (particle + 0.3 * rng.normal(size=particle.shape) for _ in range(2))
    masked = show_relion.fsc(a, b, inside, PIXEL)["0.143"]["shells"]
    unmasked = show_relion.fsc(a, b, None, PIXEL)["0.143"]["shells"]
    assert masked >= unmasked + 2


def test_half_maps_of_a_reconstruction_that_failed_are_not_measured(tmp_path):
    _, found = _measured(tmp_path, before=10, after=18, codes={"mra": 0, "relion": 139})
    assert found["state"] == "failed" and "judgement" not in found
    assert any("did not reconstruct at Refine3D's poses (exit 139)" in one
               for one in found["checks"])


# A round (scripts/export_relion.py --submit --binning): Refine3D/job004 goes on from
# Refine3D/job002, extracted again at another binning; rounds/job003/round.json says so.


def _round(tmp_path: Path, *, link=True) -> tuple[Path, list[RelionParticle]]:
    particles = _particles()
    export = _export(tmp_path, particles)
    first = relion_euler_to_matrix(30.0, 4.0, -30.0)
    second = relion_euler_to_matrix(0.0, 5.0, 0.0)
    _refine(export, particles, turn=first)
    _refine(export, particles, job_name="job004", start={"turn": first},
            turn=first @ second, resolutions=(36.1, 30.2, 28.4))
    if link:
        folder = export / "rounds" / "job003"
        folder.mkdir(parents=True)
        (folder / "round.json").write_text(json.dumps({
            "from": "Refine3D/job002", "extract": "Extract/job003", "refine": "Refine3D/job004",
            "binning": 4, "box": BOX, "pixel_angstrom": 6.72,
            "mask": "rounds/job003/mask.mrc"}))
    return export, particles


def test_a_rounds_poses_are_held_to_the_refine3d_it_went_on_from(tmp_path):
    export, _ = _round(tmp_path)
    status = show_relion.read_export(export)
    first, later = status["refine"]
    assert later["started_from"] == "Refine3D/job002" and first["started_from"] is None
    assert later["poses"]["iteration 0"]["turn_deg"]["max"] < 0.01
    assert later["poses"]["final"]["turn_deg"]["median"] == pytest.approx(5.0, abs=0.01)
    both = relion_euler_to_matrix(30.0, 4.0, -30.0) @ relion_euler_to_matrix(0.0, 5.0, 0.0)
    whole = np.degrees(np.arccos((np.trace(both) - 1) / 2))  # the two rounds' turns together
    assert later["poses"]["final, against the export"]["turn_deg"]["median"] == pytest.approx(
        whole, abs=0.01)
    assert abs(whole - 5.0) > 1
    assert not any("iteration 0 differs" in check for check in later["checks"])
    text = "\n".join(show_relion.render(status))
    assert "a round from Refine3D/job002: extracted again at bin 4 (6.72 A, box 48)" in text
    assert "poses against Refine3D/job002's final poses" in text
    assert "final, against the export" in text
    # By tomogram, this round's own turns: not the two rounds' together.
    assert "by tomogram: 039 20: 5.00 deg, 0.0 A; 096 18: 5.00 deg" in text


def test_without_its_round_a_later_refine3d_is_held_to_the_export(tmp_path):
    """The control: the same jobs without round.json, and iteration 0 of Refine3D/job004
    is read as RELION not having read the export's poses."""
    export, _ = _round(tmp_path, link=False)
    later = show_relion.read_export(export)["refine"][1]
    assert any("iteration 0 differs from the export" in one for one in later["checks"])


def test_a_round_is_measured_against_where_it_started_with_its_own_mask(tmp_path):
    export, _ = _round(tmp_path)
    _write_map(export / "rounds" / "job003" / "mask.mrc", np.ones((BOX,) * 3))
    _write_map(export / "reference" / "mask.mrc", np.ones((BOX + 2,) * 3))  # the export's
    _before_after(export, before=18, after=10, job="job004")
    status = show_relion.read_export(export)
    found = status["refine"][1]["before_after"]
    assert found["mask"] == "rounds/job003/mask.mrc" and found["checks"][:1] != [
        "reference/mask.mrc"]
    assert found["judgement"]["verdict"] == "worse"
    assert found["judgement"]["text"].startswith("This round made the map worse")
    text = "\n".join(show_relion.render(status))
    assert "at Refine3D/job002's poses" in text and "shared reference" not in text.split(
        "Refine3D/job004")[1]
    assert show_relion.overview_line(status).endswith("before and after: worse")


def test_a_round_that_sharpens_the_map_improved_it(tmp_path):
    export, _ = _round(tmp_path)
    _before_after(export, before=10, after=18, job="job004")
    found = show_relion.read_export(export)["refine"][1]["before_after"]
    assert found["judgement"]["verdict"] == "better"
    assert found["judgement"]["text"].startswith("This round improved the map")
    assert "at Refine3D/job002's" in found["judgement"]["text"]


def test_an_unmeasured_round_names_its_start(tmp_path):
    export, _ = _round(tmp_path)
    text = "\n".join(show_relion.render(show_relion.read_export(export)))
    assert "did this round improve on Refine3D/job002? Not measured yet" in text
