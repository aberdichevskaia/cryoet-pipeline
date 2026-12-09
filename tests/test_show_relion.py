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
            resolutions=(39.1, 38.0, 36.1), symmetry="C1", **last) -> Path:
    job = export / "Refine3D" / "job002"
    kept = particles[:-2]
    _relion_star(job / "run_it000_data.star", kept)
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
        "run-class1: 40 particles, Refine3D finished at 36.1 A")
    nothing = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path)],
                             capture_output=True, text=True)
    assert nothing.returncode != 0 and "no export" in nothing.stderr
