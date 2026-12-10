from __future__ import annotations

import math
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from cryoet_pipeline.backends.dynamo_search import dynamo_angles_from_matrix, dynamo_to_native
from cryoet_pipeline.imod_defocus import CtffindRow, write_imod_defocus_file
from cryoet_pipeline.models import AlignmentTransform, Artifact, ArtifactKind
from cryoet_pipeline.relion_export import (
    ImodReconstruction,
    RelionOptics,
    RelionParticle,
    RelionTilt,
    RelionView,
    SeriesSources,
    TomogramPlacement,
    _defocus_by_z,
    acquisition_ranks,
    assign_halves,
    box_start,
    defocus_angle_in_raw_frame,
    optimisation_set_text,
    pre_exposures,
    relion_pose,
    relion_tilt,
    remove_duplicates,
    standard_frame_reference,
    star_text,
    write_particles,
    write_tomogram_set,
)


def _gl_rotation(axis, deg):
    """gravis' t3Matrix::rotation (the GL formula), transcribed for this test."""

    n = np.asarray(axis, dtype=float)
    n = n / np.linalg.norm(n)
    a = math.radians(deg)
    cross = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    outer = np.outer(n, n)
    return outer + math.cos(a) * (np.eye(3) - outer) + math.sin(a) * cross


def _relion_pixel(tilt: RelionTilt, voxel, image_xy, size_xyz, pixel):
    """Tomogram::setProjectionMatrix (RELION 5.0) applied to a voxel, written
    from its source rather than through the module."""

    s0 = -np.array([int(size_xyz[0] / 2), int(size_xyz[1] / 2), int(size_xyz[2] / 2)], dtype=float)
    s1 = np.array([tilt.xshift_angstrom / pixel, tilt.yshift_angstrom / pixel, 0.0])
    s2 = np.array([int(image_xy[0] / 2), int(image_xy[1] / 2), 0.0])
    r = (
        _gl_rotation((0, 0, 1), tilt.zrot_deg)
        @ _gl_rotation((0, 1, 0), tilt.ytilt_deg)
        @ _gl_rotation((1, 0, 0), tilt.xtilt_deg)
    )
    return (r @ (np.asarray(voxel, dtype=float) + s0) + s1 + s2)[:2]


def _imod_pixel(transform: AlignmentTransform, voxel, image_xy, reconstruction: ImodReconstruction):
    """Where IMOD puts a voxel of its standard-orientation tomogram in the raw image.

    newstack: aligned - c' = A (raw - c) + D about the (n - 1) / 2 centres; tilt's
    projection in the standard orientation is Ry(tilt) Rx(-XAXISTILT) about
    ((Nx-1)/2, (Ny-1)/2, (Nz-1)/2 - zshift). That projection is the convention
    scripts/relion_geometry_check.py measured on TS_01 with RELION and IMOD, not
    something this test derives.
    """

    nx, ny, nz = reconstruction.size_xyz
    centre = np.array([(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2 - reconstruction.z_shift_px])
    projected = (
        _gl_rotation((0, 1, 0), transform.tilt_angle_deg)
        @ _gl_rotation((1, 0, 0), -reconstruction.x_axis_tilt_deg)
        @ (np.asarray(voxel, dtype=float) - centre)
    )[:2]
    aligned = projected + np.array([(nx - 1) / 2, (ny - 1) / 2])
    a = np.array([[transform.a11, transform.a12], [transform.a21, transform.a22]])
    d = np.array([transform.shift_x_px, transform.shift_y_px])
    raw_centre = np.array([(image_xy[0] - 1) / 2, (image_xy[1] - 1) / 2])
    return raw_centre + np.linalg.solve(a, aligned - np.array([(nx - 1) / 2, (ny - 1) / 2]) - d)


def _transform(rng, *, scale=1.0, tilt=None):
    angle = math.radians(rng.uniform(-180, 180))
    a = scale * np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    return AlignmentTransform(
        z_value=int(rng.integers(0, 60)),
        tilt_angle_deg=float(rng.uniform(-65, 65) if tilt is None else tilt),
        a11=float(a[0, 0]),
        a12=float(a[0, 1]),
        a21=float(a[1, 0]),
        a22=float(a[1, 1]),
        shift_x_px=float(rng.uniform(-80, 80)),
        shift_y_px=float(rng.uniform(-80, 80)),
    )


@pytest.mark.parametrize("seed", range(12))
def test_relion_projects_every_voxel_where_imod_does(seed: int) -> None:
    rng = np.random.default_rng(seed)
    image_xy = (int(rng.integers(300, 401)), int(rng.integers(300, 401)))  # odd and even sizes
    reconstruction = ImodReconstruction(
        size_xyz=(
            int(rng.integers(300, 401)),
            int(rng.integers(300, 401)),
            int(rng.integers(60, 121)),
        ),
        x_axis_tilt_deg=float(rng.uniform(-3, 3)),
        z_shift_px=float(rng.uniform(-25, 25)),
    )
    pixel = float(rng.uniform(1, 20))
    transform = _transform(rng)
    tilt = relion_tilt(
        transform, image_size_xy=image_xy, reconstruction=reconstruction, pixel_size_angstrom=pixel
    )
    assert tilt.dropped_px == pytest.approx(0.0, abs=1e-9)
    for voxel in rng.uniform(0, 1, size=(20, 3)) * np.array(reconstruction.size_xyz):
        np.testing.assert_allclose(
            _relion_pixel(tilt, voxel, image_xy, reconstruction.size_xyz, pixel),
            _imod_pixel(transform, voxel, image_xy, reconstruction),
            atol=1e-8,
        )


def test_magnification_is_reported_as_dropped_and_exact_at_the_centre() -> None:
    rng = np.random.default_rng(7)
    image_xy = (400, 380)
    # No x-axis tilt, and an untilted view, so that the voxel below projects onto
    # the aligned image's corner exactly.
    reconstruction = ImodReconstruction(
        size_xyz=(390, 410, 90), x_axis_tilt_deg=0.0, z_shift_px=-4.0
    )
    transform = _transform(rng, scale=1.002, tilt=0.0)
    tilt = relion_tilt(
        transform, image_size_xy=image_xy, reconstruction=reconstruction, pixel_size_angstrom=2.0
    )
    # A magnification m moves a point at r from the centre by |1 - 1/m| r.
    half_diagonal = math.hypot(389 / 2, 409 / 2)
    assert tilt.dropped_px == pytest.approx((1 - 1 / 1.002) * half_diagonal, rel=1e-6)
    centre = reconstruction.centre()
    np.testing.assert_allclose(
        _relion_pixel(tilt, centre, image_xy, reconstruction.size_xyz, 2.0),
        _imod_pixel(transform, centre, image_xy, reconstruction),
        atol=1e-8,
    )
    corner = centre + np.array([389 / 2, 409 / 2, 0.0])
    gap = np.linalg.norm(
        _relion_pixel(tilt, corner, image_xy, reconstruction.size_xyz, 2.0)
        - _imod_pixel(transform, corner, image_xy, reconstruction)
    )
    assert gap == pytest.approx(tilt.dropped_px, rel=1e-6)


def test_ts01_first_view_as_measured() -> None:
    # EMPIAR-10164 TS_01, view z=38 at bin8: the numbers of the run that
    # scripts/relion_geometry_check.py passed on 9 November 2026.
    transform = AlignmentTransform(
        z_value=38,
        tilt_angle_deg=-53.5,
        a11=0.0869669,
        a12=0.9962116,
        a21=-0.9962116,
        a22=0.0869669,
        shift_x_px=-118.771 / 8,
        shift_y_px=39.338 / 8,
    )
    tilt = relion_tilt(
        transform,
        image_size_xy=(927, 959),
        reconstruction=ImodReconstruction((960, 928, 296), -1.62, 0.0),
        pixel_size_angstrom=5.4,
    )
    assert tilt.xtilt_deg == pytest.approx(1.62)
    assert tilt.ytilt_deg == pytest.approx(-53.5)
    assert tilt.zrot_deg == pytest.approx(85.0108631175, abs=1e-8)
    assert tilt.xshift_angstrom == pytest.approx(30.7577048660, abs=1e-6)
    assert tilt.yshift_angstrom == pytest.approx(77.1629633569, abs=1e-6)


def test_a_mirroring_transform_is_refused() -> None:
    transform = AlignmentTransform(
        z_value=0,
        tilt_angle_deg=0.0,
        a11=-1.0,
        a12=0.0,
        a21=0.0,
        a22=1.0,
        shift_x_px=0.0,
        shift_y_px=0.0,
    )
    with pytest.raises(ValueError, match="mirrors"):
        relion_tilt(
            transform,
            image_size_xy=(100, 100),
            reconstruction=ImodReconstruction((100, 100, 20), 0.0, 0.0),
            pixel_size_angstrom=1.0,
        )


def test_defocus_angle_turns_back_by_the_alignment_rotation() -> None:
    angle = math.radians(-85.0)
    transform = AlignmentTransform(
        z_value=0,
        tilt_angle_deg=0.0,
        a11=math.cos(angle),
        a12=-math.sin(angle),
        a21=math.sin(angle),
        a22=math.cos(angle),
        shift_x_px=3.0,
        shift_y_px=-2.0,
    )
    assert defocus_angle_in_raw_frame(10.0, transform) == pytest.approx(95.0)
    assert defocus_angle_in_raw_frame(100.0, transform) == pytest.approx(5.0)


def test_pre_exposure_counts_views_left_out_later() -> None:
    # Dose-symmetric order 0, +3, -3, +6, -6; z 2 (the -3) was left out of the
    # alignment, but the +6 taken after it was exposed to it all the same.
    ranks = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    doses = {0: 3.0, 1: 3.0, 2: 3.0, 3: 2.5, 4: 2.5}
    result = pre_exposures(doses, ranks)
    assert result == {0: 0.0, 1: 3.0, 2: 6.0, 3: 9.0, 4: 11.5}
    shuffled = pre_exposures({10: 1.0, 11: 2.0, 12: 4.0}, {10: 2, 11: 0, 12: 1})
    assert shuffled == {11: 0.0, 12: 2.0, 10: 6.0}


@pytest.mark.parametrize(
    "doses, ranks, message",
    [
        ({0: 1.0}, {1: 0}, "same views"),
        ({0: 1.0, 1: 1.0}, {0: 0, 1: 0}, "share"),
        ({0: -1.0}, {0: 0}, "dose"),
        ({0: float("nan")}, {0: 0}, "dose"),
    ],
)
def test_pre_exposure_refuses_bad_input(doses, ranks, message) -> None:
    with pytest.raises(ValueError, match=message):
        pre_exposures(doses, ranks)


def test_star_text_is_relion_loop_format() -> None:
    text = star_text(
        [("global", ("rlnTomoName", "rlnTomoHand", "rlnVoltage"), [("TS_01", -1, 300.0)])]
    )
    lines = text.splitlines()
    assert "# version 50001" in lines
    start = lines.index("data_global")
    assert lines[start : start + 6] == [
        "data_global",
        "",
        "loop_",
        "_rlnTomoName #1",
        "_rlnTomoHand #2",
        "_rlnVoltage #3",
    ]
    assert "TS_01 -1 300.000000" in lines


@pytest.mark.parametrize("value", ["has space", "", float("inf"), True])
def test_star_text_refuses_values_it_cannot_write(value) -> None:
    with pytest.raises((ValueError, TypeError)):
        star_text([("x", ("rlnA",), [(value,)])])


def test_star_text_refuses_a_short_row() -> None:
    with pytest.raises(ValueError, match="2 labels"):
        star_text([("x", ("rlnA", "rlnB"), [(1,)])])


def _view(section: int) -> RelionView:
    tilt = RelionTilt(
        xtilt_deg=0.5,
        ytilt_deg=-3.0,
        zrot_deg=85.0,
        xshift_angstrom=1.0,
        yshift_angstrom=-2.0,
        dropped_px=0.0,
    )
    return RelionView(
        image=f"{section}@tilt_series/TS_01.mrcs",
        nominal_tilt_deg=-3.0,
        pre_exposure=3.0,
        defocus_u_angstrom=30000.0,
        defocus_v_angstrom=29000.0,
        defocus_angle_deg=12.0,
        tilt=tilt,
    )


def test_write_tomogram_set_points_tomograms_star_at_relative_tilt_series(tmp_path) -> None:
    optics = RelionOptics(
        voltage_kv=300.0,
        spherical_aberration_mm=2.7,
        amplitude_contrast=0.07,
        original_pixel_size_angstrom=0.675,
    )
    path = write_tomogram_set(
        tmp_path, {"TS_01": ([_view(1), _view(2)], (960, 928, 296), 5.4)}, optics=optics, hand=-1
    )
    global_lines = path.read_text().splitlines()
    assert (
        "TS_01 tilt_series/TS_01.star 300.000000 2.700000 0.070000 0.675000 -1 5.400000 960 928 296"
        in global_lines
    )
    series_lines = (tmp_path / "tilt_series" / "TS_01.star").read_text().splitlines()
    assert "data_TS_01" in series_lines
    rows = [line for line in series_lines if "@tilt_series/" in line]
    assert [row.split()[0] for row in rows] == [
        "1@tilt_series/TS_01.mrcs",
        "2@tilt_series/TS_01.mrcs",
    ]
    assert rows[1].split()[1:] == [
        "-3.000000",
        "3.000000",
        "30000.000000",
        "29000.000000",
        "12.000000",
        "0.500000",
        "-3.000000",
        "85.000000",
        "1.000000",
        "-2.000000",
    ]


def test_write_tomogram_set_refuses_a_hand_that_is_not_a_sign(tmp_path) -> None:
    optics = RelionOptics(300.0, 2.7, 0.1, 1.0)
    with pytest.raises(ValueError, match="rlnTomoHand"):
        write_tomogram_set(
            tmp_path, {"TS_01": ([_view(1)], (10, 10, 10), 1.0)}, optics=optics, hand=0
        )


# Particles -------------------------------------------------------------------


def _relion_euler(rot_deg, tilt_deg, psi_deg):
    """Euler::anglesToMatrix3 (src/jaz/math/Euler_angles_relion.h, RELION 5.0), as written there."""

    sp, cp = math.sin(math.radians(rot_deg)), math.cos(math.radians(rot_deg))
    st, ct = math.sin(math.radians(tilt_deg)), math.cos(math.radians(tilt_deg))
    sc, cc = math.sin(math.radians(psi_deg)), math.cos(math.radians(psi_deg))
    return np.array(
        [
            [cc * ct * cp - sc * sp, cc * ct * sp + sc * cp, -cc * st],
            [-sc * ct * cp - cc * sp, -sc * ct * sp + cc * cp, sc * st],
            [st * cp, st * sp, ct],
        ]
    )


def _random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    return q if np.linalg.det(q) > 0 else -q


@pytest.mark.parametrize("seed", range(10))
def test_relion_places_every_reference_point_where_the_pipeline_pose_does(seed: int) -> None:
    # The pipeline's side through its own code path: the native pose from
    # dynamo_to_native, x_in = cN + A (x_out - cN) + s, in the box extraction cut
    # at `start`; then IMOD's standard orientation (z reversed). RELION's side as
    # ParticleSet places a reference point: centred / pixel + size / 2 + E (r - N/2),
    # with the reference mirrored as standard_frame_reference mirrors it.
    rng = np.random.default_rng(seed)
    box = 2 * int(rng.integers(8, 33))
    shape = (int(rng.integers(80, 140)), int(rng.integers(150, 260)), int(rng.integers(150, 260)))
    pixel = float(rng.uniform(2, 15))
    placement = TomogramPlacement(shape, 1, pixel)
    start = rng.integers(0, 40, size=3).astype(float)
    angles = dynamo_angles_from_matrix(_random_rotation(rng).T)
    shift = rng.uniform(-3, 3, size=3)
    centred, (rot, tilt, psi) = relion_pose(
        box_start_xyz=start,
        box=box,
        dynamo_angles_deg=angles,
        dynamo_shift_px=shift,
        placement=placement,
    )
    a_native, s_native = dynamo_to_native(angles, shift, box)
    native_centre = (box - 1) / 2
    position = centred / pixel + np.array(placement.size_xyz()) / 2.0
    e = _relion_euler(rot, tilt, psi)
    for r in rng.uniform(0, box - 1, size=(10, 3)):
        canonical = start + native_centre + a_native @ (r - native_centre) + s_native
        standard = np.array([canonical[0], canonical[1], (shape[0] - 1) - canonical[2]])
        mirrored = np.array([r[0], r[1], 2 * (box // 2) - r[2]])
        np.testing.assert_allclose(position + e @ (mirrored - box // 2), standard, atol=1e-9)


def test_an_odd_box_is_refused() -> None:
    placement = TomogramPlacement((50, 60, 70), 1, 5.0)
    with pytest.raises(ValueError, match="even"):
        relion_pose(
            box_start_xyz=(1, 2, 3),
            box=47,
            dynamo_angles_deg=(0, 0, 0),
            dynamo_shift_px=(0, 0, 0),
            placement=placement,
        )


def test_standard_frame_reference_mirrors_z_about_the_relion_centre() -> None:
    even = np.zeros((8, 5, 5))
    even[6, 2, 3] = 1.0
    even[4, 1, 1] = 2.0  # int(8/2): stays
    mirrored = standard_frame_reference(even)
    assert mirrored[2, 2, 3] == 1.0 and mirrored[4, 1, 1] == 2.0 and mirrored.sum() == 3.0
    odd = np.zeros((7, 3, 3))
    odd[5, 0, 0] = 1.0
    assert standard_frame_reference(odd)[1, 0, 0] == 1.0


def test_centred_angstrom_puts_a_binned_voxel_at_the_middle_of_its_pixels() -> None:
    # A voxel u of a tomogram binned 4 times over the stack covers stack pixels
    # 4u .. 4u + 3 (block binning, the final stack's), so its centre is 4u + 1.5;
    # z is reversed first, into IMOD's standard orientation.
    placement = TomogramPlacement((30, 40, 50), 4, 2.5)
    size = np.array(placement.size_xyz(), dtype=float)
    assert placement.size_xyz() == (200, 160, 120)
    for x, y, z in [(0, 0, 0), (49, 39, 29), (10, 20, 5)]:
        decentred = placement.centred_angstrom((x, y, z)) / 2.5 + size / 2.0
        np.testing.assert_allclose(decentred, [4 * x + 1.5, 4 * y + 1.5, 4 * (29 - z) + 1.5])
    assert placement.reconstruction(x_axis_tilt_deg=1.0, z_shift_px=3.0).z_shift_px == 12.0


def test_write_particles_names_each_particle_and_its_half(tmp_path) -> None:
    particles = [
        RelionParticle("TS_01", 1, (1.0, 2.0, 3.0), (10.0, 20.0, 30.0), class_number=2, half_set=1),
        RelionParticle("TS_01", 2, (4.0, 5.0, 6.0), (0.0, 90.0, 0.0), class_number=2, half_set=2),
    ]
    lines = write_particles(tmp_path / "particles.star", particles).read_text().splitlines()
    assert "data_particles" in lines and "_rlnRandomSubset #10" in lines
    assert "TS_01 TS_01/2 4.000000 5.000000 6.000000 0.000000 90.000000 0.000000 2 2" in lines
    with pytest.raises(ValueError, match="every particle or for none"):
        write_particles(
            tmp_path / "x.star", [particles[0], RelionParticle("TS_01", 3, (0, 0, 0), (0, 0, 0))]
        )
    with pytest.raises(ValueError, match="share a name"):
        write_particles(tmp_path / "x.star", [particles[0], particles[0]])
    no_halves = write_particles(
        tmp_path / "y.star", [RelionParticle("TS_01", 1, (0, 0, 0), (0, 0, 0))]
    )
    assert "_rlnRandomSubset" not in no_halves.read_text()


def _manifest(stamps):
    return SimpleNamespace(
        images=[
            SimpleNamespace(z_value=z, metadata={"DateTime": s} if s else {}) for z, s in stamps
        ]
    )


def test_acquisition_order_comes_from_the_mdoc_clock() -> None:
    ranks, source = acquisition_ranks(
        _manifest(
            [
                (0, "30-Nov-15  15:21:38"),
                (1, "30-Nov-15  15:22:37"),
                (2, "30-Nov-15  15:23:20"),
                (3, "30-Nov-15  15:21:59"),
            ]
        )
    )
    assert source == "mdoc DateTime" and ranks == {0: 0, 3: 1, 1: 2, 2: 3}
    ranks, source = acquisition_ranks(_manifest([(0, "30-Nov-15  15:21:38"), (5, None), (2, None)]))
    assert source.startswith("z value") and ranks == {0: 0, 2: 1, 5: 2}


def _ctf_sources(tmp_path, *, backend="ctffind5", fitted_on="final"):
    rows = [
        CtffindRow(
            view=v,
            defocus1_angstrom=30000.0 + v,
            defocus2_angstrom=29000.0 + v,
            astigmatism_azimuth_deg=10.0 * v,
            phase_shift_rad=0.0,
            cross_correlation=None,
            fit_resolution_angstrom=None,
        )
        for v in (1, 2, 3)
    ]
    path = tmp_path / "fit.defocus"
    write_imod_defocus_file(path, rows, [-3.0, 0.0, 3.0])
    model = Artifact(
        id="ctf",
        kind=ArtifactKind.CTF_MODEL,
        path=path,
        parameters={"backend": backend, "z_values": [11, 10, 12], "input_stack_id": fitted_on},
    )
    final = Artifact(id="final", kind=ArtifactKind.ALIGNED_TILT_STACK, path=tmp_path / "final.st")
    return SeriesSources(
        name="TS",
        tomogram=None,
        alignment=None,
        raw_stack=None,  # type: ignore[arg-type]
        final_stack=final,
        ctf_model=model,
        manifest=None,
    )  # type: ignore[arg-type]


def test_defocus_is_read_by_z_value_from_the_ctf_model(tmp_path) -> None:
    notes: list[str] = []
    defocus = _defocus_by_z(_ctf_sources(tmp_path), notes)
    assert defocus == {
        11: (30001.0, 29001.0, 10.0),
        10: (30002.0, 29002.0, 20.0),
        12: (30003.0, 29003.0, 30.0),
    }
    assert notes == []
    notes = []
    _defocus_by_z(_ctf_sources(tmp_path, fitted_on="elsewhere"), notes)
    assert any("fitted on elsewhere" in note for note in notes)
    notes = []
    plotter = _defocus_by_z(_ctf_sources(tmp_path, backend="ctfplotter"), notes)
    assert plotter[11] == (30001.0 - 500.0, 30001.0 - 500.0, 0.0)
    assert any("without astigmatism" in note for note in notes)


# A class of an MRA run -------------------------------------------------------


def test_box_start_is_where_extraction_cut_the_box() -> None:
    from cryoet_pipeline.backends.subtomogram import _unclipped_start

    rng = np.random.default_rng(5)
    picks = list(rng.uniform(0, 300, size=(200, 3))) + [np.array([10.5, 11.5, 12.5])]
    for box in (32, 48, 64):
        for pick in picks:
            row = SimpleNamespace(x_px=float(pick[0]), y_px=float(pick[1]), z_px=float(pick[2]))
            z, y, x = _unclipped_start(row, half=box // 2)
            assert box_start(pick, box) == (x, y, z)


def test_duplicates_leave_out_the_worse_of_two_close_particles() -> None:
    centres = {
        1: np.array([0.0, 0, 0]),
        2: np.array([1.0, 0, 0]),
        3: np.array([10.0, 0, 0]),
        4: np.array([0.5, 0, 0]),
    }
    series = {1: "a", 2: "a", 3: "a", 4: "b"}
    score = {1: 0.5, 2: 0.9, 3: 0.1, 4: 0.2}
    kept, dropped = remove_duplicates(centres, series, score, min_distance=3.0)
    assert kept == [2, 3, 4] and dropped == [(1, 2)]
    # A chain: 1-2 and 2-3 are close, 1-3 are not. 2 scores best, so both go.
    chain = {1: np.array([0.0, 0, 0]), 2: np.array([2.0, 0, 0]), 3: np.array([4.0, 0, 0])}
    kept, dropped = remove_duplicates(
        chain, dict.fromkeys(chain, "a"), {1: 0.1, 2: 0.9, 3: 0.2}, 3.0
    )
    assert kept == [2] and sorted(dropped) == [(1, 2), (3, 2)]


def test_halves_keep_neighbours_together_and_balance_the_class() -> None:
    rng = np.random.default_rng(1)
    centres, series = {}, {}
    tag = 0
    for name in ("a", "b"):
        for _ in range(40):  # lone particles, far apart
            tag += 1
            centres[tag] = rng.uniform(0, 1000, size=3) * np.array([10.0, 10, 1])
            series[tag] = name
    group = []
    for offset in range(3):  # three neighbours, each within a box of the next only
        tag += 1
        centres[tag] = np.array([5.0 + 40 * offset, 5.0, 5.0])
        series[tag] = "a"
        group.append(tag)
    halves, linked = assign_halves(centres, series, link_distance=48.0, seed=3)
    assert linked == [3]
    assert len({halves[member] for member in group}) == 1
    counts = Counter(halves.values())
    assert abs(counts[1] - counts[2]) <= 1
    assert assign_halves(centres, series, 48.0, seed=3) == (halves, linked)
    assert assign_halves(centres, series, 48.0, seed=4)[0] != halves


def test_halves_balance_the_class_when_one_array_fills_each_series() -> None:
    # RyR1's class 1 at MDC (10 November 2026), dealt series by series, came out 782
    # against 404. Here 1,186 particles in five series, each mostly one array of
    # neighbours 22 voxels apart, linked at a box of 52; the rest lie 100 apart.
    centres, series, arrays = {}, {}, []
    tag = 0
    for name, array, lone in (
        ("039", 200, 77),
        ("096", 140, 49),
        ("097", 190, 75),
        ("125", 210, 70),
        ("161", 120, 55),
    ):
        members = []
        for index in range(array):
            tag += 1
            centres[tag] = np.array([30.0 + 22 * (index % 20), 30.0 + 22 * (index // 20), 100])
            series[tag] = name
            members.append(tag)
        arrays.append(members)
        for index in range(lone):
            tag += 1
            centres[tag] = np.array([1000.0 + 100 * index, 1000.0, 100.0])
            series[tag] = name
    largest_in = set()
    for seed in range(10):
        halves, linked = assign_halves(centres, series, link_distance=52.0, seed=seed)
        counts = Counter(halves.values())
        assert abs(counts[1] - counts[2]) <= 1, (seed, counts)
        assert linked == [210, 200, 190, 140, 120]
        assert all(len({halves[member] for member in members}) == 1 for members in arrays)
        largest_in.add(halves[arrays[3][0]])
    assert largest_in == {1, 2}  # which half takes the largest array is the seed's


def test_optimisation_set_names_the_particles_and_tomograms() -> None:
    text = optimisation_set_text("particles.star", "tomograms.star")
    assert "_rlnTomoParticlesFile particles.star" in text
    assert "_rlnTomoTomogramsFile tomograms.star" in text
    assert "data_" in text.splitlines()
    with pytest.raises(ValueError):
        optimisation_set_text("a b.star", "tomograms.star")


def _export_manifest(path, tags, *, decoys=(), project="/fast/p/outputs/ryr1"):
    import json

    particles = [
        {
            "tag": tag,
            "run": "TS_A" if tag <= 6 else "TS_B",
            "source_stack_id": f"{'TS_A' if tag <= 6 else 'TS_B'}:particle_stack:cubic-crop:bin8",
            "native_record": {"x_px": 10.0 + tag, "y_px": 20.0 + tag, "z_px": 30.0 + tag},
            "decoy": tag in decoys,
        }
        for tag in tags
    ]
    path.write_text(
        json.dumps(
            {
                "source_project": project,
                "box_size_px": 16,
                "pixel_spacing_angstrom": 13.44,
                "wedge": {"ranges": {"TS_A": [-50.0, 60.0], "TS_B": [-40.0, 55.0]}},
                "particles": particles,
            }
        )
    )


def test_origins_come_from_an_export_manifest(tmp_path) -> None:
    from cryoet_pipeline.relion_export import origins_from_manifest

    _export_manifest(tmp_path / "export_manifest.json", [1, 7])
    project, box, pixel, origins = origins_from_manifest(tmp_path / "export_manifest.json")
    assert (str(project), box, pixel) == ("/fast/p/outputs/ryr1", 16, 13.44)
    assert origins[7] == ("TS_B", "TS_B:particle_stack:cubic-crop:bin8", (17.0, 27.0, 37.0))


def test_a_class_of_a_dynamo_project_in_an_export_is_read_through_its_manifest(tmp_path) -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_classification_report import BOX, SECOND, TAGS, make_project, sphere

    from cryoet_pipeline.relion_export import read_run_class

    project = make_project(tmp_path)
    _export_manifest(project.parent / "export_manifest.json", TAGS, decoys=(2,))
    chosen = read_run_class(project, 1)
    expected = sorted(tag for tag, channel in SECOND.items() if channel == 1 and tag != 2)
    assert [member.tag for member in chosen.members] == expected
    assert chosen.iteration == 2 and chosen.decoys_left_out == 1
    assert (chosen.box, chosen.pixel_angstrom) == (BOX, 13.44)
    first = chosen.members[0]
    assert (first.series, first.pick_xyz) == ("TS_A", (11.0, 21.0, 31.0))
    np.testing.assert_allclose(chosen.average, -sphere(4))
    np.testing.assert_allclose(chosen.mask, sphere(6))
    assert "export manifest" in chosen.source


def test_a_run_nothing_traces_is_refused(tmp_path) -> None:
    from cryoet_pipeline.relion_export import read_run_class

    (tmp_path / "lonely").mkdir()
    with pytest.raises(ValueError, match="nothing says where"):
        read_run_class(tmp_path / "lonely", 1)


def test_sources_follow_the_reconstruction_not_every_ancestor(tmp_path) -> None:
    # As RyR1's 039 at MDC: the CTF model that corrected the stack was fitted on
    # another lane's final stack, so the tomogram has two final stacks as ancestors.
    import json

    from cryoet_pipeline.artifacts import ArtifactRegistry
    from cryoet_pipeline.models import Artifact, ArtifactKind
    from cryoet_pipeline.relion_export import series_sources

    project = tmp_path / "ryr1"
    (project / "manifests").mkdir(parents=True)
    alignment = project / "fine.json"
    alignment.write_text(
        json.dumps(
            {
                "tilt_series_id": "039",
                "backend": "imod_tiltalign",
                "stage": "fine",
                "input_stack_id": "039:tilt_stack",
                "input_binning": 4,
                "tilt_axis_angle_deg": 85.0,
                "transform_semantics": "global",
                "transforms": [
                    {
                        "z_value": 0,
                        "tilt_angle_deg": 0.0,
                        "a11": 1.0,
                        "a12": 0.0,
                        "a21": 0.0,
                        "a22": 1.0,
                        "shift_x_px": 0.0,
                        "shift_y_px": 0.0,
                    }
                ],
            }
        )
    )
    (project / "manifests" / "039.json").write_text(
        json.dumps(
            {
                "tilt_series_id": "039",
                "images": [
                    {
                        "z_value": 0,
                        "tilt_angle_deg": 0.0,
                        "subframe_path": "a.tif",
                        "num_subframes": 10,
                        "pixel_spacing_angstrom": 1.68,
                        "binning": 1,
                    }
                ],
            }
        )
    )

    def artifact(id_, kind, parents=(), **parameters):
        return Artifact(
            id=id_,
            kind=kind,
            path=project / f"{id_}.x",
            parent_ids=list(parents),
            parameters=parameters,
        )

    registry = ArtifactRegistry.empty()
    registry.add(artifact("039:tilt_stack", ArtifactKind.TILT_STACK))
    registry.add(
        Artifact(
            id="039:alignment:fine",
            kind=ArtifactKind.ALIGNMENT,
            path=alignment,
            parent_ids=["039:tilt_stack"],
        )
    )
    for final in ("039:aligned_tilt_stack:final", "039:aligned_tilt_stack:final:bin8"):
        registry.add(
            artifact(
                final,
                ArtifactKind.ALIGNED_TILT_STACK,
                ("039:tilt_stack", "039:alignment:fine"),
                purpose="final_alignment",
            )
        )
    registry.add(
        artifact(
            "039:ctf_model",
            ArtifactKind.CTF_MODEL,
            ("039:aligned_tilt_stack:final", "039:alignment:fine"),
        )
    )
    registry.add(
        artifact(
            "039:aligned_tilt_stack:ctf:bin8",
            ArtifactKind.ALIGNED_TILT_STACK,
            ("039:aligned_tilt_stack:final:bin8", "039:ctf_model"),
            purpose="ctf_corrected",
        )
    )
    registry.add(
        artifact(
            "039:tomogram:fine:bin8",
            ArtifactKind.TOMOGRAM,
            ("039:aligned_tilt_stack:ctf:bin8", "039:alignment:fine"),
        )
    )
    registry.write(project / "artifacts.json")

    sources = series_sources(project, "039", "039:tomogram:fine:bin8")
    assert sources.final_stack.id == "039:aligned_tilt_stack:final:bin8"
    assert sources.ctf_model is not None and sources.ctf_model.id == "039:ctf_model"
    assert sources.raw_stack.id == "039:tilt_stack" and sources.alignment.stage == "fine"


# Another pixel (export_relion.py --binning, and a round with --submit --binning): the
# class average, its mask or RELION's map, resampled to the new box. Held to RELION's
# own relion_image_handler --rescale_angpix --new_box: the same map to 3e-7 of its peak
# up (52 -> 104) and 8e-5 down (52 -> 26), the same centre of mass (9 December 2026,
# RELION 5.0.1 on a Mac); here, to where the centre must go by the definition of
# RELION's box centre, int(N/2).


def _blob(size: int, centre_zyx, sigma: float) -> np.ndarray:
    z, y, x = np.mgrid[:size, :size, :size].astype(float)
    distance = sum((axis - c) ** 2 for axis, c in zip((z, y, x), centre_zyx, strict=True))
    return np.exp(-distance / (2 * sigma * sigma))


def _centre_of_mass(volume: np.ndarray) -> np.ndarray:
    grid = np.mgrid[tuple(slice(0, n) for n in volume.shape)]
    weight = np.clip(volume, 0, None)
    return np.array([(axis * weight).sum() / weight.sum() for axis in grid])


@pytest.mark.parametrize("size, box", [(52, 104), (52, 26), (48, 96), (52, 52)])
def test_a_resampled_map_keeps_relions_centre_and_its_grey_values(size, box):
    from cryoet_pipeline.relion_export import resample_map

    offset = np.array([5.0, -3.0, 7.0])
    volume = _blob(size, size // 2 + offset, sigma=3.0)
    resampled = resample_map(volume, box)
    assert resampled.shape == (box,) * 3
    # The same blob sampled on the new grid: voxel int(N/2) + d goes to
    # int(box/2) + d box/N, and the width scales with it (a Gaussian this wide has no
    # power to speak of past either Nyquist).
    scale = box / size
    expected = _blob(box, box // 2 + offset * scale, sigma=3.0 * scale)
    assert np.abs(resampled - expected).max() < 1e-4
    assert np.allclose(_centre_of_mass(resampled), box // 2 + offset * scale, atol=0.02)


def test_a_map_resampled_up_and_back_is_the_map():
    from cryoet_pipeline.relion_export import resample_map

    volume = _blob(52, (30.0, 22.0, 27.5), sigma=3.0)  # no power at Nyquist to share
    assert np.allclose(resample_map(resample_map(volume, 104), 52), volume, atol=1e-9)


@pytest.mark.parametrize("size, box", [(52, 104), (52, 26), (51, 102)])
def test_a_resampled_mask_stays_soft_between_zero_and_one_where_it_was(size, box):
    """An odd box too, whose centre int(N/2) is not N/2: RELION's boxes are even, but
    the centre is RELION's either way."""
    from cryoet_pipeline.relion_export import resample_mask

    centre = size // 2
    z, y, x = np.mgrid[:size, :size, :size].astype(float)
    radius = np.sqrt((z - centre - 3) ** 2 + (y - centre + 2) ** 2 + (x - centre) ** 2)
    mask = np.clip((14.0 - radius) / 3.0 + 0.5, 0.0, 1.0)  # a sphere, a 3-voxel soft edge
    resampled = resample_mask(mask, box)
    assert resampled.min() >= 0.0 and resampled.max() <= 1.0
    assert np.allclose(_centre_of_mass(resampled), box // 2 + np.array([3, -2, 0]) * box / size,
                       atol=0.05)
    assert resampled.sum() * (size / box) ** 3 == pytest.approx(mask.sum(), rel=0.02)
    edge = (resampled > 0.05) & (resampled < 0.95)
    assert edge.any()
    assert np.array_equal(resample_mask(mask, size), mask)


@pytest.mark.parametrize(
    "box, from_pixel, to_pixel, expected",
    [(52, 13.44, 6.72, 104), (52, 13.44, 26.88, 26), (52, 13.44, 13.44, 52),
     (52, 13.44, 10.0, None),  # 69.9 voxels
     (50, 13.44, 26.88, None)],  # 25 voxels: odd
)
def test_a_box_rescales_only_to_an_even_whole_number(box, from_pixel, to_pixel, expected):
    from cryoet_pipeline.relion_export import rescaled_box

    assert rescaled_box(box, from_pixel, to_pixel) == expected
