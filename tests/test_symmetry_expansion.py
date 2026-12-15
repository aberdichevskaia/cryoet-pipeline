"""Symmetry expansion (docs/symmetry_expansion.md): the copies' poses, checked against
fourfold turns made by array rotation, not by the module's own resampling."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tomobear.backends.dynamo_search import average_class, euler_matrix, resample
from tomobear.mra_setup import Round
from tomobear.symmetry_expansion import (
    SymmetryExpansion,
    copy_disagreement,
    expand_poses,
    rz,
    stride_of_copies,
    symmetrized,
    tag_stride,
)

BOX = 24
TILTS = (-60.0, 60.0)


def _quarter_turn(volume: np.ndarray) -> np.ndarray:
    """The map turned by 90 deg about the z axis through voxel N / 2 (Dynamo's centre),
    by moving voxels: out[z, y, x] = V[z, x, N - y], wrapping at y = 0."""
    return np.roll(np.rot90(volume, 1, axes=(1, 2)), 1, axis=1)


def _fourfold(volume: np.ndarray) -> np.ndarray:
    turns = [volume]
    for _ in range(3):
        turns.append(_quarter_turn(turns[-1]))
    return np.mean(turns, axis=0)


def _blobs(centres_and_weights) -> np.ndarray:
    z, y, x = np.indices((BOX,) * 3) - BOX // 2
    volume = np.zeros((BOX,) * 3)
    for (cx, cy, cz), weight in centres_and_weights:
        volume += weight * np.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / 2.0)
    return volume


def _asymmetric() -> np.ndarray:
    """Blobs of different weights at no symmetric places, inside 7 px of the centre."""
    return _blobs([((3, 1, 0), 1.0), ((-2, 4, 1), 0.7), ((0, -3, -2), 0.5),
                   ((-4, -1, 3), 0.8), ((1, 2, -4), 0.4)])


def _inside(radius: float = 9.0) -> np.ndarray:
    z, y, x = np.indices((BOX,) * 3) - BOX // 2
    return x ** 2 + y ** 2 + z ** 2 <= radius ** 2


def _poses(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    angles = np.column_stack([rng.uniform(-180, 180, count),
                              np.degrees(np.arccos(rng.uniform(-1, 1, count))),
                              rng.uniform(-180, 180, count)])
    shifts = rng.uniform(-1.0, 1.0, (count, 3))
    return angles, shifts


def _particles(reference: np.ndarray, angles: np.ndarray, shifts: np.ndarray) -> list:
    """The reference at each pose: pulled at c + M (y - c - s), the pose averaging undoes."""
    return [resample(reference, angle, euler_matrix(angle) @ shift,
                     coordinates_in_double=True)[0]
            for angle, shift in zip(angles, shifts, strict=True)]


def _raw(particles, angles, shifts) -> np.ndarray:
    """The plain average at the poses, no Fourier weighting (the wedge does not enter)."""
    mask = _inside(10.0).astype(float)
    return average_class(particles, angles, shifts, [TILTS] * len(angles), mask).raw


def _cc(first: np.ndarray, second: np.ndarray, where: np.ndarray) -> float:
    a, b = first[where] - first[where].mean(), second[where] - second[where].mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def _expanded_raw(particles, tags, angles, shifts, expansion):
    copies, rows, copy_angles, copy_shifts = expand_poses(tags, angles, shifts, expansion)
    return _raw([particles[row] for row in rows], copy_angles, copy_shifts)


def test_narot_is_the_turn_about_the_reference_axis() -> None:
    angles, _ = _poses(5, 1)
    for angle in angles:
        turned = euler_matrix([angle[0], angle[1], angle[2] + 90.0])
        np.testing.assert_allclose(turned, rz(90.0) @ euler_matrix(angle), atol=1e-12)
        # tdrot turns the particle about the tomogram's z: another rotation.
        assert np.abs(euler_matrix([angle[0] + 90.0, angle[1], angle[2]])
                      - rz(90.0) @ euler_matrix(angle)).max() > 0.1


def test_symmetrized_is_the_fourfold_average_of_array_turns() -> None:
    volume = _asymmetric()
    inside = _inside()
    ours = symmetrized(volume, SymmetryExpansion(4))
    np.testing.assert_allclose(ours[inside], _fourfold(volume)[inside], atol=1e-5)
    # The test has power: the map itself is far from fourfold.
    assert _cc(volume, _fourfold(volume), inside) < 0.7
    # About an axis through the centre + (1, -2): roll the axis to the centre and back.
    # Within 6 px every turn about it stays inside the box.
    off = symmetrized(volume, SymmetryExpansion(4, (1.0, -2.0)))
    rolled = np.roll(_fourfold(np.roll(volume, (2, -1), axis=(1, 2))), (-2, 1), axis=(1, 2))
    near = _inside(6.0)
    np.testing.assert_allclose(off[near], rolled[near], atol=1e-5)


def test_the_copies_average_to_the_symmetrized_average() -> None:
    reference = _asymmetric()
    angles, shifts = _poses(12, 2)
    tags = np.arange(1, 13)
    particles = _particles(reference, angles, shifts)
    inside = _inside()
    plain = _raw(particles, angles, shifts)
    expected = _fourfold(plain)
    copies = _expanded_raw(particles, tags, angles, shifts, SymmetryExpansion(4))
    assert _cc(copies, expected, inside) > 0.9999
    # Turned by tdrot instead, the copies blur into something else.
    _, rows, wrong, wrong_shifts = expand_poses(tags, angles, shifts, SymmetryExpansion(4))
    wrong = wrong.copy()
    turn = np.tile(np.arange(4) * 90.0, len(tags))
    wrong[:, 2] = angles[rows, 2]
    wrong[:, 0] = angles[rows, 0] + turn
    blurred = _raw([particles[row] for row in rows], wrong, wrong_shifts)
    assert _cc(blurred, expected, inside) < 0.9
    # Unexpanded, the average is the C1 map, not the fourfold one.
    assert _cc(plain, expected, inside) < 0.7


@pytest.mark.parametrize("offset", [(1.0, -2.0), (-1.0, 0.0)])
def test_an_axis_off_the_centre_needs_its_offset(offset) -> None:
    """A map fourfold about the centre + offset, made by array turns and a roll: its
    copies average back to it only when the offset is given, with the shift's sign."""
    ox, oy = offset
    symmetric = np.roll(_fourfold(_asymmetric()), (int(oy), int(ox)), axis=(1, 2))
    np.testing.assert_allclose(  # fourfold about the offset axis, by construction
        np.roll(_fourfold(np.roll(symmetric, (-int(oy), -int(ox)), axis=(1, 2))),
                (int(oy), int(ox)), axis=(1, 2)), symmetric, atol=1e-12)
    angles, shifts = _poses(10, 3)
    tags = np.arange(1, 11)
    particles = _particles(symmetric, angles, shifts)
    inside = _inside(8.0)
    plain = _raw(particles, angles, shifts)
    right = _expanded_raw(particles, tags, angles, shifts, SymmetryExpansion(4, offset))
    centred = _expanded_raw(particles, tags, angles, shifts, SymmetryExpansion(4))
    flipped = _expanded_raw(particles, tags, angles, shifts,
                            SymmetryExpansion(4, (-ox, -oy)))
    good = _cc(right, plain, inside)
    assert good > 0.995
    assert _cc(centred, plain, inside) < good - 0.05
    assert _cc(flipped, plain, inside) < good - 0.05


def test_copies_keep_their_particle_in_their_tag() -> None:
    assert tag_stride([1, 9]) == 10
    assert tag_stride([3, 2495]) == 10_000
    assert tag_stride([10_000]) == 100_000
    angles, shifts = _poses(6, 4)
    tags = np.array([3, 4, 7, 10, 11, 12])
    copies, rows, copy_angles, copy_shifts = expand_poses(tags, angles, shifts,
                                                          SymmetryExpansion(4, (0.5, -0.5)))
    stride = 100
    np.testing.assert_array_equal(copies % stride, tags[rows])
    np.testing.assert_array_equal(copies // stride, np.tile(np.arange(4), 6))
    np.testing.assert_array_equal(copies % 2, tags[rows] % 2)
    first = copies // stride == 0
    np.testing.assert_array_equal(copy_angles[first], angles)
    np.testing.assert_array_equal(copy_shifts[first], shifts)
    np.testing.assert_allclose(copy_angles[:, :2], angles[rows, :2])
    assert stride_of_copies(np.random.default_rng(0).permutation(copies), 4) == stride
    with pytest.raises(ValueError, match="not 4 copies"):
        stride_of_copies(copies[1:], 4)
    with pytest.raises(ValueError, match="twice"):
        expand_poses([1, 1], angles[:2], shifts[:2], SymmetryExpansion(2))
    with pytest.raises(ValueError, match="2 or more"):
        SymmetryExpansion(1)
    with pytest.raises(ValueError, match="finite"):
        SymmetryExpansion(4, (float("nan"), 0.0))


def test_copies_that_went_over_to_another_turn_are_found() -> None:
    angles, shifts = _poses(5, 5)
    tags = np.arange(1, 6)
    expansion = SymmetryExpansion(4, (1.0, 0.0))
    copies, _, copy_angles, _ = expand_poses(tags, angles, shifts, expansion)
    found = copy_disagreement(copies, copy_angles, expansion, 10)
    assert sorted(found) == [1, 2, 3, 4, 5]
    assert max(float(np.max(values)) for values in found.values()) < 1e-4
    # Copy 2 of particle 3 takes copy 3's pose: 90 deg from its own turn.
    went = copy_angles.copy()
    went[copies == 3 + 2 * 10] = copy_angles[copies == 3 + 3 * 10]
    moved = copy_disagreement(copies, went, expansion, 10)
    np.testing.assert_allclose(moved[3], [0.0, 90.0, 0.0], atol=1e-4)
    # A particle missing a copy is left out.
    assert 4 not in copy_disagreement(copies[copies != 4 + 10], copy_angles[copies != 4 + 10],
                                      expansion, 10)


def test_searches_that_reach_another_turn_are_named() -> None:
    expansion = SymmetryExpansion(4)
    rounds = [SimpleNamespace(is_global=False, inplane_range_deg=27.0, inplane_sampling_deg=9.0),
              SimpleNamespace(is_global=True, inplane_range_deg=360.0, inplane_sampling_deg=9.0),
              SimpleNamespace(is_global=False, inplane_range_deg=72.0, inplane_sampling_deg=9.0)]
    problems = expansion.reach_problems(rounds)
    assert problems == ["round 2 searches every orientation",
                        "round 3 turns in plane by up to 45 deg, not below 45"]
    assert SymmetryExpansion(2).reach_problems(rounds[2:]) == []


def test_the_in_plane_reach_is_the_in_plane_range_not_the_cone() -> None:
    """A cone wider than the turn between copies is no problem when the in-plane range
    [mra] inplane_range_deg gives is narrow, and a narrow cone is one when it is wide."""

    narrow = Round(1, 20, 9.0, 72.0, 9.0, 2, 64, False, inplane_range=18.0)
    wide = Round(1, 20, 9.0, 18.0, 9.0, 2, 64, False, inplane_range=72.0)
    assert SymmetryExpansion(4).reach_problems([narrow]) == []
    assert SymmetryExpansion(4).reach_problems([wide]) == [
        "round 1 turns in plane by up to 45 deg, not below 45"]
