"""Symmetry expansion: each particle of a set n times, turned by k * 360 / n about the
reference's n-fold axis (docs/symmetry_expansion.md).

A pose is Dynamo's, as `backends.dynamo_search` keeps it: angles [tdrot, tilt, narot]
with the matrix M = euler_matrix(angles), a shift s in px, the centre c = N / 2. The
particle is the reference pulled at c + M (y - c - s); `_particle_terms` averages it
back at c + M^T (x - c) + s. A reference with an n-fold axis along its z through
c + a, a = (ox, oy, 0), equals itself turned by S_k = Rz(k * 360 / n) about that axis,
so the particle is also the reference at the pose

    M_k = S_k M,    s_k = s + M^T (I - S_k^T) a.

S_k M is euler_matrix([tdrot, tilt, narot + k * 360 / n]): Dynamo's narot is the turn
about the reference's own z (checked in tests/test_symmetry_expansion.py; tdrot + k *
360 / n turns the particle about the tomogram's z instead). With a = 0 the shifts stay
as they are. The axis offset is measured on the reference the way
scripts/rotational_symmetry.py reports it, "through centre + (ox, oy)", whose centre
is N // 2, Dynamo's N / 2 for the even boxes the port takes. A tilted axis is not
taken: rotational_symmetry.py reports its tilt, and a tilt of a degree or more means
the reference is not aligned to its axis yet.

The copies are not new data. An average of the copies at their starting poses is the
average of the particles at theirs, turned about the axis and averaged over the n
turns: the n-fold symmetrised map (`symmetrized`), the identity the tests check. They
become more than that only when a refinement moves them apart, or a classification
with a mask on one subunit sorts them.

Copy k of tag t is tag t + k * stride, stride the power of ten above every tag (10,000
for 2,495 particles), so copy 0 keeps its particle's tag, `tag % stride` names the
particle and `tag // stride` the copy. The stride is even, so every copy of a particle
keeps its parity: an odd/even split by tag keeps a particle's copies together.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from tomobear.backends.dynamo_search import euler_matrix, resample


def rz(degrees: float) -> np.ndarray:
    """The turn by `degrees` about z, counter-clockwise looking down z, in XYZ."""
    a = math.radians(degrees)
    return np.array([[math.cos(a), -math.sin(a), 0.0],
                     [math.sin(a), math.cos(a), 0.0],
                     [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class SymmetryExpansion:
    """An n-fold axis along the reference's z, through its centre + (ox, oy, 0) px."""

    order: int
    axis_offset: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if type(self.order) is not int or self.order < 2:
            raise ValueError(f"the order of a symmetry is a whole number of 2 or more, got "
                             f"{self.order!r}")
        offset = tuple(float(value) for value in self.axis_offset)
        if len(offset) != 2 or not all(math.isfinite(value) for value in offset):
            raise ValueError(f"the axis offset is two finite numbers of px, x and y, got "
                             f"{self.axis_offset!r}")
        object.__setattr__(self, "axis_offset", offset)

    @property
    def turns(self) -> list[float]:
        """Copy k's turn about the axis, degrees."""
        return [k * 360.0 / self.order for k in range(self.order)]

    @property
    def point(self) -> np.ndarray:
        """a: where the axis crosses z = c, from the centre, px (x, y, z)."""
        return np.array([*self.axis_offset, 0.0])

    def record(self) -> dict[str, Any]:
        return {"order": self.order, "axis_offset_px": list(self.axis_offset)}

    def describe(self) -> str:
        ox, oy = self.axis_offset
        where = ("through the box centre" if (ox, oy) == (0.0, 0.0)
                 else f"through the box centre + ({ox:+g}, {oy:+g}) px")
        return f"each particle {self.order} times, turned about the {self.order}-fold axis {where}"

    def reach_problems(self, rounds: Sequence[Any]) -> list[str]:
        """The rounds that could carry a copy onto its neighbour's turn: a global search,
        or a cone whose in-plane reach (half its range plus a step for the refinement)
        comes to half the turn between copies."""

        half_turn = 180.0 / self.order
        found = []
        for number, round_ in enumerate(rounds, 1):
            # The in-plane range and step are the cone's unless [mra] inplane_range_deg or
            # inplane_step_deg gave them (mra_setup.Round).
            reach = round_.inplane_range_deg / 2 + round_.inplane_sampling_deg
            if round_.is_global:
                found.append(f"round {number} searches every orientation")
            elif reach >= half_turn:
                found.append(f"round {number} turns in plane by up to {reach:g} deg, not "
                             f"below {half_turn:g}")
        return found


def tag_stride(tags: Sequence[int] | np.ndarray) -> int:
    """The power of ten above every tag."""
    tags = np.asarray(tags, dtype=int)
    if not len(tags) or tags.min() < 1:
        raise ValueError("tags are positive whole numbers, at least one")
    return 10 ** len(str(int(tags.max())))


def stride_of_copies(tags: Sequence[int] | np.ndarray, order: int) -> int:
    """The stride of an expanded set's tags: copy 0's tags are the smallest n-th."""
    tags = np.sort(np.asarray(tags, dtype=int))
    if not len(tags) or len(tags) % order:
        raise ValueError(f"{len(tags)} tags are not {order} copies of a set")
    stride = tag_stride(tags[: len(tags) // order])
    copies = tags // stride
    if np.bincount(copies, minlength=order).tolist() != [len(tags) // order] * order:
        raise ValueError(f"these tags are not {order} copies of a set at a stride of {stride}")
    return stride


def expand_poses(tags: Sequence[int] | np.ndarray, angles: np.ndarray, shifts: np.ndarray,
                 expansion: SymmetryExpansion) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                        np.ndarray]:
    """Every particle's n copies: their tags, the row of the particle each copies, and
    their angles and shifts (the module's header). Copies come in the order of the
    particles, copy 0 to n - 1 of each."""

    tags = np.asarray(tags, dtype=int)
    angles = np.asarray(angles, dtype=float).reshape(-1, 3)
    shifts = np.asarray(shifts, dtype=float).reshape(-1, 3)
    if not len(tags) == len(angles) == len(shifts):
        raise ValueError(f"{len(tags)} tags, {len(angles)} angles and {len(shifts)} shifts")
    if len(set(tags.tolist())) != len(tags):
        raise ValueError("a tag is given twice")
    stride = tag_stride(tags)
    a = expansion.point
    rows = np.repeat(np.arange(len(tags)), expansion.order)
    copy = np.tile(np.arange(expansion.order), len(tags))
    new_tags = tags[rows] + copy * stride
    new_angles = angles[rows].copy()
    new_shifts = shifts[rows].copy()
    turned = [np.eye(3) - rz(turn).T for turn in expansion.turns]
    for at, (row, k) in enumerate(zip(rows, copy, strict=True)):
        if k == 0:
            continue
        narot = angles[row, 2] + expansion.turns[k]
        new_angles[at, 2] = (narot + 180.0) % 360.0 - 180.0
        if a.any():
            new_shifts[at] = shifts[row] + euler_matrix(angles[row]).T @ turned[k] @ a
    return new_tags, rows, new_angles, new_shifts


def symmetrized(volume: np.ndarray, expansion: SymmetryExpansion) -> np.ndarray:
    """The map averaged over its n turns about the axis: what the copies of a set
    average to at their starting poses. Each voxel is averaged over the turns that
    reach it from inside the box (Dynamo's eight-corner support); trilinear, so exact
    for turns that map the grid onto itself and smoothing for the others."""

    volume = np.asarray(volume, dtype=float)
    total = np.zeros(volume.shape)
    count = np.zeros(volume.shape)
    a = expansion.point
    for turn in expansion.turns:
        # resample pulls at c + M (x - c) - shift; the turn about c + a pulls at
        # c + S (x - c) + (I - S) a.
        values, valid = resample(volume, [0.0, 0.0, turn], (rz(turn) - np.eye(3)) @ a,
                                 coordinates_in_double=True)
        total += values
        count += valid
    return np.divide(total, count, out=np.zeros_like(total), where=count > 0)


def copy_disagreement(tags: Sequence[int] | np.ndarray, angles: np.ndarray,
                      expansion: SymmetryExpansion, stride: int) -> dict[int, np.ndarray]:
    """For every particle with all its copies here: how far each copy's pose, turned
    back by its own turn (S_k^T M_k), lies from copy 0's, in degrees, copies 1 to n - 1.

    Copies that kept their own turns agree (near 0); a copy that went over to another
    copy's turn j lies at the angle between the two turns, |j - k| * 360 / n folded into
    0..180. Shifts are not compared: with an axis offset they differ by design."""

    tags = np.asarray(tags, dtype=int)
    angles = np.asarray(angles, dtype=float).reshape(-1, 3)
    groups: dict[int, dict[int, np.ndarray]] = {}
    for tag, row in zip(tags, angles, strict=True):
        groups.setdefault(int(tag) % stride, {})[int(tag) // stride] = row
    result = {}
    for particle, copies in sorted(groups.items()):
        if sorted(copies) != list(range(expansion.order)):
            continue
        back = [rz(turn).T @ euler_matrix(copies[k])
                for k, turn in enumerate(expansion.turns)]
        result[particle] = np.array([
            math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(back[k] @ back[0].T) - 1) / 2))))
            for k in range(1, expansion.order)])
    return result


__all__ = ["SymmetryExpansion", "copy_disagreement", "expand_poses", "rz", "stride_of_copies",
           "symmetrized", "tag_stride"]
