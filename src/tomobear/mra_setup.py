"""The MRA setup without Dynamo: a run's plan made from an export folder, or from the
particle stacks of a project's registry.

`plan_from_export` makes, from an export folder of scripts/export_dynamo.py
(particles/, initial.tbl), and `plan_from_registry` from the particle stacks that
export would copy (`particle_sources.registry_particles`, the same conversion and the
same tags in the same order), the plan scripts/dynamo_mra_setup.m made a Dynamo project
for and `dynamo_mra_project.plan_from_dynamo` read back from it: every channel's
seed, the soft mask, the starting table and every iteration's search, from the same
variables (SEEDS, SCHEDULE, ... of scripts/mra_port_run.sbatch). `run_mra_project`
runs it as it runs a Dynamo project's plan.

What it keeps of Dynamo's setup, and what not:

- The random draws are Dynamo's. MATLAB's `rand` after `rng(20261016)` is numpy's
  `RandomState(20261016)` draw for draw, and `randperm(n)` is the order that sorts n
  of them (measured in Dynamo 1.1.511's runtime on 2026-11-02, at n = 12 and 2,384,
  with the blob orientations drawn after it equal to 17 digits): a 'subset' seed
  averages the particles Dynamo's setup took, and a 'blob' seed turns them as it did.
  A 'noise' seed is new noise: MATLAB's `randn` is not numpy's, so it differs from a
  Dynamo-made project's, and is the same in every plan of the same particle count
  and box.
- The seeds are averaged as `dynamo_average` averages (`average_class`); the mask is
  `dynamo_sphere`'s (`soft_sphere`).
- The starting table keeps the export's digits. Dynamo wrote its project's tables
  rounded to 5 significant digits (`%.5g`), so the run of a Dynamo-made project
  started from angles rounded by up to 0.005 deg; a comparison with one rounds on
  its side (scripts/compare_mra_setup.py).
- Each round's search is the setup's arithmetic, its angles kept to 1e-6 deg: three
  4.9 deg steps are 14.7 deg, as Dynamo's card held them, not 14.700000000000001.

Symmetry is Dynamo's 'cN' and helical 'h[dphi,rise]' (`symmetry`; its 'dN' is refused,
`read_symmetry` says why). The setup's `axis_offset`, which moves the particles so that
an axis found off the box centre lands on the one Dynamo turns about, is the plan's too
since 2026-12-17 (`onto_axis`). Dynamo's GPU options are left out: the port does not
model them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from tomobear.backends.dynamo_search import (
    NO_SYMMETRY,
    SearchSettings,
    average_class,
    euler_matrix,
    helical_copies,
    read_symmetry,
    symmetry_name,
)
from tomobear.dynamo_mra_project import (
    MraPlan,
    _particle,
    _search_fields,
    dim_is_ported,
)
from tomobear.mra_runs import (
    HALVES,
    PARTICLES,
    PLAN,
    START,
    STEP_SPLIT,
    node_folder,
    run_path,
)
from tomobear.particle_sources import (
    RegistryParticles,
    SelectionInput,
    registry_particles,
)
from tomobear.particle_tables import read_particle_table
from tomobear.reports.dynamo_project import read_map, read_table
from tomobear.runs import completed
from tomobear.symmetry_expansion import SymmetryExpansion, symmetrized, tag_stride

SHIFT_LIMIT = 3.0
"""Pixels of the particles' box: how far a particle may move from its box centre, in
every round (Dynamo's area_search 3 with area_search_modus 1, dynamo_mra_setup.m's).
The integer peak is sought within that sphere; the subpixel step may leave it by
about half a pixel, as in Dynamo."""
SUBSET = 300
"""Particles averaged into each 'subset' or 'blob' seed."""
RNG_SEED = 20261016
"""The one seed of every plan's random order, orientations and noise."""
SEED_KINDS = ("subset", "blob", "noise")
ROUNDS = {"fixed": 1, "coarse_to_fine": 5}
"""Each schedule's rounds unless `rounds` is given (dynamo_mra_setup.m's). 'fixed'
searches one band, so it has one round; more of it is more iterations."""
ITERATIONS = {"fixed": 5, "coarse_to_fine": 1}
"""Each round's iterations unless `iterations` is given (dynamo_mra_setup.m's)."""
REFINE_LEVELS = 2
"""How many times an iteration refines its angular grid around the best angle so far,
halving the step, unless `refine_levels` is given: 2 is three passes over the angles,
all against the one reference of that iteration (Dynamo's `refine`; dynamo_mra_setup.m's
2). The reference changes only between iterations."""
HIGHPASS = 2.0
"""Every round's high-pass in Fourier pixels of the particles' box unless `highpass` is
given (Dynamo's `high` default, and dynamo_mra_setup.m's)."""
REFINE_FACTOR = 2.0
"""Each refinement level's range in steps of the level before unless `refine_factor` is
given (Dynamo's `refine_factor` default, and dynamo_mra_setup.m's). The step is halved
at every level whatever the factor (`dynamo_search.next_level`)."""
FIXED_LOWPASS_PX = 16
"""The 'fixed' schedule's low-pass in Fourier pixels unless `lowpass` is given."""
FIXED_STEP = 5.0
"""The 'fixed' schedule's angular step in deg unless `angular_steps` is given."""
SHIFT_CENTRES = {"box": 1, "previous": 2}
"""Where a round's shift sphere is centred, by Dynamo's `area_search_modus`: on the box
centre (1, dynamo_mra_setup.m's, `SHIFT_CENTRE`), or on the shift the particle had when
the search began, each refinement level then on the level before's (2). Dynamo's 0, 3
and 4 are not ported."""
SHIFT_CENTRE = "box"
LOWPASS_STEPS = ("angstrom", "fourier")
TAG, SHIFTS, ANGLES, FTYPE, TILTS, PIXEL = 0, slice(3, 6), slice(6, 9), 12, slice(13, 15), 35
"""The export table's columns the setup reads (Dynamo's 1, 4-6, 7-9, 13, 14-15, 36)."""


@dataclass(frozen=True)
class ExportParticles:
    """What the setup reads from an export folder, by name rather than by column."""

    folder: Path
    """The particle files, particle_NNNNN.mrc or .em."""
    table: np.ndarray
    """initial.tbl's rows in the file's order, which the random draws follow."""
    box: int
    pixel_size: float
    """A per voxel: the table's column 36, as the setup read it from the first row."""

    @property
    def tags(self) -> np.ndarray:
        return self.table[:, TAG].astype(int)

    @property
    def angles(self) -> np.ndarray:
        return self.table[:, ANGLES]

    @property
    def shifts(self) -> np.ndarray:
        return self.table[:, SHIFTS]

    @property
    def tilt_ranges(self) -> list[tuple[float, float]]:
        return [(float(low), float(high)) for low, high in self.table[:, TILTS]]

    def load(self, tag: int) -> np.ndarray:
        return _particle(self.folder, int(tag))

    def __str__(self) -> str:
        return str(self.folder)


Particles = ExportParticles | RegistryParticles
"""What the setup reads: a table of Dynamo rows by tag, the box, the pixel size, and
each particle's voxels."""


def read_export(export: Path, data_folder: str = "particles") -> ExportParticles:
    """The export's particles and starting table, as the setup reads them."""

    export = Path(export).resolve()
    table_path = export / "initial.tbl"
    if not table_path.exists():
        raise ValueError(f"{export}: no initial.tbl; give an export folder of "
                         "scripts/export_dynamo.py")
    table = read_table(table_path)
    files = sorted((export / data_folder).glob("particle_*"))
    if not files:
        raise ValueError(f"{export}: no {data_folder}/particle_*")
    shape = read_map(files[0]).shape
    if len(set(shape)) != 1:
        raise ValueError(f"{files[0]}: not a cubic box, {shape}")
    if table.shape[1] <= PIXEL or not table[0, PIXEL] > 0:
        raise ValueError(f"{table_path}: column 36 holds no pixel size")
    if np.any(table[:, FTYPE] != 1):
        raise ValueError(f"{table_path}: only single-axis wedges (ftype 1) are modelled")
    if len(np.unique(table[:, TAG])) != len(table):
        raise ValueError(f"{table_path}: a tag is there twice")
    return ExportParticles(export / data_folder, table, shape[0], float(table[0, PIXEL]))


def soft_sphere(radius: float, box: int, edge: float) -> np.ndarray:
    """`dynamo_sphere(radius, box, (box + 1) / 2 * [1 1 1], edge)` as a (z, y, x) float32 map.

    As `volume_noncubic::fillSphere` computes it (Dynamo 1.1.591's C++ source): with
    each coordinate's distance from the box's centre, (box - 1) / 2 zero-based, over
    the radius, 1 where their squares sum to at most 1; past that, with the root d of
    that sum, exp(-((d - 1) / (edge / radius))^2), set to 0 where it is not above
    0.13; without an edge, 1 and 0 only.
    """

    if not radius > 0 or edge < 0:
        raise ValueError(f"a sphere needs a positive radius and no negative edge, got "
                         f"{radius} and {edge}")
    scaled = (np.arange(box, dtype=float) - (box - 1) / 2) / radius
    # Summed in Dynamo's order, x + y + z, so the last bits are its own.
    inside = scaled[None, None, :] ** 2 + scaled[None, :, None] ** 2 + scaled[:, None, None] ** 2
    sphere = (inside <= 1).astype(float)
    if edge > 0:
        outside = inside > 1
        weighted = (np.sqrt(inside[outside]) - 1) / (edge / radius)
        values = np.exp(-(weighted * weighted))
        sphere[outside] = np.where(values > 0.13, values, 0.0)
    return sphere.astype(np.float32)


def seed_draws(count: int, box: int, channels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The setup's random draws, in the order dynamo_mra_setup.m drew them after
    `rng(20261016)`: the particles' order (`randperm(count)`, zero-based here), every
    particle's random orientation (tdrot, tilt, narot) and max(channels, 3) noise maps.

    MATLAB's `rand` is `RandomState.random_sample` for the same seed, and `randperm(n)`
    is the order that sorts n of its draws, so the order and the orientations are
    Dynamo's own. MATLAB's `randn` is not numpy's: the noise is the setup's own.
    """

    state = np.random.RandomState(RNG_SEED)
    order = np.argsort(state.random_sample(count), kind="stable")
    orientations = np.column_stack([
        360 * state.random_sample(count),
        np.degrees(np.arccos(2 * state.random_sample(count) - 1)),
        360 * state.random_sample(count),
    ])
    noise = state.standard_normal((max(channels, 3), box, box, box))
    return order, orientations, noise


@dataclass(frozen=True)
class Round:
    """One round of the search, as the setup gave it to Dynamo."""

    iterations: int
    low: int
    """The low-pass, in Fourier pixels of the box."""
    step: float
    """The round's angular step in deg: atan(resolution / diameter) to 0.1 deg, or the
    step `angular_steps` gave it."""
    cone_range: float
    """The cone's and the in-plane range's full opening in deg; 360 in a global round."""
    sampling: float
    refine: int
    dim: int
    """The box the round searches at."""
    is_global: bool
    antialias: bool = False
    """Not Dynamo's: maps low-passed to the Nyquist of `dim` before they are shrunk."""
    inplane_range: float | None = None
    """The in-plane range's full opening in deg when `inplane_range` gave it; None: the
    cone's, `cone_range`, as every round had it before 2026-12-15."""
    inplane_sampling: float | None = None
    """The in-plane step in deg when `inplane_step` gave it; None: the cone's,
    `sampling`."""
    high: float = HIGHPASS
    """The high-pass, in Fourier pixels of the box."""
    refine_factor: float = REFINE_FACTOR

    @property
    def inplane_range_deg(self) -> float:
        return self.cone_range if self.inplane_range is None else self.inplane_range

    @property
    def inplane_sampling_deg(self) -> float:
        return self.sampling if self.inplane_sampling is None else self.inplane_sampling

    def settings(self, box: int, shift_limit: float = SHIFT_LIMIT,
                 shift_centre: str = SHIFT_CENTRE) -> SearchSettings:
        return SearchSettings(
            cone_aperture=self.cone_range, cone_sampling=self.sampling,
            inplane_range=self.inplane_range_deg, inplane_sampling=self.inplane_sampling_deg,
            refine=self.refine, refine_factor=float(self.refine_factor),
            high=float(self.high), low=float(self.low), shift_limit=float(shift_limit),
            area_search_modus=SHIFT_CENTRES[shift_centre],
            dim=0 if self.dim == box else self.dim, antialias=self.antialias,
        )

    def record(self) -> dict[str, Any]:
        """The round in setup.derived.rounds. What the keys of 2026-12-15 change is
        named only when it is not the rule's, so a plan asked for as before records its
        rounds as before."""

        made: dict[str, Any] = {
            "iterations": self.iterations, "low_px": self.low, "step_deg": self.step,
            "cone_range_deg": self.cone_range, "sampling_deg": self.sampling,
            "refine": self.refine, "dim_px": self.dim, "global": self.is_global,
        }
        if self.inplane_range is not None:
            made["inplane_range_deg"] = self.inplane_range
        if self.inplane_sampling is not None:
            made["inplane_sampling_deg"] = self.inplane_sampling
        if self.high != HIGHPASS:
            made["high_px"] = self.high
        if self.refine_factor != REFINE_FACTOR:
            made["refine_factor"] = self.refine_factor
        return made

    def describe(self, number: int, box: int, pixel_size: float) -> str:
        """The round as dynamo_mra_setup.m printed it, and what the keys of 2026-12-15
        change in it when they do."""

        finest = f"{self.sampling / 2 ** self.refine:.1f}"
        if self.is_global:
            search = (f"every orientation, 360 deg in {self.sampling:.1f} deg steps refined "
                      f"{self.refine} times by 2 to {finest} deg, "
                      f"particles at {self.dim} px of {box}")
            if self.antialias:
                search += " (low-passed to its Nyquist first)"
        else:
            # Cone rounds refine as global ones do; until 2026-11-22 this line left it
            # out, and a cone round read as coarser than the global round before it.
            which = "cone and in-plane" if self.inplane_range is None else "cone"
            search = (f"{which} {self.cone_range:.1f} deg in {self.step:.1f} deg "
                      f"steps refined {self.refine} times by 2 to {finest} deg")
            if self.cone_range == 0:
                search = ("no angular search: each particle keeps its orientation"
                          if self.inplane_range_deg == 0 else
                          "no cone: each particle keeps its axis")
            if self.dim != box:
                search += f", particles at {self.dim} px of {box}"
                if self.antialias:
                    search += " (low-passed to its Nyquist first)"
        if self.inplane_range_deg == 0:
            if self.is_global or self.cone_range != 0:
                search += "; no in-plane turn"
        elif self.inplane_range is not None or self.inplane_sampling is not None:
            search += (f"; in-plane {self.inplane_range_deg:.1f} deg in "
                       f"{self.inplane_sampling_deg:.1f} deg steps refined to "
                       f"{self.inplane_sampling_deg / 2 ** self.refine:.1f} deg")
        if self.refine_factor != REFINE_FACTOR:
            search += (f"; each level searches {self.refine_factor:g} steps of the level "
                       "before")
        band = f"low-pass {self.low} px ({box * pixel_size / self.low:.1f} A)"
        if self.high != HIGHPASS:
            band = f"high-pass {self.high:g} px, " + band
        return f"round {number}: {self.iterations} iteration(s), {band}, {search}"


def _matlab_round(value: float) -> int:
    """MATLAB's round: halves away from zero, where Python's go to the even neighbour."""

    whole = math.floor(abs(value))
    return int(math.copysign(whole + (abs(value) - whole >= 0.5), value))


def _linspace(first: float, last: float, count: int) -> list[float]:
    """MATLAB's linspace: first + (k * (last - first)) / (count - 1), the ends as given."""

    values = [first + k * (last - first) / (count - 1) for k in range(count)]
    values[0], values[-1] = first, last
    return values


def _whole(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _per_round(name: str, value: int | Sequence[int] | None, default: int, count: int,
               low: int, high: int | None = None) -> list[int]:
    """`value` for each of `count` rounds: one number for all, or one per round."""

    if value is None:
        return [default] * count
    given: list[Any] = ([value] if _whole(value) else list(value)
                        if isinstance(value, (list, tuple)) else [])
    if not given or not all(_whole(one) for one in given):
        raise ValueError(f"{name} must be a whole number, or a list of them with one per "
                         f"round; got {value!r}")
    values = [int(one) for one in given]
    if len(values) == 1:
        values = values * count
    if len(values) != count:
        raise ValueError(f"{name} is one number or one per round ({count} rounds); got "
                         f"{len(values)}: {values}")
    if any(one < low or (high is not None and one > high) for one in values):
        allowed = f"from {low} to {high}" if high is not None else f"at least {low}"
        raise ValueError(f"{name} must be {allowed}; got {values}")
    return values


def _angular_steps(value: Sequence[float] | None, count: int, schedule: str,
                   global_step: float | None) -> list[float] | None:
    """`angular_steps` for each of `count` rounds, or None to take each round's own step:
    atan(resolution / diameter), or the 'fixed' schedule's 5 deg."""

    if value is None:
        return None
    if global_step is not None:
        raise ValueError("angular_steps sets the global rounds' step too; leave out "
                         "global_step")
    steps = _each_round("angular_steps", value, count, "deg", float)
    assert steps is not None
    if not all(0 < one <= 180 for one in steps):
        raise ValueError(f"angular_steps must be above 0 and at most 180 deg; got {steps}")
    return steps


def _each_round(name: str, value: Any, count: int, unit: str = "",
                kind: Callable[[Any], Any] = float) -> list[Any] | None:
    """`value` for each of `count` rounds: one value for every round, or a list with one
    per round; None when not given."""

    if value is None:
        return None
    given = list(value) if isinstance(value, (list, tuple)) else [value]
    try:
        values = [kind(one) for one in given]
    except (TypeError, ValueError):
        values = []
    if not values or any(isinstance(one, bool) for one in given):
        raise ValueError(f"{name} takes {unit + ', ' if unit else ''}one for every round or "
                         f"one per round; got {value!r}")
    if len(values) == 1:
        values = values * count
    if len(values) != count:
        raise ValueError(f"{name} is one value or one per round ({count} rounds); got "
                         f"{len(values)}: {values}")
    return values


def _whole_px(value: Any) -> int:
    """A whole number of px, refused (ValueError) when it has a fraction."""
    if float(value) != int(value):
        raise ValueError(f"{value!r} is not whole")
    return int(value)


def _shift_centres(value: str | Sequence[str] | None, count: int) -> list[str]:
    """Each round's shift centre (`SHIFT_CENTRES`), 'box' where not given."""

    centres = _each_round("shift_centre", value, count, "'box' or 'previous'", str)
    if centres is None:
        return [SHIFT_CENTRE] * count
    wrong = [one for one in centres if one not in SHIFT_CENTRES]
    if wrong:
        raise ValueError(f"shift_centre is 'box' (the box centre) or 'previous' (the shift "
                         f"the search starts from), one or one per round; got {wrong}")
    return centres


def _symmetries(value: str | Sequence[str] | None, count: int) -> list[str]:
    """Each round's symmetry as `symmetry_name` writes it, 'c1' where not given."""

    given = _each_round("symmetry", value, count, "'cN', like 'c4', or 'h[dphi,rise]'", str)
    if given is None:
        return [NO_SYMMETRY] * count
    try:
        return [symmetry_name(one) for one in given]
    except ValueError as error:
        raise ValueError(f"symmetry, one or one per round: {error}") from None


def _axis_offset(value: Sequence[float] | None) -> tuple[float, float, float] | None:
    """dynamo_mra_setup.m's axis_offset: [dx dy] or [dx dy dz] px, z 0 when left out;
    None when not given or 0 everywhere, as the setup then moves nothing."""

    if value is None:
        return None
    try:
        numbers = [float(one) for one in value]
    except (TypeError, ValueError):
        raise ValueError(f"axis_offset is [dx, dy] or [dx, dy, dz] in px, got {value!r}") from None
    if len(numbers) not in (2, 3) or not all(math.isfinite(one) for one in numbers):
        raise ValueError(f"axis_offset is [dx, dy] or [dx, dy, dz] in px, as "
                         f"scripts/rotational_symmetry.py prints it, got {value!r}")
    offset = (numbers + [0.0])[:3]
    return None if not any(offset) else (offset[0], offset[1], offset[2])


def onto_axis(angles: np.ndarray, shifts: np.ndarray, axis_offset: Sequence[float]) -> np.ndarray:
    """Each particle's shift once its reference's point at the centre + `axis_offset` px
    is brought to the centre, as dynamo_mra_setup.m moves it (`axis_offset`): the shift
    plus the offset turned into the particle's frame, s + M^T o, M = `euler_matrix` of its
    angles (Dynamo's dynamo_euler2matrix). Averaged at the new shifts, the particles give
    the map they gave moved by -o: an axis found at the centre + o lands on the one
    Dynamo's symmetry operators turn about, the z axis through voxel N / 2."""

    angles = np.asarray(angles, dtype=float).reshape(-1, 3)
    offset = np.asarray(axis_offset, dtype=float)
    turned = np.array([euler_matrix(one).T @ offset for one in angles]).reshape(-1, 3)
    return np.asarray(np.asarray(shifts, dtype=float).reshape(-1, 3) + turned, dtype=float)


def _shift_limits(value: float | Sequence[float], count: int, box: int) -> list[float]:
    """Each round's shift limit in px, every one above 0 and below half the box."""

    limits = _each_round("shift_limit", value, count, "px")
    assert limits is not None
    wrong = [one for one in limits if not 0 < one < box / 2]
    if wrong:
        raise ValueError(f"shift_limit must be above 0 and below half the {box} px box, got "
                         + " ".join(f"{one:g}" for one in wrong))
    return limits


def schedule_shape(
    schedule: str,
    rounds: int | None = None,
    iterations: int | Sequence[int] | None = None,
    refine_levels: int | Sequence[int] | None = None,
) -> tuple[int, list[int], list[int]]:
    """How many rounds the schedule has, each round's iterations and each round's
    refinement levels: the schedule's own (`ROUNDS`, `ITERATIONS`, `REFINE_LEVELS`)
    where not given. A number given for `iterations` or `refine_levels` holds for every
    round; a list has one per round. Refused: 'fixed' in more than one round (its one
    band searched again is more iterations), 'coarse_to_fine' in fewer than two (it
    steps from the first low-pass to the last)."""

    if schedule not in ROUNDS:
        raise ValueError(f"schedule must be 'fixed' or 'coarse_to_fine', got {schedule!r}")
    if rounds is None:
        count = ROUNDS[schedule]
    elif not _whole(rounds) or rounds < 1:
        raise ValueError(f"rounds must be a whole number above 0, got {rounds!r}")
    else:
        count = int(rounds)
    if schedule == "fixed" and count != 1:
        raise ValueError(f"the 'fixed' schedule searches one band in one round, not {count}; "
                         "give it more iterations instead")
    if schedule == "coarse_to_fine" and count < 2:
        raise ValueError("the 'coarse_to_fine' schedule steps from the first low-pass to the "
                         f"last, so it needs at least 2 rounds, not {count}")
    per_round = _per_round("iterations", iterations, ITERATIONS[schedule], count, 1)
    # No upper limit, as in Dynamo; before 2026-12-15 the kernel took at most 4.
    levels = _per_round("refine_levels", refine_levels, REFINE_LEVELS, count, 0)
    return count, per_round, levels


def search_rounds(
    box: int,
    pixel_size: float,
    *,
    schedule: str = "fixed",
    first_lowpass: float = 40.0,
    last_lowpass: float = 22.0,
    diameter: float = 290.0,
    lowpass_steps: str = "angstrom",
    global_rounds: int = 0,
    global_step: float | None = None,
    global_full_box: bool = False,
    cone_steps: Sequence[float] = (3,),
    antialias: bool = False,
    rounds: int | None = None,
    iterations: int | Sequence[int] | None = None,
    refine_levels: int | Sequence[int] | None = None,
    angular_steps: Sequence[float] | None = None,
    lowpass: float | Sequence[float] | None = None,
    highpass: float | Sequence[float] | None = None,
    inplane_range: float | Sequence[float] | None = None,
    inplane_step: float | Sequence[float] | None = None,
    refine_factor: float | Sequence[float] | None = None,
    search_box: int | Sequence[int] | None = None,
) -> list[Round]:
    """Every round's search, as dynamo_mra_setup.m set it up (see its header).

    'fixed' is one round of 5 iterations, band 2..16 Fourier px, 5 deg steps;
    'coarse_to_fine' 5 rounds of one iteration from `first_lowpass` to `last_lowpass`
    (A), in equal steps of resolution or of frequency (`lowpass_steps`), each round's
    angular step atan(resolution / diameter). The first `global_rounds` search every
    orientation, downsampled to dim 2 * (low-pass + 2) unless `global_full_box`, in
    their own step or refined down to it from `global_step`. With `antialias` (not
    Dynamo's) a round that searches at a smaller dim low-passes every map to that dim's
    Nyquist before shrinking it, and may then search at a dim that divides the box.

    `rounds`, `iterations` and `refine_levels` (not dynamo_mra_setup.m's, which fixed
    them; `schedule_shape`) change the schedule's: 'coarse_to_fine' steps from the first
    low-pass to the last in `rounds` rounds instead of 5; each round runs its
    `iterations`; each iteration refines its angular grid `refine_levels` times, a
    global round from `global_step` at least as often as it takes to reach its step.

    `angular_steps` (deg, one for every round or one per round; not dynamo_mra_setup.m's)
    replaces each round's atan step, or the 'fixed' schedule's 5 deg: a global round
    searches every orientation on it and a cone is `cone_steps` of it wide, and each
    refines `refine_levels` times, no more. It replaces `global_step` too, so the two
    are refused together.

    The rest is what Dynamo sets in every round and dynamo_mra_setup.m fixed (2026-12-15),
    each one value for every round or one per round, the rule's where not given:
    `lowpass` (A) replaces the low-passes the schedule steps through ('fixed''s 16
    Fourier px too), in any order, each round's atan step then taken from its own;
    `highpass` (Fourier px of the particles' box, Dynamo's `high`, 2); `inplane_range`
    and `inplane_step` (deg, Dynamo's `inplane_range` and `inplane_sampling`), the cone's
    unless given, in a global round too; `refine_factor` (Dynamo's, 2: each level searches
    this many of the level before's steps, the step halved whatever it is); `search_box`
    (px, Dynamo's `dim`), the box each round searches at, where the rule shrinks global
    rounds only, refused with `global_full_box`. `cone_steps` may be 0: no search of the
    axis, which then stays 0 at every level, as in Dynamo.
    """

    count, per_round, levels = schedule_shape(schedule, rounds, iterations, refine_levels)
    given_steps = _angular_steps(angular_steps, count, schedule, global_step)
    size = box * pixel_size
    given_lows = _each_round("lowpass", lowpass, count, "A")
    if given_lows is not None and not all(one > 0 for one in given_lows):
        raise ValueError(f"lowpass must be above 0 A; got {given_lows}")
    if schedule == "fixed":
        lows, steps = [FIXED_LOWPASS_PX], [FIXED_STEP]
        if given_lows is not None:
            lows = [_matlab_round(size / value) for value in given_lows]
    else:
        if given_lows is not None:
            lows = [_matlab_round(size / value) for value in given_lows]
        elif lowpass_steps == "angstrom":
            lows = [_matlab_round(size / value)
                    for value in _linspace(first_lowpass, last_lowpass, count)]
        else:
            lows = [_matlab_round(value)
                    for value in _linspace(size / first_lowpass, size / last_lowpass, count)]
        steps = [_matlab_round(10 * math.degrees(math.atan(size / low / diameter))) / 10
                 if low > 0 else 180.0 for low in lows]
    if given_steps is not None:
        steps = given_steps
    if len(cone_steps) not in (1, count):
        raise ValueError(f"cone_steps must be one number of steps or one per round ({count} "
                         f"rounds), got {list(cone_steps)}")
    if not 0 <= global_rounds <= count:
        raise ValueError(f"global_rounds must be from 0 to the schedule's {count} rounds, got "
                         f"{global_rounds}")
    highs = _each_round("highpass", highpass, count, "Fourier px") or [HIGHPASS] * count
    ranges = _each_round("inplane_range", inplane_range, count, "deg")
    if ranges is not None and not all(0 <= one <= 360 for one in ranges):
        raise ValueError(f"inplane_range must be from 0 to 360 deg; got {ranges}")
    inplane_steps = _each_round("inplane_step", inplane_step, count, "deg")
    if inplane_steps is not None and not all(0 < one <= 180 for one in inplane_steps):
        raise ValueError(f"inplane_step must be above 0 and at most 180 deg; got "
                         f"{inplane_steps}")
    factors = (_each_round("refine_factor", refine_factor, count)
               or [REFINE_FACTOR] * count)
    if not all(one > 0 for one in factors):
        raise ValueError(f"refine_factor must be above 0; got {factors}")
    boxes = _each_round("search_box", search_box, count, "whole px", _whole_px)
    if boxes is not None and global_full_box:
        raise ValueError("search_box sets the box of every round, the global ones too; "
                         "leave out global_full_box")
    widths = list(cone_steps) * count if len(cone_steps) == 1 else list(cone_steps)
    made = []
    for index in range(count):
        is_global = index < global_rounds
        cone_range, sampling, refine, dim = (widths[index] * steps[index], steps[index],
                                             levels[index], box)
        if is_global:
            cone_range = 360.0
            dim = box if global_full_box else min(box, 2 * (lows[index] + 2))
            if global_step is not None:
                sampling = global_step
                refine = max(levels[index], math.ceil(math.log2(global_step / steps[index])))
        if boxes is not None:
            dim = boxes[index]
            if not (dim % 2 == 0 and 4 <= dim <= box):
                raise ValueError(f"round {index + 1}'s search_box, {dim} px, must be even, "
                                 f"at least 4 and at most the particles' {box} px box")
        high = highs[index]
        if not 0 < high < lows[index] <= box / 2:
            raise ValueError(f"round {index + 1}'s low-pass, {lows[index]} Fourier px, is not "
                             f"between the high-pass ({high:g} px) and the {box} px box's "
                             f"Nyquist ({box / 2:g} px)")
        shrunk = antialias and dim < box
        if not dim_is_ported(dim, box) and not (shrunk and dim % 2 == 0 and dim >= 4):
            raise ValueError(f"round {index + 1} would search at dim {dim} of the {box} px box, "
                             "which divides it: Dynamo bins then, and the port does not "
                             "(it does with antialias)")
        made.append(Round(
            per_round[index], lows[index], steps[index], round(cone_range, 6),
            round(sampling, 6), refine, dim, is_global, shrunk,
            inplane_range=None if ranges is None else round(ranges[index], 6),
            inplane_sampling=None if inplane_steps is None else round(inplane_steps[index], 6),
            high=float(high), refine_factor=float(factors[index]),
        ))
    return made


def _seed_note(channel: int, kind: str, members: int, reference_file: Path | None) -> str:
    """A line of seed_kinds.txt, as the report reads it."""

    return f"{channel} {kind} {reference_file if kind == 'map' else members}"


def plan_from_export(
    export: Path,
    seeds: Sequence[str],
    *,
    data_folder: str = "particles",
    **options: Any,
) -> MraPlan:
    """The plan dynamo_mra_setup.m made a project for, made from `export` without Dynamo;
    the options as `make_plan` takes them."""

    export = Path(export).resolve()
    return make_plan(lambda: read_export(export, data_folder), seeds, source=export,
                     made_by="tomobear.mra_setup.plan_from_export",
                     origin={"data_folder": data_folder}, files={"export": str(export)},
                     **options)


def plan_from_registry(
    project: Path,
    label: str | None,
    series: Sequence[str],
    seeds: Sequence[str],
    *,
    decoy_label: str | None = None,
    log: Callable[[str], None] = print,
    **options: Any,
) -> MraPlan:
    """The same plan made from the particle stacks of `series` (in that order) with
    label `label` in `project`'s registry, the decoys of `decoy_label` after them: the
    particles an export of the same arguments would copy, read where they are. The
    project, the label, the series and the decoys' label are the plan's variables."""

    project = Path(project).resolve()
    series = list(series)
    return make_plan(
        lambda: registry_particles(project, label, series, decoy_label, log=log), seeds,
        source=project, made_by="tomobear.mra_setup.plan_from_registry",
        origin={"particles": {"label": label, "series": series, "decoy_label": decoy_label}},
        files={"project": str(project)}, log=log, **options,
    )


def plan_from_split(
    split: Path,
    half: int,
    *,
    log: Callable[[str], None] = print,
    **options: Any,
) -> MraPlan:
    """A consensus half's plan (docs/halves_from_runs.md): the particles of half `half`
    of `split`, a split scripts/consensus_halves.py wrote of two runs of a registry, read
    from that registry as the runs read them, each at the split's starting pose, and
    refined from the split's start in one channel. The seeds and the reference are the
    split's; the other options as `make_plan` takes them."""

    split = Path(split).resolve()
    record = completed(split)
    if record is None or record.step != STEP_SPLIT:
        raise ValueError(f"{split}: not a split of scripts/consensus_halves.py (no run.json "
                         f"of step {STEP_SPLIT} that succeeded)")
    if half not in (1, 2):
        raise ValueError(f"half must be 1 or 2, got {half}")
    given = sorted(name for name in ("seeds", "reference_file") if name in options)
    if given:
        raise ValueError(f"a half's seed is its split's {START}; leave out {', '.join(given)}")
    columns, _ = read_particle_table(split / HALVES)
    rows = np.flatnonzero(columns["half"] == half)
    if not len(rows):
        raise ValueError(f"{split}: half {half} holds no particle")
    tags = columns["particle_id"][rows].astype(int)
    angles = np.column_stack([columns[name] for name in ("tdrot_deg", "tilt_deg",
                                                         "narot_deg")])[rows]
    shifts = np.column_stack([columns[name] for name in ("shift_x_px", "shift_y_px",
                                                         "shift_z_px")])[rows]
    # The project is the one the split's first run read, as that run's plan names it.
    poses = [item for item in record.inputs if item.slot == "poses"]
    node = completed(Path(poses[0].path)) if len(poses) == 1 else None
    if node is None or node.fingerprint != poses[0].fingerprint:
        raise ValueError(f"{split}: the run it was split from is not there as it was "
                         f"({poses[0].path if poses else 'no poses input'})")
    named = json.loads((Path(poses[0].path).parent / PLAN).read_text())["particles"]
    particles = record.content_params["particles"]
    if {key: value for key, value in named.items() if key != "project"} != particles:
        raise ValueError(f"{split}: its run's plan names other particles than the split")
    project = Path(named["project"])
    chosen = SelectionInput(name=f"half {half}", run=split, fingerprint=record.fingerprint)

    def read() -> Particles:
        return registry_particles(project, particles["label"], particles["series"],
                                  particles["decoy_label"], log=log).selected(
            tags, angles, shifts, chosen)

    return make_plan(
        read, ["map"], source=project.resolve(),
        made_by="tomobear.mra_setup.plan_from_split",
        origin={"particles": {"label": particles["label"], "series": particles["series"],
                              "decoy_label": particles["decoy_label"]}},
        files={"project": str(project.resolve())}, reference_file=split / START, log=log,
        **options,
    )


START_POSES = ("run", "picked")


@dataclass(frozen=True)
class ClassSelection:
    """The particles an iteration of an earlier run put in some of its classes, each at
    the pose that iteration gave it in its class ('run') or to be taken at its pick
    ('picked'); read from the run's files alone, no particle's voxels."""

    run: Path
    iteration: int
    classes: tuple[int, ...]
    start_poses: str
    tags: np.ndarray
    angles: np.ndarray
    shifts: np.ndarray
    particles: dict[str, Any]
    """The run's plan's particles: project, label, series, decoy_label."""
    stacks: frozenset[tuple[str, str]]
    """The (slot, fingerprint) of every particle stack the run's setup read."""
    input: SelectionInput
    sizes: dict[int, int]
    """Every class of that iteration and its particles, the chosen ones and the others."""

    @property
    def name(self) -> str:
        return " + ".join(f"class {channel}" for channel in self.classes)


def class_selection(run: Path, classes: Sequence[int], *, iteration: int | None = None,
                    start_poses: str = "run") -> ClassSelection:
    """`classes` of iteration `iteration` of `run`, a run of the run-record layout on a
    project's registry; its last iteration unless given (the last planned, or the last
    it computed when early stop ended its last round), which must have finished either
    way (docs/mra_in_lanes.md, "Again on a class")."""

    run = Path(run).resolve()
    if start_poses not in START_POSES:
        raise ValueError(f"start_poses must be 'run' or 'picked', got {start_poses!r}")
    classes = tuple(int(channel) for channel in classes)
    if not classes or len(set(classes)) != len(classes):
        raise ValueError(f"name each class once, at least one; got {list(classes)}")
    if not (run / PLAN).is_file():
        raise ValueError(f"{run}: no such run (no {PLAN})")
    plan = json.loads((run / PLAN).read_text())
    particles = plan.get("particles")
    if not isinstance(particles, dict):
        raise ValueError(f"{run}: its particles are an export folder, not a project's "
                         "registry; a run on its classes needs a run from the registry")
    if ((plan.get("setup") or {}).get("variables") or {}).get("symmetry_expansion"):
        raise ValueError(f"{run}: its particles are the copies of a symmetry expansion, whose "
                         "tags the registry does not hold; a run on its classes is not built "
                         "for them (docs/symmetry_expansion.md)")
    path = run_path(run)
    planned = path.planned
    number = int(iteration) if iteration is not None else (
        path.last if path.finished and path.last is not None else planned)
    if not 1 <= number <= planned:
        raise ValueError(f"{run}: iteration {number} is not one of its {planned}")
    if number in path.left_out:
        (stop,) = [stop for stop in path.stops if number in stop.left_out]
        raise ValueError(f"{run}: early stop left out iteration {number} ({stop.describe()}); "
                         "name one it computed")
    record = completed(node_folder(run, number))
    if record is None or number not in path.done:
        raise ValueError(f"{run}: iteration {number} has not finished ({len(path.done)} of "
                         f"its {path.computing} have); wait for it, or name a finished one")
    setup = completed(node_folder(run, 0))
    if setup is None:
        raise ValueError(f"{run}: its setup has no record")
    columns, _ = read_particle_table(node_folder(run, number) / PARTICLES)
    assigned = columns["assigned"].astype(bool)
    channels = columns["channel"].astype(int)
    sizes = {int(channel): int(np.sum(assigned & (channels == channel)))
             for channel in sorted(set(channels.tolist()))}
    absent = [channel for channel in classes if not sizes.get(channel)]
    if absent:
        held = ", ".join(f"class {channel} ({count:,})" for channel, count in sizes.items()
                         if count)
        raise ValueError(f"{run}: iteration {number} has no particle in class "
                         f"{', '.join(map(str, absent))}; its classes: {held or 'none'}")
    rows = np.flatnonzero(assigned & np.isin(channels, classes))
    order = rows[np.argsort(columns["particle_id"][rows], kind="stable")]
    angles = np.column_stack([columns[name] for name in ("tdrot_deg", "tilt_deg",
                                                         "narot_deg")])[order]
    shifts = np.column_stack([columns[name] for name in ("shift_x_px", "shift_y_px",
                                                         "shift_z_px")])[order]
    name = " + ".join(f"class {channel}" for channel in classes)
    return ClassSelection(
        run=run, iteration=number, classes=classes, start_poses=start_poses,
        tags=columns["particle_id"][order].astype(int), angles=angles, shifts=shifts,
        particles=particles,
        stacks=frozenset((item.slot, item.fingerprint) for item in setup.inputs
                         if item.slot.startswith("particle_stack ")),
        input=SelectionInput(name=name, run=node_folder(run, number),
                             fingerprint=record.fingerprint),
        sizes=sizes,
    )


def selected_particles(chosen: ClassSelection, log: Callable[[str], None] = print
                       ) -> RegistryParticles:
    """The registry's particles of `chosen`, at the poses it starts them from; refused
    when the stacks are no longer the ones its run read."""

    named = chosen.particles
    source = registry_particles(Path(named["project"]), named["label"], named["series"],
                                named["decoy_label"], log=log)
    if not {(item.slot, item.fingerprint) for item in source.inputs()
            if item.slot.startswith("particle_stack ")} <= chosen.stacks:
        raise ValueError(f"{chosen.run}: its particles have been extracted again since it read "
                         "them, so its classes no longer name these particles")
    angles, shifts = chosen.angles, chosen.shifts
    if chosen.start_poses == "picked":
        rows = {int(tag): row for row, tag in enumerate(source.tags)}
        index = [rows[int(tag)] for tag in chosen.tags if int(tag) in rows]
        if len(index) != len(chosen.tags):
            raise ValueError(f"{chosen.run}: some of its tags are not the registry's particles")
        angles, shifts = source.table[index][:, ANGLES], source.table[index][:, SHIFTS]
    return source.selected(chosen.tags, angles, shifts, chosen.input)


def plan_from_classes(
    run: Path,
    classes: Sequence[int],
    seeds: Sequence[str],
    *,
    iteration: int | None = None,
    start_poses: str = "run",
    log: Callable[[str], None] = print,
    **options: Any,
) -> MraPlan:
    """A run on part of an earlier run's particles: those its iteration `iteration` (its
    last unless given) put in `classes`, read from the registry as that run read them,
    each at the pose that iteration gave it ('run') or at its pick ('picked'), with
    `seeds` and the other options as `make_plan` takes them, any of them other than the
    earlier run's. The earlier run, its iteration, the classes and where the poses come
    from are the plan's variables; the selection is its input, by that iteration's
    record (docs/mra_in_lanes.md, "Again on a class")."""

    chosen = class_selection(run, classes, iteration=iteration, start_poses=start_poses)
    named = chosen.particles
    project = Path(named["project"]).resolve()
    return make_plan(
        lambda: selected_particles(chosen, log=log), seeds, source=project,
        made_by="tomobear.mra_setup.plan_from_classes",
        origin={"particles": {"label": named["label"], "series": named["series"],
                              "decoy_label": named["decoy_label"],
                              "from_run": chosen.run.name, "from_iteration": chosen.iteration,
                              "from_classes": list(chosen.classes),
                              "start_poses": chosen.start_poses}},
        files={"project": str(project)}, log=log, **options,
    )


def make_plan(
    read: Callable[[], Particles],
    seeds: Sequence[str],
    *,
    source: Path,
    made_by: str,
    origin: dict[str, Any],
    files: dict[str, str],
    reference_file: Path | None = None,
    schedule: str = "fixed",
    first_lowpass: float = 40.0,
    last_lowpass: float = 22.0,
    diameter: float = 290.0,
    lowpass_steps: str = "angstrom",
    mask_radius: float | None = None,
    mask_edge: float = 2.0,
    mask_file: Path | None = None,
    classification_mask_file: Path | None = None,
    global_rounds: int = 0,
    global_step: float | None = None,
    global_full_box: bool = False,
    cone_steps: Sequence[float] = (3,),
    shift_limit: float | Sequence[float] = SHIFT_LIMIT,
    antialias: bool = False,
    rounds: int | None = None,
    iterations: int | Sequence[int] | None = None,
    refine_levels: int | Sequence[int] | None = None,
    angular_steps: Sequence[float] | None = None,
    lowpass: float | Sequence[float] | None = None,
    highpass: float | Sequence[float] | None = None,
    inplane_range: float | Sequence[float] | None = None,
    inplane_step: float | Sequence[float] | None = None,
    refine_factor: float | Sequence[float] | None = None,
    search_box: int | Sequence[int] | None = None,
    shift_centre: str | Sequence[str] | None = None,
    symmetry: str | Sequence[str] | None = None,
    axis_offset: Sequence[float] | None = None,
    subset: int = SUBSET,
    symmetry_expansion: SymmetryExpansion | None = None,
    workers: int = 1,
    log: Callable[[str], None] = print,
) -> MraPlan:
    """The plan dynamo_mra_setup.m made a project for, from the particles `read` gives.

    `origin` says where the particles come from among the plan's variables, `files`
    names the files the setup reads besides the reference and the mask.

    `seeds` holds one kind per channel: 'subset' (the average of `subset` particles at
    their exported poses; channel k takes the k-th block of one random order), 'blob'
    (such a block at random orientations), 'noise'; or ['map'] alone, which refines
    from `reference_file` in one channel without MRA. The mask is a sphere of
    `mask_radius` px (the particle's radius from `diameter` plus 3 px unless given)
    with a soft edge of `mask_edge` px, or `mask_file`; it aligns, classifies and
    averages, unless `classification_mask_file` gives the mask the particles are
    classified under (Dynamo's file_mask_classification: each particle's CC at its
    found pose under it, `dynamo_mra.mra_iteration`), an input of the setup then, by
    its contents, and none of its variables. The search is `search_rounds`', every
    particle kept within `shift_limit` px of its box centre in every round
    (`SHIFT_LIMIT`). The limit changes only what
    the iterations search, which each iteration's record holds whole; it is not one of
    the setup's variables, whose results it does not touch. `workers` threads average
    the seeds (`average_class`), which do not depend on it, so it is no variable either.
    `antialias` (not Dynamo's, `search_rounds`) changes only the global rounds searched
    at a smaller box, and is likewise held by their iterations' records alone.
    `rounds`, `iterations` and `refine_levels` (not Dynamo's setup's, `schedule_shape`)
    change the schedule's rounds, each round's iterations and how often each iteration
    refines its angular grid: what the iterations search and how many there are, held by
    their records and by the plan's iterations, never what the setup makes. So they are
    no variables either, and a run asked for again with more iterations in its last round
    carries on from where it stopped (setup.derived.rounds names them all).
    `angular_steps` (not Dynamo's, `search_rounds`) gives each round's angular step in
    place of its atan step; like `global_step` it is one of the variables, and only when
    given, so that the runs asked for before it keep their fingerprints.

    What Dynamo sets in every round and dynamo_mra_setup.m fixed (2026-12-15; each one
    value or one per round, `search_rounds`): `lowpass` (A) replaces the low-passes of
    the schedule, and is one of the variables when given, as the low-pass is; the first
    and last low-pass and their steps, which it replaces, are then None among them.
    `highpass`, `inplane_range`, `inplane_step`, `refine_factor` and `search_box` change
    only what the iterations search, as `shift_limit` (now one or one per round) and
    `shift_centre` ('box', the box centre, as before, or 'previous', the shift the search
    starts from: Dynamo's area_search_modus 1 and 2) do, so like them they are no
    variables: each iteration's record holds them. So is `symmetry` (2026-12-16; 'cN',
    'c1' for none, or helical 'h[dphi,rise]' since 2026-12-17, one or one per round:
    Dynamo's sym, `symmetry_name`): each channel's
    reference symmetrized before each search with its average's Fourier coverage, and
    before the classification CCs without it (`dynamo_mra.mra_iteration`); the class
    averages are left as they are, as Dynamo's MRA plugin leaves them. A helical round
    is searched at the particles' box: Dynamo takes the rise in px of the box it
    symmetrizes, the round's search box for the search and the particles' for the
    classification CCs, so at a smaller search box one rise would be two.

    `axis_offset` ([dx, dy] or [dx, dy, dz] px, 2026-12-17; dynamo_mra_setup.m's) says
    where the axis of the map the particles average to at their starting poses crosses
    the box centre's plane, as scripts/rotational_symmetry.py reports it: every particle's
    shift is moved (`onto_axis`) before the seeds and the table are made, so that the
    axis lands on the one Dynamo's operators turn about, the z axis through voxel N / 2.
    Particles of a registry or an export start at their picks with the template's
    centre on (N - 1) / 2 (`dynamo_search.native_to_dynamo` keeps their pull map), half a
    voxel from N / 2 along each axis: RyR1's C4 axis sat at the centre + (-0.45, -0.45)
    px (2026-10-20). It enters the variables only when given, and not with
    `symmetry_expansion`, which turns its copies about an axis of its own.

    `symmetry_expansion` (not Dynamo's, docs/symmetry_expansion.md) reads every particle
    n times, turned about the reference's n-fold axis (`RegistryParticles.expanded`), and
    symmetrises a 'map' seed over the same turns, since that is what the copies average
    to at their starting poses. Only particles of a registry, and only searches that
    cannot carry a copy onto its neighbour's turn: no global round, no cone turning in
    plane by half the turn between copies. It enters the variables only when given.
    """

    seeds = list(seeds)
    one_map = seeds == ["map"]
    if not one_map and (len(seeds) < 2 or any(kind not in SEED_KINDS for kind in seeds)):
        raise ValueError("seeds must be ['map'] alone or list at least two of 'subset', "
                         f"'blob' and 'noise', got {seeds}")
    if one_map != (reference_file is not None):
        raise ValueError("give reference_file with seeds ['map'], and only then")
    round_count, _, _ = schedule_shape(schedule, rounds, iterations, refine_levels)
    if lowpass_steps not in LOWPASS_STEPS:
        raise ValueError(f"lowpass_steps must be 'angstrom' or 'fourier', got {lowpass_steps!r}")
    if type(global_rounds) is not int or not 0 <= global_rounds <= round_count:
        raise ValueError(f"global_rounds must be a whole number from 0 to the schedule's "
                         f"rounds ({round_count} for {schedule}), got {global_rounds!r}")
    if global_step is not None and not 0 < global_step <= 180:
        raise ValueError(f"global_step must be above 0 and at most 180 deg, got {global_step}")
    if global_full_box and not global_rounds:
        raise ValueError("global_full_box changes only global rounds; give global_rounds too")
    _angular_steps(angular_steps, round_count, schedule, global_step)
    # With search_box a round of any kind may search at a smaller box; whether one does
    # is known with the particles' box, below.
    if antialias and search_box is None and (not global_rounds or global_full_box):
        raise ValueError("antialias changes only global rounds searched at a smaller box; give "
                         "global_rounds, without global_full_box")
    cone_steps = list(cone_steps)
    if len(cone_steps) not in (1, round_count) or not all(step >= 0 for step in cone_steps):
        raise ValueError(f"cone_steps must be one number of steps, 0 or more, or one per round "
                         f"({round_count} rounds), got {cone_steps}")
    centres = _shift_centres(shift_centre, round_count)
    symmetries = _symmetries(symmetry, round_count)
    if symmetry_expansion is not None and global_rounds:
        raise ValueError("a global round would carry the copies of a symmetry expansion onto "
                         "each other's turns; expand for local searches only (global_rounds 0)")
    offset = _axis_offset(axis_offset)
    if offset is not None and symmetry_expansion is not None:
        raise ValueError("symmetry_expansion turns its copies about an axis of its own (its "
                         "axis_offset); give the offset there, not as axis_offset")

    particles = read()
    if offset is not None:
        # dynamo_mra_setup.m moves initial.tbl before it makes the seeds and the tables.
        table = particles.table.copy()
        table[:, SHIFTS] = onto_axis(table[:, ANGLES], table[:, SHIFTS], offset)
        if isinstance(particles, RegistryParticles):
            particles = replace(particles, table=table, _open={}, _by_tag={})
        else:
            particles = replace(particles, table=table)
        log("axis: every particle moved so that the axis through the centre + "
            f"({offset[0]:g}, {offset[1]:g}, {offset[2]:g}) px of their average lands on the "
            "box's z axis, as dynamo_mra_setup.m's axis_offset moves them")
    expanded_from = None
    if symmetry_expansion is not None:
        if not isinstance(particles, RegistryParticles):
            raise ValueError("symmetry expansion reads the particles of a project's registry; "
                             "an export folder's are not expanded")
        expanded_from = len(particles.table)
        stride = tag_stride(particles.tags)
        particles = particles.expanded(symmetry_expansion)
        log(f"symmetry expansion: {symmetry_expansion.describe()}, {expanded_from:,} "
            f"particles to {len(particles.table):,} copies (copy k of tag t is t + k * {stride})")
    box, pixel_size, count = particles.box, particles.pixel_size, len(particles.table)
    limits = _shift_limits(shift_limit, round_count, box)
    if (schedule == "coarse_to_fine" and lowpass is None
            and not 2 * pixel_size <= last_lowpass < first_lowpass):
        raise ValueError(f"last_lowpass must lie between Nyquist ({2 * pixel_size:.1f} A) and "
                         f"first_lowpass ({first_lowpass:g} A)")
    nref = len(seeds)
    # Channel k averages the k-th block of the order. Dynamo's setup asked for a block
    # per channel, a noise channel's too; only the blocks up to the last averaged one
    # are needed.
    blocks = max((channel for channel, kind in enumerate(seeds, 1)
                  if kind in ("subset", "blob")), default=0)
    if blocks * subset > count:
        raise ValueError(f"{count} particles cannot give {blocks} disjoint subsets of {subset}")
    reference = None
    if reference_file is not None:
        reference_file = Path(reference_file).resolve()
        if not reference_file.exists():
            raise ValueError(f"no reference_file {reference_file}")
        reference = read_map(reference_file)
        if reference.shape != (box,) * 3:
            raise ValueError(f"reference_file {reference_file} is not a {box} px box like "
                             "the particles")
        if symmetry_expansion is not None:
            reference = symmetrized(reference, symmetry_expansion)
    if mask_file is not None:
        mask_file = Path(mask_file).resolve()
        if not mask_file.exists():
            raise ValueError(f"no mask_file {mask_file}")
        mask = read_map(mask_file)
        if mask.shape != (box,) * 3:
            raise ValueError(f"mask_file {mask_file} is not a {box} px box like the particles")
        mask_note = str(mask_file)
    else:
        # The rule for every mask (Anna, 2026-10-16): the particle's widest radius plus
        # 3 px, then a soft edge.
        if mask_radius is None:
            mask_radius = _matlab_round(diameter / 2 / pixel_size + 3)
        if mask_radius + mask_edge > box / 2:
            raise ValueError(f"a mask of {mask_radius:g} px with a {mask_edge:g} px edge does "
                             f"not fit the {box} px box; give a smaller mask_radius or diameter")
        mask = soft_sphere(mask_radius, box, mask_edge)
        mask_note = f"sphere {mask_radius:g} px with a {mask_edge:g} px edge"
    mask = mask.astype(np.float32).astype(float)
    classification_mask = None
    if classification_mask_file is not None:
        classification_mask_file = Path(classification_mask_file).resolve()
        if not classification_mask_file.exists():
            raise ValueError(f"no classification_mask_file {classification_mask_file}")
        if len(seeds) < 2:
            raise ValueError("classification_mask_file chooses between channels; one seed "
                             "has one channel to put every particle in")
        classification_mask = read_map(classification_mask_file)
        if classification_mask.shape != (box,) * 3:
            raise ValueError(f"classification_mask_file {classification_mask_file} is not a "
                             f"{box} px box like the particles")
        if not np.any(classification_mask):
            raise ValueError(f"classification_mask_file {classification_mask_file} is 0 "
                             "everywhere")
        classification_mask = classification_mask.astype(np.float32).astype(float)
        if np.array_equal(classification_mask, mask):
            classification_mask = None  # Dynamo then classifies by the search's CC too
        else:
            mask_note += f"; classified under {classification_mask_file}"
    searches = search_rounds(
        box, pixel_size, schedule=schedule, first_lowpass=first_lowpass,
        last_lowpass=last_lowpass, diameter=diameter, lowpass_steps=lowpass_steps,
        global_rounds=global_rounds, global_step=global_step, global_full_box=global_full_box,
        cone_steps=cone_steps, antialias=antialias, rounds=rounds, iterations=iterations,
        refine_levels=refine_levels, angular_steps=angular_steps, lowpass=lowpass,
        highpass=highpass, inplane_range=inplane_range, inplane_step=inplane_step,
        refine_factor=refine_factor, search_box=search_box,
    )
    if antialias and search_box is not None and not any(round_.dim < box
                                                        for round_ in searches):
        raise ValueError("antialias changes only rounds searched at a smaller box than the "
                         f"particles' {box} px, and none is")
    for number, (round_, name) in enumerate(zip(searches, symmetries, strict=True), 1):
        helix = read_symmetry(name)
        if helix.kind != "h":
            continue
        if round_.dim != box:
            raise ValueError(
                f"round {number} is helical ({name}) and searched at a {round_.dim} px box: "
                f"Dynamo takes the rise in px of the box it symmetrizes, {round_.dim} px for "
                f"the search and {box} px for the classification, so give global_full_box, "
                f"or search_box of {box} in every helical round")
        copies = helical_copies(box, helix.rise, helix.repetitions)
        if copies < 2:
            raise ValueError(
                f"round {number}'s {name} averages {copies} cop{'y' if copies == 1 else 'ies'} "
                f"on the {box} px box (Dynamo's default is 2 floor(({box} / rise - 2) / 2) + "
                "1): a shorter rise, or more repetitions")
    if symmetry_expansion is not None:
        problems = symmetry_expansion.reach_problems(searches)
        if problems:
            raise ValueError("these searches could carry a copy onto its neighbour's turn: "
                             + "; ".join(problems) + "; give fewer cone_steps")

    order, orientations, noise = seed_draws(count, box, nref)
    group = np.zeros(count, dtype=int)
    for channel, kind in enumerate(seeds, 1):
        if kind in ("subset", "blob"):
            group[order[(channel - 1) * subset:channel * subset]] = channel
    references, notes = {}, []
    for channel, kind in enumerate(seeds, 1):
        if kind == "map":
            seed = reference
            turned = (f", averaged over its {symmetry_expansion.order} turns"
                      if symmetry_expansion is not None else "")
            log(f"seed {channel}: the map {reference_file}{turned}")
        elif kind == "noise":
            seed = noise[channel - 1]
            log(f"seed {channel}: noise")
        else:
            # Averaged in ascending tags, as dynamo_average sums a class.
            members = np.flatnonzero(group == channel)
            members = members[np.argsort(particles.tags[members], kind="stable")]
            angles = orientations if kind == "blob" else particles.angles
            seed = average_class(
                (particles.load(int(tag)) for tag in particles.tags[members]),
                angles[members], particles.shifts[members],
                [particles.tilt_ranges[index] for index in members], mask, fmin=1,
                workers=workers,
            ).average
            log(f"seed {channel}: {kind} of {len(members)} particles")
        references[channel] = np.asarray(seed, dtype=np.float32).astype(float)
        notes.append(_seed_note(channel, kind, int(np.sum(group == channel)), reference_file))
    for number, round_ in enumerate(searches, 1):
        log(round_.describe(number, box, pixel_size))
    if len(set(limits)) == 1 and set(centres) == {SHIFT_CENTRE}:
        log(f"shifts: up to {limits[0]:g} px ({limits[0] * pixel_size:.1f} A) from the box "
            "centre in every round")
    else:
        for number, (limit, centre) in enumerate(zip(limits, centres, strict=True), 1):
            where = ("the box centre" if centre == "box"
                     else "the shift each search starts from")
            log(f"shifts in round {number}: up to {limit:g} px ({limit * pixel_size:.1f} A) "
                f"from {where}")

    if set(symmetries) != {NO_SYMMETRY}:
        if len(set(symmetries)) == 1:
            log(f"symmetry: {symmetries[0]} in every round, each reference symmetrized before "
                "it is searched with; the class averages are not")
        else:
            log("symmetry by round: " + ", ".join(f"{number} {name}" for number, name
                                                  in enumerate(symmetries, 1))
                + "; each reference symmetrized before it is searched with")

    settings = [round_.settings(box, limit, centre)
                for round_, limit, centre in zip(searches, limits, centres, strict=True)
                for _ in range(round_.iterations)]
    by_iteration = [name for round_, name in zip(searches, symmetries, strict=True)
                    for _ in range(round_.iterations)]
    mra = [nref > 1] * len(settings)
    cards = [{key: str(value) for key, value in
              {**_search_fields(searched, box, name), "mra": int(mra[0])}.items()}
             for searched, name in zip(settings, by_iteration, strict=True)]
    table = particles.table[np.argsort(particles.tags, kind="stable")]
    sphere = mask_file is None
    setup: dict[str, Any] = {
        "made_by": made_by,
        # What the plan is made from besides the files below: a run's content
        # parameters (docs/run_records.md). Numbers as floats, so that 17 and 17.0 given
        # by two callers declare the same plan.
        "variables": {
            "seeds": seeds, "subset": int(subset), "rng_seed": RNG_SEED, **origin,
            "schedule": schedule,
            "first_lowpass_angstrom": None if lowpass is not None else float(first_lowpass),
            "last_lowpass_angstrom": None if lowpass is not None else float(last_lowpass),
            "diameter_angstrom": float(diameter),
            "lowpass_steps": None if lowpass is not None else lowpass_steps,
            "global_rounds": int(global_rounds),
            "global_step_deg": None if global_step is None else float(global_step),
            "global_full_box": bool(global_full_box),
            "cone_steps": [float(step) for step in cone_steps],
            "mask_radius_px": float(mask_radius) if sphere and mask_radius is not None else None,
            "mask_edge_px": float(mask_edge) if sphere else None,
        },
        # The files it read: its inputs, known by their contents rather than their paths.
        "files": {**files,
                  "reference_file": str(reference_file) if reference_file else None,
                  "mask_file": str(mask_file) if mask_file else None},
        # What follows from both, for the record.
        "derived": {
            "particles": count, "box_px": box, "pixel_size_angstrom": pixel_size,
            "mask": mask_note,
            "rounds": [r.record() for r in searches],
        },
    }
    if classification_mask_file is not None:
        setup["files"]["classification_mask_file"] = str(classification_mask_file)
    if angular_steps is not None:
        setup["variables"]["angular_step_deg"] = [round_.step for round_ in searches]
    if lowpass is not None:
        setup["variables"]["lowpass_angstrom"] = [
            float(one) for one in _each_round("lowpass", lowpass, round_count, "A") or []]
    if symmetry_expansion is not None:
        setup["variables"]["symmetry_expansion"] = symmetry_expansion.record()
        setup["derived"]["particles_before_expansion"] = expanded_from
    if offset is not None:
        setup["variables"]["axis_offset_px"] = list(offset)
    log(f"mra_setup: {len(settings)} iterations of {count:,} particles from "
        f"{particles}, seeds {' '.join(seeds)}, schedule {schedule} ({lowpass_steps} "
        f"steps), {global_rounds} global round(s), mask {mask_note}")
    return MraPlan(
        source=source,
        particles=particles.folder if isinstance(particles, ExportParticles) else particles,
        table=table,
        references=references, reference_notes=notes, soft_mask=mask, settings=settings,
        cards=cards, mra=mra, seed_groups=np.column_stack([particles.tags, group]),
        setup=setup, classification_mask=classification_mask,
        symmetry=None if set(by_iteration) == {NO_SYMMETRY} else by_iteration,
    )


__all__ = ["FIXED_LOWPASS_PX", "FIXED_STEP", "HIGHPASS", "ITERATIONS", "REFINE_FACTOR",
           "REFINE_LEVELS", "ROUNDS", "SHIFT_CENTRE", "SHIFT_CENTRES", "SHIFT_LIMIT",
           "START_POSES", "SUBSET", "ClassSelection", "ExportParticles",
           "Particles", "Round", "class_selection", "make_plan", "onto_axis",
           "plan_from_classes", "plan_from_export",
           "plan_from_registry", "plan_from_split", "read_export", "schedule_shape",
           "search_rounds", "seed_draws", "selected_particles", "soft_sphere"]
