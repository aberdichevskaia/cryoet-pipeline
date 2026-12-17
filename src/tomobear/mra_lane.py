"""A lane's MRA (docs/mra_in_lanes.md): the [mra] section of a lane config, the
defaults the lab's rules give it, and the run it comes to once the particles are known.

`MraSettings` is the step's parameter schema, typed, with its limits, as
docs/database_design.md asks of every step: a key left out of [mra] is None here and
takes its default from `lane_mra`, which says for every value whether the lane gave it
or which rule did. scripts/submit_lanes.py checks a lane with it and shows what it
comes to; scripts/mra_port_run.py --config runs it. Where the job runs is the lane's
[[run.stage]] of the step `mra`, not a key here.

The low-pass is given relative to the particles' Nyquist by default, so its numbers in
A are known only with the particles' pixel size: `LaneMra.options` takes it, and gives
`mra_setup.make_plan`'s arguments, the same numbers a run asked for by hand would give.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from tomobear.backends.dynamo_search import NO_SYMMETRY, read_symmetry, symmetry_name
from tomobear.mra_setup import (
    HIGHPASS,
    ITERATIONS,
    REFINE_FACTOR,
    REFINE_LEVELS,
    ROUNDS,
    SHIFT_LIMIT,
    START_POSES,
    SUBSET,
    Round,
    schedule_shape,
    search_rounds,
)
from tomobear.mra_stop import PATIENCE, EarlyStop
from tomobear.symmetry_expansion import SymmetryExpansion

SECTION = "mra"
STEP = "mra"
"""The step a [[run.stage]] runs to run the MRA; the last of every lane's chain."""

SEED_LETTERS = {"subset": "s", "blob": "b", "noise": "n", "map": "m"}
DEFAULT_SEEDS = ("subset", "subset", "noise")
FIRST_NYQUIST = 2.0
LAST_NYQUIST = 1.1
GLOBAL_ROUNDS = 2
CONE_STEPS = 3.0
MASK_EDGE = 2.0
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _takes_symmetry(one: Any) -> bool:
    try:
        symmetry_name(one)
    except ValueError:
        return False
    return True


_PER_ROUND_CHECKS: tuple[tuple[str, Callable[[Any], bool], str], ...] = (
    ("lowpass_angstrom", lambda one: one > 0, "each above 0 A"),
    ("lowpass_nyquist", lambda one: one >= 1, "each at least 1 (Nyquist itself)"),
    ("highpass_px", lambda one: one > 0, "each above 0 Fourier px"),
    ("inplane_range_deg", lambda one: 0 <= one <= 360, "each from 0 to 360 deg"),
    ("inplane_step_deg", lambda one: 0 < one <= 180, "each above 0 and at most 180 deg"),
    ("refine_factor", lambda one: one > 0, "each above 0"),
    ("search_box_px", lambda one: one >= 4 and one % 2 == 0, "each an even box of 4 px or more"),
    ("shift_limit_px", lambda one: one > 0, "each above 0 px"),
    ("shift_centre", lambda one: True, "each 'box' or 'previous'"),
    ("symmetry", _takes_symmetry, "each 'cN', like 'c4', or helical 'h[dphi,rise]' "
                                  "(Dynamo's dN and its other operators are not ported)"),
)
"""The keys of 2026-12-15 (and symmetry, 2026-12-16) that take one value or one per round,
and what each value must be; the rest of their checks needs the particles' box
(`LaneMra.setup_problems`)."""


class MraSettings(BaseModel):
    """[mra]: what differs from the defaults. A key left out is None, its default."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str | None = None
    """The run, <project>/mra/<name>; default <[lane] variant>-<one letter per seed>."""
    seeds: list[Literal["subset", "blob", "noise", "map"]] | None = None
    """One kind per channel; default subset, subset, noise. ['map'] alone with reference."""
    reference: str | None = None
    """The map a 'map' seed refines from, in the particles' box, from the repo root."""
    schedule: Literal["fixed", "coarse_to_fine"] | None = None
    rounds: int | None = Field(default=None, ge=1)
    """How many rounds; default the schedule's, 5 for 'coarse_to_fine' (the low-pass in
    equal steps from the first round's to the last's), 1 for 'fixed', which has no other."""
    iterations: int | list[int] | None = None
    """Each round's iterations, one number or one per round; default 1 per round for
    'coarse_to_fine', 5 for 'fixed'. Each iteration averages its classes once."""
    refine_levels: int | list[int] | None = None
    """How often each iteration refines its angular grid around a particle's best angle,
    halving the step, one number (0 or more) or one per round; default 2: three passes
    over the angles, all against that iteration's one reference."""
    first_lowpass_nyquist: float | None = Field(default=None, ge=1.0)
    """The first round's low-pass in multiples of the particles' Nyquist; default 2."""
    last_lowpass_nyquist: float | None = Field(default=None, ge=1.0)
    """The last round's; default 1.1."""
    first_lowpass_angstrom: float | None = Field(default=None, gt=0)
    last_lowpass_angstrom: float | None = Field(default=None, gt=0)
    lowpass_steps: Literal["angstrom", "fourier"] | None = None
    lowpass_angstrom: float | list[float] | None = None
    """Each round's low-pass in A, one or one per round, in any order, in place of the
    first and last low-pass and the equal steps between them ('fixed''s 16 Fourier px
    too); each round's atan step then follows from its own."""
    lowpass_nyquist: float | list[float] | None = None
    """The same in multiples of the particles' Nyquist."""
    highpass_px: float | list[float] | None = None
    """Each round's high-pass in Fourier pixels of the particles' box, one or one per
    round; default 2 (Dynamo's high)."""
    diameter_angstrom: float | None = Field(default=None, gt=0)
    """The particle where it is widest; default [pick] particle_diameter_angstrom."""
    global_rounds: int | None = Field(default=None, ge=0)
    """The first rounds, over every orientation; default 2 (0 for 'fixed')."""
    global_step_deg: float | None = Field(default=None, gt=0, le=180)
    angular_step_deg: float | list[float] | None = None
    """Each round's angular step in deg, one number or one per round, in place of the
    rule's atan(resolution / diameter): a global round searches every orientation on it,
    a cone is cone_steps of it wide, and each refines refine_levels times, no more."""
    global_full_box: bool | None = None
    cone_steps: float | list[float] | None = None
    """Each cone's width in angular steps, one number or one per round; default 3. 0
    searches no other axis: each particle only turns about its own."""
    inplane_range_deg: float | list[float] | None = None
    """Each round's in-plane range in deg, its full opening, one or one per round;
    default the cone's width, 360 in a global round (Dynamo's inplane_range)."""
    inplane_step_deg: float | list[float] | None = None
    """Each round's in-plane step in deg, one or one per round; default the round's
    angular step (Dynamo's inplane_sampling)."""
    refine_factor: float | list[float] | None = None
    """How many of the level before's steps each refinement level searches, one or one
    per round; default 2 (Dynamo's refine_factor). The step is halved whatever it is."""
    search_box_px: int | list[int] | None = None
    """The box in px each round searches at, one or one per round (Dynamo's dim);
    default: a global round at 2 x (its low-pass + 2) Fourier px, a cone at the full box.
    Not with global_full_box."""
    antialias: bool | None = None
    shift_limit_px: float | list[float] | None = None
    """How far a particle may move, in px, one or one per round; default 3."""
    shift_centre: Literal["box", "previous"] | list[Literal["box", "previous"]] | None = None
    """Where each round's shift sphere is centred, one or one per round: 'box', the box
    centre (default), or 'previous', the shift the particle had when the search began
    (Dynamo's area_search_modus 1 and 2)."""
    symmetry: str | list[str] | None = None
    """Each round's symmetry, one or one per round: 'cN' for an N-fold axis along the
    reference's z, or 'h[dphi,rise]' / 'h[dphi,rise,repetitions]' for a helix along it
    (copies turned by dphi deg and moved by rise px of the particles' box), as Dynamo's
    sym; default 'c1', none. Each reference is symmetrized before it is searched with,
    and the class averages are left as they are. A helical round is searched at the
    particles' box (global_full_box). Dynamo's 'dN' is not taken: it does not impose
    dihedral symmetry (measured on 1.1.511)."""
    mask_radius_px: float | None = Field(default=None, gt=0)
    mask_edge_px: float | None = Field(default=None, ge=0)
    mask_file: str | None = None
    classification_mask_file: str | None = None
    """A second mask, in the particles' box, under which each particle's correlation with
    every channel is computed again after the search, and the class chosen by it
    (Dynamo's mask_classification); default the alignment mask. Averages and searches
    keep the alignment mask."""
    decoy_label: str | None = None
    subset_particles: int | None = Field(default=None, ge=1)
    """The particles a 'subset' or 'blob' seed averages; default 300."""
    from_run: str | None = None
    """An earlier run of the project, <project>/mra/<from_run>: run again on part of it."""
    from_classes: int | list[int] | None = None
    """Its classes whose particles are run again."""
    from_iteration: int | None = Field(default=None, ge=1)
    """Its iteration whose classes they are; default its last."""
    start_poses: Literal["run", "picked"] | None = None
    """Where they start: the poses that iteration gave them (default), or their picks'."""
    symmetry_expansion: int | None = Field(default=None, ge=2)
    """Not Dynamo's: every particle read this many times, copy k turned by k * 360 / N
    about the reference's N-fold z axis (docs/symmetry_expansion.md); local searches
    only, so global_rounds = 0."""
    symmetry_axis_offset_px: list[float] | None = None
    """[ox, oy]: the axis runs through the box centre + (ox, oy, 0) px, as
    scripts/rotational_symmetry.py reports it; default through the centre. With
    symmetry_expansion the copies turn about it; with symmetry every particle is moved so
    that it lands on the box's z axis, which Dynamo's operators turn about
    (dynamo_mra_setup.m's axis_offset)."""
    early_stop: Literal["off", "fsc"] | None = None
    """'fsc': a round ends once no class's even/odd FSC at 0.5 reaches a finer shell than
    its best for stop_patience iterations in a row, and the next round goes on
    (tomobear.mra_stop); default off, every iteration computed."""
    stop_patience: int | None = Field(default=None, ge=1)
    """With early_stop = 'fsc': the iterations in a row without a finer shell that end a
    round; default 1."""

    @model_validator(mode="after")
    def _consistent(self) -> MraSettings:
        if self.name is not None and not _NAME.match(self.name):
            raise ValueError(f"name {self.name!r} must be a folder name: letters, digits, "
                             "'.', '_' and '-', not starting with a dot or a dash")
        if (self.from_run is None) != (self.from_classes is None):
            raise ValueError("from_run and from_classes go together: the earlier run, and "
                             "which of its classes")
        if self.from_run is None and (self.from_iteration is not None
                                      or self.start_poses is not None):
            raise ValueError("from_iteration and start_poses choose part of an earlier run; "
                             "they need from_run and from_classes")
        if self.from_run is not None:
            if not _NAME.match(self.from_run):
                raise ValueError(f"from_run {self.from_run!r} must be the name of a run in "
                                 "<project>/mra")
            if self.from_run == self.name:
                raise ValueError("from_run is an earlier run; name the new one otherwise")
            if self.decoy_label is not None:
                raise ValueError("the particles of from_run's classes are that run's, decoys "
                                 "among them as it read them; leave out decoy_label")
            classes: list[int] = (self.from_classes if isinstance(self.from_classes, list)
                                  else [] if self.from_classes is None
                                  else [self.from_classes])
            if not classes or any(channel < 1 for channel in classes) \
                    or len(set(classes)) != len(classes):
                raise ValueError(f"from_classes names classes by their number, each once; "
                                 f"got {self.from_classes}")
        for end in ("first", "last"):
            if (getattr(self, f"{end}_lowpass_nyquist") is not None
                    and getattr(self, f"{end}_lowpass_angstrom") is not None):
                raise ValueError(f"give {end}_lowpass_nyquist or {end}_lowpass_angstrom, "
                                 "not both")
        seeds = self.seeds
        if seeds is not None:
            if seeds == ["map"]:
                if self.reference is None:
                    raise ValueError("a 'map' seed refines from reference: give it")
            elif "map" in seeds or len(seeds) < 2:
                raise ValueError("seeds must be ['map'] alone, or at least two of 'subset', "
                                 f"'blob' and 'noise'; got {seeds}")
        if self.reference is not None and seeds != ["map"]:
            raise ValueError("reference is the map of seeds = ['map'], and only of that")
        if self.classification_mask_file is not None and seeds == ["map"]:
            raise ValueError("classification_mask_file chooses between channels; seeds = "
                             "['map'] has one")
        if self.stop_patience is not None and self.early_stop != "fsc":
            raise ValueError("stop_patience is early stop's: it goes with early_stop = 'fsc'")
        if self.mask_file is not None and (self.mask_radius_px is not None
                                           or self.mask_edge_px is not None):
            raise ValueError("mask_file replaces the sphere; leave out mask_radius_px and "
                             "mask_edge_px")
        ends = [key for key in ("first_lowpass_nyquist", "last_lowpass_nyquist",
                                "first_lowpass_angstrom", "last_lowpass_angstrom",
                                "lowpass_steps")
                if getattr(self, key) is not None]
        if self.lowpass_angstrom is not None and self.lowpass_nyquist is not None:
            raise ValueError("give lowpass_angstrom or lowpass_nyquist, not both")
        if (self.lowpass_angstrom is not None or self.lowpass_nyquist is not None) and ends:
            raise ValueError(f"lowpass_angstrom and lowpass_nyquist give every round's "
                             f"low-pass; leave out {', '.join(ends)}")
        if self.schedule == "fixed" and ends:
            raise ValueError(f"the 'fixed' schedule searches one band (2..16 Fourier px "
                             f"unless lowpass_angstrom or lowpass_nyquist gives its low-pass) "
                             f"in 5 deg steps; {', '.join(ends)} is for 'coarse_to_fine'")
        schedule = self.schedule or "coarse_to_fine"
        count, _, _ = schedule_shape(schedule, self.rounds, self.iterations,
                                     self.refine_levels)
        if self.global_rounds is not None and self.global_rounds > count:
            raise ValueError(f"global_rounds is at most the schedule's rounds, "
                             f"{count} for {schedule}")
        steps = self.cone_steps
        if isinstance(steps, list) and (len(steps) not in (1, count)
                                        or not all(step >= 0 for step in steps)):
            raise ValueError(f"cone_steps is one number, 0 or more, or one per round "
                             f"({count} for {schedule}); got {steps}")
        if isinstance(steps, (int, float)) and not steps >= 0:
            raise ValueError(f"cone_steps must be 0 or more; got {steps}")
        for key, allowed, words in _PER_ROUND_CHECKS:
            value = getattr(self, key)
            if value is None:
                continue
            each = value if isinstance(value, list) else [value]
            if len(each) not in (1, count) or not all(allowed(one) for one in each):
                raise ValueError(f"{key} is one value or one per round ({count} for "
                                 f"{schedule}), {words}; got {value}")
        if self.search_box_px is not None and self.global_full_box:
            raise ValueError("search_box_px sets the box of every round, the global ones too; "
                             "leave out global_full_box")
        angles = self.angular_step_deg
        if angles is not None:
            each = angles if isinstance(angles, list) else [angles]
            if self.global_step_deg is not None:
                raise ValueError("angular_step_deg sets the global rounds' step too; leave "
                                 "out global_step_deg")
            if len(each) not in (1, count) or not all(0 < one <= 180 for one in each):
                raise ValueError(f"angular_step_deg is one step or one per round ({count} "
                                 f"for {schedule}), each above 0 and at most 180 deg; got "
                                 f"{angles}")
        if self.symmetry_expansion is not None and schedule == "coarse_to_fine" \
                and self.global_rounds != 0:
            raise ValueError("symmetry_expansion searches near each copy's pose, and a global "
                             "round would carry the copies onto each other's turns: set "
                             "global_rounds = 0 (the rule gives 2)")
        given = ([] if self.symmetry is None else
                 self.symmetry if isinstance(self.symmetry, list) else [self.symmetry])
        by_round = given * count if len(given) == 1 else given
        offset = self.symmetry_axis_offset_px
        if offset is not None:
            symmetric = any(symmetry_name(one) != NO_SYMMETRY for one in by_round)
            if self.symmetry_expansion is None and not symmetric:
                raise ValueError("symmetry_axis_offset_px says where the axis of symmetry or "
                                 "symmetry_expansion runs; give one of them too")
            if self.symmetry_expansion is not None and symmetric:
                raise ValueError("symmetry_axis_offset_px with both symmetry_expansion and "
                                 "symmetry: the copies would turn about the offset axis and "
                                 "the references about the box's; give one of them")
            if len(offset) != 2 or not all(math.isfinite(value) for value in offset):
                raise ValueError(f"symmetry_axis_offset_px is two numbers of px, [ox, oy]; "
                                 f"got {offset}")
        global_count = (self.global_rounds if self.global_rounds is not None
                        else GLOBAL_ROUNDS if schedule == "coarse_to_fine" else 0)
        if (any(read_symmetry(one).kind == "h" for one in by_round[:global_count])
                and not self.global_full_box and self.search_box_px is None):
            raise ValueError("a helical symmetry takes its rise in px of the box Dynamo "
                             "symmetrizes, and a global round searches at a smaller one than "
                             "the particles': set global_full_box = true, or global_rounds = 0")
        return self


@dataclass(frozen=True)
class Value:
    """One setting of the run, and where it came from: 'lane', or the rule's words."""

    value: Any
    source: str


@dataclass(frozen=True)
class LaneMra:
    """A lane's MRA as its config asks for it, before the particles are known."""

    settings: MraSettings
    project: str
    label: str
    values: dict[str, Value]

    @property
    def name(self) -> str:
        return str(self.values["name"].value)

    @property
    def seeds(self) -> list[str]:
        return list(self.values["seeds"].value)

    @property
    def decoy_label(self) -> str | None:
        value: str | None = self.values["decoy_label"].value
        return value

    @property
    def reference(self) -> str | None:
        value: str | None = self.values["reference"].value
        return value

    @property
    def from_run(self) -> str | None:
        value: str | None = self.values["from_run"].value
        return value

    @property
    def from_classes(self) -> list[int] | None:
        value: list[int] | None = self.values["from_classes"].value
        return value

    @property
    def from_iteration(self) -> int | None:
        value: int | None = self.values["from_iteration"].value
        return value

    @property
    def start_poses(self) -> str | None:
        value: str | None = self.values["start_poses"].value
        return value

    @property
    def early_stop(self) -> EarlyStop | None:
        """Early stop as the runner takes it; None when off."""
        if self.values["early_stop"].value != "fsc":
            return None
        return EarlyStop(patience=int(self.values["stop_patience"].value or PATIENCE))

    def shape(self) -> tuple[int, list[int], list[int]]:
        """The schedule's rounds, each round's iterations and each round's refinement
        levels, as the setup takes them (`mra_setup.schedule_shape`)."""
        values = self.values
        return schedule_shape(values["schedule"].value, values["rounds"].value,
                              values["iterations"].value, values["refine_levels"].value)

    def run(self, root: Path = Path()) -> Path:
        """The run's folder."""
        return root / self.project / "mra" / self.name

    def lowpass_angstrom(self, pixel_size: float) -> tuple[float, float]:
        """The first and last round's low-pass in A, for particles of this pixel size."""
        nyquist = 2 * pixel_size
        found = []
        for end in ("first", "last"):
            kind, number = self.values[f"{end}_lowpass"].value
            found.append(float(number) if kind == "angstrom" else float(number) * nyquist)
        return found[0], found[1]

    def lowpasses(self, pixel_size: float) -> list[float] | None:
        """Each round's low-pass in A when lowpass_angstrom or lowpass_nyquist gives it,
        for particles of this pixel size; None for the schedule's own."""
        angstrom = self.values["lowpass_angstrom"].value
        if angstrom is not None:
            return [float(one) for one in angstrom]
        nyquist = self.values["lowpass_nyquist"].value
        if nyquist is not None:
            return [float(one) * 2 * pixel_size for one in nyquist]
        return None

    def options(self, pixel_size: float) -> dict[str, Any]:
        """`mra_setup.make_plan`'s arguments besides the particles, the seeds and `log`."""
        values = {key: value.value for key, value in self.values.items()}
        options: dict[str, Any] = {
            "schedule": values["schedule"], "diameter": float(values["diameter"]),
            "global_rounds": int(values["global_rounds"]),
            "global_step": values["global_step"],
            "global_full_box": bool(values["global_full_box"]),
            "cone_steps": [float(step) for step in values["cone_steps"]],
            "shift_limit": (float(values["shift_limit"])
                            if not isinstance(values["shift_limit"], list)
                            else [float(one) for one in values["shift_limit"]]),
            "antialias": bool(values["antialias"]),
            "mask_radius": values["mask_radius"], "mask_edge": float(values["mask_edge"]),
            "mask_file": Path(values["mask_file"]) if values["mask_file"] else None,
            "classification_mask_file": (Path(values["classification_mask_file"])
                                         if values["classification_mask_file"] else None),
            "reference_file": Path(values["reference"]) if values["reference"] else None,
            "subset": int(values["subset"]),
            "rounds": values["rounds"], "iterations": values["iterations"],
            "refine_levels": values["refine_levels"],
            "angular_steps": values["angular_step"],
            "lowpass": self.lowpasses(pixel_size),
            "highpass": values["highpass"], "inplane_range": values["inplane_range"],
            "inplane_step": values["inplane_step"], "refine_factor": values["refine_factor"],
            "search_box": values["search_box"], "shift_centre": values["shift_centre"],
            "symmetry": values["symmetry"],
        }
        if values["schedule"] == "coarse_to_fine" and options["lowpass"] is None:
            first, last = self.lowpass_angstrom(pixel_size)
            options |= {"first_lowpass": first, "last_lowpass": last,
                        "lowpass_steps": values["lowpass_steps"]}
        expansion = self.expansion
        if expansion is not None:
            options["symmetry_expansion"] = expansion
        elif values["symmetry_axis_offset"] is not None:
            # With symmetry, dynamo_mra_setup.m's axis_offset: the particles moved so that
            # the axis lands on the box's z axis, which Dynamo's operators turn about.
            options["axis_offset"] = [float(one) for one in values["symmetry_axis_offset"]]
        return options

    @property
    def expansion(self) -> SymmetryExpansion | None:
        """[mra] symmetry_expansion and its axis, or None."""
        order = self.values["symmetry_expansion"].value
        if order is None:
            return None
        offset = self.values["symmetry_axis_offset"].value or (0.0, 0.0)
        return SymmetryExpansion(int(order), (float(offset[0]), float(offset[1])))

    def setup_problems(self, box: int, pixel_size: float, count: int) -> list[str]:
        """What `mra_setup.make_plan` would refuse for this many particles of this box and
        pixel size, found without reading their voxels: the dry run's check."""
        found = []
        options = self.options(pixel_size)
        limits = options["shift_limit"]
        for limit in sorted(set(limits if isinstance(limits, list) else [limits])):
            if not 0 < limit < box / 2:
                found.append(f"a shift limit of {limit:g} px is not below half the {box} px "
                             "box")
        lows = options["lowpass"]
        if lows is not None:
            finer = [one for one in lows if one < 2 * pixel_size]
            if finer:
                found.append(f"a low-pass finer than the particles' Nyquist "
                             f"({2 * pixel_size:g} A): {' '.join(f'{one:.2f}' for one in finer)} A")
        elif options["schedule"] == "coarse_to_fine":
            first, last = options["first_lowpass"], options["last_lowpass"]
            if not 2 * pixel_size <= last < first:
                found.append(f"the low-pass must go from coarser to finer, no finer than the "
                             f"particles' Nyquist ({2 * pixel_size:g} A); it goes {first:.2f} "
                             f"-> {last:.2f} A")
        blocks = max((channel for channel, kind in enumerate(self.seeds, 1)
                      if kind in ("subset", "blob")), default=0)
        if blocks * options["subset"] > count:
            found.append(f"{count:,} particles cannot give {blocks} disjoint subsets of "
                         f"{options['subset']:,}; give [mra] subset_particles, or other seeds")
        if options["mask_file"] is None:
            radius = options["mask_radius"]
            if radius is None:
                radius = math.floor(options["diameter"] / 2 / pixel_size + 3 + 0.5)
            if radius + options["mask_edge"] > box / 2:
                found.append(f"a mask of {radius:g} px with a {options['mask_edge']:g} px edge "
                             f"does not fit the {box} px box; give a smaller "
                             "diameter_angstrom or mask_radius_px")
        try:
            rounds = self.rounds(box, pixel_size)
        except ValueError as error:
            found.append(str(error))
        else:
            if self.expansion is not None:
                found += [f"symmetry expansion: {problem}; give fewer cone_steps"
                          for problem in self.expansion.reach_problems(rounds)]
            if (options["antialias"] and options["search_box"] is not None
                    and not any(one.dim < box for one in rounds)):
                found.append(f"antialias changes only rounds searched at a smaller box than "
                             f"the particles' {box} px, and search_box_px gives none")
        return found

    def rounds(self, box: int, pixel_size: float) -> list[Round]:
        """The search of every round, as the setup will make it."""
        options = self.options(pixel_size)
        keys = ("schedule", "first_lowpass", "last_lowpass", "diameter", "lowpass_steps",
                "global_rounds", "global_step", "global_full_box", "cone_steps", "antialias",
                "rounds", "iterations", "refine_levels", "angular_steps", "lowpass",
                "highpass", "inplane_range", "inplane_step", "refine_factor", "search_box")
        return search_rounds(box, pixel_size, **{key: options[key] for key in keys
                                                 if key in options})

    def resolved(self, pixel_size: float | None) -> dict[str, Any]:
        """Every setting as the run will take it: the low-pass in A when the pixel size
        is known, else as asked. What the dry run compares with an existing run."""
        out: dict[str, Any] = {}
        # With lowpass_angstrom or lowpass_nyquist the first and last low-pass are not
        # used, and not named.
        listed = (self.values["lowpass_angstrom"].value is not None
                  or self.values["lowpass_nyquist"].value is not None)
        for key, value in self.values.items():
            if key in ("first_lowpass", "last_lowpass"):
                if not listed:
                    kind, number = value.value
                    out[f"{key}_{kind}"] = float(number)
            else:
                out[key] = value.value
        if pixel_size is not None and listed:
            out["lowpass_resolved_angstrom"] = self.lowpasses(pixel_size)
        elif pixel_size is not None and self.values["schedule"].value == "coarse_to_fine":
            first, last = self.lowpass_angstrom(pixel_size)
            out["first_lowpass_resolved_angstrom"] = first
            out["last_lowpass_resolved_angstrom"] = last
        return out

    def request(self, config: Path, config_text: str, pixel_size: float,
                series: list[str] | tuple[str, ...],
                selection: dict[str, Any] | None = None) -> dict[str, Any]:
        """How the run was asked for, for plan.json's setup.request: the lane file, its
        sha256, [mra] as written, the particles (and, for a run on an earlier run's
        classes, the iteration and particles it took), and every value with its source."""
        return {
            "made_by": "tomobear.mra_lane",
            "lane_config": str(config),
            "lane_config_sha256": config_sha256(config_text),
            "mra_section": self.settings.model_dump(exclude_none=True),
            "label": self.label,
            "series": list(series),
            **({"selection": selection} if selection is not None else {}),
            "resolved": self.resolved(pixel_size),
            "sources": {key: value.source for key, value in self.values.items()},
        }

    def describe(self, box: int | None = None, pixel_size: float | None = None,
                 count: int | None = None) -> list[str]:
        """The run in lines for a dry run, each value with its source."""
        values = self.values

        def line(label: str, text: str, key: str) -> str:
            return f"{label:<12} {text}   ({values[key].source})"

        seeds = " ".join(self.seeds)
        lines = []
        if self.from_run is not None:
            classes = " + ".join(f"class {channel}" for channel in self.from_classes or [])
            iteration = (f"iteration {self.from_iteration}" if self.from_iteration is not None
                         else "its last iteration")
            poses = ("the poses that iteration gave them" if self.start_poses == "run"
                     else "their picks' poses")
            lines.append(line("particles", f"{classes} of run {self.from_run}, {iteration}; "
                              f"they start at {poses}", "from_run"))
        lines.append(line("seeds", seeds + (f", from {self.reference}" if self.reference
                                            else ""), "seeds"))
        if any(kind in ("subset", "blob") for kind in self.seeds):
            lines.append(line("subsets", f"{values['subset'].value:,} particles per subset or "
                              "blob seed", "subset"))
        schedule = values["schedule"].value
        rounds_total, per_round, levels = self.shape()
        source = values["schedule"].source
        if values["rounds"].value is not None:
            source += f"; rounds: {values['rounds'].source}"
        lines.append(f"{'schedule':<12} {schedule}, {rounds_total} round(s)   ({source})")
        every = (f"{per_round[0]} per round" if len(set(per_round)) == 1
                 else f"{' '.join(map(str, per_round))} in rounds 1 to {rounds_total}")
        lines.append(line("iterations", f"{every}, {sum(per_round)} in all; each iteration "
                          "averages its classes once", "iterations"))
        refine = (f"{levels[0]}" if len(set(levels)) == 1
                  else f"{' '.join(map(str, levels))} in rounds 1 to {rounds_total}")
        passes = (f"{levels[0] + 1} passes" if len(set(levels)) == 1
                  else "one pass more than its round's number")
        coarser = (values["global_step"].value is not None and values["global_rounds"].value)
        angles = values["angular_step"].value
        lines.append(line("refine", f"{refine}: each iteration searches the angles in "
                          f"{passes}, the step halved each time, all against its one "
                          "reference" + ("; a global round from its coarser grid as often as "
                                         "it takes to reach its own step" if coarser else ""),
                          "refine_levels"))
        stop = self.early_stop
        if stop is None:
            lines.append(line("early stop", "off: every iteration of every round is computed",
                              "early_stop"))
        else:
            text = stop.describe()
            if max(per_round) < 2:
                text += ("; with one iteration per round it never ends one early (give "
                         "iterations)")
            source = values["early_stop"].source
            if values["stop_patience"].value is not None:
                source += f"; patience: {values['stop_patience'].source}"
            lines.append(f"{'early stop':<12} {text}   ({source})")
        listed = [key for key in ("lowpass_angstrom", "lowpass_nyquist")
                  if values[key].value is not None]
        if listed:
            unit = " A" if listed[0] == "lowpass_angstrom" else " x Nyquist"
            lines.append(line("low-pass", " ".join(f"{one:g}" for one in values[listed[0]].value)
                              + unit + (", every round's" if len(values[listed[0]].value) == 1
                                        else ", round by round")
                              + ", in place of the schedule's", listed[0]))
        elif schedule == "coarse_to_fine":
            ends = []
            for end in ("first", "last"):
                kind, number = values[f"{end}_lowpass"].value
                ends.append(f"{number:g} x Nyquist" if kind == "nyquist" else f"{number:g} A")
            steps = "resolution" if values["lowpass_steps"].value == "angstrom" else "frequency"
            sources = [values[f"{end}_lowpass"].source for end in ("first", "last")]
            source = (sources[0] if sources[0] == sources[1] else
                      "rule" if all(one.startswith("rule") for one in sources) else
                      f"first: {sources[0]}; last: {sources[1]}")
            lines.append(f"{'low-pass':<12} {' -> '.join(ends)}, in equal steps of {steps}   "
                         f"({source})")
        lines.append(line("diameter", f"{values['diameter'].value:g} A", "diameter"))
        rounds = values["global_rounds"].value
        lines.append(line("global", (f"the first {rounds} round(s) over every orientation"
                                     if rounds else "none: every round searches a cone")
                          + (f", from a {values['global_step'].value:g} deg grid"
                             if rounds and values["global_step"].value else "")
                          + (", at the full box" if rounds and values["global_full_box"].value
                             else ""),
                          "global_rounds"))
        cone = values["cone_steps"].value
        lines.append(line("cones", f"{' '.join(f'{step:g}' for step in cone)} angular step(s) "
                          "wide; every step "
                          + ("as angular_step_deg gives it" if angles is not None
                             else "atan(resolution / diameter)"), "cone_steps"))
        if angles is not None:
            lines.append(line("steps", f"{' '.join(f'{one:g}' for one in angles)} deg, in "
                              "place of atan(resolution / diameter); each round refines "
                              "refine_levels times from it", "angular_step"))
        if values["mask_file"].value:
            lines.append(line("mask", f"{values['mask_file'].value}", "mask_file"))
        else:
            radius = values["mask_radius"].value
            lines.append(line("mask", "sphere of "
                              + ("the particle's radius + 3 px" if radius is None
                                 else f"{radius:g} px")
                              + f", {values['mask_edge'].value:g} px soft edge", "mask_radius"))
        if values["classification_mask_file"].value:
            lines.append(line("classes", "chosen under "
                              f"{values['classification_mask_file'].value}, the correlations "
                              "computed again after the search", "classification_mask_file"))
        limit = values["shift_limit"].value
        centres = values["shift_centre"].value
        where = ("the box centre" if centres is None or set(centres) == {"box"}
                 else "the shift each search starts from" if set(centres) == {"previous"}
                 else f"{' '.join(centres)} (box: the box centre; previous: the shift each "
                      "search starts from)")
        source = values["shift_limit"].source
        if centres is not None:
            source += f"; centre: {values['shift_centre'].source}"
        lines.append(f"{'shifts':<12} up to "
                     + (f"{limit:g}" if not isinstance(limit, list)
                        else " ".join(f"{one:g}" for one in limit))
                     + f" px from {where}   ({source})")
        for key, label, text in (
                ("highpass", "high-pass", "Fourier px of the particles' box"),
                ("inplane_range", "in-plane", "deg wide, in place of the cone's width"),
                ("inplane_step", "in-plane", "deg steps, in place of the round's angular step"),
                ("refine_factor", "refine by", "steps of the level before at each level; the "
                                               "step is halved whatever it is"),
                ("search_box", "search box", "px, the box each round searches at")):
            if values[key].value is not None:
                lines.append(line(label, " ".join(f"{one:g}" for one in values[key].value)
                                  + f" {text}", key))
        symmetries = values["symmetry"].value
        if symmetries is not None and set(symmetries) != {NO_SYMMETRY}:
            lines.append(line("sym", " ".join(symmetries)
                              + (" in every round" if len(symmetries) == 1 else " by round")
                              + ": each reference symmetrized before it is searched with; "
                              "the class averages are not", "symmetry"))
            offset = values["symmetry_axis_offset"].value
            if offset is not None and self.expansion is None:
                lines.append(line("axis", f"through the centre + ({offset[0]:g}, "
                                  f"{offset[1]:g}) px: every particle moved so that it lands "
                                  "on the box's z axis, as dynamo_mra_setup.m's axis_offset",
                                  "symmetry_axis_offset"))
        expansion = self.expansion
        if expansion is not None:
            text = expansion.describe()
            if "map" in self.seeds:
                text += f"; the map seed averaged over the {expansion.order} turns"
            lines.append(line("symmetry", text, "symmetry_expansion"))
        lines.append(line("antialias", "on" if values["antialias"].value else "off",
                          "antialias"))
        if self.from_run is None:
            lines.append(line("decoys", self.decoy_label or "none", "decoy_label"))
        else:
            lines.append(f"{'decoys':<12} those among the classes, as run {self.from_run} "
                         "read them")
        if box is not None and pixel_size is not None:
            how_many = f"{count:,} " if count is not None else ""
            if count is not None and expansion is not None:
                how_many += f"({count * expansion.order:,} copies) "
            lines.append(f"{'particles':<12} {how_many}at {pixel_size:g} A/px in a {box} px "
                         f"box (Nyquist {2 * pixel_size:g} A)")
            lows = self.lowpasses(pixel_size)
            if lows is not None:
                lines.append(f"{'':<12} low-pass {' '.join(f'{one:.2f}' for one in lows)} A")
            elif schedule == "coarse_to_fine":
                first, last = self.lowpass_angstrom(pixel_size)
                lines.append(f"{'':<12} low-pass {first:.2f} -> {last:.2f} A")
            try:
                rounds = self.rounds(box, pixel_size)
            except ValueError as error:
                lines.append(f"{'':<12} the setup would refuse it: {error}")
            else:
                lines += [f"{'':<12} {one.describe(number, box, pixel_size)}"
                          for number, one in enumerate(rounds, 1)]
        elif self.from_run is None:
            lines.append(f"{'particles':<12} not there yet: the job reads their pixel size "
                         "and box, and the low-pass in A follows from them")
        return lines


def _one_or_list(values: list[float]) -> float | list[float]:
    """One number when every round has the same, else the list."""
    numbers = [float(one) for one in values]
    return numbers[0] if len(set(numbers)) == 1 else numbers


class LaneMraError(ValueError):
    """[mra] that cannot be run, in words for the person."""


def config_sha256(text: str) -> str:
    """The lane file's digest, as scripts/submit_lanes.py journals it."""
    return hashlib.sha256(text.encode()).hexdigest()


def settings_of(cfg: dict[str, Any]) -> MraSettings:
    """[mra] of a lane config, checked; an empty one when it has none."""
    section = cfg.get(SECTION, {})
    if not isinstance(section, dict):
        raise LaneMraError(f"[{SECTION}] must be a table")
    try:
        return MraSettings.model_validate(section)
    except ValidationError as error:
        problems = []
        for item in error.errors():
            where = ".".join(str(part) for part in item["loc"])
            message = str(item["msg"]).removeprefix("Value error, ")
            problems.append(f"[{SECTION}] {where}: {message}" if where
                            else f"[{SECTION}] {message}")
        raise LaneMraError("; ".join(problems)) from None


def lane_mra(cfg: dict[str, Any]) -> LaneMra:
    """The lane's MRA: [mra] over the defaults, each value with its source."""

    settings = settings_of(cfg)
    lane = cfg.get("lane", {})
    label = lane.get("variant")
    if not isinstance(label, str) or not label:
        raise LaneMraError("[lane] variant is the particles' label, which the MRA reads")
    project = cfg.get("run", {}).get("project")
    if not isinstance(project, str) or not project:
        raise LaneMraError("[run] project is where the particles are and the run goes")
    pick = cfg.get("pick", {})

    def given(key: str, default: Any, rule: str) -> Value:
        value = getattr(settings, key)
        return Value(default, rule) if value is None else Value(value, "lane")

    def listed(key: str, rule: str, kind: Callable[[Any], Any] = float) -> Value:
        """A key that takes one value or one per round: None and the rule when not given,
        else always a list."""
        value = getattr(settings, key)
        if value is None:
            return Value(None, rule)
        return Value([kind(one) for one in (value if isinstance(value, list) else [value])],
                     "lane")

    schedule = given("schedule", "coarse_to_fine", "rule: coarse to fine")
    seeds = given("seeds", list(DEFAULT_SEEDS), "rule: subset, subset, noise")
    letters = "".join(SEED_LETTERS[kind] for kind in seeds.value)
    # An expanded run is another run than the plain one of the same particles.
    copies, copies_rule = ((f"-x{settings.symmetry_expansion}", "-x<symmetry_expansion>")
                           if settings.symmetry_expansion is not None else ("", ""))
    classes = settings.from_classes
    if classes is not None and not isinstance(classes, list):
        classes = [classes]
    if settings.from_run is None:
        name = given("name", f"{label}-{letters}{copies}",
                     f"rule: <[lane] variant>-<one letter per seed>{copies_rule}")
        start = Value(None, "rule: the picks' poses")
    else:
        name = given("name", f"{settings.from_run}-c{'_'.join(map(str, classes or []))}-{letters}"
                     f"{copies}",
                     f"rule: <from_run>-c<classes>-<one letter per seed>{copies_rule}")
        start = given("start_poses", START_POSES[0], "rule: the poses that iteration gave them")
    values = {
        "name": name,
        "from_run": Value(settings.from_run,
                          "lane" if settings.from_run else "rule: the lane's particles"),
        "from_classes": Value(classes, "lane" if classes else "rule: all of them"),
        "from_iteration": given("from_iteration", None, "rule: the run's last iteration"),
        "start_poses": start,
        "seeds": seeds,
        "subset": given("subset_particles", SUBSET, f"rule: {SUBSET} per seed"),
        "reference": given("reference", None, "rule: none"),
        "schedule": schedule,
    }
    for end, factor in (("first", FIRST_NYQUIST), ("last", LAST_NYQUIST)):
        nyquist = getattr(settings, f"{end}_lowpass_nyquist")
        angstrom = getattr(settings, f"{end}_lowpass_angstrom")
        if angstrom is not None:
            values[f"{end}_lowpass"] = Value(("angstrom", angstrom), "lane")
        elif nyquist is not None:
            values[f"{end}_lowpass"] = Value(("nyquist", nyquist), "lane")
        else:
            values[f"{end}_lowpass"] = Value(("nyquist", factor),
                                             f"rule: {factor:g} x the particles' Nyquist")
    diameter = settings.diameter_angstrom
    if diameter is None:
        diameter = pick.get("particle_diameter_angstrom")
        if not isinstance(diameter, (int, float)) or isinstance(diameter, bool) or diameter <= 0:
            raise LaneMraError("the MRA's diameter comes from [pick] particle_diameter_angstrom, "
                               "which is not a positive number; or give [mra] diameter_angstrom")
        values["diameter"] = Value(float(diameter), "[pick] particle_diameter_angstrom")
    else:
        values["diameter"] = Value(float(diameter), "lane")
    cone = settings.cone_steps
    values |= {
        "lowpass_steps": given("lowpass_steps", "angstrom", "rule: equal steps in A"),
        "global_rounds": given("global_rounds", GLOBAL_ROUNDS if schedule.value ==
                               "coarse_to_fine" else 0,
                               "rule: 2 global rounds, then cones" if schedule.value ==
                               "coarse_to_fine" else "rule: none for 'fixed'"),
        "global_step": given("global_step_deg", None, "rule: each round's own atan step"),
        # None when not given too: atan(resolution / diameter), as before this key.
        "angular_step": (Value(None, "rule: atan(resolution / diameter)")
                         if settings.angular_step_deg is None else
                         Value([float(one) for one in (settings.angular_step_deg
                                                       if isinstance(settings.angular_step_deg,
                                                                     list)
                                                       else [settings.angular_step_deg])],
                               "lane")),
        "global_full_box": given("global_full_box", False, "rule: shrunk to the round"),
        "cone_steps": (Value([float(CONE_STEPS)], "rule: 3 steps") if cone is None else
                       Value([float(step) for step in (cone if isinstance(cone, list)
                                                       else [cone])], "lane")),
        "antialias": given("antialias", False, "rule: off, as Dynamo"),
        # One number as before; a list only when it differs between rounds, so that a
        # run asked for with [4] compares as one asked for with 4.
        "shift_limit": given("shift_limit_px", SHIFT_LIMIT, f"rule: {SHIFT_LIMIT:g} px")
        if not isinstance(settings.shift_limit_px, list) else
        Value(_one_or_list(settings.shift_limit_px), "lane"),
        "mask_radius": given("mask_radius_px", None, "rule: the particle's radius + 3 px"),
        "mask_edge": given("mask_edge_px", MASK_EDGE, f"rule: {MASK_EDGE:g} px"),
        "mask_file": given("mask_file", None, "rule: the sphere"),
        "classification_mask_file": given("classification_mask_file", None,
                                          "rule: the alignment mask"),
        "decoy_label": given("decoy_label", None, "rule: none"),
        # None when not given, so a run asked for before these keys compares the same.
        "symmetry_expansion": given("symmetry_expansion", None, "rule: none"),
        "symmetry_axis_offset": given("symmetry_axis_offset_px", None,
                                      "rule: through the box centre"),
        # None when not given too: the schedule's own, as before these keys.
        "rounds": given("rounds", None, f"rule: the schedule's, {ROUNDS[schedule.value]}"),
        "iterations": (Value(None, f"rule: {ITERATIONS[schedule.value]} per round")
                       if settings.iterations is None else
                       Value([int(one) for one in (settings.iterations
                                                   if isinstance(settings.iterations, list)
                                                   else [settings.iterations])], "lane")),
        # None when not given too: off, as before these keys.
        # 'off' given is None too, the value of a run asked for before the key.
        "early_stop": (Value(None, "rule: off") if settings.early_stop is None
                       else Value(None, "lane") if settings.early_stop == "off"
                       else Value(settings.early_stop, "lane")),
        "stop_patience": given("stop_patience", None, f"rule: {PATIENCE}"),
        "refine_levels": (Value(None, f"rule: {REFINE_LEVELS}")
                          if settings.refine_levels is None else
                          Value([int(one) for one in (settings.refine_levels
                                                      if isinstance(settings.refine_levels, list)
                                                      else [settings.refine_levels])], "lane")),
        # The keys of 2026-12-15, Dynamo's per-round settings that dynamo_mra_setup.m
        # fixed: None when not given, so a run asked for before them compares the same.
        "lowpass_angstrom": listed("lowpass_angstrom", "rule: the schedule's low-passes"),
        "lowpass_nyquist": listed("lowpass_nyquist", "rule: the schedule's low-passes"),
        "highpass": listed("highpass_px", f"rule: {HIGHPASS:g} Fourier px"),
        "inplane_range": listed("inplane_range_deg",
                                "rule: the cone's width, 360 in a global round"),
        "inplane_step": listed("inplane_step_deg", "rule: the round's angular step"),
        "refine_factor": listed("refine_factor", f"rule: {REFINE_FACTOR:g}"),
        "search_box": listed("search_box_px", "rule: a global round at 2 x (its low-pass + 2) "
                             "Fourier px, a cone at the full box", int),
        "shift_centre": listed("shift_centre", "rule: the box centre", str),
        "symmetry": listed("symmetry", f"rule: {NO_SYMMETRY}, none", symmetry_name),
    }
    if values["lowpass_angstrom"].value is not None or values["lowpass_nyquist"].value is not None:
        for end in ("first", "last"):
            values[f"{end}_lowpass"] = Value(values[f"{end}_lowpass"].value,
                                             "not used: lowpass_* gives every round's")
    if values["decoy_label"].value == label:
        raise LaneMraError(f"[mra] decoy_label must differ from the particles' label, {label!r}")
    if values["global_full_box"].value and not values["global_rounds"].value:
        raise LaneMraError("[mra] global_full_box changes only global rounds; it needs "
                           "global_rounds")
    if values["antialias"].value and values["search_box"].value is None and (
            not values["global_rounds"].value or values["global_full_box"].value):
        raise LaneMraError("[mra] antialias changes only global rounds searched at a smaller "
                           "box: it needs global_rounds, without global_full_box")
    if schedule.value == "coarse_to_fine":
        first, last = values["first_lowpass"].value, values["last_lowpass"].value
        if first[0] == last[0] and not first[1] > last[1]:
            raise LaneMraError(f"[mra] the first round's low-pass ({first[1]:g}) must be "
                               f"coarser than the last's ({last[1]:g})")
    return LaneMra(settings=settings, project=project, label=label, values=values)


def existing_request(run: Path) -> dict[str, Any] | None:
    """What a run's plan.json says it was asked for by a lane, or None: no plan.json, or
    a run asked for some other way. Raises OSError/ValueError for an unreadable one."""
    plan = run / "plan.json"
    if not plan.is_file():
        return None
    record = json.loads(plan.read_text())
    request = (record.get("setup") or {}).get("request")
    return request if isinstance(request, dict) else None


def lane_template(project: Path, label: str, series: list[str] | tuple[str, ...]) -> Path | None:
    """The template the lane's picks were matched with, from its registry: the first
    series' with one under the label, for the report to draw. None when there is none."""
    from tomobear.artifacts import ArtifactRegistry
    from tomobear.models import ArtifactKind

    registry = ArtifactRegistry.load(project / "artifacts.json")
    templates = [artifact for artifact in registry.by_kind(ArtifactKind.TEMPLATE)
                 if artifact.variant == label]
    for name in series:
        for artifact in templates:
            if artifact.covers(name):
                return Path(artifact.path)
    return None


__all__ = ["CONE_STEPS", "DEFAULT_SEEDS", "FIRST_NYQUIST", "GLOBAL_ROUNDS", "LAST_NYQUIST",
           "MASK_EDGE", "SECTION", "STEP", "LaneMra", "LaneMraError", "MraSettings", "Value",
           "config_sha256", "existing_request", "lane_mra", "lane_template", "settings_of"]
