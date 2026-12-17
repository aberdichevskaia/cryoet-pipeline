"""The MRA setup without Dynamo: draws, mask and rounds as Dynamo's, and a plan the port runs.

The numbers below are Dynamo's own, taken on 2026-11-02 in Dynamo 1.1.511's runtime
on the Mac: MATLAB's draws after `rng(20261016)`, `dynamo_sphere`'s maps, and the
rounds scripts/dynamo_mra_setup.m printed for projects of the CZII export (box 48,
10.012 A/px), which scripts/compare_mra_setup.py then matched card for card.
"""

from dataclasses import replace
from pathlib import Path

import mrcfile
import numpy as np
import pytest
from test_dynamo_mra_project import BOX, _project
from test_symmetry_expansion import _asymmetric, _cc, _fourfold, _inside, _particles, _poses, _raw

from tomobear.backends.dynamo_search import SearchSettings, average_class
from tomobear.dynamo_mra_project import _particle, run_mra_project
from tomobear.mra_setup import (
    onto_axis,
    plan_from_export,
    search_rounds,
    seed_draws,
    soft_sphere,
)
from tomobear.reports.dynamo_project import read_dynamo_classification, read_table
from tomobear.symmetry_expansion import SymmetryExpansion

PIXEL = 10.0


def test_the_order_and_orientations_are_matlabs() -> None:
    # randperm(12), then rand(1, 3): the order sorts the first 12 draws, the
    # orientations start at the 13th.
    order, orientations, noise = seed_draws(12, 4, 2)
    assert list(order + 1) == [10, 5, 12, 11, 9, 1, 3, 8, 6, 2, 4, 7]
    np.testing.assert_allclose(orientations[:3, 0] / 360,
                               [0.61113715572241423, 0.4786219387760593, 0.76454941792238618],
                               rtol=1e-15)
    assert noise.shape == (3, 4, 4, 4)
    # randperm(2384), as RyR1's export, and the orientations after it.
    order, orientations, _ = seed_draws(2384, 2, 3)
    assert list(order[:8] + 1) == [1945, 2068, 1011, 1474, 1807, 1323, 1785, 1570]
    assert int(np.sum((order + 1) * np.arange(1, 2385))) == 3383952221
    np.testing.assert_allclose(orientations[[0, 1, -1]], [
        [290.08473076052212, 128.83835719736732, 163.40743978360305],
        [117.46632860550696, 119.82477280532916, 130.8274678883964],
        [270.71559595647221, 52.828878051679531, 187.29936384234671]], rtol=1e-14)


# dynamo_sphere(radius, box, (box + 1) / 2 * [1 1 1], edge): the sum and the count of
# nonzero voxels, and the line along x through the voxel past the centre.
SPHERES = [
    (5, 16, 2, 1304.47557914, 2008, [0.201019973, 0.553425014, 0.928365886] + [1] * 10
     + [0.928365886, 0.553425014, 0.201019973]),
    (4.5, 13, 3, 1391.06551695, 2093, [0.778800786, 0.972604454] + [1] * 9
     + [0.972604454, 0.778800786]),
    (6, 16, 0, 912, 912, [0, 0] + [1] * 12 + [0, 0]),
    (16, 52, 2, 23348.082557, 28120, [0] * 7 + [0.206092253, 0.563684344, 0.935809374]
     + [1] * 32 + [0.935809374, 0.563684344, 0.206092253] + [0] * 7),
    (7.3, 21, 2.5, 3621.65571934, 5449, [0.311486274, 0.629770398, 0.924594522] + [1] * 15
     + [0.924594522, 0.629770398, 0.311486274]),
]


@pytest.mark.parametrize("radius, box, edge, total, nonzero, line", SPHERES)
def test_the_mask_is_dynamos_sphere(radius, box, edge, total, nonzero, line) -> None:
    sphere = soft_sphere(radius, box, edge)
    assert sphere.dtype == np.float32 and sphere.shape == (box,) * 3
    assert float(sphere.astype(float).sum()) == pytest.approx(total, rel=1e-11)
    assert np.count_nonzero(sphere) == nonzero
    middle = box // 2
    np.testing.assert_allclose(sphere[middle, middle, :], line, atol=5e-10)


# What scripts/dynamo_mra_setup.m printed for these variables on the CZII export, with
# the cone rounds' refinement, which its printout and ours name since 2026-11-22.
CZII = (48, 10.0120000839)
ROUNDS = [
    ({"schedule": "coarse_to_fine", "global_rounds": 2}, [
        "round 1: 1 iteration(s), low-pass 12 px (40.0 A), every orientation, 360 deg in 7.9 deg "
        "steps refined 2 times by 2 to 2.0 deg, particles at 28 px of 48",
        "round 2: 1 iteration(s), low-pass 14 px (34.3 A), every orientation, 360 deg in 6.8 deg "
        "steps refined 2 times by 2 to 1.7 deg, particles at 32 px of 48",
        "round 3: 1 iteration(s), low-pass 16 px (30.0 A), "
        "cone and in-plane 17.7 deg in 5.9 deg steps refined 2 times by 2 to 1.5 deg",
        "round 4: 1 iteration(s), low-pass 18 px (26.7 A), "
        "cone and in-plane 15.9 deg in 5.3 deg steps refined 2 times by 2 to 1.3 deg",
        "round 5: 1 iteration(s), low-pass 22 px (21.8 A), "
        "cone and in-plane 12.9 deg in 4.3 deg steps refined 2 times by 2 to 1.1 deg",
    ]),
    ({"schedule": "coarse_to_fine", "lowpass_steps": "fourier", "first_lowpass": 80,
      "cone_steps": [5, 5, 3, 3, 3]}, [
        "round 1: 1 iteration(s), low-pass 6 px (80.1 A), "
        "cone and in-plane 77.0 deg in 15.4 deg steps refined 2 times by 2 to 3.9 deg",
        "round 2: 1 iteration(s), low-pass 10 px (48.1 A), "
        "cone and in-plane 47.0 deg in 9.4 deg steps refined 2 times by 2 to 2.4 deg",
        "round 3: 1 iteration(s), low-pass 14 px (34.3 A), "
        "cone and in-plane 20.4 deg in 6.8 deg steps refined 2 times by 2 to 1.7 deg",
        "round 4: 1 iteration(s), low-pass 18 px (26.7 A), "
        "cone and in-plane 15.9 deg in 5.3 deg steps refined 2 times by 2 to 1.3 deg",
        "round 5: 1 iteration(s), low-pass 22 px (21.8 A), "
        "cone and in-plane 12.9 deg in 4.3 deg steps refined 2 times by 2 to 1.1 deg",
    ]),
    ({"schedule": "fixed"}, [
        "round 1: 5 iteration(s), low-pass 16 px (30.0 A), "
        "cone and in-plane 15.0 deg in 5.0 deg steps refined 2 times by 2 to 1.2 deg",
    ]),
    ({"schedule": "coarse_to_fine", "global_rounds": 1, "global_step": 45}, [
        "round 1: 1 iteration(s), low-pass 12 px (40.0 A), every orientation, 360 deg in 45.0 deg "
        "steps refined 3 times by 2 to 5.6 deg, particles at 28 px of 48",
        "round 2: 1 iteration(s), low-pass 14 px (34.3 A), "
        "cone and in-plane 20.4 deg in 6.8 deg steps refined 2 times by 2 to 1.7 deg",
    ]),
    ({"schedule": "coarse_to_fine", "global_rounds": 1, "global_full_box": True,
      "diameter": 300}, [
        "round 1: 1 iteration(s), low-pass 12 px (40.0 A), every orientation, 360 deg in 7.6 deg "
        "steps refined 2 times by 2 to 1.9 deg, particles at 48 px of 48",
        "round 2: 1 iteration(s), low-pass 14 px (34.3 A), "
        "cone and in-plane 19.5 deg in 6.5 deg steps refined 2 times by 2 to 1.6 deg",
    ]),
]


@pytest.mark.parametrize("variables, printed", ROUNDS)
def test_the_rounds_are_the_ones_dynamos_setup_printed(variables, printed) -> None:
    rounds = search_rounds(*CZII, **variables)
    described = [r.describe(number, *CZII) for number, r in enumerate(rounds, 1)]
    assert described[:len(printed)] == printed


def test_ryr1_bin8_searches_as_its_dynamo_projects_did() -> None:
    # g2atan's variables: global rounds at 9.0 and 7.8 deg on 30 and 34 px of the 52
    # px box, as Dynamo's setup made them; three 4.9 deg steps are 14.7 deg exactly,
    # as a card held them.
    rounds = search_rounds(52, 13.44, schedule="coarse_to_fine", first_lowpass=53.76,
                           last_lowpass=29.4, diameter=340, global_rounds=2)
    assert [(r.step, r.dim, r.cone_range) for r in rounds[:2]] == [(9.0, 30, 360), (7.8, 34, 360)]
    assert rounds[-1].step == 4.9 and rounds[-1].cone_range == 14.7
    assert rounds[0].settings(52) == SearchSettings(
        cone_aperture=360, cone_sampling=9.0, inplane_range=360, inplane_sampling=9.0, refine=2,
        refine_factor=2, high=2, low=13, shift_limit=3, area_search_modus=1, dim=30)
    assert rounds[2].settings(52).dim == 0


def test_rounds_iterations_and_refine_levels_shape_the_schedule() -> None:
    # Given as the schedule's own, they change nothing.
    usual = search_rounds(*CZII, schedule="coarse_to_fine", global_rounds=2)
    assert search_rounds(*CZII, schedule="coarse_to_fine", global_rounds=2, rounds=5,
                         iterations=1, refine_levels=[2]) == usual
    assert search_rounds(*CZII, schedule="fixed", iterations=5, refine_levels=2) == \
        search_rounds(*CZII, schedule="fixed")
    # Eight rounds step from 40 to 22 A as five did, more finely; the last two run longer.
    rounds = search_rounds(*CZII, schedule="coarse_to_fine", global_rounds=2, rounds=8,
                           iterations=[1, 1, 1, 1, 1, 1, 2, 3], refine_levels=3)
    assert [r.low for r in rounds] == [12, 13, 14, 15, 16, 18, 20, 22]
    assert [r.iterations for r in rounds] == [1, 1, 1, 1, 1, 1, 2, 3]
    assert {r.refine for r in rounds} == {3}
    assert [r.is_global for r in rounds] == [True, True] + [False] * 6
    assert rounds[-1].describe(8, *CZII) == (
        "round 8: 3 iteration(s), low-pass 22 px (21.8 A), "
        "cone and in-plane 12.9 deg in 4.3 deg steps refined 3 times by 2 to 0.5 deg")
    assert rounds[0].settings(CZII[0]).refine == 3
    # One level per round; a global round from a coarser grid refines at least as often
    # as it takes to reach its own step (45 -> 7.9 deg: 3 times).
    rounds = search_rounds(*CZII, schedule="coarse_to_fine", global_rounds=1, global_step=45,
                           refine_levels=[1, 0, 0, 1, 4])
    assert [r.refine for r in rounds] == [3, 0, 0, 1, 4]
    assert search_rounds(*CZII, schedule="coarse_to_fine", global_rounds=1, global_step=45,
                         refine_levels=4)[0].refine == 4
    # 'fixed' is one band: more of it is more iterations, and fewer refinements are coarser.
    fixed = search_rounds(*CZII, schedule="fixed", iterations=8, refine_levels=0)
    assert [(r.iterations, r.low, r.refine) for r in fixed] == [(8, 16, 0)]


def test_angular_steps_replace_the_atan_step_and_refine_from_it() -> None:
    # A colleague's de novo search, 8 December 2026, on RyR1 at bin8: 360 deg in 18 deg
    # steps then 9, cones of 16 and 14 deg in 8 and 7 deg steps then 4 and 3.5.
    rounds = search_rounds(52, 13.44, schedule="coarse_to_fine", first_lowpass=50,
                           last_lowpass=30, diameter=340, global_rounds=1, rounds=3,
                           refine_levels=1, cone_steps=[2], angular_steps=[18, 8, 7])
    assert [(r.low, r.step, r.sampling, r.cone_range, r.refine, r.is_global)
            for r in rounds] == [(14, 18.0, 18.0, 360.0, 1, True),
                                 (17, 8.0, 8.0, 16.0, 1, False),
                                 (23, 7.0, 7.0, 14.0, 1, False)]
    assert rounds[0].describe(1, 52, 13.44).endswith(
        "360 deg in 18.0 deg steps refined 1 times by 2 to 9.0 deg, particles at 32 px of 52")
    assert rounds[2].describe(3, 52, 13.44).endswith(
        "cone and in-plane 14.0 deg in 7.0 deg steps refined 1 times by 2 to 3.5 deg")
    # Without them, the global round's 18 deg grid is refined down to its atan step.
    atan = search_rounds(52, 13.44, schedule="coarse_to_fine", first_lowpass=50,
                         last_lowpass=30, diameter=340, global_rounds=1, rounds=3,
                         refine_levels=1, cone_steps=[2], global_step=18)
    assert [(r.step, r.refine) for r in atan] == [(8.4, 2), (6.9, 1), (5.1, 1)]
    # One number holds for every round, and only the steps change.
    usual = search_rounds(*CZII, schedule="coarse_to_fine", global_rounds=2)
    five = search_rounds(*CZII, schedule="coarse_to_fine", global_rounds=2, angular_steps=[5])
    assert {r.step for r in five} == {r.sampling for r in five} == {5.0}
    assert [(r.low, r.dim, r.refine) for r in five] == [(r.low, r.dim, r.refine) for r in usual]
    assert [r.cone_range for r in five] == [360.0, 360.0, 15.0, 15.0, 15.0]


@pytest.mark.parametrize("shape, refusal", [
    ({"schedule": "coarse_to_fine", "angular_steps": [5, 4]}, r"one per round \(5 rounds\)"),
    ({"schedule": "coarse_to_fine", "angular_steps": [0]}, "above 0 and at most 180"),
    ({"schedule": "coarse_to_fine", "global_rounds": 1, "global_step": 18,
      "angular_steps": [9]}, "leave out global_step"),
    ({"schedule": "fixed", "rounds": 2}, "one band in one round, not 2"),
    ({"schedule": "coarse_to_fine", "rounds": 1}, "at least 2 rounds"),
    ({"schedule": "coarse_to_fine", "rounds": 0}, "whole number above 0"),
    ({"schedule": "coarse_to_fine", "rounds": True}, "whole number above 0"),
    ({"schedule": "coarse_to_fine", "iterations": 0}, "iterations must be at least 1"),
    ({"schedule": "coarse_to_fine", "iterations": 1.5}, "iterations must be a whole number"),
    ({"schedule": "coarse_to_fine", "iterations": [1, 2]}, r"one per round \(5 rounds\)"),
    ({"schedule": "coarse_to_fine", "rounds": 3, "iterations": [1, 1, 1, 1, 1]},
     r"one per round \(3 rounds\)"),
    ({"schedule": "coarse_to_fine", "refine_levels": [-1]}, "at least 0"),
    ({"schedule": "coarse_to_fine", "rounds": 3, "cone_steps": [3, 3, 3, 3, 3]},
     r"one per round \(3 rounds\)"),
    ({"schedule": "coarse_to_fine", "rounds": 3, "global_rounds": 4}, "schedule's 3 rounds"),
])
def test_a_schedule_of_impossible_shape_is_refused(shape, refusal) -> None:
    with pytest.raises(ValueError, match=refusal):
        search_rounds(*CZII, **shape)


def _export(root: Path) -> Path:
    """Twelve particles (two phantoms) and their initial.tbl, as scripts/export_dynamo.py
    lays an export out: 42 columns, the pixel size in column 36."""

    _project(root)
    table = read_table(root / "mra_t" / "results" / "ite_0001" / "starting_values"
                       / "starting_table_ref_001_ite_0001.tbl")
    table = np.pad(table, ((0, 0), (0, 42 - table.shape[1])))
    table[:, 3:6] = np.random.default_rng(7).uniform(-0.6, 0.6, size=(len(table), 3))
    table[:, 6:9] += 1 / 3  # digits a five-digit table would lose
    table[:, 33], table[:, 35] = 1, PIXEL
    (root / "initial.tbl").write_text(
        "\n".join(" ".join(f"{value:.12g}" for value in row) for row in table) + "\n")
    return root


# A search the 16 px box holds: the fixed card's band reaches 16 Fourier px, twice
# its Nyquist.
SCHEDULE = {"schedule": "coarse_to_fine", "first_lowpass": 50.0, "last_lowpass": 22.0}


def _plan(export: Path, **changes):
    options = {"seeds": ["subset", "blob", "noise"], "subset": 4, "mask_radius": 5,
               "log": lambda _: None, **SCHEDULE, **changes}
    return plan_from_export(export, **options)


def test_the_plan_is_made_from_the_export_as_dynamos_setup_made_it(tmp_path: Path) -> None:
    export = _export(tmp_path)
    plan = _plan(export)
    exported = read_table(export / "initial.tbl")
    order, orientations, noise = seed_draws(12, BOX, 3)

    # The starting table keeps the export's digits.
    np.testing.assert_array_equal(plan.table, exported)
    np.testing.assert_array_equal(plan.soft_mask, soft_sphere(5, BOX, 2).astype(float))
    # Channel 1 averages the first 4 of the order at their poses, channel 2 the next 4
    # at random orientations; channel 3 is the setup's noise.
    for channel, angles in ((1, exported[:, 6:9]), (2, orientations)):
        members = np.sort(order[(channel - 1) * 4:channel * 4])
        expected = average_class(
            [_particle(export / "particles", int(tag)) for tag in exported[members, 0]],
            angles[members], exported[members, 3:6],
            [tuple(row) for row in exported[members, 13:15]], plan.soft_mask, fmin=1).average
        np.testing.assert_array_equal(plan.references[channel],
                                      expected.astype(np.float32).astype(float))
    np.testing.assert_array_equal(plan.references[3], noise[2].astype(np.float32).astype(float))
    groups = dict(plan.seed_groups.tolist())
    assert sorted(tag for tag, channel in groups.items() if channel == 1) == sorted(
        int(exported[index, 0]) for index in order[:4])
    assert plan.reference_notes == ["1 subset 4", "2 blob 4", "3 noise 0"]
    rounds = search_rounds(BOX, PIXEL, **SCHEDULE)
    assert [r.low for r in rounds] == [3, 4, 4, 6, 7]
    assert plan.settings == [r.settings(BOX) for r in rounds]
    assert plan.mra == [True] * 5
    assert plan.setup["variables"]["seeds"] == ["subset", "blob", "noise"]
    assert plan.setup["variables"]["mask_radius_px"] == 5.0
    assert plan.setup["files"]["export"] == str(export.resolve())
    # Seeds averaged on threads are the same seeds, and the same setup.
    threaded = _plan(export, workers=3)
    for channel in plan.references:
        np.testing.assert_array_equal(threaded.references[channel], plan.references[channel])
    assert threaded.setup == plan.setup


def test_the_run_keeps_its_setup_and_carries_on_from_the_plan_made_again(tmp_path: Path) -> None:
    export = _export(tmp_path)
    plan = replace(_plan(export), settings=_plan(export).settings[:1])
    out = export / "mra_x_port"
    run_mra_project(plan, out, log=lambda _: None)
    assert '"schedule": "coarse_to_fine"' in (out / "settings" / "setup.json").read_text()
    manifest = (export / "mra_x_port_seeds" / "seed_manifest.txt").read_text().splitlines()
    assert len(manifest) == 12 and sum(line.split()[1] != "0" for line in manifest) == 8
    run = read_dynamo_classification(out, compute_initial_average=False)
    assert run.reference_notes == {1: "average of 4 random particles at their starting poses",
                                   2: "average of 4 random particles at random orientations",
                                   3: "white noise"}

    # Submitted again, the plan is made again and must come out as the run's.
    lines: list[str] = []
    again = replace(_plan(export), settings=_plan(export).settings[:1])
    run_mra_project(again, out, log=lines.append, resume=True)
    assert lines == ["mra_x_port: all 1 iterations finished before; nothing to compute"]
    other = replace(_plan(export, mask_radius=4), settings=_plan(export).settings[:1])
    with pytest.raises(ValueError, match=r"another plan .*\(seeds; mask\)"):
        run_mra_project(other, out, log=lambda _: None, resume=True)


@pytest.mark.parametrize("changes, refusal", [
    ({"seeds": ["subset"]}, "at least two"),
    ({"seeds": ["map"]}, "reference_file"),
    ({"subset": 7}, "12 particles cannot give 2 disjoint subsets of 7"),
    ({"mask_radius": 7}, "does not fit the 16 px box"),
    ({"global_full_box": True}, "give global_rounds too"),
    ({"schedule": "fixed"}, r"16 Fourier px, is not between .* Nyquist \(8 px\)"),
    ({"first_lowpass": 80, "last_lowpass": 40}, "2 Fourier px, is not between the high-pass"),
    ({"last_lowpass": 15}, r"Nyquist \(20.0 A\)"),
    ({"cone_steps": [3, 3]}, "one per round"),
])
def test_what_dynamos_setup_refused_or_the_port_does_not_model_is_refused(
    tmp_path: Path, changes, refusal,
) -> None:
    export = _export(tmp_path)
    with pytest.raises(ValueError, match=refusal):
        _plan(export, **changes)


def test_a_global_round_at_a_dim_that_divides_the_box_is_refused() -> None:
    # Low-pass 10 px of a 48 px box: dim 24, which Dynamo would reach by binning.
    with pytest.raises(ValueError, match="round 1 would search at dim 24 of the 48 px box"):
        search_rounds(48, 10.012, schedule="coarse_to_fine", first_lowpass=48, global_rounds=1)


def test_anti_aliased_global_rounds_shrink_maps_themselves() -> None:
    # RyR1 at bin4, 53.76 to 17.5 A: round 2's dim 34 divides the 102 px box.
    variables = {"schedule": "coarse_to_fine", "first_lowpass": 53.76, "last_lowpass": 17.5,
                 "diameter": 340, "global_rounds": 2}
    with pytest.raises(ValueError, match="round 2 would search at dim 34 of the 102 px box"):
        search_rounds(102, 6.72, **variables)
    rounds = search_rounds(102, 6.72, **variables, antialias=True)
    assert [(r.low, r.dim, r.antialias) for r in rounds] == [
        (13, 30, True), (15, 34, True), (19, 102, False), (26, 102, False), (39, 102, False)]
    assert [r.settings(102).antialias for r in rounds] == [True, True, False, False, False]
    assert "low-passed to its Nyquist first" in rounds[0].describe(1, 102, 6.72)
    # A global round at the full box shrinks nothing, so nothing is anti-aliased.
    full = search_rounds(102, 6.72, **variables, global_full_box=True, antialias=True)
    assert not any(r.antialias for r in full)


def test_antialias_reaches_only_the_shrunk_rounds_and_not_the_setup(tmp_path: Path) -> None:
    export = _export(tmp_path)
    usual = _plan(export, global_rounds=1)
    anti_aliased = _plan(export, global_rounds=1, antialias=True)
    assert [s.antialias for s in anti_aliased.settings] == [s.dim > 0 for s in usual.settings]
    assert any(s.antialias for s in anti_aliased.settings)
    assert anti_aliased.setup == usual.setup
    for channel, reference in usual.references.items():
        np.testing.assert_array_equal(anti_aliased.references[channel], reference)
    for wrong in ({}, {"global_rounds": 1, "global_full_box": True}):
        with pytest.raises(ValueError, match="antialias changes only global rounds"):
            _plan(export, antialias=True, **wrong)


def test_a_table_with_another_wedge_type_is_refused(tmp_path: Path) -> None:
    export = _export(tmp_path)
    table = read_table(export / "initial.tbl")
    table[3, 12] = 3
    (export / "initial.tbl").write_text(
        "\n".join(" ".join(f"{value:.12g}" for value in row) for row in table) + "\n")
    with pytest.raises(ValueError, match="ftype 1"):
        _plan(export)


def test_the_schedules_shape_reaches_only_the_search(tmp_path: Path) -> None:
    export = _export(tmp_path)
    usual = _plan(export)
    shaped = _plan(export, rounds=3, iterations=[1, 1, 2], refine_levels=[1, 0, 0])
    assert [(s.low, s.refine) for s in shaped.settings] == [(3.0, 1), (4.0, 0), (7.0, 0),
                                                            (7.0, 0)]
    assert shaped.mra == [True] * 4 and len(shaped.cards) == 4
    assert [r["iterations"] for r in shaped.setup["derived"]["rounds"]] == [1, 1, 2]
    # The setup's results do not depend on them: its variables, seeds and mask stay.
    assert shaped.setup["variables"] == usual.setup["variables"]
    for channel, reference in usual.references.items():
        np.testing.assert_array_equal(shaped.references[channel], reference)
    np.testing.assert_array_equal(shaped.soft_mask, usual.soft_mask)
    with pytest.raises(ValueError, match=r"one per round \(3 rounds\)"):
        _plan(export, rounds=3, cone_steps=[3, 3, 3, 3, 3])
    with pytest.raises(ValueError, match=r"rounds \(3 for coarse_to_fine\)"):
        _plan(export, rounds=3, global_rounds=4)
    with pytest.raises(ValueError, match="one band in one round"):
        _plan(export, schedule="fixed", rounds=2)


def test_angular_steps_are_a_variable_only_when_given(tmp_path: Path) -> None:
    export = _export(tmp_path)
    usual = _plan(export, global_rounds=1)
    assert "angular_step_deg" not in usual.setup["variables"]
    stepped = _plan(export, global_rounds=1, angular_steps=[20, 9, 8, 7, 6], refine_levels=1)
    assert stepped.setup["variables"] == {**usual.setup["variables"],
                                          "angular_step_deg": [20.0, 9.0, 8.0, 7.0, 6.0]}
    assert [(s.cone_sampling, s.refine) for s in stepped.settings] == [
        (20.0, 1), (9.0, 1), (8.0, 1), (7.0, 1), (6.0, 1)]
    for channel, reference in usual.references.items():
        np.testing.assert_array_equal(stepped.references[channel], reference)
    # Refused before the particles are read.
    with pytest.raises(ValueError, match="leave out global_step"):
        _plan(export, global_rounds=1, global_step=30, angular_steps=[9])


def test_the_shift_limit_reaches_every_round_and_only_the_search(tmp_path: Path) -> None:
    export = _export(tmp_path)
    usual, narrow = _plan(export), _plan(export, shift_limit=2)
    assert {settings.shift_limit for settings in usual.settings} == {3.0}
    assert {settings.shift_limit for settings in narrow.settings} == {2.0}
    assert {settings.area_search_modus for settings in narrow.settings} == {1}
    assert {card["area_search"] for card in narrow.cards} == {"2 2 2"}
    # The setup's results do not depend on it: its variables, seeds and mask stay.
    assert narrow.setup["variables"] == usual.setup["variables"]
    for channel, reference in usual.references.items():
        np.testing.assert_array_equal(narrow.references[channel], reference)
    for wrong in (0, 8):
        with pytest.raises(ValueError, match="shift_limit must be above 0 and below half"):
            _plan(export, shift_limit=wrong)


def test_dynamos_round_settings_reach_the_search_round_by_round() -> None:
    # What Dynamo sets in every round and dynamo_mra_setup.m fixed (2026-12-15): one
    # value for every round or one per round.
    rounds = search_rounds(*CZII, schedule="coarse_to_fine", global_rounds=1,
                           lowpass=[45, 40, 30, 25, 22], highpass=[1, 2, 2, 3, 3],
                           inplane_range=[360, 30, 20, 20, 0], inplane_step=4,
                           refine_factor=1.5, search_box=[28, 48, 48, 40, 48])
    found = [r.settings(48, limit, centre) for r, limit, centre in zip(
        rounds, [4, 3, 3, 2, 2], ["box", "box", "previous", "previous", "previous"],
        strict=True)]
    # 480.6 A of box over each low-pass, rounded as MATLAB rounds.
    assert [s.low for s in found] == [11, 12, 16, 19, 22]
    assert [s.high for s in found] == [1, 2, 2, 3, 3]
    assert [s.inplane_range for s in found] == [360, 30, 20, 20, 0]
    assert {s.inplane_sampling for s in found} == {4}
    assert {s.refine_factor for s in found} == {1.5}
    assert [s.dim for s in found] == [28, 0, 0, 40, 0]
    assert [(s.shift_limit, s.area_search_modus) for s in found] == [
        (4, 1), (3, 1), (3, 2), (2, 2), (2, 2)]
    # The cone stays the schedule's: three of each round's atan step, from its low-pass.
    assert found[0].cone_aperture == 360
    assert [s.cone_aperture for s in found[1:]] == pytest.approx([3 * r.step for r in rounds[1:]])
    assert rounds[3].describe(4, *CZII) == (
        "round 4: 1 iteration(s), high-pass 3 px, low-pass 19 px (25.3 A), cone 15.0 deg in "
        "5.0 deg steps refined 2 times by 2 to 1.2 deg, particles at 40 px of 48; in-plane "
        "20.0 deg in 4.0 deg steps refined to 1.0 deg; each level searches 1.5 steps of the "
        "level before")
    assert rounds[4].describe(5, *CZII).endswith("; no in-plane turn; each level searches 1.5 "
                                                 "steps of the level before")
    # Left out, every round as before.
    assert search_rounds(*CZII, schedule="coarse_to_fine", global_rounds=1, highpass=None,
                         inplane_range=None, refine_factor=None) == search_rounds(
        *CZII, schedule="coarse_to_fine", global_rounds=1)


def test_the_fixed_schedule_takes_a_low_pass_a_step_and_a_closed_cone() -> None:
    (usual,) = search_rounds(*CZII, schedule="fixed")
    assert (usual.low, usual.step, usual.cone_range) == (16, 5.0, 15.0)
    (given,) = search_rounds(*CZII, schedule="fixed", lowpass=40, angular_steps=[4])
    assert (given.low, given.step, given.cone_range) == (12, 4.0, 12.0)
    # No cone: the axis stays and the particle turns about it, as far as given.
    (axis,) = search_rounds(*CZII, schedule="fixed", cone_steps=[0], inplane_range=30)
    settings = axis.settings(48)
    assert (settings.cone_aperture, settings.inplane_range) == (0, 30)
    assert "no cone: each particle keeps its axis; in-plane 30.0 deg" in axis.describe(1, *CZII)
    (still,) = search_rounds(*CZII, schedule="fixed", cone_steps=[0])
    assert still.settings(48).inplane_range == 0
    assert "no angular search" in still.describe(1, *CZII)


@pytest.mark.parametrize("given, refusal", [
    ({"lowpass": [40, 30]}, r"one per round \(5 rounds\)"),
    ({"lowpass": 0}, "above 0 A"),
    ({"lowpass": 15}, "Nyquist"),
    ({"lowpass": 40, "highpass": 12}, "between the high-pass"),
    ({"highpass": 0}, "between the high-pass"),
    ({"highpass": True}, "highpass takes Fourier px"),
    ({"inplane_range": 400}, "from 0 to 360"),
    ({"inplane_step": 0}, "above 0 and at most 180"),
    ({"refine_factor": 0}, "refine_factor must be above 0"),
    ({"search_box": 30.5}, "search_box takes whole px"),
    ({"search_box": 50}, "at most the particles' 48 px box"),
    ({"search_box": 24}, "which divides it"),
    ({"search_box": 40, "global_rounds": 1, "global_full_box": True},
     "leave out global_full_box"),
])
def test_dynamos_round_settings_out_of_range_are_refused(given, refusal) -> None:
    with pytest.raises(ValueError, match=refusal):
        search_rounds(*CZII, schedule="coarse_to_fine", **given)


def test_a_low_pass_list_is_a_variable_and_the_rest_reach_only_the_search(
        tmp_path: Path) -> None:
    export = _export(tmp_path)
    usual = _plan(export)
    assert "lowpass_angstrom" not in usual.setup["variables"]
    assert not {"high_px", "refine_factor", "inplane_range_deg"} & {
        key for one in usual.setup["derived"]["rounds"] for key in one}
    # The low-passes replace first to last, which the variables then leave empty.
    listed = _plan(export, lowpass=[50, 40, 30, 25, 22])
    assert listed.setup["variables"] == {
        **usual.setup["variables"], "first_lowpass_angstrom": None,
        "last_lowpass_angstrom": None, "lowpass_steps": None,
        "lowpass_angstrom": [50.0, 40.0, 30.0, 25.0, 22.0]}
    assert [s.low for s in listed.settings] == [3, 4, 5, 6, 7]
    # The rest change the search and not the setup's results.
    searched = _plan(export, highpass=1, inplane_step=3, refine_factor=1.5,
                     shift_limit=[3, 3, 2, 2, 2], shift_centre="previous")
    assert searched.setup["variables"] == usual.setup["variables"]
    for channel, reference in usual.references.items():
        np.testing.assert_array_equal(searched.references[channel], reference)
    assert {(s.high, s.inplane_sampling, s.refine_factor, s.area_search_modus)
            for s in searched.settings} == {(1.0, 3.0, 1.5, 2)}
    assert [s.shift_limit for s in searched.settings] == [3, 3, 2, 2, 2]
    assert [card["area_search"] for card in searched.cards] == ["3 3 3"] * 2 + ["2 2 2"] * 3
    assert {(card["high"], card["inplane_sampling"], card["refine_factor"],
             card["area_search_modus"]) for card in searched.cards} == {("1", "3", "1.5", "2")}
    assert {(one["high_px"], one["inplane_sampling_deg"], one["refine_factor"])
            for one in searched.setup["derived"]["rounds"]} == {(1.0, 3.0, 1.5)}
    with pytest.raises(ValueError, match="shift_centre is 'box'"):
        _plan(export, shift_centre="particle")
    with pytest.raises(ValueError, match=r"one per round \(5 rounds\)"):
        _plan(export, shift_limit=[3, 2])


def _write_mrc(path: Path, volume: np.ndarray) -> Path:
    with mrcfile.new(path, overwrite=True) as handle:
        handle.set_data(volume.astype(np.float32))
    return path


def test_a_classification_mask_is_the_plans_and_the_setups_only_when_it_is_another(
        tmp_path: Path) -> None:
    export = _export(tmp_path)
    block = np.zeros((BOX,) * 3)
    block[3:11, 5:13, 2:9] = 1
    path = _write_mrc(tmp_path / "block.mrc", block)
    plan = _plan(export, classification_mask_file=path)
    np.testing.assert_array_equal(plan.classification_mask, block)
    assert plan.setup["files"]["classification_mask_file"] == str(path.resolve())
    np.testing.assert_array_equal(plan.soft_mask, soft_sphere(5, BOX, 2).astype(float))
    assert _plan(export).classification_mask is None
    assert "classification_mask_file" not in _plan(export).setup["files"]
    # The alignment mask again: Dynamo's plugin then classifies by the search's CC.
    same = _write_mrc(tmp_path / "same.mrc", soft_sphere(5, BOX, 2))
    assert _plan(export, classification_mask_file=same).classification_mask is None


@pytest.mark.parametrize("volume, seeds, refusal", [
    (None, ["subset", "blob", "noise"], "no classification_mask_file"),
    (np.ones((BOX,) * 3), ["map"], "chooses between channels"),
    (np.ones((BOX + 2,) * 3), ["subset", "blob", "noise"], f"is not a {BOX} px box"),
    (np.zeros((BOX,) * 3), ["subset", "blob", "noise"], "is 0 everywhere"),
])
def test_a_classification_mask_that_cannot_classify_is_refused(
        tmp_path: Path, volume, seeds, refusal) -> None:
    export = _export(tmp_path)
    path = tmp_path / "cmask.mrc"
    if volume is not None:
        _write_mrc(path, volume)
    reference = _write_mrc(tmp_path / "map.mrc", np.ones((BOX,) * 3))
    extra = {"reference_file": reference} if seeds == ["map"] else {}
    with pytest.raises(ValueError, match=refusal):
        _plan(export, seeds=seeds, classification_mask_file=path, **extra)


def test_a_symmetry_reaches_each_iterations_card_and_a_run_of_another_is_another_plan(
        tmp_path: Path) -> None:
    export = _export(tmp_path)
    assert _plan(export).symmetry is None
    lines: list[str] = []
    plan = _plan(export, symmetry="C4", log=lines.append)
    count = len(plan.settings)
    assert plan.symmetry == ["c4"] * count
    assert [card["sym"] for card in plan.cards] == ["c4"] * count
    assert any(line.startswith("symmetry: c4 in every round") for line in lines)
    per_round = ["c1"] * (count - 1) + ["c3"]
    stepped = _plan(export, symmetry=per_round)
    assert stepped.symmetry == per_round and stepped.cards[-1]["sym"] == "c3"
    for given, refusal in (("d2", "dihedral"), (["c2", "c2"], "one per round")):
        with pytest.raises(ValueError, match=refusal):
            _plan(export, symmetry=given)

    def first(made):
        return replace(made, settings=made.settings[:1],
                       symmetry=None if made.symmetry is None else made.symmetry[:1])

    out = export / "mra_x_port"
    run_mra_project(first(plan), out, log=lambda _: None)
    assert (out / "results" / "ite_0001" / "averages"
            / "fmask_average_ref_001_ite_0001.em").exists()
    with pytest.raises(ValueError, match=r"another plan .*\(iteration 1's sym\)"):
        run_mra_project(first(_plan(export, symmetry="c2")), out, log=lambda _: None,
                        resume=True)


def test_a_helical_round_is_searched_at_the_particles_box_and_averages_copies(
        tmp_path: Path) -> None:
    # Dynamo takes the rise in px of the box it symmetrizes: the search box for the
    # search, the particles' for the classification CCs. A global round searched at a
    # smaller box would make one rise two, so it is refused.
    export = _export(tmp_path)
    plan = _plan(export, symmetry="H[-40, 3, 3]")
    assert plan.symmetry == ["h[-40,3,3]"] * len(plan.settings)
    assert {card["sym"] for card in plan.cards} == {"h[-40,3,3]"}
    with pytest.raises(ValueError, match=r"round 1 is helical \(h\[-40,3,3\]\) and searched at"):
        _plan(export, symmetry="h[-40,3,3]", global_rounds=1)
    full = _plan(export, symmetry="h[-40,3,3]", global_rounds=1, global_full_box=True)
    assert full.cards[0]["sym"] == "h[-40,3,3]"
    # A rise too long for the box: Dynamo's default would average no copy at all.
    with pytest.raises(ValueError, match=r"averages 0 copies on the 16 px box"):
        _plan(export, symmetry="h[-40,30]")
    with pytest.raises(ValueError, match="fourth number"):
        _plan(export, symmetry="h[-40,3,3,6]")


def test_moving_onto_the_axis_brings_an_axis_off_the_centre_onto_the_box_s():
    """dynamo_mra_setup.m's axis_offset, checked by array turns and rolls, not by the
    resampling it moves the shifts for: particles of a map fourfold about the centre +
    (1, -2) average, at the moved shifts, to that map moved by -(1, -2, 1), fourfold about
    the z axis through voxel N / 2 that Dynamo's operators turn about."""
    offset = (1.0, -2.0, 1.0)
    symmetric = np.roll(_fourfold(_asymmetric()), (1, -2, 1), axis=(0, 1, 2))
    angles, shifts = _poses(12, 4)
    particles = _particles(symmetric, angles, shifts)
    inside = _inside(7.0)
    plain = _raw(particles, angles, shifts)
    moved = _raw(particles, angles, onto_axis(angles, shifts, offset))
    # The same map up to the average's normalization over its mask, which moves with it.
    assert _cc(moved, np.roll(plain, (-1, 2, -1), axis=(0, 1, 2)), inside) > 1 - 1e-9
    good = _cc(moved, _fourfold(moved), inside)
    assert good > 0.999
    # The test has power: unmoved, or moved the other way, the map is not fourfold about
    # the box's axis.
    assert _cc(plain, _fourfold(plain), inside) < good - 0.1
    away = _raw(particles, angles, onto_axis(angles, shifts, [-one for one in offset]))
    assert _cc(away, _fourfold(away), inside) < good - 0.1


def test_an_axis_offset_moves_the_starting_table_and_the_seeds_and_is_a_variable(
        tmp_path: Path) -> None:
    export = _export(tmp_path)
    exported = read_table(export / "initial.tbl")
    exported = exported[np.argsort(exported[:, 0], kind="stable")]
    plain = _plan(export, symmetry="c4")
    assert "axis_offset_px" not in plain.setup["variables"]
    lines: list[str] = []
    moved = _plan(export, symmetry="c4", axis_offset=[0.5, -0.25], log=lines.append)
    np.testing.assert_array_equal(
        moved.table[:, 3:6], onto_axis(exported[:, 6:9], exported[:, 3:6], [0.5, -0.25, 0.0]))
    np.testing.assert_array_equal(np.delete(moved.table, [3, 4, 5], axis=1),
                                  np.delete(plain.table, [3, 4, 5], axis=1))
    assert moved.setup["variables"]["axis_offset_px"] == [0.5, -0.25, 0.0]
    assert any(line.startswith("axis: every particle moved so that the axis through the "
                               "centre + (0.5, -0.25, 0) px") for line in lines)
    # The subset seed is averaged at the moved poses, as the setup averages it.
    assert not np.allclose(moved.references[1], plain.references[1])
    np.testing.assert_array_equal(moved.references[3], plain.references[3])  # noise
    # Nothing to move is no offset: the same plan as without it.
    still = _plan(export, symmetry="c4", axis_offset=[0, 0, 0])
    assert still.setup == plain.setup
    np.testing.assert_array_equal(still.table, plain.table)
    for given, refusal in (([0.5], "axis_offset is"), ([1, 2, 3, 4], "axis_offset is"),
                           ("ab", "axis_offset is")):
        with pytest.raises(ValueError, match=refusal):
            _plan(export, axis_offset=given)
    with pytest.raises(ValueError, match="an axis of its own"):
        _plan(export, axis_offset=[0.5, 0.5], symmetry_expansion=SymmetryExpansion(4))
