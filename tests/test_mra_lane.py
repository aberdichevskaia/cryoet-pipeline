"""A lane's MRA (docs/mra_in_lanes.md): the [mra] section's schema, the defaults the
lab's rules give it, what they come to for given particles, and what is refused."""

import sys
import tomllib
from pathlib import Path

import pytest

from tomobear.mra_lane import LaneMraError, MraSettings, lane_mra
from tomobear.mra_setup import SUBSET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_series  # noqa: E402


def _ryr1(mra: dict | None = None) -> dict:
    cfg = tomllib.loads((ROOT / "configs" / "lanes" / "ryr1-bin8.toml").read_text())
    if mra is not None:
        cfg["mra"] = mra
    return cfg


def test_the_lane_keys_are_the_schemas_fields():
    # run_series.py imports no package, so it lists them itself.
    assert run_series.LANE_KEYS["mra"] == frozenset(MraSettings.model_fields)


def test_the_defaults_give_the_rounds_of_the_run_that_agreed_with_dynamo():
    mra = lane_mra(_ryr1())
    assert mra.name == "bin8-ssn" and mra.label == "bin8" and mra.project == "outputs/ryr1"
    assert mra.seeds == ["subset", "subset", "noise"]
    # RyR1 at bin8: 52 px at 13.44 A. mra_pad_ssn_g2atan's rounds (53.76 -> 29.4 A, 2 global).
    rounds = mra.rounds(52, 13.44)
    assert [one.low for one in rounds] == [13, 15, 17, 20, 24]
    assert [one.dim for one in rounds] == [30, 34, 52, 52, 52]
    assert [one.is_global for one in rounds] == [True, True, False, False, False]
    assert [one.cone_range for one in rounds[2:]] == [20.7, 17.7, 14.7]  # three steps wide
    options = mra.options(13.44)
    assert options["first_lowpass"] == pytest.approx(53.76)
    assert options["last_lowpass"] == pytest.approx(1.1 * 26.88)
    assert (options["diameter"], options["global_rounds"], options["cone_steps"],
            options["antialias"], options["mask_radius"], options["mask_edge"],
            options["shift_limit"], options["subset"]) == (340.0, 2, [3.0], False, None, 2.0,
                                                           3.0, SUBSET)
    # The low-pass follows the particles' Nyquist: at bin4 the global rounds shrink the
    # box as little as at bin8.
    assert [one.dim for one in mra.rounds(102, 6.72)[:2]] == [56, 62]


def test_every_value_says_where_it_came_from():
    mra = lane_mra(_ryr1({"seeds": ["subset", "blob", "noise"], "first_lowpass_angstrom": 60.0}))
    sources = {key: value.source for key, value in mra.values.items()}
    assert sources["seeds"] == sources["first_lowpass"] == "lane"
    assert sources["diameter"] == "[pick] particle_diameter_angstrom"
    assert sources["last_lowpass"].startswith("rule") and sources["name"].startswith("rule")
    assert mra.name == "bin8-sbn"
    assert mra.lowpass_angstrom(13.44) == (60.0, pytest.approx(29.568))
    lines = "\n".join(mra.describe(52, 13.44, 2384))
    assert "60 A -> 1.1 x Nyquist" in lines and "2,384 at 13.44 A/px" in lines
    assert "first: lane; last: rule" in lines


def test_a_fixed_schedule_has_no_low_pass_and_no_global_round():
    mra = lane_mra(_ryr1({"schedule": "fixed"}))
    options = mra.options(13.44)
    assert options["global_rounds"] == 0 and "first_lowpass" not in options
    assert [one.low for one in mra.rounds(52, 13.44)] == [16]


def test_rounds_iterations_and_refine_levels_are_the_lanes_to_set():
    usual = lane_mra(_ryr1())
    # Left out, each is None, so a run asked for before these keys compares the same.
    assert [usual.values[key].value for key in ("rounds", "iterations", "refine_levels")] == \
        [None, None, None]
    assert usual.shape() == (5, [1] * 5, [2] * 5)
    lines = "\n".join(usual.describe(52, 13.44, 2384))
    assert "coarse_to_fine, 5 round(s)   (rule: coarse to fine)" in lines
    assert "1 per round, 5 in all" in lines and "(rule: 1 per round)" in lines
    assert "2: each iteration searches the angles in 3 passes" in lines

    mra = lane_mra(_ryr1({"rounds": 8, "iterations": [1, 1, 1, 1, 1, 1, 2, 3],
                          "refine_levels": 3}))
    assert mra.shape() == (8, [1, 1, 1, 1, 1, 1, 2, 3], [3] * 8)
    assert {mra.values[key].source for key in ("rounds", "iterations", "refine_levels")} == \
        {"lane"}
    options = mra.options(13.44)
    assert (options["rounds"], options["iterations"], options["refine_levels"]) == (
        8, [1, 1, 1, 1, 1, 1, 2, 3], [3])
    rounds = mra.rounds(52, 13.44)
    assert len(rounds) == 8 and [one.iterations for one in rounds[-2:]] == [2, 3]
    assert {one.refine for one in rounds} == {3}
    assert mra.setup_problems(52, 13.44, 2384) == []
    lines = "\n".join(mra.describe(52, 13.44, 2384))
    assert "coarse_to_fine, 8 round(s)   (rule: coarse to fine; rounds: lane)" in lines
    assert "1 1 1 1 1 1 2 3 in rounds 1 to 8, 11 in all" in lines
    assert "3: each iteration searches the angles in 4 passes" in lines
    # cone_steps has one width per round of the rounds asked for.
    three = lane_mra(_ryr1({"rounds": 3, "cone_steps": [5, 4, 3],
                            "global_rounds": 0})).rounds(52, 13.44)
    widths = zip([5, 4, 3], three, strict=True)
    assert [one.cone_range for one in three] == [round(width * one.step, 6)
                                                 for width, one in widths]
    resolved = mra.resolved(13.44)
    assert (resolved["rounds"], resolved["iterations"], resolved["refine_levels"]) == (
        8, [1, 1, 1, 1, 1, 1, 2, 3], [3])
    fixed = lane_mra(_ryr1({"schedule": "fixed", "iterations": 8}))
    assert fixed.shape() == (1, [8], [2]) and len(fixed.rounds(52, 13.44)) == 1


def test_angular_steps_are_the_lanes_to_set():
    usual = lane_mra(_ryr1())
    # Left out, None: a run asked for before the key compares the same.
    assert usual.values["angular_step"].value is None
    assert usual.resolved(13.44)["angular_step"] is None
    assert usual.options(13.44)["angular_steps"] is None
    lines = usual.describe(52, 13.44, 2384)
    assert not any(one.startswith("steps") for one in lines)
    assert any("every step atan(resolution / diameter)" in one for one in lines)
    # A colleague's de novo search, 8 December 2026.
    mra = lane_mra(_ryr1({"rounds": 3, "first_lowpass_angstrom": 50.0,
                          "last_lowpass_angstrom": 30.0, "global_rounds": 1,
                          "angular_step_deg": [18, 8, 7], "refine_levels": 1,
                          "cone_steps": 2}))
    assert mra.values["angular_step"].value == [18.0, 8.0, 7.0]
    assert mra.values["angular_step"].source == "lane"
    assert mra.resolved(13.44)["angular_step"] == [18.0, 8.0, 7.0]
    rounds = mra.rounds(52, 13.44)
    assert [(one.sampling, one.cone_range, one.refine) for one in rounds] == [
        (18.0, 360.0, 1), (8.0, 16.0, 1), (7.0, 14.0, 1)]
    assert mra.setup_problems(52, 13.44, 2384) == []
    lines = "\n".join(mra.describe(52, 13.44, 2384))
    assert "steps        18 8 7 deg, in place of atan(resolution / diameter)" in lines
    assert "every step as angular_step_deg gives it" in lines
    assert "coarser grid" not in lines
    assert "360 deg in 18.0 deg steps refined 1 times by 2 to 9.0 deg" in lines
    # One number for every round.
    assert {one.sampling for one in lane_mra(_ryr1({"angular_step_deg": 6})).rounds(52, 13.44)} \
        == {6.0}


def test_dynamos_round_settings_are_the_lanes_to_set():
    usual = lane_mra(_ryr1())
    # Left out, None: a run asked for before the keys compares the same.
    resolved = usual.resolved(13.44)
    assert {key: resolved[key] for key in (
        "lowpass_angstrom", "lowpass_nyquist", "highpass", "inplane_range", "inplane_step",
        "refine_factor", "search_box", "shift_centre")} == dict.fromkeys((
            "lowpass_angstrom", "lowpass_nyquist", "highpass", "inplane_range", "inplane_step",
            "refine_factor", "search_box", "shift_centre"))
    assert not any(one.startswith(("high-pass", "in-plane", "refine by", "search box"))
                   for one in usual.describe(52, 13.44, 2384))
    mra = lane_mra(_ryr1({"lowpass_angstrom": [60, 45, 35, 30, 27], "highpass_px": 3,
                          "inplane_range_deg": [360, 360, 30, 20, 20], "inplane_step_deg": 5,
                          "refine_factor": 1.5, "shift_limit_px": [4, 4, 3, 3, 2],
                          "shift_centre": "previous"}))
    rounds = mra.rounds(52, 13.44)
    assert [one.low for one in rounds] == [12, 16, 20, 23, 26]
    assert [one.inplane_range for one in rounds] == [360, 360, 30, 20, 20]
    assert {(one.high, one.inplane_sampling, one.refine_factor) for one in rounds} == {
        (3.0, 5.0, 1.5)}
    options = mra.options(13.44)
    assert "first_lowpass" not in options and "last_lowpass" not in options
    assert (options["lowpass"], options["shift_limit"], options["shift_centre"]) == (
        [60.0, 45.0, 35.0, 30.0, 27.0], [4.0, 4.0, 3.0, 3.0, 2.0], ["previous"])
    assert mra.setup_problems(52, 13.44, 2384) == []
    resolved = mra.resolved(13.44)
    assert "first_lowpass" not in resolved
    assert resolved["lowpass_resolved_angstrom"] == [60.0, 45.0, 35.0, 30.0, 27.0]
    lines = mra.describe(52, 13.44, 2384)
    assert ("low-pass     60 45 35 30 27 A, round by round, in place of the schedule's   "
            "(lane)") in lines
    assert ("shifts       up to 4 4 3 3 2 px from the shift each search starts from   "
            "(lane; centre: lane)") in lines
    assert ("refine by    1.5 steps of the level before at each level; the step is halved "
            "whatever it is   (lane)") in lines
    # In Nyquists, the low-pass follows the particles' pixel.
    nyquist = lane_mra(_ryr1({"lowpass_nyquist": [2, 1.5, 1.2, 1.1, 1.1]}))
    assert nyquist.lowpasses(13.44) == pytest.approx([53.76, 40.32, 32.256, 29.568, 29.568])
    assert [one.low for one in nyquist.rounds(52, 13.44)] == [13, 17, 22, 24, 24]
    # The box each round searches at, the global rounds' too.
    boxed = lane_mra(_ryr1({"search_box_px": [28, 36, 52, 52, 52]}))
    assert [one.dim for one in boxed.rounds(52, 13.44)] == [28, 36, 52, 52, 52]
    # What needs the particles' box is a setup problem.
    finer = lane_mra(_ryr1({"lowpass_angstrom": 20}))
    assert any("Nyquist" in one for one in finer.setup_problems(52, 13.44, 2384))
    wide = lane_mra(_ryr1({"shift_limit_px": 30}))
    assert any("below half" in one for one in wide.setup_problems(52, 13.44, 2384))
    # 'fixed' takes a low-pass and a step too.
    fixed = lane_mra(_ryr1({"schedule": "fixed", "lowpass_angstrom": 30, "angular_step_deg": 4,
                            "global_rounds": 0}))
    (one,) = fixed.rounds(52, 13.44)
    assert (one.low, one.step) == (23, 4.0)


def test_a_classification_mask_is_the_lanes_to_give():
    usual = lane_mra(_ryr1())
    # Left out, None: a run asked for before the key compares the same.
    assert usual.resolved(13.44)["classification_mask_file"] is None
    assert usual.options(13.44)["classification_mask_file"] is None
    assert not any(one.startswith("classes") for one in usual.describe(52, 13.44, 2384))
    mra = lane_mra(_ryr1({"classification_mask_file": "masks/head.mrc"}))
    assert mra.options(13.44)["classification_mask_file"] == Path("masks/head.mrc")
    assert mra.resolved(13.44)["classification_mask_file"] == "masks/head.mrc"
    assert ("classes      chosen under masks/head.mrc, the correlations computed again after "
            "the search   (lane)") in mra.describe(52, 13.44, 2384)


def test_a_symmetry_is_the_lanes_to_set_round_by_round():
    usual = lane_mra(_ryr1())
    # Left out, None: a run asked for before the key compares the same.
    assert usual.resolved(13.44)["symmetry"] is None
    assert usual.options(13.44)["symmetry"] is None
    assert not any(one.startswith("sym ") for one in usual.describe(52, 13.44, 2384))
    mra = lane_mra(_ryr1({"symmetry": "C4"}))
    assert mra.options(13.44)["symmetry"] == mra.resolved(13.44)["symmetry"] == ["c4"]
    assert ("sym          c4 in every round: each reference symmetrized before it is searched "
            "with; the class averages are not   (lane)") in mra.describe(52, 13.44, 2384)
    stepped = lane_mra(_ryr1({"symmetry": ["c1", "c1", "c4", "c4", "c4"]}))
    assert stepped.options(13.44)["symmetry"] == ["c1", "c1", "c4", "c4", "c4"]
    assert any(one.startswith("sym          c1 c1 c4 c4 c4 by round")
               for one in stepped.describe(52, 13.44, 2384))
    # A helix, its rise in px of the particles' box: the global rounds searched there.
    helix = lane_mra(_ryr1({"symmetry": "h[-40, 3]", "global_full_box": True}))
    assert helix.options(13.44)["symmetry"] == ["h[-40,3]"]
    assert any(one.startswith("sym          h[-40,3] in every round")
               for one in helix.describe(52, 13.44, 2384))
    local = lane_mra(_ryr1({"symmetry": ["c1", "c1", "h[-40,3]", "h[-40,3]", "h[-40,3]"]}))
    assert local.options(13.44)["symmetry"][2:] == ["h[-40,3]"] * 3
    # C1 throughout is no symmetry: nothing said.
    assert not any(one.startswith("sym ") for one in
                   lane_mra(_ryr1({"symmetry": "c1"})).describe(52, 13.44, 2384))
    # Where the axis is (2026-12-17): the particles moved onto the box's z axis, as
    # dynamo_mra_setup.m's axis_offset moved them, and no symmetry expansion made.
    assert "axis_offset" not in mra.options(13.44)
    moved = lane_mra(_ryr1({"symmetry": "c4", "symmetry_axis_offset_px": [-0.45, -0.45]}))
    assert moved.options(13.44)["axis_offset"] == [-0.45, -0.45]
    assert moved.expansion is None and "symmetry_expansion" not in moved.options(13.44)
    assert moved.resolved(13.44)["symmetry_axis_offset"] == [-0.45, -0.45]
    assert ("axis         through the centre + (-0.45, -0.45) px: every particle moved so "
            "that it lands on the box's z axis, as dynamo_mra_setup.m's axis_offset   (lane)"
            ) in moved.describe(52, 13.44, 2384)
    # A symmetry in some rounds only is enough: the move is the run's.
    later = lane_mra(_ryr1({"symmetry": ["c1", "c1", "c4", "c4", "c4"],
                            "symmetry_axis_offset_px": [0.5, 0.0]}))
    assert later.options(13.44)["axis_offset"] == [0.5, 0.0]


def test_early_stop_is_off_unless_the_lane_asks_for_it():
    usual = lane_mra(_ryr1())
    # Left out or 'off', None: a run asked for before the keys compares the same.
    for mra in (usual, lane_mra(_ryr1({"early_stop": "off"}))):
        assert mra.early_stop is None
        assert (mra.resolved(13.44)["early_stop"], mra.resolved(13.44)["stop_patience"]) == (
            None, None)
    assert "early stop   off: every iteration of every round is computed   (rule: off)" in \
        usual.describe(52, 13.44, 2384)
    # Asked for with the default schedule's one iteration a round, it says it never stops.
    once = lane_mra(_ryr1({"early_stop": "fsc"}))
    assert once.early_stop is not None and once.early_stop.patience == 1
    (line,) = [one for one in once.describe(52, 13.44, 2384) if one.startswith("early stop")]
    assert "for iteration;" not in line and "never ends one early (give iterations)" in line
    assert line.endswith("(lane)")
    longer = lane_mra(_ryr1({"early_stop": "fsc", "stop_patience": 2, "iterations": 4}))
    assert longer.early_stop is not None and longer.early_stop.patience == 2
    (line,) = [one for one in longer.describe(52, 13.44, 2384) if one.startswith("early stop")]
    assert "for 2 iterations in a row" in line and "never ends" not in line
    assert line.endswith("(lane; patience: lane)")


@pytest.mark.parametrize(("mra", "words"), [
    ({"bogus": 1}, "bogus"),
    ({"name": "../x"}, "folder name"),
    ({"seeds": ["subset"]}, "at least two"),
    ({"seeds": ["map"]}, "refines from reference"),
    ({"reference": "a.mrc"}, "only of that"),
    ({"first_lowpass_nyquist": 2, "first_lowpass_angstrom": 50}, "not both"),
    ({"last_lowpass_nyquist": 0.9}, "greater than or equal to 1"),
    ({"first_lowpass_nyquist": 1.1, "last_lowpass_nyquist": 2}, "coarser than the last"),
    ({"schedule": "fixed", "last_lowpass_nyquist": 1.2}, "for 'coarse_to_fine'"),
    ({"global_rounds": 6}, "at most the schedule's rounds"),
    ({"cone_steps": [3, 3]}, "one per round"),
    ({"rounds": 3, "cone_steps": [3, 3, 3, 3, 3]}, "one per round (3 for coarse_to_fine)"),
    ({"rounds": 3, "global_rounds": 4}, "at most the schedule's rounds, 3"),
    ({"rounds": 1}, "at least 2 rounds"),
    ({"rounds": 0}, "greater than or equal to 1"),
    ({"schedule": "fixed", "rounds": 2}, "one band in one round"),
    ({"iterations": [1, 1]}, "one per round (5 rounds)"),
    ({"iterations": 0}, "iterations must be at least 1"),
    ({"refine_levels": [-1]}, "at least 0"),
    ({"angular_step_deg": [9, 8]}, "one step or one per round (5 for coarse_to_fine)"),
    ({"angular_step_deg": 0}, "above 0 and at most 180"),
    ({"angular_step_deg": 9, "global_step_deg": 17}, "leave out global_step_deg"),
    ({"schedule": "fixed", "first_lowpass_angstrom": 30}, "for 'coarse_to_fine'"),
    ({"mask_file": "m.mrc", "mask_radius_px": 10}, "replaces the sphere"),
    ({"seeds": ["map"], "reference": "r.mrc", "classification_mask_file": "c.mrc"},
     "chooses between channels"),
    ({"stop_patience": 2}, "goes with early_stop = 'fsc'"),
    ({"early_stop": "off", "stop_patience": 2}, "goes with early_stop = 'fsc'"),
    ({"early_stop": "fsc", "stop_patience": 0}, "greater than or equal to 1"),
    ({"early_stop": "classes"}, "early_stop"),
    ({"antialias": True, "global_rounds": 0}, "needs global_rounds"),
    ({"decoy_label": "bin8"}, "must differ"),
    ({"from_run": "bin8-ssn"}, "go together"),
    ({"from_classes": [2]}, "go together"),
    ({"start_poses": "run"}, "need from_run"),
    ({"from_run": "x", "from_classes": [2, 2]}, "each once"),
    ({"from_run": "x", "from_classes": 2, "decoy_label": "null"}, "leave out decoy_label"),
    ({"from_run": "x", "from_classes": 2, "name": "x"}, "name the new one otherwise"),
    ({"symmetry_expansion": 4}, "set global_rounds = 0"),
    ({"symmetry_expansion": 4, "global_rounds": 1}, "set global_rounds = 0"),
    ({"symmetry_expansion": 1, "global_rounds": 0}, "greater than or equal to 2"),
    ({"symmetry_axis_offset_px": [0.5, -0.5]}, "give one of them too"),
    ({"symmetry": "c1", "symmetry_axis_offset_px": [0.5, -0.5]}, "give one of them too"),
    ({"symmetry": "c4", "symmetry_expansion": 4, "global_rounds": 0,
      "symmetry_axis_offset_px": [0.5, -0.5]}, "give one of them"),
    ({"symmetry": "c4", "symmetry_axis_offset_px": [0.5, -0.5, 1.0]}, "two numbers"),
    ({"lowpass_angstrom": [60, 50]}, "lowpass_angstrom is one value or one per round (5 for"),
    ({"lowpass_nyquist": 0.5}, "each at least 1 (Nyquist itself)"),
    ({"lowpass_angstrom": 40, "lowpass_nyquist": 2}, "not both"),
    ({"lowpass_angstrom": 40, "first_lowpass_angstrom": 50}, "leave out first_lowpass_angstrom"),
    ({"highpass_px": 0}, "each above 0 Fourier px"),
    ({"inplane_range_deg": 400}, "each from 0 to 360 deg"),
    ({"inplane_step_deg": 0}, "each above 0 and at most 180 deg"),
    ({"refine_factor": 0}, "refine_factor is one value or one per round"),
    ({"search_box_px": 31}, "each an even box of 4 px or more"),
    ({"search_box_px": 30, "global_full_box": True}, "leave out global_full_box"),
    ({"shift_limit_px": [3, 2]}, "shift_limit_px is one value or one per round"),
    ({"shift_centre": "middle"}, "'box' or 'previous'"),
    ({"cone_steps": -1}, "0 or more"),
    ({"symmetry": "d2"}, "(Dynamo's dN and its other operators are not ported); got d2"),
    ({"symmetry": ["c4", "c4"]}, "symmetry is one value or one per round (5 for"),
    ({"symmetry": "h[-40,3]"}, "set global_full_box = true, or global_rounds = 0"),
    ({"symmetry": ["c1", "h[-40,3]", "c1", "c1", "c1"]}, "set global_full_box = true"),
    ({"symmetry": "h[-40,3,3,6]"}, "or helical 'h[dphi,rise]'"),
    ({"symmetry_expansion": 4, "global_rounds": 0, "symmetry_axis_offset_px": [1.0]},
     "two numbers"),
])
def test_what_cannot_run_is_refused_with_the_key(mra, words):
    with pytest.raises(LaneMraError, match=r"\[mra\]") as refused:
        lane_mra(_ryr1(mra))
    assert words in str(refused.value)


def test_a_lane_without_a_diameter_is_refused_unless_mra_gives_one():
    cfg = _ryr1()
    del cfg["pick"]["particle_diameter_angstrom"]
    with pytest.raises(LaneMraError, match="particle_diameter_angstrom"):
        lane_mra(cfg)
    assert lane_mra({**cfg, "mra": {"diameter_angstrom": 300}}).options(13.44)["diameter"] == 300


def test_a_class_run_is_named_after_its_run_and_classes():
    mra = lane_mra(_ryr1({"from_run": "bin8-ssn", "from_classes": [1, 3], "global_rounds": 0}))
    assert mra.name == "bin8-ssn-c1_3-ssn"
    assert (mra.from_run, mra.from_classes, mra.from_iteration, mra.start_poses) == (
        "bin8-ssn", [1, 3], None, "run")
    assert lane_mra(_ryr1({"from_run": "r", "from_classes": 2})).from_classes == [2]
    lines = "\n".join(lane_mra(_ryr1({"from_run": "r", "from_classes": 2})).describe())
    assert "class 2 of run r, its last iteration" in lines and "as run r read them" in lines


def test_the_setup_problems_are_found_without_the_particles():
    mra = lane_mra(_ryr1())
    assert mra.setup_problems(52, 13.44, 2384) == []
    # Two subset seeds of 300 need 600 particles.
    assert any("cannot give 2 disjoint subsets of 300" in one
               for one in mra.setup_problems(52, 13.44, 599))
    assert not lane_mra(_ryr1({"subset_particles": 200})).setup_problems(52, 13.44, 599)
    # 340 A at 13.44 A/px is a 16 px radius with the rule's 3 px: not in a 30 px box.
    assert any("does not fit the 30 px box" in one for one in mra.setup_problems(30, 13.44, 2384))
    finer = lane_mra(_ryr1({"last_lowpass_angstrom": 20.0}))
    assert any("no finer than the particles' Nyquist" in one
               for one in finer.setup_problems(52, 13.44, 2384))


def test_the_request_records_the_lane_file_and_every_source(tmp_path):
    text = (ROOT / "configs" / "lanes" / "ryr1-bin8.toml").read_text()
    mra = lane_mra(tomllib.loads(text))
    request = mra.request(Path("configs/lanes/ryr1-bin8.toml"), text, 13.44,
                          ["039", "096"], {"run": "x", "iteration": 5})
    assert request["lane_config"] == "configs/lanes/ryr1-bin8.toml"
    assert len(request["lane_config_sha256"]) == 64 and request["mra_section"] == {}
    assert request["series"] == ["039", "096"] and request["selection"]["iteration"] == 5
    assert request["resolved"]["first_lowpass_resolved_angstrom"] == pytest.approx(53.76)
    assert request["sources"]["seeds"].startswith("rule")


def test_a_symmetry_expanded_class_run_is_local_and_named_apart():
    """docs/symmetry_expansion.md, "In a lane": the keys reach make_plan as a
    SymmetryExpansion, the run gets a name of its own, and the dry run shows the copies."""
    from tomobear.symmetry_expansion import SymmetryExpansion

    local = {"from_run": "bin8-ssn-g17", "from_classes": [2], "seeds": ["map"],
             "reference": "outputs/ryr1/mra/bin8-ssn-g17/ite_0005/average_2.mrc",
             "global_rounds": 0}
    plain = lane_mra(_ryr1(local))
    assert plain.name == "bin8-ssn-g17-c2-m" and plain.expansion is None
    assert "symmetry_expansion" not in plain.options(13.44)
    # A run asked for before these keys records none of them; None compares the same.
    assert plain.resolved(13.44)["symmetry_expansion"] is None
    assert plain.resolved(13.44)["symmetry_axis_offset"] is None

    expanded = lane_mra(_ryr1({**local, "symmetry_expansion": 4,
                               "symmetry_axis_offset_px": [-0.5, -0.5]}))
    assert expanded.name == "bin8-ssn-g17-c2-m-x4"
    assert expanded.values["name"].source.endswith("-x<symmetry_expansion>")
    assert expanded.options(13.44)["symmetry_expansion"] == SymmetryExpansion(4, (-0.5, -0.5))
    assert expanded.setup_problems(52, 13.44, 1098) == []
    lines = "\n".join(expanded.describe(52, 13.44, 1098))
    assert "each particle 4 times, turned about the 4-fold axis through the box centre " \
        "+ (-0.5, -0.5) px; the map seed averaged over the 4 turns   (lane)" in lines
    assert "1,098 (4,392 copies) at 13.44 A/px" in lines
    assert "symmetry" not in "\n".join(plain.describe(52, 13.44, 1098))
    # The bin8 rounds without global ones: the widest cone turns 13.5 deg in plane, plus
    # its 9 deg step; twelve steps wide it reaches past half the 90 deg turn.
    assert [one.cone_range for one in expanded.rounds(52, 13.44)][0] == 27.0
    wide = lane_mra(_ryr1({**local, "symmetry_expansion": 4, "cone_steps": 12}))
    assert any("symmetry expansion: round 1 turns in plane" in one
               for one in wide.setup_problems(52, 13.44, 1098))
    # A fixed schedule has no global rounds to switch off.
    assert lane_mra(_ryr1({"schedule": "fixed", "symmetry_expansion": 2})).name == "bin8-ssn-x2"
