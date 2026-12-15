"""Every lane config renders commands the CLI accepts: known flags, required ones present."""

import copy
import os
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import typer

from tomobear import cli
from tomobear.backends.picking import parse_volume_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_series  # noqa: E402
import submit_lanes  # noqa: E402

LANES = sorted((ROOT / "configs" / "lanes").glob("*.toml")) + sorted(
    (ROOT / "docs" / "tutorials" / "ryr1").glob("*.toml")
)
BRANCH = ROOT / "docs" / "tutorials" / "ryr1" / "ryr1-tutorial-161-aretomo.toml"
TRUNK = ROOT / "docs" / "tutorials" / "ryr1" / "ryr1-tutorial.toml"


def _options(command) -> tuple[set[str], set[str]]:
    known, required = set(), set()
    for param in command.params:
        # typer bundles its own click, so options are told apart by their kind.
        if param.param_type_name == "option":
            known.update(param.opts)
            known.update(param.secondary_opts)
            if param.required:
                required.add(param.opts[0])
    return known, required


def _assert_valid_commands(config: dict, label: str) -> list[str]:
    """Every rendered step is a CLI command with known flags and its required ones."""
    group = typer.main.get_command(cli.app)
    steps = run_series.build_steps(config, Path("outputs/project"), "TS_X")
    assert steps, label
    for name, command in steps:
        sub = group.commands.get(command[0])
        assert sub is not None, f"{label}/{name}: no command {command[0]!r}"
        known, required = _options(sub)
        flags = {part for part in command[1:] if part.startswith("--")}
        assert flags <= known, f"{label}/{name}: unknown {sorted(flags - known)}"
        assert required <= flags, f"{label}/{name}: missing {sorted(required - flags)}"
    return [name for name, _ in steps]


@pytest.mark.parametrize("lane", LANES, ids=[path.stem for path in LANES])
def test_every_step_of_the_lane_is_a_valid_command(lane):
    _assert_valid_commands(tomllib.loads(lane.read_text()), lane.stem)


@pytest.mark.parametrize("lane", LANES, ids=[path.stem for path in LANES])
def test_a_volume_split_renders_as_a_valid_option_in_either_chain(lane):
    # A lane that sets no split never renders the flag, so the test above cannot
    # see a misspelt one in that lane's chain. Set it in every lane here.
    group = typer.main.get_command(cli.app)
    known, _ = _options(group.commands["pick-particles"])
    config = tomllib.loads(lane.read_text())
    if "volume_split" in config["pick"]:
        # The CLI refuses a malformed value only once the GPU job is running.
        parse_volume_split(config["pick"]["volume_split"])

    config["pick"]["volume_split"] = "3,2,1"
    split = dict(run_series.build_steps(config, Path("outputs/project"), "TS_X"))
    command = split["pick-particles"]
    assert "--pytom-volume-split" in known
    assert command[command.index("--pytom-volume-split") + 1] == "3,2,1"

    # Without the line, the command a lane rendered before the option existed.
    del config["pick"]["volume_split"]
    unsplit = dict(run_series.build_steps(config, Path("outputs/project"), "TS_X"))
    assert "--pytom-volume-split" not in unsplit["pick-particles"]


def test_seed_views_render_as_a_valid_option_only_when_set():
    # No lane sets it yet, so the test of every lane's commands cannot see it.
    group = typer.main.get_command(cli.app)
    known, _ = _options(group.commands["generate-fiducial-seed"])
    config = _lane("gag-bin8")
    assert "seed_views" not in config["fiducials"]
    unset = dict(run_series.build_steps(config, Path("outputs/project"), "TS_X"))
    assert "--seed-views" not in unset["generate-fiducial-seed"]

    config["fiducials"]["seed_views"] = 5
    assert run_series.unknown_keys(config) == []
    seed = dict(run_series.build_steps(config, Path("outputs/project"), "TS_X"))[
        "generate-fiducial-seed"
    ]
    assert "--seed-views" in known
    assert seed[seed.index("--seed-views") + 1] == "5"


def test_an_unknown_input_and_the_old_chain_key_are_refused():
    with pytest.raises(SystemExit, match="input must be one of"):
        run_series.build_steps({"lane": {"input": "beads"}}, Path("p"), "TS_X")
    with pytest.raises(SystemExit, match="chain is now"):
        run_series.build_steps({"lane": {"chain": "frames"}}, Path("p"), "TS_X")


def _lane(stem: str) -> dict:
    return tomllib.loads((ROOT / "configs" / "lanes" / f"{stem}.toml").read_text())


@pytest.mark.parametrize("lane", LANES, ids=[path.stem for path in LANES])
def test_every_lane_sets_only_keys_that_are_read(lane):
    assert run_series.unknown_keys(tomllib.loads(lane.read_text())) == []


def test_a_misspelt_key_is_refused_with_the_key_it_was_meant_to_be():
    # It used to be skipped: estimate-ctf was rendered without the window flag and
    # ran with its default, and nothing said so.
    config = _lane("example")
    config["ctf"]["defocus_search_windo_angstrom"] = 10000
    meant = (r"\[ctf\] defocus_search_windo_angstrom: "
             r"did you mean defocus_search_window_angstrom\?")
    with pytest.raises(SystemExit, match=meant):
        run_series.build_steps(config, Path("p"), "TS_01")
    with pytest.raises(SystemExit, match=meant):
        submit_lanes.plan(config, Path("lane.toml"))


def test_a_misspelt_series_list_is_not_taken_for_every_series():
    config = _lane("gag-bin8")
    config["run"]["seires"] = config["run"].pop("series")
    with pytest.raises(SystemExit, match=r"\[run\] seires: did you mean series\?"):
        submit_lanes.plan(config, Path("lane.toml"))


def test_every_unknown_key_is_named_at_once():
    config = _lane("gag-bin8")
    config["data"]["tilt_axis_angle"] = 85.0
    config["pick"]["lowpass_angstrom"] = 25.0
    config["ctff"] = {"voltage_kv": 300.0}
    config["run"]["stage"][0]["partition"] = "gpu_p"
    config["variant"] = "bin8"
    with pytest.raises(SystemExit) as refused:
        run_series.build_steps(config, Path("p"), "TS_01")
    message = str(refused.value)
    for expected in (
        "[data] tilt_axis_angle: it belongs in [align]",
        "[pick] lowpass_angstrom: did you mean low_pass_angstrom?",
        "[ctff] is not a section of a lane config: did you mean [ctf]?",
        "[[run.stage]] 'motion': partition",
        "variant is set above every section: it belongs in [lane]",
    ):
        assert expected in message


def test_a_key_one_character_from_its_sections_own_is_not_sent_elsewhere():
    # [mra] lowpass_angstrom (2026-12-15) is [pick] low_pass_angstrom less its
    # underscore: moved as told, it would change every MRA round's low-pass.
    config = _lane("gag-bin8")
    config["pick"]["lowpass_angstrom"] = 25.0
    config["mra"] = {"low_pass_angstrom": 30.0}
    assert run_series.unknown_keys(config) == [
        "[pick] lowpass_angstrom: did you mean low_pass_angstrom? (lowpass_angstrom itself "
        "belongs in [mra])",
        "[mra] low_pass_angstrom: did you mean lowpass_angstrom? (low_pass_angstrom itself "
        "belongs in [template] or [pick])",
    ]


@pytest.mark.parametrize(
    ("given", "hint"),
    [
        ("ribo-mdc", "; did you mean configs/lanes/ribo-mdc.toml?"),
        ("ribo_mdc.toml", "; did you mean configs/lanes/ribo-mdc.toml?"),
        ("configs/lanes/ryr1-bin9.toml",
         "; did you mean configs/lanes/ryr1-bin8.toml or configs/lanes/ryr1-bin4.toml?"),
        ("riboo", "; the lane files are configs/lanes/example.toml, configs/lanes/gag-bin8.toml"),
        ("outputs/nowhere/rerun.toml", ": there is no folder outputs/nowhere"),
    ],
)
def test_a_config_that_names_no_file_is_refused_with_the_file_it_meant(monkeypatch, given, hint):
    # The scripts run from the repository root, where configs/lanes is.
    monkeypatch.chdir(ROOT)
    with pytest.raises(SystemExit) as refused:
        run_series.read_config(Path(given))
    assert str(refused.value).startswith(f"no lane config {given}{hint}")


def test_a_copy_that_names_no_file_is_matched_against_its_own_folder(tmp_path):
    (tmp_path / "rerun-seed.toml").write_text("")
    (tmp_path / "ryr1-bin8.toml").write_text("")
    with pytest.raises(SystemExit) as refused:
        run_series.read_config(tmp_path / "rerun-sed.toml")
    assert str(refused.value).endswith(f"; did you mean {tmp_path / 'rerun-seed.toml'}?")
    # Nothing close: no guess, rather than a lane file that only shares ".toml".
    with pytest.raises(SystemExit) as refused:
        run_series.read_config(tmp_path / "rerun.toml")
    assert str(refused.value) == f"no lane config {tmp_path / 'rerun.toml'}"


def test_a_folder_or_broken_toml_is_refused_without_a_traceback(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    with pytest.raises(SystemExit, match="configs/lanes is a folder, not a lane config; "
                       "the configs in it: example.toml, gag-bin8.toml"):
        run_series.read_config(Path("configs/lanes"))
    broken = tmp_path / "lane.toml"
    broken.write_text("[run\n")
    with pytest.raises(SystemExit, match="lane.toml is not valid TOML"):
        run_series.read_config(broken)


@pytest.mark.parametrize(
    "command",
    [
        ["run_series.py", "--project", "p", "--config", "ribo-mdc", "--series", "S",
         "--list-steps"],
        ["submit_lanes.py", "ribo-mdc", "--dry-run"],
        ["submit_recipe.py", "ctf-window", "ribo-mdc", "--series", "S", "--dry-run"],
        ["show_project.py", "ribo-mdc"],
        ["show_failure.py", "ribo-mdc"],
        ["repick.py", "--project", "p", "--config", "ribo-mdc", "--series", "S",
         "--label", "x"],
        ["null_decoys.py", "--project", "p", "--config", "ribo-mdc", "--series", "S"],
    ],
    ids=lambda command: command[0],
)
def test_every_script_that_reads_a_lane_config_gives_the_hint(command):
    env = {key: value for key, value in os.environ.items() if key != "OVERWRITE"}
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / command[0]), *command[1:]],
        cwd=ROOT, env=env, capture_output=True, text=True,
    )
    assert result.returncode == 1 and "Traceback" not in result.stderr, result.stderr
    assert "no lane config ribo-mdc; did you mean configs/lanes/ribo-mdc.toml?" in result.stderr


def _combination(source: str, alignment: str, segment: bool) -> dict:
    """The Gag lane with its input, fiducials and segmentation swapped for the
    ribosome lane's where the combination asks for them."""
    gag, ribo = _lane("gag-bin8"), _lane("ribo-bin8")
    config = copy.deepcopy(gag)
    if source == "stack":
        config["lane"]["input"] = "stack"
        config["data"] = ribo["data"]
    if alignment == "patches":
        config["fiducials"] = ribo["fiducials"]
        config["reconstruct"] = ribo["reconstruct"]
    if not segment:
        del config["segment"]
        for key in ("use_segmentation_mask", "segmentation_mask_dilation_px"):
            config["pick"].pop(key, None)
    return config


@pytest.mark.parametrize("segment", [True, False], ids=["segment", "no-segment"])
@pytest.mark.parametrize("alignment", ["beads", "patches"])
@pytest.mark.parametrize("source", ["frames", "stack"])
def test_every_combination_renders_valid_commands(source, alignment, segment):
    config = _combination(source, alignment, segment)
    names = _assert_valid_commands(config, f"{source}/{alignment}/{segment}")
    entry = "prepare-tilt-series" if source == "frames" else "import-tilt-stack"
    assert names[0] == entry
    assert ("segment-tomogram" in names) is segment
    steps = dict(run_series.build_steps(config, Path("outputs/project"), "TS_X"))
    seed = steps["generate-fiducial-seed"]
    expected = "imod-autofidseed" if alignment == "beads" else "imod-patch-seed"
    assert seed[seed.index("--backend") + 1] == expected


EXAMPLE = ROOT / "configs" / "lanes" / "example.toml"


def _example_with_block_b() -> dict:
    """The starter config as the instructions in it say to switch to patches:
    block A deleted, one leading "# " removed from every line of block B."""
    text = EXAMPLE.read_text()
    head, rest = text.split("# --- Block A", 1)
    _, rest = rest.split("# --- Block B", 1)
    block_b, tail = rest.split("# --- end of block B", 1)
    lines = block_b.splitlines()[1:]  # the rest of the marker line
    uncommented = [line[2:] if line.startswith("# ") else line.lstrip("#") for line in lines]
    return tomllib.loads(head + "\n".join(uncommented) + "\n" + tail.split("\n", 1)[1])


def test_the_starter_config_leaves_the_unchecked_choices_off():
    # Each of these is used as given, with no check against the data, and is
    # right only for some datasets: a pixel size that bypasses the check against
    # the stack, and a membrane mask that is wrong for a cytosolic particle.
    config = tomllib.loads(EXAMPLE.read_text())
    assert "pixel_size_angstrom" not in config["motion"]
    assert "raw_pixel_spacing_angstrom" not in config["fiducials"]
    assert "use_segmentation_mask" not in config["pick"]
    assert "segmentation_mask_dilation_px" not in config["pick"]
    # Block A is beads, with the fine alignment that goes with beads.
    assert config["fiducials"]["seed_backend"] == "imod-autofidseed"
    assert config["fine_align"]["surfaces_to_analyze"] == 2


def test_block_b_of_the_starter_config_switches_alignment_as_a_whole():
    config = _example_with_block_b()
    names = _assert_valid_commands(config, "example/block-b")
    assert "generate-fiducial-seed" in names
    fid, fine = config["fiducials"], config["fine_align"]
    assert (fid["seed_backend"], fid["track_backend"]) == ("imod-patch-seed", "imod-patch-track")
    assert fine["surfaces_to_analyze"] == 1
    # Two whole patches, as the comment derives it.
    assert fine["max_pruned_fraction"] == 2 / (fid["num_patches_x"] * fid["num_patches_y"])
    assert "thickness" in config["reconstruct"]
    # Nothing of block A's bead settings survives the switch.
    assert not {"tracking_binning", "fiducial_diameter_nm"} & set(fid)


def test_a_mixed_fiducial_pair_is_refused():
    config = _lane("gag-bin8")
    config["fiducials"]["track_backend"] = "imod-patch-track"
    with pytest.raises(SystemExit, match="do not belong together"):
        run_series.build_steps(config, Path("p"), "TS_X")


def test_patch_tracking_without_a_thickness_is_refused():
    config = _lane("ribo-bin8")
    del config["reconstruct"]["thickness"]
    with pytest.raises(SystemExit, match="thickness must be set"):
        run_series.build_steps(config, Path("p"), "TS_X")


def test_a_segmentation_mask_without_segmentation_is_refused():
    config = _lane("gag-bin8")
    del config["segment"]
    with pytest.raises(SystemExit, match="no \\[segment\\] section"):
        run_series.build_steps(config, Path("p"), "TS_X")


def _filtered_gag(values: dict) -> dict:
    config = _lane("gag-bin8")
    config["membrane_filter"] = values
    return config


def _value(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def test_a_membrane_filter_narrows_the_picks_that_extraction_cuts():
    config = _filtered_gag({"max_distance_angstrom": 216, "normal_angle_deg": 0})
    names = _assert_valid_commands(config, "gag-bin8 filtered")
    assert names.index("filter-picks") == names.index("pick-particles") + 1
    steps = dict(run_series.build_steps(config, Path("outputs/project"), "TS_X"))
    lane = config["lane"]["variant"]
    filtered = f"{lane}-membrane"

    command = steps["filter-picks"]
    assert _value(command, "--variant") == lane
    assert _value(command, "--output-variant") == filtered
    assert _value(command, "--max-membrane-distance-angstrom") == "216"
    assert _value(command, "--normal-angle-deg") == "0"
    # Left out, the tolerance and the patch are filter-picks' own defaults.
    assert "--angle-tolerance-deg" not in command
    assert "--normal-patch-radius-angstrom" not in command
    # The kept picks are what is looked at and cut; the particles keep the
    # lane's label, which the MRA reads.
    assert _value(steps["visualize-picks"], "--variant") == filtered
    extract = steps["extract-particles"]
    assert _value(extract, "--variant") == lane
    assert _value(extract, "--picks-variant") == filtered
    # Each step is known by the label it writes under.
    assert run_series.step_label(command) == filtered
    assert run_series.step_label(extract) == lane

    plain = dict(run_series.build_steps(_lane("gag-bin8"), Path("outputs/project"), "TS_X"))
    assert "filter-picks" not in plain
    assert "--picks-variant" not in plain["extract-particles"]
    assert _value(plain["visualize-picks"], "--variant") == lane


def test_a_membrane_filter_renders_every_key_as_its_option():
    config = _filtered_gag({
        "max_distance_angstrom": 216, "min_distance_angstrom": 20, "normal_angle_deg": 0,
        "angle_tolerance_deg": 25, "axis_direction": "toward", "template_axis": "x",
        "normal_patch_radius_angstrom": 150,
    })
    _assert_valid_commands(config, "gag-bin8 filtered, every key")
    command = dict(run_series.build_steps(config, Path("p"), "TS_X"))["filter-picks"]
    assert _value(command, "--min-membrane-distance-angstrom") == "20"
    assert _value(command, "--angle-tolerance-deg") == "25"
    assert _value(command, "--axis-direction") == "toward"
    assert _value(command, "--template-axis") == "x"
    assert _value(command, "--normal-patch-radius-angstrom") == "150"


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({}, "keeps every pick"),
        ({"template_axis": "z"}, "keeps every pick"),
        ({"max_distance_angstrom": 200, "angle_tolerance_deg": 20}, "normal_angle_deg"),
        ({"normal_angle_deg": 0, "template_axis": "w"}, "template_axis must be one of"),
        ({"normal_angle_deg": 0, "axis_direction": "in"}, "axis_direction must be one of"),
        ({"normal_angle_deg": 120}, "at most 90"),
        ({"normal_angle_deg": "0"}, "must be a number"),
        ({"max_distance_angstrom": 20, "min_distance_angstrom": 40}, "larger than"),
    ],
)
def test_a_membrane_filter_that_could_not_apply_is_refused(values, message):
    with pytest.raises(SystemExit, match=message):
        run_series.build_steps(_filtered_gag(values), Path("p"), "TS_X")


def test_a_membrane_filter_needs_the_search_restricted_to_membranes():
    config = _filtered_gag({"normal_angle_deg": 0})
    config["pick"]["use_segmentation_mask"] = False
    with pytest.raises(SystemExit, match="use_segmentation_mask = true"):
        run_series.build_steps(config, Path("p"), "TS_X")


def test_the_template_comes_from_exactly_one_of_emdb_and_a_local_map():
    config = _lane("ribo-bin8")
    del config["template"]["emdb_id"]
    config["template"]["source_map"] = "maps/my_reference.mrc"
    command = dict(run_series.build_steps(config, Path("p"), "TS_X"))["prepare-template"]
    assert command[command.index("--source-map") + 1] == "maps/my_reference.mrc"
    assert "--emdb-id" not in command
    _assert_valid_commands(config, "source-map")

    config["template"]["emdb_id"] = "EMD-16721"
    with pytest.raises(SystemExit, match="exactly one of"):
        run_series.build_steps(config, Path("p"), "TS_X")
    del config["template"]["emdb_id"], config["template"]["source_map"]
    with pytest.raises(SystemExit, match="exactly one of"):
        run_series.build_steps(config, Path("p"), "TS_X")


def test_a_fixed_peak_count_and_the_template_box_reach_their_commands():
    config = _lane("ribo-mdc")
    config["pick"].pop("number_of_false_positives", None)
    config["pick"]["cut_off"] = 0.0
    config["template"]["box_size_px"] = 60
    config["template"]["mask_sigma_px"] = 1.0
    _assert_valid_commands(config, "top-n")
    steps = dict(run_series.build_steps(config, Path("p"), "TS_X"))
    pick = steps["pick-particles"]
    # Zero is a setting ("no floor"), so it must not be dropped as falsy.
    assert pick[pick.index("--pytom-cut-off") + 1] == "0.0"
    assert "--pytom-number-of-false-positives" not in pick
    template = steps["prepare-template"]
    assert template[template.index("--template-box-size-px") + 1] == "60"
    assert template[template.index("--template-mask-sigma-px") + 1] == "1.0"


def test_ctf_weighting_renders_as_either_flag_or_neither():
    # pick-particles weights by |CTF| unless told not to, so `false` must render
    # a flag of its own rather than nothing.
    config = _lane("ribo-mdc")
    for value, expected in ((False, "--no-pytom-ctf-weighting"), (True, "--pytom-ctf-weighting")):
        config["pick"]["ctf_weighting"] = value
        _assert_valid_commands(config, f"ctf-{value}")
        command = dict(run_series.build_steps(config, Path("p"), "TS_X"))["pick-particles"]
        assert expected in command
    del config["pick"]["ctf_weighting"]
    command = dict(run_series.build_steps(config, Path("p"), "TS_X"))["pick-particles"]
    assert not any("ctf-weighting" in part for part in command)


def test_a_cut_off_and_a_false_positive_budget_together_are_refused():
    config = _lane("ribo-mdc")
    config["pick"]["cut_off"] = 0.0
    config["pick"]["number_of_false_positives"] = 100.0
    with pytest.raises(SystemExit, match="alternatives"):
        run_series.build_steps(config, Path("p"), "TS_X")


def test_a_gain_reference_reaches_motion_correction():
    config = _lane("gag-bin8")
    config["motion"].update(gain_reference="data/gain.mrc", gain_rotation=1, gain_flip=2)
    command = dict(run_series.build_steps(config, Path("p"), "TS_X"))["prepare-tilt-series"]
    for flag, value in (("--motioncor3-gain", "data/gain.mrc"),
                        ("--motioncor3-gain-rotation", "1"),
                        ("--motioncor3-gain-flip", "2")):
        assert command[command.index(flag) + 1] == value
    _assert_valid_commands(config, "gain")


def test_a_missing_section_is_named():
    config = _lane("ribo-bin8")
    del config["ctf"]
    with pytest.raises(SystemExit, match="no \\[ctf\\] section"):
        run_series.build_steps(config, Path("p"), "TS_X")


def test_init_runs_only_for_a_new_frames_project():
    gag = _lane("gag-bin8")
    new = submit_lanes.Plan(Path("lane.toml"), "outputs/__no_such_project__", ("TS_01",), ())
    command = submit_lanes.init_command(gag, new)
    assert command[:2] == ["tomobear", "init"]
    assert command[command.index("--tilt-series") + 1] == "TS_01"
    assert submit_lanes.init_command(_lane("ribo-bin8"), new) is None


def test_new_series_of_an_existing_project_are_refused_with_the_init_that_adds_them(
        tmp_path, monkeypatch):
    import numpy as np
    import tifffile
    from typer.testing import CliRunner

    def write_series(series):
        for tilt, angle in enumerate((-3.0, 0.0, 3.0)):
            path = tmp_path / "frames" / f"tomogram_{series}_{tilt}_{angle}.tif"
            path.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(path, np.zeros((2, 4, 4), dtype=np.uint16),
                             photometric="minisblack")

    cfg = _lane("ryr1-bin8")
    cfg["data"] = {"frames": "frames", "pixel_size_angstrom": 1.35, "frames_pattern":
                   r"tomogram_(?P<series>\d+)_(?P<tilt>\d+)_(?P<angle>[-+]?\d+(?:\.\d+)?)\.tif"}
    monkeypatch.setattr(submit_lanes, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    write_series("1")
    first = submit_lanes.Plan(Path("lane.toml"), "proj", ("1",), ())
    assert CliRunner().invoke(cli.app, submit_lanes.init_command(cfg, first)[1:]).exit_code == 0
    registry = (tmp_path / "proj" / "artifacts.json").read_bytes()
    write_series("2")
    both = submit_lanes.Plan(Path("lane.toml"), "proj", ("1", "2"), ())
    assert submit_lanes.init_command(cfg, both) is None

    [refusal] = [one for one in submit_lanes.problems(cfg, both, ()) if "no manifest" in one]
    assert refusal.startswith("proj already exists but has no manifest for 2; ")
    command = shlex.split(refusal.split("with: ", 1)[1])
    assert command[:2] == ["tomobear", "init"] and command[-1] == "--add-series"
    assert [command[i + 1] for i, one in enumerate(command) if one == "--tilt-series"] == ["2"]

    added = CliRunner().invoke(cli.app, command[1:])
    assert added.exit_code == 0, added.output
    assert not [one for one in submit_lanes.problems(cfg, both, ()) if "no manifest" in one]
    assert (tmp_path / "proj" / "artifacts.json").read_bytes() == registry


@pytest.mark.parametrize("lane", LANES, ids=[path.stem for path in LANES])
def test_the_run_stages_cover_the_chain_in_order(lane):
    # Stages are slices of the fixed chain. Covering it whole is not required by
    # the submitter, but a lane config that skips a step would be a mistake.
    config = tomllib.loads(lane.read_text())
    plan = submit_lanes.plan(config, lane)
    chain = [name for name, _ in run_series.build_steps(config, Path(plan.project), "TS_X")]
    covered = [
        name
        for stage in plan.stages
        if not stage.is_mra
        for name, _ in run_series.slice_steps(
            run_series.build_steps(config, Path(plan.project), "TS_X"), stage.start, stage.end
        )
    ]
    assert covered == chain
    # The MRA, in a lane that has it, is a stage of its own after all of them.
    assert not any(stage.is_mra for stage in plan.stages[:-1])


def _two_stage_lane() -> dict:
    config = tomllib.loads((ROOT / "configs" / "lanes" / "ribo-bin8.toml").read_text())
    assert [stage["name"] for stage in config["run"]["stage"]] == ["cpu", "gpu"]
    return config


def test_a_gap_between_stages_is_refused():
    config = _two_stage_lane()
    config["run"]["stage"][1]["from"] = "pick-particles"
    with pytest.raises(SystemExit, match="skips prepare-template"):
        submit_lanes.plan(config, Path("lane.toml"))


def test_an_overlap_between_stages_is_refused():
    config = _two_stage_lane()
    config["run"]["stage"][1]["from"] = "reconstruct-tomogram"
    with pytest.raises(SystemExit, match="repeats reconstruct-tomogram"):
        submit_lanes.plan(config, Path("lane.toml"))


def test_a_stage_that_runs_backwards_or_names_no_step_is_refused():
    config = _two_stage_lane()
    config["run"]["stage"][0]["until"] = "import-tilt-stack"
    config["run"]["stage"][0]["from"] = "reconstruct-tomogram"
    with pytest.raises(SystemExit, match="comes after"):
        submit_lanes.plan(config, Path("lane.toml"))

    config = _two_stage_lane()
    config["run"]["stage"][0]["until"] = "reconstruct"
    with pytest.raises(SystemExit, match="unknown step 'reconstruct'"):
        submit_lanes.plan(config, Path("lane.toml"))


def test_the_environment_a_stage_needs_comes_from_its_commands():
    config = _two_stage_lane()
    plan = submit_lanes.plan(config, Path("lane.toml"))
    env = {stage.name: stage.env for stage in plan.stages}
    assert env == {"cpu": frozenset(), "gpu": frozenset({"PYTOMO_MP_DIR"})}


def _named_frames_lane() -> dict:
    """The Gag lane with its mdocs swapped for tilt metadata from the file names."""
    config = copy.deepcopy(_lane("gag-bin8"))
    del config["data"]["mdocs"]
    config["data"]["frames_pattern"] = (
        r"tomogram_(?P<series>\d+)_(?P<tilt>\d+)_(?P<angle>[-+]?\d+(?:\.\d+)?)\.tif"
    )
    config["data"]["pixel_size_angstrom"] = 1.35
    return config


def test_without_mdocs_the_tilt_axis_must_be_given():
    config = _named_frames_lane()
    config["align"].pop("tilt_axis_angle", None)
    with pytest.raises(SystemExit, match="tilt_axis_angle must be set"):
        run_series.build_steps(config, Path("p"), "1")
    config["align"]["tilt_axis_angle"] = 85.0
    _assert_valid_commands(config, "named-frames")


def test_init_reads_the_names_when_there_are_no_mdocs():
    config = _named_frames_lane()
    new = submit_lanes.Plan(Path("lane.toml"), "outputs/__no_such_project__", ("1",), ())
    command = submit_lanes.init_command(config, new)
    assert "--mdocs" not in command
    assert command[command.index("--frames-pattern") + 1] == config["data"]["frames_pattern"]
    assert command[command.index("--pixel-size") + 1] == "1.35"
    # Every flag it renders is one init accepts.
    known, required = _options(typer.main.get_command(cli.app).commands["init"])
    flags = {part for part in command if part.startswith("--")}
    assert flags <= known and required <= flags


def test_mdocs_and_a_frames_pattern_together_are_refused():
    config = _named_frames_lane()
    config["data"]["mdocs"] = "data/x/mdocs"
    config["align"]["tilt_axis_angle"] = 85.0
    lane = submit_lanes.Plan(Path("lane.toml"), "outputs/__no_such_project__", ("1",), ())
    found = submit_lanes.problems(config, lane, ())
    assert any("exactly one of mdocs and frames_pattern" in problem for problem in found)


def test_without_series_a_frames_lane_leaves_them_to_init():
    config = copy.deepcopy(_lane("gag-bin8"))
    del config["run"]["series"]
    lane = submit_lanes.plan(config, Path("lane.toml"))
    assert lane.series == ()
    new = submit_lanes.Plan(Path("lane.toml"), "outputs/__no_such_project__", (), lane.stages)
    assert "--tilt-series" not in submit_lanes.init_command(config, new)
    # A dry run of a new project cannot know them yet, and says so.
    assert submit_lanes.submit(new, lane.stages, dry_run=True)


def test_without_series_a_stack_lane_finds_its_stacks(tmp_path):
    for series in ("TS_A", "TS_B"):
        (tmp_path / f"{series}.mrc").write_bytes(b"")
    (tmp_path / "TS_A.mrc.mdoc").write_text("")
    config = copy.deepcopy(_lane("ribo-bin8"))
    del config["run"]["series"]
    config["data"]["stack"] = str(tmp_path / "{series}.mrc")
    assert submit_lanes.plan(config, Path("lane.toml")).series == ("TS_A", "TS_B")

    config["data"]["stack"] = str(tmp_path / "{series}.st")
    with pytest.raises(SystemExit, match="no file matches"):
        submit_lanes.plan(config, Path("lane.toml"))


def test_an_existing_project_gives_every_series_it_has_manifests_for(tmp_path):
    (tmp_path / "manifests").mkdir()
    for series in ("039", "096"):
        (tmp_path / "manifests" / f"{series}.json").write_text("{}")
    assert submit_lanes.project_series(str(tmp_path)) == ("039", "096")


def test_motion_binning_reaches_motioncor3():
    config = copy.deepcopy(_lane("gag-bin8"))
    config["motion"]["ftbin"] = 2
    _assert_valid_commands(config, "ftbin")
    steps = dict(run_series.build_steps(config, Path("p"), "TS_01"))
    command = steps["prepare-tilt-series"]
    assert command[command.index("--motioncor3-ftbin") + 1] == "2"


def test_eer_settings_reach_motioncor3():
    config = copy.deepcopy(_lane("gag-bin8"))
    config["motion"].update({"eer_sampling": 2, "ftbin": 2, "eer_fractions": 12})
    _assert_valid_commands(config, "eer")
    command = dict(run_series.build_steps(config, Path("p"), "TS_01"))["prepare-tilt-series"]
    assert command[command.index("--motioncor3-eer-sampling") + 1] == "2"
    assert command[command.index("--motioncor3-eer-fractions") + 1] == "12"


def test_motioncor3_is_not_left_to_torch_to_find_the_gpu():
    steps = dict(run_series.build_steps(_lane("gag-bin8"), Path("p"), "TS_01"))
    command = steps["prepare-tilt-series"]
    assert command[command.index("--device") + 1] == "cuda"
    # Nor is pytom, which refused the same way when torch could not see the GPU.
    command = steps["pick-particles"]
    assert command[command.index("--device") + 1] == "cuda"

    config = copy.deepcopy(_lane("gag-bin8"))
    config["motion"]["backend"] = "average"
    command = dict(run_series.build_steps(config, Path("p"), "TS_01"))["prepare-tilt-series"]
    assert "--device" not in command


def test_a_symmetric_template_cuts_the_search():
    steps = dict(run_series.build_steps(_lane("ryr1-bin4"), Path("p"), "039"))
    command = steps["pick-particles"]
    assert command[command.index("--pytom-z-axis-symmetry") + 1] == "4"
    # A lane that says nothing about symmetry renders nothing.
    assert "--pytom-z-axis-symmetry" not in dict(
        run_series.build_steps(_lane("gag-bin8"), Path("p"), "TS_01"))["pick-particles"]


def test_an_expected_count_reaches_picking_and_never_beside_a_count():
    config = _lane("ribo-mdc")
    config["pick"].pop("number_of_particles", None)
    config["pick"]["expected_particles_per_tomogram"] = 300
    _assert_valid_commands(config, "expected")
    pick = dict(run_series.build_steps(config, Path("p"), "TS_X"))["pick-particles"]
    assert pick[pick.index("--pytom-expected-particles") + 1] == "300"
    assert "--pytom-number-of-particles" not in pick
    config["pick"]["number_of_particles"] = 600
    with pytest.raises(SystemExit, match="keep one"):
        run_series.build_steps(config, Path("p"), "TS_X")


def _labels(config: dict) -> dict[str, tuple[str | None, str | None]]:
    """Per step: its --variant and its --alignment-variant."""
    def value(command, option):
        return command[command.index(option) + 1] if option in command else None
    return {
        name: (value(command, "--variant"), value(command, "--alignment-variant"))
        for name, command in run_series.build_steps(config, Path("outputs/p"), "161")
    }


def test_a_lane_aligning_on_its_own_labels_its_alignment_and_reads_by_that_label():
    labels = _labels(tomllib.loads(BRANCH.read_text()))
    shared = ("prepare-tilt-series", "align-tilt-series", "qc-coarse-alignment")
    assert all(labels[step] == (None, None) for step in shared)
    for step in ("fine-align-tilt-series", "build-ctf-stack", "estimate-ctf"):
        assert labels[step] == ("aretomo", None), step
    for step in ("build-final-aligned-stack", "correct-ctf", "reconstruct-tomogram"):
        assert labels[step] == ("bin8-aretomo", "aretomo"), step
    for step in ("segment-tomogram", "pick-particles", "extract-particles"):
        assert labels[step] == ("bin8-aretomo", None), step


def test_a_bead_lane_aligning_on_its_own_labels_its_fiducial_steps_too():
    config = tomllib.loads(TRUNK.read_text())
    config["lane"]["alignment_variant"] = "beads-again"
    labels = _labels(config)
    for step in ("generate-fiducial-seed", "track-fiducials", "fine-align-tilt-series"):
        assert labels[step] == ("beads-again", None), step
    assert labels["reconstruct-tomogram"] == ("bin8", "beads-again")
    _assert_valid_commands(config, "trunk with alignment_variant")


def test_a_lane_that_shares_the_alignment_renders_as_before():
    labels = _labels(tomllib.loads(TRUNK.read_text()))
    assert all(alignment is None for _, alignment in labels.values())
    assert labels["fine-align-tilt-series"] == (None, None)
    assert labels["build-ctf-stack"] == (None, None)
    assert labels["build-final-aligned-stack"] == ("bin8", None)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("bin8", "must differ from \\[lane\\] variant"),
        ("two words", "must be a label"),
        ("-leading", "must be a label"),
        (5, "must be a label"),
    ],
)
def test_an_alignment_variant_that_cannot_work_is_refused(value, message):
    config = tomllib.loads(TRUNK.read_text())
    config["lane"]["alignment_variant"] = value
    with pytest.raises(SystemExit, match=message):
        run_series.build_steps(config, Path("outputs/p"), "161")


def test_an_alignment_variant_is_refused_for_series_entered_after_alignment():
    config = {
        "lane": {"name": "t", "input": "tomograms", "variant": "bin8",
                 "alignment_variant": "aretomo"},
        "run": {"project": "outputs/p"},
    }
    with pytest.raises(SystemExit, match="enters them after alignment"):
        run_series.build_steps(config, Path("outputs/p"), "161")
