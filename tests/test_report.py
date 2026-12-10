"""The post-picking report, on a synthetic project that has every kind of page.

Three series: TS_A has gone through picking with membranes, a CTF fit and a
saved correlation map; TS_B stopped at its tomogram; TS_C has a manifest and
nothing else. The registry, ids, lineage and files are shaped as the real
steps write them, so the lookups the report shares with the other commands
are exercised as they are in a lane.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import mrcfile
import numpy as np
import pytest
import torch
import zarr
from typer.testing import CliRunner

from cryoet_pipeline import cli
from cryoet_pipeline.artifacts import ArtifactRegistry
from cryoet_pipeline.models import (
    AlignmentTransform,
    Artifact,
    ArtifactKind,
    AxisOrder,
    TiltAlignment,
    TiltImage,
    TiltSeriesManifest,
)
from cryoet_pipeline.reports.collect import (
    QC_STEPS,
    PickTable,
    QcRecord,
    SeriesArtifacts,
    SeriesReport,
    SummaryRow,
    _per_view_residuals,
    lineage_qc,
    load_alignment,
    load_ctf,
    load_picks,
    load_series,
    map_agreement,
    per_view_table,
    summary_row,
    written_again_after_use,
)
from cryoet_pipeline.reports.imaging import (
    choose_depths,
    crop_centered,
    random_positions,
    rank_bands,
    sphere_sections,
)
from cryoet_pipeline.reports.timing import (
    STEPS,
    StepTime,
    Timing,
    duration,
    expected_steps,
    load_step_runs,
    panel_lines,
    series_timing,
    short_duration,
    table_cell,
    took,
    written_by,
)
from cryoet_pipeline.rotations import relion_euler_to_matrix, resample_volume_zyx
from cryoet_pipeline.score_preview import score_preview_from_volume, write_score_preview

pytest.importorskip("matplotlib")

from matplotlib.figure import Figure  # noqa: E402

from cryoet_pipeline.reports import imaging, style  # noqa: E402
from cryoet_pipeline.reports.sections import alignment as alignment_pages  # noqa: E402
from cryoet_pipeline.reports.sections import ctf, front, gallery, picking  # noqa: E402
from cryoet_pipeline.reports.sections import tomogram as tomogram_pages  # noqa: E402

_ANGLES = [-40.0, -20.0, 0.0, 20.0, 40.0]
# Dose-symmetric: 0 deg first, then +20, -20, +40, -40. PriorRecordDose is the
# dose before each exposure, so it follows acquisition, not the file order.
_PRIOR_DOSE = {2: 0.0, 3: 3.0, 1: 6.0, 4: 9.0, 0: 12.0}
_SHAPE = (40, 96, 128)
_VOXEL = 10.0
_SIGMA = 0.01


def test_the_report_has_a_page_for_everything_each_series_has(tmp_path: Path) -> None:
    project = _project(tmp_path)

    result = CliRunner().invoke(
        cli.app, ["report", "--project", str(project), "--variant", "bin8"]
    )

    assert result.exit_code == 0, result.output
    pdf = project / "reports" / "report-bin8.pdf"
    assert pdf.read_bytes().startswith(b"%PDF")
    # Front: title, contents, table, warnings; no picks-per-tomogram chart, since
    # only one series has picks. TS_A: tilt alignment, aligned tilts, CTF,
    # tomogram, membranes, picks, pick scores, correlation map, two gallery
    # pages. TS_B: tomogram. TS_C: a page saying there is nothing yet.
    # Appendix: one table.
    assert "(17 pages)" in result.output
    assert "could not be shown" not in result.output


def test_picks_per_tomogram_is_a_bar_per_series_with_picks() -> None:
    rows = [
        SummaryRow(series, None, 41, None, None, None, None, None, picks, above, None, {})
        for series, picks, above in (("TS_1", 700, 40), ("TS_2", 650, None), ("TS_3", None, None))
    ]

    figure = front.picks_per_tomogram_page(rows)

    axes = figure.axes[0]
    assert [label.get_text() for label in axes.get_yticklabels()] == ["TS_1", "TS_2"]


def test_a_contents_line_keeps_name_note_and_page_apart() -> None:
    """EMPIAR-11830's series name ran through its note on the contents page (2026-11-10)."""

    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    def row(series: str) -> SummaryRow:
        return SummaryRow(series, None, 41, None, None, None, None, None, 1022, 511, None, {})

    long_rows = [row("01082023_BrnoKrios_Arctis_WebUI_Position_1")]
    layout = front.contents_layout(long_rows)
    assert layout.columns == 1

    with matplotlib.rc_context(style.RC):  # type: ignore[arg-type]
        page = front.contents_pages(long_rows, {long_rows[0].series: 5})[0]()
        renderer = FigureCanvasAgg(page).get_renderer()
        # After the page's title and subtitle: the name, its note, its page number.
        name, note, number = (text.get_window_extent(renderer) for text in page.texts[2:5])

    assert page.texts[3].get_text() == "1,022 picks, 511 above the height"
    assert name.x1 < note.x0
    assert note.x1 < number.x0
    assert number.x1 <= 0.975 * page.bbox.x1

    # Short names keep two columns and the note where it always was.
    short = front.contents_layout([row("TS_01"), row("TS_43")])
    assert (short.columns, short.note_at, short.number_at) == (2, 0.14, 0.43)
    # One column holds half as many lines per page.
    many = [row(f"01082023_BrnoKrios_Arctis_WebUI_Position_{n}") for n in range(30)]
    assert len(front.contents_pages(many, {})) == 2
    assert len(front.contents_pages([row(f"TS_{n:02d}") for n in range(30)], {})) == 1


def test_alignment_pairs_each_tilt_with_its_residual_and_its_beads(tmp_path: Path) -> None:
    project = _project(tmp_path)
    registry = ArtifactRegistry.load(project / "artifacts.json")
    tomogram = registry.get("TS_A:tomogram:fine:bin8")

    info = load_alignment(registry, tomogram, lineage_qc(registry, [tomogram]))

    assert info is not None
    assert info.method == "gold beads"
    assert info.z_value.tolist() == [4, 3, 2, 1, 0]
    # The last table tiltalign printed, not the earlier fit's.
    assert info.residual_nm is not None
    assert info.residual_nm.tolist() == [0.6, 0.4, 0.3, 0.5, 1.1]
    # One bead was lost on the last tilt.
    assert info.points_per_view is not None
    assert info.points_per_view.tolist() == [6, 6, 6, 6, 5]
    assert info.aligned_z_values == (4, 3, 2, 1, 0)
    assert info.fiducial_count == 6
    # A tomogram that was never aligned here has no alignment to show, and that is fine.
    plain = registry.get("TS_B:tomogram:fine")
    assert load_alignment(registry, plain, {}) is None


def test_a_per_tilt_table_for_other_tilts_is_not_paired() -> None:
    table = (
        " view   rotation    tilt    deltilt     mag      dmag      skew    resid-nm\n"
        "    1      85.0     -20.0     0.00    1.0000    0.0000      0.00      0.30\n"
        "    2      85.0      20.0     0.00    1.0000    0.0000      0.00      0.40\n"
    )

    assert [row["resid-nm"] for row in per_view_table(table)] == [0.3, 0.4]
    assert _per_view_residuals(table, np.asarray([-20.0, 20.0])) is not None
    assert _per_view_residuals(table, np.asarray([-25.0, 25.0])) is None
    assert _per_view_residuals(table, np.asarray([-20.0, 0.0, 20.0])) is None


# --- AreTomo2: projection matching in place of tracked points ---------------------------


def _aretomo_report(root: Path) -> SeriesReport:
    project = _project(root, aretomo=True)
    registry = ArtifactRegistry.load(project / "artifacts.json")
    return load_series(registry, cli._report_artifacts(registry, _manifest("TS_A"),
                                                       variant="bin8"))


def _page_text(figure: Figure) -> str:
    return "\n".join(
        [text.get_text() for text in figure.texts]
        + [text.get_text() for axes in figure.axes for text in axes.texts]
        + [axes.get_title(loc="left") for axes in figure.axes]
    )


def test_an_aretomo_alignment_is_read_from_aretomo_s_own_log(tmp_path: Path) -> None:
    """Position_1 of EMPIAR-11830 (2026-11-10) got a page of 'could not be read'.

    AreTomo2 has no tiltalign table, no residual file and no tracking stack; what
    it prints is projection matching, which its QC already judges. The page reads
    the same log, pairs the last pass with the aligned views by tilt, and its
    mean is the number the QC judged.
    """

    report = _aretomo_report(tmp_path)

    info = report.alignment
    assert info is not None and info.method == "AreTomo2"
    assert info.residual_nm is None and info.points_per_view is None
    matching = info.projection_matching
    assert matching is not None and matching.last_pass_nm is not None
    # Solved angles -37..+43 (nominal + 3); the last pass printed the nominal ones
    # and skipped 0 deg. 1.25 A per pixel: 0.125 nm.
    assert info.tilt_angle_deg.tolist() == [-37.0, -17.0, 3.0, 23.0, 43.0]
    np.testing.assert_allclose(matching.last_pass_nm, [0.125, 0.0625, np.nan, 0.0625, 0.25])
    fine = report.qc["fine_alignment"].document
    assert matching.pass_mean_nm[-1] == pytest.approx(fine["last_pass_correction_mean_nm"])
    assert matching.pass_max_nm[-1] == pytest.approx(fine["last_pass_correction_max_nm"])
    np.testing.assert_allclose(matching.pass_mean_nm, [(5 + 1 + 0.5 + 2 + 10) / 5 * 0.125,
                                                       (1 + 0.5 + 0.5 + 2) / 4 * 0.125])
    assert matching.stop_nm == pytest.approx(0.25)
    assert info.per_view_measure() is not None
    assert info.per_view_measure()[1] == "last-pass shift"  # type: ignore[index]


def test_projection_matching_is_paired_by_tilt_or_not_at_all() -> None:
    from cryoet_pipeline.reports.collect import load_projection_matching

    angles = np.asarray([-37.0, -17.0, 3.0, 23.0])

    def log(tilts: list[float]) -> str:
        rows = "".join(f"  {tilt:6.2f}  {0.3:8.2f}  {0.4:8.2f}\n" for tilt in tilts)
        return f"# Projection matching measurements\n# tilt angle   x shift   y shift\n{rows}\n"

    def read(text: str, offset: float | None = 3.0) -> object:
        return load_projection_matching(text, angles=angles, pixel_angstrom=10.0,
                                        tilt_offset_deg=offset)

    # Printed after the offset, as solved: paired with no shift.
    after = read(log([-37.0, -17.0, 3.0, 23.0]))
    assert after is not None and after.last_pass_nm is not None  # type: ignore[attr-defined]
    np.testing.assert_allclose(after.last_pass_nm, [0.5] * 4)  # type: ignore[attr-defined]
    # Printed before it, as collected: paired once the offset is added.
    before = read(log([-40.0, -20.0, 0.0, 20.0]))
    assert before is not None and before.last_pass_nm is not None  # type: ignore[attr-defined]
    # Neither: the passes are still drawn, but no tilt is given a number.
    neither = read(log([-38.5, -18.5, 1.5, 21.5]))
    assert neither is not None and neither.last_pass_nm is None  # type: ignore[attr-defined]
    assert neither.pass_mean_nm.tolist() == [0.5]  # type: ignore[attr-defined]
    # Without a known offset only the printed tilts themselves are tried.
    assert read(log([-40.0, -20.0, 0.0, 20.0]), offset=None).last_pass_nm is None  # type: ignore[attr-defined]
    # Two rows naming one view are not paired.
    assert read(log([-37.0, -37.05, 3.0])).last_pass_nm is None  # type: ignore[attr-defined]
    assert read("AreTomo2 printed nothing of the kind\n") is None


def test_the_aretomo_alignment_page_draws_aretomo_s_own_numbers(tmp_path: Path) -> None:
    report = _aretomo_report(tmp_path)

    page = alignment_pages.alignment_page(report)

    text = _page_text(page)
    for missing in ("could not be read", "not on disk", "no residual file"):
        assert missing not in text
    assert "AreTomo2 projection matching · 5 of 5 tilts aligned" in text
    assert "last-pass shift 0.12 nm" in text
    assert "AreTomo2 1.1.3" in text
    assert "Last pass: mean 0.12 nm, largest 0.25 nm\n  (2.0 px)" in text
    # 2.0 px is not under AreTomo2's 2 px: the QC warned, and the page says so.
    assert "Passes: 2 in 2 rounds, last not under 2 px" in text
    assert "round 1\naxis 86.7°" in text and "round 2\naxis 83.7°" in text
    assert "searched in whole degrees, -15° to +15°" in text
    assert "undone" not in [text.get_text() for text in page.axes[1].texts]
    assert "Tilt axis 84.1° given, 83.2° solved" in text
    assert "Tilt angles shifted by +3.00°" in text
    last, passes = page.axes[0], page.axes[1]
    np.testing.assert_allclose(last.lines[0].get_ydata(), [0.125, 0.0625, np.nan, 0.0625, 0.25])
    np.testing.assert_allclose(last.lines[0].get_xdata(), [-37.0, -17.0, 3.0, 23.0, 43.0])
    assert [line.get_label() for line in passes.lines[:2]] == ["largest shift", "mean shift"]
    np.testing.assert_allclose(passes.lines[1].get_ydata(), [0.4625, 0.125])
    # A first pass ten times the rest must not flatten them onto the stop line.
    assert passes.get_yscale() == "log"
    assert passes.lines[2].get_ydata()[0] == pytest.approx(0.25)
    # Here the passes span less than a decade, and still get numbers.
    low, high = passes.get_ylim()
    shown = [tick for tick in passes.get_yticks() if low <= tick <= high]
    assert len(shown) >= 2

    tilts = _page_text(alignment_pages.aligned_tilts_page(report))
    assert "+43.0° · last-pass shift 0.25 nm · the largest" in tilts
    # A tilt the last pass skipped is never the largest, even listed first:
    # max() keeps a leading NaN, since nothing compares greater than it.
    matching = report.alignment.projection_matching  # type: ignore[union-attr]
    assert matching is not None
    skipped_first = replace(report.alignment, projection_matching=replace(  # type: ignore[type-var]
        matching, last_pass_nm=np.asarray([np.nan, 0.1, 0.3, 0.2, 0.1])
    ))
    assert alignment_pages._worst_view(skipped_first, list(range(5))) == 2


def _aretomo_log(passes: list[tuple[float, ...]]) -> str:
    """A log shaped as Position_1's (EMPIAR-11830, 10 November 2026): two coarse axis
    searches, the tilt offset, then 3 rounds of 2 passes with an axis search before
    rounds 2 and 3. Each pass gives its views shifts of the listed lengths, in px."""

    tilts = [-6.0, 9.0, 12.0]
    text = ("Pre-align tilt series\nInitial estimate of tilt axes:\nNew tilt axis: 86.73\n\n"
            "Initial estimate of tilt axes:\nNew tilt axis: 86.73\n\n"
            "Determine tilt angle offset.\nTilt offset:    12.00,  CC: 0.0050\n\n")
    for number, lengths in enumerate(passes):
        if number in (2, 4):
            axis = 83.70 if number == 2 else 83.21
            text += ("CommonLine: Line Size = 3996\nScores of potential tilt axes.\n"
                     f"Best tilt axis:    0, Score:   0.16366\n\nInitial estimate of tilt axes:\n"
                     f"New tilt axis: {axis:.2f}\n\n")
        text += "Rot center Z:     0.00     53.30     53.30\n\n"
        text += "# Projection matching measurements\n# tilt angle   x shift   y shift\n"
        text += "".join(f"  {tilt:6.2f}  {length:8.2f}  {0.0:8.2f}\n"
                        for tilt, length in zip(tilts, lengths, strict=True))
        text += "\n\n"
    return (text + "Start Fourier cropping ......\n  image    0 has been processed.\n"
            "Total time: 93.36 sec\n")


def test_projection_matching_is_read_in_rounds_with_the_passes_aretomo_undid() -> None:
    from cryoet_pipeline.reports.collect import load_projection_matching

    angles = np.asarray([-6.0, -3.0, 9.0, 12.0])
    real_like = [(68.0, 1.0, 9.0), (1.0, 0.5, 0.8), (6.0, 2.0, 1.0), (0.5, 0.4, 0.9),
                 (2.4, 1.0, 1.0), (0.9, 0.2, 0.5)]

    matching = load_projection_matching(_aretomo_log(real_like), angles=angles,
                                        pixel_angstrom=10.0, tilt_offset_deg=12.0)

    assert matching is not None
    assert matching.pass_round.tolist() == [1, 1, 2, 2, 3, 3]
    assert matching.round_axis_deg == (86.73, 83.70, 83.21)
    # Every round ended under 2 px, so nothing was undone; the 0.00 'Rot center Z'
    # and 'Best tilt axis' lines are not taken for rows.
    assert not matching.pass_undone.any()
    np.testing.assert_allclose(matching.pass_max_nm, [68.0, 1.0, 6.0, 0.9, 2.4, 0.9])
    # -3 deg is the reference, which AreTomo2 never prints.
    assert np.isnan(matching.last_pass_nm[1])  # type: ignore[index]

    # The last round's second pass moved a view further than its first, and above
    # 2 px: AreTomo2 went back to the first and ended the round.
    worse = real_like[:5] + [(3.0, 0.2, 0.5)]
    undone = load_projection_matching(_aretomo_log(worse), angles=angles, pixel_angstrom=10.0,
                                      tilt_offset_deg=12.0)
    assert undone is not None
    assert undone.pass_undone.tolist() == [False] * 5 + [True]
    # Not larger than the last kept: kept, though still above 2 px.
    kept = load_projection_matching(_aretomo_log(real_like[:5] + [(2.2, 0.2, 0.5)]),
                                    angles=angles, pixel_angstrom=10.0, tilt_offset_deg=12.0)
    assert kept is not None and not kept.pass_undone.any()
    # Larger than the last kept but under 2 px: the 2 px test comes first, so kept.
    # (A round always makes a second pass, however small its first was.)
    small = load_projection_matching(_aretomo_log(real_like[:4] + [(1.0, 0.2, 0.5),
                                                                   (1.5, 0.2, 0.5)]),
                                     angles=angles, pixel_angstrom=10.0, tilt_offset_deg=12.0)
    assert small is not None and not small.pass_undone.any()


def test_an_undone_last_pass_is_named_on_the_page(tmp_path: Path) -> None:
    report = _aretomo_report(tmp_path)
    assert report.alignment is not None and report.alignment.projection_matching is not None
    matching = report.alignment.projection_matching
    report.alignment = replace(report.alignment, projection_matching=replace(
        matching, pass_round=np.asarray([1, 1]), round_axis_deg=(86.73,),
        pass_undone=np.asarray([False, True]),
    ))

    page = alignment_pages.alignment_page(report)

    assert page.axes[0].get_title(loc="left").endswith(", a pass AreTomo2 undid")
    passes = page.axes[1]
    assert [text.get_text() for text in passes.texts].count("undone") == 1
    # Drawn hollow, over the largest shift of the second pass.
    hollow = passes.collections[-1]
    assert hollow.get_offsets().tolist() == [[2.0, pytest.approx(matching.pass_max_nm[1])]]
    assert "Passes: 2, last not under 2 px" in _page_text(page)


def test_aretomo3_passes_are_read_in_pairs_with_no_stop_line() -> None:
    """AreTomo3 runs two passes at a time and undoes the second when its largest
    shift is larger than the first's, under 2 px or not (CAreTomoMain::mProjAlign);
    it prints no new axis before the pair after its second thickness measurement,
    so a round must be a pair, not what lies between two axes."""

    from cryoet_pipeline.reports.collect import load_projection_matching

    angles = np.asarray([-6.0, -3.0, 9.0, 12.0])
    tilts = [-6.0, 9.0, 12.0]
    largest = [9.0, 1.0, 2.0, 1.5, 1.0, 1.2, 0.8, 0.6, 0.7, 0.5, 0.4, 0.3]
    text = "Initial estimate of tilt axes:\nNew tilt axis: 86.73\n\n"
    for number, length in enumerate(largest):
        if number % 2 == 0 and number // 2 in (1, 2, 4, 5):
            axis = 85.0 + number / 10.0
            text += f"Initial estimate of tilt axes:\nNew tilt axis: {axis:.2f}\n\n"
        text += "# Projection matching measurements\n# tilt angle   x shift   y shift\n"
        text += "".join(f"  {tilt:6.2f}  {size:8.2f}  {0.0:8.2f}\n"
                        for tilt, size in zip(tilts, (length, 0.1, 0.1), strict=True))
        text += "\n\n"

    three = load_projection_matching(text, angles=angles, pixel_angstrom=10.0,
                                     tilt_offset_deg=None, aretomo3=True)

    assert three is not None and three.stop_nm is None
    assert three.pass_round.tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    assert three.round_axis_deg == (86.73, 85.2, 85.4, 85.4, 85.8, 86.0)
    # Larger than the first of its pair, though under 2 px: undone.
    assert three.pass_undone.tolist() == [False, False, False, False, False, True,
                                          False, False, False, False, False, False]
    # AreTomo2 reads the same log by its own rule: rounds between axes, a stop line.
    two = load_projection_matching(text, angles=angles, pixel_angstrom=10.0,
                                   tilt_offset_deg=None)
    assert two is not None and two.stop_nm == pytest.approx(2.0)
    assert two.pass_round.tolist() == [1, 1, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5]


def test_an_aretomo3_alignment_gets_its_own_page(tmp_path: Path) -> None:
    project = _project(tmp_path, aretomo3=True)
    registry = ArtifactRegistry.load(project / "artifacts.json")
    report = load_series(registry, cli._report_artifacts(registry, _manifest("TS_A"),
                                                         variant="bin8"))
    info = report.alignment
    assert info is not None and info.method == "AreTomo3"
    matching = info.projection_matching
    assert matching is not None and matching.stop_nm is None
    assert matching.pass_round.tolist() == [1, 1]
    # Printed with the nominal angles, which are the solved ones: paired.
    assert matching.last_pass_nm is not None

    page = alignment_pages.alignment_page(report)

    text = _page_text(page)
    assert "AreTomo3 projection matching · 5 of 5 tilts aligned" in text
    assert "AreTomo3 tracks no points" in text and "AreTomo2" not in text
    assert "the stop line" not in text and "stops below" not in text
    # No 2 px rule, so neither "last under 2 px" nor "last not under 2 px".
    assert "Passes: 2" in text and "2 px" not in text
    assert "Aligned as a slab 25 nm thick (200 px)" in text
    assert "specimen measured 19 nm (150 px)" in text
    assert "whole degrees" not in text
    assert "Tilt offset not measured (TiltCor 0)" in text


def test_the_numbers_stay_on_the_page(tmp_path: Path) -> None:
    """Position_1's 'Last pass: mean 0.07 nm, largest 0.17 nm (0.9 px)' ran off the
    right edge of the page (2026-11-10); the synthetic line is as long."""

    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    report = _aretomo_report(tmp_path)

    with matplotlib.rc_context(style.RC):  # type: ignore[arg-type]
        page = alignment_pages.alignment_page(report)
        style.tidy_figure_text(page)
        canvas = FigureCanvasAgg(page)
        canvas.draw()
        renderer = canvas.get_renderer()
        numbers = page.axes[2]
        assert numbers.get_title(loc="left") == "In numbers"
        right = max(text.get_window_extent(renderer).x1 for text in numbers.texts)

    assert right <= 0.975 * page.bbox.x1
    lines = numbers.texts[0].get_text().splitlines()
    assert "Last pass: mean 0.12 nm, largest 0.25 nm" in lines
    assert "  (2.0 px)" in lines


def test_left_out_tilts_sit_where_the_solved_offset_puts_them(tmp_path: Path) -> None:
    """AreTomo2 moved Position_1 by +12 deg; a left-out tilt has no solved angle of its own."""

    report = _aretomo_report(tmp_path)
    assert report.alignment is not None
    report.alignment = replace(report.alignment, excluded_z_values=(2,))

    assert alignment_pages._excluded_angles(report, report.alignment) == [0.0]
    assert alignment_pages._excluded_angles(report, report.alignment, solved=True) == [3.0]
    page = alignment_pages.alignment_page(report)
    assert "Left out (as collected): +0°" in _page_text(page)
    marks = page.axes[0].collections[0].get_offsets()
    assert marks[:, 0].tolist() == [3.0]


def test_the_summary_row_names_aretomo_s_number_and_the_solved_tilt_range(
    tmp_path: Path,
) -> None:
    report = _aretomo_report(tmp_path)

    row = summary_row(report)

    assert row.residual_is_projection_matching
    assert row.residual_nm == pytest.approx(
        report.qc["fine_alignment"].document["last_pass_correction_mean_nm"]
    )
    # The angles the tomogram was built with, as the other pages show them.
    assert row.tilt_range_deg == (-37.0, 43.0)
    table = front.summary_table_pages([row])[0]()
    cells = [cell.get_text().get_text() for cell in table.axes[0].tables[0].get_celld().values()]
    assert "0.12 *" in cells
    assert "* AreTomo, which has no residual" in "\n".join(text.get_text()
                                                           for text in table.texts)


def test_the_report_has_its_pages_for_an_aretomo_alignment(tmp_path: Path) -> None:
    project = _project(tmp_path, aretomo=True)

    result = CliRunner().invoke(
        cli.app, ["report", "--project", str(project), "--variant", "bin8"]
    )

    assert result.exit_code == 0, result.output
    assert "(17 pages)" in result.output
    assert "could not be shown" not in result.output


def test_a_slab_shows_each_pick_at_the_size_of_its_sphere_there() -> None:
    centres = np.asarray([20.0, 23.0, 26.0, 40.0])

    radii = sphere_sections(centres, plane=20.0, half_width=2.0, radius=5.0)

    # Inside the slab: full size. One voxel beyond its edge: smaller. Far away: absent.
    assert radii[0] == pytest.approx(5.0)
    assert radii[1] == pytest.approx(np.sqrt(25.0 - 1.0))
    assert radii[2] == pytest.approx(np.sqrt(25.0 - 16.0))
    assert np.isnan(radii[3])


def test_the_mask_radius_is_converted_to_tomogram_voxels(tmp_path: Path) -> None:
    project = _project(tmp_path)
    registry = ArtifactRegistry.load(project / "artifacts.json")
    report = load_series(
        registry,
        SeriesArtifacts(
            manifest=_manifest("TS_A"),
            picks=registry.get("TS_A:picks:full:pytom-match-pick:bin8"),
            tomogram=registry.get("TS_A:tomogram:fine:bin8"),
            template=registry.get("TS_A:template:bin8"),
            template_mask=registry.get("TS_A:template_mask:bin8"),
        ),
    )
    assert report.template is not None and report.tomogram is not None
    # Same voxel size: the mask radius as recorded.
    assert report.particle_radius_px == pytest.approx(6.0)
    # A template at half the tomogram's voxel size has a radius half as many tomogram voxels.
    report.template = replace(report.template, voxel_spacing_angstrom=_VOXEL / 2.0)
    assert report.particle_radius_px == pytest.approx(3.0)
    assert "mask" in report.particle_radius()[1]


def test_the_ctf_page_knows_the_binning_it_was_fitted_at(tmp_path: Path) -> None:
    project = _project(tmp_path)
    registry = ArtifactRegistry.load(project / "artifacts.json")
    ctf_model = registry.get("TS_A:ctf_model:ctffind5")

    table = load_ctf(registry, ctf_model, _manifest("TS_A"), lineage_qc(registry, [ctf_model]))

    assert table.fit_binning == 2
    assert ctf.fit_sampling(table) == "fitted at bin 2 (2.70 Å per pixel, Nyquist 5.4 Å)"


def test_a_gallery_tile_shows_its_particle_in_the_template_frame() -> None:
    """The tile turns a particle back by pytom's angles, as averaging does.

    `relion_euler_to_matrix` documents both directions: resampled with `A.T`, a
    template shows how it appears in the tomogram at that orientation; resampled
    with `A`, a particle cut from the tomogram comes back into the template's
    frame, which is what averaging does with pytom's angles. So a template put
    into a volume one way must come back out of the gallery looking like the
    template, and not when the angles are ignored or applied the other way. The
    object has no part that every turn leaves in place, so only the right turn
    can match it.
    """

    box = 25
    grid = np.mgrid[0:box, 0:box, 0:box] - (box - 1) / 2.0
    template = np.zeros((box, box, box), np.float32)
    for x, y, z, width in ((7, 0, 0, 1.5), (0, 4, 0, 1.5), (0, 0, -5, 1.5), (-3, -3, 2, 1.5)):
        squared = (grid[2] - x) ** 2 + (grid[1] - y) ** 2 + (grid[0] - z) ** 2
        template += np.exp(-squared / (2 * width**2)).astype(np.float32)
    matrix = relion_euler_to_matrix(40.0, 65.0, 110.0)
    in_tomogram = resample_volume_zyx(torch.from_numpy(template), matrix.T, np.zeros(3),
                                      device=torch.device("cpu")).numpy()
    volume = np.zeros((60, 60, 60), np.float32)
    volume[18:43, 18:43, 18:43] = in_tomogram

    def tile(rotation: np.ndarray | None) -> list[np.ndarray]:
        return gallery.oriented_views(volume, (30.0, 30.0, 30.0), rotation, offset_px=0.0,
                                      half=12, low_pass_angstrom=None,
                                      voxel_spacing_angstrom=10.0, slab_px=1)

    reference = imaging.central_views(template, 1)

    def agreement(views: list[np.ndarray]) -> float:
        return min(float(np.corrcoef(np.nan_to_num(view).ravel(), expected.ravel())[0, 1])
                   for view, expected in zip(views, reference, strict=True))

    assert agreement(tile(matrix)) > 0.95
    # Ignoring the angles, or applying them the other way round, does not.
    assert agreement(tile(None)) < 0.5
    assert agreement(tile(matrix.T)) < 0.5


def test_picks_carry_the_angles_and_low_pass_of_their_search(tmp_path: Path) -> None:
    project = _project(tmp_path)
    registry = ArtifactRegistry.load(project / "artifacts.json")

    table = load_picks(registry.get("TS_A:picks:full:pytom-match-pick:bin8"))

    assert table.has_orientations
    assert table.low_pass_angstrom == pytest.approx(25.0)
    assert table.template_box_px == 16


def test_the_score_overview_puts_every_tomogram_on_one_sigma_axis() -> None:
    reports = [_scored_report(f"TS_{number}", strong) for number, strong in
               ((1, 30), (2, 90), (3, 5), (4, 0))]
    contents = {"TS_1": 7, "TS_2": 14, "TS_3": 21, "TS_4": 28}

    builders = picking.score_overview_pages(reports, contents)
    figure = builders[0]()

    # Three tomograms to a page, one to a row.
    assert len(builders) == 2
    titled = [axes for axes in figure.axes if axes.get_title(loc="left")]
    assert [axes.get_title(loc="left").split(" · ")[0] for axes in titled] == [
        "TS_1", "TS_2", "TS_3"
    ]
    assert titled[1].get_title(loc="left").endswith("p. 14")
    # Each row is the same curve twice: on a log rank axis and on a linear one.
    assert [axes.get_xscale() for axes in figure.axes] == ["log", "linear"] * 3
    # Shared, and wide enough for the best pick of all and the floor of all.
    assert len({axes.get_ylim() for axes in figure.axes}) == 1
    low, high = figure.axes[0].get_ylim()
    assert low < 5.33 and high > max(float(report.picks.sigma.max()) for report in reports)
    assert len(picking.score_overview_pages((reports * 3)[:10], contents)) == 4


def test_the_score_overview_gives_each_its_own_axis_without_sigma() -> None:
    reports = [_scored_report("TS_1", 30), _scored_report("TS_2", 10, sigma=None)]

    figure = picking.score_overview_pages(reports, {})[0]()

    panels = [axes for axes in figure.axes if axes.get_title(loc="left")]
    assert panels[1].get_ylabel() == "Score (pytom LCCmax)"


def test_report_text_shows_at_most_three_decimals() -> None:
    """Floats printed to all their digits, as a QC warning on the cluster wrote them."""

    assert style.tidy_numbers(
        "fitted at 3.360000086016002 angstrom/pixel and applied at 13.440000344064009"
    ) == "fitted at 3.36 angstrom/pixel and applied at 13.44"
    # Three decimals or fewer stay as written, and so do dotted names.
    assert style.tidy_numbers("0.2679 nm, sd 0.209, 5.000 px, Dynamo 1.1.591") == (
        "0.268 nm, sd 0.209, 5.000 px, Dynamo 1.1.591"
    )
    assert style.tidy_numbers("0.30000000000000004, 2.0000, -53.50001°") == "0.3, 2, -53.5°"
    # A small number keeps its digits rather than becoming a misleading zero.
    assert style.tidy_numbers("chance 0.0000123") == "chance 1.23e-05"


def test_a_page_is_tidied_but_not_its_verbatim_text() -> None:
    figure = Figure()
    figure.text(0.0, 1.0, "residual 5.420793299877795 px")
    figure.text(0.0, 0.5, "pixel_size_angstrom = 1.1883", gid=style.VERBATIM)
    table = figure.add_subplot().table(cellText=[["0.30000000000000004"]])

    style.tidy_figure_text(figure)

    texts = {text.get_text() for text in figure.texts}
    assert texts == {"residual 5.421 px", "pixel_size_angstrom = 1.1883"}
    assert [cell.get_text().get_text() for cell in table.get_celld().values()] == ["0.3"]


def test_an_existing_report_is_kept_unless_asked(tmp_path: Path) -> None:
    project = _project(tmp_path)
    runner = CliRunner()
    first = runner.invoke(cli.app, ["report", "--project", str(project), "--series", "TS_B"])
    second = runner.invoke(cli.app, ["report", "--project", str(project), "--series", "TS_B"])

    assert first.exit_code == 0, first.output
    assert second.exit_code != 0
    assert "--overwrite" in second.output


def test_an_ambiguous_series_is_reported_rather_than_fatal(tmp_path: Path) -> None:
    """Two pick lists and no label: that series says why, the others are drawn."""

    project = _project(tmp_path)
    registry = ArtifactRegistry.load(project / "artifacts.json")
    original = registry.get("TS_A:picks:full:pytom-match-pick:bin8")
    registry.add(
        Artifact.model_validate(
            {
                **original.model_dump(mode="json"),
                "id": "TS_A:picks:full:pytom-match-pick:sweep",
                "variant": "sweep",
            }
        )
    )
    registry.commit(project / "artifacts.json")

    result = CliRunner().invoke(cli.app, ["report", "--project", str(project)])

    assert result.exit_code == 0, result.output
    assert re.search(r"TS_A: picks: found 2 candidates", result.output)


def test_ctf_rows_pair_with_views_by_z_value_and_take_their_dose(tmp_path: Path) -> None:
    project = _project(tmp_path)
    registry = ArtifactRegistry.load(project / "artifacts.json")
    manifest = _manifest("TS_A")
    ctf_model = registry.get("TS_A:ctf_model:ctffind5")

    table = load_ctf(registry, ctf_model, manifest, lineage_qc(registry, [ctf_model]))

    # The fitted stack excludes nothing here but is ordered by the alignment,
    # which lists z values 4..0: row i is the alignment's transform i.
    assert table.z_value.tolist() == [4, 3, 2, 1, 0]
    assert table.tilt_angle_deg.tolist() == [40.0, 20.0, 0.0, -20.0, -40.0]
    assert table.dose is not None
    assert table.dose.tolist() == [_PRIOR_DOSE[z] for z in (4, 3, 2, 1, 0)]
    assert table.fit_resolution_angstrom is not None
    assert table.fit_resolution_angstrom[table.nearest_view(0.0)] == pytest.approx(8.0)
    assert table.nyquist_angstrom == pytest.approx(5.4)


def test_qc_documents_come_from_this_result_and_not_another_lane(tmp_path: Path) -> None:
    project = _project(tmp_path)
    registry = ArtifactRegistry.load(project / "artifacts.json")
    # A second lane's reconstruction of the same series, which failed.
    other = _write_json(tmp_path / "other_qc.json", {"status": "fail", "warnings": ["bin4"]})
    registry.add(
        Artifact(
            id="TS_A:tomogram:fine:bin4",
            kind=ArtifactKind.TOMOGRAM,
            path=tmp_path / "missing.zarr",
            parent_ids=["TS_A:alignment:fine"],
            variant="bin4",
            parameters={"tilt_series_id": "TS_A"},
        )
    )
    registry.add(
        Artifact(
            id="TS_A:qc:reconstruction:fine:bin4",
            kind=ArtifactKind.QC,
            path=other,
            parent_ids=["TS_A:tomogram:fine:bin4"],
            parameters={"qc_type": "fine_reconstruction", "tilt_series_id": "TS_A"},
        )
    )

    records = lineage_qc(registry, [registry.get("TS_A:picks:full:pytom-match-pick:bin8")])

    assert records["fine_reconstruction"].status == "pass"
    # The picking QC's status is read from its document, not the registry entry.
    assert records["particle_picking"].status == "warning"
    assert records["fine_alignment"].warnings == ("one view has a large residual",)
    assert "ctf_estimation" in records


def test_a_map_read_with_its_axes_swapped_fails_the_check(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    volume = rng.normal(0.0, 0.002, size=(20, 30, 30)).astype(np.float32)
    x = rng.integers(2, 28, size=12).astype(float)
    y = rng.integers(2, 28, size=12).astype(float)
    z = rng.integers(2, 18, size=12).astype(float)
    score = rng.uniform(0.08, 0.15, size=12)
    volume[z.astype(int), y.astype(int), x.astype(int)] = score
    table = PickTable(x_px=x, y_px=y, z_px=z, score=score)

    right = score_preview_from_volume(volume, slab_thickness_px=5)
    swapped = score_preview_from_volume(np.swapaxes(volume, 1, 2), slab_thickness_px=5)

    assert map_agreement(right, table) == pytest.approx(1.0)
    assert map_agreement(swapped, table) < 0.5


def test_bands_are_thirds_of_the_ranking_shown_at_evenly_spaced_ranks() -> None:
    bands = rank_bands(30, 4)

    assert [band.name for band in bands] == ["high", "middle", "low"]
    assert [(band.first_rank, band.last_rank) for band in bands] == [(1, 10), (11, 20), (21, 30)]
    assert bands[0].positions.tolist() == [0, 3, 6, 9]
    assert bands[2].positions.tolist() == [20, 23, 26, 29]
    # Fewer picks than tiles: every pick is shown once, and empty bands are dropped.
    assert [band.positions.tolist() for band in rank_bands(2, 4)] == [[0], [1]]


def test_random_positions_sit_at_pick_depths_inside_the_volume() -> None:
    depths = np.asarray([12.0, 14.0, 19.0])

    positions = random_positions((40, 96, 128), 8, depths, 50, seed=7)

    assert set(positions[:, 0].tolist()) <= {12, 14, 19}
    assert positions[:, 1].min() >= 8 and positions[:, 1].max() <= 96 - 1 - 8
    assert positions[:, 2].min() >= 8 and positions[:, 2].max() <= 128 - 1 - 8
    assert np.array_equal(positions, random_positions((40, 96, 128), 8, depths, 50, seed=7))


def test_depths_follow_the_map_slabs_and_spread_over_a_thin_specimen() -> None:
    preview = score_preview_from_volume(np.zeros((40, 4, 4), np.float32), slab_thickness_px=10)

    # Picks spread through the depth: one slab per quartile.
    # Quartiles 12.5, 20 and 27.5 fall in two slabs; the middle one's neighbour fills in.
    spread = choose_depths(40, np.asarray([5.0, 15.0, 25.0, 35.0]), preview, 2)
    assert [(depth.start, depth.stop) for depth in spread] == [(10, 20), (20, 30), (30, 40)]
    assert [depth.center for depth in spread] == [14, 24, 34]
    # A thin specimen: all quartiles in one slab, so its neighbours are shown too.
    thin = choose_depths(40, np.asarray([21.0, 22.0, 23.0, 24.0]), preview, 2)
    assert [(depth.start, depth.stop) for depth in thin] == [(10, 20), (20, 30), (30, 40)]
    # Without a map, slabs of the asked half-width around the quartiles.
    plain = choose_depths(40, np.asarray([21.0, 22.0, 23.0, 24.0]), None, 2)
    assert all(depth.stop - depth.start == 5 for depth in plain)


def test_a_crop_past_the_edge_is_padded_rather_than_shifted() -> None:
    volume = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)

    box = crop_centered(volume, (0, 0, 0), 2)

    assert box.shape == (5, 5, 5)
    assert box[2, 2, 2] == volume[0, 0, 0]
    assert np.isnan(box[0, 0, 0])


def test_loading_keeps_going_past_a_part_it_cannot_read(tmp_path: Path) -> None:
    project = _project(tmp_path)
    registry = ArtifactRegistry.load(project / "artifacts.json")
    summary = registry.get("TS_A:ctf_model:ctffind5").parameters["summary_path"]
    Path(summary).write_text("1 not-a-number\n")

    report = load_series(
        registry,
        SeriesArtifacts(
            manifest=_manifest("TS_A"),
            picks=registry.get("TS_A:picks:full:pytom-match-pick:bin8"),
            tomogram=registry.get("TS_A:tomogram:fine:bin8"),
            ctf_model=registry.get("TS_A:ctf_model:ctffind5"),
        ),
    )

    assert report.ctf is None
    assert any(problem.startswith("CTF:") for problem in report.problems)
    assert report.picks is not None and report.picks.count == 36
    assert report.correlation is not None
    assert report.correlation.agreement == pytest.approx(1.0)


def _scored_report(series: str, strong: int, *, sigma: float | None = _SIGMA) -> SeriesReport:
    """Picks shaped like a real search: `strong` high peaks, then a long flat tail."""

    rng = np.random.default_rng(len(series) + strong)
    scores = np.concatenate(
        [rng.uniform(0.09, 0.17, strong), rng.uniform(0.066, 0.075, 240)]
    )
    zeros = np.zeros(scores.size)
    return SeriesReport(
        artifacts=SeriesArtifacts(manifest=_manifest(series)),
        picks=PickTable(
            x_px=zeros, y_px=zeros, z_px=zeros, score=scores, search_sigma=sigma,
            floor_sigma=5.33 if sigma is not None else None,
        ),
    )


# --- the synthetic project -------------------------------------------------------------


def _project(root: Path, *, aretomo: bool = False, aretomo3: bool = False) -> Path:
    """`aretomo`: TS_A aligned by AreTomo2, as its backend registers it, not by beads;
    `aretomo3` by AreTomo3."""

    project = root / "project"
    (project / "manifests").mkdir(parents=True)
    for series in ("TS_A", "TS_B", "TS_C"):
        (project / "manifests" / f"{series}.json").write_text(
            _manifest(series).model_dump_json(indent=1)
        )
    registry = ArtifactRegistry.empty()
    _full_series(project, registry, aretomo=aretomo, aretomo3=aretomo3)
    _tomogram_only(project, registry)
    registry.write(project / "artifacts.json")
    return project


def _manifest(series: str) -> TiltSeriesManifest:
    return TiltSeriesManifest(
        tilt_series_id=series,
        source_mdoc=Path(f"{series}.mdoc"),
        raw_pixel_spacing_angstrom=1.25,
        images=[
            TiltImage(
                z_value=z,
                tilt_angle_deg=angle,
                subframe_path=f"{series}_{z}.tif",
                num_subframes=8,
                pixel_spacing_angstrom=1.25,
                binning=1,
                metadata={"PriorRecordDose": str(_PRIOR_DOSE[z])},
            )
            for z, angle in enumerate(_ANGLES)
        ],
    )


def _full_series(
    project: Path, registry: ArtifactRegistry, *, aretomo: bool = False, aretomo3: bool = False
) -> None:
    series = "TS_A"
    rng = np.random.default_rng(11)
    out = project / series
    out.mkdir()
    alignment = (_aretomo_alignment(out, series, registry, aretomo3=aretomo3)
                 if aretomo or aretomo3 else _bead_alignment(out, series, registry, rng))
    _after_alignment(out, series, registry, rng, alignment)


# AreTomo2's solved tilts are the nominal ones moved by the offset it measured.
_ARETOMO_OFFSET = 3.0
# Two passes as AreTomo2 prints them: (printed tilt, dx, dy) in pixels of the stack
# it read. The last leaves out the 0 deg view, and prints the tilts before the
# offset; both are unsettled from its source, so the reader must cope with either.
_ARETOMO_PASSES = (
    [(-40.0, 3.0, 4.0), (-20.0, 1.0, 0.0), (0.0, 0.0, 0.5), (20.0, -2.0, 0.0), (40.0, 6.0, 8.0)],
    [(-40.0, 0.6, 0.8), (-20.0, 0.3, 0.4), (20.0, 0.0, -0.5), (40.0, 1.2, 1.6)],
)


def _aretomo_alignment(
    out: Path, series: str, registry: ArtifactRegistry, *, aretomo3: bool = False
) -> Artifact:
    """A fine alignment shaped as AretomoAlignmentBackend registers it, with its log and QC.

    `aretomo3`: as AreTomo3 leaves it, with the nominal angles (no tilt offset), its
    two passes one pair, the thickness it measured and no 2 px rule.
    """

    import subprocess

    from cryoet_pipeline.backends.aretomo_alignment import _qc as aretomo_qc
    from cryoet_pipeline.backends.command_log import command_log_text

    pixel = 1.25
    offset = 0.0 if aretomo3 else _ARETOMO_OFFSET
    alignment_path = out / "fine_alignment.json"
    alignment_path.write_text(
        TiltAlignment(
            tilt_series_id=series,
            backend="aretomo",
            stage="fine",
            input_stack_id=f"{series}:tilt_stack",
            input_binning=1,
            tilt_axis_angle_deg=83.2,
            transform_semantics="global",
            transforms=[
                AlignmentTransform(
                    z_value=z, tilt_angle_deg=_ANGLES[z] + offset, a11=1.0, a12=0.0,
                    a21=0.0, a22=1.0, shift_x_px=0.0, shift_y_px=0.0,
                )
                for z in range(5)
            ],
        ).model_dump_json()
    )
    stdout = "Rotation align score: 0.912345\n"
    # AreTomo2: a round per pass here, each after a search of the tilt axis.
    # AreTomo3: one pair, after its coarse search; the second axis is never printed.
    for rows, axis in zip(_ARETOMO_PASSES, (86.73, 83.70), strict=True):
        if not aretomo3 or axis == 86.73:
            stdout += f"Initial estimate of tilt axes:\nNew tilt axis: {axis:.2f}\n\n"
        stdout += "# Projection matching measurements\n# tilt angle   x shift   y shift\n"
        # As CProjAlignMain.cpp prints them (test_aretomo_alignment's fixture).
        stdout += "".join(f"  {t:6.2f}  {dx:8.2f}  {dy:8.2f}\n" for t, dx, dy in rows) + "\n"
    command = (["AreTomo3", "-InPrefix", "in.mrc", "-OutDir", "out"] if aretomo3
               else ["AreTomo2", "-InMrc", "in.mrc", "-OutMrc", "out.mrc"])
    version = "AreTomo3 2.3.3" if aretomo3 else "AreTomo2 1.1.3"
    log = out / "fine_aretomo.log"
    log.write_text(command_log_text(
        (command, subprocess.CompletedProcess(command, 0, stdout=stdout, stderr=""))
    ))
    alignment = _artifact(
        f"{series}:alignment:fine", ArtifactKind.ALIGNMENT, alignment_path, series,
        parameters={"backend": "aretomo", "stage": "fine", "excluded_z_values": [],
                    "aretomo_log_path": str(log), "raw_pixel_spacing_angstrom": pixel,
                    "applied_tilt_angle_offset_deg": None if aretomo3 else offset},
        # Only AreTomo3's name tells the two apart: the backend writes this for both.
        software_versions={"aretomo": version},
    )
    registry.add(alignment)
    report = aretomo_qc(
        alignment_id=alignment.id, manifest=_manifest(series), version=version,
        image_count=5, excluded_before=[], dark_z=[], pixel=pixel,
        align_z_px=200 if aretomo3 else 600,
        measured_thickness_px=150 if aretomo3 else None,
        initial_axis=84.1, axes=[83.2] * 5, tilt_cor=not aretomo3, aretomo3=aretomo3,
        offsets=[offset] * 5, passes=[list(rows) for rows in _ARETOMO_PASSES],
        rotation_scores=[0.91], residual_warning_nm=0.8, residual_failure_nm=1.5,
    )
    _qc(registry, out, series, "fine_alignment", alignment.id, report.model_dump(mode="json"))
    return alignment


def _bead_alignment(
    out: Path, series: str, registry: ArtifactRegistry, rng: np.random.Generator
) -> Artifact:
    alignment_path = out / "fine_alignment.json"
    alignment_path.write_text(
        TiltAlignment(
            tilt_series_id=series,
            backend="imod",
            stage="fine",
            input_stack_id=f"{series}:tilt_stack",
            input_binning=4,
            tilt_axis_angle_deg=85.0,
            transform_semantics="global",
            transforms=[
                AlignmentTransform(
                    z_value=z, tilt_angle_deg=_ANGLES[z], a11=1.0, a12=0.0, a21=0.0, a22=1.0,
                    shift_x_px=0.0, shift_y_px=0.0,
                )
                for z in (4, 3, 2, 1, 0)
            ],
        ).model_dump_json()
    )
    # Beads tracked on a bin4 stack, in the alignment's view order; one bead is lost
    # on the steepest tilt.
    tracking_path = out / "tracking.mrc"
    tracking_images = rng.normal(0.0, 1.0, size=(5, 64, 72)).astype(np.float32)
    beads = [(10.0, 12.0), (30.0, 40.0), (50.0, 20.0), (60.0, 50.0), (20.0, 55.0), (40.0, 8.0)]
    residual_rows = []
    for view in range(5):
        for number, (x, y) in enumerate(beads):
            if view == 4 and number == 5:
                continue
            tracking_images[view, int(y) - 1 : int(y) + 2, int(x) - 1 : int(x) + 2] -= 4.0
            residual_rows.append(f"{x:.2f} {y:.2f} {view} 0.10 -0.20")
    with mrcfile.new(tracking_path) as handle:
        handle.set_data(tracking_images)
        handle.voxel_size = 5.0
    tracking = _artifact(f"{series}:aligned_tilt_stack:fiducial", ArtifactKind.ALIGNED_TILT_STACK,
                         tracking_path, series, pixel_spacing_angstrom=5.0, binning=4,
                         parameters={"purpose": "fiducial_tracking",
                                     "included_z_values": [4, 3, 2, 1, 0]})
    registry.add(tracking)
    model = _artifact(f"{series}:fiducial_model", ArtifactKind.FIDUCIAL_MODEL, out / "beads.json",
                      series, parents=[tracking.id], parameters={"backend": "imod-beadtrack"})
    registry.add(model)
    residual_file = out / "fine.resid"
    residual_file.write_text(f"{len(residual_rows)} residuals\n" + "\n".join(residual_rows) + "\n")
    log = out / "tiltalign.log"
    table = "".join(
        f"  {view:3d}  85.0  {_ANGLES[z]:7.1f}  0.00  1.0000  0.0000  0.00  {residual:6.2f}\n"
        for view, (z, residual) in enumerate(zip((4, 3, 2, 1, 0), (0.6, 0.4, 0.3, 0.5, 1.1),
                                                 strict=True), 1)
    )
    header = " view   rotation    tilt    deltilt     mag      dmag      skew    resid-nm\n"
    # An earlier fit's table comes first, as tiltalign prints one per fit.
    log.write_text(header + table.replace("1.10", "9.99") + "\n\n" + header + table + "\n")
    alignment = _artifact(f"{series}:alignment:fine", ArtifactKind.ALIGNMENT, alignment_path,
                          series, parents=[tracking.id, model.id],
                          parameters={"stage": "fine", "tiltalign_log_path": str(log),
                                      "residual_file_path": str(residual_file),
                                      "excluded_z_values": []})
    registry.add(alignment)
    _qc(registry, out, series, "fine_alignment", alignment.id,
        {"status": "warning", "warnings": ["one view has a large residual"],
         "residual_mean_nm": 1.4, "residual_sd_nm": 0.3, "fiducial_count": 6,
         "global_leave_out_error_nm": 1.6, "projection_point_count": 29,
         "pruned_point_count": 1, "applied_tilt_angle_offset_deg": 0.4,
         "recommended_x_axis_tilt_deg": -0.2, "minimum_tilt_rotation_deg": 85.0})
    return alignment


def _after_alignment(
    out: Path, series: str, registry: ArtifactRegistry, rng: np.random.Generator,
    alignment: Artifact,
) -> None:
    ctf_stack = _artifact(f"{series}:aligned_tilt_stack:bin2", ArtifactKind.ALIGNED_TILT_STACK,
                          out / "ctf_stack.mrc", series, parents=[alignment.id], binning=2)
    registry.add(ctf_stack)
    summary = out / "ctffind.txt"
    fits = [14.0, 10.0, 8.0, 11.0, 15.0]
    summary.write_text(
        "# view defocus1 defocus2 azimuth phase cc fit\n"
        + "".join(
            f"{view} {30000 + 400 * view:.1f} {29000 + 400 * view:.1f} 30.0 0.0 0.12 {fit}\n"
            for view, fit in enumerate(fits, 1)
        )
    )
    diagnostic = out / "diagnostic.mrc"
    with mrcfile.new(diagnostic) as handle:
        handle.set_data(rng.normal(size=(5, 32, 32)).astype(np.float32))
    ctf_model = _artifact(
        f"{series}:ctf_model:ctffind5", ArtifactKind.CTF_MODEL, out / "ctf.defocus", series,
        parents=[ctf_stack.id, alignment.id],
        parameters={
            "backend": "ctffind5", "summary_path": str(summary),
            "diagnostic_path": str(diagnostic), "voltage_kv": 300.0,
            "spherical_aberration_mm": 2.7, "amplitude_contrast": 0.07,
            "pixel_spacing_angstrom": 2.7, "hint_defocus_um": 3.05,
        },
    )
    registry.add(ctf_model)
    _qc(registry, out, series, "ctf_estimation", ctf_model.id,
        {"status": "pass", "warnings": [], "nyquist_angstrom": 5.4, "mean_defocus_um": 3.1})

    corrected_path = out / "corrected.mrc"
    with mrcfile.new(corrected_path) as handle:
        handle.set_data(rng.normal(size=(5, _SHAPE[1], _SHAPE[2])).astype(np.float32))
        handle.voxel_size = _VOXEL
    corrected = _artifact(f"{series}:aligned_tilt_stack:ctf_corrected:bin8",
                          ArtifactKind.ALIGNED_TILT_STACK, corrected_path, series,
                          parents=[ctf_model.id, alignment.id], variant="bin8",
                          pixel_spacing_angstrom=_VOXEL, binning=8,
                          parameters={"purpose": "ctf_corrected",
                                      "included_z_values": [4, 3, 2, 1, 0]})
    registry.add(corrected)

    volume = rng.normal(0.0, 1.0, size=_SHAPE).astype(np.float32)
    picks_xyz = _particles(rng)
    zz, yy, xx = np.mgrid[0 : _SHAPE[0], 0 : _SHAPE[1], 0 : _SHAPE[2]]
    for x, y, z in picks_xyz[:24]:
        volume -= 3.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2 + (zz - z) ** 2) / (2 * 2.5**2))
    tomogram_path = out / "tomogram.zarr"
    zarr.save(tomogram_path, volume)
    tomogram = _artifact(
        f"{series}:tomogram:fine:bin8", ArtifactKind.TOMOGRAM, tomogram_path, series,
        parents=[corrected.id, alignment.id], variant="bin8",
        parameters={"tomogram_branch": "full", "included_z_values": [0, 1, 2, 3, 4],
                    "excluded_z_values": [], "ctf_corrected": True},
        shape=_SHAPE, axis_order=AxisOrder.ZYX, pixel_spacing_angstrom=_VOXEL,
    )
    registry.add(tomogram)
    _qc(registry, out, series, "fine_reconstruction", tomogram.id,
        {"status": "pass", "warnings": []})

    membrane = np.zeros(_SHAPE, dtype=np.uint8)
    membrane[11:13, 10:80, 15:110] = 1
    segmentation_path = out / "segmentation.zarr"
    zarr.save(segmentation_path, membrane)
    segmentation = _artifact(
        f"{series}:segmentation:full:membrain-seg:bin8", ArtifactKind.SEGMENTATION,
        segmentation_path, series, parents=[tomogram.id], variant="bin8",
        shape=_SHAPE, axis_order=AxisOrder.ZYX, pixel_spacing_angstrom=_VOXEL,
    )
    registry.add(segmentation)
    _qc(registry, out, series, "tomogram_segmentation", segmentation.id,
        {"status": "pass", "warnings": [], "foreground_fraction": float(membrane.mean())})

    box = 16
    grid = np.mgrid[0:box, 0:box, 0:box] - (box - 1) / 2.0
    radius_sq = (grid**2).sum(axis=0)
    template_path = out / "template.mrc"
    with mrcfile.new(template_path) as handle:
        handle.set_data((-np.exp(-radius_sq / (2 * 3.0**2))).astype(np.float32))
        handle.voxel_size = _VOXEL
    mask_path = out / "mask.mrc"
    with mrcfile.new(mask_path) as handle:
        handle.set_data((radius_sq <= 36).astype(np.float32))
        handle.voxel_size = _VOXEL
    template = _artifact(f"{series}:template:bin8", ArtifactKind.TEMPLATE, template_path,
                         series, parents=[tomogram.id], variant="bin8")
    registry.add(template)
    template_mask = _artifact(f"{series}:template_mask:bin8", ArtifactKind.TEMPLATE_MASK,
                              mask_path, series, parents=[template.id], variant="bin8",
                              parameters={"template_id": template.id})
    registry.add(template_mask)
    _qc(registry, out, series, "template_preparation", template.id,
        {"status": "pass", "warnings": [], "emdb_id": "EMD-0000", "low_pass_angstrom": 20.0,
         "mask_radius_px": 6.0, "inverted": True})

    # pytom writes its whole job, the low-pass and template box among it.
    job = _write_json(out / "job.json", {"low_pass": 25.0, "template_shape": [16, 16, 16]})
    match = _artifact(
        f"{series}:template_match:pytom-match-pick:bin8", ArtifactKind.TEMPLATE_MATCH,
        job, series,
        parents=[tomogram.id, segmentation.id, template.id, template_mask.id], variant="bin8",
    )
    registry.add(match)

    scores = np.concatenate([rng.uniform(0.09, 0.16, 24), rng.uniform(0.05, 0.065, 12)])
    angles = rng.uniform(0.0, 180.0, size=(len(scores), 3))
    star = out / "particles.star"
    star.write_text(
        "data_\n\nloop_\n_rlnCoordinateX #1\n_rlnCoordinateY #2\n_rlnCoordinateZ #3\n"
        "_rlnAngleRot #4\n_rlnAngleTilt #5\n_rlnAnglePsi #6\n_rlnLCCmax #7\n"
        + "".join(
            f"{x} {y} {z} {rot:.2f} {tilt:.2f} {psi:.2f} {s:.6f}\n"
            for (x, y, z), (rot, tilt, psi), s in zip(picks_xyz, angles, scores, strict=True)
        )
    )
    score_volume = np.abs(rng.normal(0.0, 0.015, size=_SHAPE)).astype(np.float32)
    for (x, y, z), s in zip(picks_xyz, scores, strict=True):
        score_volume[z, y, x] = s
    preview_path = out / "scores_preview.npz"
    write_score_preview(score_preview_from_volume(score_volume, slab_thickness_px=12),
                        preview_path)
    sigma = scores / _SIGMA
    picking_qc = _write_json(
        out / "picking_qc.json",
        {
            "status": "warning", "warnings": ["the picks fill the whole thickness"],
            "particle_count": len(scores), "search_sigma": _SIGMA, "search_space": 1.0e7,
            "one_false_positive_sigma": 5.33, "score_cut_off_sigma": float(sigma.min()),
            "excess_over_noise_at_cut_off": 30.0, "coordinate_z_sd": 5.0,
            "uniform_z_sd": 7.0,
        },
    )
    picks = _artifact(
        f"{series}:picks:full:pytom-match-pick:bin8", ArtifactKind.PICKS, star, series,
        parents=[match.id], variant="bin8",
        parameters={
            "backend": "pytom-match-pick", "input_tomogram_id": tomogram.id,
            "segmentation_id": segmentation.id, "qc_path": str(picking_qc),
            "pytom_scores_preview_path": str(preview_path),
            "pytom_template_path": str(template_path),
            "pytom_template_mask_path": str(mask_path),
            "pytom_job_json_path": str(job),
        },
    )
    registry.add(picks)
    registry.add(
        Artifact(
            id=f"{series}:qc:picking:pytom-match-pick:bin8",
            kind=ArtifactKind.QC,
            path=picking_qc,
            parent_ids=[picks.id],
            variant="bin8",
            parameters={"qc_type": "particle_picking", "tilt_series_id": series,
                        "status": "pass"},
        )
    )


def _tomogram_only(project: Path, registry: ArtifactRegistry) -> None:
    series = "TS_B"
    path = project / series / "tomogram.zarr"
    path.parent.mkdir()
    zarr.save(path, np.random.default_rng(5).normal(size=(24, 48, 64)).astype(np.float32))
    registry.add(
        _artifact(
            f"{series}:tomogram:fine", ArtifactKind.TOMOGRAM, path, series,
            parameters={"tomogram_branch": "full", "included_z_values": [1, 2, 3]},
            shape=(24, 48, 64), axis_order=AxisOrder.ZYX, pixel_spacing_angstrom=13.5,
        )
    )


def _particles(rng: np.random.Generator) -> list[tuple[int, int, int]]:
    """36 well separated positions inside the specimen layer, z 12..28."""

    chosen: list[tuple[int, int, int]] = []
    while len(chosen) < 36:
        candidate = (int(rng.integers(10, 118)), int(rng.integers(10, 86)),
                     int(rng.integers(12, 28)))
        if all(sum((a - b) ** 2 for a, b in zip(candidate, other, strict=True)) > 64
               for other in chosen):
            chosen.append(candidate)
    return chosen


def _artifact(
    artifact_id: str,
    kind: ArtifactKind,
    path: Path,
    series: str,
    *,
    parents: list[str] | None = None,
    variant: str | None = None,
    parameters: dict[str, object] | None = None,
    **fields: object,
) -> Artifact:
    if not path.exists() and path.suffix in {".mrc", ".defocus", ".json"}:
        path.write_text("")
    return Artifact(
        id=artifact_id,
        kind=kind,
        path=path,
        parent_ids=parents or [],
        variant=variant,
        parameters={"tilt_series_id": series, **(parameters or {})},
        **fields,  # type: ignore[arg-type]
    )


def _qc(
    registry: ArtifactRegistry,
    out: Path,
    series: str,
    qc_type: str,
    parent: str,
    document: dict[str, object],
) -> None:
    path = _write_json(out / f"{qc_type}_qc.json", document)
    registry.add(
        Artifact(
            id=f"{series}:qc:{qc_type}:{parent.split(':', 1)[1]}",
            kind=ArtifactKind.QC,
            path=path,
            parent_ids=[parent],
            parameters={"qc_type": qc_type, "tilt_series_id": series,
                        "status": document.get("status")},
        )
    )


def _write_json(path: Path, document: dict[str, object]) -> Path:
    path.write_text(json.dumps(document))
    return path


def test_aligned_tilts_page_shows_only_views_the_stack_holds() -> None:
    """correct-ctf can leave out the highest tilts; the page must not reach for them.

    On ryr1-bin8 (2026-10-19) every series lost z 0, its most negative tilt,
    and the page failed for all five with "no slice for z value 0".
    """

    import numpy as np

    from cryoet_pipeline.reports.collect import AlignmentInfo
    from cryoet_pipeline.reports.sections.alignment import _left_out_for_ctf, _shown_views

    alignment = AlignmentInfo(
        method="gold beads",
        z_value=np.arange(7, dtype=np.int64),
        tilt_angle_deg=np.asarray([-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0]),
        # The largest residual is on the view that was left out.
        residual_nm=np.asarray([0.9, 0.2, 0.3, 0.1, 0.4, 0.2, 0.5]),
        points_per_view=None,
        point_xy=None,
        point_view=None,
        tracking_stack=None,
        tracking_pixel_angstrom=None,
        aligned_stack=None,
        aligned_pixel_angstrom=None,
        aligned_z_values=(1, 2, 3, 4, 5, 6),
        excluded_z_values=(),
        fiducial_count=None,
        tilt_axis_angle_deg=None,
    )

    views = _shown_views(alignment)

    assert views and 0 not in views
    assert views == sorted(views)
    # The worst residual still shown is the worst among the views kept.
    assert 6 in views
    # And the page says which one is missing.
    assert _left_out_for_ctf(alignment) == [-60.0]


def test_ctf_page_colours_tilts_without_thon_rings(tmp_path: Path) -> None:
    """Yellow for a tilt kept with an interpolated defocus, red for one left out.

    The defocus drawn for both is the model's, the one corrected with, not the
    value CTFFIND settled on without rings.
    """

    from matplotlib.colors import to_rgba

    from cryoet_pipeline.reports import style

    project = _project(tmp_path)
    registry = ArtifactRegistry.load(project / "artifacts.json")
    ctf_model = registry.get("TS_A:ctf_model:ctffind5")
    # Rows follow the alignment, z 4..0; the model interpolated z 4 and z 0 and
    # left z 0 out.
    ctf_model.path.write_text(
        "1 0 0.0 0.0 0.0 3\n"
        + "".join(
            f"{view} {view} 0.0 0.0 {nm:.1f} {nm:.1f} 0.0\n"
            for view, nm in enumerate((2500.0, 3080.0, 3120.0, 3160.0, 3900.0), 1)
        )
    )
    flagged = ctf_model.model_copy(
        update={
            "parameters": {
                **ctf_model.parameters,
                "interpolated_z_values": [4, 0],
                "excluded_z_values": [0],
            }
        }
    )

    table = load_ctf(registry, flagged, _manifest("TS_A"), lineage_qc(registry, [flagged]))

    assert table.interpolated is not None and table.left_out is not None
    assert table.interpolated.tolist() == [True, False, False, False, True]
    assert table.left_out.tolist() == [False, False, False, False, True]
    # The model's defocus where it interpolated, CTFFIND's elsewhere.
    assert table.mean_defocus_um[0] == pytest.approx(2.5)
    assert table.mean_defocus_um[4] == pytest.approx(3.9)
    assert table.mean_defocus_um[2] == pytest.approx((31200 + 30200) / 2 / 1e4)

    colours = ctf._view_colours(table)
    assert tuple(colours[0]) == to_rgba(style.INTERPOLATED_COLOUR)
    assert tuple(colours[4]) == to_rgba(style.LEFT_OUT_COLOUR)

    long_warning = "2 of 5 views stopped at the low end of the fit range ... no Thon rings"
    report = SeriesReport(
        artifacts=SeriesArtifacts(manifest=_manifest("TS_A")),
        ctf=table,
        qc={"ctf_estimation": QcRecord("ctf_estimation", "warning", (long_warning,), {}, "x")},
    )
    numbers = ctf._numbers(report, table)
    assert "QC: WARN, 2 of 5 tilts without rings:" in numbers
    assert "1 left out (red), 1 kept (yellow)" in numbers
    # The full text stays on the warnings page, not in this corner.
    assert "stopped at the low end" not in numbers


def _gave_up_on_z4(registry: ArtifactRegistry) -> Artifact:
    """TS_A's CTF model with z 4, the first row, fitted to 974.7 A and left out.

    CTFFIND5 gave up at 974.7 A on Position_1 of EMPIAR-11830's +57 deg tilt
    (2026-11-10); the other fits are the fixture's.
    """

    ctf_model = registry.get("TS_A:ctf_model:ctffind5")
    Path(ctf_model.parameters["summary_path"]).write_text(
        "# view defocus1 defocus2 azimuth phase cc fit\n"
        + "".join(
            f"{view} {30000 + 400 * view:.1f} {29000 + 400 * view:.1f} 30.0 0.0 0.12 {fit}\n"
            for view, fit in enumerate((974.7, 10.0, 8.0, 11.0, 15.0), 1)
        )
    )
    ctf_model.path.write_text(
        "1 0 0.0 0.0 0.0 3\n"
        + "".join(
            f"{view} {view} 0.0 0.0 {nm:.1f} {nm:.1f} 0.0\n"
            for view, nm in enumerate((3300.0, 3080.0, 3120.0, 3160.0, 3200.0), 1)
        )
    )
    return ctf_model.model_copy(
        update={
            "parameters": {
                **ctf_model.parameters,
                "interpolated_z_values": [4],
                "excluded_z_values": [4],
            }
        }
    )


def test_a_tilt_without_rings_sets_no_scale_on_the_fit_panel(tmp_path: Path) -> None:
    """On Position_1 of EMPIAR-11830 (2026-11-10) the panel's axis ran to 1000 A.

    CTFFIND5's 974.7 A on the one tilt without rings set it, and every real fit,
    6 to 18 A, lay on the Nyquist line, so the page could not be read.
    """

    project = _project(tmp_path)
    registry = ArtifactRegistry.load(project / "artifacts.json")
    flagged = _gave_up_on_z4(registry)
    table = load_ctf(registry, flagged, _manifest("TS_A"), lineage_qc(registry, [flagged]))
    report = SeriesReport(artifacts=SeriesArtifacts(manifest=_manifest("TS_A")), ctf=table)
    # Rows follow the alignment, z 4..0: the tilt without rings is +40 deg.
    assert table.no_rings.tolist() == [True, False, False, False, False]
    assert table.tilt_angle_deg[0] == 40.0
    # Beads moved no angle, so there are no angles as collected to name.
    assert table.collected_angle_deg is None

    page = ctf.ctf_page(report)

    fit_axes = next(axes for axes in page.axes
                    if axes.get_title(loc="left") == "How far the CTF fit reached")
    bottom, top = fit_axes.get_ylim()
    assert 15.0 < top < 30.0
    assert bottom < 5.4  # Nyquist of the fitted stack
    fitted, pinned = fit_axes.collections[:2]
    assert sorted(fitted.get_offsets()[:, 1].tolist()) == [8.0, 10.0, 11.0, 15.0]
    # At the top edge, in axes fraction, where the fitted tilts are in Angstrom.
    assert pinned.get_offsets().tolist() == [[40.0, 0.95]]
    assert pinned.get_transform() is not fit_axes.transData
    legend = fit_axes.get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == ["no Thon rings: no fit limit"]
    text = _page_text(page)
    assert "+40° · no Thon rings" in text
    assert "974.7" not in text
    assert "Tilt angles are as aligned" not in text

    # The tilt nearest 0 deg without rings has no fit to give, here or in the table.
    near_zero = table.nearest_view(0.0)
    no_rings_at_zero = replace(table, interpolated=np.arange(5) == near_zero)
    with_it = replace(report, ctf=no_rings_at_zero)
    assert "At +0°: no Thon rings" in ctf._numbers(with_it, no_rings_at_zero).splitlines()
    assert summary_row(with_it).ctf_fit_near_zero_angstrom is None
    assert summary_row(report).ctf_fit_near_zero_angstrom == pytest.approx(8.0)


def test_pages_name_the_mdoc_s_angles_where_the_alignment_moved_them(tmp_path: Path) -> None:
    """Position_1 of EMPIAR-11830 (2026-11-10): AreTomo2 moved its angles by +12 deg.

    The tomogram page gave -63 to +42 deg, the summary table -51 to +54, and the
    CTF page's tilt without rings, +57 deg, is not in the mdoc, which has it at +45.
    """

    report = _aretomo_report(tmp_path / "aretomo")
    assert report.ctf is not None and report.alignment is not None
    report.ctf = replace(report.ctf, interpolated=report.ctf.z_value == 4,
                         left_out=report.ctf.z_value == 4)
    report.alignment = replace(report.alignment, aligned_z_values=(0, 1, 2, 3))

    assert ("5 of 5 tilts, -37° to +43° (mdoc: -40° to +40°)"
            in tomogram_pages._tomogram_subtitle(report))
    assert summary_row(report).tilt_range_deg == (-37.0, 43.0)
    assert report.ctf.collected_angle_deg is not None
    assert ctf._angle_note(report.ctf) == (
        " Tilt angles are as aligned, +3° from the mdoc's: the tilt without rings at +43° "
        "was collected at +40°."
    )
    assert ctf._angle_note(report.ctf) in _page_text(ctf.ctf_page(report))
    page = alignment_pages.alignment_page(report)
    assert ("Left out, no Thon rings: +43° (+40° as collected)"
            in " ".join(_page_text(page).split()))

    # Where the alignment moved no angle, there is one angle to give.
    beads = _project(tmp_path / "beads")
    registry = ArtifactRegistry.load(beads / "artifacts.json")
    plain = load_series(registry, cli._report_artifacts(registry, _manifest("TS_A"),
                                                        variant="bin8"))
    assert plain.alignment is not None
    plain.alignment = replace(plain.alignment, aligned_z_values=(0, 1, 2, 3))
    assert "5 of 5 tilts, -40° to +40° ·" in tomogram_pages._tomogram_subtitle(plain)
    text = " ".join(_page_text(alignment_pages.alignment_page(plain)).split())
    assert "Left out, no Thon rings: +40° " in text + " "
    assert "+40° (+40° as collected)" not in text


# --- run times ---------------------------------------------------------------------------

_T0 = datetime(2026, 10, 20, 8, 0, tzinfo=UTC).timestamp()

# TS_A's steps as a lane ran them: (step, start, seconds, the files it wrote).
# The fixture has no aligned stack of its own, so that step's run wrote nothing
# shown, and its time is not recorded.
_LANE_RUNS = (
    ("track-fiducials", 0, 30.0, ("beads.json",)),
    ("fine-align-tilt-series", 40, 150.0, ("fine_alignment.json", "fine_alignment_qc.json")),
    ("build-ctf-stack", 200, 30.0, ("ctf_stack.mrc",)),
    ("estimate-ctf", 240, 54.0, ("ctf.defocus", "ctf_estimation_qc.json")),
    ("build-final-aligned-stack", 300, 6.0, ()),
    ("correct-ctf", 400, 11.0, ("corrected.mrc",)),
    ("reconstruct-tomogram", 420, 12.0, ("tomogram.zarr", "fine_reconstruction_qc.json")),
    ("segment-tomogram", 500, 460.0,
     ("segmentation.zarr", "tomogram_segmentation_qc.json")),
    ("prepare-template", 1000, 20.0,
     ("template.mrc", "mask.mrc", "template_preparation_qc.json")),
    ("pick-particles", 1100, 1850.0, ("job.json", "particles.star", "picking_qc.json")),
)


def _row(series: str, step: str, start: float, seconds: float, *,
         variant: str | None = None, exit_code: int = 0) -> dict[str, object]:
    """One line of step_timings.jsonl as scripts/run_series.py writes it; old rows
    name no lane."""

    finished = datetime.fromtimestamp(_T0 + start + seconds, UTC)
    row: dict[str, object] = {
        "series": series, "step": step, "seconds": seconds, "disk_delta_bytes": 0,
        "exit_code": exit_code, "finished_at": finished.isoformat(timespec="seconds"),
    }
    if variant is not None:
        row.update(lane=f"lane-{variant}", variant=variant)
    return row


def _timed_project(root: Path, *, extra: tuple[dict[str, object], ...] = ()) -> Path:
    """The synthetic project with its lane's timings, and TS_A's files dated by them;
    what no run here wrote, such as the stack the beads were tracked on, by an
    earlier job an hour before."""

    project = _project(root)
    rows = [_row("TS_A", step, start, seconds, variant="bin8")
            for step, start, seconds, _ in _LANE_RUNS]
    with (project / "step_timings.jsonl").open("w") as handle:
        for row in (*rows, *extra):
            handle.write(json.dumps(row) + "\n")
    earlier = _T0 - 3600.0
    for path in (project / "TS_A").iterdir():
        os.utime(path, (earlier, earlier))
    for _, start, seconds, files in _LANE_RUNS:
        for name in files:
            moment = _T0 + start + seconds - 1.0
            os.utime(project / "TS_A" / name, (moment, moment))
    return project


def _timed_reports(project: Path) -> list[SeriesReport]:
    registry = ArtifactRegistry.load(project / "artifacts.json")
    runs = load_step_runs(project)
    return [
        load_series(registry, cli._report_artifacts(registry, _manifest(series), variant="bin8"),
                    runs)
        for series in ("TS_A", "TS_B", "TS_C")
    ]


def _step_seconds(timing: Timing) -> dict[str, float | None]:
    return {one.step.name: one.seconds for one in timing.steps}


def test_a_duration_reads_in_seconds_minutes_or_hours() -> None:
    assert duration(0.2) == "under 1 s"
    assert duration(12.4) == "12 s"
    assert duration(59.6) == "1 min"
    assert duration(252.0) == "4 min 12 s"
    assert duration(3599.6) == "1 h"
    # From an hour on, to the minute.
    assert duration(3899.0) == "1 h 5 min"
    assert duration(26 * 3600 + 10 * 60 + 29) == "26 h 10 min"
    assert short_duration(50.0) == "50 s"
    assert short_duration(45 * 60.0 + 10) == "45 min"
    assert short_duration(12.7 * 3600) == "12.7 h"
    assert short_duration(130 * 3600) == "130 h"


def test_a_sum_says_at_least_when_a_step_was_not_timed() -> None:
    first, second, third = STEPS[2], STEPS[3], STEPS[4]
    partial = Timing((StepTime(first, 12.0), StepTime(second, None), StepTime(third, 30.0)))
    nothing = Timing((StepTime(first, None),))
    whole = Timing((StepTime(first, 12.0), StepTime(third, 30.0)))

    assert (partial.seconds, partial.missing) == (42.0, 1)
    assert took(partial) == "took at least 42 s"
    assert took(whole) == "took 42 s"
    assert took(nothing) == "time not recorded"
    # A page no step is known to have made says nothing about time.
    assert took(Timing()) is None
    assert (table_cell(partial), table_cell(whole), table_cell(nothing)) == (
        "≥ 42 s", "42 s", "–")
    # Broken between steps, never inside a time.
    assert panel_lines(partial, 30) == [
        "Time: coarse alignment 12 s,", "  coarse check not recorded,", "  seeding 30 s"]
    assert panel_lines(nothing, 30) == []


def test_timing_rows_are_read_forgivingly(tmp_path: Path) -> None:
    rows = [
        json.dumps(_row("TS_A", "estimate-ctf", 0, 54.0, variant="bin8")),
        json.dumps(_row("TS_A", "estimate-ctf", 100, 3.0, exit_code=1)),
        json.dumps(_row("TS_A", "reconstruct-tomogram", 200, 12.0)),
        json.dumps({"series": "TS_A", "step": "correct-ctf", "seconds": "11", "exit_code": 0,
                    "finished_at": "2026-10-20T08:00:00+00:00"}),
        json.dumps({"series": "TS_A", "step": "correct-ctf", "seconds": 11.0, "exit_code": 0}),
        '{"series": "TS_A", "step": "pick-partic',
    ]
    (tmp_path / "step_timings.jsonl").write_text("\n".join(rows) + "\n")

    runs = load_step_runs(tmp_path)

    # The failed run, the text seconds, the missing time and the cut line are dropped.
    assert [(run.step, run.seconds, run.variant) for run in runs] == [
        ("estimate-ctf", 54.0, "bin8"), ("reconstruct-tomogram", 12.0, None)]
    assert runs[0].started_at == pytest.approx(_T0)
    assert load_step_runs(tmp_path / "no-such-project") == []


def test_each_step_takes_the_time_of_the_run_that_wrote_its_result(tmp_path: Path) -> None:
    """By the files' modification times, not by which row came last.

    The first decoy is the latest run of its step. The others hold a result's
    time and end before its real run, so that each would win, as the earlier of
    two runs, without the rule it is there for. None made what the report shows.
    """

    project = _timed_project(tmp_path, extra=(
        # Another lane reconstructed TS_A later, before rows named their lane.
        _row("TS_A", "reconstruct-tomogram", 5000, 100.0),
        # Picking under another label whose span holds the bin8 picks' time.
        _row("TS_A", "pick-particles", 1050, 1899.5, variant="bin4"),
        # A run that failed, and TS_B's run at TS_A's time.
        _row("TS_A", "segment-tomogram", 940, 19.5, exit_code=1),
        _row("TS_B", "prepare-template", 1000, 25.0),
        # A step no page shows, even where its span holds a result's time.
        _row("TS_A", "visualize-picks", 425, 6.5),
    ))

    first, second, third = _timed_reports(project)

    timing = first.timing
    assert _step_seconds(timing.page("alignment")) == {
        "track-fiducials": 30.0, "fine-align-tilt-series": 150.0}
    assert _step_seconds(timing.page("ctf")) == {
        "build-ctf-stack": 30.0, "estimate-ctf": 54.0, "correct-ctf": 11.0}
    assert _step_seconds(timing.page("aligned tilts")) == {"build-final-aligned-stack": None}
    assert _step_seconds(timing.page("tomogram")) == {"reconstruct-tomogram": 12.0}
    assert _step_seconds(timing.page("membranes")) == {"segment-tomogram": 460.0}
    assert _step_seconds(timing.page("picks")) == {
        "prepare-template": 20.0, "pick-particles": 1850.0}
    assert (timing.total.seconds, timing.total.missing) == (2617.0, 1)
    assert not any(problem.startswith("run times") for problem in first.problems)
    # TS_B's tomogram came with no run of its own; TS_C has nothing to time.
    assert _step_seconds(second.timing.total) == {"reconstruct-tomogram": None}
    assert third.timing.total.steps == ()


def test_a_result_written_as_its_step_ended_is_that_steps(tmp_path: Path) -> None:
    """A row's finish is cut down to the second, and a step writes as it ends.

    Shaped as ryr1's 096 and 097 were on 2026-10-14, when both lost their time:
    096's coarse alignment was written at 15:04:10 by the run its row puts at
    15:04:00-15:04:11, and 097's fine alignment at 15:07:26 by the one at
    15:07:19-15:07:26. The fractions of a second, and the runs after them, are
    made up as those runs would have run.
    """

    def at(minute: int, second: float) -> float:
        return datetime(2026, 10, 14, 15, minute, tzinfo=UTC).timestamp() + second

    def written(name: str, kind: ArtifactKind, moment: float, *parents: str) -> Artifact:
        path = tmp_path / name
        path.write_text("")
        os.utime(path, (moment, moment))
        return Artifact(id=name, kind=kind, path=path, parent_ids=list(parents))

    rows = [
        ("096", "align-tilt-series", 10.6, "15:04:11"),
        # Its own cut-down finish puts the check's start at 15:04:10.6.
        ("096", "qc-coarse-alignment", 6.4, "15:04:17"),
        ("097", "fine-align-tilt-series", 7.0, "15:07:26"),
        ("097", "build-ctf-stack", 18.0, "15:07:44"),
    ]
    (tmp_path / "step_timings.jsonl").write_text("".join(
        json.dumps({"series": series, "step": step, "seconds": seconds, "exit_code": 0,
                    "finished_at": f"2026-10-14T{finished}+00:00"}) + "\n"
        for series, step, seconds, finished in rows
    ))
    runs = load_step_runs(tmp_path)
    stack = written("stack.st", ArtifactKind.TILT_STACK, at(3, 0.0))
    coarse = written("coarse.json", ArtifactKind.ALIGNMENT, at(4, 10.8), "stack.st")
    check = written("check.json", ArtifactKind.QC, at(4, 16.5), "coarse.json")
    record = QcRecord("coarse_alignment_report", "pass", (), {}, "check.json")
    model = written("model.fid", ArtifactKind.FIDUCIAL_MODEL, at(5, 0.0))
    fine = written("fine.json", ArtifactKind.ALIGNMENT, at(7, 26.4), "model.fid")
    fit_stack = written("fit.st", ArtifactKind.ALIGNED_TILT_STACK, at(7, 43.5), "fine.json")

    first, _ = series_timing("096", [stack, coarse, check],
                             {"coarse_alignment_report": record}, runs)
    second, _ = series_timing("097", [model, fine, fit_stack], {}, runs)

    assert _step_seconds(first.page("alignment")) == {
        "align-tilt-series": 10.6, "qc-coarse-alignment": 6.4}
    assert _step_seconds(second.page("alignment")) == {
        "track-fiducials": None, "fine-align-tilt-series": 7.0}
    assert _step_seconds(second.page("ctf")) == {"build-ctf-stack": 18.0}


def test_a_result_rewritten_outside_the_runner_has_no_time(tmp_path: Path) -> None:
    project = _timed_project(tmp_path)
    # Reconstructed again by hand a day later: the file is newer than every run.
    later = _T0 + 86400.0
    os.utime(project / "TS_A" / "tomogram.zarr", (later, later))
    os.utime(project / "TS_A" / "fine_reconstruction_qc.json", (later, later))

    report = _timed_reports(project)[0]

    assert _step_seconds(report.timing.page("tomogram")) == {"reconstruct-tomogram": None}
    assert took(report.timing.page("tomogram")) == "time not recorded"
    assert table_cell(report.timing.total) == "≥ 43 min 25 s"


def test_a_project_copied_without_file_times_says_so(tmp_path: Path) -> None:
    project = _timed_project(tmp_path)
    # As cp leaves them: every file dated now, long after the runs.
    for path in (project / "TS_A").iterdir():
        os.utime(path)

    report = _timed_reports(project)[0]

    assert report.timing.total.seconds is None
    assert any(problem.startswith("run times: the timing file has 10 runs of this series, "
                                  "but none wrote the files shown here")
               for problem in report.problems)


def test_the_steps_a_result_needed_are_read_off_its_lineage() -> None:
    def made(name: str, kind: ArtifactKind, *parents: str, **parameters: object) -> Artifact:
        return Artifact(id=name, kind=kind, path=Path(name), parent_ids=list(parents),
                        parameters=dict(parameters))

    chain = [
        made("frame", ArtifactKind.CORRECTED_PROJECTION),
        made("stack", ArtifactKind.TILT_STACK, "frame"),
        made("coarse", ArtifactKind.ALIGNMENT, "stack"),
        made("tracking", ArtifactKind.ALIGNED_TILT_STACK, "stack", "coarse"),
        made("seed", ArtifactKind.FIDUCIAL_SEED_MODEL, "tracking"),
        made("model", ArtifactKind.FIDUCIAL_MODEL, "tracking", "seed"),
        made("fine", ArtifactKind.ALIGNMENT, "tracking", "model"),
        made("fit stack", ArtifactKind.ALIGNED_TILT_STACK, "stack", "fine"),
        made("ctf", ArtifactKind.CTF_MODEL, "fit stack", "fine"),
        made("final", ArtifactKind.ALIGNED_TILT_STACK, "stack", "fine"),
        made("corrected", ArtifactKind.ALIGNED_TILT_STACK, "final", "ctf"),
        made("tomogram", ArtifactKind.TOMOGRAM, "corrected", "fine"),
        made("template", ArtifactKind.TEMPLATE, "tomogram"),
        made("picks", ArtifactKind.PICKS, "tomogram"),
        made("filtered", ArtifactKind.PICKS, "picks", filtered_from="picks"),
        # A cut of the filtered list keeps its source's key, and adds its own.
        made("cut", ArtifactKind.PICKS, "filtered", filtered_from="picks",
             selected_from="filtered"),
    ]
    qc = {"coarse_alignment_report": object()}

    assert expected_steps(chain, qc) == [
        "prepare-tilt-series", "align-tilt-series", "qc-coarse-alignment",
        "generate-fiducial-seed", "track-fiducials", "fine-align-tilt-series",
        "build-ctf-stack", "estimate-ctf", "build-final-aligned-stack", "correct-ctf",
        "reconstruct-tomogram", "prepare-template", "pick-particles", "filter-picks",
        "select-picks",
    ]
    # An imported stack, a tomogram left uncorrected, and no coarse check.
    imported = [one for one in chain if one.id not in {"frame", "corrected"}]
    imported = [one.model_copy(update={"parent_ids": ["final", "fine"]})
                if one.id == "tomogram" else one for one in imported]
    names = expected_steps(imported, {})
    assert names[0] == "import-tilt-stack"
    assert "correct-ctf" not in names and "qc-coarse-alignment" not in names


def test_motion_correction_counts_in_the_series_total(tmp_path: Path) -> None:
    """It has no page; the timed run decides which entry step it was."""

    def written(name: str, kind: ArtifactKind, moment: float, *parents: str) -> Artifact:
        path = tmp_path / name
        path.write_text("")
        os.utime(path, (_T0 + moment, _T0 + moment))
        return Artifact(id=name, kind=kind, path=path, parent_ids=list(parents))

    frame = written("frame.mrc", ArtifactKind.CORRECTED_PROJECTION, 100)
    stack = written("stack.st", ArtifactKind.TILT_STACK, 590, "frame.mrc")
    tomogram = written("tomogram.zarr", ArtifactKind.TOMOGRAM, 900, "stack.st")
    motion = _row("TS_A", "prepare-tilt-series", 0, 600.0, variant="bin8")
    (tmp_path / "step_timings.jsonl").write_text(json.dumps(motion) + "\n")
    runs = load_step_runs(tmp_path)

    corrected, _ = series_timing("TS_A", [frame, stack, tomogram], {}, runs)
    # Without its corrected frames the lineage reads as an imported stack; the run says not.
    imported, _ = series_timing("TS_A", [stack, tomogram], {}, runs)

    for found in (corrected, imported):
        assert _step_seconds(found.total) == {
            "prepare-tilt-series": 600.0, "reconstruct-tomogram": None}
        assert found.page("").steps[0].step.label == "motion correction"


def test_each_page_heading_says_how_long_its_steps_took(tmp_path: Path) -> None:
    first, second, third = _timed_reports(_timed_project(tmp_path))
    rows = [summary_row(report) for report in (first, second, third)]

    def heading(figure: Figure) -> str:
        return figure.texts[1].get_text()

    def depths(report: SeriesReport) -> list[imaging.Depth]:
        assert report.tomogram is not None
        return choose_depths(report.tomogram.shape[0], None, None, 3)

    page = alignment_pages.alignment_page(first)
    assert heading(page).endswith(" · took 3 min")
    # Each step's own time on its verdict line, with or without a verdict.
    panel = "\n".join(text.get_text() for axes in page.axes for text in axes.texts)
    assert "Fiducial tracking: took 30 s" in panel
    assert "Fine alignment: WARN · took 2 min 30 s" in panel
    assert heading(alignment_pages.aligned_tilts_page(first)).endswith(" · time not recorded")
    assert heading(ctf.ctf_page(first)).endswith(" · took 1 min 35 s")
    assert heading(tomogram_pages.tomogram_page(first, depths(first))).endswith(
        " · took 12 s")
    assert heading(tomogram_pages.membranes_page(first, depths(first))).endswith(
        " · took 7 min 40 s")
    assert heading(picking.scores_page(first, [])).endswith(" · took 31 min 10 s")
    assert heading(tomogram_pages.tomogram_page(second, depths(second))).endswith(
        " · time not recorded")
    # A page of several steps lists each one's time.
    assert first.ctf is not None
    numbers = ctf._numbers(first, first.ctf)
    assert "Time: fit stack 30 s, fit 54 s,\n  correction 11 s" in numbers

    # The series' sum in the table, and every series' on the title page.
    assert [table_cell(row.run_time) for row in rows] == ["≥ 43 min 37 s", "–", "–"]
    assert front.total_run_time(rows) == ("≥ 44 min", "run time of all steps;\n"
                                                      "2 steps not recorded")
    title = front.title_page(rows, project="p", variant="bin8", written="now", software="s")
    assert "≥ 44 min" in [text.get_text() for text in title.texts]


def test_the_report_command_reads_the_lane_timings(tmp_path: Path, monkeypatch) -> None:
    project = _timed_project(tmp_path)
    drawn: list[SeriesReport] = []

    def capture(path: Path, reports: list[SeriesReport], **_: object) -> object:
        drawn.extend(reports)
        return type("Outcome", (), {"path": path, "pages": 0, "problems": []})()

    monkeypatch.setattr("cryoet_pipeline.reports.pdf.write_report", capture)
    result = CliRunner().invoke(cli.app, ["report", "--project", str(project), "--variant",
                                          "bin8"])

    assert result.exit_code == 0, result.output
    assert _step_seconds(drawn[0].timing.page("tomogram")) == {"reconstruct-tomogram": 12.0}


def test_a_project_without_timings_says_every_time_is_missing(tmp_path: Path) -> None:
    """A project run before the runner timed its steps, or without the runner.

    It still renders: test_the_report_has_a_page_for_everything_each_series_has
    draws this same project, which has no timing file.
    """

    project = _project(tmp_path)

    reports = _timed_reports(project)

    timing = reports[0].timing
    assert timing.total.steps and timing.total.seconds is None
    assert took(timing.page("alignment")) == "time not recorded"
    assert front.total_run_time([summary_row(report) for report in reports]) == (
        "–", "run time of all steps:\nnot recorded")
    assert not any(problem.startswith("run times") for problem in reports[0].problems)


def test_a_table_of_many_steps_still_fits_the_page() -> None:
    """ryr1-bin8's ten verdict columns pushed the table past both edges (2026-10-19)."""

    steps = [step.qc_type for step in QC_STEPS] + ["ctf_correction"]
    rows = [
        SummaryRow(f"TS_{number:03d}", 26, 29, (-36.0, 42.0), 4.7, 6.9, 0.25, 5.0, 789, 291,
                   12.5, dict.fromkeys(steps, "warning"))
        for number in range(5)
    ]

    figure = front.summary_table_pages(rows)[0]()

    axes = next(axes for axes in figure.axes if axes.tables)
    assert axes.tables[0].get_window_extent().width <= axes.get_window_extent().width


def test_a_long_picking_warning_points_to_the_warnings_page() -> None:
    """Instead of running over the caption and the page's foot, as on ryr1-bin8."""

    report = _scored_report("TS_1", 30)
    report.qc = {"particle_picking": QcRecord(
        "particle_picking", "warning", ("picks spread 23.6 px through Z " * 12,), {}, "x")}
    figure = Figure()

    picking._numbers_panel(figure.add_subplot(), report)

    lines = figure.axes[0].texts[0].get_text().splitlines()
    assert lines[-2:] == ["QC: WARN", "… more on the warnings page"]
    assert len(lines) <= picking._PANEL_LINES


def test_the_numbers_panel_says_how_many_picks_the_membrane_filter_kept_near_the_normal(
    tmp_path: Path,
) -> None:
    qc = tmp_path / "filter_qc.json"
    qc.write_text(json.dumps({"angle_rule": {"observed": 412, "expected_if_unrelated": 95.6}}))
    report = _scored_report("TS_1", 30)
    report.artifacts = replace(report.artifacts, picks=Artifact(
        id="TS_1:picks:bin8-membrane", kind=ArtifactKind.PICKS, path=tmp_path / "kept.star",
        variant="bin8-membrane",
        parameters={"qc_path": str(qc), "membrane_filter": {
            "picks": 900, "kept": 430, "normal_angle_deg": 0.0, "angle_tolerance_deg": 30.0}},
    ))
    figure = Figure()

    picking._numbers_panel(figure.add_subplot(), report)

    lines = figure.axes[0].texts[0].get_text().splitlines()
    assert lines[1:4] == ["  kept 430 of 900", "  by distance, and axis to the normal",
                          "  near it: 412; by chance: 96"]
    assert len(lines) <= picking._PANEL_LINES

    # Distance alone says so, with nothing on angles.
    report.artifacts.picks.parameters["membrane_filter"]["normal_angle_deg"] = None
    figure = Figure()
    picking._numbers_panel(figure.add_subplot(), report)
    lines = figure.axes[0].texts[0].get_text().splitlines()
    assert lines[1:3] == ["  kept 430 of 900", "  by distance to a membrane"]
    assert not any("by chance" in line for line in lines)


# --- results written again after use ------------------------------------------------------


def _dated(root: Path, name: str, kind: ArtifactKind, moment: datetime, *parents: str,
           **fields: object) -> Artifact:
    """A result whose file was last written at `moment`, in this computer's time."""

    path = root / name
    path.write_text("")
    os.utime(path, (moment.timestamp(), moment.timestamp()))
    return Artifact(id=name, kind=kind, path=path, parent_ids=list(parents),
                    **fields)  # type: ignore[arg-type]


def test_a_fit_remade_after_a_stack_was_corrected_with_it_is_said(tmp_path: Path) -> None:
    """Shaped as ryr1's bin4 report was on 2026-10-28: the bin8 lane remade the
    shared CTF fit, with its stack and its QC, on 18 Oct, after bin4 had corrected
    its stack with the fit before. The minutes are made up; the order is ryr1's."""

    def on(day: int, hour: int, minute: int) -> datetime:
        return datetime(2026, 10, day, hour, minute)

    shown = [
        _dated(tmp_path, "fine.json", ArtifactKind.ALIGNMENT, on(14, 15, 7),
               parameters={"stage": "fine"}),
        _dated(tmp_path, "fit.st", ArtifactKind.ALIGNED_TILT_STACK, on(18, 14, 21), "fine.json",
               binning=2, parameters={"purpose": "final_alignment"}),
        _dated(tmp_path, "fit.defocus", ArtifactKind.CTF_MODEL, on(18, 14, 22), "fit.st",
               "fine.json"),
        _dated(tmp_path, "fit_qc.json", ArtifactKind.QC, on(18, 14, 22), "fit.defocus",
               parameters={"qc_type": "ctf_estimation"}),
        _dated(tmp_path, "final.ali", ArtifactKind.ALIGNED_TILT_STACK, on(14, 15, 9),
               "fine.json", binning=4, variant="bin4", parameters={"purpose": "final_alignment"}),
        _dated(tmp_path, "corrected.st", ArtifactKind.ALIGNED_TILT_STACK, on(14, 15, 10),
               "final.ali", "fit.defocus", variant="bin4",
               parameters={"purpose": "ctf_corrected"}),
        _dated(tmp_path, "tomogram.mrc", ArtifactKind.TOMOGRAM, on(14, 15, 11), "corrected.st",
               "fine.json", variant="bin4"),
    ]

    assert written_again_after_use(shown, {one.id: one for one in shown}) == [
        "the CTF fit, dated 2026-10-18 14:22, is newer than the CTF-corrected stack "
        "(2026-10-14 15:10) made from it, so that was made from an earlier version than the "
        "one this report reads."
    ]


def test_results_written_again_together_are_said_together(tmp_path: Path) -> None:
    def on(day: int, hour: int, minute: int, second: int = 0) -> datetime:
        return datetime(2026, 10, day, hour, minute, second)

    # A series motion-corrected again, and its stack not rebuilt.
    tilts = [_dated(tmp_path, f"tilt{z}.mrc", ArtifactKind.CORRECTED_PROJECTION, on(18, 9, z))
             for z in range(3)]
    stack = _dated(tmp_path, "stack.st", ArtifactKind.TILT_STACK, on(14, 8, 0),
                   *(tilt.id for tilt in tilts))
    # A tomogram reconstructed again after a template and picks were made from it.
    tomogram = _dated(tmp_path, "tomogram.mrc", ArtifactKind.TOMOGRAM, on(18, 10, 0), "stack.st")
    template = _dated(tmp_path, "template.mrc", ArtifactKind.TEMPLATE, on(14, 9, 0),
                      "tomogram.mrc")
    # Written by the same step as its template, half a minute before it: not again.
    mask = _dated(tmp_path, "mask.mrc", ArtifactKind.TEMPLATE_MASK, on(14, 8, 59, 30),
                  "template.mrc")
    # A parent whose file is gone has no date to compare.
    gone = Artifact(id="gone", kind=ArtifactKind.SEGMENTATION, path=tmp_path / "gone.zarr")
    picks = _dated(tmp_path, "picks.star", ArtifactKind.PICKS, on(14, 12, 30), "tomogram.mrc",
                   "template.mrc", "mask.mrc", "gone")
    shown = [picks, mask, template, tomogram, stack]

    assert written_again_after_use(
        shown, {one.id: one for one in [*shown, *tilts, gone]}
    ) == [
        "3 motion-corrected tilts, dated 2026-10-18 09:00 to 09:02, are newer than the tilt "
        "stack (2026-10-14 08:00) made from them, so that was made from earlier versions than "
        "the ones this report reads.",
        "the tomogram, dated 2026-10-18 10:00, is newer than the template (2026-10-14 09:00) "
        "and the picks (2026-10-14 12:30) made from it, so those were made from an earlier "
        "version than the one this report reads.",
    ]


def test_the_warnings_page_says_what_was_written_again_after_use(tmp_path: Path) -> None:
    project = _timed_project(tmp_path)
    as_run = _timed_reports(project)[0]
    # As another lane would: the shared CTF fit and its QC remade a day after this
    # lane corrected its stack with them.
    later = _T0 + 86400.0
    for name in ("ctf.defocus", "ctf_estimation_qc.json"):
        os.utime(project / "TS_A" / name, (later, later))

    report = _timed_reports(project)[0]

    assert as_run.written_again == []
    [line] = report.written_again
    assert line.startswith("the CTF fit, dated ")
    assert ", is newer than the CTF-corrected stack (" in line
    page = [text for text, _ in front.warning_lines([report])]
    assert any(text.startswith("• Written again after use: the CTF fit, dated ") for text in page)


def test_a_branch_s_own_alignment_has_the_time_its_labelled_run_took(tmp_path: Path) -> None:
    """A lane aligning on its own ([lane] alignment_variant) writes its fine
    alignment under the alignment label, unlike its variant: its row records that
    label, and the time is found by it (the Stockholm test of 24 November 2026
    showed the branch's alignment as "not recorded")."""

    def at(seconds: float) -> float:
        return _T0 + seconds

    def written(name: str, variant: str | None, moment: float) -> Artifact:
        path = tmp_path / name
        path.write_text("x")
        os.utime(path, (moment, moment))
        return Artifact(id=f"161:{name}", kind=ArtifactKind.ALIGNMENT, path=path,
                        variant=variant, parameters={"tilt_series_id": "161"})

    def row(label: str | None, finished: float, seconds: float, variant: str) -> dict:
        when = datetime.fromtimestamp(finished, UTC).isoformat(timespec="seconds")
        return {"series": "161", "step": "fine-align-tilt-series", "seconds": seconds,
                "exit_code": 0, "finished_at": when, "lane": "branch", "variant": variant,
                "label": label}

    (tmp_path / "step_timings.jsonl").write_text("".join(json.dumps(one) + "\n" for one in [
        row(None, at(100.0), 9.0, "bin8"),
        row("aretomo", at(300.0), 84.0, "bin8-aretomo"),
    ]))
    runs = load_step_runs(tmp_path)
    shared = written("fine.json", None, at(99.5))
    own = written("fine_aretomo.json", "aretomo", at(299.5))

    assert written_by([own], runs)["fine-align-tilt-series"].seconds == 84.0
    assert written_by([shared], runs)["fine-align-tilt-series"].seconds == 9.0
    # Under another label, the branch's run made nothing of it.
    other = written("fine_other.json", "patches", at(299.5))
    assert written_by([other], runs) == {}
