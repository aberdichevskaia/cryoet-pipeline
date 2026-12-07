"""Picks closer than a minimum separation are one particle: the better-scoring one stays."""

from pathlib import Path

import numpy as np
import pytest

from cryoet_pipeline.pick_spacing import DroppedPick, keep_apart, space_star


def test_the_better_pick_of_a_close_pair_stays_whichever_row_it_is() -> None:
    coordinates = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 15.0], [40.0, 0.0, 0.0]])

    first_better = keep_apart(coordinates, np.array([0.9, 0.5, 0.7]), 29.6)
    second_better = keep_apart(coordinates, np.array([0.5, 0.9, 0.7]), 29.6)

    assert first_better.kept_rows == (0, 2)
    assert first_better.dropped == (DroppedPick(row=1, kept_row=0, distance_px=15.0),)
    assert second_better.kept_rows == (1, 2)
    assert second_better.dropped == (DroppedPick(row=0, kept_row=1, distance_px=15.0),)


def test_kept_rows_are_in_file_order_not_score_order() -> None:
    coordinates = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])

    assert keep_apart(coordinates, np.array([0.5, 0.9]), 10.0).kept_rows == (0, 1)


def test_only_picks_closer_than_the_separation_go() -> None:
    coordinates = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])

    assert keep_apart(coordinates, np.array([0.9, 0.5]), 10.0).kept_rows == (0, 1)
    assert keep_apart(coordinates, np.array([0.9, 0.5]), 10.001).kept_rows == (0,)


def test_a_dropped_pick_drops_nothing_itself() -> None:
    """Greedy by score, as pytom's extraction is: only kept picks displace others.

    B sits within the separation of A and of C, A and C do not: A stays, B goes,
    and C, which only B was near, stays.
    """

    coordinates = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [12.0, 0.0, 0.0]])

    spacing = keep_apart(coordinates, np.array([0.9, 0.8, 0.7]), 10.0)

    assert spacing.kept_rows == (0, 2)
    assert [pick.row for pick in spacing.dropped] == [1]


def test_equal_scores_keep_the_earlier_row() -> None:
    coordinates = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 0.0]])

    assert keep_apart(coordinates, np.array([0.5, 0.5]), 10.0).kept_rows == (0,)


def test_refuses_what_it_cannot_measure() -> None:
    with pytest.raises(ValueError, match="positive"):
        keep_apart(np.zeros((2, 3)), np.zeros(2), 0.0)
    with pytest.raises(ValueError, match="one score per pick"):
        keep_apart(np.zeros((2, 3)), np.zeros(3), 5.0)
    with pytest.raises(ValueError, match=r"\(n, 3\)"):
        keep_apart(np.zeros((2, 2)), np.zeros(2), 5.0)
    with pytest.raises(ValueError, match="finite"):
        keep_apart(np.array([[0.0, 0.0, np.nan]]), np.zeros(1), 5.0)
    assert keep_apart(np.zeros((0, 3)), np.zeros(0), 5.0).kept_rows == ()


HEADER = (
    "# Created by the starfile Python package\n\n"
    "data_\n\nloop_\n"
    "_rlnCoordinateX #1\n_rlnCoordinateY #2\n_rlnCoordinateZ #3\n_rlnLCCmax #4\n"
    "_rlnAngleRot #5\n"
)


def test_space_star_keeps_the_header_and_pytoms_order(tmp_path: Path) -> None:
    source = tmp_path / "TS_particles.star"
    source.write_text(
        HEADER
        + "100.0 100.0 20.0 0.30 1.0\n"
        + "100.0 100.0 35.0 0.45 2.0\n"
        + "200.0 100.0 20.0 0.40 3.0\n"
    )
    destination = tmp_path / "spaced.star"

    spacing = space_star(source, destination, 29.6)

    assert spacing is not None
    assert spacing.kept_rows == (1, 2)
    assert spacing.dropped == (DroppedPick(row=0, kept_row=1, distance_px=15.0),)
    assert destination.read_text() == (
        HEADER + "100.0 100.0 35.0 0.45 2.0\n" + "200.0 100.0 20.0 0.40 3.0\n"
    )


def test_without_scores_the_rows_rank_in_order(tmp_path: Path) -> None:
    source = tmp_path / "picks.star"
    source.write_text(
        "data_\n\nloop_\n_rlnCoordinateX #1\n_rlnCoordinateY #2\n_rlnCoordinateZ #3\n"
        "1.0 1.0 1.0\n1.0 1.0 4.0\n"
    )

    spacing = space_star(source, tmp_path / "spaced.star", 5.0)

    assert spacing is not None
    assert spacing.kept_rows == (0,)


def test_without_x_y_and_z_nothing_is_written(tmp_path: Path) -> None:
    source = tmp_path / "picks.star"
    source.write_text("data_\n\nloop_\n_rlnCoordinateZ #1\n_rlnLCCmax #2\n1.0 0.5\n2.0 0.4\n")
    destination = tmp_path / "spaced.star"

    assert space_star(source, destination, 5.0) is None
    assert not destination.exists()
