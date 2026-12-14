"""Early stop of an MRA run's rounds, when it is asked for: [mra] early_stop and
stop_patience, scripts/mra_port_run.py --early-stop and --stop-patience. Off, a run
computes every iteration of its plan, as before.

The measure. After each iteration, each class is split into its odd and even members,
in the plan's particle order; each half is averaged at the poses the iteration gave it,
as the class itself is (`dynamo_search.average_class`), and the two averages, under the
run's mask, give an FSC (`fsc.compute_fsc_curve`). The class's measure is how many
shells, from the first, the curve holds at 0.5 before its final descent. Both halves
were aligned against the same reference, so this is not a gold-standard FSC and not a
resolution to report: it says whether the class still changes. 0.5, not 0.143, for
that reason, as Dynamo's convergence criterion 31 reads its even/odd FSC at 0.5.

The rule. An iteration gains when some class reaches a finer shell than its best so far
in the run, or when no class can be measured (none has two members): early stop never
stops on what it cannot see. Against the best so far, not the iteration before, so a
class that falls back a shell and returns has not gained. `patience` iterations in a
row without a gain end the round: its remaining iterations are not computed, and the run
goes on with the next round's first iteration, or ends after the last round. The count
starts again with each round, so every round computes at least one iteration and no
later round, with its finer search, is left out. Dynamo skips to the next round the same
way when every reference saturates (`dynamo_iteration_assemble.m`, `convergence_type`,
off by default), and RELION's auto-refine makes its angular step finer when it stalls
and stops only once the step is fine enough (`MlOptimiser::checkConvergence`, a patience
of one iteration); their measures are their own, and this one is ours.

The record. Each iteration measured keeps `class_<k>_fsc_shells` (and
`class_<k>_fsc_angstrom`, the crossing, when the pixel size is known) in its run.json
metrics. A round ended early is written to <run>/stops.json: the round, the iteration it
ended after, the one the run went on with, and the patience that decided it. The run's
path, which iterations it computed in which order, follows from plan.json, stops.json
and the nodes there (`mra_runs.run_path`); the iteration after a stop names the one it
started from as its previous node, so its fingerprint holds the path too.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

EARLY_STOP = ("off", "fsc")
"""What [mra] early_stop and --early-stop take."""
FSC_THRESHOLD = 0.5
PATIENCE = 1
"""RELION's, MAX_NR_ITER_WO_RESOL_GAIN."""
STOPS = "stops.json"


@dataclass(frozen=True)
class EarlyStop:
    """Early stop as a run asks for it."""

    patience: int = PATIENCE
    criterion: str = "fsc"

    def __post_init__(self) -> None:
        if self.criterion != "fsc":
            raise ValueError(f"early stop measures 'fsc', not {self.criterion!r}")
        if type(self.patience) is not int or self.patience < 1:
            raise ValueError(f"stop patience is a whole number of iterations, at least 1; "
                             f"got {self.patience!r}")

    def record(self) -> dict[str, Any]:
        """What plan.json keeps of it."""
        return {"criterion": self.criterion, "threshold": FSC_THRESHOLD,
                "patience": self.patience}

    def describe(self) -> str:
        times = "1 iteration" if self.patience == 1 else f"{self.patience} iterations in a row"
        return (f"a round ends when no class's even/odd FSC holds at {FSC_THRESHOLD:g} to a "
                f"finer shell than its best so far for {times}; the rest of that round is "
                "not computed, and the next round goes on")


def early_stop_of(record: Mapping[str, Any] | None) -> EarlyStop | None:
    """plan.json's `early_stop`, read back; None for a run that did not ask for it."""
    if not record:
        return None
    return EarlyStop(patience=int(record["patience"]), criterion=str(record["criterion"]))


def round_spans(rounds: Sequence[Mapping[str, Any]], planned: int) -> list[range]:
    """The iteration numbers of each round, as far as a plan of `planned` iterations goes
    (`--iterations` may run only the first so many)."""
    spans: list[range] = []
    start = 1
    for one in rounds:
        if start > planned:
            break
        count = int(one["iterations"])
        spans.append(range(start, min(start + count, planned + 1)))
        start += count
    if start <= planned:
        raise ValueError(f"the setup's rounds hold {start - 1} iterations, the plan {planned}")
    return spans


def fsc_shells(odd: np.ndarray, even: np.ndarray, mask: np.ndarray,
               spacing: float | None) -> tuple[int, float | None]:
    """How many shells, from the first, the masked FSC of two half averages holds at
    0.5 before its final descent; and the crossing in A, when the pixel size is known."""
    import torch

    from cryoet_pipeline.fsc import compute_fsc_curve

    weight = np.asarray(mask, dtype=np.float32)
    a, b = (torch.from_numpy(np.ascontiguousarray(np.asarray(half, dtype=np.float32) * weight))
            for half in (odd, even))
    curve = compute_fsc_curve(a, b, pixel_spacing_angstrom=spacing or 1.0,
                              threshold=FSC_THRESHOLD)
    shells = max((index + 1 for index, value in enumerate(curve.correlation)
                  if value >= FSC_THRESHOLD), default=0)
    return shells, curve.crossing_resolution_angstrom if spacing else None


def class_shells(particles: Sequence[np.ndarray], step: Any,
                 tilt_ranges: Sequence[tuple[float, float]], mask: np.ndarray,
                 spacing: float | None, *, workers: int = 1
                 ) -> dict[int, tuple[int, float | None]]:
    """Each surviving class of an iteration (`dynamo_mra.MraIteration`) with two members
    or more: its odd and even members averaged at the iteration's poses, and their
    `fsc_shells`."""
    from cryoet_pipeline.backends.dynamo_search import average_class

    found: dict[int, tuple[int, float | None]] = {}
    for channel in step.surviving:
        members = np.flatnonzero(step.assignment == channel)
        if len(members) < 2:
            continue
        search = step.searches[channel]
        halves = []
        for half in (members[0::2], members[1::2]):
            average = average_class([particles[i] for i in half], search.angles[half],
                                    search.shifts[half], [tilt_ranges[i] for i in half],
                                    mask, fmin=1, workers=workers)
            halves.append(average.average)
        found[int(channel)] = fsc_shells(halves[0], halves[1], mask, spacing)
    return found


def metrics_of(shells: Mapping[int, tuple[int, float | None]]) -> dict[str, float]:
    """`class_shells` as run.json metrics."""
    metrics: dict[str, float] = {}
    for channel, (count, angstrom) in sorted(shells.items()):
        metrics[f"class_{channel}_fsc_shells"] = float(count)
        if angstrom is not None:
            metrics[f"class_{channel}_fsc_angstrom"] = float(angstrom)
    return metrics


def shells_of(metrics: Mapping[str, float]) -> dict[int, int]:
    """Each measured class's shells, from an iteration's run.json metrics."""
    found = {}
    for key, value in metrics.items():
        parts = key.split("_")
        if len(parts) == 4 and parts[0] == "class" and parts[2:] == ["fsc", "shells"]:
            found[int(parts[1])] = int(value)
    return dict(sorted(found.items()))


def describe_shells(metrics: Mapping[str, float]) -> str | None:
    """An iteration's measure in a few words, for its log line and the report."""
    shells = shells_of(metrics)
    if not shells:
        return None
    parts = []
    for channel, count in shells.items():
        angstrom = metrics.get(f"class_{channel}_fsc_angstrom")
        parts.append(f"class {channel} {count} shell{'s' if count != 1 else ''}"
                     + (f" ({angstrom:.0f} Å)" if angstrom else ""))
    return f"even/odd FSC at {FSC_THRESHOLD:g}: " + ", ".join(parts)


@dataclass(frozen=True)
class Stop:
    """A round ended early."""

    round: int
    after: int
    next: int
    """The iteration the run went on with; past the plan when the round was its last."""
    patience: int

    @property
    def left_out(self) -> range:
        return range(self.after + 1, self.next)

    def describe(self) -> str:
        left = self.left_out
        span = (f"iteration {left.start}" if len(left) == 1
                else f"iterations {left.start} to {left.stop - 1}")
        times = "1 iteration" if self.patience == 1 else f"{self.patience} iterations in a row"
        return (f"round {self.round} ended after iteration {self.after}: no class's even/odd "
                f"FSC reached a finer shell than its best for {times}; {span} left out")


class Watch:
    """The rule, fed the iterations in the order the run computes them."""

    def __init__(self, spans: Sequence[range], stop: EarlyStop) -> None:
        self.spans = list(spans)
        self.stop = stop
        self.best: dict[int, int] = {}
        self.round: int | None = None
        self.stalls = 0

    def round_of(self, number: int) -> int:
        for index, span in enumerate(self.spans, 1):
            if number in span:
                return index
        raise ValueError(f"iteration {number} is in no round of the plan")

    def after(self, number: int, shells: Mapping[int, int]) -> Stop | None:
        """Feed iteration `number`'s measure; the stop, when its round ends here early."""
        current = self.round_of(number)
        if current != self.round:
            self.round, self.stalls = current, 0
        gained = not shells or any(count > self.best.get(channel, -1)
                                   for channel, count in shells.items())
        for channel, count in shells.items():
            self.best[channel] = max(count, self.best.get(channel, -1))
        self.stalls = 0 if gained else self.stalls + 1
        span = self.spans[current - 1]
        if self.stalls < self.stop.patience or number == span[-1]:
            return None
        return Stop(round=current, after=number, next=span[-1] + 1,
                    patience=self.stop.patience)


def read_stops(run: Path) -> dict[int, Stop]:
    """The rounds a run ended early, by the iteration each ended after."""
    path = run / STOPS
    if not path.is_file():
        return {}
    return {int(item["after"]): Stop(int(item["round"]), int(item["after"]), int(item["next"]),
                                     int(item["patience"]))
            for item in json.loads(path.read_text())["stops"]}


def write_stops(run: Path, stops: Mapping[int, Stop]) -> None:
    path = run / STOPS
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps({"stops": [asdict(stop) for _, stop in sorted(
        stops.items())]}, indent=1) + "\n")
    temporary.replace(path)


__all__ = ["EARLY_STOP", "FSC_THRESHOLD", "PATIENCE", "STOPS", "EarlyStop", "Stop", "Watch",
           "class_shells", "describe_shells", "early_stop_of", "fsc_shells", "metrics_of",
           "read_stops", "round_spans", "shells_of", "write_stops"]
