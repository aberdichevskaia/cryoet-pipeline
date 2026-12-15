"""A series' CTF on the page (dashboard/ctf.py) against the PDF's CTF page: the same
table from the same reader, the same numbers in the corner, CTFFIND's diagnostic drawn
as the PDF draws it, and a key of its own so that a new fit leaves the slabs alone."""

from __future__ import annotations

import io
import json
import os
import threading
from pathlib import Path

import mrcfile
import numpy as np
from PIL import Image
from test_dashboard import _get, _results

from tomobear.artifacts import ArtifactRegistry
from tomobear.dashboard.ctf import numbers
from tomobear.dashboard.server import ResultsServer
from tomobear.dashboard.status import LaneStatus
from tomobear.reports.collect import load_series
from tomobear.reports.sections.ctf import _numbers


def _report(results):  # noqa: ANN001, ANN202
    registry = ArtifactRegistry.load(results.project / "artifacts.json")
    manifest = results._manifests()["TS_A"]
    return load_series(registry, results._resolve(registry, manifest))


def test_the_ctf_is_the_pdfs_table_row_for_row(tmp_path: Path) -> None:
    results = _results(tmp_path)
    document = results.ctf("TS_A")
    table = _report(results).ctf
    assert table is not None and len(document["views"]) == len(table.z_value) > 2
    for row, view in enumerate(document["views"]):
        assert view["row"] == row
        assert view["z"] == int(table.z_value[row])
        assert view["tilt_deg"] == float(table.tilt_angle_deg[row])
        assert view["defocus1_um"] == float(table.defocus1_um[row])
        assert view["defocus2_um"] == float(table.defocus2_um[row])
        assert view["dose"] == (float(table.dose[row]) if table.dose is not None else None)
        assert view["fit_angstrom"] == float(table.fit_resolution_angstrom[row])
    assert document["backend"] == table.backend
    assert document["nyquist_angstrom"] == table.nyquist_angstrom


def test_the_numbers_are_the_pdf_corners(tmp_path: Path) -> None:
    results = _results(tmp_path)
    report = _report(results)
    corner = _numbers(report, report.ctf).replace("\n  range", ", range")
    lines = numbers(report.ctf)
    assert len(lines) >= 4
    for line in lines:
        assert line in corner, line


def test_a_diagnostic_is_drawn_as_the_pdf_draws_it(tmp_path: Path) -> None:
    results = _results(tmp_path)
    document = results.ctf("TS_A")
    assert document["diagnostics"] >= 3
    with mrcfile.open(document["diagnostic_path"], permissive=True) as handle:
        stack = np.asarray(handle.data, dtype=np.float32)
    row = 2
    body = results.picture("TS_A", document["key"], f"ctf_{row:03d}.png")
    drawn = np.asarray(Image.open(io.BytesIO(body)).convert("L"), dtype=np.float64)
    # imshow(origin="lower") on the 1st to 99th percentile: the first row at the bottom.
    low, high = np.percentile(stack[row], [1, 99])
    expected = np.round(np.clip((stack[row] - low) / (high - low), 0, 1) * 255)[::-1]
    assert drawn.shape == expected.shape
    assert np.abs(drawn - expected).max() <= 1
    # Another row is another picture: the row is not ignored.
    other = results.picture("TS_A", document["key"], "ctf_000.png")
    assert other != body


def test_a_new_fit_changes_the_ctf_key_and_not_the_slabs(tmp_path: Path) -> None:
    results = _results(tmp_path)
    slabs = results.series("TS_A")["key"]
    first = results.ctf("TS_A")["key"]
    registry = ArtifactRegistry.load(results.project / "artifacts.json")
    model = next(one for one in registry.artifacts
                 if one.kind.value == "ctf_model" and "TS_A" in one.tilt_series_ids)
    later = os.stat(model.path).st_mtime + 10
    os.utime(model.path, (later, later))
    second = results.ctf("TS_A")["key"]
    assert second != first
    assert results.series("TS_A")["key"] == slabs
    assert results.ctf("TS_A")["key"] == second  # read once, then from the cache


def test_the_ctf_routes(tmp_path: Path) -> None:
    results = _results(tmp_path)
    server = ResultsServer(("127.0.0.1", 0), results, "t0k",
                           status=LaneStatus(tmp_path, None))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base, cookie = f"http://127.0.0.1:{server.port}", f"{server.cookie_name}=t0k"
    try:
        overview = json.loads(_get(f"{base}/api/project", cookie)[2])
        has = {one["id"]: one["ctf"] for one in overview["series"]}
        assert has["TS_A"] is True and not all(has.values())
        status, _, body = _get(f"{base}/api/ctf/TS_A", cookie)
        assert status == 200
        key = json.loads(body)["key"]
        without = next(name for name, flag in has.items() if not flag)
        assert _get(f"{base}/api/ctf/{without}", cookie)[0] == 404
        assert _get(f"{base}/img/TS_A/{key}/ctf_000.png", cookie)[0] == 200
        assert _get(f"{base}/img/TS_A/{key}/ctf_999.png", cookie)[0] == 404
        assert _get(f"{base}/img/TS_A/0000000000000000/ctf_000.png", cookie)[0] == 404
        assert _get(f"{base}/img/TS_A/{key}/ctf_0.png", cookie)[0] == 404
        assert _get(f"{base}/api/ctf/TS_A")[0] == 403
        # A server without a lane shows no lane panel.
        assert json.loads(_get(f"{base}/api/status", cookie)[2])["lane"] is None
    finally:
        server.shutdown()
        server.server_close()
