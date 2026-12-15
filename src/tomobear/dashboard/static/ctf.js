// A series' CTF (dashboard/ctf.py): the PDF's CTF page, per tilt. Two charts against
// tilt angle, as reports/sections/ctf.py draws them: defocus, its bar spanning the two
// values of an astigmatic fit, and how far the fit reached, on the fitted tilts' scale;
// a slider over the tilts in angle order, and CTFFIND's own diagnostic for the one chosen.

const ctf = { doc: null, order: [], position: 0, name: null };

const CTF_COLOURS = { noRings: "#d97706", leftOut: "#dc2626", plain: "#2563eb" };

function ctfColour(view) {
  if (view.left_out) return CTF_COLOURS.leftOut;
  if (view.no_rings) return CTF_COLOURS.noRings;
  const doses = ctf.doc.views.map((one) => one.dose).filter((one) => one != null);
  if (view.dose == null || !doses.length) return CTF_COLOURS.plain;
  const low = Math.min(...doses);
  const high = Math.max(...doses);
  const t = high > low ? (view.dose - low) / (high - low) : 0.5;
  // light blue at the first tilt's dose to dark blue at the last's
  const mix = (a, b) => Math.round(a + (b - a) * t);
  return `rgb(${mix(147, 30)}, ${mix(197, 58)}, ${mix(253, 138)})`;
}

async function loadCtf(name, keep = false) {
  const ticket = ++live.loads;
  const before = keep && ctf.doc && ctf.name === name
    ? { key: ctf.doc.key, z: ctf.doc.views[ctf.order[ctf.position]].z } : null;
  if (!before) setStatus(`Reading the CTF of ${name}.`);
  let doc;
  try {
    doc = await api(`/api/ctf/${encodeURIComponent(name)}`);
  } catch (error) {
    if (ticket !== live.loads) return;
    setStatus(`${name}: ${error.message}` + (before ? " The page shows what it last read." : ""),
      !before);
    if (!before) $("ctf-body").hidden = true;
    return;
  }
  if (ticket !== live.loads || live.view !== `ctf/${name}`) return; // overtaken
  if (before && before.key === doc.key) return;
  setStatus("");
  ctf.doc = doc;
  ctf.name = name;
  ctf.order = doc.views.map((_, row) => row)
    .sort((a, b) => doc.views[a].tilt_deg - doc.views[b].tilt_deg);
  const slider = $("ctf-tilt");
  slider.max = String(Math.max(0, ctf.order.length - 1));
  // The tilt chosen before, by its z value; else the one nearest 0°.
  const kept = before ? ctf.order.findIndex((row) => doc.views[row].z === before.z) : -1;
  const nearest = ctf.order.reduce((best, row, index) =>
    Math.abs(doc.views[row].tilt_deg) < Math.abs(doc.views[ctf.order[best]].tilt_deg)
      ? index : best, 0);
  ctf.position = kept >= 0 ? kept : nearest;
  slider.value = String(ctf.position);
  fillCtfFacts();
  $("ctf-body").hidden = false;
  showCtfTilt();
  if (before) showConnection(`${name}: a new CTF fit, read at ${clock(new Date())}.`, 12000, true);
}

function fillCtfFacts() {
  const doc = ctf.doc;
  $("ctf-title").textContent = `${doc.series} · CTF (${doc.backend})`;
  const facts = [
    ["Fitted", doc.sampling],
    ["Microscope", [doc.voltage_kv != null ? `${doc.voltage_kv.toFixed(0)} kV` : null,
      doc.spherical_aberration_mm != null ? `Cs ${doc.spherical_aberration_mm} mm` : null,
      doc.amplitude_contrast != null ? `amplitude contrast ${doc.amplitude_contrast}` : null]
      .filter(Boolean).join(" · ")],
    ["Tilts", `${doc.views.length}` + (doc.views.some((one) => one.no_rings)
      ? `, ${doc.views.filter((one) => one.no_rings).length} without Thon rings` : "")],
    ["Estimate at 0°", doc.hint_defocus_um != null ? `${doc.hint_defocus_um.toFixed(2)} µm` : null],
  ];
  $("ctf-facts").replaceChildren(...facts.filter(([, value]) => value).flatMap(([term, value]) => {
    const dt = document.createElement("dt");
    dt.textContent = term;
    const dd = document.createElement("dd");
    dd.textContent = value;
    return [dt, dd];
  }));
  $("ctf-numbers").replaceChildren(...doc.numbers.map((line) => {
    const item = document.createElement("li");
    item.textContent = line;
    return item;
  }));
  const qc = doc.qc;
  $("ctf-qc").textContent = qc ? `QC: ${qc.status}` : "No QC record of the CTF estimation.";
  $("ctf-qc-warnings").replaceChildren(...((qc && qc.warnings) || []).map((text) => {
    const item = document.createElement("li");
    item.textContent = text;
    return item;
  }));
  let note = "Each point is one tilt; its bar spans the two defocus values of an astigmatic " +
    "fit. The fit limit is the finest spacing to which the fit still found Thon rings: lower " +
    "is better, and it normally worsens with tilt, as the sample gets thicker in projection, " +
    "and with dose.";
  note += doc.views.some((one) => one.dose != null)
    ? " Blue from light to dark: the dose before the tilt, first to last."
    : " The mdoc records no PriorRecordDose, so the tilts are not coloured by dose.";
  if (doc.views.some((one) => one.no_rings)) {
    note += " Amber: no Thon rings, defocus interpolated, kept; red: no Thon rings, left out " +
      "of the tomogram. A triangle at the top of the fit chart is such a tilt: it has no fit " +
      "limit, so it sets no scale.";
  }
  const offsets = doc.views.filter((one) => one.collected_deg != null)
    .map((one) => one.tilt_deg - one.collected_deg).sort((a, b) => a - b);
  if (offsets.length) {
    const offset = offsets[Math.floor(offsets.length / 2)];
    note += ` Tilt angles are as aligned, ${offset >= 0 ? "+" : ""}${offset.toFixed(0)}° ` +
      "from the mdoc's.";
  }
  $("ctf-caption").textContent = note;
}

function showCtfTilt() {
  const doc = ctf.doc;
  const row = ctf.order[ctf.position];
  const view = doc.views[row];
  const flags = view.left_out ? " · no Thon rings, left out of the tomogram"
    : view.no_rings ? " · no Thon rings, defocus interpolated" : "";
  $("ctf-tilt-label").textContent = `${view.tilt_deg >= 0 ? "+" : ""}${view.tilt_deg.toFixed(1)}° ` +
    `(${ctf.position + 1} of ${ctf.order.length}, z ${view.z})` + flags;
  const astigmatism = Math.abs(view.defocus1_um - view.defocus2_um) * 1000;
  $("ctf-tilt-numbers").textContent = [
    `defocus ${view.defocus1_um.toFixed(3)} and ${view.defocus2_um.toFixed(3)} µm` +
      (view.no_rings ? "" : `, astigmatism ${astigmatism.toFixed(0)} nm`),
    view.fit_angstrom != null && !view.no_rings ? `fit limit ${view.fit_angstrom.toFixed(1)} Å` : null,
    view.dose != null ? `dose before it ${view.dose.toFixed(1)} e⁻/Å²` : null,
    view.collected_deg != null ? `collected at ${view.collected_deg.toFixed(1)}°` : null,
  ].filter(Boolean).join(" · ");
  const image = $("ctf-diagnostic");
  if (row < doc.diagnostics) {
    image.src = `/img/${encodeURIComponent(doc.series)}/${doc.key}/ctf_${String(row).padStart(3, "0")}.png`;
    image.hidden = false;
    $("ctf-diagnostic-caption").textContent = `${doc.backend}'s diagnostic image of this tilt, ` +
      "on its 1st to 99th percentile, as the PDF shows three of them";
  } else {
    image.hidden = true;
    image.removeAttribute("src");
    $("ctf-diagnostic-caption").textContent = "No diagnostic image was recorded for this tilt.";
  }
  drawCtfCharts();
}

function drawCtfCharts() {
  if (!ctf.doc || $("ctf-view").hidden) return;
  const doc = ctf.doc;
  const views = doc.views;
  const chosen = ctf.order[ctf.position];
  drawCtfChart($("ctf-defocus"), {
    unit: "µm",
    values: views.map((one) => (one.defocus1_um + one.defocus2_um) / 2),
    bars: views.map((one) => [Math.min(one.defocus1_um, one.defocus2_um),
      Math.max(one.defocus1_um, one.defocus2_um)]),
    line: doc.hint_defocus_um != null ? [doc.hint_defocus_um, "estimate at 0°"] : null,
    chosen,
  });
  const fitted = (one) => one.fit_angstrom != null && !one.no_rings;
  if (views.some(fitted)) {
    // The scale is the fitted tilts' alone, with Nyquist: a tilt without rings has only
    // where the fit gave up (974.7 Å once), which would press every real fit flat.
    drawCtfChart($("ctf-fit"), {
      unit: "Å",
      values: views.map((one) => (fitted(one) ? one.fit_angstrom : null)),
      line: doc.nyquist_angstrom != null ? [doc.nyquist_angstrom, "Nyquist of the fitted stack"] : null,
      atTop: views.map((one) => one.no_rings),
      chosen,
    });
    $("ctf-fit-note").textContent = "";
  } else {
    const canvas = $("ctf-fit");
    canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
    $("ctf-fit-note").textContent = `${doc.backend} records no per-tilt fit limit`;
  }
}

// One chart against tilt angle: a point per tilt, an optional bar per tilt, a reference
// line, and triangles at the top edge for tilts that have no value.
function drawCtfChart(canvas, { unit, values, bars = null, line = null, atTop = null, chosen }) {
  const views = ctf.doc.views;
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ink = canvas.getContext("2d");
  ink.setTransform(dpr, 0, 0, dpr, 0, 0);
  ink.clearRect(0, 0, width, height);
  const angles = views.map((one) => one.tilt_deg);
  const shown = [];
  values.forEach((value, row) => { if (value != null) shown.push(value); });
  if (bars) bars.forEach((pair, row) => { if (values[row] != null) shown.push(...pair); });
  if (line) shown.push(line[0]);
  if (!shown.length) return;
  let low = Math.min(...shown);
  let high = Math.max(...shown);
  if (high - low < 1e-9) { low -= 0.5; high += 0.5; }
  const pad = (high - low) * 0.1;
  low -= pad;
  high += pad;
  const left = 44;
  const right = width - 10;
  const top = 12;
  const base = height - 26;
  const aLow = Math.min(...angles) - 3;
  const aHigh = Math.max(...angles) + 3;
  const x = (angle) => left + ((angle - aLow) / (aHigh - aLow)) * (right - left);
  const y = (value) => base - ((value - low) / (high - low)) * (base - top);
  const text = getComputedStyle(document.body).color;
  ink.font = "11px system-ui, sans-serif";
  ink.fillStyle = text;
  ink.strokeStyle = "#e5e7eb";
  ink.lineWidth = 1;
  // y grid and labels
  const step = niceStep((high - low) / 4);
  ink.textAlign = "right";
  ink.textBaseline = "middle";
  for (let value = Math.ceil(low / step) * step; value <= high; value += step) {
    ink.beginPath();
    ink.moveTo(left, y(value));
    ink.lineTo(right, y(value));
    ink.stroke();
    ink.fillText(value.toFixed(step < 0.1 ? 2 : step < 1 ? 1 : 0), left - 4, y(value));
  }
  ink.save();
  ink.translate(10, (top + base) / 2);
  ink.rotate(-Math.PI / 2);
  ink.textAlign = "center";
  ink.fillText(unit, 0, 0);
  ink.restore();
  // x labels
  ink.textAlign = "center";
  ink.textBaseline = "top";
  for (let angle = Math.ceil(aLow / 20) * 20; angle <= aHigh; angle += 20) {
    ink.fillText(`${angle}°`, x(angle), base + 6);
  }
  if (line) {
    ink.strokeStyle = "#9ca3af";
    ink.setLineDash([4, 3]);
    ink.beginPath();
    ink.moveTo(left, y(line[0]));
    ink.lineTo(right, y(line[0]));
    ink.stroke();
    ink.setLineDash([]);
    ink.fillStyle = "#6b7280";
    ink.textAlign = "right";
    ink.textBaseline = "bottom";
    ink.fillText(line[1], right, y(line[0]) - 2);
  }
  views.forEach((view, row) => {
    const colour = ctfColour(view);
    if (bars && values[row] != null) {
      ink.strokeStyle = colour;
      ink.lineWidth = 1.5;
      ink.beginPath();
      ink.moveTo(x(angles[row]), y(bars[row][0]));
      ink.lineTo(x(angles[row]), y(bars[row][1]));
      ink.stroke();
    }
    ink.fillStyle = colour;
    if (values[row] != null) {
      ink.beginPath();
      ink.arc(x(angles[row]), y(values[row]), 3.5, 0, 2 * Math.PI);
      ink.fill();
    } else if (atTop && atTop[row]) {
      const cx = x(angles[row]);
      ink.beginPath();
      ink.moveTo(cx, top - 2);
      ink.lineTo(cx - 5, top + 7);
      ink.lineTo(cx + 5, top + 7);
      ink.closePath();
      ink.fill();
    }
    if (row === chosen) {
      ink.strokeStyle = text;
      ink.lineWidth = 1.5;
      ink.beginPath();
      const cy = values[row] != null ? y(values[row]) : top + 3;
      ink.arc(x(angles[row]), cy, 6.5, 0, 2 * Math.PI);
      ink.stroke();
    }
  });
  canvas.onclick = (event) => {
    const box = canvas.getBoundingClientRect();
    const px = event.clientX - box.left;
    let best = 0;
    ctf.order.forEach((row, index) => {
      if (Math.abs(x(angles[row]) - px) < Math.abs(x(angles[ctf.order[best]]) - px)) best = index;
    });
    ctf.position = best;
    $("ctf-tilt").value = String(best);
    showCtfTilt();
  };
}

function niceStep(raw) {
  const power = 10 ** Math.floor(Math.log10(raw));
  const scaled = raw / power;
  return (scaled < 1.5 ? 1 : scaled < 3.5 ? 2 : scaled < 7.5 ? 5 : 10) * power;
}

$("ctf-tilt").addEventListener("input", () => {
  ctf.position = Number($("ctf-tilt").value);
  showCtfTilt();
});

window.addEventListener("resize", drawCtfCharts);
