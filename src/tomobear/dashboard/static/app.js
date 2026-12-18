"use strict";

// The page draws itself from the server's documents. Every position it draws
// (circles, slab bands) comes from the document in the picture's own pixels;
// the page only scales them to the screen.

const state = {
  overview: null,
  doc: null,
  base: "",
  images: { xy: [], xz: [] },
  index: { xy: 0, xz: 0 },
  threshold: -Infinity,
  showBelow: false,
  selected: null,
  brightness: 1,
  contrast: 1,
};

const $ = (id) => document.getElementById(id);

// What the page follows (step 2): the registry's and the runs' revisions, polled.
const live = { revision: undefined, mraRevision: undefined, lastOk: null, failing: false,
  view: null, loads: 0, lane: null, noteTimer: null };
const POLL_MS = 5000;
const POLL_HIDDEN_MS = 30000;

async function api(path) {
  const response = await fetch(path, { credentials: "same-origin" });
  const text = await response.text();
  let body;
  try { body = JSON.parse(text); } catch { body = { error: text.trim() || response.statusText }; }
  if (!response.ok) {
    const error = new Error(body.error || response.statusText);
    error.status = response.status;
    throw error;
  }
  return body;
}

function setStatus(text, isError = false) {
  const status = $("status");
  status.textContent = text;
  status.classList.toggle("error", isError);
}

// ---- colours ---------------------------------------------------------------

const RAMP = [[56, 189, 248], [163, 230, 53], [250, 204, 21]];

function rampColour(fraction, alpha = 1) {
  const f = Math.min(1, Math.max(0, fraction)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(f));
  const t = f - i;
  const c = RAMP[i].map((v, k) => Math.round(v + (RAMP[i + 1][k] - v) * t));
  return `rgba(${c[0]}, ${c[1]}, ${c[2]}, ${alpha})`;
}

function scoreFraction(i) {
  const p = state.doc.picks;
  const span = p.maxScore - p.minScore;
  return span > 0 ? (p.score[i] - p.minScore) / span : 1;
}

// ---- formatting --------------------------------------------------------------

const nm = (px) => (px * state.doc.tomogram.voxel_angstrom / 10).toFixed(0);

function scoreText(i) {
  const p = state.doc.picks;
  const raw = p.score[i].toFixed(4);
  return p.sigma ? `${raw} (${p.sigma[i].toFixed(1)}σ)` : raw;
}

// ---- loading -----------------------------------------------------------------

async function start() {
  setStatus("Reading the project.");
  if (!live.laneWhileReading) {
    live.laneWhileReading = true;
    laneWhileReading();
  }
  try {
    state.overview = await api("/api/project");
  } catch (error) {
    setStatus(`${error.message} Trying again in a few seconds.`, true);
    setTimeout(start, 5000);
    return;
  }
  setStatus("");
  const overview = state.overview;
  live.revision = overview.revision;
  live.mraRevision = overview.classification_revision;
  const values = fillChoices(overview);
  $("series").addEventListener("change", () => {
    // Another series keeps the tab on view, where that series has it.
    const value = $("series").value;
    const series = state.overview.series.find((one) => `series/${one.id}` === value);
    route(live.view && live.view.startsWith("ctf/") && series && series.ctf
      ? `ctf/${series.id}` : value);
  });
  const seriesName = () => live.view.slice(live.view.indexOf("/") + 1);
  $("tab-series").addEventListener("click", () => route(`series/${seriesName()}`));
  $("tab-ctf").addEventListener("click", () => route(`ctf/${seriesName()}`));
  const wanted = decodeURIComponent(location.hash.slice(1));
  const first = values.includes(choiceOf(wanted)) && wanted.startsWith("ctf/") ? wanted
    : firstChoice(overview, values, wanted);
  if (first) {
    $("series").value = choiceOf(first);
    route(first);
  } else {
    setStatus(overview.waiting || "This project has no series and no classification yet.");
  }
  setTimeout(poll, POLL_MS);
}

// While the server reads the project (minutes on a cold node in Munich), the lane
// panel already says where the lane stands: /api/status answers at once. poll()
// takes over once the project is read.
async function laneWhileReading() {
  while (!state.overview) {
    try {
      const status = await api("/api/status");
      if (!state.overview) renderLane(status.lane);
    } catch {
      // start() says what is wrong with the server.
    }
    await new Promise((resolve) => setTimeout(resolve, POLL_MS));
  }
}

// The list of what can be shown; the current choice stays chosen while it exists.
function fillChoices(overview) {
  const select = $("series");
  const chosen = select.value;
  select.replaceChildren();
  $("project").textContent = overview.project + (overview.variant ? ` · ${overview.variant}` : "");
  document.title = `${overview.project} · results`;
  const group = (label, entries) => {
    if (!entries.length) return;
    const element = document.createElement("optgroup");
    element.label = label;
    for (const [value, text] of entries) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = text;
      element.append(option);
    }
    select.append(element);
  };
  group("Tilt-series", overview.series.map((series) => [`series/${series.id}`, series.id + (
    series.picks ? ""
      : series.tomogram ? " · tomogram only"
        : series.problems.length ? " · could not be read" : " · no tomogram")]));
  const classification = overview.classification;
  if (classification) {
    // A run marked reading is named before the server has read it (its first reading
    // reads the runs after the series): the page asks again when they are read.
    group("Classification", classification.runs.map((run) => [`mra/${run.name}`, run.name + (
      run.reading ? " · being read"
        : run.problem ? " · could not be read"
          : ` · ${run.finished} of ${run.planned ?? "?"} iterations`)]));
    group("Resolution", classification.fsc.map((one) => [`fsc/${one.name}`, `${one.name} · FSC`]));
  }
  const values = [...select.options].map((option) => option.value);
  if (values.includes(chosen)) select.value = chosen;
  return values;
}

function firstChoice(overview, values, wanted) {
  const preferred = overview.series.find((s) => s.picks) || overview.series.find((s) => s.tomogram);
  return values.includes(wanted) ? wanted
    : values.includes(`series/${wanted}`) ? `series/${wanted}`
      : preferred ? `series/${preferred.id}` : values[0];
}

// The views: a tilt-series, a classification run (mra.js), an FSC (mra.js).
function route(value) {
  live.view = value;
  history.replaceState(null, "", `#${encodeURI(value)}`);
  const cut = value.indexOf("/");
  const kind = value.slice(0, cut);
  const name = value.slice(cut + 1);
  showView(kind);
  showTabs(kind, name);
  if (typeof showAbout === "function") showAbout(); // chat.js: what a question goes with
  if (kind === "series") loadSeries(name);
  else if (kind === "ctf") loadCtf(name);
  else if (kind === "mra") loadRun(name);
  else if (kind === "fsc") loadFsc(name);
}

function showView(kind) {
  for (const one of ["series", "ctf", "mra", "fsc"]) $(`${one}-view`).hidden = one !== kind;
  parkViewer3d();
}

// A view of a series other than its tomogram is chosen by its tab; the list above
// names the series alone.
function choiceOf(view) {
  return view && view.startsWith("ctf/") ? `series/${view.slice(4)}` : view;
}

function showTabs(kind, name) {
  const tabs = $("series-tabs");
  tabs.hidden = kind !== "series" && kind !== "ctf";
  if (tabs.hidden) return;
  const series = (state.overview.series || []).find((one) => one.id === name);
  $("tab-series").classList.toggle("active", kind === "series");
  $("tab-ctf").classList.toggle("active", kind === "ctf");
  $("tab-ctf").disabled = !(series && series.ctf);
  $("tab-ctf").title = series && series.ctf ? "" : "no CTF fit for this series yet";
}

// keep: a refresh of the series shown, after its results changed. The last view stays
// on screen until the new pictures at the same place have arrived, and the slabs, the
// threshold and the chosen pick are carried over while they still exist.
async function loadSeries(id, keep = false) {
  const ticket = ++live.loads;
  const before = keep && state.doc && state.doc.series === id ? remembered() : null;
  if (!before) {
    setStatus(`Reading ${id}. The first look at a series cuts its slabs, which takes a few seconds.`);
    $("viewers").hidden = true;
    $("side").hidden = true;
  }
  let doc;
  try {
    doc = await api(`/api/series/${encodeURIComponent(id)}`);
  } catch (error) {
    if (ticket !== live.loads) return;
    setStatus(`${id}: ${error.message}` + (before ? " The page shows what it last read." : ""), true);
    return;
  }
  if (ticket !== live.loads || $("series").value !== `series/${id}`) return; // overtaken
  if (before && before.key === doc.key) return; // the same results: nothing to redraw
  const base = `/img/${encodeURIComponent(id)}/${doc.key}/`;
  const images = {};
  if (doc.tomogram) {
    for (const name of ["xy", "xz"]) {
      const stack = doc.tomogram.stacks[name];
      images[name] = Array.from({ length: stack.count }, (_, k) => {
        const image = new Image();
        image.decoding = "async";
        image.onload = () => { if (state.doc === doc && state.index[name] === k) draw(name); };
        image.src = `${base}${name}_${String(k).padStart(3, "0")}.png`;
        return image;
      });
    }
    if (before) { // wait for the pictures at the place shown, so the view never goes blank
      await Promise.all(["xy", "xz"].map((name) => arrived(
        images[name][Math.min(before.index[name], images[name].length - 1)])));
      if (ticket !== live.loads || $("series").value !== `series/${id}`) return;
    }
  }
  state.doc = doc;
  state.selected = null;
  state.base = base;
  showProblems(doc.problems);
  $("side").hidden = false;
  if (!doc.tomogram) {
    setStatus(doc.problems.length
      ? `${id}: no tomogram shown; what could not be read is listed below.`
      : `${id} has no tomogram yet.`);
    $("viewers").hidden = true;
    $("scores-panel").hidden = true;
    $("pick-panel").hidden = true;
    return;
  }
  for (const name of ["xy", "xz"]) {
    const stack = doc.tomogram.stacks[name];
    state.images[name] = images[name];
    const slider = $(`${name}-slider`);
    slider.max = String(stack.count - 1);
    state.index[name] = before ? Math.min(before.index[name], stack.count - 1)
      : Math.floor((stack.count - 1) / 2);
    slider.value = String(state.index[name]);
  }
  setUpPicks();
  let caption = doc.tomogram.caption;
  if (doc.picks) {
    caption += ` Circles: a sphere with ${doc.picks.radius_source} ` +
      `(${doc.picks.radius_px.toFixed(1)} voxels, ${nm(doc.picks.radius_px)} nm).`;
  }
  $("caption").textContent = caption;
  $("viewers").hidden = false;
  setStatus("");
  if (before) carryOver(before);
  drawAll();
  if (!before) resetViewer3d();
}

function arrived(image) {
  if (!image || image.complete) return Promise.resolve();
  return new Promise((resolve) => {
    image.addEventListener("load", resolve, { once: true });
    image.addEventListener("error", resolve, { once: true });
    setTimeout(resolve, 15000);
  });
}

function remembered() {
  const p = state.doc.picks;
  const i = state.selected;
  return {
    key: state.doc.key,
    index: { ...state.index },
    threshold: p ? state.threshold : null,
    pick: p && i != null ? { x: p.x[i], y: p.y[i], z: p.z[i], rank: p.rank[i] } : null,
  };
}

// After new results of the same series: the threshold by its score, the pick by its place.
function carryOver(before) {
  const p = state.doc.picks;
  const notes = [`${state.doc.series}: new results, read at ${clock(new Date())}.`];
  if (p && before.threshold != null) {
    const span = p.maxScore - p.minScore;
    const fraction = span > 0 ? (before.threshold - p.minScore) / span : 0;
    $("threshold").value = String(Math.round(Math.min(1, Math.max(0, fraction)) * 1000));
    updateThreshold(before.threshold);
  }
  if (before.pick) {
    const found = p ? p.x.findIndex((x, i) => x === before.pick.x && p.y[i] === before.pick.y
      && p.z[i] === before.pick.z) : -1;
    if (found >= 0) {
      const xy = state.index.xy;
      const xz = state.index.xz;
      selectPick(found);
      state.index.xy = xy; // the slabs stay where the person had them
      state.index.xz = xz;
      $("xy-slider").value = String(xy);
      $("xz-slider").value = String(xz);
    } else {
      notes.push(`The pick of rank ${before.pick.rank} at x ${before.pick.x}, y ${before.pick.y}, ` +
        `z ${before.pick.z} is not among the new picks.`);
    }
  }
  showConnection(notes.join(" "), 12000, true);
}

// ---- Mol* ---------------------------------------------------------------------------
// Loaded only when asked for: the script is 5 MB, served by this server from its
// own pinned copy (configs/viewer_assets.toml), never from a CDN.

let molstarLoading = null;

function loadMolstar() {
  if (window.molstar && window.molstar.Viewer) return Promise.resolve();
  if (!molstarLoading) {
    molstarLoading = new Promise((resolve, reject) => {
      const css = document.createElement("link");
      css.rel = "stylesheet";
      css.href = "/vendor/molstar/molstar.css";
      document.head.append(css);
      const script = document.createElement("script");
      script.src = "/vendor/molstar/molstar.js";
      script.onload = resolve;
      script.onerror = () => {
        molstarLoading = null;
        reject(new Error("Mol* could not be loaded from this server"));
      };
      document.head.append(script);
    });
  }
  return molstarLoading;
}

// One Mol* viewer for the whole page, moved into the slot of the view that shows maps.
const MOLSTAR_OPTIONS = {
  layoutIsExpanded: false,
  layoutShowControls: true,
  collapseRightPanel: true,
  layoutShowRemoteState: false,
  layoutShowSequence: false,
  layoutShowLog: false,
  layoutShowLeftPanel: false,
  viewportShowExpand: true,
  viewportShowSelectionMode: false,
  viewportShowAnimation: false,
  viewportShowTrajectoryControls: false,
};

function parkViewer3d() {
  const host = $("viewer3d");
  host.hidden = true;
  document.body.append(host);
  if (state.viewer) state.viewer.plugin.clear();
}

// volumes: [{ url, type: "relative" | "absolute", value, color, alpha }], drawn as isosurfaces.
async function showVolumes(slotId, volumes) {
  if (!state.overview.viewer3d) {
    throw new Error("Mol* is not installed next to this server: run scripts/fetch_viewer_assets.py.");
  }
  await loadMolstar();
  const host = $("viewer3d");
  $(slotId).append(host);
  host.hidden = false;
  if (!state.viewer) {
    state.viewer = await molstar.Viewer.create("viewer3d", MOLSTAR_OPTIONS);
  } else {
    await state.viewer.plugin.clear();
    state.viewer.handleResize();
  }
  for (const volume of volumes) {
    await state.viewer.loadVolumeFromUrl(
      { url: volume.url, format: "ccp4", isBinary: true },
      [{ type: volume.type, value: volume.value, color: volume.color, alpha: volume.alpha ?? 1 }],
    );
  }
}

function resetViewer3d() {
  const template = state.doc && state.doc.template;
  const section = $("viewer3d-section");
  section.hidden = !template || !template.maps.includes("template.mrc");
  if (section.hidden) return;
  parkViewer3d();
  $("show-3d").hidden = false;
  $("show-3d").disabled = !state.overview.viewer3d;
  $("viewer3d-note").textContent = state.overview.viewer3d
    ? "Mol* is loaded the first time it is asked for (5 MB)."
    : "Mol* is not installed next to this server: run scripts/fetch_viewer_assets.py.";
}

async function show3d() {
  const doc = state.doc;
  const template = doc.template;
  const note = $("viewer3d-note");
  $("show-3d").disabled = true;
  note.textContent = "Loading Mol*…";
  try {
    const base = `/map/${encodeURIComponent(doc.series)}/${doc.key}/`;
    const level = 1.0 * template.protein_sign;
    const volumes = [{ url: `${base}template.mrc`, type: "relative", value: level, color: 0xfacc15 }];
    if (template.maps.includes("mask.mrc")) {
      volumes.push({ url: `${base}mask.mrc`, type: "absolute", value: 0.5, color: 0x9aa1aa,
        alpha: 0.25 });
    }
    await showVolumes("template-3d-slot", volumes);
    $("show-3d").hidden = true;
    note.textContent =
      `The template as it was matched, its surface at ${level > 0 ? "+" : "−"}1σ on the ` +
      `protein's side (sign: ${template.protein_sign_source})` +
      (template.maps.includes("mask.mrc") ? "; its mask at 0.5, translucent" : "") +
      ". Mol*'s panel on the right changes the levels.";
  } catch (error) {
    note.textContent = error.message;
    $("show-3d").disabled = false;
  }
}

$("show-3d").addEventListener("click", show3d);

function showProblems(problems) {
  const list = $("problems");
  list.replaceChildren(...(problems || []).map((text) => {
    const item = document.createElement("li");
    item.textContent = text;
    return item;
  }));
  $("problems-panel").hidden = !problems || problems.length === 0;
}

function setUpPicks() {
  const doc = state.doc;
  const p = doc.picks;
  $("scores-panel").hidden = !p;
  $("pick-panel").hidden = !p;
  $("pick-figure").hidden = true;
  $("pick-details").textContent = "Click a circle, or step through the picks by score.";
  if (!p) return;
  p.minScore = Math.min(...p.score);
  p.maxScore = Math.max(...p.score);
  state.threshold = p.minScore;
  $("threshold").value = "0";
  const template = $("template-figure");
  template.hidden = !doc.template;
  if (doc.template) $("template-tile").src = `${state.base}template.png`;
  updateThreshold();
}

// ---- drawing -----------------------------------------------------------------

function visible(i) {
  return state.doc.picks.score[i] >= state.threshold;
}

function draw(name) {
  const doc = state.doc;
  if (!doc || !doc.tomogram) return;
  const stack = doc.tomogram.stacks[name];
  const viewer = $(`${name}-viewer`);
  const stage = viewer.querySelector(".stage");
  const picture = viewer.querySelector("canvas.picture");
  const overlay = viewer.querySelector("canvas.overlay");
  const cssWidth = stage.clientWidth;
  if (cssWidth === 0) return;
  const scale = cssWidth / stack.width; // screen pixels per picture pixel
  const cssHeight = stack.height * scale;
  const dpr = window.devicePixelRatio || 1;
  stage.style.height = `${cssHeight}px`;
  for (const canvas of [picture, overlay]) {
    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    canvas.style.width = `${cssWidth}px`;
    canvas.style.height = `${cssHeight}px`;
  }
  const k = state.index[name];
  const image = state.images[name][k];
  const context = picture.getContext("2d");
  if (image && image.complete && image.naturalWidth) {
    context.drawImage(image, 0, 0, picture.width, picture.height);
  }
  picture.style.filter = `brightness(${state.brightness}) contrast(${state.contrast})`;

  const ink = overlay.getContext("2d");
  ink.setTransform(dpr * scale, 0, 0, dpr * scale, 0, 0);
  ink.clearRect(0, 0, stack.width, stack.height);
  const line = 1 / scale; // one screen pixel, in picture pixels

  // Where the other view's slab cuts this one.
  const other = name === "xy" ? "xz" : "xy";
  const [top, middle, bottom] = stack.bands[state.index[other]];
  ink.fillStyle = "rgba(255, 255, 255, 0.07)";
  ink.fillRect(0, top, stack.width, bottom - top);
  ink.setLineDash([4 * line, 4 * line]);
  ink.strokeStyle = "rgba(255, 255, 255, 0.45)";
  ink.lineWidth = line;
  ink.beginPath();
  ink.moveTo(0, middle);
  ink.lineTo(stack.width, middle);
  ink.stroke();
  ink.setLineDash([]);

  let shown = 0;
  const p = doc.picks;
  if (p) {
    for (const [i, u, v, r] of doc.overlay[name][k]) {
      const above = visible(i);
      if (!above && !state.showBelow) continue;
      if (above) shown += 1;
      ink.beginPath();
      ink.arc(u, v, r, 0, 2 * Math.PI);
      if (i === state.selected) {
        ink.lineWidth = 3 * line;
        ink.strokeStyle = "#ffffff";
      } else if (above) {
        ink.lineWidth = 1.5 * line;
        ink.strokeStyle = rampColour(scoreFraction(i));
      } else {
        ink.lineWidth = line;
        ink.strokeStyle = "rgba(160, 160, 160, 0.7)";
        ink.setLineDash([3 * line, 3 * line]);
      }
      ink.stroke();
      ink.setLineDash([]);
    }
  }
  const centre = doc.tomogram.stacks[name].centres[k];
  const axis = name === "xy" ? "z" : "y";
  let label = `${axis} = ${nm(centre)} nm · slab ${k + 1} of ${stack.count}`;
  if (p) label += ` · ${shown} pick${shown === 1 ? "" : "s"}`;
  $(`${name}-label`).textContent = label;
}

function drawAll() {
  draw("xy");
  draw("xz");
}

function drawHistogram() {
  const p = state.doc.picks;
  const canvas = $("histogram");
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ink = canvas.getContext("2d");
  ink.setTransform(dpr, 0, 0, dpr, 0, 0);
  ink.clearRect(0, 0, width, height);
  const values = p.sigma || p.score;
  const low = Math.min(...values);
  const high = Math.max(...values);
  const bins = 40;
  const span = high > low ? high - low : 1;
  const counts = new Array(bins).fill(0);
  for (const value of values) {
    counts[Math.min(bins - 1, Math.floor(((value - low) / span) * bins))] += 1;
  }
  const most = Math.max(...counts, 1);
  const left = 4;
  const right = width - 4;
  const base = height - 18;
  const top = 6;
  const x = (value) => left + ((value - low) / span) * (right - left);
  const thresholdValue = p.sigma && p.search_sigma
    ? state.threshold / p.search_sigma : state.threshold;
  for (let b = 0; b < bins; b += 1) {
    const from = low + (b / bins) * span;
    const to = low + ((b + 1) / bins) * span;
    const barHeight = (counts[b] / most) * (base - top);
    const above = to > thresholdValue;
    ink.fillStyle = rampColour((b + 0.5) / bins, above ? 0.9 : 0.25);
    ink.fillRect(x(from) + 0.5, base - barHeight, Math.max(1, x(to) - x(from) - 1), barHeight);
  }
  ink.fillStyle = getComputedStyle(document.body).color;
  ink.font = "11px system-ui, sans-serif";
  ink.textBaseline = "top";
  ink.textAlign = "left";
  ink.fillText(low.toFixed(p.sigma ? 1 : 3), left, base + 3);
  ink.textAlign = "right";
  ink.fillText(high.toFixed(p.sigma ? 1 : 3), right, base + 3);
  ink.textAlign = "center";
  ink.fillText(p.sigma ? "score (σ of the search's noise)" : "score", (left + right) / 2, base + 3);
  if (p.sigma && p.floor_sigma != null && p.floor_sigma >= low && p.floor_sigma <= high) {
    ink.strokeStyle = "rgba(248, 113, 113, 0.9)";
    ink.setLineDash([3, 3]);
    ink.beginPath();
    ink.moveTo(x(p.floor_sigma), top);
    ink.lineTo(x(p.floor_sigma), base);
    ink.stroke();
    ink.setLineDash([]);
    ink.fillStyle = "rgba(248, 113, 113, 0.95)";
    ink.textAlign = "left";
    ink.fillText("noise: 1 peak", Math.min(x(p.floor_sigma) + 3, right - 70), top);
  }
  ink.strokeStyle = getComputedStyle(document.body).color;
  ink.lineWidth = 1.5;
  ink.beginPath();
  ink.moveTo(x(thresholdValue), top);
  ink.lineTo(x(thresholdValue), base);
  ink.stroke();
}

// ---- threshold -------------------------------------------------------------------

// `exact`: a score to keep (new results of the same series), not the slider's place,
// which is rounded to 1/1000 of the range and would creep up one pick per refresh.
function updateThreshold(exact = null) {
  const p = state.doc.picks;
  const fraction = Number($("threshold").value) / 1000;
  state.threshold = typeof exact === "number" ? exact
    : p.minScore + fraction * (p.maxScore - p.minScore);
  // The lowest pick at or above the slider stands for it, so the line and the count agree.
  const kept = p.score.filter((s) => s >= state.threshold);
  const cut = kept.length ? Math.min(...kept) : state.threshold;
  state.threshold = cut;
  const sigmaText = p.search_sigma ? ` (${(cut / p.search_sigma).toFixed(1)}σ)` : "";
  $("threshold-label").textContent =
    `At or above ${cut.toFixed(4)}${sigmaText}: ${kept.length} of ${p.count} picks`;
  $("toml-line").textContent =
    `[pick]\ncut_off = ${cut.toFixed(4)}  # ${kept.length} of the ${p.count} picks on this page`;
  if (state.selected != null && !visible(state.selected) && !state.showBelow) {
    state.selected = null;
    $("pick-figure").hidden = true;
  }
  drawHistogram();
  drawAll();
}

// ---- picks ----------------------------------------------------------------------

function selectPick(i) {
  const doc = state.doc;
  const p = doc.picks;
  state.selected = i;
  state.index.xy = p.xy_slab[i];
  state.index.xz = p.xz_slab[i];
  $("xy-slider").value = String(state.index.xy);
  $("xz-slider").value = String(state.index.xz);
  const voxel = doc.tomogram.voxel_angstrom / 10;
  $("pick-details").textContent =
    `Rank ${p.rank[i]} of ${p.count} · score ${scoreText(i)} · ` +
    `x ${p.x[i]}, y ${p.y[i]}, z ${p.z[i]} voxels · ` +
    `${(p.z[i] * voxel).toFixed(0)} nm above the bottom`;
  const caption = p.oriented
    ? "XY, XZ and YZ through the pick, turned into the template's frame by its angles"
    : "XY, XZ and YZ through the pick, not turned: the picks carry no angles";
  $("pick-tile-caption").textContent = caption +
    (p.low_pass_angstrom ? `, low-passed to the search's ${p.low_pass_angstrom} Å.` : ".");
  $("pick-tile").src = `${state.base}pick_${i}.png`;
  $("pick-figure").hidden = false;
  drawAll();
}

function step(direction) {
  const p = state.doc && state.doc.picks;
  if (!p) return;
  const order = p.order.filter((i) => visible(i));
  if (order.length === 0) return;
  const at = state.selected == null ? -1 : order.indexOf(state.selected);
  let next;
  if (at === -1) next = direction > 0 ? 0 : order.length - 1;
  else next = Math.min(order.length - 1, Math.max(0, at + direction));
  selectPick(order[next]);
}

function pictureCoordinates(name, event) {
  const stack = state.doc.tomogram.stacks[name];
  const stage = $(`${name}-viewer`).querySelector(".stage");
  const scale = stage.clientWidth / stack.width;
  const box = event.target.getBoundingClientRect();
  return { u: (event.clientX - box.left) / scale, v: (event.clientY - box.top) / scale, scale };
}

function onViewerClick(name, event) {
  const doc = state.doc;
  if (!doc || !doc.tomogram) return;
  const { u, v, scale } = pictureCoordinates(name, event);
  if (doc.picks) {
    let best = null;
    for (const [i, cu, cv, r] of doc.overlay[name][state.index[name]]) {
      if (!visible(i) && !state.showBelow) continue;
      const distance = Math.hypot(u - cu, v - cv);
      if (distance <= r + 4 / scale && (best === null || distance < best.distance)) {
        best = { i, distance };
      }
    }
    if (best) {
      selectPick(best.i);
      return;
    }
  }
  // Elsewhere: move the other view to the slab that holds this row.
  const other = name === "xy" ? "xz" : "xy";
  const bands = doc.tomogram.stacks[name].bands;
  const hit = bands.findIndex(([top, , bottom]) => v >= top && v < bottom);
  if (hit >= 0) {
    state.index[other] = hit;
    $(`${other}-slider`).value = String(hit);
    drawAll();
  }
}

// ---- wiring -------------------------------------------------------------------------

for (const name of ["xy", "xz"]) {
  $(`${name}-slider`).addEventListener("input", (event) => {
    state.index[name] = Number(event.target.value);
    drawAll();
  });
  $(`${name}-viewer`).querySelector("canvas.overlay")
    .addEventListener("click", (event) => onViewerClick(name, event));
}

$("threshold").addEventListener("input", updateThreshold);
$("show-below").addEventListener("change", (event) => {
  state.showBelow = event.target.checked;
  drawAll();
});
$("previous").addEventListener("click", () => step(-1));
$("next").addEventListener("click", () => step(1));
$("copy-toml").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText($("toml-line").textContent);
    $("copy-toml").textContent = "Copied";
    setTimeout(() => { $("copy-toml").textContent = "Copy"; }, 1500);
  } catch {
    $("copy-toml").textContent = "Select and copy";
  }
});
$("brightness").addEventListener("input", (event) => {
  state.brightness = Number(event.target.value);
  drawAll();
});
$("contrast").addEventListener("input", (event) => {
  state.contrast = Number(event.target.value);
  drawAll();
});
$("reset-display").addEventListener("click", () => {
  state.brightness = 1;
  state.contrast = 1;
  $("brightness").value = "1";
  $("contrast").value = "1";
  drawAll();
});

document.addEventListener("keydown", (event) => {
  if ($("series-view").hidden || !state.doc || !state.doc.tomogram) return;
  const target = event.target;
  if (target instanceof HTMLInputElement || target instanceof HTMLSelectElement) return;
  const stack = state.doc.tomogram.stacks.xy;
  if (event.key === "ArrowUp" || event.key === "ArrowDown") {
    const change = event.key === "ArrowUp" ? 1 : -1;
    state.index.xy = Math.min(stack.count - 1, Math.max(0, state.index.xy + change));
    $("xy-slider").value = String(state.index.xy);
    drawAll();
    event.preventDefault();
  } else if (event.key === "n") {
    step(1);
  } else if (event.key === "p") {
    step(-1);
  }
});

let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    drawAll();
    if (state.doc && state.doc.picks) drawHistogram();
  }, 100);
});

start();

// ---- following the lane (step 2) -----------------------------------------------------

function clock(date) {
  return date ? date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })
    : "—";
}

function showConnection(text, hideAfterMs = 0, ok = false) {
  const note = $("connection");
  note.textContent = text;
  note.hidden = !text;
  note.classList.toggle("ok", ok);
  clearTimeout(live.noteTimer);
  if (hideAfterMs) live.noteTimer = setTimeout(() => { note.hidden = true; }, hideAfterMs);
}

async function poll() {
  let status = null;
  try {
    status = await api("/api/status");
  } catch (error) {
    live.failing = true;
    // 403: a server answers, but not to this page's sign-in: it is a new server (the
    // job was restarted), which open_dashboard gives a new link to.
    showConnection(error.status === 403
      ? "The server here was replaced by a new one, which does not accept this page's " +
        "sign-in" + (live.lastOk ? ` (the old one answered last at ${clock(live.lastOk)})` : "") +
        ": run open_dashboard again and use the link it prints. This page keeps what it showed."
      : `No answer from the server since ${clock(live.lastOk)} ` +
        (error.status ? `(${error.message}). ` : "(the tunnel or the network is down: " +
          "open_dashboard reopens its tunnel by itself while it runs; if it stopped, run " +
          "it again). ") +
        "The page keeps what it shows and asks again every few seconds.");
  }
  if (status) {
    if (live.failing) {
      live.failing = false;
      showConnection(`Connected again at ${clock(new Date())}.`, 8000, true);
    }
    live.lastOk = new Date();
    const changed = status.revision !== live.revision
      || status.classification_revision !== live.mraRevision;
    if (changed && status.read) {
      try {
        await refresh();
        live.revision = status.revision;
        live.mraRevision = status.classification_revision;
      } catch (error) {
        showConnection(`New results could not be read yet: ${error.message}`, 8000);
      }
    }
    renderLane(status.lane);
    // A run on view: where it stands, from the server's copy, asked again once a minute.
    if (live.view && live.view.startsWith("mra/") && typeof loadRunStatus === "function") {
      loadRunStatus(live.view.slice(4));
    }
  }
  setTimeout(poll, document.hidden ? POLL_HIDDEN_MS : POLL_MS);
}

// The registry or a run changed: the list again, then the view shown, kept in place.
async function refresh() {
  const overview = await api("/api/project");
  state.overview = overview;
  const shown = live.view;
  const values = fillChoices(overview);
  if (!shown) {
    const first = firstChoice(overview, values, "");
    if (first) {
      showConnection(`The first results arrived at ${clock(new Date())}.`, 12000, true);
      $("series").value = first;
      route(first);
    } else {
      setStatus(overview.waiting || "This project has no series and no classification yet.");
    }
    return;
  }
  if (!values.includes(choiceOf(shown))) {
    showConnection(`${shown.replace("/", " ")} is no longer in the project; the page still ` +
      "shows what it last read of it. Choose another above.");
    return;
  }
  const cut = shown.indexOf("/");
  const kind = shown.slice(0, cut);
  const name = shown.slice(cut + 1);
  showTabs(kind, name);
  if (kind === "series") await loadSeries(name, true);
  else if (kind === "ctf") await loadCtf(name, true);
  else if (kind === "mra" && typeof refreshRun === "function") await refreshRun(name);
  else if (kind === "fsc" && typeof loadFsc === "function") await loadFsc(name);
}

function ago(iso) {
  if (!iso) return "";
  const seconds = Math.max(0, Math.round((Date.now() - Date.parse(iso)) / 1000));
  return seconds < 90 ? `${seconds} s ago` : `${Math.round(seconds / 60)} min ago`;
}

function renderLane(lane) {
  live.lane = lane;
  const panel = $("lane");
  if (!lane || (!lane.data && !lane.error)) {
    panel.hidden = !lane || !lane.running;
    if (lane && lane.running) $("lane-summary").textContent = "asking Slurm for the first time…";
    return;
  }
  panel.hidden = false;
  const data = lane.data;
  const parts = [];
  if (data) parts.push(`${data.lane} · ${data.variant}`);
  if (lane.checked) {
    parts.push(`checked at ${clock(new Date(lane.checked))} (${ago(lane.checked)}` +
      (lane.took != null ? `, took ${lane.took} s` : "") + ")");
  }
  if (lane.running) parts.push("asking Slurm again…");
  if (lane.error) {
    parts.push((lane.failed_at ? `the check at ${clock(new Date(lane.failed_at))} failed` :
      "the last check failed") + `: ${lane.error}`);
  }
  $("lane-summary").textContent = parts.join(" · ");
  if (!data) return;
  const shown = live.view && live.view.startsWith("series/") ? live.view.slice(7) : null;
  const row = shown && data.series.find((one) => one.id === shown);
  const steps = $("lane-steps");
  steps.replaceChildren(...(row ? data.steps.map((step) => stepChip(shown, step, row.steps[step]))
    : []));
  steps.hidden = !row;
  if (!row) {
    const ran = data.series.filter((one) =>
      Object.values(one.steps).some((entry) => entry.state !== "none"));
    const crashed = data.series.filter((one) =>
      Object.values(one.steps).some((entry) => entry.state === "crashed"));
    $("lane-summary").textContent += ` · ${ran.length} of ${data.series.length} series ` +
      `have run a step` + (crashed.length ? `; a step crashed in ${crashed.map((one) =>
        one.id).join(", ")}` : "");
  }
  if (row) {
    const order = data.steps;
    const entry = (step) => row.steps[step];
    // The step run last, by when it ended (step_timings.jsonl), and the furthest one in
    // the lane's order: after a rerun or a crash these differ.
    const latest = order.filter((step) => entry(step) && entry(step).finished_at)
      .reduce((best, step) => !best || Date.parse(entry(step).finished_at) >
        Date.parse(entry(best).finished_at) ? step : best, null);
    const done = order.filter((step) => entry(step) && entry(step).state !== "none");
    const furthest = done[done.length - 1];
    const next = furthest ? order.slice(order.indexOf(furthest) + 1)
      .find((step) => !entry(step) || entry(step).state === "none") : order[0];
    const crashed = order.filter((step) => entry(step) && entry(step).state === "crashed");
    const said = [];
    if (latest) {
      said.push(`last run ${latest} (${STATE_WORDS[entry(latest).state]}) at ` +
        new Date(entry(latest).finished_at).toLocaleString());
    } else if (!furthest) {
      said.push("no step has run");
    }
    if (furthest && furthest !== latest) {
      said.push(`furthest step ${furthest} (${STATE_WORDS[entry(furthest).state]})`);
    }
    if (crashed.length) said.push(`crashed: ${crashed.join(", ")}, click it for its logs`);
    said.push(next ? `next in the lane's order: ${next}` : "every step has run");
    $("lane-summary").textContent += ` · ${shown}: ${said.join("; ")}`;
  }
  const queued = (data.waiting || []).map((job) => {
    const item = document.createElement("li");
    item.textContent = `${job.id} ${job.name} · queued${job.reason ? ` (${job.reason})` : ""}`;
    return item;
  });
  const logged = [...(data.jobs || [])].reverse().slice(0, 8).map((job) => {
    const item = document.createElement("li");
    item.textContent = `${job.id} ${job.name} · ${job.outcome}` +
      (job.slurm ? ` · Slurm ${job.slurm.state}` +
        (job.slurm.elapsed ? `, ${job.slurm.elapsed}` : "") : "");
    for (const failed of job.failed || []) {
      // show_project.py: {series, step, exit_code} for each step that exited non-zero.
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = `${failed.series} ${failed.step}` +
        (failed.exit_code != null ? ` (exit ${failed.exit_code})` : "");
      button.title = "the lines that matter from this step's logs";
      button.addEventListener("click", () => showFailure(failed.series, failed.step));
      item.append(" · failed: ", button);
    }
    return item;
  });
  $("lane-jobs").replaceChildren(...queued, ...logged);
  $("lane-jobs-details").querySelector("summary").textContent =
    `Slurm jobs (${(data.waiting || []).length} queued, ${(data.jobs || []).length} logged)`;
}

const STATE_WORDS = { none: "not run", ok: "ok", unknown: "QC unknown", warning: "warning",
  fail: "QC failed", crashed: "crashed" };

function stepChip(series, step, entry) {
  const item = document.createElement("li");
  const stateName = entry ? entry.state : "none";
  item.className = stateName;
  const lines = [`${step}: ${STATE_WORDS[stateName] || stateName}`];
  if (entry && entry.finished_at) {
    lines.push(`finished ${entry.finished_at}` +
      (entry.seconds != null ? `, ${Math.round(entry.seconds)} s` : ""));
  }
  if (entry && entry.exit_code) lines.push(`exit code ${entry.exit_code}`);
  for (const record of (entry && entry.qc) || []) {
    // show_project.py: a crash in the last run wins; the QC on file is an earlier run's.
    lines.push(`QC ${record.qc_type}: ${record.status}` +
      (stateName === "crashed" ? " (an earlier run's)" : ""));
    for (const warning of record.warnings || []) lines.push(`  ${warning}`);
  }
  item.title = lines.join("\n");
  if (stateName === "crashed") {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = step;
    button.addEventListener("click", () => showFailure(series, step));
    item.append(button);
  } else {
    item.textContent = step;
  }
  return item;
}

async function showFailure(series, step) {
  const holder = $("lane-failure");
  holder.textContent = `Reading the logs of ${step} for ${series}…`;
  let answer;
  try {
    answer = await api(`/api/failure/${encodeURIComponent(series)}/${encodeURIComponent(step)}`);
  } catch (error) {
    holder.textContent = `${step}: ${error.message}`;
    return;
  }
  const details = document.createElement("details");
  details.open = true;
  const summary = document.createElement("summary");
  const data = answer.data || {};
  const failures = data.failures || [];
  const earlier = (data.rerun_since || []).filter((one) => one.step === step);
  const qcs = (data.qc_failures || []).filter((one) => one.step === step);
  summary.textContent = `${series} · ${step}: ` + (failures.length
    ? `${failures.length} failure${failures.length === 1 ? "" : "s"}`
    : earlier.length ? "failed before, and passed when run again"
      : qcs.length ? "ran, but its result failed QC" : "no failure on record") +
    (answer.error ? ` (${answer.error})` : "");
  details.append(summary);
  for (const failure of failures) {
    const found = excerpts(failure);
    const line = document.createElement("p");
    line.textContent = `${failure.kind || "failed"}` +
      (failure.exit_code != null ? `, exit code ${failure.exit_code}` : "") +
      (failure.finished_at ? `, ended ${new Date(failure.finished_at).toLocaleString()}` : "") +
      (failure.seconds != null ? ` after ${Math.round(failure.seconds)} s` : "") +
      (failure.job && failure.job.id ? ` in job ${failure.job.id}` : "") +
      (found.length ? "" : ". No log of this run was found: no Slurm log names it, and no " +
        "program log was written while it ran.");
    details.append(line);
    for (const [title, lines] of found) details.append(...logLines(title, lines));
  }
  for (const entry of earlier) {
    const line = document.createElement("p");
    line.textContent = `It failed in job${entry.jobs.length === 1 ? "" : "s"} ` +
      entry.jobs.map((job) => `${job.id} (started ${localTime(job.started)})`).join(", ") +
      ` and passed when run again, at ${localTime(entry.passed_at)}.`;
    details.append(line);
    for (const job of entry.jobs) {
      const title = `${job.log} (job ${job.id}${job.slurm && job.slurm.state ? `, Slurm ${job.slurm.state}` : ""})`;
      if (!("slurm_lines" in job)) {
        const where = document.createElement("p");
        where.className = "numbers";
        where.textContent = title;
        details.append(where);
      } else if (!job.slurm_lines.length) {
        const where = document.createElement("p");
        where.className = "numbers";
        where.textContent = `${title}: no lines of this step in it`;
        details.append(where);
      } else {
        details.append(...logLines(title, job.slurm_lines));
      }
    }
  }
  for (const qc of qcs) {
    const line = document.createElement("p");
    line.textContent = `It ran, but its result failed QC: ${qc.path}` +
      ((qc.warnings || []).length ? ` · ${qc.warnings[0]}` : "");
    details.append(line);
  }
  if (!failures.length && details.childElementCount === 1) {
    const line = document.createElement("p");
    line.textContent = "Nothing in the logs: show_failure.py found no failure of this step.";
    details.append(line);
  }
  holder.replaceChildren(details);
}

// A log's excerpt under its name, numbered as in the file, "…" where lines were left out.
function logLines(title, lines) {
  const heading = document.createElement("p");
  heading.className = "numbers";
  heading.textContent = title;
  const pre = document.createElement("pre");
  const out = [];
  let previous = null;
  for (const one of lines) {
    if (previous !== null && one.line > previous + 1) out.push(`${"…".padStart(6)}`);
    out.push(`${String(one.line).padStart(6)}  ${one.text}`);
    previous = one.line;
  }
  pre.textContent = out.join("\n");
  return [heading, pre];
}

function localTime(text) {
  const date = text ? new Date(text) : null;
  return date && !Number.isNaN(date.getTime()) ? date.toLocaleString() : (text || "?");
}

// The excerpts of one failure, wherever show_failure.py put them: [title, lines].
function excerpts(failure) {
  const found = [];
  const visit = (value, title) => {
    if (Array.isArray(value) && value.length && value[0] && "line" in value[0] && "text" in value[0]) {
      found.push([title, value]);
    } else if (Array.isArray(value)) {
      value.forEach((one) => visit(one, title));
    } else if (value && typeof value === "object") {
      for (const [key, one] of Object.entries(value)) {
        visit(one, value.path || value.log || (key === "lines" ? title : `${title} · ${key}`));
      }
    }
  };
  visit(failure, [failure.series, failure.step, failure.job && failure.job.id]
    .filter(Boolean).join(" · ") || "log");
  return found;
}
