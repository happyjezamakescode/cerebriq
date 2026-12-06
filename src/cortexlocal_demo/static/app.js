"use strict";

// The four contours of a slice, in the order of their buttons.
const CONTOURS = [
  { name: "image_left/outer", label: "Left, outer", boundary: "outer" },
  { name: "image_left/inner", label: "Left, inner", boundary: "inner" },
  { name: "image_right/outer", label: "Right, outer", boundary: "outer" },
  { name: "image_right/inner", label: "Right, inner", boundary: "inner" },
];
const COLORS = { outer: "#ffb000", inner: "#40b0ff" };
const STATUS_TEXT = {
  drawn: "Drawn by a person.",
  proposed: "Proposed by the module. No rule asks for a check.",
  to_check: "Proposed by the module. Please check it.",
};
const REASON_TEXT = {
  outside_key_range: "It lies beyond the first or last drawn slice.",
  lesion: "It is marked as lesion, so the image was not used here.",
  crossing: "The inner and outer contours cross or nearly touch.",
  large_gap: "The nearest drawn slice is far away.",
  poor_local_fit: "The drawn slices nearby were poorly predicted from each other.",
  carry_disagreement: "Following the image from the two sides gave different contours.",
};
const METHOD_TEXT = {
  carry: "Follow the image (recommended)",
  interpolate: "Drawn shapes only",
};
const POINT_RADIUS = 4;
const GRAB_RADIUS = 9;
const CURVE_DELAY_MS = 120;

const el = (id) => document.getElementById(id);
const canvas = el("canvas");
const context = canvas.getContext("2d");

const view = {
  scanId: null,
  server: null,
  slice: 0,
  zoom: 3,
  active: CONTOURS[0].name,
  // Edits that have not been saved yet, by slice: contour name to list of points.
  drafts: {},
  // Curves of the edits, by slice and contour name. Missing until the server answers.
  draftCurves: {},
  // Choices made on the page that the server has not been told yet.
  settings: null,
  images: {},
  dragging: null,
  busy: false,
};

async function api(path, options = {}) {
  const reply = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (reply.status === 401) {
    window.location.href = "/login";
    throw new Error("Please log in again.");
  }
  const body = await reply.json();
  if (!reply.ok) {
    throw new Error(body.detail || "The server could not do that.");
  }
  return body;
}

function say(text, isError = false) {
  el("message").textContent = text;
  el("message").classList.toggle("error", isError);
}

async function withBusy(text, action) {
  if (view.busy) {
    return;
  }
  view.busy = true;
  say(text);
  refreshControls();
  try {
    await action();
  } catch (error) {
    say(error.message, true);
  } finally {
    view.busy = false;
    refreshControls();
    draw();
  }
}

// ---- State of the scan -------------------------------------------------

function takeServerState(state) {
  view.server = state;
  view.settings = {
    lesion: new Set(state.lesion_slices),
    range: [...state.slice_range],
    method: state.method,
  };
}

async function openScan(scanId) {
  await withBusy("Loading the scan…", async () => {
    view.scanId = scanId;
    view.drafts = {};
    view.draftCurves = {};
    view.images = {};
    takeServerState(await api(`/api/scans/${scanId}`));
    const nSlices = view.server.shape[2];
    el("slice").max = nSlices - 1;
    view.slice = Math.floor(nSlices / 2);
    const size = view.server.voxel_size_mm;
    el("scan-info").textContent =
      `${view.server.shape.join(" × ")} voxels of ` +
      `${size[0].toFixed(3)} × ${size[1].toFixed(3)} × ${size[2].toFixed(2)} mm`;
    el("download").href = `/api/scans/${scanId}/download`;
    fitZoom();
    say("");
  });
}

function serverSlice(k) {
  return view.server.slices[String(k)] || null;
}

function hasDraft(k) {
  return Object.prototype.hasOwnProperty.call(view.drafts, k);
}

// The contours to show on a slice: unsaved edits win over what the server holds.
function shownContours(k) {
  if (hasDraft(k)) {
    const shown = {};
    for (const [name, points] of Object.entries(view.drafts[k])) {
      shown[name] = { points, curve: (view.draftCurves[k] || {})[name] || null };
    }
    return shown;
  }
  const record = serverSlice(k);
  return record ? record.contours : {};
}

function startDraft(k) {
  if (hasDraft(k)) {
    return view.drafts[k];
  }
  const points = {};
  const curves = {};
  const record = serverSlice(k);
  for (const [name, contour] of Object.entries(record ? record.contours : {})) {
    points[name] = contour.points.map((p) => [...p]);
    curves[name] = contour.curve;
  }
  view.drafts[k] = points;
  view.draftCurves[k] = curves;
  return points;
}

function dropDraft(k) {
  delete view.drafts[k];
  delete view.draftCurves[k];
}

function settingsChanged() {
  const server = view.server;
  const lesion = [...view.settings.lesion].sort((a, b) => a - b);
  return (
    lesion.join() !== server.lesion_slices.join() ||
    view.settings.range.join() !== server.slice_range.join() ||
    view.settings.method !== server.method
  );
}

// ---- Curves of the edits -----------------------------------------------

const curveTimers = {};

function refreshCurve(k, name) {
  const key = `${k}/${name}`;
  (view.draftCurves[k] = view.draftCurves[k] || {})[name] = null;
  clearTimeout(curveTimers[key]);
  const points = (view.drafts[k] || {})[name] || [];
  if (points.length < 2) {
    return;
  }
  const sent = JSON.stringify(points);
  curveTimers[key] = setTimeout(async () => {
    try {
      const reply = await api(`/api/scans/${view.scanId}/curve`, {
        method: "POST",
        body: JSON.stringify({ points }),
      });
      const current = (view.drafts[k] || {})[name];
      // The points may have moved again while the server was answering.
      if (current && JSON.stringify(current) === sent) {
        view.draftCurves[k][name] = reply.curve;
        draw();
      }
    } catch (error) {
      say(error.message, true);
    }
  }, CURVE_DELAY_MS);
}

// ---- Drawing -----------------------------------------------------------

function scaleY() {
  const size = view.server.voxel_size_mm;
  return view.zoom * (size[1] / size[0]);
}

// A voxel centre sits in the middle of its picture pixel.
function toCanvas(point) {
  return [(point[0] + 0.5) * view.zoom, (point[1] + 0.5) * scaleY()];
}

function toVoxel(x, y) {
  const round = (value) => Math.round(value * 100) / 100;
  return [round(x / view.zoom - 0.5), round(y / scaleY() - 0.5)];
}

function fitZoom() {
  const available = el("canvas-box").clientWidth || 800;
  const fit = Math.floor((available / view.server.shape[0]) * 2) / 2;
  view.zoom = Math.min(6, Math.max(1, fit));
}

function sliceImage(k) {
  if (!view.images[k]) {
    const image = new Image();
    image.onload = draw;
    image.src = `/api/scans/${view.scanId}/slices/${k}.png`;
    view.images[k] = image;
  }
  return view.images[k];
}

function lineStyle(status, isDraft) {
  if (isDraft || status === "drawn") {
    return { width: 2.5, dash: [] };
  }
  if (status === "to_check") {
    return { width: 2, dash: [7, 5] };
  }
  return { width: 1.25, dash: [] };
}

function draw() {
  if (!view.server) {
    return;
  }
  const [nx, ny] = view.server.shape;
  canvas.width = Math.round(nx * view.zoom);
  canvas.height = Math.round(ny * scaleY());
  context.clearRect(0, 0, canvas.width, canvas.height);
  const image = sliceImage(view.slice);
  if (image.complete && image.naturalWidth) {
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
  }

  const record = serverSlice(view.slice);
  const isDraft = hasDraft(view.slice);
  const style = lineStyle(record ? record.status : "drawn", isDraft);
  for (const contour of CONTOURS) {
    const shown = shownContours(view.slice)[contour.name];
    if (!shown || !shown.points.length) {
      continue;
    }
    const isActive = contour.name === view.active;
    const line = (shown.curve || shown.points).map(toCanvas);
    context.strokeStyle = COLORS[contour.boundary];
    context.lineWidth = style.width + (isActive ? 0.75 : 0);
    context.setLineDash(style.dash);
    context.beginPath();
    line.forEach(([x, y], i) => (i ? context.lineTo(x, y) : context.moveTo(x, y)));
    context.stroke();
    context.setLineDash([]);
    shown.points.map(toCanvas).forEach(([x, y], i) => {
      context.beginPath();
      context.arc(x, y, POINT_RADIUS + (isActive ? 1 : 0), 0, 2 * Math.PI);
      context.fillStyle = i === 0 ? "#ffffff" : COLORS[contour.boundary];
      context.fill();
      context.lineWidth = 1;
      context.strokeStyle = "#000000";
      context.stroke();
    });
  }
  refreshControls();
}

// ---- Controls ----------------------------------------------------------

function refreshChips() {
  const box = el("chips");
  box.replaceChildren();
  const [first, last] = view.settings.range;
  for (let k = 0; k < view.server.shape[2]; k += 1) {
    const chip = document.createElement("button");
    const record = serverSlice(k);
    chip.className = "chip";
    chip.textContent = k;
    if (record) {
      chip.classList.add(record.status);
    }
    if (k < first || k > last) {
      chip.classList.add("outside");
    }
    if (view.settings.lesion.has(k)) {
      chip.classList.add("lesion");
    }
    if (hasDraft(k)) {
      chip.classList.add("unsaved");
    }
    if (k === view.slice) {
      chip.classList.add("current");
    }
    chip.title = chipTitle(k, record);
    chip.addEventListener("click", () => goToSlice(k));
    box.append(chip);
  }
}

function chipTitle(k, record) {
  const parts = [`Slice ${k}`];
  parts.push(record ? record.status.replace("_", " ") : "nothing yet");
  if (view.settings.lesion.has(k)) {
    parts.push("lesion");
  }
  if (hasDraft(k)) {
    parts.push("unsaved changes");
  }
  return parts.join(", ");
}

function refreshStatus() {
  const record = serverSlice(view.slice);
  const reasons = el("reasons");
  reasons.replaceChildren();
  if (hasDraft(view.slice)) {
    el("status").textContent = "Unsaved changes. Save the slice to keep them.";
    return;
  }
  if (!record) {
    el("status").textContent = "Nothing on this slice yet.";
    return;
  }
  el("status").textContent = STATUS_TEXT[record.status];
  for (const reason of record.check_reasons) {
    const item = document.createElement("li");
    item.textContent = REASON_TEXT[reason] || reason;
    reasons.append(item);
  }
}

function refreshControls() {
  if (!view.server) {
    return;
  }
  const k = view.slice;
  const record = serverSlice(k);
  const draft = view.drafts[k] || {};
  const activePoints = (shownContours(k)[view.active] || { points: [] }).points;
  const drawnSlices = Object.values(view.server.slices).filter((r) => r.status === "drawn");

  el("slice").value = k;
  el("slice-label").textContent = `Slice ${k} of 0 to ${view.server.shape[2] - 1}`;
  el("zoom-label").textContent = `${view.zoom}×`;
  el("range-first").value = view.settings.range[0];
  el("range-last").value = view.settings.range[1];
  el("range-first").max = el("range-last").max = view.server.shape[2] - 1;
  el("lesion").checked = view.settings.lesion.has(k);
  el("method").value = view.settings.method;

  for (const button of el("contour-buttons").children) {
    const points = (shownContours(k)[button.dataset.name] || { points: [] }).points;
    button.classList.toggle("active", button.dataset.name === view.active);
    button.querySelector("small").textContent = points.length ? `${points.length} points` : "empty";
  }

  const hasPoints = Object.values(draft).some((points) => points.length);
  el("save").disabled = view.busy || !hasDraft(k) || !hasPoints;
  el("save").textContent =
    record && record.status !== "drawn" ? "Save this correction" : "Save this slice";
  el("discard").disabled = view.busy || !hasDraft(k);
  el("undo").disabled = view.busy || !activePoints.length;
  el("clear-contour").disabled = view.busy || !activePoints.length;
  el("copy-nearest").disabled = view.busy || !drawnSlices.length;
  el("remove-slice").disabled = view.busy || !record || record.status !== "drawn";
  el("propose").disabled = view.busy || (!drawnSlices.length && !hasPoints);
  el("propose").textContent =
    view.server.has_proposals && !settingsChanged() ? "Propose again" : "Propose contours";
  el("reset").disabled = view.busy;
  el("scan").disabled = view.busy;

  refreshChips();
  refreshStatus();
}

function goToSlice(k) {
  view.slice = Math.min(Math.max(k, 0), view.server.shape[2] - 1);
  draw();
}

// ---- Editing with the mouse --------------------------------------------

function mousePosition(event) {
  const box = canvas.getBoundingClientRect();
  return [event.clientX - box.left, event.clientY - box.top];
}

// The control point under the mouse. The active contour is searched first.
function pointUnder(x, y) {
  const shown = shownContours(view.slice);
  const names = [view.active, ...CONTOURS.map((c) => c.name).filter((n) => n !== view.active)];
  for (const name of names) {
    const points = (shown[name] || { points: [] }).points;
    for (let i = 0; i < points.length; i += 1) {
      const [px, py] = toCanvas(points[i]);
      if (Math.hypot(px - x, py - y) <= GRAB_RADIUS) {
        return { name, index: i };
      }
    }
  }
  return null;
}

canvas.addEventListener("mousedown", (event) => {
  if (view.busy || event.button !== 0) {
    return;
  }
  const [x, y] = mousePosition(event);
  const hit = pointUnder(x, y);
  const draft = startDraft(view.slice);
  if (hit) {
    view.active = hit.name;
    view.dragging = hit;
  } else {
    draft[view.active] = draft[view.active] || [];
    draft[view.active].push(toVoxel(x, y));
    refreshCurve(view.slice, view.active);
  }
  draw();
});

canvas.addEventListener("mousemove", (event) => {
  if (!view.dragging) {
    return;
  }
  const [x, y] = mousePosition(event);
  const { name, index } = view.dragging;
  view.drafts[view.slice][name][index] = toVoxel(x, y);
  refreshCurve(view.slice, name);
  draw();
});

window.addEventListener("mouseup", () => {
  view.dragging = null;
});

canvas.addEventListener("contextmenu", (event) => {
  event.preventDefault();
  if (view.busy) {
    return;
  }
  const hit = pointUnder(...mousePosition(event));
  if (!hit) {
    return;
  }
  startDraft(view.slice)[hit.name].splice(hit.index, 1);
  refreshCurve(view.slice, hit.name);
  draw();
});

// ---- Actions -----------------------------------------------------------

function removeLastPoint() {
  const draft = startDraft(view.slice);
  (draft[view.active] || []).pop();
  refreshCurve(view.slice, view.active);
  draw();
}

function clearContour() {
  startDraft(view.slice)[view.active] = [];
  refreshCurve(view.slice, view.active);
  draw();
}

function copyFromNearestDrawn() {
  const drawn = Object.entries(view.server.slices)
    .filter(([k, record]) => record.status === "drawn" && Number(k) !== view.slice)
    .map(([k]) => Number(k))
    .sort((a, b) => Math.abs(a - view.slice) - Math.abs(b - view.slice));
  if (!drawn.length) {
    say("There is no other drawn slice to copy from.", true);
    return;
  }
  const source = serverSlice(drawn[0]);
  view.drafts[view.slice] = {};
  view.draftCurves[view.slice] = {};
  for (const [name, contour] of Object.entries(source.contours)) {
    view.drafts[view.slice][name] = contour.points.map((p) => [...p]);
    view.draftCurves[view.slice][name] = contour.curve;
  }
  say(`Copied from slice ${drawn[0]}. Adjust the points, then save.`);
  draw();
}

async function saveSlice(k) {
  const contours = {};
  for (const [name, points] of Object.entries(view.drafts[k] || {})) {
    if (points.length) {
      contours[name] = points;
    }
  }
  const wasProposal = view.server.has_proposals;
  takeServerLeavingSettings(
    await api(`/api/scans/${view.scanId}/slices/${k}`, {
      method: "PUT",
      body: JSON.stringify({ contours }),
    })
  );
  dropDraft(k);
  say(
    wasProposal
      ? `Slice ${k} saved. The slices beside it were proposed again.`
      : `Slice ${k} saved.`
  );
}

// A reply to a saved slice must not undo choices that are waiting for the next proposal.
function takeServerLeavingSettings(state) {
  const settings = view.settings;
  view.server = state;
  view.settings = settings;
}

async function propose() {
  await withBusy("Proposing the contours. This takes a few seconds…", async () => {
    if (hasDraft(view.slice)) {
      await saveSlice(view.slice);
    }
    if (settingsChanged()) {
      await api(`/api/scans/${view.scanId}/settings`, {
        method: "PUT",
        body: JSON.stringify({
          lesion_slices: [...view.settings.lesion],
          slice_range: view.settings.range,
          method: view.settings.method,
        }),
      });
    }
    takeServerState(await api(`/api/scans/${view.scanId}/propose`, { method: "POST" }));
    const records = Object.values(view.server.slices);
    const count = (status) => records.filter((r) => r.status === status).length;
    say(
      `Done: ${count("drawn")} drawn, ${count("proposed")} proposed, ` +
        `${count("to_check")} to check. Look through the slices and correct where needed.`
    );
  });
}

function setRange() {
  const last = view.server.shape[2] - 1;
  const clamp = (value) => Math.min(Math.max(Number(value) || 0, 0), last);
  const first = clamp(el("range-first").value);
  view.settings.range = [first, Math.max(first, clamp(el("range-last").value))];
  draw();
}

// ---- Wiring ------------------------------------------------------------

function buildContourButtons() {
  for (const contour of CONTOURS) {
    const button = document.createElement("button");
    button.dataset.name = contour.name;
    button.className = contour.boundary;
    button.innerHTML = `${contour.label}<br><small class="muted"></small>`;
    button.addEventListener("click", () => {
      view.active = contour.name;
      draw();
    });
    el("contour-buttons").append(button);
  }
}

function wire() {
  el("scan").addEventListener("change", (event) => openScan(event.target.value));
  el("slice").addEventListener("input", (event) => goToSlice(Number(event.target.value)));
  el("previous").addEventListener("click", () => goToSlice(view.slice - 1));
  el("next").addEventListener("click", () => goToSlice(view.slice + 1));
  el("zoom-in").addEventListener("click", () => {
    view.zoom = Math.min(8, view.zoom + 0.5);
    draw();
  });
  el("zoom-out").addEventListener("click", () => {
    view.zoom = Math.max(1, view.zoom - 0.5);
    draw();
  });
  el("undo").addEventListener("click", removeLastPoint);
  el("clear-contour").addEventListener("click", clearContour);
  el("copy-nearest").addEventListener("click", copyFromNearestDrawn);
  el("discard").addEventListener("click", () => {
    dropDraft(view.slice);
    say("Changes discarded.");
    draw();
  });
  el("save").addEventListener("click", () =>
    withBusy("Saving…", () => saveSlice(view.slice))
  );
  el("remove-slice").addEventListener("click", () => {
    const warning = view.server.has_proposals
      ? "Remove this drawn slice? The proposals will be cleared, because they relied on it."
      : "Remove this drawn slice?";
    if (!window.confirm(warning)) {
      return;
    }
    withBusy("Removing…", async () => {
      takeServerLeavingSettings(
        await api(`/api/scans/${view.scanId}/slices/${view.slice}`, { method: "DELETE" })
      );
      dropDraft(view.slice);
      say(`Slice ${view.slice} removed.`);
    });
  });
  el("range-first").addEventListener("change", setRange);
  el("range-last").addEventListener("change", setRange);
  el("lesion").addEventListener("change", (event) => {
    if (event.target.checked) {
      view.settings.lesion.add(view.slice);
    } else {
      view.settings.lesion.delete(view.slice);
    }
    draw();
  });
  el("method").addEventListener("change", (event) => {
    view.settings.method = event.target.value;
    draw();
  });
  el("propose").addEventListener("click", propose);
  el("reset").addEventListener("click", () => {
    if (!window.confirm("Forget everything drawn and proposed on this scan?")) {
      return;
    }
    withBusy("Starting again…", async () => {
      takeServerState(await api(`/api/scans/${view.scanId}/reset`, { method: "POST" }));
      view.drafts = {};
      view.draftCurves = {};
      say("The scan is empty again.");
    });
  });
  el("logout").addEventListener("click", async () => {
    await api("/logout", { method: "POST" });
    window.location.href = "/login";
  });
  window.addEventListener("keydown", (event) => {
    if (["INPUT", "SELECT"].includes(event.target.tagName) && event.target.type !== "range") {
      return;
    }
    if (event.key === "ArrowLeft") {
      goToSlice(view.slice - 1);
    } else if (event.key === "ArrowRight") {
      goToSlice(view.slice + 1);
    } else if (["1", "2", "3", "4"].includes(event.key)) {
      view.active = CONTOURS[Number(event.key) - 1].name;
      draw();
    } else {
      return;
    }
    event.preventDefault();
  });
  window.addEventListener("beforeunload", (event) => {
    if (Object.keys(view.drafts).length) {
      event.preventDefault();
    }
  });
}

async function start() {
  buildContourButtons();
  wire();
  try {
    const session = await api("/api/session");
    el("logout").hidden = !session.login_required;
    const scans = await api("/api/scans");
    for (const scan of scans) {
      el("scan").append(new Option(scan.name, scan.id));
    }
    const state = await api(`/api/scans/${scans[0].id}`);
    for (const method of state.methods) {
      el("method").append(new Option(METHOD_TEXT[method] || method, method));
    }
    await openScan(scans[0].id);
  } catch (error) {
    say(error.message, true);
  }
}

start();
