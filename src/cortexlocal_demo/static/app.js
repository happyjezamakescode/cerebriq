"use strict";

// The four contours of a slice, in the order of their buttons and of drawing.
// The buttons sit in two columns, so the outer pair fills the top row and the
// inner pair the row below, as the boundaries lie in the picture.
const CONTOURS = [
  { name: "image_left/outer", label: "Left, outer", boundary: "outer", side: "left" },
  { name: "image_right/outer", label: "Right, outer", boundary: "outer", side: "right" },
  { name: "image_left/inner", label: "Left, inner", boundary: "inner", side: "left" },
  { name: "image_right/inner", label: "Right, inner", boundary: "inner", side: "right" },
];
const BOUNDARY_TEXT = {
  outer: "the outer boundary, at the surface of the brain",
  inner: "the inner boundary, on the deep side of the cortex",
};
const COLORS = { outer: "#ffb000", inner: "#40b0ff" };
const STATUS_TEXT = {
  drawn: "Drawn by a person.",
  proposed: "Proposed by the module. No rule asks for a check.",
  to_check: "Proposed by the module. Please check it.",
  verified: "Proposed by the module. A person looked at it and accepted it.",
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
// The share of the window height the picture may take when a scan is opened.
const MAX_PICTURE_HEIGHT_FRACTION = 0.7;
const MAX_ZOOM = 8;
const POINT_RADIUS = 4;
const GRAB_RADIUS = 9;
const CURVE_DELAY_MS = 120;
const CHECK_DELAY_MS = 250;
const LINE_COLOR = "#e0e0e0";
const HANDLE_SIZE = 9;
const HANDLE_GRAB_RADIUS = 14;
// The handle that turns the lines sits this far above their crossing, in canvas pixels.
const TURN_HANDLE_DISTANCE = 90;
const MAX_LINE_ANGLE = 45;

const el = (id) => document.getElementById(id);

// Slices are shown counted from 1, as CortexLocal counts them. Inside the page
// and on the server they are indices from 0.
const shownNumber = (k) => k + 1;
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
  // What the server said is wrong with the edits, by slice and contour name.
  draftProblems: {},
  // Choices made on the page that the server has not been told yet.
  settings: null,
  images: {},
  // The last picture that was shown, kept on screen while the next one arrives.
  lastImage: null,
  dragging: null,
  // The point last drawn or grabbed, as { slice, name, index }. A new point goes next to it.
  touched: null,
  // The midline and the lower margin: one pair for the scan, and slices that have their own.
  lines: null,
  showLines: true,
  // The scans on offer, with the animal and the session read from each name.
  scans: [],
  // The folder scan files are read from, when the page runs on this computer.
  scansFolder: null,
  draggingLine: null,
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
    // A request the server could not read comes back as a list, which is no message for a person.
    const detail = typeof body.detail === "string" ? body.detail : null;
    throw new Error(detail || "The server could not do that. Reload the page and try again.");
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
    const scan = view.scans.find((s) => s.id === scanId);
    el("scan-title").textContent = scan.label || scan.name;
    view.drafts = {};
    view.draftCurves = {};
    view.draftProblems = {};
    view.images = {};
    view.lastImage = null;
    view.touched = null;
    takeServerState(await api(`/api/scans/${scanId}`));
    view.lines = await api(`/api/scans/${scanId}/lines`);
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
  view.draftProblems[k] = { ...((record && record.problems) || {}) };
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
  delete view.draftProblems[k];
}

// What is wrong with the contours shown on a slice, by contour name.
function shownProblems(k) {
  if (hasDraft(k)) {
    return view.draftProblems[k] || {};
  }
  const record = serverSlice(k);
  return record ? record.problems || {} : {};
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
  refreshProblems(k);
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

const checkTimers = {};

// Ask the server whether the edits of a slice are contours the module can use.
function refreshProblems(k) {
  clearTimeout(checkTimers[k]);
  const contours = {};
  for (const [name, points] of Object.entries(view.drafts[k] || {})) {
    if (points.length >= 2) {
      contours[name] = points;
    }
  }
  const sent = JSON.stringify({ contours });
  checkTimers[k] = setTimeout(async () => {
    try {
      const reply = await api(`/api/scans/${view.scanId}/check`, {
        method: "POST",
        body: sent,
      });
      if (hasDraft(k)) {
        view.draftProblems[k] = reply.problems;
        draw();
      }
    } catch (error) {
      say(error.message, true);
    }
  }, CHECK_DELAY_MS);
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

// The picture starts as large as fits beside the controls, in width and in height.
function fitZoom() {
  const [nx, ny] = view.server.shape;
  const size = view.server.voxel_size_mm;
  const width = el("canvas-box").clientWidth || 800;
  const height = window.innerHeight * MAX_PICTURE_HEIGHT_FRACTION;
  const fit = Math.min(width / nx, height / (ny * (size[1] / size[0])));
  view.zoom = Math.min(MAX_ZOOM, Math.max(1, Math.floor(fit * 2) / 2));
}

function sliceImage(k) {
  if (!view.images[k]) {
    const image = new Image();
    image.onload = draw;
    image.onerror = () => {
      image.failed = true;
      draw();
    };
    image.src = `/api/scans/${view.scanId}/slices/${k}.png`;
    view.images[k] = image;
  }
  return view.images[k];
}

function imageReady(image) {
  return image.complete && image.naturalWidth > 0;
}

// Fetch the slices beside this one ahead of time, so that moving on is not a wait.
function preloadNeighbours(k) {
  for (const other of [k - 1, k + 1]) {
    if (other >= 0 && other < view.server.shape[2]) {
      sliceImage(other);
    }
  }
}

// The picture of a slice, or a notice over the previous picture while it is on its way.
function drawPicture(k) {
  const image = sliceImage(k);
  if (imageReady(image)) {
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    view.lastImage = image;
    preloadNeighbours(k);
    return true;
  }
  if (view.lastImage) {
    context.globalAlpha = 0.25;
    context.drawImage(view.lastImage, 0, 0, canvas.width, canvas.height);
    context.globalAlpha = 1;
  }
  const notice = image.failed
    ? `The picture of slice ${shownNumber(k)} did not arrive. Click here to try again.`
    : `Loading the picture of slice ${shownNumber(k)}…`;
  context.font = "600 16px system-ui, sans-serif";
  context.textAlign = "center";
  context.fillStyle = image.failed ? "#ff8a80" : "#ffffff";
  context.fillText(notice, canvas.width / 2, canvas.height / 2);
  return false;
}

function lineStyle(status, isDraft) {
  if (isDraft || status === "drawn") {
    return { width: 2.5, dash: [] };
  }
  if (status === "to_check") {
    return { width: 2, dash: [7, 5] };
  }
  if (status === "verified") {
    return { width: 2, dash: [] };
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
  if (!drawPicture(view.slice)) {
    // Contours over the wrong picture would mislead, so they wait for the right one.
    refreshControls();
    return;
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
    const touched = isActive ? touchedIndex(contour.name) : null;
    shown.points.map(toCanvas).forEach(([x, y], i) => {
      context.beginPath();
      context.arc(x, y, POINT_RADIUS + (isActive ? 1 : 0), 0, 2 * Math.PI);
      context.fillStyle = i === 0 ? "#ffffff" : COLORS[contour.boundary];
      context.fill();
      context.lineWidth = 1;
      context.strokeStyle = "#000000";
      context.stroke();
      if (i === touched) {
        context.beginPath();
        context.arc(x, y, POINT_RADIUS + 5, 0, 2 * Math.PI);
        context.lineWidth = 1.5;
        context.strokeStyle = "#ffffff";
        context.stroke();
      }
    });
  }
  drawLines();
  refreshControls();
}

// ---- The midline and the lower margin ----------------------------------

function ownLines(k) {
  return view.lines.slices[String(k)] || null;
}

function shownLines(k) {
  return ownLines(k) || view.lines.scan;
}

// The crossing of the lines on the canvas, and the directions of the two lines there.
function lineGeometry() {
  const lines = shownLines(view.slice);
  const angle = ((lines.angle_degrees || 0) * Math.PI) / 180;
  return {
    crossing: toCanvas([lines.vertical_x, lines.horizontal_y]),
    up: [Math.sin(angle), -Math.cos(angle)],
    across: [Math.cos(angle), Math.sin(angle)],
  };
}

// Where the two handles sit on the canvas: a square on the crossing moves the
// lines, and a round one up the midline turns them.
function lineHandles() {
  const { crossing, up } = lineGeometry();
  return {
    move: crossing,
    turn: [crossing[0] + TURN_HANDLE_DISTANCE * up[0], crossing[1] + TURN_HANDLE_DISTANCE * up[1]],
  };
}

function drawLines() {
  if (!view.showLines || !view.lines) {
    return;
  }
  const handles = lineHandles();
  const { crossing, up, across } = lineGeometry();
  // Longer than any line across the canvas, which cuts off what lies outside it.
  const reach = canvas.width + canvas.height;
  context.strokeStyle = LINE_COLOR;
  context.lineWidth = 1;
  context.setLineDash(ownLines(view.slice) ? [2, 3] : [8, 5]);
  context.beginPath();
  for (const [dx, dy] of [up, across]) {
    context.moveTo(crossing[0] - reach * dx, crossing[1] - reach * dy);
    context.lineTo(crossing[0] + reach * dx, crossing[1] + reach * dy);
  }
  context.stroke();
  context.setLineDash([]);
  context.fillStyle = LINE_COLOR;
  context.strokeStyle = "#000000";
  const [mx, my] = handles.move;
  context.fillRect(mx - HANDLE_SIZE / 2, my - HANDLE_SIZE / 2, HANDLE_SIZE, HANDLE_SIZE);
  context.strokeRect(mx - HANDLE_SIZE / 2, my - HANDLE_SIZE / 2, HANDLE_SIZE, HANDLE_SIZE);
  context.beginPath();
  context.arc(handles.turn[0], handles.turn[1], HANDLE_SIZE / 2 + 1, 0, 2 * Math.PI);
  context.fill();
  context.stroke();
}

function handleUnder(x, y) {
  if (!view.showLines || !view.lines) {
    return null;
  }
  for (const [kind, [hx, hy]] of Object.entries(lineHandles())) {
    if (Math.hypot(hx - x, hy - y) <= HANDLE_GRAB_RADIUS) {
      return kind;
    }
  }
  return null;
}

// A line moved on a slice of its own, or with the box ticked, moves on that slice only.
function movesThisSliceOnly() {
  return el("lines-this-slice").checked || Boolean(ownLines(view.slice));
}

function moveLine(kind, x, y) {
  const [vx, vy] = toVoxel(x, y);
  const [nx, ny] = view.server.shape;
  const lines = { ...shownLines(view.slice) };
  if (kind === "move") {
    lines.vertical_x = Math.min(Math.max(vx, 0), nx - 1);
    lines.horizontal_y = Math.min(Math.max(vy, 0), ny - 1);
  } else {
    const [cx, cy] = lineGeometry().crossing;
    const angle = (Math.atan2(x - cx, cy - y) * 180) / Math.PI;
    lines.angle_degrees =
      Math.round(Math.min(Math.max(angle, -MAX_LINE_ANGLE), MAX_LINE_ANGLE) * 10) / 10;
  }
  if (movesThisSliceOnly()) {
    view.lines.slices[String(view.slice)] = lines;
  } else {
    view.lines.scan = lines;
  }
}

async function sendLines() {
  const k = view.slice;
  const own = ownLines(k);
  try {
    view.lines = await api(`/api/scans/${view.scanId}/lines`, {
      method: "PUT",
      body: JSON.stringify({ ...(own || view.lines.scan), slice_index: own ? k : null }),
    });
  } catch (error) {
    say(error.message, true);
  }
  draw();
}

async function followScanLines() {
  await withBusy("", async () => {
    view.lines = await api(`/api/scans/${view.scanId}/lines/${view.slice}`, { method: "DELETE" });
  });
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
    chip.textContent = shownNumber(k);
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
  const parts = [`Slice ${shownNumber(k)}`];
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
    el("status").textContent = Object.keys(shownProblems(view.slice)).length
      ? "Unsaved changes. A contour needs redrawing before the slice can be saved."
      : "Unsaved changes. Save the slice to keep them.";
    return;
  }
  if (!record) {
    el("status").textContent = "Nothing on this slice yet.";
    return;
  }
  el("status").textContent = STATUS_TEXT[record.status];
  if (record.status === "verified") {
    return;
  }
  for (const [name, problem] of Object.entries(record.problems || {})) {
    const item = document.createElement("li");
    item.textContent = `${CONTOURS.find((c) => c.name === name).label}: ${problem}`;
    reasons.append(item);
  }
  for (const reason of record.check_reasons) {
    const item = document.createElement("li");
    item.textContent = REASON_TEXT[reason] || reason;
    reasons.append(item);
  }
}

// How much of the range to fill a person has drawn or looked at.
function refreshProgress() {
  const [first, last] = view.settings.range;
  let seen = 0;
  for (let k = first; k <= last; k += 1) {
    const record = serverSlice(k);
    if (record && (record.status === "drawn" || record.status === "verified")) {
      seen += 1;
    }
  }
  el("progress").textContent =
    `${seen} of the ${last - first + 1} slices from ${shownNumber(first)} to ${shownNumber(last)} are drawn or verified.`;
}

function refreshGuide() {
  const index = CONTOURS.findIndex((c) => c.name === view.active);
  const contour = CONTOURS[index];
  const points = (shownContours(view.slice)[contour.name] || { points: [] }).points;
  const problem = shownProblems(view.slice)[contour.name];
  el("guide-step").textContent = `Contour ${index + 1} of 4: ${contour.label}`;
  el("guide-text").textContent = points.length
    ? `Carry on outwards to the ${contour.side} and stop where the ${contour.side} cortex ends. ` +
      "The white point is the start."
    : `Click first at the midline, on ${BOUNDARY_TEXT[contour.boundary]}. ` +
      `Then click along it outwards to the ${contour.side}.`;
  el("guide-problem").textContent = problem || "";
  el("guide-problem").hidden = !problem;
  for (const path of el("sketch").querySelectorAll("[data-name]")) {
    path.classList.toggle("active", path.dataset.name === contour.name);
  }
  el("next-contour").disabled = view.busy || index === CONTOURS.length - 1 || points.length < 2;
}

function refreshLines() {
  const own = Boolean(view.lines && ownLines(view.slice));
  el("show-lines").checked = view.showLines;
  el("lines-this-slice").disabled = own;
  el("follow-scan-lines").disabled = view.busy || !own;
  el("lines-note").textContent = own
    ? "This slice has its own lines (dotted)."
    : "This slice uses the lines of the scan (dashed).";
  const angle = view.lines ? shownLines(view.slice).angle_degrees || 0 : 0;
  el("lines-angle").textContent = angle
    ? `Turned by ${Math.abs(angle)}° ${angle > 0 ? "clockwise" : "anticlockwise"}.`
    : "Not turned.";
  el("straighten-lines").disabled = view.busy || !angle;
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
  el("slice-label").textContent = `Slice ${shownNumber(k)} of ${view.server.shape[2]}`;
  el("zoom-label").textContent = `${view.zoom}×`;
  el("range-first").value = shownNumber(view.settings.range[0]);
  el("range-last").value = shownNumber(view.settings.range[1]);
  el("range-first").max = el("range-last").max = view.server.shape[2];
  el("lesion").checked = view.settings.lesion.has(k);
  el("method").value = view.settings.method;

  for (const button of el("contour-buttons").children) {
    const points = (shownContours(k)[button.dataset.name] || { points: [] }).points;
    const problem = shownProblems(k)[button.dataset.name];
    button.classList.toggle("active", button.dataset.name === view.active);
    button.classList.toggle("problem", Boolean(problem));
    button.querySelector("small").textContent = problem
      ? "needs redrawing"
      : points.length
        ? `${points.length} ${points.length === 1 ? "point" : "points"}`
        : "empty";
  }

  const hasPoints = Object.values(draft).some((points) => points.length);
  const hasProblems = Object.keys(shownProblems(k)).length > 0;
  el("save").disabled = view.busy || !hasDraft(k) || !hasPoints || hasProblems;
  el("save").textContent =
    record && record.status !== "drawn" ? "Save this correction" : "Save this slice";
  el("discard").disabled = view.busy || !hasDraft(k);
  el("undo").disabled = view.busy || !activePoints.length;
  el("clear-contour").disabled = view.busy || !activePoints.length;
  el("copy-nearest").disabled = view.busy || !drawnSlices.length;
  el("remove-slice").disabled = view.busy || !record || record.status !== "drawn";
  const isVerified = Boolean(record) && record.status === "verified";
  el("verify").disabled = view.busy || hasDraft(k) || !record || record.status === "drawn";
  el("verify").textContent = isVerified ? "Take back: not verified" : "Looks right: mark as verified";
  el("copy-boundary").disabled = view.busy || activePoints.length < 2;
  el("propose").disabled =
    view.busy || (!drawnSlices.length && !hasPoints) || (hasDraft(k) && hasProblems);
  el("propose").textContent =
    view.server.has_proposals && !settingsChanged() ? "Propose again" : "Propose contours";
  el("reset").disabled = view.busy;
  el("scan").disabled = view.busy;
  el("reload-scans").disabled = view.busy;

  refreshChips();
  refreshStatus();
  refreshProgress();
  refreshGuide();
  refreshLines();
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

// The index of the point a new one goes next to, if it lies on this contour of this slice.
function touchedIndex(name) {
  const touched = view.touched;
  const points = (shownContours(view.slice)[name] || { points: [] }).points;
  if (!touched || touched.slice !== view.slice || touched.name !== name) {
    return null;
  }
  return touched.index < points.length ? touched.index : null;
}

// How far a click is from the stretch between two points, and where along it the nearest spot lies.
function toSegment(click, a, b) {
  const [ax, ay] = toCanvas(a);
  const [bx, by] = toCanvas(b);
  const lengthSquared = (bx - ax) ** 2 + (by - ay) ** 2 || 1;
  const along = ((click[0] - ax) * (bx - ax) + (click[1] - ay) * (by - ay)) / lengthSquared;
  const t = Math.min(Math.max(along, 0), 1);
  return { t, distance: Math.hypot(click[0] - ax - t * (bx - ax), click[1] - ay - t * (by - ay)) };
}

// Where a clicked point goes in a contour. Beside the point last touched, it
// goes on the side the click is nearer to. With no such point it goes into the
// nearest stretch of the line. A click past an end makes the line longer there.
function insertIndex(points, click, touched) {
  if (points.length < 2) {
    return points.length;
  }
  const first = touched === null ? 0 : Math.max(touched - 1, 0);
  const last = touched === null ? points.length - 2 : Math.min(touched, points.length - 2);
  let best = null;
  for (let i = first; i <= last; i += 1) {
    const found = toSegment(click, points[i], points[i + 1]);
    if (!best || found.distance < best.distance) {
      best = { ...found, i };
    }
  }
  if (best.i === 0 && best.t === 0) {
    return 0;
  }
  if (best.i === points.length - 2 && best.t === 1) {
    return points.length;
  }
  return best.i + 1;
}

canvas.addEventListener("mousedown", (event) => {
  if (view.busy || event.button !== 0) {
    return;
  }
  const image = sliceImage(view.slice);
  if (!imageReady(image)) {
    // Nothing is drawn on a picture that is not there. A failed one is fetched again.
    if (image.failed) {
      delete view.images[view.slice];
      draw();
    }
    return;
  }
  const [x, y] = mousePosition(event);
  const handle = handleUnder(x, y);
  if (handle) {
    view.draggingLine = handle;
    return;
  }
  const hit = pointUnder(x, y);
  const draft = startDraft(view.slice);
  if (hit) {
    view.active = hit.name;
    view.dragging = hit;
    view.touched = { slice: view.slice, ...hit };
  } else {
    const points = (draft[view.active] = draft[view.active] || []);
    const index = insertIndex(points, [x, y], touchedIndex(view.active));
    points.splice(index, 0, toVoxel(x, y));
    view.touched = { slice: view.slice, name: view.active, index };
    refreshCurve(view.slice, view.active);
  }
  draw();
});

canvas.addEventListener("mousemove", (event) => {
  const [x, y] = mousePosition(event);
  if (view.draggingLine) {
    moveLine(view.draggingLine, x, y);
    draw();
    return;
  }
  canvas.style.cursor = handleUnder(x, y) ? "move" : "";
  if (!view.dragging) {
    return;
  }
  const { name, index } = view.dragging;
  view.drafts[view.slice][name][index] = toVoxel(x, y);
  refreshCurve(view.slice, name);
  draw();
});

window.addEventListener("mouseup", () => {
  view.dragging = null;
  if (view.draggingLine) {
    view.draggingLine = null;
    sendLines();
  }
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
  view.touched = null;
  refreshCurve(view.slice, hit.name);
  draw();
});

// ---- Actions -----------------------------------------------------------

function removeLastPoint() {
  const draft = startDraft(view.slice);
  (draft[view.active] || []).pop();
  view.touched = null;
  refreshCurve(view.slice, view.active);
  draw();
}

function clearContour() {
  startDraft(view.slice)[view.active] = [];
  view.touched = null;
  refreshCurve(view.slice, view.active);
  draw();
}

// Where the cortex is lost the lab draws the inner and the outer line on top of each other.
function copyToOtherBoundary() {
  const from = CONTOURS.find((c) => c.name === view.active);
  const to = CONTOURS.find((c) => c.side === from.side && c.boundary !== from.boundary);
  const draft = startDraft(view.slice);
  draft[to.name] = (draft[from.name] || []).map((p) => [...p]);
  refreshCurve(view.slice, to.name);
  say(`${to.label} now lies on ${from.label}. Use this only where the cortex is lost.`);
  draw();
}

async function toggleVerified() {
  const k = view.slice;
  const isVerified = serverSlice(k).status === "verified";
  await withBusy("Saving…", async () => {
    takeServerLeavingSettings(
      await api(`/api/scans/${view.scanId}/slices/${k}/verified`, {
        method: isVerified ? "DELETE" : "POST",
      })
    );
    say(isVerified ? `Slice ${shownNumber(k)} is a proposal again.`
        : `Slice ${shownNumber(k)} marked as verified.`);
  });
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
  refreshProblems(view.slice);
  say(`Copied from slice ${shownNumber(drawn[0])}. Adjust the points, then save.`);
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
      ? `Slice ${shownNumber(k)} saved. The slices beside it were proposed again.`
      : `Slice ${shownNumber(k)} saved.`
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

// ---- CortexLocal project files -----------------------------------------

async function importProject(file) {
  const hasWork = Object.keys(view.server.slices).length || Object.keys(view.drafts).length;
  if (hasWork && !window.confirm("Replace everything on this scan with the project's contours?")) {
    return;
  }
  await withBusy("Reading the project…", async () => {
    let project;
    try {
      project = JSON.parse(await file.text());
    } catch {
      throw new Error("That file is not a project file. Pick the project.json from CortexLocal.");
    }
    const reply = await api(`/api/scans/${view.scanId}/cortexlocal`, {
      method: "POST",
      body: JSON.stringify(project),
    });
    takeServerState(reply);
    view.drafts = {};
    view.draftCurves = {};
    view.draftProblems = {};
    view.touched = null;
    const drawn = Object.keys(view.server.slices).map(Number);
    say(
      `Project read: ${drawn.length} drawn slices. Propose the other slices when ready.` +
        (reply.notice ? ` ${reply.notice}` : "")
    );
    if (drawn.length) {
      view.slice = drawn[0];
    }
  });
}

async function downloadProject() {
  await withBusy("Preparing the project file…", async () => {
    const project = await api(`/api/scans/${view.scanId}/cortexlocal`);
    const link = document.createElement("a");
    link.href = URL.createObjectURL(
      new Blob([JSON.stringify(project, null, 2)], { type: "application/json" })
    );
    link.download = `${project.project_name || "project"}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
    say(
      `Project "${project.project_name}" downloaded. It holds every drawn and proposed slice. ` +
        "Open the original scan in CortexLocal first, then this file."
    );
  });
}

function setRange() {
  const last = view.server.shape[2] - 1;
  // The boxes hold numbers counted from 1.
  const clamp = (value) => Math.min(Math.max((Number(value) || 1) - 1, 0), last);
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
  el("reload-scans").addEventListener("click", reloadScans);
  el("slice").addEventListener("input", (event) => goToSlice(Number(event.target.value)));
  el("previous").addEventListener("click", () => goToSlice(view.slice - 1));
  el("next").addEventListener("click", () => goToSlice(view.slice + 1));
  el("zoom-in").addEventListener("click", () => {
    view.zoom = Math.min(MAX_ZOOM, view.zoom + 0.5);
    draw();
  });
  el("zoom-out").addEventListener("click", () => {
    view.zoom = Math.max(1, view.zoom - 0.5);
    draw();
  });
  el("next-contour").addEventListener("click", () => {
    const index = CONTOURS.findIndex((c) => c.name === view.active);
    view.active = CONTOURS[Math.min(index + 1, CONTOURS.length - 1)].name;
    draw();
  });
  el("undo").addEventListener("click", removeLastPoint);
  el("clear-contour").addEventListener("click", clearContour);
  el("copy-nearest").addEventListener("click", copyFromNearestDrawn);
  el("copy-boundary").addEventListener("click", copyToOtherBoundary);
  el("verify").addEventListener("click", toggleVerified);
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
      say(`Slice ${shownNumber(view.slice)} removed.`);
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
      view.draftProblems = {};
      view.touched = null;
      say("The scan is empty again.");
    });
  });
  el("show-lines").addEventListener("change", (event) => {
    view.showLines = event.target.checked;
    draw();
  });
  el("follow-scan-lines").addEventListener("click", followScanLines);
  el("straighten-lines").addEventListener("click", () => {
    const lines = { ...shownLines(view.slice), angle_degrees: 0 };
    if (movesThisSliceOnly()) {
      view.lines.slices[String(view.slice)] = lines;
    } else {
      view.lines.scan = lines;
    }
    sendLines();
  });
  el("import-project").addEventListener("click", () => el("project-file").click());
  el("project-file").addEventListener("change", (event) => {
    const [file] = event.target.files;
    event.target.value = "";
    if (file) {
      importProject(file);
    }
  });
  el("download-project").addEventListener("click", downloadProject);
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

// The scans of one animal sit together in the list, under the name of the animal.
// Without any animal there is nothing to group, and the list is plain.
function fillScanList(scans) {
  el("scan").replaceChildren();
  const grouped = scans.some((scan) => scan.animal);
  const groups = new Map();
  for (const scan of scans) {
    const text = scan.session ? `${scan.session} (${scan.name})` : scan.name;
    if (!grouped) {
      el("scan").append(new Option(text, scan.id));
      continue;
    }
    const title = scan.animal ? `Animal ${scan.animal}` : "Other scans";
    if (!groups.has(title)) {
      groups.set(title, document.createElement("optgroup"));
      groups.get(title).label = title;
      el("scan").append(groups.get(title));
    }
    groups.get(title).append(new Option(text, scan.id));
  }
}

// Say where scan files go, when the page runs on this computer and has found none.
function refreshScansHint() {
  const hasFiles = view.scans.some((scan) => scan.is_file);
  const hint = el("scans-hint");
  hint.hidden = !view.scansFolder || hasFiles;
  hint.textContent =
    `No scan files found yet. Copy your .nii or .nii.gz files into ${view.scansFolder} ` +
    'and choose "Look for new scans". Until then only the practice phantom is offered.';
  el("reload-scans").hidden = !view.scansFolder;
  el("reload-scans").title = view.scansFolder ? `Scans are read from ${view.scansFolder}` : "";
}

async function reloadScans() {
  await withBusy("Looking for new scans…", async () => {
    const before = view.scans.length;
    view.scans = await api("/api/scans");
    fillScanList(view.scans);
    el("scan").value = view.scanId;
    refreshScansHint();
    const found = view.scans.length - before;
    say(found > 0 ? `${found} new ${found === 1 ? "scan" : "scans"} in the list.` : "No new scans.");
  });
}

async function start() {
  buildContourButtons();
  wire();
  try {
    const session = await api("/api/session");
    el("logout").hidden = !session.login_required;
    view.scansFolder = session.scans_folder;
    const scans = await api("/api/scans");
    view.scans = scans;
    fillScanList(scans);
    refreshScansHint();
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
