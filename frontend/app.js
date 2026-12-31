"use strict";

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------
const API_BASE = "http://127.0.0.1:8000";

const CLASS_NAMES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"];
const TOP_K_OPTIONS = [5, 10, 20]; // the API accepts at most 20
const DEFAULT_TOP_K = 10;
const PREROLL_SEC = 2;        // start playback this many seconds before the match
const BBOX_WINDOW_SEC = 0.3;  // draw the box only within +/- this window around timestamp_sec

// All user-facing strings live here.
const STRINGS = {
  appTitle: "Multimodal Video Search",
  queryPlaceholder: "Describe an object, e.g. \"a person walking\"",
  searchButton: "Search",
  videoFilterLabel: "Video",
  allVideos: "All videos",
  classFilterLabel: "Object classes",
  topKLabel: "Results",
  loading: "Searching…",
  noResults: "No results found.",
  apiError: "Search failed. Please try again later.",
  emptyQuery: "Please enter a search query.",
  translatedQuery: "Translated query: ",
  similarity: "Similarity",
  at: "at",
  track: "track",
  jumpToMatchButton: "Jump to match",
  trackStartButton: "Track start",
  closePlayerButton: "Close",
  playerTitle: "Video",
  videoError: "This video cannot be played in the browser. It may use an unsupported codec (H.264 MP4 is recommended).",
  thumbnailAlt: "Matched object",
};

// ---------------------------------------------------------------------------
// DOM references and state
// ---------------------------------------------------------------------------
const el = {
  form: document.getElementById("search-form"),
  query: document.getElementById("query-input"),
  searchButton: document.getElementById("search-button"),
  videoSelect: document.getElementById("video-select"),
  topKSelect: document.getElementById("topk-select"),
  classBoxes: document.getElementById("class-checkboxes"),
  status: document.getElementById("search-status"),
  translated: document.getElementById("translated-query"),
  grid: document.getElementById("results-grid"),
  playerSection: document.getElementById("player-section"),
  playerTitle: document.getElementById("player-title"),
  playerInfo: document.getElementById("player-info"),
  playerStatus: document.getElementById("player-status"),
  video: document.getElementById("video-player"),
  canvas: document.getElementById("bbox-canvas"),
  jumpButton: document.getElementById("jump-match-button"),
  trackStartButton: document.getElementById("track-start-button"),
  closeButton: document.getElementById("close-player-button"),
};

let currentResult = null;   // result shown in the player
let selectedCard = null;
let pendingSeek = null;     // { time, play } applied once metadata is loaded
let rafId = null;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function apiUrl(path) {
  // API URLs are relative paths; only accept paths on the API origin.
  const url = new URL(path, API_BASE);
  if (url.origin !== new URL(API_BASE).origin) {
    throw new Error("Unexpected URL origin");
  }
  return url.href;
}

function formatTime(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds) || 0));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function setStatus(node, message, isError = false) {
  node.textContent = message || "";
  node.hidden = !message;
  node.classList.toggle("status-error", Boolean(isError));
}

function bboxArray(bbox) {
  if (Array.isArray(bbox) && bbox.length === 4) return bbox.map(Number);
  if (bbox && typeof bbox === "object" && ["x1", "y1", "x2", "y2"].every((k) => k in bbox)) {
    return [bbox.x1, bbox.y1, bbox.x2, bbox.y2].map(Number);
  }
  return null;
}

// ---------------------------------------------------------------------------
// Initial UI setup
// ---------------------------------------------------------------------------
function applyStrings() {
  document.title = STRINGS.appTitle;
  document.querySelectorAll("[data-text]").forEach((node) => {
    const key = node.getAttribute("data-text");
    if (key in STRINGS) node.textContent = STRINGS[key];
  });
  el.query.placeholder = STRINGS.queryPlaceholder;
}

function buildFilters() {
  const all = document.createElement("option");
  all.value = "";
  all.textContent = STRINGS.allVideos;
  el.videoSelect.appendChild(all);

  for (const k of TOP_K_OPTIONS) {
    const opt = document.createElement("option");
    opt.value = String(k);
    opt.textContent = String(k);
    if (k === DEFAULT_TOP_K) opt.selected = true;
    el.topKSelect.appendChild(opt);
  }

  for (const name of CLASS_NAMES) {
    const label = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.value = name;
    box.checked = true;
    label.appendChild(box);
    label.appendChild(document.createTextNode(name));
    el.classBoxes.appendChild(label);
  }
}

async function loadVideos() {
  try {
    const resp = await fetch(apiUrl("/api/videos"));
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const videos = await resp.json();
    for (const v of videos) {
      const opt = document.createElement("option");
      opt.value = v.video_id;
      opt.textContent = v.name && v.name !== v.video_id ? `${v.video_id} (${v.name})` : v.video_id;
      el.videoSelect.appendChild(opt);
    }
  } catch (err) {
    // The search still works without the video list ("All videos").
    console.warn("Could not load the video list", err);
  }
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------
function buildRequestBody(query) {
  const body = { query, top_k: Number(el.topKSelect.value) };
  if (el.videoSelect.value) body.video_ids = [el.videoSelect.value];
  const checked = [...el.classBoxes.querySelectorAll("input:checked")].map((b) => b.value);
  // Send a class filter only when it actually narrows the search.
  if (checked.length > 0 && checked.length < CLASS_NAMES.length) body.class_names = checked;
  return body;
}

async function runSearch(event) {
  event.preventDefault();
  const query = el.query.value.trim();
  if (!query) {
    setStatus(el.status, STRINGS.emptyQuery, true);
    return;
  }

  el.searchButton.disabled = true;
  el.grid.replaceChildren();
  setStatus(el.translated, "");
  setStatus(el.status, STRINGS.loading);

  try {
    const resp = await fetch(apiUrl("/api/search"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildRequestBody(query)),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();

    if (typeof data.translated_query === "string" && data.translated_query.trim()) {
      setStatus(el.translated, STRINGS.translatedQuery + data.translated_query);
    }

    const results = Array.isArray(data.results) ? data.results : [];
    if (results.length === 0) {
      setStatus(el.status, STRINGS.noResults);
      return;
    }
    setStatus(el.status, "");
    renderResults(results);
  } catch (err) {
    console.error("Search request failed", err);
    setStatus(el.status, STRINGS.apiError, true);
  } finally {
    el.searchButton.disabled = false;
  }
}

function renderResults(results) {
  const fragment = document.createDocumentFragment();
  for (const r of results) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "result-card";

    const img = document.createElement("img");
    img.className = "result-thumb";
    img.loading = "lazy";
    img.alt = `${STRINGS.thumbnailAlt}: ${r.class_name}`;
    try {
      img.src = apiUrl(r.thumbnail_url);
    } catch (err) {
      console.warn("Ignoring unexpected thumbnail URL", err);
    }

    const meta = document.createElement("div");
    meta.className = "result-meta";

    const cls = document.createElement("div");
    cls.className = "result-class";
    cls.textContent = r.class_name;

    const where = document.createElement("div");
    where.className = "result-sub";
    where.textContent = `${r.video_id} ${STRINGS.at} ${formatTime(r.timestamp_sec)}`;

    const score = document.createElement("div");
    score.className = "result-sub";
    score.textContent = `${STRINGS.similarity}: ${Number(r.similarity_score).toFixed(2)}`;

    meta.append(cls, where, score);
    card.append(img, meta);
    card.addEventListener("click", () => {
      if (selectedCard) selectedCard.classList.remove("selected");
      selectedCard = card;
      card.classList.add("selected");
      openPlayer(r);
    });
    fragment.appendChild(card);
  }
  el.grid.replaceChildren(fragment);
}

// ---------------------------------------------------------------------------
// Player and bounding-box overlay
// ---------------------------------------------------------------------------
function openPlayer(result) {
  currentResult = result;
  el.playerSection.hidden = false;
  setStatus(el.playerStatus, "");
  el.playerTitle.textContent = `${STRINGS.playerTitle}: ${result.video_id}`;
  el.playerInfo.textContent =
    `${result.class_name} (${STRINGS.track} ${result.tracker_id}) ${STRINGS.at} ${formatTime(result.timestamp_sec)}`;
  el.trackStartButton.disabled = result.track_start_sec == null;

  const target = { time: Math.max(0, result.timestamp_sec - PREROLL_SEC), play: true };
  const src = apiUrl(`/api/videos/${encodeURIComponent(result.video_id)}/stream`);
  if (el.video.dataset.videoId !== result.video_id) {
    el.video.dataset.videoId = result.video_id;
    pendingSeek = target;
    el.video.src = src;
    el.video.load();
  } else {
    seekTo(target.time, target.play);
  }
  el.playerSection.scrollIntoView({ behavior: "smooth", block: "start" });
  drawOverlay();
}

function seekTo(time, play) {
  if (el.video.readyState < HTMLMediaElement.HAVE_METADATA) {
    pendingSeek = { time, play };
    return;
  }
  el.video.currentTime = time;
  if (play) {
    el.video.play().catch(() => { /* autoplay blocked: the user can press play */ });
  } else {
    el.video.pause();
  }
  drawOverlay();
}

function closePlayer() {
  el.video.pause();
  el.video.removeAttribute("src");
  delete el.video.dataset.videoId;
  el.video.load();
  currentResult = null;
  pendingSeek = null;
  el.playerSection.hidden = true;
  if (selectedCard) selectedCard.classList.remove("selected");
  selectedCard = null;
  drawOverlay();
}

// Rectangle actually covered by the picture inside the <video> element (object-fit: contain).
function contentRect(video, srcW, srcH) {
  const boxW = video.clientWidth;
  const boxH = video.clientHeight;
  const scale = Math.min(boxW / srcW, boxH / srcH);
  const w = srcW * scale;
  const h = srcH * scale;
  return { x: (boxW - w) / 2, y: (boxH - h) / 2, w, h };
}

function drawOverlay() {
  const video = el.video;
  const canvas = el.canvas;
  const dpr = window.devicePixelRatio || 1;
  const cssW = video.clientWidth;
  const cssH = video.clientHeight;
  canvas.style.width = `${cssW}px`;
  canvas.style.height = `${cssH}px`;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const r = currentResult;
  if (!r || video.readyState < HTMLMediaElement.HAVE_METADATA) return;
  // The box belongs to the frame at timestamp_sec, not to the whole track.
  if (Math.abs(video.currentTime - r.timestamp_sec) > BBOX_WINDOW_SEC) return;

  const box = bboxArray(r.bbox_xyxy);
  const frameW = r.frame_w || video.videoWidth;
  const frameH = r.frame_h || video.videoHeight;
  if (!box || !frameW || !frameH) return;

  // Letterboxing follows the decoded picture; box coordinates are in frame_w x frame_h pixels.
  const rect = contentRect(video, video.videoWidth || frameW, video.videoHeight || frameH);
  const sx = rect.w / frameW;
  const sy = rect.h / frameH;
  const x = rect.x + box[0] * sx;
  const y = rect.y + box[1] * sy;
  const w = (box[2] - box[0]) * sx;
  const h = (box[3] - box[1]) * sy;

  ctx.lineWidth = 3;
  ctx.strokeStyle = "#22c55e";
  ctx.strokeRect(x, y, w, h);

  const label = `${r.class_name} #${r.tracker_id}`;
  ctx.font = "14px system-ui, sans-serif";
  const textW = ctx.measureText(label).width + 8;
  const textH = 20;
  const labelY = y - textH >= rect.y ? y - textH : y;
  ctx.fillStyle = "#22c55e";
  ctx.fillRect(x, labelY, textW, textH);
  ctx.fillStyle = "#000";
  ctx.textBaseline = "middle";
  ctx.fillText(label, x + 4, labelY + textH / 2);
}

function animationLoop() {
  drawOverlay();
  rafId = el.video.paused || el.video.ended ? null : requestAnimationFrame(animationLoop);
}

function startLoop() {
  if (rafId === null) rafId = requestAnimationFrame(animationLoop);
}

function wirePlayer() {
  const v = el.video;
  v.addEventListener("loadedmetadata", () => {
    if (pendingSeek) {
      const { time, play } = pendingSeek;
      pendingSeek = null;
      seekTo(time, play);
    }
    drawOverlay();
  });
  v.addEventListener("play", startLoop);
  for (const evt of ["pause", "seeked", "seeking", "timeupdate", "ended", "resize"]) {
    v.addEventListener(evt, drawOverlay);
  }
  v.addEventListener("error", () => {
    if (!v.getAttribute("src")) return; // cleared by closePlayer
    setStatus(el.playerStatus, STRINGS.videoError, true);
  });

  window.addEventListener("resize", drawOverlay);
  if ("ResizeObserver" in window) new ResizeObserver(drawOverlay).observe(v);

  el.jumpButton.addEventListener("click", () => {
    if (currentResult) seekTo(currentResult.timestamp_sec, false);
  });
  el.trackStartButton.addEventListener("click", () => {
    if (currentResult && currentResult.track_start_sec != null) {
      seekTo(currentResult.track_start_sec, !v.paused);
    }
  });
  el.closeButton.addEventListener("click", closePlayer);
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
applyStrings();
buildFilters();
wirePlayer();
el.form.addEventListener("submit", runSearch);
loadVideos();
