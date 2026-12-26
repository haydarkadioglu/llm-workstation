import { $, api, el, showError, toast } from "./util.js";

const POLL_MS = 1500;
const ACTIVE = ["queued", "running"];
const PAGES = { image: "image", video: "video", render: "video" };

/** Chosen clips, in the order they were ticked. */
let selected = [];
let polling = false;

function number(id) {
  return $(id).value === "" ? null : Number($(id).value);
}

function options(prefix) {
  const fields = {
    prompt: $(`${prefix}Prompt`).value.trim(),
    negative_prompt: $(`${prefix}Negative`).value,
    steps: number(`${prefix}Steps`),
    guidance_scale: number(`${prefix}Guidance`),
    width: number(`${prefix}Width`),
    height: number(`${prefix}Height`),
    seed: number(`${prefix}Seed`),
    fast: $(`${prefix}Fast`).checked,
  };
  return Object.fromEntries(Object.entries(fields).filter(([, value]) => value !== null));
}

async function upload(file) {
  const response = await fetch(`/v1/media?name=${encodeURIComponent(file.name)}`, { method: "POST", body: file });
  const body = await response.json();
  if (!response.ok) throw new Error(body.error?.message || response.statusText);
  return body;
}

async function start(kind, payload) {
  await api.post(`/v1/media/jobs/${kind}`, payload);
  poll();
}

function showSelection() {
  document.querySelectorAll("#videoGallery [data-id]").forEach((box) => {
    const place = selected.indexOf(box.dataset.id);
    box.checked = place >= 0;
    box.nextSibling.textContent = place >= 0 ? `${place + 1}` : "";
  });
  $("mergeRow").classList.toggle("hidden", !selected.length);
  $("mergeVideos").textContent = selected.length > 1 ? `Join ${selected.length} clips` : "Make video";
}

function selectBox(item) {
  const box = el("input", {
    type: "checkbox",
    title: "Choose for joining. Clips follow each other in the order you tick them.",
    "data-id": item.id,
    onchange: (event) => {
      selected = selected.filter((id) => id !== item.id);
      if (event.target.checked) selected.push(item.id);
      showSelection();
    },
  });
  box.setAttribute("aria-label", `Choose ${item.prompt}`);
  return el("label", { class: "pick" }, box, el("span"));
}

function continueFrom(item) {
  $("videoStart").value = item.id;
  $("videoStartName").textContent = `Goes on from: ${item.prompt || "a clip"}`;
  $("videoStartRow").classList.remove("hidden");
  location.hash = "video";
  $("videoPrompt").focus();
}

function clearStart() {
  $("videoStart").value = "";
  $("videoImage").value = "";
  $("videoStartRow").classList.add("hidden");
}

async function remove(item) {
  if (!confirm("Delete this file from the server?")) return;
  await api.del(`/v1/media/${item.id}`).catch(showError);
  selected = selected.filter((id) => id !== item.id);
  refreshGallery();
}

function card(item) {
  const video = item.kind === "video";
  const view = video
    ? el("video", { src: item.path, controls: true, loop: true, preload: "metadata" })
    : el("img", { src: item.path, alt: item.prompt, loading: "lazy" });
  const name = `${item.joined ? "Joined: " : ""}${item.prompt || "Untitled"}`;
  return el(
    "figure",
    {},
    view,
    el("figcaption", {}, video ? selectBox(item) : null, el("span", { class: "caption", textContent: name, title: name })),
    el(
      "div",
      { class: "figure-actions" },
      el("button", { type: "button", class: "link", textContent: video ? "Continue" : "Animate", onclick: () => continueFrom(item) }),
      el("a", { href: item.path, download: item.file, textContent: "Save" }),
      el("button", { type: "button", class: "link", textContent: "Delete", onclick: () => remove(item) }),
    ),
  );
}

async function refreshGallery() {
  const items = await api.get("/v1/media").catch(() => null);
  if (!items) return;
  for (const [kind, id] of [["image", "imageGallery"], ["video", "videoGallery"]]) {
    $(id).replaceChildren(...items.filter((item) => item.kind === kind).map(card));
  }
  showSelection();
}

function jobRow(job) {
  return el(
    "div",
    { class: "job" },
    el("div", { class: "job-line" },
      el("span", { class: "caption", textContent: job.prompt }),
      el("span", { class: "muted", textContent: job.status === "queued" ? "Waiting" : job.detail }),
      el("button", {
        type: "button",
        class: "link",
        textContent: "Stop",
        onclick: () => api.post(`/v1/media/jobs/${job.id}/cancel`).catch(showError),
      }),
    ),
    el("div", { class: "progress" }, el("div", { style: `width:${job.progress}%` })),
  );
}

const seen = new Map();

/** Follows every job, also those that a client on another computer started. */
async function poll() {
  if (polling) return;
  polling = true;
  let more = true;
  while (more) {
    const jobs = await api.get("/v1/media/jobs").catch(() => null);
    if (!jobs) break;
    const active = jobs.filter((job) => ACTIVE.includes(job.status)).reverse();
    for (const page of ["image", "video"]) {
      $(`${page}Jobs`).replaceChildren(...active.filter((job) => PAGES[job.type] === page).map(jobRow));
    }
    let changed = false;
    for (const job of jobs) {
      const before = seen.get(job.id);
      const now = `${job.status} ${job.media.length}`;
      if (before === now) continue;
      seen.set(job.id, now);
      changed = true;
      if (before && job.status === "failed") showError(new Error(job.error));
    }
    if (changed) refreshGallery();
    more = active.length > 0;
    if (more) await new Promise((resolve) => setTimeout(resolve, POLL_MS));
  }
  polling = false;
}

function submit(button, action) {
  return async (event) => {
    event.preventDefault();
    $(button).disabled = true;
    try {
      await action();
    } catch (err) {
      showError(err);
    }
    $(button).disabled = false;
  };
}

async function makeVideo() {
  const scenes = $("videoScenes").value.split("\n").map((line) => line.trim()).filter(Boolean);
  const payload = { ...options("video"), scenes };
  for (const [key, id] of [["frames", "videoFrames"], ["fps", "videoFps"]]) {
    if (number(id) !== null) payload[key] = number(id);
  }
  const [file] = $("videoImage").files;
  if (file) payload.start_from = (await upload(file)).id;
  else if ($("videoStart").value) payload.start_from = $("videoStart").value;
  await start("video", payload);
  clearStart();
}

async function joinClips() {
  const [music] = $("joinMusic").files;
  await start("render", {
    clips: selected.map((id) => ({ id })),
    crossfade: number("joinFade") || 0,
    music: music ? (await upload(music)).id : null,
  });
  selected = [];
  $("joinMusic").value = "";
  showSelection();
  toast("Joining the clips");
}

export function initMedia() {
  $("imageForm").addEventListener("submit", submit("imageGo", () => start("image", { ...options("image"), count: number("imageCount") || 1 })));
  $("videoForm").addEventListener("submit", submit("videoGo", makeVideo));
  $("mergeVideos").addEventListener("click", submit("mergeVideos", joinClips));
  $("videoStartClear").addEventListener("click", clearStart);
  window.addEventListener("hashchange", () => ["#image", "#video"].includes(location.hash) && (refreshGallery(), poll()));
  setInterval(() => ["#image", "#video"].includes(location.hash) && poll(), 5000);
  refreshGallery();
  poll();
}
