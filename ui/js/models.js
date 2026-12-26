import { openStoreModel, showShelf } from "./store.js";
import { $, api, el, showError, store, toast } from "./util.js";

const MEDIA_PRESETS = {
  image: [
    ["Z-Image Turbo", "Tongyi-MAI/Z-Image-Turbo"],
    ["Qwen Image", "Qwen/Qwen-Image"],
    ["Stable Diffusion XL", "stabilityai/stable-diffusion-xl-base-1.0"],
  ],
  video: [
    ["Wan 2.2 5B, continues clips", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"],
    ["LTX Video, continues clips", "Lightricks/LTX-Video"],
    ["Wan 2.1 1.3B, small", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"],
  ],
};

export let telemetry = null;
const listeners = [];
let lastModel;

export function onTelemetry(listener) {
  listeners.push(listener);
}

function stat(label, value, pct) {
  return el(
    "div",
    { class: "stat" },
    el("span", { class: "muted", textContent: label }),
    el("b", { textContent: value }),
    pct === undefined ? null : el("div", { class: "meter" }, el("div", { style: `width:${pct}%` })),
  );
}

function renderStats(t) {
  const system = t.system;
  const cards = [];
  for (const gpu of system.gpus) {
    cards.push(stat(gpu.name, `${(gpu.used_vram / 1024).toFixed(1)} / ${(gpu.total_vram / 1024).toFixed(1)} GB`, gpu.vram_pct));
  }
  cards.push(stat("RAM", `${system.ram_used_gb} / ${system.ram_total_gb} GB`, system.ram_pct));
  cards.push(stat("Disk free", `${system.disk.free_gb} GB`, system.disk.pct));
  cards.push(stat("Speed", `${t.tokens_per_sec} tok/s`));
  if (t.device) cards.push(stat("Runs on", t.device));
  if (t.context_length) cards.push(stat("Context size", t.context_length.toLocaleString()));
  $("stats").replaceChildren(...cards);
  renderGpuSetup(t);
  $("speedNote").textContent = t.speed_note;
  $("speedNote").classList.toggle("hidden", !t.speed_note);
}

function renderGpuSetup({ gpu_setup: setup, device }) {
  const done = setup.state === "done";
  const shown = setup.message && !(done && device);
  const progress = setup.state !== "building" ? "" : setup.progress ? ` ${setup.progress}%` : setup.minutes ? ` ${setup.minutes} min so far.` : "";
  const text = shown ? setup.message + progress : "";
  if ($("gpuSetup").textContent !== text) $("gpuSetup").textContent = text;
  $("gpuSetup").classList.toggle("hidden", !shown);
}

function speedRow(speed) {
  return listItem(
    displayName(speed.model),
    speed.precision ? el("span", { class: "badge", textContent: speed.precision }) : null,
    el("span", { class: "badge", textContent: speed.device || "?" }),
    el("span", { class: "muted", textContent: `first token ${speed.first_token_sec} s · ${speed.context_length.toLocaleString()} context` }),
    el("b", { textContent: `${speed.tokens_per_sec} tok/s` }),
  );
}

function renderSpeeds(speeds) {
  if (speeds.length) $("speedList").replaceChildren(...speeds.map(speedRow));
  else $("speedList").replaceChildren(el("p", { class: "muted", textContent: "Nothing measured yet. Chat with a model, or measure the loaded one." }));
}

async function measureSpeed() {
  const button = $("speedMeasure");
  button.disabled = true;
  button.textContent = "Measuring...";
  await api.post("/api/model/speeds/measure").then(renderSpeeds).catch(showError);
  button.textContent = "Measure the loaded model";
  button.disabled = false;
}

function refreshSpeeds() {
  api.get("/api/model/speeds").then(renderSpeeds).catch(() => {});
}

function renderLoadControl(t) {
  const copying = t.transfer?.status === "running";
  const downloading = !copying && t.load_state === "downloading";
  const waiting = !copying && t.load_state === "waiting";
  const paused = !copying && t.load_state === "paused";
  $("loadControl").classList.toggle("hidden", !downloading && !waiting && !paused && !copying);
  $("loadPause").classList.toggle("hidden", !downloading);
  $("loadResume").classList.toggle("hidden", !paused);
  renderTransfer(t.transfer);
  if (copying) {
    const speed = t.transfer.speed ? ` (${t.transfer.speed})` : "";
    $("loadControlText").textContent = `Copying ${t.transfer.label}: ${t.transfer.pct}%${speed}`;
  } else if (waiting) {
    $("loadControlText").textContent = `${displayName(t.loading_model)}: ${t.model_status}`;
  } else if (downloading || paused) {
    const note = t.loading_note ? ` ${t.loading_note}` : "";
    $("loadControlText").textContent = `${displayName(t.loading_model)}: ${t.model_status}.${note}`;
  }
}

let lastTransferStatus = null;

function renderTransfer(job) {
  if (job && job.status !== lastTransferStatus) {
    if (lastTransferStatus === "running" && job.status === "failed") toast(`Copy failed: ${job.error}`, "error");
    else if (lastTransferStatus === "running" && job.status === "done") {
      toast(`Copied ${job.label}`);
      refreshCached();
    }
    lastTransferStatus = job.status;
  }
}

function controlLoad(action) {
  return () => {
    const copying = telemetry?.transfer?.status === "running";
    const url = copying && action === "cancel" ? "/api/drive/transfer/cancel" : `/api/model/load/${action}`;
    return api.post(url).catch(showError);
  };
}

function renderStatus(t) {
  const loading = t.load_state !== "idle";
  const failed = t.model_status === "Error loading model";
  renderLoadControl(t);
  $("statusDot").className = `dot ${failed ? "bad" : loading ? "busy" : t.current_model ? "ok" : ""}`;
  const name = displayName(t.current_model);
  $("statusText").textContent = loading || failed || !name ? t.model_status : name;
  $("status").title = t.current_model
    ? `${t.current_model}${t.precision ? ` (${t.precision})` : ""}\n${t.supports_tools ? "Native tool calling" : "Tools use the prompt fallback"}`
    : t.model_status;

  $("loadBar").classList.toggle("hidden", !loading);
  $("loadBarFill").style.width = `${t.loading_progress}%`;
  $("loadError").classList.toggle("hidden", !t.error_message);
  $("loadError").textContent = t.error_message || "";

  for (const hint of document.querySelectorAll(".model-hint")) {
    hint.classList.toggle("error", failed);
    if (failed) hint.textContent = t.error_message;
    else if (loading) hint.textContent = t.model_status;
    else if (t.model_kind === hint.dataset.kind) hint.textContent = `Loaded: ${name}`;
    else if (name) hint.textContent = `Loaded now: ${name}. Loading here replaces it.`;
    else hint.textContent = "Nothing loaded yet.";
  }
}

async function poll() {
  try {
    telemetry = await api.get("/api/telemetry");
    renderStatus(telemetry);
    renderStats(telemetry);
    listeners.forEach((listener) => listener(telemetry));
    if (telemetry.current_model !== lastModel) {
      lastModel = telemetry.current_model;
      refreshCached();
    }
  } catch {
    $("statusDot").className = "dot bad";
    $("statusText").textContent = "Server unreachable";
  }
  setTimeout(poll, 2000);
}

export function displayName(modelId) {
  return (modelId || "").split("?")[0].split(/[\\/]/).pop();
}

export async function loadModel(modelId, type = "text", options = {}) {
  const token = store.get("hfToken", "");
  try {
    const body = { model_id: modelId, model_type: type, hf_token: token || null, ...options };
    const result = await api.post("/api/model/load", body);
    if (result.choose_file) {
      openStoreModel(result.choose_file);
      return;
    }
    toast(`Loading ${displayName(modelId)}`);
  } catch (err) {
    showError(err);
  }
}

function listItem(text, ...extras) {
  return el("div", { class: "list-item" }, el("span", { class: "name", textContent: text }), ...extras);
}

export async function driveLoad(model, kind = "text") {
  try {
    await api.post("/api/drive/transfer", { model_id: model.id, load: true, kind });
    toast(`Copying ${model.name || model.id} from Drive, then loading`);
  } catch (err) {
    showError(err);
  }
}

export async function deleteCached(model) {
  if (!confirm(`Delete ${model.name || model.id}?`)) return;
  await api.post("/api/models/cached/delete", { model_id: model.id, location: model.location }).catch(showError);
  refreshCached();
}

export async function refreshCached() {
  const models = await api.get("/api/models/cached").catch(() => []);
  const chat = models.filter((model) => model.kind !== "diffusion");
  const media = models.filter((model) => model.kind === "diffusion");
  fillCached($("cached"), chat, "text");
  for (const kind of Object.keys(MEDIA_PRESETS)) fillCached($(`cached-${kind}`), media, kind);
}

function fillCached(list, models, type) {
  list.replaceChildren();
  if (!models.length) list.append(el("p", { class: "muted" }, "Nothing downloaded yet. ", el("a", { href: "#store", textContent: "Browse the store" })));
  for (const model of models) {
    list.append(
      listItem(
        model.name || model.id,
        el("span", { class: "badge", textContent: model.location }),
        el("span", { class: "muted", textContent: `${model.size_gb} GB` }),
        el("button", {
          type: "button",
          textContent: "Load",
          onclick: () => (model.location === "drive" ? driveLoad(model, type) : loadModel(model.id, type)),
        }),
        el("button", { type: "button", class: "danger", textContent: "Delete", onclick: () => deleteCached(model) }),
      ),
    );
  }
}

function buildMediaLoader(card) {
  const kind = card.dataset.modelLoader;
  const input = el("input", { required: true, placeholder: MEDIA_PRESETS[kind][0][1] });
  const form = el(
    "form",
    {
      class: "row-form",
      onsubmit: (event) => {
        event.preventDefault();
        loadModel(input.value.trim(), kind);
      },
    },
    el("label", { class: "grow" }, "Hugging Face model or link", input),
    el("button", { class: "primary", textContent: "Load" }),
  );
  card.append(
    el("h2", { textContent: kind === "image" ? "Load an image model" : "Load a video model" }),
    el("p", { class: "muted model-hint", "data-kind": kind }),
    form,
    el(
      "label",
      { class: "save-target hidden" },
      "Save downloads to",
      el(
        "select",
        {},
        el("option", { value: "local", textContent: "This machine" }),
        el("option", { value: "drive", textContent: "Google Drive" }),
      ),
    ),
    el(
      "div",
      { class: "chips" },
      ...MEDIA_PRESETS[kind].map(([label, id]) =>
        el("button", { type: "button", textContent: label, onclick: () => (input.value = id) }),
      ),
      el("button", { type: "button", textContent: "More in the store", onclick: () => showShelf(kind) }),
    ),
    el("h3", { class: "section-gap", textContent: "Downloaded" }),
    el("div", { class: "list", id: `cached-${kind}` }),
  );
}

async function fillSavedSettings() {
  const id = $("loadId").value.trim();
  if (!id) return;
  const saved = await api.get(`/api/model/settings?model_id=${encodeURIComponent(id)}`).catch(() => ({}));
  $("loadCtx").value = saved.n_ctx || "";
  fillPlace(saved.gpu_share ?? "auto");
  $("loadPrecision").value = saved.precision ?? "auto";
  syncLoadForm();
}

function fillPlace(share) {
  const custom = ![0, 100, "auto"].includes(share);
  $("loadPlace").value = custom ? "custom" : String(share);
  if (custom) $("loadShare").value = share;
}

function chosenPlace() {
  const place = $("loadPlace").value;
  if (place === "auto") return place;
  return Number(place === "custom" ? $("loadShare").value : place);
}

function loadHint(gguf, hasGpu) {
  if (!gguf) return "16-bit takes about three times the memory of 4-bit. Which one is faster depends on the model and GPU, so measure both below.";
  if (!hasGpu) return "This machine has no GPU, so the model runs from RAM.";
  return {
    auto: "Puts as much of the model on the GPU as fits and runs the rest from RAM.",
    100: "Fastest, but loading fails when the model is larger than the GPU's memory.",
    custom: "More on the GPU is faster. Lower it if loading fails or a long chat runs out of memory.",
    0: "Leaves the GPU free. Answers are much slower.",
  }[$("loadPlace").value];
}

/** GGUF files come with their precision, Transformers models get one while loading. */
function syncLoadForm() {
  const id = $("loadId").value.trim().toLowerCase();
  const gguf = id.split("?")[0].endsWith(".gguf");
  $("loadPrecision").disabled = gguf;
  const hasGpu = !telemetry || telemetry.system.gpus.length > 0;
  $("loadPlace").disabled = !hasGpu || (Boolean(id) && !gguf);
  $("loadShareRow").classList.toggle("hidden", $("loadPlace").disabled || $("loadPlace").value !== "custom");
  $("loadShareText").textContent = `${$("loadShare").value}% on the GPU`;
  $("loadHint").textContent = loadHint(gguf, hasGpu);
}

export function initModels() {
  document.querySelectorAll("[data-model-loader]").forEach(buildMediaLoader);
  $("loadPause").addEventListener("click", controlLoad("pause"));
  $("loadResume").addEventListener("click", controlLoad("resume"));
  $("loadCancel").addEventListener("click", controlLoad("cancel"));
  $("loadId").addEventListener("change", fillSavedSettings);
  for (const id of ["loadId", "loadPlace", "loadShare"]) $(id).addEventListener("input", syncLoadForm);
  onTelemetry(syncLoadForm);
  syncLoadForm();
  $("loadForm").addEventListener("submit", (event) => {
    event.preventDefault();
    const options = {};
    options.n_ctx = Number($("loadCtx").value) || 0; // 0 goes back to automatic
    if (!$("loadPrecision").disabled) options.precision = $("loadPrecision").value;
    if (!$("loadPlace").disabled) options.gpu_share = chosenPlace();
    loadModel($("loadId").value.trim(), "text", options);
  });
  $("unload").addEventListener("click", () => api.post("/api/model/unload").catch(showError));
  $("speedMeasure").addEventListener("click", measureSpeed);
  window.addEventListener("hashchange", () => location.hash === "#models" && refreshSpeeds());
  refreshSpeeds();
  poll();
}
