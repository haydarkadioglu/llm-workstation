import { $, api, el, formatSize, store as saved } from "./util.js";
import { renderForeignMarkdown } from "./markdown.js";
import { loadModel, onTelemetry } from "./models.js";
import { saveHfToken } from "./settings.js";

const CATEGORIES = [
  ["chat", "Chat", "Ready-made GGUF files for everyday chat. You pick how much quality to trade for size."],
  ["small", "Small and fast", "Up to 4 billion parameters. Quick, and light on memory."],
  ["coding", "Coding", "Trained on code. A good match for opencode and other coding agents."],
  ["transformers", "Original weights", "As published by their makers. You choose 4, 8 or 16-bit when loading."],
  ["vision", "Vision", "These can look at the images you attach in the chat."],
  ["image", "Images", "Turn a description into a picture, in the Image page."],
  ["video", "Videos", "Turn a description into a short clip, in the Video page."],
];
const TYPING_PAUSE = 350;
const MIN_LETTERS = 2;
const SUGGESTIONS = ["Qwen", "Gemma", "Llama", "Mistral", "DeepSeek"];
const NEW_TOKEN = "https://huggingface.co/settings/tokens/new?tokenType=read";
const GB = 1024 ** 3;
const OVERSIZED = /^(BF16|FP?16|F32|Q8_K.*)$/;
const ROUGH = /^I?Q[12]_/; // answers get noticeably worse

let category = "chat";
let models = [];
let typing = null;
let request = 0;
let memory = null;
let current = null;
let waiting = null; // the opened model, while it still needs permission
let downloaded = [];

/* What fits */

/** GGUF models can keep a part in RAM, the others need all of it on the GPU. */
function fit(bytes, gguf) {
  if (!memory || !bytes) return null;
  const needed = bytes * 1.15 + 0.7 * GB; // the model, its chat memory and some working room
  if (needed > memory.bytes) return gguf && memory.gpu && needed <= memory.bytes + memory.ram ? "split" : "big";
  return needed > memory.bytes * 0.85 ? "tight" : "fits";
}

const FIT_TEXT = { fits: ["ok", "Fits"], tight: ["warn", "Tight fit"], split: ["warn", "GPU + RAM, slow"], big: ["bad", "Too big"] };

function fitBadge(bytes, gguf = false) {
  const state = fit(bytes, gguf);
  if (!state) return null;
  const [style, text] = FIT_TEXT[state];
  return el("span", { class: `badge ${style}`, textContent: text, title: `This machine has ${formatSize(memory.bytes)} of ${memory.name}` });
}

function estimate(model) {
  return model.kind === "text" && model.parameters ? model.parameters * 0.6 : 0; // about 4-bit
}

function recommended(variants) {
  if (!memory) return null;
  const sensible = variants.filter((v) => !OVERSIZED.test(v.quant) && !ROUGH.test(v.quant) && fit(v.size) === "fits");
  if (sensible.length) return sensible[sensible.length - 1];
  return variants.find((v) => v.quant === "Q4_K_M" && fit(v.size, true) === "split") || null;
}

function isGguf() {
  return ["chat", "small", "coding"].includes(category);
}

/* Shelves */

function compact(number) {
  return Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(number);
}

function facts(model) {
  return [
    model.parameters ? `${compact(model.parameters)} parameters` : null,
    model.context_length ? `${compact(model.context_length)} context` : null,
    `${compact(model.downloads)} downloads`,
  ].filter(Boolean);
}

function isDownloaded(id) {
  return downloaded.some((name) => name === id || name.startsWith(`${id}/`));
}

function card(model) {
  return el(
    "button",
    { class: "store-card", type: "button", onclick: () => openStoreModel(model.id) },
    el("strong", { textContent: model.name.replace(/[-_]GGUF$/i, "") }),
    el("span", { class: "muted", textContent: model.author }),
    el("span", { class: "muted", textContent: facts(model).join(" · ") }),
    el(
      "span",
      { class: "badges" },
      isDownloaded(model.id) ? el("span", { class: "badge ok", textContent: "Downloaded" }) : null,
      fitBadge(estimate(model), isGguf()),
      model.gated ? el("span", { class: "badge warn", textContent: "Needs permission" }) : null,
      model.license ? el("span", { class: "badge", textContent: model.license }) : null,
    ),
  );
}

function renderModels() {
  const visible = models.filter((m) => !$("storeFits").checked || fit(estimate(m), isGguf()) !== "big");
  $("storeGrid").replaceChildren(...visible.map(card));
  const hidden = models.length - visible.length;
  const text = models.length ? `${visible.length} models.` : "Nothing found. Try a shorter name or another category.";
  $("storeStatus").textContent = hidden ? `${text} ${hidden} more are too big for this machine.` : text;
}

function searchFor(text) {
  $("storeSearch").value = text;
  search();
}

/** Asks Hugging Face each time and keeps nothing. */
async function search() {
  clearTimeout(typing);
  const ticket = ++request;
  const text = $("storeSearch").value.trim();
  models = [];
  $("storeHint").textContent = CATEGORIES.find(([id]) => id === category)[2];
  for (const button of $("storeCategories").children) {
    button.setAttribute("aria-pressed", String(button.dataset.category === category));
  }
  if (text.length < MIN_LETTERS) {
    $("storeStatus").textContent = "";
    $("storeGrid").replaceChildren(
      el(
        "div",
        { class: "store-start" },
        el("p", { textContent: "Type a model's name to search. Or start with one of these:" }),
        el("div", { class: "chips" }, ...SUGGESTIONS.map((name) => el("button", { type: "button", textContent: name, onclick: () => searchFor(name) }))),
      ),
    );
    return;
  }
  $("storeStatus").textContent = "Searching...";
  try {
    const query = new URLSearchParams({ category, search: text, sort: $("storeSort").value });
    const found = await api.get(`/api/store/models?${query}`);
    if (ticket !== request) return; // more was typed meanwhile
    models = found;
    renderModels();
  } catch (err) {
    if (ticket !== request) return;
    $("storeGrid").replaceChildren();
    $("storeStatus").textContent = err.message;
  }
}

async function enterStore() {
  if (location.hash !== "#store") return;
  search();
  $("storeSearch").focus();
  downloaded = (await api.get("/api/models/cached").catch(() => [])).map((m) => m.id);
  if (models.length) renderModels();
}

/** Opens the store on one shelf, from any page. */
export function showShelf(name) {
  category = name;
  if (location.hash === "#store") search();
  else location.hash = "store";
}

/* One model */

function get(id, kind, options = {}) {
  $("storeDialog").close();
  loadModel(id, kind, options);
}

function versionRow(model, variant, best) {
  const label = variant.quant || variant.file.split("/").pop();
  return el(
    "div",
    { class: "list-item" },
    el(
      "span",
      { class: "name", title: variant.file },
      el("b", { textContent: label }),
      variant === best ? el("span", { class: "badge ok best", textContent: "Recommended" }) : null,
    ),
    fitBadge(variant.size, true),
    el("span", { class: "muted", textContent: formatSize(variant.size) }),
    el("button", {
      type: "button",
      class: variant === best ? "primary" : "",
      textContent: downloaded.includes(`${model.id}/${variant.file}`) ? "Load" : "Get",
      ariaLabel: `Get ${label}`,
      onclick: () => get(`${model.id}/${variant.file}`, "text"),
    }),
  );
}

function ggufChoices(model) {
  const best = recommended(model.variants);
  const ordered = best ? [best, ...model.variants.filter((v) => v !== best)] : model.variants;
  return [
    el("p", { class: "muted", textContent: "The same model in different sizes. Larger files answer better, smaller ones need less memory and are usually faster." }),
    el("div", { class: "list" }, ...ordered.map((variant) => versionRow(model, variant, best))),
  ];
}

function precisionChoices(model) {
  const full = model.parameters ? model.parameters * 2 : model.size;
  const rows = [
    ["16", "16-bit", "Best quality", full],
    ["8", "8-bit", "In between", full * 0.53],
    ["4", "4-bit", "Least memory", full * 0.3],
    ["auto", "Auto", "16-bit when it fits easily, 4-bit otherwise", 0],
  ];
  const needsGpu = (value) => Boolean(memory) && !memory.gpu && (value === "4" || value === "8");
  const last = saved.get("precision", "auto");
  const kept = needsGpu(last) ? "auto" : last;
  const options = rows.map(([value, label, hint, size]) =>
    el(
      "label",
      { class: "choice" },
      el("input", { type: "radio", name: "storePrecision", value, checked: value === kept, disabled: needsGpu(value) }),
      el("span", { class: "name" }, el("b", { textContent: label }), ` ${needsGpu(value) ? "Needs a GPU" : hint}`),
      needsGpu(value) ? null : fitBadge(size),
      el("span", { class: "muted", textContent: size ? `about ${formatSize(size)} of memory` : "" }),
    ),
  );
  const chosen = () => $("storeDialog").querySelector("[name=storePrecision]:checked")?.value || "auto";
  return [
    el("p", { class: "muted", textContent: `The download is ${formatSize(model.size)} either way. The precision decides how much memory it takes once loaded.` }),
    ...(model.quantized ? [el("p", { class: "notice", textContent: "Its makers already compressed this model, so it loads as published." })] : options),
    el("button", {
      type: "button",
      class: "primary section-gap",
      textContent: isDownloaded(model.id) ? "Load" : `Get, ${formatSize(model.size)}`,
      onclick: () => {
        const precision = chosen();
        if (!model.quantized) saved.set("precision", precision);
        get(model.id, "text", model.quantized ? {} : { precision });
      },
    }),
  ];
}

function mediaChoices(model, kind) {
  return [
    el("p", { class: "muted", textContent: `All files together are ${formatSize(model.size)}. Repos with several formats download less than that.` }),
    el("button", { type: "button", class: "primary", textContent: isDownloaded(model.id) ? "Load" : "Get", onclick: () => get(model.id, kind) }),
  ];
}

function choices(model) {
  if (model.format === "gguf") return ggufChoices(model);
  if (model.format === "diffusers") return mediaChoices(model, category === "video" ? "video" : "image");
  return precisionChoices(model);
}

function outside(text, href) {
  return el("a", { textContent: text, href, target: "_blank", rel: "noopener noreferrer" });
}

function tokenForm(model) {
  const input = el("input", { type: "password", placeholder: "hf_...", autocomplete: "off", required: true, ariaLabel: "Hugging Face token" });
  const problem = el("p", { class: "error", role: "alert" });
  const button = el("button", { class: "primary", textContent: "Save" });
  const save = async (event) => {
    event.preventDefault();
    button.disabled = true;
    problem.textContent = "";
    try {
      await saveHfToken(input.value);
      if (current === model.id) await checkAccess(model);
    } catch (err) {
      problem.textContent = err.message;
    }
    button.disabled = false;
  };
  return el("div", {}, el("form", { class: "token-form", onsubmit: save }, input, button), problem);
}

function accessSteps(model, token) {
  const account = token.account ? ` as ${token.account}` : "";
  return el(
    "div",
    { class: "notice access" },
    el("strong", { textContent: "This model needs permission from its makers" }),
    el(
      "ol",
      {},
      token.source
        ? el("li", { textContent: `Your Hugging Face token is saved${account}.` })
        : el("li", {}, outside("Create a read token", NEW_TOKEN), " on Hugging Face and paste it here. It is needed once for all models.", tokenForm(model)),
      el(
        "li",
        {},
        outside("Open the model's page", `https://huggingface.co/${model.id}`),
        ` and accept the terms there, with the same account.${model.manual_approval ? " Its makers approve each request by hand, which can take a while." : ""}`,
      ),
      el("li", {}, "Come back here. ", el("button", { type: "button", textContent: "Check again", onclick: () => checkAccess(model) })),
    ),
  );
}

/** Downloads stay closed until Hugging Face says yes. When it cannot be asked, nothing is blocked. */
async function checkAccess(model) {
  const reply = await api.get(`/api/store/access?repo_id=${encodeURIComponent(model.id)}`).catch(() => null);
  if (current !== model.id) return;
  const closed = reply?.access === false;
  waiting = closed ? model : null;
  for (const button of $("storeChoices").querySelectorAll("button")) button.disabled = closed;
  if (closed) {
    const typed = $("storeAccess").querySelector("input")?.value;
    $("storeAccess").replaceChildren(accessSteps(model, reply.token));
    if (typed && !reply.token.source) $("storeAccess").querySelector("input").value = typed;
  } else {
    $("storeAccess").replaceChildren(reply ? el("p", {}, el("span", { class: "badge ok", textContent: "You have permission" })) : "");
  }
}

async function readAbout(id) {
  const box = $("storeAbout");
  if (box.dataset.model === id) return;
  box.dataset.model = id;
  box.textContent = "Loading...";
  try {
    const { text } = await api.get(`/api/store/readme?repo_id=${encodeURIComponent(id)}`);
    if (box.dataset.model !== id) return;
    if (text) renderForeignMarkdown(box, text);
    else box.textContent = "Its makers wrote no description.";
  } catch (err) {
    box.textContent = err.message;
    box.dataset.model = "";
  }
}

export async function openStoreModel(id) {
  current = id;
  $("storeTitle").textContent = id.split("/").pop();
  $("storeAuthor").textContent = `by ${id.split("/")[0]}`;
  $("storeLink").href = `https://huggingface.co/${id}`;
  $("storeFacts").textContent = "";
  $("storeWarnings").replaceChildren();
  $("storeAccess").replaceChildren();
  waiting = null;
  $("storeAboutFold").open = false;
  $("storeChoices").replaceChildren(el("p", { class: "muted", textContent: "Loading versions..." }));
  if (!$("storeDialog").open) $("storeDialog").showModal();
  try {
    const model = await api.get(`/api/store/model?repo_id=${encodeURIComponent(id)}`);
    if (current !== id) return;
    $("storeFacts").textContent = [...facts(model), model.license ? `license: ${model.license}` : null].filter(Boolean).join(" · ");
    const warnings = [];
    if (!model.known) warnings.push("This publisher is not on our list of well-known ones. Transformers models can run their own code, so only get models you trust.");
    $("storeWarnings").replaceChildren(...warnings.map((textContent) => el("p", { class: "notice", textContent })));
    $("storeChoices").replaceChildren(...choices(model));
    if (model.gated) await checkAccess(model);
  } catch (err) {
    if (current === id) $("storeChoices").replaceChildren(el("p", { class: "error", textContent: err.message }));
  }
}

function readMemory(telemetry) {
  const gpus = telemetry.system.gpus;
  const ram = telemetry.system.ram_total_gb * GB * 0.7; // the rest is for the system
  const next = gpus.length
    ? { bytes: gpus.reduce((sum, gpu) => sum + gpu.total_vram, 0) * 1024 ** 2, name: "GPU memory", gpu: true, ram }
    : { bytes: ram, name: "usable RAM, and no GPU" };
  if (memory && memory.bytes === next.bytes) return;
  memory = next;
  $("storeMemory").textContent = `This machine has ${formatSize(memory.bytes)} of ${memory.name}.`;
  if (models.length) renderModels();
}

export function initStore() {
  for (const [id, label] of CATEGORIES) {
    $("storeCategories").append(
      el("button", { type: "button", textContent: label, "data-category": id, onclick: () => showShelf(id) }),
    );
  }
  $("storeForm").addEventListener("submit", (event) => {
    event.preventDefault();
    search();
  });
  $("storeSearch").addEventListener("input", () => {
    clearTimeout(typing);
    typing = setTimeout(search, TYPING_PAUSE);
  });
  $("storeSort").addEventListener("change", search);
  $("storeFits").addEventListener("change", () => models.length && renderModels());
  $("storeClose").addEventListener("click", () => $("storeDialog").close());
  // Coming back from the terms page is the moment the answer may have changed.
  window.addEventListener("focus", () => waiting && $("storeDialog").open && checkAccess(waiting));
  $("storeAboutFold").addEventListener("toggle", (event) => event.target.open && readAbout(current));
  onTelemetry(readMemory);
  window.addEventListener("hashchange", enterStore);
  enterStore();
}
