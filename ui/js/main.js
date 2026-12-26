import { initApi, onApiTelemetry } from "./api.js";
import { signIn } from "./auth.js";
import { initChat } from "./chat.js";
import { initDrive } from "./drive.js";
import { initMachine } from "./machine.js";
import { initMcp, renderEndpoints } from "./mcp.js";
import { initMedia } from "./media.js";
import { initModels, onTelemetry } from "./models.js";
import { initParams } from "./params.js";
import { initSettings, renderSystem } from "./settings.js";
import { initSkills } from "./skills.js";
import { initStore } from "./store.js";
import { initTasks } from "./tasks.js";
import { $, store } from "./util.js";

const CHAT_PANES = ["chat", "tasks", "skills"];

function route() {
  const page = location.hash.slice(1) || "chat";
  const pane = CHAT_PANES.includes(page) ? page : null;
  const current = pane ? "chat" : document.getElementById(`view-${page}`) ? page : "chat";
  for (const view of document.querySelectorAll(".view")) {
    view.classList.toggle("hidden", view.id !== `view-${current}`);
  }
  for (const link of document.querySelectorAll("#nav a, #settingsLink")) {
    const active = link.hash === `#${current}`;
    link.classList.toggle("active", active);
    if (active) $("pageTitle").textContent = link.textContent;
  }
  document.body.classList.remove("menu-open");
  for (const name of CHAT_PANES) {
    document.getElementById(`pane-${name}`).classList.toggle("hidden", name !== (pane || "chat"));
  }
  for (const link of document.querySelectorAll("#chatTabs a")) {
    link.classList.toggle("active", link.hash === `#${pane || "chat"}`);
  }
}

function initSidebar() {
  const wide = matchMedia("(min-width: 821px)");
  const hide = (hidden) => {
    document.body.classList.toggle("side-hidden", hidden);
    store.set("sideHidden", hidden);
  };
  document.body.classList.toggle("side-hidden", store.get("sideHidden", false));
  $("sideShow").addEventListener("click", () => (wide.matches ? hide(false) : document.body.classList.add("menu-open")));
  $("sideHide").addEventListener("click", () => (wide.matches ? hide(true) : document.body.classList.remove("menu-open")));
  $("sideShade").addEventListener("click", () => document.body.classList.remove("menu-open"));
  window.addEventListener("keydown", (event) => event.key === "Escape" && document.body.classList.remove("menu-open"));
}

async function start() {
  initSidebar();
  if (!(await signIn())) return;
  window.addEventListener("hashchange", route);
  route();

  initParams();
  onTelemetry(renderEndpoints);
  onTelemetry(renderSystem);
  onTelemetry(onApiTelemetry);
  initModels();
  initStore();
  initMcp();
  initMedia();
  initDrive();
  initSettings();
  initMachine();
  initTasks();
  initSkills();
  initApi();
  initChat();
}

start();
