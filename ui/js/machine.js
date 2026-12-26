import { $, api, el, showError, toast } from "./util.js";

const HINTS = {
  ask: "You see each command in the chat and allow or decline it. Background tasks cannot run commands.",
  full: "The model runs any command without asking, in background tasks too. It can reach everything on this server, including your saved keys, and a web page it reads could try to mislead it. Fine for a Colab machine that is thrown away, risky on your own computer.",
  off: "The model can still search and read the web.",
};
const WARNING = "Let the model run any command on this server without asking?\n\nIt can then reach everything there, including your saved keys. You can change this in Settings.";

function render(info) {
  $("machineMode").value = info.mode;
  $("machineHint").textContent = HINTS[info.mode];
  $("machineFolder").textContent = info.folder;
  $("machineProjects").replaceChildren(
    ...(info.projects.length
      ? info.projects.map(({ name }) =>
          el(
            "div",
            { class: "list-item" },
            el("span", { class: "name", textContent: name }),
            el("a", { class: "button", href: `/api/machine/projects/${encodeURIComponent(name)}`, download: `${name}.zip`, textContent: "Download" }),
          ),
        )
      : [el("p", { class: "muted", textContent: "No projects yet. Ask for one in the chat." })]),
  );
  const status = {
    saved: `Key saved (${info.search.hint}).`,
    environment: `Using TAVILY_API_KEY from the environment (${info.search.hint}).`,
  };
  $("searchStatus").textContent = status[info.search.source] || "No key saved. Searches often return Wikipedia only.";
  $("searchKeyRemove").classList.toggle("hidden", info.search.source !== "saved");
}

function refresh() {
  return api.get("/api/machine").then(render).catch(() => {});
}

/** Asks once more, since this removes a safeguard. True when the user agreed. */
export async function allowEverything() {
  if (!confirm(WARNING)) return false;
  try {
    render(await api.put("/api/machine", { mode: "full" }));
    return true;
  } catch (err) {
    showError(err);
    return false;
  }
}

export function initMachine() {
  $("machineMode").addEventListener("change", async (event) => {
    const mode = event.target.value;
    if (mode === "full") await allowEverything();
    else await api.put("/api/machine", { mode }).catch(showError);
    refresh();
  });
  $("searchKeyForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    $("searchKeySave").disabled = true;
    try {
      render(await api.post("/api/machine/search-key", { key: $("searchKey").value }));
      $("searchKey").value = "";
      toast("Key saved");
    } catch (err) {
      showError(err);
    }
    $("searchKeySave").disabled = false;
  });
  $("searchKeyRemove").addEventListener("click", () => api.del("/api/machine/search-key").then(render).catch(showError));
  window.addEventListener("hashchange", () => location.hash === "#settings" && refresh());
  refresh();
}
