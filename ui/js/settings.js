import { $, api, el, showError, store, toast } from "./util.js";

export function renderSystem(telemetry) {
  const system = telemetry.system;
  const rows = [
    ["OS", system.os],
    ["Python", system.python_version],
    ["GPU", system.gpus.map((g) => g.name).join(", ") || "None"],
    ["Public URL", telemetry.cloudflare_url || "No tunnel"],
  ];
  $("systemInfo").replaceChildren(
    ...rows.flatMap(([key, value]) => [el("dt", { textContent: key }), el("dd", { textContent: value })]),
  );
}

async function refreshToken() {
  const status = await api.get("/api/hf/token").catch(() => null);
  if (!status) return;
  const who = status.account ? `Connected as ${status.account}` : "Token set";
  const text = {
    saved: `${who} (${status.hint}).`,
    environment: `Using HF_TOKEN from the environment (${status.hint}).`,
  };
  $("hfTokenStatus").textContent = text[status.source] || "No token saved.";
  $("hfTokenRemove").classList.toggle("hidden", status.source !== "saved");
  // Older versions kept the token in this browser. Offer it until it is saved.
  const legacy = store.get("hfToken", "");
  if (legacy && status.source === "saved") store.remove("hfToken");
  else if (legacy) $("hfToken").value = legacy;
}

/** Checks the token with Hugging Face and keeps it on the server. */
export async function saveHfToken(token) {
  await api.post("/api/hf/token", { token });
  toast("Token saved");
  refreshToken();
}

async function saveToken(event) {
  event.preventDefault();
  $("hfTokenSave").disabled = true;
  try {
    await saveHfToken($("hfToken").value);
    $("hfToken").value = "";
  } catch (err) {
    showError(err);
  }
  $("hfTokenSave").disabled = false;
}

export function initSettings() {
  $("hfTokenForm").addEventListener("submit", saveToken);
  $("hfTokenRemove").addEventListener("click", async () => {
    await api.del("/api/hf/token").catch(showError);
    refreshToken();
  });
  refreshToken();
}
