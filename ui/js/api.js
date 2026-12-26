import { $, api, el, showError, toast } from "./util.js";

const KEY_PLACEHOLDER = "YOUR_API_KEY";
const OUTPUT_LIMIT = 4096;

let state = { base: `${location.origin}/v1`, model: null, context: 0 };
let newKey = null;
let client = "opencode";

const SNIPPETS = {
  opencode: {
    label: "opencode",
    hint: "Save this as opencode.json in your project, or as ~/.config/opencode/opencode.json for every project. Then run opencode.",
    build: ({ base, model, context }, key) =>
      JSON.stringify(
        {
          $schema: "https://opencode.ai/config.json",
          model: `workstation/${model}`,
          provider: {
            workstation: {
              npm: "@ai-sdk/openai-compatible",
              name: "LLM Workstation",
              options: { baseURL: base, apiKey: key },
              models: {
                [model]: { name: model.split("/").pop(), limit: { context, output: Math.min(OUTPUT_LIMIT, Math.floor(context / 4)) } },
              },
            },
          },
        },
        null,
        2,
      ),
  },
  python: {
    label: "Python",
    hint: "Needs the openai package: pip install openai",
    build: ({ base, model }, key) => `from openai import OpenAI

client = OpenAI(base_url="${base}", api_key="${key}")
stream = client.chat.completions.create(
    model="${model}",
    messages=[{"role": "user", "content": "Hello"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="")`,
  },
  curl: {
    label: "curl",
    hint: "For macOS, Linux and Git Bash.",
    build: ({ base, model }, key) => `curl ${base}/chat/completions \\
  -H "Authorization: Bearer ${key}" \\
  -H "Content-Type: application/json" \\
  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Hello"}]}'`,
  },
  agent: {
    label: "Images and videos (MCP)",
    hint: "Lets an agent on your computer make images and videos here, continue clips and join them. This line is for Claude Code. Other agents need the address and the header in it.",
    build: ({ base }, key) => `claude mcp add --transport http workstation ${base}/mcp --header "Authorization: Bearer ${key}"`,
  },
  agentConfig: {
    label: "Images and videos in opencode",
    hint: "Add this to opencode.json.",
    build: ({ base }, key) =>
      JSON.stringify(
        { mcp: { workstation: { type: "remote", url: `${base}/mcp`, oauth: false, headers: { Authorization: `Bearer ${key}` } } } },
        null,
        2,
      ),
  },
  images: {
    label: "Images (curl)",
    hint: "The OpenAI image API. n, size, seed, steps, guidance_scale and negative_prompt are optional.",
    build: ({ base }, key) => `curl ${base}/images/generations \\
  -H "Authorization: Bearer ${key}" \\
  -H "Content-Type: application/json" \\
  -d '{"prompt": "A lighthouse at dawn", "response_format": "url"}'`,
  },
  videos: {
    label: "Videos (curl)",
    hint: "The answer has the job's id. Ask for /v1/media/jobs/ID until its status is completed, then open the url of its last file.",
    build: ({ base }, key) => `curl ${base}/media/jobs/video \\
  -H "Authorization: Bearer ${key}" \\
  -H "Content-Type: application/json" \\
  -d '{"prompt": "A boat leaves the harbour", "scenes": ["The boat meets a storm", "The sea is calm again"]}'`,
  },
  other: {
    label: "Other apps",
    hint: "Pick “OpenAI compatible” as the provider and fill these in.",
    build: ({ base, model }, key) => `Base URL:  ${base}\nAPI key:   ${key}\nModel:     ${model}`,
  },
};

async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast("Copied");
  } catch {
    toast("Could not copy. Select the text and copy it by hand.", "error");
  }
}

function renderSnippet() {
  const values = { ...state, model: state.model || "local", context: state.context || 8192 };
  $("apiSnippet").textContent = SNIPPETS[client].build(values, newKey || KEY_PLACEHOLDER);
  $("apiSnippetHint").textContent = SNIPPETS[client].hint;
  for (const button of $("apiClients").children) {
    button.setAttribute("aria-pressed", String(button.dataset.client === client));
  }
}

export function onApiTelemetry(telemetry) {
  const next = {
    base: `${telemetry.cloudflare_url || location.origin}/v1`,
    model: telemetry.model_kind === "text" ? telemetry.current_model : null,
    media: telemetry.model_kind === "text" ? null : telemetry.current_model,
    context: telemetry.context_length,
  };
  if (JSON.stringify(next) === JSON.stringify(state) && $("apiBase").textContent) return;
  state = next;
  $("apiBase").textContent = state.base;
  const local = ["localhost", "127.0.0.1", "[::1]"].includes(new URL(state.base).hostname);
  $("apiLocalHint").classList.toggle("hidden", !local);
  $("apiModel").textContent = state.model
    ? `${state.model}, ${state.context.toLocaleString()} tokens of context.`
    : state.media
      ? `${state.media} is loaded, so image or video requests work. Chat requests need a chat model.`
      : "No model is loaded, so requests fail until you load one.";
  // Coding agents send several thousand tokens of instructions before the first question.
  $("apiContextHint").classList.toggle("hidden", !state.model || state.context >= 16384);
  if (state.media && !["agent", "agentConfig", "images", "videos"].includes(client)) client = "agent";
  $("apiTest").classList.toggle("hidden", !state.model);
  renderSnippet();
}

function keyRow(key) {
  const used = key.last_used ? `Last used ${new Date(key.last_used * 1000).toLocaleString()}` : "Never used";
  const count = `${key.requests.toLocaleString()} requests, ${key.tokens.toLocaleString()} tokens`;
  return el(
    "div",
    { class: "list-item" },
    el("span", { class: "name" }, `${key.name} `, el("span", { class: "muted mono", textContent: key.hint })),
    el("span", { class: "muted", textContent: `${used} · ${count}` }),
    key.fixed
      ? null
      : el("button", {
          type: "button",
          class: "danger",
          textContent: "Revoke",
          onclick: async () => {
            if (!confirm(`Revoke ${key.name}? Apps that use it stop working at once.`)) return;
            await api.del(`/api/keys/${key.id}`).catch(showError);
            refreshKeys();
          },
        }),
  );
}

async function refreshKeys() {
  const keys = await api.get("/api/keys").catch(() => null);
  if (!keys) return;
  if (keys.length) $("apiKeys").replaceChildren(...keys.map(keyRow));
  else $("apiKeys").replaceChildren(el("p", { class: "muted", textContent: "No keys yet. Create one for each app or computer." }));
}

async function createKey(event) {
  event.preventDefault();
  try {
    const created = await api.post("/api/keys", { name: $("apiKeyName").value });
    newKey = created.key;
    $("apiKeyName").value = "";
    $("apiNewKeyValue").textContent = newKey;
    $("apiNewKey").classList.remove("hidden");
    renderSnippet();
  } catch (err) {
    showError(err);
  }
  refreshKeys();
}

async function test() {
  const output = $("apiTestResult");
  $("apiTest").disabled = true;
  output.className = "muted";
  output.textContent = "Waiting for the model...";
  const started = performance.now();
  try {
    const answer = await api.post("/v1/chat/completions", {
      messages: [{ role: "user", content: "Reply with one short greeting." }],
      max_tokens: 40,
    });
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    const message = answer.choices[0].message;
    output.textContent = `Works, ${seconds} s: ${message.content || message.reasoning_content || "(empty answer)"}`;
  } catch (err) {
    output.className = "error";
    output.textContent = err.message;
  }
  $("apiTest").disabled = false;
}

export function initApi() {
  for (const [id, { label }] of Object.entries(SNIPPETS)) {
    $("apiClients").append(
      el("button", {
        type: "button",
        textContent: label,
        "data-client": id,
        onclick: () => {
          client = id;
          renderSnippet();
        },
      }),
    );
  }
  $("apiKeyForm").addEventListener("submit", createKey);
  $("apiTest").addEventListener("click", test);
  $("apiCopyBase").addEventListener("click", () => copy(state.base));
  $("apiCopyKey").addEventListener("click", () => copy(newKey));
  $("apiCopySnippet").addEventListener("click", () => copy($("apiSnippet").textContent));
  window.addEventListener("hashchange", () => location.hash === "#api" && refreshKeys());
  renderSnippet();
  refreshKeys();
}
