# LLM Workstation

Run Hugging Face and GGUF models on Google Colab, a GPU server or your own machine, with a chat UI, an OpenAI-compatible API, and tools from any MCP server. A Cloudflare tunnel gives you a public URL with one command.

| Chat & tools | Image generation |
| :---: | :---: |
| ![Chat View](assets/chat.png) | ![Image Generation View](assets/image-model.png) |

## Quickstart

```bash
git clone https://github.com/haydarkadioglu/llm-workstation
pip install -r llm-workstation/requirements.txt
python llm-workstation/app.py
```

In a Colab cell, put `!` in front of each command. The server starts on port 8000, opens a tunnel and loads `Qwen/Qwen2.5-1.5B-Instruct`. The console prints a link that ends in `#access=...`. Open that link to sign in. Whoever has it controls the workstation, so keep it to yourself.

## Use your model from another computer

The model runs on this server, and another computer uses it through a link and an API key.

1. Load a chat model, then open the **API** tab.
2. Create a key and copy it. It is shown once, and only a hash is kept.
3. Pick your app under **Connect an app** and copy the ready-made settings.

For [opencode](https://opencode.ai), that is an `opencode.json` like this:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "workstation/MODEL_ID",
  "provider": {
    "workstation": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "LLM Workstation",
      "options": { "baseURL": "https://YOUR-SUBDOMAIN.trycloudflare.com/v1", "apiKey": "YOUR_API_KEY" },
      "models": { "MODEL_ID": { "name": "My model", "limit": { "context": 32768, "output": 4096 } } }
    }
  }
}
```

- Coding agents send about 5,000 tokens before your first question. Load the model with a context size of 16384 or more, and choose one trained for tool calling.
- Requests run one at a time and wait for each other. The loaded model answers whatever model name a client sends.
- Use streaming through a tunnel. Cloudflare drops requests that stay silent for about 100 seconds, which a long answer without streaming can reach.

### Keep the same link and key

The free tunnel gets a new address on every start, and Colab forgets saved keys. To keep both:

```bash
LLM_WORKSTATION_API_KEY=a-long-key-of-your-own CLOUDFLARE_TUNNEL_TOKEN=... python app.py --public-url https://llm.example.com
```

The tunnel token comes from your own tunnel in the Cloudflare dashboard, with its public hostname pointing at `http://localhost:8000`. Saved keys are also part of the Drive backup.

### GGUF on a GPU

pip installs `llama-cpp-python` for the CPU only. On Linux with an NVIDIA GPU, Colab included, the app notices this at startup and rebuilds it with CUDA in the background. That takes several minutes and shows on the **My models** page. Meanwhile Transformers models work, and a GGUF model downloads and then waits. If the build fails, the old one stays and GGUF models run on the CPU. The full output is in `~/.llm-workstation/cuda_build.log`.

Colab forgets the build with each session. To compile once instead of twice in a new session, ask for CUDA during the first install:

```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install -r llm-workstation/requirements.txt
```

Start with `--no-gpu-setup` to leave the installed build alone. On Windows, rebuild it yourself with the CUDA toolkit installed.

## Gated models and tokens

Most models need no token. Some makers ask you to accept their terms first. Open such a model in the store and it shows the steps: save a token, accept the terms on Hugging Face, and come back. The app checks that you have permission before it lets you download. The token can also be saved in **Settings**, which private models need. It is checked first, then stored in `secrets.json` in plain text, and the app never shows it again. Anyone signed in to the app can download with it, so use a read-only token. Without a saved token, `HF_TOKEN` from the environment is used.

## Model store

Type a name and the store searches Hugging Face as you write. It shows only models this app can run, well-known publishers first, and marks what fits your memory. Open a model to compare its versions, read its description and get it. Nothing is listed ahead of time or stored, and models tagged as adult content are left out.

"Fits" is an estimate from the model's size. A brand new model may need a newer `llama-cpp-python` or `transformers` than the one installed.

## Loading from a link

The model box takes more than names, so you can paste a link:

- A Hugging Face `.gguf` file page or download link. Subfolders, split files and links pinned to a commit work.
- A Hugging Face model page. For a GGUF repo you then pick a file from the list.
- A direct `.gguf` link from any other site. It is kept in `~/.llm-workstation/models` and listed under **Downloaded**. Your Hugging Face token is never sent there.

## Downloads

While a model downloads, a bar under the menu offers **Pause** and **Cancel**, on every tab.

- **Pause** stops at once and keeps what has arrived. **Resume** continues from there.
- **Cancel** stops and deletes the partial files.
- The partial file also survives a restart: load the same model again to continue.
- Chat models download over plain HTTP so they can resume. `--fast-download` uses hf_xet instead, which can be several times faster on servers like Colab, but a paused download then starts over.
- Image and video models always start over after a pause, because the pipeline chooses its files while downloading.
- Pausing and cancelling work during the download only, not while weights load into memory.

## Options

| Argument | Default | Description |
|---|---|---|
| `--host` | `0.0.0.0` | Address to bind. |
| `--port` | `8000` | Port to serve on. |
| `--model` | `Qwen/Qwen2.5-1.5B-Instruct` | Model to load at startup: a repo id, `org/repo/file.gguf`, or a local path. |
| `--no-model` | | Start without loading a model. |
| `--no-tunnel` | | Do not open a Cloudflare tunnel. |
| `--password` | random | Password for opening the app from elsewhere. Also `LLM_WORKSTATION_PASSWORD`. |
| `--api-key` | | An API key that always works. Also `LLM_WORKSTATION_API_KEY`. |
| `--tunnel-token` | | Token of your own Cloudflare tunnel. Also `CLOUDFLARE_TUNNEL_TOKEN`. Needs `--public-url`. |
| `--public-url` | | Address of your own tunnel. |
| `--mcp-stdio` | | Serve MCP over stdio instead of HTTP. |
| `--fast-download` | | Use hf_xet for chat models: faster, but a paused download starts over. |

Settings, saved MCP servers and chats live in `~/.llm-workstation`. Set `LLM_WORKSTATION_HOME` to move them.

## Models

- **GGUF** models run through llama.cpp and **Transformers** models load in the precision you choose. Each uses the chat template shipped with the model.
- The context size fills the VRAM that the model leaves free, up to what the model was trained for. When a GGUF model has little room, the chat memory is kept in 8 bits instead of 16, which roughly doubles the context. You can set a size per model in the My models page, and it is remembered; empty the field to go back to automatic.
- **Models larger than the GPU** work as GGUF files. **Runs on** in the My models page is Auto by default: it puts as many layers on the GPU as fit and runs the rest from RAM. You can also pick the GPU only, RAM only, or your own split. The more runs from RAM, the slower the answers, and a model larger than GPU and RAM together is read from disk, which is too slow for chatting. The store marks models that need both. This needs the CUDA build described in **GGUF on a GPU**.
- Find models in the **Model store** or load them by name or link in **My models**. Image and video models also load in their own pages. One model runs at a time, so loading one replaces the current one.
- **Precision** for Transformers models is yours to pick: 4-bit takes the least memory, 16-bit keeps the full quality, 8-bit sits in between. Auto uses 16-bit when it fits easily and 4-bit otherwise. Your choice is remembered per model, and **Measured speed** lists each precision apart. A GGUF file already has its precision, such as Q4_K_M in its name.
- Before a chat outgrows the context, the model writes a summary of the older messages and goes on with that, keeping the newest ones as they are. You still see the whole chat, and can open the summary to check what the model remembers. If the summary fails, the oldest turns are left out and the app says so. Background tasks use their plan and notes instead.
- Stop really stops generation on the server, and so does closing the page.
- Split GGUF files download and load as one model.

## Chatting

- **Files.** Attach, drop or paste text, code, CSV, PDF, DOCX and images. The file's text goes into the chat, so it takes up context; the app shows how much and refuses files the model could not hold. Scanned PDFs have no text to read. Images need a vision model.
- **Progress.** Before the first word you see whether the model is waiting, reading or using a tool, and for how long.
- **Speed.** Every answer shows its model, tokens per second and the wait for the first token. **Measured speed** in the My models page compares the models you have used, and can measure the loaded one.
- **Context.** The bar beside Send shows how full the chat is. When it is full, the oldest messages are left out and the chat says so.
- **History.** Chats are saved as you send and while the answer is written. Closing the page stops the answer but keeps what was written. For work that should go on without the page, use a task. On Colab the chats vanish with the runtime unless you back them up to Drive.

## Using tools from an MCP server

Open the **MCP** tab and add the server. For a remote one, give it a URL and any headers it needs:

```
URL:     https://example.com/mcp
Headers: Authorization: Bearer YOUR_TOKEN
```

Then turn on **Tools** in the chat. The model calls tools by itself, sees each result, and can chain several calls before answering.

- Transports: Streamable HTTP and SSE (Auto tries them in that order), plus local stdio commands.
- Connections are watched and reconnect on their own, and saved servers come back on the next start. Saved headers are stored unencrypted in `mcp.json`.
- Each tool can be switched off, or run by hand with **Test**.
- Tools appear to the model as `server__tool`, so two servers can share a tool name.
- While tools are on, temperature is capped at 0.2 and the repeat penalty is off, because tool calls are much less reliable otherwise.
- One call runs per step. Models that batch calls tend to invent the arguments of the later ones, so the model is told to make those next, with real values.

### Choosing a model for tools

Tool use depends on the model. Use one trained for function calling, such as official Qwen 2.5, Llama 3.1+ or Mistral releases. Fine-tunes and very small models often invent results or describe a call instead of making it. The status tooltip shows whether a model has native tool support; those without it use a prompt-based fallback, which is weaker.

Recognised call formats are Hermes/Qwen `<tool_call>` with JSON or the XML of Qwen 3.5 and later, Mistral `[TOOL_CALLS]`, Llama `<|python_tag|>` and plain JSON. Other formats, such as the Pythonic calls of LFM models, are not parsed yet.

## Images and videos

Load a model on the **Images** or **Videos** page. It takes the place of the chat model, since one model is loaded at a time. Diffusers uses the GPU without any setup. A model that is larger than the GPU keeps its waiting parts in RAM.

- **Settings.** Fields left at *Auto* follow the model's own defaults, which suit it best. *Faster* reuses work between steps on models that support it, such as Flux, Qwen Image, Wan and LTX Video, for a slightly less exact picture.
- **Longer videos.** Write one scene per line and they are made one after the other, then joined. With a model that can start from an image, each scene goes on from the last picture of the one before. **Continue** does the same for a finished clip. The single scenes are kept.
- **Joining.** Tick clips in the order you want, add a crossfade or music, and join them. The clips' own sound is not kept.
- **Files** are kept in `media` in the projects folder until you delete them. On Colab they are gone when the session ends, so save what you need.

### From another computer

The same API key that opens the chat API also opens these. The **API** tab has ready-made lines.

**For an agent**, add the MCP server at `/v1/mcp`. The agent can then make images and videos, continue clips, upload files and join everything into one video:

```bash
claude mcp add --transport http workstation https://YOUR-SUBDOMAIN.trycloudflare.com/v1/mcp --header "Authorization: Bearer YOUR_API_KEY"
```

**Over HTTP**

| Request | What it does |
| --- | --- |
| `POST /v1/images/generations` | The OpenAI image API. Answers when the image is ready |
| `POST /v1/media/jobs/image`, `/video` or `/render` | Starts a job and returns its id |
| `GET /v1/media/jobs/ID` | Progress, and the files when it is done |
| `POST /v1/media?name=song.mp3` | Uploads a picture, clip or music. The file is the body |
| `GET /v1/media` | Everything made or uploaded |

Links to finished files (`/media/...`) open without a key, so that they work in a browser. Their names cannot be guessed, but anyone you give one to can open it.

**To run your own commands there**, such as ffmpeg or a render script, connect the agent to `/mcp` with the app's password instead, and choose *Run without asking* in **Settings**. That gives the agent full control of the machine, so use it only with one you trust.

## Working on the machine

With **Tools** on, the model can write and edit files, run commands, install packages and fix what fails, on the server this app runs on. Ask for something like "make a small Flask site and test it".

- **Permission.** You approve each command in the chat before it runs. **Settings** also offers *Run without asking* and *Off*. Background tasks run commands only with *Run without asking*, since nobody is there to approve.
- **Where files go.** Each project gets a folder in `/content/projects` on Colab, elsewhere in `projects` in the app's own folder. Set `LLM_WORKSTATION_PROJECTS` to change it. Download a project as a ZIP from **Settings**; on Colab it is gone when the session ends.
- **Packages.** `pip` installs into an environment shared by the projects, so it does not replace the app's own libraries.
- **Stop.** Stopping an answer, or cancelling a task, also ends the command that is running and what it started. Files already written stay. A command may take 15 minutes at most, and servers do not stay up after it ends.
- **Web.** The model reads public pages and online PDFs, but not addresses on your own network. The free search is often blocked and then falls back to Wikipedia. For full web search, save a [Tavily](https://app.tavily.com) key in **Settings**, or set `TAVILY_API_KEY`.

The file tools cannot leave the projects folder. A command can: it has the rights of the user the app runs as, and could read the saved keys. The app's own tokens are only removed from its environment. A web page may also try to talk the model into something, so read a command before you allow it, and use *Run without asking* only on a machine you can throw away.

These tools belong to the app's chat and tasks. A client on the API, such as opencode, brings its own tools and runs them on the computer it is on.

## Long tasks

Tasks run in the background. Ask for a big job in the chat and the model starts one when it fits; it keeps working when the page or the chat is closed. When it ends, its result goes back to the chat that started it and the model tells you the outcome there. If that chat is closed, this happens when you open it again. Follow it under **Tasks** in the Chat page. Tasks run one at a time, and everything from web search to MCP tools is available to them.

- **Task memory.** The model writes a plan and notes with its own tools. They are put back in front of it on every step, so the goal and what it has learned survive when old messages are trimmed from the context.
- **Save and continue.** Every step is saved. A task that is stopped, fails, hits its step limit or is cut off by a restart can continue from the same point with **Continue**.
- If the model stops with plan steps still open, it is told to keep going, up to three times.

Colab runtimes are wiped when they end, so keep task data on Drive if you want to continue there later:

```bash
LLM_WORKSTATION_HOME=/content/drive/MyDrive/LLM-Workstation/home python app.py
```

Nothing checks whether a task's result is correct, and small models can wander off the goal. Read the activity log, and start with a low step limit on a new model.

## Skills

A skill is a set of instructions the model follows in chats and tasks while it is switched on.

1. In the chat, tell the model what to remember.
2. It writes a skill and switches it on.
3. Edit it, or tick it on or off, under **Skills** in the Chat page.

Skills are plain Markdown files with a small header, stored in `~/.llm-workstation/skills`:

```markdown
---
name: weekly-report
description: Writes a weekly report.
---

1. List the wins, the risks and the next steps.
2. Stay under 150 words.
```

**Learning on its own.** After a longer background task, the model looks back and may write a skill or add to one it has. Such skills are marked, and **Undo** brings the earlier version back. The model can also improve a skill in the chat when you correct it. Switch learning off on the **Skills** page if you want to write them all yourself, and look at new ones now and then, since they are followed in every later chat.

Use **Download** for one skill or **Download all** for a zip, and **Load from file** or a link on any later run to bring back `.md` or `.zip` files. The zip has one folder per skill with a `SKILL.md`, as Claude Code and opencode use them. Only that file is loaded, not scripts beside it. A skill only gives the model instructions, it does not run code. Every enabled skill takes up context, so switch off the ones you are not using.

## Google Drive

Drive is optional. Colab wipes its disk when the runtime ends, so use it if you want models, chats and skills to outlive a session.

Mount it in a notebook cell before starting the app. Google only allows this from a notebook, so the app cannot do it for you:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Then, in the **Drive** tab:

- **Save to Drive** keeps a copy of a downloaded model. **Save downloads to** sends new downloads straight there.
- **Load** on a Drive model copies it to this machine first, because Drive is slow to read. **Load from Drive** on a GGUF file uses no local disk, but runs slower to start.
- **Find a GGUF file** browses your Drive for `.gguf` files. It cannot leave My Drive.
- **Back up** saves skills, tasks, chats, MCP servers, API keys and model settings, by hand or every few minutes. A fresh runtime offers to restore them.

Backups include MCP headers, which can hold passwords. Your Hugging Face token is left out unless you include it for one backup, and automatic backups never include it.

## API reference

**OpenAI API**: `POST /v1/chat/completions` and `GET /v1/models`, with streaming and `tools`. Tool calls are returned to the client, as with OpenAI, and the thinking of reasoning models arrives as `reasoning_content`.

```python
from openai import OpenAI

client = OpenAI(base_url="https://YOUR-SUBDOMAIN.trycloudflare.com/v1", api_key="YOUR_API_KEY")
response = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Hello"}],
)
```

**MCP server**: this app is also an MCP server at `/mcp` (Streamable HTTP), with `generate`, `load_model`, `unload_model`, `get_telemetry`, the image and video tools, and the file and command tools. `/v1/mcp` has only the image and video tools and opens with an API key.

It needs `Authorization: Bearer` with the app's password. API keys do not open it, because its tools can load models and run commands.

## Who can use it

- **On the same machine**, nothing is asked.
- **From anywhere else**, the app and `/mcp` need the password from the console link. `/v1` needs an API key, which opens nothing but `/v1`.
- Revoke a key in the **API** tab and it stops working at once.
- The app can run commands, so treat its password like the password of the server itself.

## Development

```bash
pip install pytest
python -m pytest tests
```

```
app.py              entry point
workstation/
  engine/           model loading and generation (GGUF, Transformers, diffusers)
  agent/            tool loop, tool call parsing, context fitting
  tasks/            background tasks, plan and notes, save and continue
  skills/           skill files and drafting
  mcp/              MCP client, server registry, this app's MCP server
  media/            image and video jobs, their files
  hub/              Hugging Face cache, downloads, Google Drive
  api/              HTTP routes
  access.py         sign-in, API keys
ui/                 static web UI, no build step
tests/
```
