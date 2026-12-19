# Minimal / repo-map coding agents for a small local model (Aider, mini-SWE-agent, pi, Plandex, smolagents)

Scope: whether each agent fits agentic review tasks ("is there a bug in this repo?", ~6,400-line repo: Python, bash,
YAML, one 1,300-line HTML file) driven by Inkling 2 Mini at 2-bit quantization, 64K context, behind a llama.cpp-like
server with OpenAI `/v1/chat/completions` (native tools) and Anthropic `/v1/messages`, on Windows with the workspace in
WSL Ubuntu. Research date: 2026-12-11. [D] = verified on the cited page during this session; [U] = unverified, from
memory or a secondary source.

Size note: 6,400 lines is roughly 60-90K tokens as raw text (rule of thumb of about 10-14 tokens per line; this is an
estimate, not a measurement). The whole repo will not fit in 64K at once. Each agent has to page through it
(read/grep) or summarise it (a repo map).

## Q1. License, install footprint, Linux/WSL support

### Takeaway
All five are permissively licensed: MIT for pi, mini-SWE-agent and Plandex; Apache-2.0 for Aider and smolagents. All
run on Linux, so all run inside WSL. pi needs Node.js 22.19+. Aider, mini-SWE-agent and smolagents are pip packages.
Plandex is a Go CLI plus a Docker server, and the Plandex README says WSL is its only route on Windows.

### Cited Findings
- **Aider**: Apache-2.0. Installed with `python -m pip install aider-install` then `aider-install` (PyPI package
  `aider-chat`). The README claims "100+ code languages". [D] — [Aider GitHub](https://github.com/Aider-AI/aider); install also on [OpenAI-compat docs](https://aider.chat/docs/llms/openai-compat.html) [D]
- **mini-SWE-agent**: MIT. Installed with `pip install mini-swe-agent` (then `mini`), `uvx mini-swe-agent`, or
  `pipx run mini-swe-agent`. Billed as a "100 line AI agent" (agent class about 100 lines, plus environment, model and
  run-script code). [D] — [mini-SWE-agent GitHub](https://github.com/SWE-agent/mini-swe-agent)
- **pi**: MIT. Install with `npm install -g --ignore-scripts @earendil-works/pi-coding-agent`, with
  `curl -fsSL https://pi.dev/install.sh | sh` (macOS/Linux), with a PowerShell installer (Windows), or through Nix.
  "Pi requires Node.js 22.19 or newer." [D] — [pi coding-agent README](https://github.com/badlogic/pi-mono/tree/main/packages/coding-agent)
  - The npm package now lives under the `@earendil-works` scope, and the Nix install points at
    `github:earendil-works/pi/stable`. The project may have moved to an `earendil-works` org; the badlogic/pi-mono URL
    still serves the README. [D for the package names; the org move itself is U] — same page
  - The blog post says pi runs on Windows, Linux and macOS with Node and a terminal. [D] — [Zechner blog](https://mariozechner.at/posts/2025-11-30-pi-coding-agent/)
- **Plandex**: MIT. Installed with `curl -sL https://plandex.ai/install.sh | bash` ("zero dependency" CLI). "Windows is
  supported only through WSL." Local mode runs the server with Docker. [D] — [Plandex GitHub](https://github.com/plandex-ai/plandex)
- **smolagents**: Apache-2.0, pip package. Agent logic is "~1,000 lines" (`agents.py` <1,000 LOC). [D] — [smolagents GitHub](https://github.com/huggingface/smolagents)

### Inferences
- For a Windows-hosted server plus a WSL workspace, every agent runs inside WSL and calls the Windows server over the
  network. The owner's repo docs (DEV_WORKFLOW.md) note that WSL cannot reach a Windows server in their setup, so the
  agent may have to run in Windows instead. On Windows, pi (native Windows installer, Node) and Aider (pip) run
  natively. Plandex is WSL-only. mini-SWE-agent's `subprocess.run` of bash commands needs a bash, so it is effectively
  WSL- or Git Bash-only.
- Footprint, smallest to largest: mini-SWE-agent (pip, tiny) < smolagents (pip, library) < pi (Node + npm package) ≈
  Aider (pip with many deps: litellm, tree-sitter grammars) < Plandex (Go CLI + Docker server + Postgres in local
  mode; Postgres is [U]).

### Gaps
- Exact install sizes (MB) were not measured or found.

## Q2. Local OpenAI-compatible endpoint support and tool-calling mode

### Takeaway
All five accept a custom OpenAI-compatible base URL. They differ sharply in how actions reach the model:
- **Aider** uses no native tool calling. Edits are text "edit formats" (whole, diff, udiff, diff-fenced).
- **mini-SWE-agent v2** defaults to native tool calling with a single `bash` tool. A text mode remains as
  `litellm_textbased`.
- **pi** uses native tool calling with 4 tools through an `openai-completions` provider.
- **smolagents** offers CodeAgent (writes Python code as text) or ToolCallingAgent (JSON tool calls).
- **Plandex**'s mechanism was not verified.

### Cited Findings
- **Aider**: set `OPENAI_API_BASE` / `OPENAI_API_KEY` and use `--model openai/<model-name>`. Aider warns about models
  it does not recognise. [D] — [Aider OpenAI-compat](https://aider.chat/docs/llms/openai-compat.html)
  - Context and output limits for unknown models are set in `.aider.model.metadata.json` and
    `.aider.model.settings.yml` (`extra_params`, e.g. `num_ctx: 65536` for Ollama). [D for the settings.yml example] — [Aider Ollama docs](https://aider.chat/docs/llms/ollama.html); metadata.json [U] (not on the fetched page)
  - Edit formats on the leaderboard are `diff`, `diff-fenced`, `whole` and `architect`. Weaker models are run with
    `whole`. [D] — [Aider leaderboards](https://aider.chat/docs/leaderboards/)
  - Aider's changelog never mentions tool calling. [D] — [Aider HISTORY](https://aider.chat/HISTORY.html). That Aider
    has no native function-calling path for edits is [U] (from memory, consistent with the edit-format design).
- **mini-SWE-agent v2**:
  - "Tool calling is now the default": the model calls one `bash` tool through the native API.
  - Text parsing is the legacy option: `model_class: litellm_textbased` with `action_regex`; the code-block tag
    changed from ```` ```bash ```` to ```` ```mswea_bash_command ````.
  - Configs: `mini.yaml` / `swebench.yaml` (tool calling); `mini_textbased.yaml` / `swebench_backticks.yaml` (text).
  - Finish signal: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.
  - [D] — [v2 migration guide](https://mini-swe-agent.com/latest/advanced/v2_migration/)
  - Models are reached via litellm, openrouter or portkey. The README also mentions `/completion` and `/response`
    endpoints. [D] — [mini-SWE-agent GitHub](https://github.com/SWE-agent/mini-swe-agent)
  - A custom base_url for a local server should go through litellm `model_kwargs` (e.g. `api_base`). [U]: the "Local
    models" docs page was not fetched.
  - The `mini.yaml` instance template asks for "at least one bash tool call" of the form `{"command": "..."}`. [D] — [mini.yaml](https://raw.githubusercontent.com/SWE-agent/mini-swe-agent/main/src/minisweagent/config/mini.yaml)
- **pi**:
  - `models.json` providers take `baseUrl` (e.g. `http://localhost:11434/v1`), `api: "openai-completions"` (also
    `openai-responses`, `azure-openai-responses`), and an `apiKey` (a dummy key is fine for local servers).
  - Each `models[]` entry has an `id` and fields such as `reasoning`, `input`, `thinkingLevelMap`, `samplingParams` and
    `compat`.
  - LM Studio, vLLM and SGLang are configured "the same way as Ollama".
  - [D] — [pi models.md](https://raw.githubusercontent.com/badlogic/pi-mono/main/packages/coding-agent/docs/models.md)
  - The `contextWindow` and `maxTokens` field names were not seen on the fetched page (they are said to be in
    models-configuration.md). [gap]
  - llama.cpp has a dedicated path: `/login llama.cpp` (router URL, default `http://127.0.0.1:8080`) or the
    `LLAMA_BASE_URL` / `LLAMA_API_KEY` env vars. Recommended llama-server flags: `--jinja` (chat templates and tool
    calling) and `-c 32768`. [D] — [pi llama-cpp.md (npm 0.83.0)](https://app.unpkg.com/@earendil-works/pi-coding-agent@0.83.0/files/docs/llama-cpp.md)
  - Zechner says pi-ai handles "any OpenAI-compatible endpoint" and copes with differences between llama.cpp, Ollama,
    vLLM and LM Studio (`reasoning_content` vs `reasoning`). He also says the Vercel AI SDK "doesn't play nice with
    self-hosted models" for tool calling, which is why he wrote his own layer. [D] — [Zechner blog](https://mariozechner.at/posts/2025-11-30-pi-coding-agent/)
  - An Anthropic-messages provider for custom endpoints was not seen on the fetched page. [gap]
- **smolagents**:
  - `OpenAIModel(api_base=...)` (older name `OpenAIServerModel` [U]), `LiteLLMModel`, `TransformersModel` and
    `LlamaCppModel`.
  - CodeAgent writes actions as Python code. ToolCallingAgent writes JSON or text tool calls.
  - [D] — [smolagents GitHub](https://github.com/huggingface/smolagents)
- **Plandex**: the README names OpenRouter and "other model provider accounts and API keys". It does not say whether
  Ollama or custom OpenAI-compatible endpoints are supported. [D] — [Plandex GitHub](https://github.com/plandex-ai/plandex). Custom
  model packs with custom base URLs are [U].

### Inferences
- pi and mini-SWE-agent v2 (default config) both depend on the server's native tool-call parsing for Inkling's chat
  template. If that parsing is shaky at 2-bit, mini-SWE-agent's `mini_textbased.yaml` is a ready fallback that needs
  no tool-call support at all.
- Aider avoids tool-call parsing entirely, but its edit formats demand exact SEARCH/REPLACE text. For a review-only
  question, `/ask` needs no edit format, which makes Aider the most forgiving choice for weak models.

### Gaps
- Plandex's action mechanism and its support for local OpenAI-compatible endpoints are unverified.
- Whether any of these agents can use the Anthropic `/v1/messages` endpoint against a custom base URL is unverified.
  pi has Anthropic support for its built-in provider, and a custom `baseUrl` override for built-in providers is
  documented. [D] — [pi models.md](https://raw.githubusercontent.com/badlogic/pi-mono/main/packages/coding-agent/docs/models.md)

## Q3. System prompt + tool schema size

### Takeaway
pi is the smallest native-tool agent (<1,000 tokens for the system prompt plus tool definitions). mini-SWE-agent is
comparably small: a ~12-word system message plus a ~400-word instance template (~550-700 tokens est.). Aider sends a
larger edit-format prompt plus a repo map that defaults to 1K tokens. smolagents' CodeAgent prompt is large (few-shot
examples; size not verified).

### Cited Findings
- **pi**: "pi's system prompt and tool definitions together come in below 1000 tokens." Only AGENTS.md (global and
  project) is injected on top. [D] — [Zechner blog](https://mariozechner.at/posts/2025-11-30-pi-coding-agent/)
- **pi default tools**: `read` (path, offset, limit; images), `write`, `edit` (oldText/newText exact match) and `bash`
  (command, optional timeout, "no default timeout"). `grep`, `find` and `ls` are disabled by default (enable with
  `--tools read,grep,find,ls`). [D] — [Zechner blog](https://mariozechner.at/posts/2025-11-30-pi-coding-agent/)
- **little-coder** (pi tuned for small models): system prompt about 1,000 tokens, cold-start context about 7K tokens.
  [D] — [little-coder README](https://raw.githubusercontent.com/itayinbarr/little-coder/main/README.md)
- **mini-SWE-agent `mini.yaml`**: `system_template` about 12 words; `instance_template` about 400 words (the fetch
  tool's estimate). [D, approximate] — [mini.yaml](https://raw.githubusercontent.com/SWE-agent/mini-swe-agent/main/src/minisweagent/config/mini.yaml)
- **Aider**: the repo map defaults to `--map-tokens` 1K. [D] — [Aider repomap](https://aider.chat/docs/repomap.html).
  The size of the edit-format system prompt (diff format with examples) was not measured. [gap]
- **smolagents**: prompt size not found. [gap]

### Inferences
- In a 64K window, pi and mini-SWE-agent leave about 63K for repo content and history. Aider with a 1-2K map plus its
  prompt leaves about 60K.

### Gaps
- Exact token counts for the Aider, smolagents and Plandex prompts. These are measurable locally with the target
  tokenizer.

## Q4. Handling repositories bigger than the context

### Takeaway
- **Aider** is the only agent here with a built-in global code summary: a repo map built with tree-sitter and graph
  ranking, plus `/ask` and read-only files. This suits "find the bug" questions.
- **mini-SWE-agent** has no compaction. Its history is linear, and outputs over 10,000 characters are cut to the first
  and last 5,000.
- **pi** caps reads at 2,000 lines or 50 KB, tail-truncates bash output, and auto-compacts at
  `contextWindow - 16384` tokens, keeping the last 20,000 tokens. It also has a session tree.
- **Plandex** advertises tree-sitter project maps for 20M+-token directories.

### Cited Findings
- **Aider repo map**: a graph ranking over files (nodes) and dependencies (edges). The `--map-tokens` budget defaults
  to 1K. The map size adjusts dynamically and "does expand the repo map significantly at times, especially when no
  files have been added to the chat." [D] — [Aider repomap](https://aider.chat/docs/repomap.html). The tree-sitter and
  PageRank details were not on the fetched page. [U]
- **Aider ask mode and read-only files** (`/ask`, `/read-only`, `--read`) are [U]: from memory, not re-fetched.
- **Aider and Ollama context**:
  - "Ollama uses a 2k context window by default" and "silently discards context that exceeds the window."
  - By default Aider sizes the window as "large enough for each request you send plus 8k tokens for the reply".
  - The window can be fixed instead with `num_ctx` in `.aider.model.settings.yml`.
  - [D] — [Aider Ollama docs](https://aider.chat/docs/llms/ollama.html)
  - v0.74.0: "Dynamically changes the Ollama context window to hold the current chat." [D] — [Aider HISTORY](https://aider.chat/HISTORY.html)
- **mini-SWE-agent**:
  - "Has a completely linear history": each step only appends. [D] — [mini-SWE-agent GitHub](https://github.com/SWE-agent/mini-swe-agent)
  - Output truncation: outputs under 10,000 characters are shown in full. Longer outputs keep the head (5,000 chars)
    and tail (5,000 chars), with an elided count and the warning "Output too long."
  - `step_limit: 0` (unlimited) and `cost_limit: 3.`
  - [D] — [mini.yaml](https://raw.githubusercontent.com/SWE-agent/mini-swe-agent/main/src/minisweagent/config/mini.yaml)
- **pi truncation**: `DEFAULT_MAX_LINES = 2000`, `DEFAULT_MAX_BYTES = 51200` (50 KB), `GREP_MAX_LINE_LENGTH = 500`.
  Bash output uses tail truncation ("Suitable for bash output where you want to see the end"). [D] — [pi truncate.ts](https://raw.githubusercontent.com/badlogic/pi-mono/main/packages/coding-agent/src/core/tools/truncate.ts)
- **pi read**: "For text files, defaults to first 2000 lines"; larger files need offset and limit. [D] — [Zechner blog](https://mariozechner.at/posts/2025-11-30-pi-coding-agent/)
- **pi compaction (current docs)**:
  - Trigger: `contextTokens > contextWindow - reserveTokens`, with defaults `reserveTokens` 16,384 and
    `keepRecentTokens` 20,000. Configurable in `~/.pi/agent/settings.json` or `.pi/settings.json`. Manual
    `/compact [instructions]`.
  - The summary is iterative (the previous summary is passed in). Thinking blocks are omitted.
  - Tool results are truncated to 2,000 characters when serialised for the summariser.
  - `/tree` branch switching can summarise the abandoned branch (`BranchSummaryEntry`).
  - [D] — [pi compaction.md](https://raw.githubusercontent.com/badlogic/pi-mono/main/packages/coding-agent/docs/compaction.md)
  - Conflict: the Nov-2025 blog post said compaction was not implemented ("hundreds of exchanges" without it). The
    current docs show it implemented. The docs are newer and take precedence. — [Zechner blog](https://mariozechner.at/posts/2025-11-30-pi-coding-agent/) vs [compaction.md](https://raw.githubusercontent.com/badlogic/pi-mono/main/packages/coding-agent/docs/compaction.md)
- **little-coder** (pi plus extensions for small models):
  - Oversized reads are trimmed to their first 30 lines, with a directive to search instead.
  - Compaction triggers at 80% of the window, and an evidence store survives compaction.
  - Writes to existing files are refused; files must be read before editing.
  - Per-turn hints are appended at the end so the prompt-cache prefix stays intact.
  - [D] — [little-coder README](https://raw.githubusercontent.com/itayinbarr/little-coder/main/README.md)
- **Plandex**: up to 2M tokens of direct context (about 100K per file), indexing of 20M+-token directories with
  tree-sitter project maps, loads only what each step needs, tree-sitter maps for 30+ languages. [D] — [Plandex GitHub](https://github.com/plandex-ai/plandex)
- **smolagents**: no built-in repo or coding tools; only general tools such as web search. [D] — [smolagents GitHub](https://github.com/huggingface/smolagents)

### Inferences
- With pi's default 16,384-token reserve on a 64K window, compaction starts at about 47.6K tokens. A single 2,000-line
  read of the 1,300-line HTML file (plausibly 15-25K tokens, an estimate) consumes a large share of that. little-coder's
  30-line read trim plus "search instead" directive exists precisely because of this.
- mini-SWE-agent's 10,000-character cap (about 2.5-3K tokens) per output keeps each step small, but the linear history
  with no compaction means a long exploration of a 6.4K-line repo can overflow 64K. The context-overflow behaviour
  (error vs. stop) was not verified.
- For a review question, Aider `/ask` plus a repo map (raise `--map-tokens` to e.g. 4-8K) plus `/add` of the 2-4
  suspect files is the cheapest-context route. The model never has to plan multi-step tool use, which suits a 2-bit
  model.

### Gaps
- Aider's exact tree-sitter coverage for bash, YAML and HTML, i.e. whether those files get symbol tags or only
  filenames in the map, was not verified. Likely, Python gets full tags and YAML/HTML little. [U]
- How mini-SWE-agent behaves on context overflow.

## Q5. Shell execution method

### Takeaway
None of these agents use VS Code shell integration. mini-SWE-agent runs a fresh `subprocess.run` per action (no
persistent shell state). pi's `bash` tool runs commands with an optional timeout. Aider runs shell commands only on
user request or model suggestion (`/run`, with confirmation). smolagents executes Python in a local executor or a
sandbox.

### Cited Findings
- mini-SWE-agent: actions run through `subprocess.run`, independent per action. Sandboxing is done by swapping in
  `docker exec`. [D] — [mini-SWE-agent GitHub](https://github.com/SWE-agent/mini-swe-agent)
- pi: `bash` tool with an optional `timeout` in seconds, "no default timeout". [D] — [Zechner blog](https://mariozechner.at/posts/2025-11-30-pi-coding-agent/)
- little-coder adds persistent shell sessions and background jobs on top of pi, which implies pi's default bash is
  per-call. [D for little-coder's additions] — [little-coder README](https://raw.githubusercontent.com/itayinbarr/little-coder/main/README.md)
- smolagents' `LocalPythonExecutor` is "not a security sandbox". Isolated options are E2B, Blaxel, Modal and Docker.
  [D] — [smolagents GitHub](https://github.com/huggingface/smolagents)
- Aider `/run` and suggested shell commands requiring confirmation: [U].

### Inferences
- pi's lack of a default bash timeout is a risk with a small model that may launch a blocking command, for example a
  server or `tail -f`. An external watchdog is advisable in automated evaluation.

### Gaps
- Plandex's command-execution model was not verified.

## Q6. Non-interactive / scripted mode

### Takeaway
All five can be scripted:
- **Aider**: `aider --message "..."` [U].
- **mini-SWE-agent**: the `mini` CLI with a task and config overrides, plus batch SWE-bench runs.
- **pi**: `--print` / `-p`, a JSON event-stream mode and an RPC mode.
- **smolagents**: it is a Python library, so it is scripted by nature.
- **Plandex**: has a CLI (exact non-interactive flags unverified).

### Cited Findings
- pi: print mode (`pi --print`, used for sub-agents), plus "JSON streaming and RPC mode" for headless use. [D] — [Zechner blog](https://mariozechner.at/posts/2025-11-30-pi-coding-agent/). The
  README links `docs/cli.md` and `docs/rpc.md` and has a TypeScript SDK. [D] — [pi README](https://github.com/badlogic/pi-mono/tree/main/packages/coding-agent)
- mini-SWE-agent:
  - The CLI accepts multiple `-c` configs and key=value overrides, e.g.
    `mini -c mini.yaml -c model.model_kwargs.temperature=0.5`.
  - Warning: using `-c` drops the full default config, so always include the main config file.
  - [D] — [v2 migration guide](https://mini-swe-agent.com/latest/advanced/v2_migration/)
  - Batch inference is linked to the SWE-bench usage docs. [D] — [mini-SWE-agent GitHub](https://github.com/SWE-agent/mini-swe-agent)
  - The `-t` (task) and `-y` (yolo) flags were not on the fetched README. [U]
- smolagents: the `smolagent` CLI (general CodeAgent) and `webagent`. [D] — [smolagents GitHub](https://github.com/huggingface/smolagents)
- Aider `--message` / `--yes-always` / `--no-auto-commits`: [U] (from memory; not fetched).

### Gaps
- The exact pi print-mode flag spelling in the current version (`-p` vs `--print`) and the shape of its JSON output.
  The blog confirms `--print`.

## Q7. Maturity

### Takeaway
- **Aider**: the most adopted (~50.4K stars). Its release cadence has slowed; the latest numbered release is v0.86.1
  and the leaderboard was last updated Nov 2025.
- **smolagents**: ~30.8K stars.
- **Plandex**: ~15.9K stars, but Plandex Cloud is winding down (Oct 2025). The project is self-host only and its
  future is doubtful.
- **mini-SWE-agent**: ~10.5K stars, now at v2.
- **pi**: actively developed (npm v0.83.0 docs exist; 278 open issues and 50 open PRs).

### Cited Findings
- Aider: 50.4K stars, 5.2K forks, 13,138 commits. [D] — [Aider GitHub](https://github.com/Aider-AI/aider). Latest numbered
  release v0.86.1; the page gives no dates. [D] — [Aider HISTORY](https://aider.chat/HISTORY.html). Leaderboard last updated
  November 20, 2025. [D] — [Aider leaderboards](https://aider.chat/docs/leaderboards/). The v0.86.1 date of about Aug 2025 is
  [U].
- mini-SWE-agent: 10.5K stars, 1.4K forks, "mini-swe-agent v2". SWE-bench Verified ">74%" (with a frontier model).
  [D] — [mini-SWE-agent GitHub](https://github.com/SWE-agent/mini-swe-agent)
- pi: 278 open issues and 50 open PRs; star count not shown on the fetched page. [D] — [pi README](https://github.com/badlogic/pi-mono/tree/main/packages/coding-agent). The npm
  package version 0.83.0 exists. [D] — [unpkg pi 0.83.0](https://app.unpkg.com/@earendil-works/pi-coding-agent@0.83.0/files/docs/llama-cpp.md)
- Plandex: 15.9K stars, 1,483 commits; "Winding down as of 10/3/2025 and no longer accepting new users" (Cloud). [D] — [Plandex GitHub](https://github.com/plandex-ai/plandex)
- smolagents: 30.8K stars, 3.3K forks. [D] — [smolagents GitHub](https://github.com/huggingface/smolagents)

### Gaps
- Release dates and cadence for all five: GitHub release sections did not render in the fetch, and npm returned 403.

## Q8. Evidence with small / quantized local models and 32-64K context

### Takeaway
The hard numbers come from Aider and from little-coder (pi):
- **Quantization**: on Aider's benchmark, Qwen2.5-Coder-32B lost little to quantization (q4_K_M 66.9%, q2_K 61.7%,
  BF16 ~72%). It collapsed when the context was too small (2K context: 51.9%, and only 46.2% well-formed edits).
- **Model size**: Aider polyglot is brutal for small models: Qwen3 32B scores 40.0% and gemma-3-27b 4.9%.
- **pi**: a pi-based harness tuned for small models (little-coder) raised Qwen3.5-9B from 19.11% (vanilla Aider) to
  45.56% on Aider Polyglot.

Small 2-bit models are the risky case. The main failure modes are malformed tool calls, looping, whole-file rewrites,
and context overflow.

### Cited Findings
- **Aider quantization study** (Qwen2.5-Coder-32B-Instruct, single runs, ±1-2%):

  | Setup | Score | Well-formed edits |
  |---|---|---|
  | BF16 (Deepinfra) | 72.2% | 94.7% |
  | mlx 4-bit | 72.2% | 88.7% |
  | Ollama q4_K_M (8K+ context) | 66.9% | 94.0% |
  | Ollama q2_K (8K+ context) | 61.7% | 91.7% |
  | Ollama fp16 at 2K default context | 51.9% | 46.2% |

  Aider sets Ollama's context to 8K by default since v0.65.0. [D] — [Aider quantization post](https://aider.chat/2024/11/21/quantization.html).
  Whether this used the older Python "code editing" benchmark rather than polyglot is [U].
- **Aider polyglot leaderboard**, open-weight models:

  | Model | Score | Edit format |
  |---|---|---|
  | DeepSeek-V3.2-Exp Reasoner | 74.2% | diff |
  | Qwen3 235B A22B | 59.6% | diff |
  | gpt-oss-120b (high) | 41.8% | diff |
  | Qwen3 32B | 40.0% | diff |
  | QwQ-32B | 20.9% | diff |
  | Qwen2.5-Coder-32B | 16.4% | whole |
  | gemma-3-27b-it | 4.9% | whole |

  Quantization is not discussed on the leaderboard page. [D] — [Aider leaderboards](https://aider.chat/docs/leaderboards/)
- **little-coder (pi-based)**: all runs on a laptop with i9-14900HX, 32 GB RAM and an 8 GB RTX 5070 Laptop GPU, using
  llama.cpp and Ollama. [D] — [little-coder README](https://raw.githubusercontent.com/itayinbarr/little-coder/main/README.md)

  | Benchmark | Model | Result |
  |---|---|---|
  | Aider Polyglot | Qwen3.5-9B | 45.56% (vanilla Aider baseline 19.11%) |
  | Aider Polyglot | Qwen3.6-35B-A3B | 78.67% |
  | Terminal-Bench 2.0 | Qwen3.6-35B-A3B | 24.6% |
  | Terminal-Bench 2.0 | Qwen3.5-9B | 9.2% |
  | GAIA validation | Qwen3.6-35B-A3B | 40.0% |

  The problems it targets are, in effect, the small-model failure list: malformed tool calls (it repairs them),
  empty, hallucinated or looping replies, whole-file rewrites, edits made without reading the file, context overflow
  before compaction, and prompt-cache invalidation. [D] — same
- **Armin Ronacher on pi with a local model** (DeepSeek V4 Flash via ds4.c on a 128 GB Mac):
  - Most local servers don't stream tool-call parameters, so edits appear only after the call finishes.
  - With slow output, users can't tell a dead connection from a long gap, so timeouts must be raised.
  - Results depend on many server details: chat-template rendering, reasoning-token handling, tool-call format
    translation, context-window accuracy and KV cache behaviour.
  - [D; post date not shown, URL path suggests 2026-05-08] — [lucumr local models](https://lucumr.pocoo.org/2026/5/8/local-models.md)
- KDnuggets: a 9B model (Qwythos) driven through pi plus llama.cpp built a single-file HTML game and a Python CLI.
  Anecdotal. [U: search snippet only] — [KDnuggets](https://kdnuggets.com/run-the-mythos-enhanced-coding-model-locally-with-llama-cpp-and-pi)
- Hugging Face Hub docs describe running pi (and other agents) against local llama.cpp. [U: search snippet only] — [HF agents-local](https://huggingface.co/docs/hub/agents-local)
- mini-SWE-agent with small open models: no figures were found in this session. [gap]

### Inferences
- The Aider data show that correct context sizing matters more than quantization down to q2_K, for a 32B dense model.
  At 2-bit, Inkling 2 Mini likely degrades more, because smaller models are more quantization-sensitive. Expect
  malformed edits and tool calls. Format-light modes (Aider `/ask`, mini-SWE-agent text mode) reduce that surface.
- Using one tool (bash) like mini-SWE-agent, or 4 tools with a <1K prompt like pi, is the best fit for a 2-bit
  model's limited instruction-following. little-coder's results suggest pi's small default harness still needs
  small-model scaffolding (parse repair, read trimming, loop detection) to reach good scores.
- For the target task (a bug review over a 6.4K-line repo):
  - Aider `/ask` with an enlarged repo map is the lowest-risk baseline.
  - pi (or little-coder) is the best native-tool-calling candidate. With 64K context, set `contextWindow` and consider
    lowering `reserveTokens`.
  - mini-SWE-agent (textbased) is the simplest controlled evaluation harness.
  - smolagents has no coding or repo tools and would have to be built out.
  - Plandex is heavy and its future is uncertain.

### Gaps
- No public results were found for Inkling 2 Mini, or any 2-bit sub-10B model, in any of these agents.
- No mini-SWE-agent SWE-bench bash-only numbers for small open models were retrieved (the SWE-bench bash-only
  leaderboard was not fetched).
- Plandex and smolagents reports with local models were not found within the tool budget.
- r/LocalLLaMA and HN threads were not reached; searching them is a recommended follow-up.
