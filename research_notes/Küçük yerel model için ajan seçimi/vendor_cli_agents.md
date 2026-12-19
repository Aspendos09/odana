# Vendor-published open-source CLI coding agents for a small local model (Inkling 2 Mini 2-bit, 64K ctx, llama.cpp-like server, Windows host + WSL workspace)

Research date: 2026-12-11. [D] = read on the cited page in this session; [U] = secondary / search-summary / not directly verified. Scope: Goose, Qwen Code, Gemini CLI, Codex CLI, Continue CLI (`cn`), Cline CLI.

## 1. Status, license, install, platform, maturity

### Takeaway
Two of the six are effectively dead for this use: Gemini CLI was retired by Google in favour of the closed-source Antigravity CLI (June 2026), and Continue was acquired by Cursor and its repo frozen (June/July 2026). The live, maintained candidates are Codex CLI, Qwen Code, Goose, and Cline CLI, all Apache-2.0.

### Cited Findings
- **Codex CLI**: Apache-2.0; ~138k stars; install `npm install -g @openai/codex`, `brew install --cask codex`, release binaries, curl script (Mac/Linux) and PowerShell script (Windows); Linux x86_64/arm64 binaries. [D] — [GitHub openai/codex](https://github.com/openai/codex)
- Codex: Windows install via `winget install --id OpenAI.Codex`; npm route for Linux/WSL. [D] — [Unsloth Codex docs](https://unsloth.ai/docs/basics/codex)
- Codex latest version 0.163.0 (15 Oct 2026) per a third-party ranking table. [U] — [llmconfigurator ranking](https://llmconfigurator.com/en/blog/best-agent-harness-for-local-llms)
- **Qwen Code**: Apache-2.0; ~31.3k stars, 3.6k forks; install via curl script (Linux/macOS), PowerShell `irm | iex` (Windows), `npm install -g @qwen-code/qwen-code@latest` (Node.js 22+), Homebrew; runs on Linux, macOS, Windows; also a Desktop app. [D] — [GitHub QwenLM/qwen-code](https://github.com/QwenLM/qwen-code)
- Qwen Code version 0.25.3, 19 Oct 2026. [U] — [llmconfigurator ranking](https://llmconfigurator.com/en/blog/best-agent-harness-for-local-llms)
- **Goose**: Apache-2.0; ~57.5k stars, 6.8k forks; repo now `aaif-goose/goose`, project is part of the Agentic AI Foundation (AAIF) at the Linux Foundation; CLI via `download_cli.sh` / `download_cli.ps1`, desktop app for macOS/Linux/Windows; Rust runtime. [D] — [GitHub aaif-goose/goose](https://github.com/block/goose)
- **Gemini CLI**: Apache-2.0; ~109.9k stars; README notice: free individual access and Google AI Pro/Ultra moved to Antigravity CLI on 18 June 2026; Gemini CLI now targets Code Assist Standard/Enterprise and "legacy paid API / Vertex keys". Weekly preview/stable and nightly release channels still described. [D] — [GitHub google-gemini/gemini-cli](https://github.com/google-gemini/gemini-cli)
- Google announced 19 May 2026 that Gemini CLI transitions to Antigravity CLI. [U] — [Google Developers Blog](https://developers.googleblog.com/an-important-update-transitioning-gemini-cli-to-antigravity-cli/); Antigravity CLI (`agy`) is a closed-source Go binary [U] — [The New Stack](https://thenewstack.io/gemini-cli-antigravity-replacement/); "Antigravity CLI isn't open source" [U] — [The Register](https://www.theregister.com/ai-ml/2026/05/20/bye-bye-gemini-cli-google-nudges-devs-toward-antigravity/5243605)
- **Continue / `cn`**: repo README says continuedev/continue is no longer actively maintained and read-only [U, via search summary] — [GitHub continuedev/continue](https://github.com/continuedev/continue); Cursor acquired Continue in June 2026, data-export deadline 15 July 2026 [U] — [DEV post](https://dev.to/leobaniak/cursor-acquires-continue-and-gives-its-users-a-july-15-export-deadline-5dkn); ranking lists Continue as "discontinued", last Open VSX release 2.1.0 on 19 Jun 2026, 36.3k stars [U] — [llmconfigurator ranking](https://llmconfigurator.com/en/blog/best-agent-harness-for-local-llms). `cn` still installable via `npm i -g @continuedev/cli` [U] — same search.
- **Cline CLI**: install `npm i -g cline`; auth via `cline auth`. [D] — [Cline CLI overview](https://docs.cline.bot/cline-cli/overview). Platforms listed: macOS, Linux, Windows [U] — [Cline CLI docs](https://docs.cline.bot/cline-cli). CLI 3.0.73 (17 Oct 2026), extension 4.1.25, Apache-2.0, 71.0k stars [U] — [llmconfigurator ranking](https://llmconfigurator.com/en/blog/best-agent-harness-for-local-llms). Third-party: Cline CLI 3.0.46 on Node.js 22 on Fedora [U] — [computingforgeeks](https://computingforgeeks.com/cline-cli-ai-coding-agent/)

### Inferences
- For a WSL workspace, all four live agents install natively inside WSL (npm/curl script/binary), so the agent runs next to the repo and calls the Windows server over the network. (Note from project DEV_WORKFLOW: WSL may not reach a Windows-bound server; check binding — this is the owner's own pitfall, not from sources.)
- Gemini CLI and Continue should be dropped from consideration for long-term use (frozen/retired upstream); forks exist but are out of scope.

### Gaps
- Exact last-release dates for Goose and Gemini CLI (GitHub Releases section did not render).
- Whether Continue repo is formally "archived" on GitHub (sources disagree).

## 2. Local OpenAI-compatible endpoint with arbitrary model; tool-calling mode

### Takeaway
Qwen Code, Goose, Cline CLI and `cn` accept a Chat Completions endpoint directly. Codex CLI no longer speaks Chat Completions at all: it requires `wire_api = "responses"`, so the local server must implement `/v1/responses` (llama.cpp has one, with known Codex tool-payload incompatibilities). Gemini CLI has no native non-Google model support; only via a Gemini-API-compatible proxy (LiteLLM) or forks.

### Cited Findings
- **Codex**: `model_providers.<id>` with `base_url`; `wire_api`: "The only supported value is `responses`"; built-in IDs `openai`, `ollama`, `lmstudio` reserved; `oss_provider` (`lmstudio | ollama`) sets default for `--oss`. [D] — [Codex config reference](https://learn.chatgpt.com/docs/config-file/config-reference)
- Codex refuses to start with `wire_api = "chat"`; Unsloth example for llama-server: `[model_providers.llama_cpp] base_url="http://localhost:8001/v1" wire_api="responses"`, run `codex --oss llama_cpp`; use `--jinja` for tool calling; suggests disabling thinking for agentic coding. [D] — [Unsloth Codex docs](https://unsloth.ai/docs/basics/codex)
- Chat wire removal reported in Codex 0.84.0; earlier deprecation notice said hard error from Feb 2026. [U] — [Codex discussion #7782](https://github.zerozr99.workers.dev/openai/codex/discussions/7782), [Jan issue #7413](https://github.com/janhq/jan/issues/7413)
- Guide: Codex ≥0.134.0 + llama-server build with Responses support; `requires_openai_auth = false`; llama-server `--jinja --ctx-size 32768 --parallel 1`; "repository work also requires compatible tool support in both the server and model". [D] — [simplified.guide Codex+llama.cpp](https://www.simplified.guide/codex/llama-cpp-model-use)
- llama-server `/v1/responses` converts Responses → Chat Completions internally [U] — [llama.cpp PR overview](https://app.semanticdiff.com/gh/ggml-org/llama.cpp/pull/21174/overview); Apr 2026 Unsloth issue: Codex v0.123.0 `/v1/responses` tool payload rejected by llama.cpp (tool type must be "function"), fixed with a small proxy [U] — [unsloth issue 5141 mirror](https://www.goodfirstissue.org/unslothai/unsloth/issues/5141); PR #21174 "improve Responses API compliance and Codex CLI compatibility" was open at search time [U].
- **Qwen Code**: supports OpenAI, Anthropic, Gemini, Qwen APIs plus local (Ollama/vLLM) with runtime switching. [D] — [GitHub QwenLM/qwen-code](https://github.com/QwenLM/qwen-code). `modelProviders.openai` covers "local inference servers like vLLM/Ollama" with custom `baseUrl` (e.g. `http://localhost:1234/v1`), in `~/.qwen/settings.json`; env `OPENAI_BASE_URL`/`OPENAI_API_KEY`/`OPENAI_MODEL`. [U] — [Qwen Code Model Providers](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/model-providers/), [llmconfigurator](https://llmconfigurator.com/en/blog/best-agent-harness-for-local-llms)
- Qwen Code also lists Anthropic API support [D] — [GitHub](https://github.com/QwenLM/qwen-code) (relevant: odana serves /v1/messages too).
- **Goose**: >85 providers; can embed llama.cpp in-process ("goose now embeds llama.cpp directly into its runtime", 24 Apr 2026). [D] — [Goose blog](https://goose-docs.ai/blog/2026/04/24/use-goose-with-built-in-local-inference). Native tool calling expected; for models emitting text tool calls Goose has an experimental **tool shim** (`GOOSE_TOOLSHIM=true`, interpreter backend `ollama`/`local`/`llama.cpp`, default interpreter `mistral-nemo`) — needs a second model. Shim recommended when "an OpenAI-compatible provider routes to models that mix `<think>` tags with tool calls". [D] — [Goose tool shim](https://goose-docs.ai/docs/guides/tool-shim). Emulated (non-native) models "limited to shell-command workflows". [D] — [Goose blog](https://goose-docs.ai/blog/2026/04/24/use-goose-with-built-in-local-inference)
- **Gemini CLI**: README lists only Google OAuth, `GEMINI_API_KEY`, Vertex AI; no OpenAI-compatible/local option. [D] — [GitHub gemini-cli](https://github.com/google-gemini/gemini-cli). Workaround: LiteLLM proxy exposing Gemini-API endpoints, `GOOGLE_GEMINI_BASE_URL` pointed at it; base URL not passed into sandbox (issue #2168), so run `--sandbox=false`; model's chat template must support tools. [U] — [DEV: Gemini CLI with local LLM](https://dev.to/polar3130/using-gemini-cli-with-a-local-llm-5f5l), [LiteLLM tutorial](https://docs.litellm.ai/docs/tutorials/litellm_gemini_cli)
- **Continue `cn`**: uses the same `config.yaml` as Continue; `provider: llama.cpp` with `apiBase: http://localhost:8080`, or `provider: openai` with `/v1` apiBase; select with `--config`. [U] — [Continue llama.cpp provider](https://docs.continue.dev/customize/model-providers/more/llamacpp), [LLM Gateway guide](https://docs.llmgateway.io/guides/continue). Needs `capabilities: [tool_use]` or "System Message tools" (text) fallback. [U] — [llmconfigurator](https://llmconfigurator.com/en/blog/best-agent-harness-for-local-llms)
- **Cline CLI**: `-P/--provider`, `-m`, `-k`; `cline auth -b/--baseurl <url>`; `cline local --runtime ollama|lmstudio` (set server URL with `U`); "openai-compatible" not named on the reference page. [D] — [Cline CLI reference](https://docs.cline.bot/cli/cli-reference.md). Cline docs say local models need tool-capable models. [U] — [llmconfigurator](https://llmconfigurator.com/en/blog/best-agent-harness-for-local-llms)

### Inferences
- odana's Chat Completions + native tool calling path fits Qwen Code, Goose, Cline, `cn` directly. Codex needs odana to implement `/v1/responses` (or a proxy). Gemini CLI would need a Gemini-API shim — not worth it.
- Qwen Code's Anthropic provider could also target odana's `/v1/messages`.

### Gaps
- Whether Cline CLI has an explicit "openai-compatible" provider ID in 3.x (extension has one; CLI page did not show it).
- Current state of llama.cpp PR #21174.

## 3. System prompt + tool schema size; can tools be disabled

### Takeaway
Measured numbers exist only for Codex (~8.5K minimal, ~18–25K with MCP/skills) and Gemini CLI (~10–13K). Cline has a "Compact Prompt" (claimed −90%). Codex can disable shell and multi-agent tools via feature flags and replace the whole system prompt via `model_instructions_file`; Goose loads extensions per run.

### Cited Findings
- Codex v0.114.0 minimal session ~8,497 input tokens (system prompt + tools + trivial message), ~10,140 with `multi_agent`; full GPT-5.1 prompt ~6,000 tokens, compact variants ~1,700–1,900; `apply_patch` instructions ~800. Gemini CLI assembled prompt ~5–6K, initial payload ~10–13K (13,055 tokens for two trivial queries, gemini-cli issue #3784). Pi <1,000 tokens. Estimates, single author. [D] — [Vaughan, System prompts compared (19 Apr 2026)](https://codex.danielvaughan.com/2026/04/19/system-prompts-compared-codex-gemini-claude-code/)
- Codex ~25,450 tokens default, ~18,415 minimal (v0.121.0) incl. ~17,000 MCP schema tokens. [U, single source] — [llmconfigurator](https://llmconfigurator.com/en/blog/best-agent-harness-for-local-llms). Community claims of ~27K overhead / "context too small" at 32K with Ollama. [U] — search summary citing [Ollama Codex docs](https://docs.ollama.com/integrations/codex)
- Codex toggles: `features.shell_tool` (default on), `features.multi_agent` (default on, `spawn_agent`/`wait_agent`), top-level `web_search`; `model_instructions_file` replaces built-in instructions; `compact_prompt` overrides the compaction prompt; per-MCP-tool `output_token_limit`. [D] — [Codex config reference](https://learn.chatgpt.com/docs/config-file/config-reference)
- Cline "Compact Prompt" reduces prompt size by 90%; recommended for local models; turns off MCP and Focus Chain. [U] — [Cline LM Studio docs](https://docs.cline.bot/running-models-locally/lm-studio), [llmconfigurator](https://llmconfigurator.com/en/blog/best-agent-harness-for-local-llms)
- Goose: extensions are loaded per run (`--with-builtin`, `--with-extension` ...). [D] — [Goose running tasks](https://goose-docs.ai/docs/guides/running-tasks). Goose blog recommends "Code Mode" to reduce token usage. [D] — [Goose blog](https://goose-docs.ai/blog/2026/04/24/use-goose-with-built-in-local-inference)
- Qwen Code: `model.maxToolCalls`, `model.maxToolCallsPerTurn` exist. [D] — [Qwen Code settings.md](https://raw.githubusercontent.com/QwenLM/qwen-code/main/docs/users/configuration/settings.md)

### Inferences
- With a 64K window, Codex's ~8.5–10K base is acceptable only if MCP/skills are off; Gemini-like ~10–13K is similar. The owner can measure exactly by logging prompt token counts on odana's server for the first request of each agent — the most reliable number for this setup.

### Gaps
- No published numbers for Qwen Code, Goose, `cn`, Cline CLI base prompt sizes. Qwen Code `tools.exclude`/`tools.core` keys not confirmed in the parts of settings.md read.

## 4. Context management (compaction, pruning, read caps, subagents, rule files)

### Takeaway
All live agents have auto-compaction: Goose (80% or 225K, summarizes old tool outputs in background, headless auto-summarizes), Qwen Code (internal 0.85 threshold, `context.autoCompactThreshold`), Codex (`model_auto_compact_token_limit`, `model_context_window`, `compact_prompt`), Cline CLI (`--compaction agentic|basic|off`). Setting the context window explicitly is essential for an unknown local model.

### Cited Findings
- **Goose**: auto-compaction at `min(GOOSE_AUTO_COMPACT_THRESHOLD × ctx, GOOSE_AUTO_COMPACT_TOKEN_LIMIT)`, defaults 80% / 225,000; 0.0 disables; trigger not a hard max. `GOOSE_CONTEXT_STRATEGY` summarize/truncate/clear/prompt; headless `goose run` auto-summarizes. Older tool outputs summarized in background, recent kept (`GOOSE_TOOL_CALL_CUTOFF`). `GOOSE_CONTEXT_LIMIT` env overrides detected limit (global default 128,000). `GOOSE_MAX_TURNS` default 1000. [D] — [Goose smart context management](https://goose-docs.ai/docs/guides/sessions/smart-context-management)
- Goose: too-short context (Ollama 4096 default) makes it ignore extensions/.goosehints; recommends `OLLAMA_CONTEXT_LENGTH=32768`. [U] — search summary of [Goose Ollama docs](https://goose-docs.ai/docs/experimental/ollama). `.goosehints` and `AGENTS.md` present in repo root. [D] — [GitHub goose](https://github.com/block/goose)
- **Qwen Code**: `model.chatCompression.contextPercentageThreshold` removed → `context.autoCompactThreshold` (default internal 0.85, range (0,1]); `maxRecentFilesToRetain` 5; `model.generationConfig.contextWindowSize` overrides assumed window (per provider `generationConfig`); `model.sessionTokenLimit` -1; `context.fileName` string/array; respects .gitignore/.qwenignore. [D] — [Qwen Code settings.md](https://raw.githubusercontent.com/QwenLM/qwen-code/main/docs/users/configuration/settings.md). Loads `QWEN.md` and `AGENTS.md` at session start ("Auto-Memory"). [D] — [GitHub](https://github.com/QwenLM/qwen-code)
- Qwen Code issue #5760: compression sends a summarized history that is a different token sequence, invalidating llama-server prompt cache; proposes KV slot save. [U] — [qwen-code #5760](https://github.com/QwenLM/qwen-code/issues/5760)
- **Codex**: `model_context_window`, `model_auto_compact_token_limit` (unset → model defaults), `compact_prompt`, `project_doc_max_bytes` for AGENTS.md; subagents via `multi_agent`. [D] — [Codex config reference](https://learn.chatgpt.com/docs/config-file/config-reference). AGENTS.md loaded hierarchically root→leaf. [D] — [Vaughan](https://codex.danielvaughan.com/2026/04/19/system-prompts-compared-codex-gemini-claude-code/)
- **Gemini CLI**: GEMINI.md context (project > extension > global); checkpointing, token caching. [D] — [GitHub](https://github.com/google-gemini/gemini-cli), [Vaughan](https://codex.danielvaughan.com/2026/04/19/system-prompts-compared-codex-gemini-claude-code/)
- **Cline CLI**: `--compaction agentic|basic|off` (default agentic); `.cline/` project folder with `rules/`, `skills/`, `hooks/`, `agents/`; global `~/.cline/`. [D] — [Cline CLI reference](https://docs.cline.bot/cli/cli-reference.md). Local-model advice: compact prompt, focused tasks, new task when context grows. [U] — [Cline local models overview](https://docs.cline.bot/running-models-locally/overview)

### Inferences
- For a 64K window: Codex `model_context_window=65536` + `model_auto_compact_token_limit≈50000`; Qwen Code `contextWindowSize=65536` (+ optional `autoCompactThreshold`); Goose `GOOSE_CONTEXT_LIMIT` only affects display per docs — compaction uses detected window, so verify Goose detects 64K from the provider.
- Compaction rewriting history defeats odana prefix caching (same as #5760) — expect a full re-prefill after each compaction.

### Gaps
- Read caps (max lines per file read) for each agent not found. Qwen Code tool-output truncation keys not reached in settings.md.

## 5. Shell execution and sandboxing

### Takeaway
All run shell commands as their own subprocess (no editor shell integration). Codex and Qwen Code have Linux sandboxes (Codex `sandbox_mode`; Qwen Code bwrap/landlock).

### Cited Findings
- Codex `sandbox_mode` = `read-only | workspace-write | danger-full-access`. [D] — [Codex config reference](https://learn.chatgpt.com/docs/config-file/config-reference)
- Qwen Code `tools.executionSandbox` (Linux, operator-only): filesystem read-only/workspace-write, network open/closed, backend auto/bwrap/landlock; `ui.shellOutputMaxLines` default 5 (display only). [D] — [Qwen Code settings.md](https://raw.githubusercontent.com/QwenLM/qwen-code/main/docs/users/configuration/settings.md)
- Gemini CLI sandboxing listed; base URL not forwarded into sandbox. [D]/[U] — [GitHub](https://github.com/google-gemini/gemini-cli), [DEV](https://dev.to/polar3130/using-gemini-cli-with-a-local-llm-5f5l)
- Cline CLI: `.clineignore`-style hook to restrict commands; `CLINE_TRUST_WORKSPACE=1` for non-interactive runs in untrusted folders. [D] — [Cline CLI overview](https://docs.cline.bot/cline-cli/overview), [CLI reference](https://docs.cline.bot/cli/cli-reference.md)

### Gaps
- Goose and Cline CLI shell implementation details (pty vs pipe, timeouts) not found in docs read.

## 6. Non-interactive / scripted mode

### Takeaway
All have one: `codex exec` [U], `qwen -p`, `goose run -t ... --output-format json`, `cline "prompt" --json` (auto-approve by default), `cn -p`, `gemini -p --output-format json`.

### Cited Findings
- Qwen Code `qwen -p "..."` for scripts/CI. [D] — [GitHub](https://github.com/QwenLM/qwen-code); `output.format` text/json/stream-json; `--max-tool-calls` exit code 55. [D] — [settings.md](https://raw.githubusercontent.com/QwenLM/qwen-code/main/docs/users/configuration/settings.md)
- Goose `goose run -t "..."` / `-i file|-`, `--no-session`, `--provider`, `--model`, `--with-builtin`, `--output-format json|stream-json`; exits when done. [D] — [Goose running tasks](https://goose-docs.ai/docs/guides/running-tasks); `--max-turns`. [D] — [Goose context mgmt](https://goose-docs.ai/docs/guides/sessions/smart-context-management)
- Cline: prompt runs in yolo by default (`--auto-approve true`), `--json` NDJSON with `run_result`, `-t/--timeout`, `--retries`, `-p/--plan`, `-c/--cwd`. [D] — [Cline CLI reference](https://docs.cline.bot/cli/cli-reference.md)
- `cn -p "..."` runs to completion, prints to stdout; `--config` file. [U] — [Continue headless docs](https://docs.continue.dev/cli/headless-mode)
- Gemini `-p`, `--output-format json|stream-json`. [D] — [GitHub](https://github.com/google-gemini/gemini-cli)
- Codex: `codex --profile llamacpp "..."` example [D] — [simplified.guide](https://www.simplified.guide/codex/llama-cpp-model-use); `codex exec` not verified this session [U].

## 7. Evidence with small/quantized local models and 32–64K context

### Takeaway
Evidence is thin and mostly about 20–35B MoE models at Q4, not 2-bit minis. Codex/Ollama docs recommend ≥64K context; Goose warns local models often have weak tool calling; Cline recommends compact prompt and ~32K. A third-party Oct-2026 ranking puts Qwen Code #2 and Codex `--oss` #3 for local LLMs (OpenCode #1, not in scope).

### Cited Findings
- Ollama recommends ≥64K context for Codex. [U] — [Ollama Codex docs](https://docs.ollama.com/integrations/codex)
- Ranking (Oct 2026): 1 OpenCode, 2 Qwen Code, 3 Codex `--oss`, 4 Cline; Goose unranked; Continue discontinued; Raschka reported Qwen Code solved 4/5 tasks with Qwen3.6 35B-A3B and that Qwen3.6 "does actually perform better" in Codex. [U, community-reported] — [llmconfigurator](https://llmconfigurator.com/en/blog/best-agent-harness-for-local-llms)
- Goose: "Most locally-hosted models ... will need the shim"; Gemma 4 native tool calling "genuinely good"; tool calling is "the single biggest difference from the cloud experience"; most local models 4–8K ctx. [D] — [Goose tool shim](https://goose-docs.ai/docs/guides/tool-shim), [Goose blog](https://goose-docs.ai/blog/2026/04/24/use-goose-with-built-in-local-inference)
- Cline: 32K context at 32 GB recommended (Cline blog). [U] — [llmconfigurator](https://llmconfigurator.com/en/blog/best-agent-harness-for-local-llms)
- llama.cpp tool-call failures relevant to any agent: Qwen3-Coder-Next tool calls fail past ~40K tokens due to preamble/newline handling (#19513); 500 "failed to parse messages: Expected 'content'" replaying tool-call history (#12279); write tool "JSON parsing failed" (#19382). [U] — [llama.cpp #19513](https://github.com/ggml-org/llama.cpp/issues/19513), [#12279](https://github.com/ggml-org/llama.cpp/issues/12279), [#19382](https://github.com/ggml-org/llama.cpp/issues/19382)
- Qwen Code compaction vs llama-server cache: #5760. [U] — [qwen-code #5760](https://github.com/QwenLM/qwen-code/issues/5760)

### Inferences
- For a 2-bit mini model, the agent's prompt size and tool-call format robustness matter more than features. Ranking for this setup: (1) Qwen Code — Chat Completions native, explicit `contextWindowSize`, sandbox, `-p` JSON; (2) Cline CLI — compact prompt + `--compaction` + `--json`; (3) Goose — good headless and compaction, but tool shim needs a second model; (4) Codex — strong but requires `/v1/responses` on odana and ~8.5K+ base prompt; Gemini CLI and Continue excluded (retired/frozen).

### Gaps
- No found reports of any of these agents with a ~2-bit, <10B model at 64K; no r/LocalLLaMA or HN threads surfaced in searches (search engine returned none). Inkling 2 Mini-specific evidence: none found.
