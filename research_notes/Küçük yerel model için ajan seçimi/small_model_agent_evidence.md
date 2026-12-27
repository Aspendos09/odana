# Agentic coding with small, quantized local models in 32-64K context: cross-cutting evidence (as of 2026-12-11)

Marks: [D] = read on the cited page in this session (abstract, docs page or full text via fetch); [U] = from a search snippet, a secondary source, or not verified on the page itself.
Target scenario: Inkling 2 Mini, Unsloth UD-Q2_K_XL, 64K context, llama.cpp-like server, task "is there a bug in this repo?" over ~6,400 lines.

## 1. How much does the harness matter for the same (open) model? Which harnesses do best with local models?

### Takeaway
The harness can move pass rate by about as much as switching models, but 2026 controlled studies show the effect is model-specific and often within rerun noise (2-8 points). The larger, more consistent effect is on **cost/tokens and failure type** (up to 40x tokens per solved task). For *small* local models, the one matched-model comparison found (little-coder vs. vanilla Aider on Qwen3.5-9B) shows a large gain from a harness tuned for small models (19.1% -> 45.6% Aider Polyglot).

### Cited Findings
- ICML 2026 "The Scaffold Effect in Coding Agents": Qwen 3.6 Plus and MiniMax M2.5 on Goose, OpenCode and OpenHands-SDK, 50-task stratified subset of Terminal-Bench Pro. Paired pass-rate gaps across harnesses within a model were 0-8 points; 95% CIs include zero for all but the largest gap. Harness choice caused **up to 40x difference in tokens consumed per solved task**. Each harness had a recurring failure fingerprint on both models: Goose = REASON failures, OpenHands-SDK = VERIFY and MAX_TURNS, OpenCode = idle-loop and TIME. [D] — [ICML 2026 virtual page](https://icml.cc/virtual/2026/82739)
- "What Does a Harness Buy? Tokens, Mostly" (arXiv 2610.04433): seven models x Claude Code, mini-SWE-agent, OpenCode, on SWE-bench Verified plus two other benchmarks, each rerun unchanged. No harness leads consistently across models; where bounded, the gap is 2-5 points and a harness swap changes about as many task outcomes as a rerun. OpenCode trails by 8-9 points on one model and leads by 14 on another. Cost differences range from <10% to 3-4x depending on model. The abstract does not say which models or whether small/open ones behave differently. [D] — [arXiv abs 2610.04433](https://arxiv.org/abs/2610.04433)
- Holding the model fixed and changing only the harness raised Terminal-Bench 2 pass@1 from 69.7% to 77.0% (paper arguing cross-paper comparisons need harness disclosure). [U, search snippet] — [arXiv 2605.23950](https://arxiv.org/html/2605.23950)
- Survey snippet: GPT-5.3-Codex 64.7% with Terminus 2 vs 78.4% with SageAgent; six harnesses over the same model pool span 23.8 points; SWE-bench Verified scaffold-only variation 11 points (GPT-5) and 15 points (Kimi K2 Thinking). [U, search snippets] — [arXiv 2606.20683](https://arxiv.org/pdf/2606.20683); [dev.to Focused Labs](https://dev.to/focused_dot_io/agent-benchmark-scores-are-measuring-the-harness-not-the-model-focused-labs-145l)
- ICML 2026 "How good is your harness?": gains from picking the best harness are comparable to those from picking the best LLM. [U, search snippet] — [ICML 2026](https://icml.cc/virtual/2026/68323)
- little-coder (harness for small local models, built on the pi agent): on matched Qwen3.5-9B, Aider Polyglot 45.56% (mean of two runs) vs vanilla Aider baseline 19.11%. Other results on an 8 GB RTX 5070 Laptop: Qwen3.6-35B-A3B (UD-Q4_K_M, llama.cpp) Aider Polyglot 78.67%, Terminal-Bench-Core v0.1.1 40.0%, Terminal-Bench 2.0 24.6% +/- 3.2; Qwen3.5-9B Q4_K_M Terminal-Bench 2.0 9.2% +/- 2.4. Self-reported by the project. [D] — [little-coder README](https://raw.githubusercontent.com/itayinbarr/little-coder/main/README.md)
- Practitioner roundups (2026, secondary): Pi ~49% and OpenCode ~45% in one usage tally; Aider described as the most mature terminal agent (architect/editor mode); Qwen 3.6 35B-A3B as the de facto local model; Devstral Small 2 (24B) fits a single 4090. Mostly blogs/aggregators, no direct r/LocalLLaMA threads found. [U] — [tomtunguz.com local coding models](https://tomtunguz.com/local-coding-models); [insiderllm guide](https://insiderllm.com/guides/best-local-coding-models-2026/); [dev.to running agents locally 2026](https://dev.to/dublecc/running-ai-coding-agents-locally-in-2026-what-actually-works-4ogl)
- The Hugging Face Inkling 2 Mini blog demos a browser agent built with the **Pi** harness and mentions integration with Pi via `llama serve` (OpenAI-compatible). [D] — [HF blog inkling2mini.md](https://raw.githubusercontent.com/huggingface/blog/main/inkling2mini.md)

### Inferences
- For a weak/2-bit model, harness differences in *robustness features* (tool-call repair, loop detection, read caps, small system prompt) probably matter more than the frontier-model harness rankings, which are within noise. The little-coder 19% -> 46% result is the only matched small-model datapoint and is self-reported.
- Large system prompts are costly on slow local prefill: Claude Code's ~13K-token opening prompt took ~4 minutes to prefill on a 16 GB Mac with Inkling 2 Mini Q2 (see section 3). A minimal harness (pi: ~1K-token system prompt, ~7K cold start) saves both context and time.
- OpenCode's "idle-loop" fingerprint is relevant to the owner's observed Inkling repetition loop; a harness with explicit loop detection is preferable.

### Gaps
- No controlled study found comparing harnesses on a *small quantized* open model (<=30B, <=4-bit) on Terminal-Bench or SWE-bench bash-only.
- No mini-SWE-agent bash-only leaderboard numbers for Inkling 2 Mini or small quantized models were collected.
- Aider polyglot leaderboard data for quantized local models was not fetched.

## 2. Context-engineering techniques for small-context agents

### Takeaway
Simple **observation masking** (replace old tool outputs with a placeholder, keep the last ~10 turns) matches or beats LLM summarization at about half the cost, and summarization lengthens trajectories by ~13-15%. Window size is scaffold-specific. Small-model harnesses add read caps, per-turn tool cards at the conversation tail, compaction at ~80%, loop detection and read-only sub-agents.

### Cited Findings
- "The Complexity Trap" (JetBrains Research, NeurIPS 2025 DL4C workshop, arXiv 2508.21433 v3), SWE-agent on SWE-bench Verified (500): observation masking keeps a rolling window of M = 10 turns; LLM-Summary summarizes N = 21 turns and keeps the last 10 (trigger at 31 turns). Solve rate / cost:
  - Qwen3-32B: raw 17.0% $1.12; masking 15.0% $0.55; summary 16.0% $0.50.
  - Qwen3-32B thinking: raw 23.0%; masking 24.6%; summary 24.8%.
  - Qwen3-Coder 480B: raw 53.4%; masking 54.8% (-52.7% cost); summary 53.8%.
  - Gemini 2.5 Flash: raw 32.8%; masking 35.6%; summary 36.0%.
  - Gemini 2.5 Flash thinking: raw 40.4%; masking 36.4%; summary 31.4% (both hurt).
  [D] — [arXiv 2508.21433v3 HTML](https://arxiv.org/html/2508.21433v3)
- Same paper: LLM-Summary lengthens trajectories (Gemini 2.5 Flash mean 52 turns vs 44 masking, +15%; Qwen3-Coder 480B +15% vs raw, +13% vs masking). Summary calls cost up to 7.2% of instance cost. Hybrid (masking W = 10 + summary at N = 43) gave +2.6 points over raw and 7% / 11% lower cost than masking / summary on Verified-50. In OpenHands, M = 10 "degraded masking performance drastically"; after retuning (M = 58 tested) it matched summary, so the window is scaffold-specific. [D] — [arXiv 2508.21433v3 HTML](https://arxiv.org/html/2508.21433v3)
- Observation tokens make up ~84% of an average SWE-agent turn. [U, search summary of the paper] — [arXiv 2508.21433](https://arxiv.org/abs/2508.21433)
- Note: the small model in that study (Qwen3-32B non-thinking) lost 2 points with masking (17.0 -> 15.0) while halving cost; for weak models masking is a cost win, not a quality win. [D, from the table above] — [arXiv 2508.21433v3](https://arxiv.org/html/2508.21433v3)
- little-coder design choices for small models: 4 tools (read, write, edit, bash) and ~1K-token system prompt (pi); per-turn "skill cards" injected at the **end** of the conversation to keep the cached prefix byte-identical; Write refuses to overwrite, Edit requires a prior Read; a Read that would overflow context is trimmed to the first 30 lines with a directive to search instead; parser repairs malformed tool calls (```tool blocks, `<tool_call>` tags, bare JSON); quality monitor detects empty, hallucinated and looping output and sends a correction; thinking tokens capped per turn with retry with thinking off; Terminal-Bench capped at 40 turns; compaction watchdog at 80% of window and pauses auto-compaction if it frees too little (avoids compaction loops); AGENTS.md/CLAUDE.md capped at 4000 chars; read-only `dispatch` sub-coders that cannot spawn further children. [D] — [little-coder README](https://raw.githubusercontent.com/itayinbarr/little-coder/main/README.md)
- Practitioner guidance: a small model with usable context beats a large model with cramped context; brute-forcing long context craters speed and reliability; start at `--ctx-size 32768`; agent loops that run out of context budget are a known failure mode. [U, aggregated blogs] — [dev.to running agents locally 2026](https://dev.to/dublecc/running-ai-coding-agents-locally-in-2026-what-actually-works-4ogl); [dev.to Qwen3-Coder-Next guide](https://dev.to/sienna/qwen3-coder-next-the-complete-2026-guide-to-running-powerful-ai-coding-agents-locally-1k95)
- "From Loops to Oops" (arXiv 2407.06071): under uncertainty, models fall back to repetition / degenerate text, and weaker models fall back more. [U, title/snippet only, not re-read] — [arXiv 2407.06071](https://arxiv.org/pdf/2407.06071)

### Inferences
- For "is there a bug in this ~6,400-line repo?" in 64K: the whole repo is roughly 60-80K tokens (assuming ~10-12 tokens/line), so it cannot sit in context at once. A per-file (or per-module) map-reduce review with fresh context per chunk, writing findings to a notes file, plus observation masking of old file reads, is the pattern best supported by the evidence (masking + read caps + sub-agents with fresh context). Summarization-based compaction is the weaker choice for a 2-bit model (extra calls, longer trajectories, and a summary written by a weak model).
- Loop detection is a must-have given the documented repetition fallback and OpenCode's idle-loop fingerprint.

### Gaps
- No paper found that measures repo maps (Aider-style) or structured note files specifically for small models.
- No direct evidence on plan-then-act for small models was gathered.

## 3. Quantization (weights and KV cache) and tool calling / long-context reliability; Inkling 2 Mini data

### Takeaway
4-bit weights usually keep headline scores but raise per-call tool errors; **2-bit is where agentic tool use collapses** in the only multi-model 2-bit study (scores fall 3.5-15x between 3-bit and 2-bit). Inkling 2 Mini UD-Q2_K_XL has mean KLD 0.0595 vs Q8 (91.6% same top token) vs 0.0174 for UD-Q3_K_XL and 0.0107 for UD-Q4_K_XL. One real Claude Code test of Inkling 2 Mini Q2 at 64K with q8_0 KV succeeded on 2/2 small tasks but missed an input-validation requirement and was very slow. KV q8_0 is near-lossless for Qwen but not for Gemma; q4_0 KV damage concentrates in long documents and tool calling.

### Cited Findings
**Weight quantization and agents**
- "Quantization Thresholds Replicate, Failure Modes Do Not" (arXiv 2609.32042), PolAgentBench (67 tasks), 3 models at 6 GGUF precisions Q8_0..Q2_K: all three collapse between 3-bit and 2-bit: Bielik-11B 0.716 -> 0.045, Bielik-Minitron-7B 0.463 -> 0.149, Llama-PLLuM-8B 0.224 -> 0.015 (McNemar p < 0.001 each). Failure modes at 2-bit differ: the 7B runs long (median 9.1K tokens, 4 steps); the 11B answers at step one with a confabulated final answer (37/64 failures). [D, abstract] — [arXiv abs 2609.32042](https://arxiv.org/abs/2609.32042)
- "Compression Breaks Discipline" (NeurIPS 2026): Qwen3-1.7B NF4 nearly tripled missed required tool calls on BFCL single-turn (6.0% -> 17.3%, p = 0.0001); Qwen3-4B no effect (7.3% both). Damage appears as loss of tool-calling discipline, not knowledge; validate 4-bit per checkpoint. [D] — [NeurIPS 2026 virtual page](https://neurips.cc/virtual/2026/171153)
- "Beyond Accuracy: How Quantization Affects Coding Agents" (arXiv 2611.02368, NeurIPS 2026 SLM-Agents workshop): BF16 vs 4-bit AWQ/GPTQ on Qwen2.5-Coder 7B/14B/32B and Devstral-Small-2507 (24B), OJBench, 3 seeds. No statistically significant final-accuracy drop, but behaviour shifts: Qwen-7B AWQ one-shot solves 17 -> 0 while loop-based solves 10 -> 25; all Qwen-32B solves used tools; Devstral rarely made a valid executor call; Devstral failures shifted toward wrong answers and timeouts. [D, abstract] — [arXiv abs 2611.02368](https://arxiv.org/abs/2611.02368)
- "Flat Score, Amplified Failures" (tau2-bench): final task score statistically equivalent, but 4-bit weights produced up to ~4.6x more out-of-list tool calls per call; the benchmark's retry allowance hides them. [U, search snippet] — [arXiv 2607.27275](https://arxiv.org/pdf/2607.27275)
- ACBench: 4-bit keeps workflow generation and tool use (1-3% drop) but real-world application accuracy drops 10-15%. [U, search snippet] — [arXiv 2505.19433](https://arxiv.org/html/2505.19433v2)

**KV cache quantization**
- KL vs f16 KV (Unsloth BF16 weights, ~250K tokens, 6 categories): q8_0 overall KL Gemma 4 31B 0.108, Gemma 4 26B-A4B (MoE) 0.377, Qwen 3.6 27B 0.024, Qwen 3.6 35B-A3B 0.039; q4_0: Gemma 26B-A4B 1.088 (68.0% top-1), Qwen 0.087-0.117. Qwen q4_0 damage concentrates in long documents (KL 0.581) and tool calling (0.086); Qwen q8_0 worst category long documents 0.142. Weight and KV errors stack. MoE amplified Gemma's sensitivity ~3.5x. [D] — [localbench substack](https://localbench.substack.com/p/kv-cache-quantization-benchmark)
- Counter-evidence: a positional-recall sweep found q4_0/q4_0 = bf16 within noise for verbatim single-hop recall (author says this test is weak at exposing KV-quant damage). [U] — [sanmai KV quant recall report](https://sanmai.github.io/slop/2026/06/10/kv-quant-recall-report.html)

**Inkling 2 Mini specifics**
- Unsloth: 26.4B total, 5.4B active MoE, looped transformer (layers 6-17 run 3x), 1M context, text+vision, Apache 2.0. UD-Q2_K_XL 9.14 GB, mean KLD vs UD-Q8_K_XL 0.0595, same top token 91.6%; UD-IQ2_XXS 0.0726 / 90.6%; UD-Q3_K_XL 13.63 GB 0.0174 / 96.3%; UD-Q4_K_M 16.61 GB 0.0108 / 97.9%; UD-Q4_K_XL 17.63 GB 0.0107 / 98.0% (the recommended quant). Memory: 2-bit 10-11 GB, 3-bit 13-15 GB, 4-bit 17-18 GB. Q8_0 KV costs ~3-7% decode speed and gives "2x more context". Needs a build with looped-layer support and per-expert NVFP4 scales. Page has no tool-calling or agent guidance. [D] — [Unsloth Inkling 2 Mini docs](https://unsloth.ai/docs/models/inkling-2-mini)
- Conflict: the Hugging Face blog says ~26B total, **3B** active (8 of 128 experts), 24 physical layers with 12 middle layers looped 3x (48 logical layers), 5 of every 6 layers sliding-window (<=1,024 tokens) + 1 full-attention, 24 Q heads / 8 KV heads; Unsloth says 5.4B active. [D both] — [HF blog](https://raw.githubusercontent.com/huggingface/blog/main/inkling2mini.md); [Unsloth](https://unsloth.ai/docs/models/inkling-2-mini)
- Vendor benchmarks (Thinking Machines, via Unsloth): SWE-bench Verified 79.2% (Qwen3.8-27B 77.8%), DeepSWE v1.1 48.2% (42.2%), Terminal Bench v2.1 71.6% (73.0%), LongBench v2 66.9% (52.3%). These are full-precision vendor numbers. [D] — [Unsloth Inkling 2 Mini docs](https://unsloth.ai/docs/models/inkling-2-mini)
- HF blog: tool calling via the chat template `tools` argument returning `tool_calls`; thinking controlled by `reasoning_effort` (none 0.0 ... high 0.9 default ... max 0.99). [D] — [HF blog](https://raw.githubusercontent.com/huggingface/blog/main/inkling2mini.md)
- Mainline llama.cpp without the looped-layer fix: gibberish, PPL 28.40 vs 2.91 with the fix (PR number differs between sources). [U, search snippet] — [search result summary; see Unsloth docs](https://unsloth.ai/docs/models/inkling-2-mini)
- Real agent test (bestagent.dev): Mac mini M4 16 GB, Unsloth UD-Q2_K_XL (9.1 GB) in Ollama 0.40.18, **Claude Code** with local model in all slots, 64K context, flash attention, q8_0 KV, batch 128. Results: 20-file edit task 2/2 correct (10.3 and 17.5 min); feature + tests task 2/2 passed tests (58 min to pass, 109 min total) but both accepted an empty `--max-per-source` value that should have been rejected. 44,741 output tokens in one run, ~90% reasoning; one turn took 10 minutes. No tool-calling errors or loops reported; peak context 49,648 tokens. Claude Code's ~13K-token opening prompt took ~4 min to prefill (~50-68 tok/s prefill, ~10 tok/s decode). At default batch 512 everything fell to CPU (0.64 tok/s). [D] — [bestagent.dev test](https://bestagent.dev/inkling-2-mini-16gb-mac-claude-code-tested-2026)

**Comparison with other small coding models at ~12 GB VRAM**
- Qwen3.5-9B Q4_K_M with little-coder: Terminal-Bench 2.0 9.2%; Qwen3.6-35B-A3B UD-Q4_K_M (partly offloaded on 8 GB VRAM): 24.6%. [D] — [little-coder README](https://raw.githubusercontent.com/itayinbarr/little-coder/main/README.md)
- Practitioner picks: Qwen 3.6 35B-A3B (runs on 16 GB), 27B dense for tool-using agents, Devstral Small 2 24B; Qwen3-Coder-Next default 256K context may OOM, start at 32K. [U] — [insiderllm](https://insiderllm.com/guides/best-local-coding-models-2026/); [dev.to Qwen3-Coder-Next](https://dev.to/sienna/qwen3-coder-next-the-complete-2026-guide-to-running-powerful-ai-coding-agents-locally-1k95)

### Inferences
- The only multi-model 2-bit agentic study shows a sharp cliff between 3-bit and 2-bit, and its 2-bit failure mode "confident final answer at step one" is exactly the risk for a bug-hunting task (false "no bug"/confabulated bug). Inkling 2 Mini's UD-Q2_K_XL KLD (0.0595) is ~3.4x UD-Q3_K_XL's (0.0174); if 12 GB VRAM + system RAM allows partial offload, UD-Q3_K_XL (13.6 GB) is the safer floor for agent work. Unsloth's dynamic quants keep sensitive layers at higher precision, so the generic Q2_K cliff may be milder — unmeasured.
- Stacking 2-bit weights with q8_0 KV adds a second error source; for Inkling (sliding-window on 5/6 layers, so full-attention KV is small) the KV memory saving at 64K is modest, so f16 KV may be affordable — check before quantizing KV.
- Reasoning dominates time: ~90% of output tokens were reasoning in the Inkling Q2 test; lowering `reasoning_effort` (e.g. low/medium) per agent turn is a lever, but its effect on accuracy is unmeasured.

### Gaps
- No published agentic benchmark of Inkling 2 Mini at 2-bit or 3-bit (tool-call validity, Terminal-Bench, SWE-bench).
- No community report of Inkling 2 Mini Q2 with OpenCode / Pi / Aider on llama-server was found.
- No head-to-head of Inkling 2 Mini vs Qwen3.5 9B / Qwen3-Coder 30B-A3B / Devstral Small / GLM / gpt-oss-20b at matched VRAM for agent use.
- KV-quant sensitivity for Inkling (MoE + looped layers) is unknown; Gemma MoE shows MoE can amplify it.

## 4. Sampling settings for tool calling with small models

### Takeaway
Evidence is thin. Inkling 2 Mini's vendor/Unsloth setting is temp 1.0, top-p 1.0, top-k 0, min-p 0.0. Generic evidence favors greedy/low temperature for single-attempt tool calls and sampling only with multiple candidates + selection; no BFCL study isolating temperature was found.

### Cited Findings
- Unsloth recommended for Inkling 2 Mini: temperature 1.0, top-p 1.0, top-k 0, min-p 0.0; llama-server example `--ctx-size 32768 --n-gpu-layers 99 --parallel 1 --jinja`. [D] (flags `--jinja` and ctx from search snippet [U]) — [Unsloth Inkling 2 Mini docs](https://unsloth.ai/docs/models/inkling-2-mini)
- The bestagent.dev Q2 test does not report sampling overrides (used Ollama defaults with the model's template). [D, nothing stated] — [bestagent.dev](https://bestagent.dev/inkling-2-mini-16gb-mac-claude-code-tested-2026)
- ToolRM: best-of-n sampling + 14B reward-model reranking raised Qwen3-0.6B tool-call accuracy 39.5% -> 64.38%; gains modest for 32B+. [U, snippet] — [arXiv 2509.11963](https://arxiv.org/pdf/2509.11963)
- Lower temperature performs better when only one evaluation is allowed; higher temperature helps with multiple samples (code study). [U, snippet] — [arXiv 2506.07295](https://arxiv.org/pdf/2506.07295v1)
- The "Compression Breaks Discipline" study used greedy decoding throughout. [D] — [NeurIPS 2026](https://neurips.cc/virtual/2026/171153)
- Under uncertainty models fall into repetition loops (relevant to repeat penalty / loop guard choices). [U] — [arXiv 2407.06071](https://arxiv.org/pdf/2407.06071)

### Inferences
- Reasonable starting point: keep the vendor setting (temp 1.0, min_p 0) for reasoning, since thinking models are often tuned for it, but consider a lower temperature (0.6-0.7) or a small min_p (0.05) at 2-bit, where the distribution is noisier (91.6% top-token agreement means ~1 in 12 tokens differs from Q8 at greedy). This is an untested hypothesis; it should be measured on the owner's task.
- Server-side tool-call grammar/constrained decoding (llama.cpp `--jinja` with tool-call parsing) plus harness-side repair of malformed calls are the more evidence-backed guards than temperature tuning.

### Gaps
- No controlled study of temperature/min_p on tool-call validity for small quantized models.
- No Inkling-specific sampling guidance for tool calls (vs. chat) was found in the model docs read.

## 5. Practitioner consensus (2026)

### Takeaway
Secondary sources converge on Pi or OpenCode as the most-used local harnesses, Aider as the mature option, Qwen 3.6 35B-A3B as the default model, 32K start context, and "small harness + usable context" over "big model + cramped context". No direct r/LocalLLaMA or HN thread was read; treat as [U].

### Cited Findings
- Pi ~49%, OpenCode ~45% in one usage tally; Aider most mature terminal agent; Aider best for local models at 32B+. [U] — [tomtunguz.com](https://tomtunguz.com/local-coding-models); [dev.to Open Interpreter vs Aider vs Claude Code local 2026](https://dev.to/jovan_chan_9500711396d4e6/open-interpreter-vs-aider-vs-claude-code-local-2026-anc)
- little-coder (pi-based) is the only harness found that is explicitly engineered and benchmarked for small local models. [D] — [little-coder README](https://raw.githubusercontent.com/itayinbarr/little-coder/main/README.md)
- Claude Code with a local Inkling 2 Mini Q2 works but is slow because of its large prompt and long reasoning; author left OpenCode etc. untested. [D] — [bestagent.dev](https://bestagent.dev/inkling-2-mini-16gb-mac-claude-code-tested-2026)
- "I tested 3 open models as local coding agents, only one finished" (Towards AI, member-only) — content not read. [U] — [pub.towardsai.net](https://pub.towardsai.net/i-tested-3-open-models-as-local-coding-agents-only-one-finished-bad117703175)

### Inferences
- For the target task, a minimal harness (pi / little-coder, or OpenCode with a trimmed prompt) with loop detection, read caps, tool-call repair and observation masking fits 64K better than Claude Code's ~13K-token prompt; a scripted per-file map-reduce review (fresh context per file, findings into a notes file, final aggregation pass) sidesteps most long-context and 2-bit failure modes.

### Gaps
- No primary r/LocalLLaMA / HN threads were read (search returned aggregators only).
- JetBrains Research blog (Dec 2025) returned HTTP 403; the arXiv paper was used instead.
