# AGENTS.md - Working on Od Ana (`odana`)

Canonical rulebook: [`CLAUDE.md`](CLAUDE.md). Start every session by reading [`docs/HANDOFF.md`](docs/HANDOFF.md), then
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (especially sections 16 and 18) and [`docs/DEV_WORKFLOW.md`](docs/DEV_WORKFLOW.md).

## Non-Negotiable Rules
- **Language:** Answer the owner (Aspendos) in Turkish unless asked otherwise. Code, comments, commit messages, and
  `CLAUDE.md`/`AGENTS.md` in English; `README.md` and `docs/*.md` in Turkish.
- **TDD always:** Write the test first, see it fail for the right reason, implement, then refactor with tests green.
  Never weaken tests to make code pass.
- **Architecture before code:** Update `docs/ARCHITECTURE.md` before adding a new module or changing design.
- **GPU & gaming rule:** Real GPU may be used by default; stop GPU work immediately if the owner says they are gaming
  and use software paths (`lavapipe` / SwiftShader) until released. Keep pytest reproducible (GPU-free by default).
- **Targeted tests only:** Run only the test files you touched; give the owner the full `./tools/run_tests.sh` command.
- **No raw pointers / casts:** Follow the strict policy enforced by `tests/test_build_hygiene.py` (`Span`/`std::span`,
  RAII, `StoreLe`/`LoadLe`, `BitCast`). No raw owning pointers or `const_cast` outside the documented whitelist.
- **Zero NVMe wear & 0 B swap:** Keep active inference, KV caches, cold-expert caches, and `ShaderJit` temporaries
  strictly in VRAM + Host RAM (`/dev/shm`), with in-process IPC instead of per-step temp files.
- **No model weights in repo or tool reads:** Never commit `*.gguf` or read weight bytes directly (header-only inspection
  via CLI is fine). Ask before downloading models.
- **Git safety:** Never commit, revert unrelated changes, or push without explicit user approval. Stage explicit paths.
- **No `llama.cpp` runtime dependency:** Odana runs standalone.

## New-Model Onboarding Workflow (Method-First, Never Model-First)
Do **not** hand-code a new per-model `core/models/<model>.{h,cpp}` class or hand-copy `.comp` shader files by default:
1. **Run onboarding on the GGUF header:**
   ```bash
   .venv/bin/python -m tools.onboard <model.gguf> \
     --exe ./zig-out/odana_vk --device-profile rdna2 --ctx 4096 [--verify]
   ```
   (Or inspect the header directly: `./zig-out/odana <model.gguf> --recipe --json`.)
2. **`READY` (0 lines of C++):** If `GraphModel` (`core/models/graph_model.{h,cpp}`) already covers the model's blocks
   and `--plan` reports zero fallbacks, no new C++ code is needed.
3. **`NEEDS_NEW_OP` (add a method block, not a model class):** Implement only the missing **method** as a reusable,
   model-name-free, `wasm32-freestanding`-safe, raw-pointer-free header under `core/models/blocks/` and wire it into
   `core/models/recipe.{h,cpp}` and `core/models/graph_model.{h,cpp}`. Reserve standalone `core/models/<arch>.{h,cpp}`
   classes only for architectures with fundamentally unique whole-graph control flow (e.g. elastic loops or
   hyper-connections), while still extracting reusable methods into `core/models/blocks/`.
4. **Shaders & quant types:** Extend the `comptime` `QuantDef`/`KvVariant` tables in `build.zig` and verify with
   `python3 tools/gen_shaders.py --check`, or use runtime `ShaderJit` (`native/vulkan/vk_shader_jit.{h,cpp}`, RAM-only
   `/dev/shm`) for pointwise/epilogue combinations.
5. **Optional `llama.cpp` hints:** `--llama-probe` / `--llama-trace` may be passed to `tools/onboard.py` if a
   `llama.cpp` binary or trace is already available; never add a hard dependency.
6. **Quality & tuning:** Gate cheap defaults on in-process KL `< 0.01` (`docs/quality.md`), verify zero `--plan`
   fallbacks, and check regressions on `perf_matrix`.

## Key Commands (see `docs/DEV_WORKFLOW.md` for Windows + WSL rules)
```bash
# Toolchain consistency check for quant types vs build.zig / vk_select.h
python3 tools/gen_shaders.py --check

# Targeted tests (software Vulkan)
env ODANA_TEST_DEVICE=lavapipe ./tools/run_tests.sh tests/test_build_hygiene.py tests/test_onboard.py

# Direct Zig Vulkan build (if glslangValidator is not on PATH)
~/.local/opt/zig-x86_64-linux-0.17.1/zig build vulkan \
  -Dglslang="$HOME/.local/opt/glslang-16.7.0/bin/glslangValidator" \
  -Dvk-inc="$PWD/.zig-cache/vk_inc"
```
