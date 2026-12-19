#!/bin/bash
# Lists agent CLIs available in this WSL user's shell.
for t in claude opencode aider goose crush qwen codex node npm; do
  printf '%s: %s\n' "$t" "$(command -v "$t" || echo -)"
done
claude --version 2>/dev/null
