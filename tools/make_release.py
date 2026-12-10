"""Builds the local release package (ARCHITECTURE 14.1): a folder to copy to
the owner's Windows machine and run with no installation.

Input: an output directory. Output in it: odana_server.exe, odana_vk.exe,
odana_kernel_check.exe (the Windows Vulkan build), start_inkling.ps1,
start_server.ps1, BENIOKU.md (Turkish usage notes) and VERSION.txt (commit,
clean or dirty tree, UTC date). Model files are never copied: the scripts
take the model path as a parameter.

Leaves to others: compiling (tools/build.py build_vulkan_win) and the
measured numbers quoted in BENIOKU.md (docs/RESEARCH.md 30).

Extending: another model's start script is one more template below plus a
flag check in tests/test_make_release.py.

usage: .venv/bin/python tools/make_release.py OUT_DIR
"""

import datetime
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parents[1]
# Executables copied from the Windows build (build_vulkan_win keys).
EXE_KEYS = ("server", "cli", "kernel_check")

# Inkling 2 Mini defaults for coding agents: 64K context fits next to the
# 8.5 GB UD-IQ2_XXS weights in 12 GB with Q8_0 KV (--kv-q8); port 8080 is
# what OpenAI-compatible clients expect from llama-server.
INKLING_CTX = 65536
DEFAULT_PORT = 8080
INKLING_ALIAS = "inkling-2-mini"
# Default reply cap for requests without max_tokens: Inkling can loop in its
# reasoning (model card); 16K tokens is ~4 minutes at ~70 tok/s.
INKLING_MAX_TOKENS = 16384
INKLING_MODEL = (
    r"E:\local-llm\models\inkling-2-mini-mainline\Inkling-2-Mini-UD-IQ2_XXS.gguf"
)

START_INKLING = f"""# Starts odana_server with Inkling 2 Mini for coding agents (OpenAI API at
# http://127.0.0.1:<Port>/v1). Stop with Ctrl+C.
param(
  [string]$Model = "{INKLING_MODEL}",
  [int]$Ctx = {INKLING_CTX},
  [int]$Port = {DEFAULT_PORT},
  [string]$Alias = "{INKLING_ALIAS}",
  [int]$MaxTokens = {INKLING_MAX_TOKENS}
)
$exe = Join-Path $PSScriptRoot "odana_server.exe"
& $exe $Model --vulkan --fast --kv-q8 --ctx $Ctx --port $Port --alias $Alias --max-tokens $MaxTokens
"""

START_SERVER = f"""# Starts odana_server with any supported GGUF (Qwen3.5, Inkling 2 Mini).
# Add -MmProj for images. Stop with Ctrl+C.
param(
  [Parameter(Mandatory = $true)][string]$Model,
  [int]$Ctx = 32768,
  [int]$Port = {DEFAULT_PORT},
  [string]$Alias = "",
  [string]$MmProj = ""
)
$exe = Join-Path $PSScriptRoot "odana_server.exe"
$argv = @($Model, "--vulkan", "--fast", "--kv-q8", "--ctx", $Ctx, "--port", $Port)
if ($Alias -ne "") {{ $argv += @("--alias", $Alias) }}
if ($MmProj -ne "") {{ $argv += @("--mmproj", $MmProj) }}
& $exe @argv
"""

README = f"""# Od Ana yerel sürüm (Windows, Vulkan)

Kurulum yok: klasörü bir yere kopyalayın. Gereken tek şey güncel GPU sürücüsü (Vulkan). Model dosyaları pakette
yok; kendi `.gguf` dosyanızın yolunu verin.

## Başlatma

```powershell
powershell -ExecutionPolicy Bypass -File start_inkling.ps1
# başka model / bağlam:
powershell -ExecutionPolicy Bypass -File start_inkling.ps1 -Model D:\\modeller\\Inkling-2-Mini-UD-IQ2_XXS.gguf -Ctx 32768
powershell -ExecutionPolicy Bypass -File start_server.ps1 -Model D:\\modeller\\Qwen3.5-9B-Q4_K_M.gguf
```

Hazır olunca `listening on http://127.0.0.1:{DEFAULT_PORT}` yazar.

Inkling'in daha kaliteli quant'ı (unsloth UD-Q2_K_XL, 9,14 GB; ~%6 daha yavaş decode, 64K bağlam sığıyor):

```powershell
powershell -ExecutionPolicy Bypass -File start_inkling.ps1 -Model E:\\local-llm\\models\\inkling-2-mini-mainline\\Inkling-2-Mini-UD-Q2_K_XL.gguf
```

## Cline (VS Code)

- API Provider: **OpenAI Compatible**
- Base URL: **http://127.0.0.1:{DEFAULT_PORT}/v1**
- API Key: herhangi bir metin (ör. `yerel`)
- Model ID: **{INKLING_ALIAS}** (`-Alias` ile değiştirilebilir)
- Context window: {INKLING_CTX} (`-Ctx` ile aynı)

## Claude Code

Sunucu Anthropic Messages API'sini de konuşur (`/v1/messages`). Claude Code'u başlatmadan önce aynı PowerShell
penceresinde:

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:{DEFAULT_PORT}"
$env:ANTHROPIC_AUTH_TOKEN = "yerel"
$env:ANTHROPIC_MODEL = "{INKLING_ALIAS}"
$env:ANTHROPIC_DEFAULT_HAIKU_MODEL = "{INKLING_ALIAS}"
claude
```

Adres `/v1` olmadan verilir (Claude Code kendisi ekler). Anthropic'in Python SDK'sıyla düz, akışlı ve araç kullanan
istekler denendi; Claude Code'un kendisiyle uzun bir oturum henüz denenmedi. İlk istek Claude Code'un uzun sistem
istemi ve araç tanımları yüzünden yavaştır (on binlerce token, ~700 token/s); sonraki turlar önbellekten devam eder.

## Bilinen sınırlar

- Aynı anda tek istek; sıradakiler bekler.
- Inkling 2 Mini bazen uzun düşünme döngüsüne girer (model kartı da uyarıyor). `start_inkling.ps1`, kendi
  `max_tokens`'ını göndermeyen isteklerde cevabı {INKLING_MAX_TOKENS} token'la sınırlar (`-MaxTokens`).
- Önek önbelleği tek sohbet içindir: araya başka bir sohbetin isteği girerse ana sohbetin sonraki turu baştan
  işlenir (doğru ama yavaş).

## Ölçülen hızlar (RX 6700 XT, Inkling 2 Mini UD-IQ2_XXS, `--fast --kv-q8`)

- Üretim (decode): ~7,4K bağlamda ~74 token/s (sunucu, greedy; sıcaklık 0,7 ile ~70); boş bağlamda ~77 token/s.
- Prompt işleme: ~785–845 token/s (512 token, 0–1K derinlik).
- Ayrıntı: depodaki `docs/RESEARCH.md` bölüm 30.
"""


def _git(*args: str) -> str:
    """Output of a git command in the repository, stripped."""
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def version_text() -> str:
    """VERSION.txt: short commit, whether the tree has tracked changes, UTC date."""
    commit = _git("rev-parse", "--short", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"commit {commit}{' (dirty tree)' if dirty else ''}\nbuilt {date}\n"


def _default_build(out: Path) -> dict[str, Path]:
    # Run as a script (python tools/make_release.py), the repo root is not on
    # sys.path, so `tools` would not import.
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tools import build

    return build.build_vulkan_win(out)


def make_release(
    out: Path, build: Callable[[Path], dict[str, Path]] = _default_build
) -> Path:
    """Writes the package into out (created if missing); returns out.

    build: compiles into a directory and returns build_vulkan_win's paths
    (tests pass a stub).
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        paths = build(Path(tmp))
        for key in EXE_KEYS:
            shutil.copy2(paths[key], out / paths[key].name)
    (out / "start_inkling.ps1").write_text(START_INKLING, encoding="utf-8")
    (out / "start_server.ps1").write_text(START_SERVER, encoding="utf-8")
    (out / "BENIOKU.md").write_text(README, encoding="utf-8")
    (out / "VERSION.txt").write_text(version_text(), encoding="utf-8")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(make_release(Path(sys.argv[1])))
