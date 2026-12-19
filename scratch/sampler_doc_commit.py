"""Docs for the vectorized unfiltered draw; commits it when the tests pass."""

import subprocess
from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")


def edit(name, old, new):
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise SystemExit(f"{name}: {text.count(old)} matches")
    path.write_text(text.replace(old, new), encoding="utf-8")


def run(*args, stdin=None):
    r = subprocess.run(args, cwd=ROOT, input=stdin, text=True, capture_output=True)
    if r.returncode:
        raise SystemExit(f"{args[:3]}: {r.stdout[-1500:]}{r.stderr[-800:]}")
    return r.stdout


edit("docs/ARCHITECTURE.md",
     "  sıralanıyordu: 23,6 ms/token (Cline kaydında 48K'da 14,5 t/s'nin ~üçte biri), sonra < 1 ms.\n",
     "  sıralanıyordu: 23,6 ms/token (Cline kaydında 48K'da 14,5 t/s'nin ~üçte biri), sonra < 1 ms.\n"
     "  Satır üzerindeki döngüler (en büyük logit, ağırlıklar, 512'lik blok toplamları) dallanmasız `exp` ve yan yana\n"
     "  şeritlerle derleyicinin vektörleştirebileceği biçimdedir; çekiliş önce blokları, sonra tek bloğu yürür\n"
     "  (2026-12-12, WSL, 201K satır): 0,87 → 0,20 ms/token. Sunucu kaydındaki `sample_ms` (2,07 ms/token) bunun yanında\n"
     "  logit'lerin karttan ayrı bir gönderimle okunmasını da içerir; o kısım duruyor.\n")
edit("docs/PENDING_CHECKS.md",
     "- [ ] Disk kaydı yoğunken yükleme yavaş:",
     "- [ ] `sample_ms` ajan koşularında sürenin %7,7'si (2,07 ms/token, 4121 s'de 317 s). İşlemci kısmı 0,87 → 0,20 ms oldu\n"
     "      (WSL); Windows sunucusunda ölçülmedi. Kalanı logit okuma turu: filtresiz örnekleme kartta yapılabilir\n"
     "      (argmax'a Gumbel gürültüsü eklemek, `ArgmaxToDevice` yolu), o zaman zincirli çözümleme de açılır.\n"
     "- [ ] Disk kaydı yoğunken yükleme yavaş:")
print(run("tools/run_tests.sh", "tests/test_server_sampler.py", "tests/test_server_chat.py", "tests/test_server_http.py"))
if run("git", "diff", "--cached", "--name-only").strip():
    raise SystemExit("something is already staged")
run("git", "add", "native/server/sampler.cpp", "native/server/sampler.h", "tests/test_server_sampler.py", "docs/ARCHITECTURE.md",
    "docs/PENDING_CHECKS.md", "scratch/agent_time_budget.py")
print(run("git", "diff", "--cached", "--stat"))
run("git", "commit", "-q", "-F", "-", stdin="Sampler: vectorized unfiltered draw\n\n"
    "Largest logit, weights and block sums now run over lanes with a branch-free\n"
    "exp: 0.87 -> 0.20 ms per token on a 201K row (WSL CPU). In the agent runs\n"
    "sampling was 7.7% of the server's time; the rest of it is the logit readback.\n\n"
    "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n")
print(run("git", "log", "--oneline", "-1"), run("git", "status", "--short", "--untracked-files=no"))
