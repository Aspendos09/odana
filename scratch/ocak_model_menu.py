"""ocak setup_rpi.sh: a short Open WebUI model menu (5 plain names, rest hidden),
and a launcher for OpenCode's browser interface. usage: ocak_model_menu.py edit|block
`block` prints the model part of the script as a program that takes a DB path,
to try it on a copy or to apply only that part."""

import sys
from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/ocak")
path = ROOT / "setup_rpi.sh"
text = path.read_text(encoding="utf-8")
START = "# Model seçicide her model için"
END = "# Sohbet '+' menüsüne tek tıkla"

NEW_HINTS = '''    # Menüde yalnız 5 seçenek görünür; ötekiler kurulu kalır, gizlidir (geri getirmek için sondaki 0'ı 1 yap).
    # Düşünmesiz cevap için ayrı model yok: sohbetteki "Hızlı Mod" anahtarı var.
    model_hints = {
        "qwen3.5-9b": ("Günlük sohbet · PC", "Hızlı ve temiz Türkçe. Sohbet, özet, çeviri, belge. (Qwen 3.5 9B)", 1),
        "inkling-2-mini": ("Araştırma · PC", "Web araştırması ve çok adımlı işler. (Inkling 2 Mini)", 1),
        "bonsai-2.5-27b": ("Derin analiz · PC", "Yavaş ama en büyük model: zor sorular, kod. (Bonsai 2.5 27B)", 1),
        "gemma-4-e2b": ("Hızlı · Pi", "PC kapalıyken de çalışır. Kısa sorular. (Gemma 4 E2B)", 1),
        "qwen3.5-4b": ("Daha iyi Türkçe · Pi", "PC kapalıyken de çalışır; daha yavaş. (Qwen 3.5 4B)", 1),
        "gemma-4-12b": ("gemma-4-12b", "PC: yaratıcı yazı, İngilizce", 0),
        "qwen3-1.7b": ("qwen3-1.7b", "Pi: en küçük model", 0),
        "qwen3-1.7b-think": ("qwen3-1.7b-think", "Pi: düşünmeli", 0),
        "qwen3.5-4b-think": ("qwen3.5-4b-think", "Pi: düşünmeli", 0),
        "gemma-4-e2b-think": ("gemma-4-e2b-think", "Pi: düşünmeli", 0),
        "inkling-2-mini-iq3": ("inkling-2-mini-iq3", "Deneme: ekran kartını doldurur", 0),
        "qwen3.5-4b-128k": ("qwen3.5-4b-128k", "Kodlama ajanı için", 0),
        "inkling-2-mini-32k": ("inkling-2-mini-32k", "inkling-2-mini'nin eski adı", 0),
        "qwen3.5-9b-128k": ("qwen3.5-9b-128k", "qwen3.5-9b'nin eski adı", 0),
        "bge-m3-embed": ("bge-m3-embed", "Arka plan RAG embedding modeli (sohbet için değildir)", 0),
        "qwen3.5-9b-fast": ("qwen3.5-9b-fast", "Arka plan bağlam sıkıştırma profili (düşünmesiz, sohbet için gizli)", 0),
        "llama-guard-3-1b": ("llama-guard-3-1b", "Arka plan Pre-Egress arama güvenlik bekçisi (sohbet için gizli)", 0),
    }
    # Menüdeki sıra yukarıdaki sıradır
    cur.execute(
        'INSERT INTO config ("key", value, updated_at) VALUES (?, ?, ?) '
        'ON CONFLICT("key") DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at',
        ("ui.model_order_list", json.dumps([m for m, hint in model_hints.items() if hint[2]]), now),
    )
'''

if sys.argv[1] == "edit":
    a = text.index("    model_hints = {\n")
    b = text.index("    }\n", a) + len("    }\n")
    text = text[:a] + NEW_HINTS + text[b:]
    path.write_text(text, encoding="utf-8")
    (ROOT / "opencode_ac.ps1").write_text(
        "# OpenCode'un tarayici arayuzunu acar (kodlama ajani, PC'deki WSL'de calisir).\n"
        "# Baglanti tek kullanimlik uretilir, yalniz bu bilgisayarda gecerlidir.\n"
        "# Kullanim: powershell -ExecutionPolicy Bypass -File opencode_ac.ps1\n"
        "$out = wsl.exe -d ubuntu -e bash -lc '~/.opencode/bin/opencode pair'\n"
        "$url = ($out | Select-String -Pattern 'http://127\\.0\\.0\\.1:\\d+/auth/connect/\\S+').Matches | Select-Object -First 1\n"
        "if ($url) { Start-Process $url.Value } else { $out; Write-Host 'Baglanti alinamadi.' }\n",
        encoding="utf-8",
    )
    print("ok")
else:
    print("import json, sqlite3, sys, time\ncon = sqlite3.connect(sys.argv[1], timeout=20)\ncur = con.cursor()\nnow = int(time.time())")
    print(text[text.index(START) : text.index(END)])
    print("con.commit()\nprint('visible:', cur.execute('SELECT name FROM model WHERE is_active = 1').fetchall())")
