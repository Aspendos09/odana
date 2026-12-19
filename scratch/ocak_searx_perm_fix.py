"""ocak setup_rpi.sh: write SearXNG's settings with sudo (the container owns them),
keep a backup, and wait for the services instead of a fixed 2 s."""

import re
import subprocess
from pathlib import Path

path = Path("/home/aspendos/claude_zone/ocak/setup_rpi.sh")
text = path.read_text(encoding="utf-8")


def swap(old: str, new: str, count: int = 1) -> None:
    global text
    if text.count(old) != count:
        raise SystemExit(f"{text.count(old)} matches for {old[:70]!r}")
    text = text.replace(old, new)


NOTE = (
    "{i}# SearXNG konteyneri klasörün sahibini kendi kullanıcısına (uid 977) çevirir: sudo ile yaz\n"
    '{i}if [[ -f "$SEARX_DIR/settings.yml" ]]; then\n'
    '{i}  sudo cp -p "$SEARX_DIR/settings.yml" "$SEARX_DIR/settings.yml.bak"\n'
    "{i}fi\n"
    '{i}sudo tee "$SEARX_DIR/settings.yml" >/dev/null <<EOF\n'
)
swap('\n  cat > "$SEARX_DIR/settings.yml" <<EOF\n', "\n" + NOTE.format(i="  "))
swap('\ncat > "$SEARX_DIR/settings.yml" <<EOF\n', "\n" + NOTE.format(i=""))
# The unreadable-file case would silently replace the key; sudo reads it always.
swap('  SECRET_KEY="$(python3 - "$SEARX_DIR/settings.yml" <<', '  SECRET_KEY="$(sudo python3 - "$SEARX_DIR/settings.yml" <<')
swap(
    'sleep 2\necho "==> safe-search-proxy durumu:"\ncurl -fsS http://127.0.0.1:8890/health\n',
    "# Pi'de servislerin açılması birkaç saniye sürer: hazır olana kadar dene\n"
    "WAIT=(--retry 20 --retry-delay 1 --retry-connrefused --retry-all-errors)\n"
    'echo "==> safe-search-proxy durumu:"\ncurl -fsS "${WAIT[@]}" http://127.0.0.1:8890/health\n',
)
swap("curl -fsS http://127.0.0.1:8891/health\n", 'curl -fsS "${WAIT[@]}" http://127.0.0.1:8891/health\n')
swap(
    'curl -s "http://127.0.0.1:8890/search?q=sk-1234567890abcdefghij123456"\necho ""\n',
    'curl -s "http://127.0.0.1:8890/search?q=sk-1234567890abcdefghij123456"\necho ""\n'
    'echo "==> Gerçek arama (bekçi + SearXNG + egress proxy; ilk seferde bekçi modeli yüklenir):"\n'
    'curl -s "${WAIT[@]}" -o /dev/null http://127.0.0.1:8888/ || true\n'
    "curl -s -m 120 \"http://127.0.0.1:8890/search?q=kedi+mamas%C4%B1&format=json\" | python3 -c '\n"
    "import json, sys\n"
    "try:\n"
    '    found = len(json.load(sys.stdin).get("results", []))\n'
    "except ValueError:\n"
    "    found = 0\n"
    'print(f"    {found} sonuç" if found else "    UYARI: sonuç yok. Bak: sudo docker logs --tail 30 searxng")\n'
    "' || true\n",
)
path.write_text(text, encoding="utf-8")

# Syntax: the script itself and every script it sends to the Pi.
subprocess.run(["bash", "-n", str(path)], check=True)
for name, body in re.findall(r"<<'(REMOTE_\w+)'\n(.*?)\n\1\n", text, re.S):
    subprocess.run(["bash", "-n"], input=body, text=True, check=True)
    print("syntax ok:", name)
