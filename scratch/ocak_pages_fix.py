"""safe_search_proxy: JSON searches keep the client's method; 3000 characters of page text."""

from pathlib import Path

path = Path("/home/aspendos/claude_zone/ocak/safe_search_proxy.py")
text = path.read_text(encoding="utf-8")
for old, new in [
    ("PAGE_TEXT_CHARS = 4500  # modele giden toplam sayfa metni (~1500 token, Pi'de ~23 s)", "PAGE_TEXT_CHARS = 3000  # arama başına modele giden sayfa metni (~1000 token, Pi'de ~15 s)"),
    ("def _send_json_results(self, query: str, encoded: str):", "def _send_json_results(self, method: str, query: str, encoded: str):"),
    (
        '                with urllib.request.urlopen(f"{searx_base}/search?{encoded}", timeout=30) as resp:\n',
        '                if method == "GET":\n'
        '                    req = urllib.request.Request(f"{searx_base}/search?{encoded}")\n'
        "                else:\n"
        "                    form = {\"Content-Type\": \"application/x-www-form-urlencoded\"}\n"
        '                    req = urllib.request.Request(f"{searx_base}/search", data=encoded.encode("ascii"), headers=form, method="POST")\n'
        "                with urllib.request.urlopen(req, timeout=30) as resp:\n",
    ),
    ("self._send_json_results(query_text, encoded)", "self._send_json_results(method, query_text, encoded)"),
]:
    if text.count(old) != 1:
        raise SystemExit(f"{text.count(old)} matches for {old[:60]!r}")
    text = text.replace(old, new)
path.write_text(text, encoding="utf-8")
page = Path("/home/aspendos/claude_zone/ocak/page_reader.py")
t = page.read_text(encoding="utf-8")
t = t.replace("yaklaşık 1500 token'lık en ilgili kısım", "yaklaşık 1000 token'lık en ilgili kısım")
page.write_text(t, encoding="utf-8")
print("ok")
