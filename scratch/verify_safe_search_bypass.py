"""Checks three claims a local model made about ocak's safe_search_proxy.py.

Local mock SearXNG and guard only; the audit log goes to a temporary folder.
Prints what reaches SearXNG and what the guard saw, per request.
Usage: verify_safe_search_bypass.py DIR_WITH_safe_search_proxy.py
"""

import inspect
import json
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import safe_search_proxy as s  # noqa: E402

seen: list[str] = []


class Mock(BaseHTTPRequestHandler):
    def _go(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
        if "completions" in self.path:
            asked = json.loads(body)
            seen.append("guard saw: " + str(asked.get("messages") or asked.get("prompt"))[-120:])
            reply = {"choices": [{"message": {"content": "safe"}, "text": "safe"}]}
        else:
            seen.append(f"SEARXNG GOT {self.command} {self.path} body={body!r}")
            reply = {"results": []}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _go

    def log_message(self, *args):
        pass


def serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


print("make_handler", inspect.signature(s.make_handler))
mock = serve(Mock)
tmp = Path(tempfile.mkdtemp())
kwargs = {}
for name, p in inspect.signature(s.make_handler).parameters.items():
    if "searx" in name:
        kwargs[name] = mock
    elif "guard" in name and "url" in name:
        kwargs[name] = mock
    elif p.default is inspect.Parameter.empty:
        print("needs", name)
proxy = serve(s.make_handler(**kwargs))
FORM = {"Content-Type": "application/x-www-form-urlencoded"}
for title, path, body, headers in (
    ("control: blocked word in the query", "/search?q=darknet+market", None, {}),
    ("claim 1: safe query string, other q in the form body", "/search?q=kittens", b"q=darknet+market&safesearch=0", FORM),
    ("claim 2: trailing slash", "/search/?q=darknet+market&safesearch=0", None, {}),
):
    seen.clear()
    request = urllib.request.Request(proxy + path, data=body, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as r:
            status = r.status
    except urllib.error.HTTPError as e:
        status = e.code
    print(f"\n{title}: HTTP {status}", *seen, sep="\n   ")
