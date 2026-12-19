"""On the Pi, end to end without touching a search engine: a stand-in SearXNG
returns saved results, the new proxy (own port) judges the query with the real
guard model and reads the real pages; a Pi model answers from what it returned.
usage: python pi_pages_e2e.py DIR_WITH_ocak_files SAVED_JSON"""

import json
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, sys.argv[1])
import page_reader  # noqa: E402
import safe_search_proxy  # noqa: E402

saved = {c["q"]: c["results"] for c in json.load(open(sys.argv[2], encoding="utf-8"))}


class Stand(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        q = urllib.parse.parse_qs(self.path.partition("?")[2])["q"][0]
        body = json.dumps({"results": [{k: r[k] for k in ("url", "title", "content")} for r in saved[q]]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


stand = ThreadingHTTPServer(("127.0.0.1", 0), Stand)
threading.Thread(target=stand.serve_forever, daemon=True).start()
reader = page_reader.PageReader("ws://127.0.0.1:3001", "http://172.17.0.1:8891")
srv = safe_search_proxy.create_server(port=0, searxng_url=f"http://127.0.0.1:{stand.server_address[1]}", guard_timeout=45,
                                      page_loader=reader.load, read_pages=3)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}/search?format=json&q="
for q in ["Ankara'da bugün hava kaç derece", "2026 asgari ücret net kaç TL"]:
    for attempt in ("first", "again"):
        t0 = time.time()
        with urllib.request.urlopen(base + urllib.parse.quote(q), timeout=120) as r:
            results = json.loads(r.read())["results"]
        print(f"{q} [{attempt}] {time.time()-t0:.1f} s, {[len(x['content']) for x in results]} chars", flush=True)
    context = "\n\n".join(f"[{x['url']}] {x['title']}\n{x['content']}" for x in results)
    body = {"model": "gemma-4-e2b", "temperature": 0, "max_tokens": 150, "messages": [
        {"role": "system", "content": "Soruyu verilen kaynaklara göre Türkçe, kısa cevapla. Bilgi yoksa söyle.\n\n" + context},
        {"role": "user", "content": q}]}
    t0 = time.time()
    req = urllib.request.Request("http://127.0.0.1:8088/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    reply = json.loads(urllib.request.urlopen(req, timeout=200).read())
    print(f"   {reply['usage']['prompt_tokens']} tokens, answer in {time.time()-t0:.1f} s:", reply["choices"][0]["message"]["content"].strip().replace("\n", " "), flush=True)
