"""Through llama-swap on the PC: hang up on a long reply, then time a short one.
Windows Python 3.9. usage: python abort_live.py MODEL"""

import json
import sys
import time
import urllib.request

URL, READ_S = "http://127.0.0.1:8088/v1/chat/completions", 5


def post(text, stream, **extra):
    body = {"model": sys.argv[1], "stream": stream, "messages": [{"role": "user", "content": text}], **extra}
    return urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=300)


post("hi", False, max_tokens=4).read()  # loaded
for stream in (True, False):
    t0 = time.time()
    if stream:
        reply = post("1'den 3000'e kadar bütün sayıları yaz.", True, max_tokens=8000)
        while time.time() - t0 < READ_S:
            reply.readline()
        reply.close()
    else:
        try:
            body = {"model": sys.argv[1], "max_tokens": 8000, "messages": [{"role": "user", "content": "1'den 3000'e kadar bütün sayıları yaz."}]}
            urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=READ_S).read()
        except OSError:
            pass
    t1 = time.time()
    post("Merhaba de.", False, max_tokens=8).read()
    print(f"stream={stream}: hung up after {t1 - t0:.1f}s, next reply took {time.time() - t1:.1f}s", flush=True)
