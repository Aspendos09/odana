"""What would parallel chats give? llama-server on Qwen3.5-4B with 1, 2, 4, 6 slots.

Waits until the one-file comparison is over and llama-swap has no model loaded
(it never unloads one itself: somebody may be chatting), then starts its own
llama-server per slot count. Every slot gets a different ~2.5K-token prompt and
generates GEN tokens. Printed per count: decode tokens/s of all slots together
while all of them were generating, per slot, and the wall time of the whole
batch. Windows Python 3.9, server on 127.0.0.1.

usage: python parallel_ceiling.py [MODEL.gguf]
"""

import json
import subprocess
import sys
import threading
import time
import urllib.request

LLAMA = r"E:\local-llm\bin\llama-server.exe"
MODEL = sys.argv[1] if len(sys.argv) > 1 else r"E:\local-llm\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"
SWAP = "http://127.0.0.1:8088"
PORT, SLOT_CTX, GEN, START_LIMIT_S = 18099, 8192, 300, 120
REVIEW_LOG = r"\\wsl.localhost\ubuntu\home\<user>\oc_bench\review.log"
WORDS = "motor gyro battery filter window sample median torque sensor flight limit margin".split()


def get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def wait_for_free_gpu():
    while True:
        with open(REVIEW_LOG, encoding="utf-8") as f:
            done = "REVIEW_DONE" in f.read()
        if done and not get(SWAP + "/running").get("running"):
            return
        time.sleep(15)


def chat(slot, stamps):
    """One streamed completion; appends the arrival time of every token."""
    prompt = f"Log {slot}:\n" + " ".join(WORDS[(i * (slot + 3) + i // 7) % len(WORDS)] for i in range(2400)) + "\nDescribe this log in detail:"
    body = {"prompt": prompt, "n_predict": GEN, "ignore_eos": True, "stream": True, "cache_prompt": False, "temperature": 0.6, "seed": slot}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if line.startswith(b"data: {"):
                stamps.append(time.perf_counter())


wait_for_free_gpu()
base = None
for slots in (1, 2, 4, 6):
    server = subprocess.Popen([LLAMA, "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT), "-c", str(slots * SLOT_CTX), "-np", str(slots),
                               "-ngl", "99", "-b", "2048", "-ub", "512", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(START_LIMIT_S):
            try:
                if get(f"http://127.0.0.1:{PORT}/health", 2).get("status") == "ok":
                    break
            except OSError:
                time.sleep(1)
        warm = []
        chat(99, warm)  # shaders compiled, weights resident
        stamps = [[] for _ in range(slots)]
        threads = [threading.Thread(target=chat, args=(i, stamps[i])) for i in range(slots)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        begin, end = max(s[0] for s in stamps), min(s[-1] for s in stamps)
        together = sum(sum(begin < x <= end for x in s) for s in stamps) / (end - begin)
        wall = max(s[-1] for s in stamps) - t0
        base = base or together
        print(f"slots={slots} decode together={together:.1f} t/s ({together / base:.2f}x) per slot={together / slots:.1f} "
              f"first tokens after {begin - t0:.1f}s, whole batch {wall:.1f}s = {slots * GEN / wall:.1f} t/s", flush=True)
    finally:
        server.terminate()
        server.wait()
        time.sleep(3)
print("CEILING_DONE")
