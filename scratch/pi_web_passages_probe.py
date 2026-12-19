"""Prototype on the Pi: can its small models read web pages in reasonable time?

For each question: search (SearXNG on the Pi), load the first pages with the
Pi's Playwright server, cut them into passages, pick the best ones for the
question (word match, BM25), and let a Pi model answer from (a) today's search
snippets, (b) the picked passages. Also times bge-m3 embeddings on the Pi, the
way Open WebUI would pick. Writes nothing but its own output; only the fixed
questions below leave the house.
Run with the open-webui venv: python pi_web_passages_probe.py [MODEL]
"""

import concurrent.futures
import json
import re
import sys
import time
import urllib.parse
import urllib.request

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from rank_bm25 import BM25Okapi

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemma-4-e2b"
SWAP = "http://127.0.0.1:8088"
PAGES = 3
PAGE_WAIT_MS = 1500  # scripts that fill the page after load (mgm.gov.tr)
PASSAGE_CHARS = 450
BUDGET_CHARS = 3000  # about 1000 tokens
QUESTIONS = [
    "Ankara'da bugün hava kaç derece",
    "Raspberry Pi 5 resmi güç adaptörü kaç volt kaç amper",
    "2028 Avrupa Futbol Şampiyonası hangi ülkelerde yapılacak",
    "Mercimek çorbası için kaç bardak mercimek gerekir",
]


def get(url: str, body: dict | None = None, timeout: float = 300) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def words(text: str) -> list[str]:
    """Lower-cased words cut to 5 letters: a simple Turkish stemmer."""
    text = text.replace("İ", "i").replace("I", "ı").lower()
    return [w[:5] for w in re.findall(r"\w+", text)]


def text_of(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "svg", "form"]):
        tag.decompose()
    lines = (re.sub(r"\s+", " ", s).strip() for s in soup.get_text("\n").split("\n"))
    return "\n".join(s for s in lines if s)


def load(urls: list[str]) -> list[tuple[str, str, float]]:
    out = []
    with sync_playwright() as p:
        browser = p.chromium.connect("ws://127.0.0.1:3001", timeout=20000)
        t0 = time.time()
        context = browser.new_context(locale="tr-TR")
        context.route(re.compile(r"\.(png|jpe?g|gif|webp|svg|woff2?|mp4|css)(\?|$)"), lambda r: r.abort())
        pages = []
        for url in urls:
            page = context.new_page()
            try:
                page.goto(url, timeout=12000, wait_until="commit")
                pages.append((url, page))
            except Exception as e:
                out.append((url, "", time.time() - t0))
                print("   load failed:", url[:60], type(e).__name__)
        for url, page in pages:
            try:
                page.wait_for_load_state("domcontentloaded", timeout=10000)
            except Exception:
                pass
        if pages:
            pages[0][1].wait_for_timeout(PAGE_WAIT_MS)
        for url, page in pages:
            try:
                out.append((url, text_of(page.content()), time.time() - t0))
            except Exception as e:
                print("   read failed:", url[:60], type(e).__name__)
        browser.close()
    return out


def passages(text: str) -> list[str]:
    """Lines joined up to PASSAGE_CHARS, with one line of overlap."""
    out, cur = [], []
    for line in text.split("\n"):
        for part in (line[i : i + PASSAGE_CHARS] for i in range(0, len(line), PASSAGE_CHARS)):
            if cur and sum(map(len, cur)) + len(part) > PASSAGE_CHARS:
                out.append(" | ".join(cur))
                cur = cur[-1:] if len(cur[-1]) < 100 else []
            cur.append(part)
    if cur:
        out.append(" | ".join(cur))
    return out


def ask(question: str, context: str) -> str:
    t0 = time.time()
    r = get(SWAP + "/v1/chat/completions", {
        "model": MODEL, "max_tokens": 160, "temperature": 0,
        "messages": [
            {"role": "system", "content": "Soruyu yalnız verilen kaynaklara göre Türkçe, kısa cevapla. Bugün 12 Aralık 2026. Bilgi yoksa söyle.\n\n" + context},
            {"role": "user", "content": question},
        ]})
    u, tm = r["usage"], r.get("timings", {})
    print(f"   {u['prompt_tokens']} prompt tokens in {tm.get('prompt_ms', 0)/1000:.1f} s, {u['completion_tokens']} answer tokens, total {time.time()-t0:.1f} s")
    return r["choices"][0]["message"]["content"].strip().replace("\n", " ")


def embed(texts: list[str]) -> float:
    t0 = time.time()
    get(SWAP + "/v1/embeddings", {"model": "bge-m3-embed", "input": texts})
    return time.time() - t0


ask("Selam", "")  # model load
print("model:", MODEL)
for q in QUESTIONS:
    print("\n##", q)
    t0 = time.time()
    found = get("http://127.0.0.1:8888/search?format=json&safesearch=2&q=" + urllib.parse.quote(q))["results"]
    print(f"   search {time.time()-t0:.1f} s, {len(found)} results")
    snippets = "\n\n".join(f"{r['title']}: {r.get('content','')}" for r in found[:PAGES])
    print("(a) snippets:", ask(q, snippets)[:350])
    t0 = time.time()
    docs = load([r["url"] for r in found[:PAGES]])
    t_load = time.time() - t0
    t0 = time.time()
    chunks = [(url, p) for url, text, _ in docs for p in passages(text)]
    if not chunks:
        print("   no page text")
        continue
    scores = BM25Okapi([words(p) for _, p in chunks]).get_scores(words(q))
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    picked, used = [], 0
    for i in order:
        if used + len(chunks[i][1]) > BUDGET_CHARS:
            break
        picked.append(i)
        used += len(chunks[i][1])
    print(f"   loaded {[len(t) for _, t, _ in docs]} chars in {t_load:.1f} s; {len(chunks)} passages, picked {len(picked)} in {time.time()-t0:.2f} s")
    context = "\n\n".join(f"[{chunks[i][0]}] {chunks[i][1]}" for i in sorted(picked))
    print("(b) passages:", ask(q, context)[:350])
    print("    best passage:", chunks[order[0]][1][:200].replace("\n", " "))
    if q == QUESTIONS[0]:
        embed(["ısınma"])
        sample = [p for _, p in chunks[:16]]
        s = embed(sample)
        print(f"   bge-m3 on the Pi: {len(sample)} passages in {s:.1f} s -> all {len(chunks)} would take {s/len(sample)*len(chunks):.0f} s")
