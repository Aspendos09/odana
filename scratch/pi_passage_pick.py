"""Which way of picking passages finds the answer? (no chat model involved)

Loads the first search results on the Pi once per question, then picks about
1000 / 1500 tokens of passages by: word match (BM25), bge-m3 on the Pi, both
(BM25 keeps 24, bge-m3 orders them), and reports whether the known answer is
among the picked text, with the time. Passages carry their page title.
"""

import json
import re
import time
import urllib.parse
import urllib.request

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from rank_bm25 import BM25Okapi

SWAP = "http://127.0.0.1:8088"
PASSAGE_CHARS, KEEP = 450, 24
# question, pattern of the right answer in the page text
CASES = [
    ("Ankara'da bugün hava kaç derece", r"ANLIK DURUM.{0,80}\d|Anlık.{0,60}\d+ ?°"),
    ("İstanbul hava durumu bugün", r"ANLIK DURUM.{0,80}\d|Anlık.{0,60}\d+ ?°"),
    ("Raspberry Pi 5 resmi güç adaptörü kaç amper", r"5 ?(A\b|[Aa]mper)"),
    ("2028 Avrupa Futbol Şampiyonası hangi ülkelerde", r"Galler|İskoçya|Birleşik Krallık"),
    ("2026 asgari ücret net kaç TL", r"28\.075"),
    ("Mercimek çorbası kaç dakika pişer", r"\d+ ?(dakika|dk)"),
    ("Python 3.14 ne zaman çıktı", r"7 (Ekim|October)|October 7|2025-10-07"),
    ("Kedi günde kaç gram kuru mama yer", r"\d+ ?(-|–|ile)? ?\d* ?(gram|gr|g)\b"),
]


def get(url, body=None):
    req = urllib.request.Request(url, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def words(text):
    return [w[:5] for w in re.findall(r"\w+", text.replace("İ", "i").replace("I", "ı").lower())]


def embed(texts):
    data = get(SWAP + "/v1/embeddings", {"model": "bge-m3-embed", "input": texts})["data"]
    out = []
    for d in data:
        v = d["embedding"]
        n = sum(x * x for x in v) ** 0.5 or 1
        out.append([x / n for x in v])
    return out


def text_of(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "svg", "form"]):
        tag.decompose()
    # Layout elements end a line; cells and spans of one row stay together.
    for tag in soup(["p", "div", "li", "tr", "h1", "h2", "h3", "h4", "br", "section", "article"]):
        tag.append("\n")
    return "\n".join(s for s in (re.sub(r"\s+", " ", x).strip() for x in soup.get_text(" ").split("\n")) if s)


def passages(text):
    out, cur = [], ""
    for line in text.split("\n"):
        for part in (line[i : i + PASSAGE_CHARS] for i in range(0, len(line), PASSAGE_CHARS)):
            if cur and len(cur) + len(part) > PASSAGE_CHARS:
                out.append(cur)
                cur = ""
            cur = f"{cur} | {part}" if cur else part
    return out + [cur] if cur else out


def load(browser, results):
    context = browser.new_context(locale="tr-TR")
    context.route(re.compile(r"\.(png|jpe?g|gif|webp|svg|woff2?|mp4|css)(\?|$)"), lambda r: r.abort())
    pages, out = [], []
    for r in results:
        page = context.new_page()
        try:
            page.goto(r["url"], timeout=10000, wait_until="commit")
            pages.append((r, page))
        except Exception:
            out.append((r["title"], ""))
    for r, page in pages:
        try:
            page.wait_for_load_state("domcontentloaded", timeout=8000)
        except Exception:
            pass
    if pages:
        pages[0][1].wait_for_timeout(1000)
    for r, page in pages:
        try:
            out.append((r["title"], text_of(page.content())))
        except Exception:
            out.append((r["title"], ""))
    context.close()
    return out


def picked(order, chunks, budget):
    out, used = [], 0
    for i in order:
        if used + len(chunks[i]) > budget:
            break
        out.append(chunks[i])
        used += len(chunks[i])
    return "\n".join(out)


embed(["ısınma"])
score = {}
with sync_playwright() as p:
    browser = p.chromium.connect("ws://127.0.0.1:3001", timeout=20000)
    for q, want in CASES:
        found = get("http://127.0.0.1:8888/search?format=json&safesearch=2&q=" + urllib.parse.quote(q))["results"][:3]
        t0 = time.time()
        docs = load(browser, found)
        t_load = time.time() - t0
        pages = [[f"{title}: {c}" for c in passages(text)] for title, text in docs]
        chunks = [c for page in pages for c in page]
        hit = lambda t: bool(re.search(want, t))
        row = {"snippets": hit("\n".join(r.get("content", "") for r in found)), "whole pages": any(hit(c) for c in chunks)}
        bm = BM25Okapi([words(c) for c in chunks]).get_scores(words(q)) if chunks else []
        by_bm = sorted(range(len(chunks)), key=lambda i: -bm[i])
        t0 = time.time()
        near = by_bm[:KEEP]
        times = ""
        if chunks:
            for budget in (3000, 4500):  # every page gets the same share, best passages first
                at, share, used_text = 0, budget // max(1, sum(1 for pg in pages if pg)), []
                for pg in pages:
                    own = sorted(range(at, at + len(pg)), key=lambda i: -bm[i])
                    used_text.append(picked(own, chunks, share + PASSAGE_CHARS // 2))
                    at += len(pg)
                row[f"bm25 per page {budget}"] = hit("\n".join(used_text))
            t0 = time.time()
            vq, *vs = embed([q] + [chunks[i] for i in near])
            t_24 = time.time() - t0
            sim = {i: sum(a * b for a, b in zip(vq, v)) for i, v in zip(near, vs)}
            by_both = sorted(near, key=lambda i: -sim[i])
            for budget in (3000, 4500):
                row[f"bm25 {budget}"] = hit(picked(by_bm, chunks, budget))
                row[f"bm25+bge {budget}"] = hit(picked(by_both, chunks, budget))
            times = f"bge of {len(near)} in {t_24:.1f} s"
        print(f"{q}\n   load {t_load:.1f} s, {[len(t) for _, t in docs]} chars, {len(chunks)} passages, {times}\n   " + "  ".join(f"{k}={'YES' if v else 'no'}" for k, v in row.items()), flush=True)
        for k, v in row.items():
            score[k] = score.get(k, 0) + v
    browser.close()
print("answer present, of", len(CASES), ":", score)
