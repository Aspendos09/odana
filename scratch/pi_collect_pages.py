"""Loads search results' pages on the Pi as the planned page reader would (async,
own deadline, through the egress proxy) and prints them as JSON on stdout, to
tune passage picking offline. Log on stderr."""

import asyncio
import json
import re
import sys
import time
import urllib.parse
import urllib.request

from playwright.async_api import async_playwright

QUESTIONS = [
    "Ankara'da bugün hava kaç derece", "İstanbul hava durumu bugün", "İzmir'de yarın yağmur var mı",
    "Raspberry Pi 5 resmi güç adaptörü kaç amper", "2028 Avrupa Futbol Şampiyonası hangi ülkelerde",
    "2026 asgari ücret net kaç TL", "Mercimek çorbası kaç dakika pişer", "Python 3.14 ne zaman çıktı",
    "Kedi günde kaç gram kuru mama yer", "dolar kaç TL", "Ankara İstanbul hızlı tren kaç saat sürüyor",
    "Van Gölü'nün derinliği ne kadar", "RX 6700 XT kaç GB bellek", "Kurşun kalem lekesi nasıl çıkar",
]
PROXY = "http://172.17.0.1:8891"  # the egress proxy as seen from the docker bridge
TEXT_JS = """() => { document.querySelectorAll('nav,footer,aside,script,style,noscript,[role=navigation]').forEach(e => e.remove());
  return document.body ? document.body.innerText : '' }"""


def search(q):
    with urllib.request.urlopen("http://127.0.0.1:8888/search?format=json&safesearch=2&q=" + urllib.parse.quote(q), timeout=30) as r:
        return json.loads(r.read())["results"][:3]


async def read(context, url):
    page = await context.new_page()
    try:
        await page.goto(url, timeout=7000, wait_until="domcontentloaded")
        await page.wait_for_timeout(800)
        return await page.evaluate(TEXT_JS)
    except Exception as e:
        print("   failed", url[:70], str(e).split("\n")[0][:110], file=sys.stderr)
        return ""
    finally:
        await page.close()


async def main():
    out = []
    async with async_playwright() as p:
        for q in QUESTIONS:
            results = search(q)
            t0 = time.time()
            browser = await p.chromium.connect("ws://127.0.0.1:3001", timeout=8000)
            t1 = time.time()
            context = await browser.new_context(locale="tr-TR", proxy={"server": PROXY}, accept_downloads=False)
            await context.route(re.compile(r"\.(png|jpe?g|gif|webp|svg|ico|woff2?|ttf|mp4|webm)(\?|$)", re.I), lambda r: r.abort())
            texts = await asyncio.gather(*(read(context, r["url"]) for r in results))
            await browser.close()
            print(f"{q}: connect {t1-t0:.1f} s, pages {time.time()-t1:.1f} s, {[len(t) for t in texts]}", file=sys.stderr, flush=True)
            out.append({"q": q, "results": [{"url": r["url"], "title": r["title"], "content": r.get("content", ""), "text": t} for r, t in zip(results, texts)]})
    print(json.dumps(out, ensure_ascii=False))


asyncio.run(main())
