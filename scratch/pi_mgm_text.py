"""What text mgm.gov.tr's Ankara page holds after 1.5, 4 and 8 s, loaded as the
passage probe does (images and styles blocked) and as a normal browser does."""

import re
import time

from playwright.sync_api import sync_playwright

URL = "https://www.mgm.gov.tr/tahmin/il-ve-ilceler.aspx?il=Ankara"
with sync_playwright() as p:
    browser = p.chromium.connect("ws://127.0.0.1:3001", timeout=20000)
    for blocked in (True, False):
        context = browser.new_context(locale="tr-TR")
        if blocked:
            context.route(re.compile(r"\.(png|jpe?g|gif|webp|svg|woff2?|mp4|css)(\?|$)"), lambda r: r.abort())
        page = context.new_page()
        t0 = time.time()
        page.goto(URL, timeout=20000, wait_until="domcontentloaded")
        print(f"\nblocked={blocked} domcontentloaded {time.time()-t0:.1f} s")
        for wait in (1500, 2500, 4000):
            page.wait_for_timeout(wait)
            text = re.sub(r"\s+", " ", page.inner_text("body"))
            print(f"  {time.time()-t0:.1f} s: {len(text)} chars, degree signs: {text.count('°')}, unfilled {{{{: {text.count('{{')}")
        at = text.find("Sıcaklık")
        print("  ", text[max(0, at - 200) : at + 500])
        context.close()
    browser.close()
