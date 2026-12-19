"""ocak: Turkish searches by default; pages opened in order of how well title and
snippet cover the question. usage: ocak_search_order.py test|code"""

import sys
from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/ocak")


def edit(name: str, pairs: list[tuple[str, str]]) -> None:
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:80]!r}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


if sys.argv[1] == "test":
    edit(
        "test_page_reader.py",
        [
            (
                "    def test_without_any_page_the_snippets_stay(self):\n",
                "    def test_results_that_cover_the_question_are_opened_first(self):\n"
                '        """2026-12-12: "ankara hava durumu" Vikipedi, İngilizce Vikipedi ve valiliği açtı."""\n'
                "        results = [\n"
                '            {"url": "https://tr.wikipedia.org/wiki/Ankara", "title": "Ankara - Vikipedi", "content": "Türkiye\'nin başkenti"},\n'
                '            {"url": "https://en.wikipedia.org/wiki/Ankara", "title": "Ankara - Wikipedia", "content": "Capital of Turkey"},\n'
                '            {"url": "https://www.ankara.gov.tr/", "title": "T.C. Ankara Valiliği", "content": "Haberler"},\n'
                '            {"url": "https://www.mgm.gov.tr/ankara", "title": "Ankara Hava Durumu", "content": "5 günlük tahmin"},\n'
                '            {"url": "https://hava.example/", "title": "Hava", "content": "Ankara için güncel hava durumu"},\n'
                "        ]\n"
                "        asked = []\n\n"
                "        def load(urls):\n"
                "            asked.extend(urls)\n"
                '            return [f"Ankara hava durumu {u}" for u in urls]\n\n'
                '        page_reader.enrich_results("ankara güncel hava durumu", results, load, pages=1, budget=1000)\n'
                '        self.assertEqual(asked[:2], ["https://hava.example/", "https://www.mgm.gov.tr/ankara"])\n'
                '        self.assertEqual(results[0]["url"], "https://hava.example/")\n\n'
                "    def test_equally_good_results_keep_the_engines_order(self):\n"
                '        results = self._results("a", "b", "c")\n'
                "        asked = []\n"
                '        page_reader.enrich_results("kedi", results, lambda urls: asked.extend(urls) or [""] * len(urls), pages=3, budget=1000)\n'
                '        self.assertEqual(asked, [r["url"] for r in results])\n\n'
                "    def test_without_any_page_the_snippets_stay(self):\n",
            ),
            (
                "    def test_other_formats_are_not_read(self):\n",
                "    def test_a_search_without_a_language_is_turkish(self):\n"
                '        """Bing dilsiz aramada "hava durumu"nu yok sayıp yalnız "ankara" sonuçları verdi."""\n'
                '        self._search(extra="&format=json&language=all")\n'
                '        self._search(q="baska+soru")\n'
                '        self._search(q="weather", extra="&format=json&language=en")\n'
                '        sent = [safe_search_proxy.urllib.parse.parse_qs(path.partition("?")[2])["language"] for _, path, _ in self.searx.requests]\n'
                '        self.assertEqual(sent, [["tr"], ["tr"], ["en"]])\n\n'
                "    def test_other_formats_are_not_read(self):\n",
            ),
        ],
    )
else:
    edit(
        "page_reader.py",
        [
            (
                '    tried = [r for r in results if _readable(r.get("url", ""))][: pages + SPARE_PAGES]\n',
                '    readable = [r for r in results if _readable(r.get("url", ""))]\n'
                "    readable.sort(key=lambda r: -_coverage(query, r))  # eşitlerde motorun sırası korunur\n"
                "    tried = readable[: pages + SPARE_PAGES]\n",
            ),
            (
                "def _readable(url: str) -> bool:\n",
                "def _coverage(query: str, result: dict) -> int:\n"
                '    """Sorunun kaç farklı kelimesi başlıkta ya da özette geçiyor."""\n'
                "    return len(set(words(query)) & set(words(f\"{result.get('title', '')} {result.get('content', '')}\")))\n\n\n"
                "def _readable(url: str) -> bool:\n",
            ),
            (
                "    results yerinde değişir:",
                "    Önce başlığı ve özeti sorunun en çok kelimesini taşıyan sonuçlar açılır.\n    results yerinde değişir:",
            ),
        ],
    )
    edit(
        "safe_search_proxy.py",
        [
            (
                "RESULT_CACHE_SECONDS, RESULT_CACHE_ENTRIES = 600, 50\n",
                "RESULT_CACHE_SECONDS, RESULT_CACHE_ENTRIES = 600, 50\n"
                "# Open WebUI language=all gönderir; Bing o zaman \"ankara hava durumu\"nda yalnız \"ankara\"yı arıyor.\n"
                'DEFAULT_LANGUAGE = "tr"\n',
            ),
            (
                '            encoded = urllib.parse.urlencode([("q", query_text), *params, ("safesearch", "2")])\n',
                '            if not any(k == "language" and v not in ("", "all") for k, v in params):\n'
                '                params = [*((k, v) for k, v in params if k != "language"), ("language", DEFAULT_LANGUAGE)]\n'
                '            encoded = urllib.parse.urlencode([("q", query_text), *params, ("safesearch", "2")])\n',
            ),
        ],
    )
print("ok", sys.argv[1])
