"""page_reader: once a page was read, snippets of unread pages are not passed on.
usage: ocak_unread_snippets.py test|code"""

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
    path = ROOT / "test_page_reader.py"
    text = path.read_text(encoding="utf-8")
    a = text.index("    def test_only_readable_pages_are_loaded_and_failures")
    b = text.index("    def test_the_reader_needs_the_egress_proxy", a)
    path.write_text(
        text[:a]
        + '''    def _results(self, *names):
        return [{"url": f"https://{n}.example/", "title": n, "content": f"{n} kısa"} for n in names]

    def test_files_and_local_addresses_are_never_loaded(self):
        results = [{"url": "https://a.example/belge.pdf", "content": "pdf"}, {"url": "file:///etc/passwd", "content": "yerel"}, *self._results("b")]
        asked = []
        page_reader.enrich_results("kedi", results, lambda urls: asked.extend(urls) or [""] * len(urls), pages=2, budget=1000)
        self.assertEqual(asked, ["https://b.example/"])

    def test_read_pages_come_first_and_old_snippets_are_dropped(self):
        """Canlı denemede model, açılamayan sitenin özetindeki eski 27 dereceye inandı."""
        results = self._results("eski", "mgm", "c")
        results[0]["content"] = "Ankara hava 27 derece"
        count = page_reader.enrich_results("Ankara hava", results, lambda urls: ["", "Ankara ANLIK DURUM 5,4", ""], pages=3, budget=1000)
        self.assertEqual(count, 1)
        self.assertEqual([r["title"] for r in results], ["mgm", "eski", "c"])
        self.assertIn("5,4", results[0]["content"])
        self.assertNotIn("27", results[1]["content"])

    def test_the_next_results_replace_pages_that_do_not_open(self):
        results = self._results("a", "b", "c", "d", "e", "f")
        asked = []

        def load(urls):
            asked.extend(urls)
            return ["" if "a." in u else f"kedi maması {u}" for u in urls]

        self.assertEqual(page_reader.enrich_results("kedi maması", results, load, pages=2, budget=1000), 2)
        self.assertEqual(len(asked), 2 + page_reader.SPARE_PAGES)
        self.assertEqual([r["title"] for r in results[:2]], ["b", "c"])

    def test_without_any_page_the_snippets_stay(self):
        results = self._results("a", "b")
        self.assertEqual(page_reader.enrich_results("kedi", results, lambda urls: ["", ""], pages=2, budget=1000), 0)
        self.assertEqual([r["content"] for r in results], ["a kısa", "b kısa"])

'''
        + text[b:],
        encoding="utf-8",
    )
else:
    path = ROOT / "page_reader.py"
    text = path.read_text(encoding="utf-8")
    a = text.index("def enrich_results(")
    b = text.index("def _readable(", a)
    text = (
        text[:a]
        + '''def enrich_results(query: str, results: list[dict], load: Callable[[list[str]], list[str]], *, pages: int, budget: int) -> int:
    """En çok `pages` sonucun content alanını sayfasından seçilen metinle değiştirir; sayısını döndürür.

    results yerinde değişir: okunan sayfalar başa gelir. En az bir sayfa okunduysa ötekilerin
    kısa metni silinir; arama özetleri eski olabiliyor ve küçük model sayfa yerine onlara
    inanabiliyor. Hiçbiri okunamadıysa sonuçlar olduğu gibi kalır.
    """
    tried = [r for r in results if _readable(r.get("url", ""))][: pages + SPARE_PAGES]
    if not tried:
        return 0
    texts = load([r["url"] for r in tried])
    read: list[dict] = []
    page_texts: list[str] = []
    for result, text in zip(tried, texts):
        related = bool(text) and any(bm25_scores(query, split_passages(text)))
        if related and text not in page_texts and len(read) < pages:  # aynı sayfa iki adresle gelebilir
            read.append(result)
            page_texts.append(text)
    if not read:
        return 0
    for result, picked in zip(read, pick_passages(query, page_texts, budget)):
        result["content"] = picked
    others = [r for r in results if not any(r is x for x in read)]
    for result in others:
        result["content"] = UNREAD_NOTE
    results[:] = [*read, *others]
    return len(read)


'''
        + text[b:]
    )
    old = "SETTLE_MS = 800"
    assert text.count(old) == 1
    text = text.replace(old, "SPARE_PAGES = 2  # açılmayan sayfaların yerine denenecek sonraki sonuçlar\nUNREAD_NOTE = \"(Bu sayfa okunmadı.)\"\n" + old)
    old = "- Bir hata ya da gecikme aramayı bozmaz: okunamayan sonuç eski kısa metniyle kalır.\n"
    assert text.count(old) == 1
    text = text.replace(old, "- Bir hata ya da gecikme aramayı bozmaz: hiç sayfa okunamazsa kısa metinler kalır.\n")
    path.write_text(text, encoding="utf-8")
print("ok")
