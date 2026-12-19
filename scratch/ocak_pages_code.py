"""ocak: page reading behind the safe search, a result cache, Bing as the second engine."""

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


edit("test_safe_search.py", [('{"results": [{"title": "OK"}]', '{"results": [{"title": "OK", "url": "https://ornek.example/", "content": "kısa"}]')])

path = ROOT / "page_reader.py"
text = path.read_text(encoding="utf-8")
a = text.index("    Önce her sayfanın ilk parçası, sonra")
b = text.index('    return ["\\n".join(split[pi][i]', a)
text = (
    text[:a]
    + '''    Sıra: her sayfada konunun ilk geçtiği parça, bütün sayfalardan en yüksek puanlılar,
    sonra yer kalırsa ilgili sayfaların kalanı (kısa sayfa böylece bütün girer: tablodaki
    değerin yanında sorudaki kelimeler geçmeyebilir). Sorudan hiç iz taşımayan sayfa atılır.
    """
    split = [split_passages(p) for p in pages]
    flat = [(pi, i) for pi, parts in enumerate(split) for i in range(len(parts))]
    scores = dict(zip(flat, bm25_scores(query, [split[pi][i] for pi, i in flat])))
    matching = [key for key in flat if scores[key] > 0]
    first_mentions = list({pi: (pi, i) for pi, i in reversed(matching)}.values())[::-1]
    related = {pi for pi, _ in matching}
    ranked = sorted(matching, key=lambda key: -scores[key])
    rest = [key for key in flat if key[0] in related]
    chosen: set[tuple[int, int]] = set()
    used = 0
    for key in [*first_mentions, *ranked, *rest]:
        size = len(split[key[0]][key[1]]) + 1  # + satır sonu
        if key in chosen or used + size > budget:
            continue
        chosen.add(key)
        used += size
'''
    + text[b:]
)
text = text.replace(
    "- Seçim modelsizdir: BM25 (kelime eşleşmesi), Türkçe ekler için kelimenin ilk 5 harfi.\n"
    "  Her sayfanın ilk parçası da alınır; asıl bilgi çoğunlukla oradadır.\n",
    "- Seçim modelsizdir: BM25 (kelime eşleşmesi), Türkçe ekler için kelimenin ilk 5 harfi.\n",
)
path.write_text(text, encoding="utf-8")

edit(
    "safe_search_proxy.py",
    [
        (
            "Gizlilik: /audit ev halkının",
            "Sayfa okuma (--read-pages N, page_reader.py): izin verilen aramada ilk N sonucun kısa\n"
            "metni, sayfanın soruyla ilgili parçalarıyla değiştirilir (yalnız format=json). Aynı\n"
            "arama RESULT_CACHE_SECONDS içinde yinelenirse arama motoruna yeniden gidilmez: evin\n"
            "tek IP'si robot sayılıp engellenmesin.\n\n"
            "Gizlilik: /audit ev halkının",
        ),
        (
            "from typing import Callable\n",
            "from typing import Callable\n\nimport page_reader\n\n"
            "RESULT_CACHE_SECONDS, RESULT_CACHE_ENTRIES = 600, 50\n"
            "PAGE_TEXT_CHARS = 4500  # modele giden toplam sayfa metni (~1500 token, Pi'de ~23 s)\n",
        ),
        (
            '    block_status: int = 403,\n):\n    searx_base = searxng_url.rstrip("/")\n',
            "    block_status: int = 403,\n"
            "    page_loader: Callable[[list[str]], list[str]] | None = None,\n"
            "    read_pages: int = 0,\n"
            "    clock: Callable[[], float] | None = None,\n"
            '):\n    searx_base = searxng_url.rstrip("/")\n'
            "    now = clock or time.monotonic\n"
            "    results_lock = threading.Lock()\n"
            "    recent_results: collections.OrderedDict[str, tuple[float, dict]] = collections.OrderedDict()\n",
        ),
        (
            "        def _refuse(self, reason: str",
            "        def _send_json_results(self, query: str, encoded: str):\n"
            '            """JSON arama: yakın zamanda sorulduysa bellekten; yoksa SearXNG + sayfa metinleri."""\n'
            "            with results_lock:\n"
            "                hit = recent_results.get(encoded)\n"
            "            if hit and now() - hit[0] < RESULT_CACHE_SECONDS:\n"
            "                self._send_json(200, hit[1])\n"
            "                return\n"
            "            try:\n"
            '                with urllib.request.urlopen(f"{searx_base}/search?{encoded}", timeout=30) as resp:\n'
            "                    data = json.loads(resp.read())\n"
            '                results = data["results"]\n'
            "            except Exception as exc:\n"
            '                self._send_json(502, {"error": f"SearXNG upstream error: {exc}"})\n'
            "                return\n"
            "            if page_loader and read_pages > 0 and results:\n"
            "                started = time.monotonic()\n"
            "                try:\n"
            "                    count = page_reader.enrich_results(query, results, page_loader, pages=read_pages, budget=PAGE_TEXT_CHARS)\n"
            '                    self.log_message("PAGES %d okundu, %.1f s", count, time.monotonic() - started)\n'
            "                except Exception as exc:  # kısa metinler yine de işe yarar\n"
            '                    self.log_message("PAGES okunamadı: %s", exc)\n'
            "            if results:\n"
            "                with results_lock:\n"
            "                    recent_results[encoded] = (now(), data)\n"
            "                    recent_results.move_to_end(encoded)\n"
            "                    while len(recent_results) > RESULT_CACHE_ENTRIES:\n"
            "                        recent_results.popitem(last=False)\n"
            "            else:\n"
            '                self.log_message("SONUÇ YOK, cevap vermeyen motorlar: %s", data.get("unresponsive_engines"))\n'
            "            self._send_json(200, data)\n\n"
            "        def _refuse(self, reason: str",
        ),
        (
            '            encoded = urllib.parse.urlencode([("q", query_text), *params, ("safesearch", "2")])\n',
            '            encoded = urllib.parse.urlencode([("q", query_text), *params, ("safesearch", "2")])\n'
            '            if ("format", "json") in params:\n'
            "                self._send_json_results(query_text, encoded)\n"
            "                return\n",
        ),
        (
            '    audit_log: str = "",\n    clock: Callable[[], float] | None = None,\n) -> ThreadingHTTPServer:\n',
            '    audit_log: str = "",\n    clock: Callable[[], float] | None = None,\n'
            "    page_loader: Callable[[list[str]], list[str]] | None = None,\n"
            "    read_pages: int = 0,\n"
            ") -> ThreadingHTTPServer:\n",
        ),
        (
            "        audit_logger=logger,\n        block_status=block_status,\n    )\n",
            "        audit_logger=logger,\n        block_status=block_status,\n"
            "        page_loader=page_loader,\n        read_pages=read_pages,\n        clock=clock,\n    )\n",
        ),
        (
            "    args = parser.parse_args()\n",
            '    parser.add_argument("--read-pages", type=int, default=0, help="Metni okunacak sonuç sayısı (0 = kapalı)")\n'
            '    parser.add_argument("--playwright-ws", default="ws://127.0.0.1:3001")\n'
            '    parser.add_argument("--page-proxy", default="", help="egress_proxy adresi, Chromium\'un gördüğü hâliyle")\n'
            "    args = parser.parse_args()\n"
            "    reader = page_reader.PageReader(args.playwright_ws, args.page_proxy) if args.read_pages > 0 else None\n",
        ),
        (
            "        audit_log=args.audit_log,\n    )\n",
            "        audit_log=args.audit_log,\n        page_loader=reader.load if reader else None,\n        read_pages=args.read_pages,\n    )\n",
        ),
        (
            "max_per_min={args.max_per_minute})\",",
            "max_per_min={args.max_per_minute}, read_pages={args.read_pages})\",",
        ),
    ],
)

ENGINES = (
    "{i}# DuckDuckGo doğrulama isteyince arama kesilmesin: Bing varsayılan olarak kapalı gelir\n"
)
path = ROOT / "setup_rpi.sh"
text = path.read_text(encoding="utf-8")
old = "      - pypi\n\nserver:\n"
if text.count(old) != 2:
    raise SystemExit("engines block")
text = text.replace(old, "      - pypi\n\n# DuckDuckGo doğrulama isterse arama kesilmesin: Bing SearXNG'de kapalı gelir, burada açılır\nengines:\n  - name: bing\n    disabled: false\n\nserver:\n")
for old, new in [
    (
        '  ssh "${SSH_OPTS[@]}" "$TARGET" \'cat > "$HOME/egress_proxy.py"\' < "$SCRIPT_DIR/egress_proxy.py"\n',
        '  ssh "${SSH_OPTS[@]}" "$TARGET" \'cat > "$HOME/page_reader.py"\' < "$SCRIPT_DIR/page_reader.py"\n'
        '  ssh "${SSH_OPTS[@]}" "$TARGET" \'cat > "$HOME/egress_proxy.py"\' < "$SCRIPT_DIR/egress_proxy.py"\n',
    ),
    (
        'echo "==> safe-search-proxy.service (port 8890) kuruluyor..."\n',
        "# Sayfa okuma: Playwright konteyneri (--with-playwright) varsa açılır. Sayfalar egress proxy'den\n"
        "# geçer; konteyner onu docker köprüsünün adresinden görür.\n"
        'PAGE_ARGS=""\n'
        "if sudo docker ps --format '{{.Names}}' | grep -qx playwright; then\n"
        "  BRIDGE_IP=\"$(sudo docker network inspect bridge -f '{{(index .IPAM.Config 0).Gateway}}')\"\n"
        '  PAGE_ARGS=" --read-pages 3 --page-proxy http://${BRIDGE_IP:-172.17.0.1}:8891"\n'
        '  echo "    Sayfa okuma açık (ilk 3 sonuç)."\n'
        "else\n"
        '  echo "    Sayfa okuma kapalı: önce --with-playwright ile kur."\n'
        "fi\n\n"
        'echo "==> safe-search-proxy.service (port 8890) kuruluyor..."\n',
    ),
    ("--audit-log ${HOME}/.ocak_search_audit.jsonl\n", "--audit-log ${HOME}/.ocak_search_audit.jsonl${PAGE_ARGS}\n"),
]:
    if text.count(old) != 1:
        raise SystemExit(f"setup: {text.count(old)} matches for {old[:70]!r}")
    text = text.replace(old, new)
path.write_text(text, encoding="utf-8")
print("ok")
