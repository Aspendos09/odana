"""Closes the query bypasses of ocak's safe_search_proxy.py."""

from pathlib import Path

path = Path("/home/aspendos/claude_zone/ocak/safe_search_proxy.py")
text = path.read_text(encoding="utf-8")


def swap(old: str, new: str) -> None:
    global text
    if text.count(old) != 1:
        raise SystemExit(f"{text.count(old)} matches for {old[:80]!r}")
    text = text.replace(old, new)


def swap_block(start: str, end: str, new: str) -> None:
    """Replaces from start up to (not including) the next end."""
    global text
    if text.count(start) != 1:
        raise SystemExit(f"{text.count(start)} matches for {start[:80]!r}")
    a = text.index(start)
    text = text[:a] + new + text[text.index(end, a) :]


swap(
    "  - SearXNG'ye giden her sorguda safesearch=2 zorlanır\n",
    "  - SearXNG'ye giden her sorguda safesearch=2 zorlanır\n"
    "\n"
    "Atlatma koruması: `q` taşıyan her istek ya denetlenir ya reddedilir. Arama yolu\n"
    "çözülüp sadeleştirilir (/search/, /%73earch = /search), URL ile gövdede farklı\n"
    "sorgu varsa istek reddedilir ve SearXNG'ye gelen istek değil, denetlenen sorguyla\n"
    "yeniden kurulan istek gider.\n",
)

# --- redaction: one place that knows what a secret is -----------------------
swap_block(
    "    if not isinstance(query, str) or not query.strip():\n        return False, \"empty_query\", False\n",
    "    for reason, pat in _PROMPT_INJECTION_PATTERNS:\n",
    '''    if not isinstance(query, str) or not query.strip():
        return False, "empty_query", False

    # Başka bir nedenle reddedilen sorgu da sır içerebilir: günlükte gizlenir.
    secret = sensitive_reason(query)
    redact = secret is not None

    if re.search(r"[\\x00-\\x1f\\x7f]", query):
        return False, "control_chars_or_newline", redact

    cleaned = query.strip()
    if len(cleaned) > max_chars:
        return False, f"query_too_long_chars>{max_chars}", redact

    words = cleaned.split()
    if len(words) > max_words:
        return False, f"query_too_many_words>{max_words}", redact

    for reason, pat in _DARKNET_PATTERNS:
        if pat.search(cleaned):
            return False, reason, redact

    for reason, pat in _HARD_BLOCK_PATTERNS:
        if pat.search(cleaned):
            return False, reason, redact

    if secret is not None:
        return False, secret, True

''',
)
a = text.index("def check_stage1(")
text = (
    text[:a]
    + '''def sensitive_reason(query: str) -> str | None:
    """Sorguda yerel yol, anahtar, kişisel veri veya kart numarası varsa kuralın adı, yoksa None."""
    for rules in (_EXFIL_PATH_PATTERNS, _EXFIL_SECRET_PATTERNS, _PII_PATTERNS):
        for reason, pat in rules:
            if pat.search(query):
                return reason
    for match in _CARD_CANDIDATE_RE.finditer(query):
        if _luhn_valid(re.sub(r"[ -]", "", match.group(0))):
            return "pii_credit_card"
    return None


'''
    + text[a:]
)

# --- request parsing ---------------------------------------------------------
swap_block(
    "def _enforce_safesearch_query_string(raw_query: str) -> str:\n",
    "def make_handler(\n",
    '''def _normalized_path(raw_path: str) -> str:
    """SearXNG'nin göreceği yol: yüzde kodları çözülür, yinelenen ve sondaki / atılır."""
    decoded = urllib.parse.unquote(raw_path)
    return "/" + "/".join(part for part in decoded.split("/") if part)


def _merge_search_params(*sources: list[tuple[str, str]]) -> tuple[list[str], list[tuple[str, str]]]:
    """(birbirinden farklı q değerleri, öteki parametreler). safesearch atılır; onu proxy koyar."""
    pairs = [pair for source in sources for pair in source]
    queries = list(dict.fromkeys(v for k, v in pairs if k == "q" and v))
    others = [(k, v) for k, v in pairs if k != "q" and k.lower() != "safesearch"]
    return queries, others


def _parse_body_params(body: bytes, content_type: str) -> list[tuple[str, str]] | None:
    """Gövdedeki parametreler; biçimi denetlenemiyorsa None (istek reddedilmeli)."""
    if not body:
        return []
    kind = content_type.split(";", 1)[0].strip().lower()
    if kind == "application/x-www-form-urlencoded":
        return urllib.parse.parse_qsl(body.decode("utf-8", errors="replace"), keep_blank_values=True)
    if kind == "application/json":
        try:
            data = json.loads(body.decode("utf-8"))
        except ValueError:
            return None
        return [(str(k), str(v)) for k, v in data.items()] if isinstance(data, dict) else None
    return None


''',
)

# --- handler -------------------------------------------------------------------
swap(
    "        def _evaluate_and_forward_search(self, method: str, query_text: str, raw_qs: str, body: bytes | None, content_type: str):\n"
    '            client_ip = self.client_address[0] if self.client_address else ""\n',
    '''        def _refuse(self, reason: str, query_text: str = ""):
            """Denetlenemeyen istek: SearXNG'ye gitmez, günlüğe yazılır."""
            client_ip = self.client_address[0] if self.client_address else ""
            inc_stat("blocked_stage1")
            logger.record(
                decision="block",
                stage="stage1",
                reason=reason,
                query=query_text,
                redact=sensitive_reason(query_text) is not None,
                client_ip=client_ip,
            )
            self.log_message("BLOCK [stage1:%s] ip=%s", reason, client_ip)
            self._send_json(block_status, {"blocked": True, "stage": "stage1", "reason": reason})

        def _search(self, method: str, url_params: list[tuple[str, str]], body_params: list[tuple[str, str]] | None):
            """URL ve gövdeden tek sorguyu çıkarır, denetler ve iletir."""
            if body_params is None:
                self._refuse("unsupported_body_type")
                return
            queries, others = _merge_search_params(url_params, body_params)
            if len(queries) > 1:
                self._refuse("conflicting_queries", " | ".join(queries))
                return
            self._evaluate_and_forward_search(method, queries[0] if queries else "", others)

        def _evaluate_and_forward_search(self, method: str, query_text: str, params: list[tuple[str, str]]):
            client_ip = self.client_address[0] if self.client_address else ""
''',
)
swap(
    '                    reason=f"rate_limit_exceeded_retry_{retry_after}s",\n'
    "                    query=query_text,\n"
    "                    redact=False,\n",
    '                    reason=f"rate_limit_exceeded_retry_{retry_after}s",\n'
    "                    query=query_text,\n"
    "                    redact=sensitive_reason(query_text) is not None,\n",
)
swap_block(
    "            # Katman 2: SearXNG'ye safesearch=2 zorunlu olarak ilet\n",
    "        def do_GET(self):\n",
    '''            # Denetlenen sorguyla yeniden kurulan istek; safesearch=2 zorunlu.
            encoded = urllib.parse.urlencode([("q", query_text), *params, ("safesearch", "2")])
            if method == "GET":
                self._proxy_passthrough("GET", f"/search?{encoded}")
                return
            self._proxy_passthrough(
                "POST",
                "/search",
                body=encoded.encode("ascii"),
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )

''',
)
swap(
    '''        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            clean = parsed.path
''',
    '''        def do_GET(self):
            raw_path, _, raw_qs = self.path.partition("?")
            clean = _normalized_path(raw_path)
            params = urllib.parse.parse_qsl(raw_qs, keep_blank_values=True)
''',
)
swap(
    "                qs = urllib.parse.parse_qs(parsed.query)\n                try:\n",
    "                qs = urllib.parse.parse_qs(raw_qs)\n                try:\n",
)
swap_block(
    "            qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)\n"
    '            if clean == "/search" or (clean == "/" and "q" in qs):\n',
    "    return SafeSearchHandler\n",
    '''            has_query = any(k == "q" for k, _ in params)
            if clean == "/search" or (clean == "/" and has_query):
                self._search("GET", params, [])
                return
            if has_query:
                # Ör. /autocompleter: sorguyu denetimsiz dışarı verirdi.
                self._refuse("query_outside_search", " | ".join(v for k, v in params if k == "q"))
                return

            self._proxy_passthrough("GET", self.path)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0:
                self._send_json(400, {"error": "Geçersiz Content-Length."})
                return
            body = self.rfile.read(length) if length > 0 else b""
            raw_path, _, raw_qs = self.path.partition("?")
            # SearXNG'de arama dışındaki POST uçları sorgu taşır ya da ayar değiştirir.
            if _normalized_path(raw_path) not in ("/", "/search"):
                self._refuse("post_outside_search")
                return
            self._search(
                "POST",
                urllib.parse.parse_qsl(raw_qs, keep_blank_values=True),
                _parse_body_params(body, self.headers.get("Content-Type", "")),
            )

''',
)
path.write_text(text, encoding="utf-8")
print("ok")
