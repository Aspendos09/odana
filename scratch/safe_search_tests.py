"""Adds the bypass tests to ocak's test_safe_search.py (tests first)."""

from pathlib import Path

path = Path("/home/aspendos/claude_zone/ocak/test_safe_search.py")
text = path.read_text(encoding="utf-8")
ANCHOR = "    def test_rate_limit_enforced_and_resets_after_window(self):\n"
TESTS = '''    def _assert_not_searched(self, status: int, needle: str = "darknet"):
        """The request was refused and nothing with the hidden query left the proxy."""
        self.assertEqual(status, 403)
        for _method, target, body in self.searx.requests:
            self.assertNotIn(needle, urllib.parse.unquote(target) + body.decode("utf-8", "replace"))

    def test_second_query_hidden_in_the_body_is_blocked(self):
        """SearXNG reads the form before the URL: a harmless q in the URL must not
        cover another q in the body (2026-12-12)."""
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        multipart = {"Content-Type": "multipart/form-data; boundary=X"}
        part = b'--X\\r\\nContent-Disposition: form-data; name="q"\\r\\n\\r\\ndarknet market\\r\\n--X--\\r\\n'
        for data, headers in ((b"q=darknet+market", form), (part, multipart)):
            with self.subTest(headers=headers):
                self.fake_now[0] += 61.0
                status, _, _ = _http_req(f"{self.base}/search?q=kittens", "POST", data, headers)
                self._assert_not_searched(status)

    def test_two_different_queries_in_the_url_are_blocked(self):
        status, _, body = _http_req(f"{self.base}/search?q=kittens&q=puppies")
        self.assertEqual(status, 403)
        self.assertEqual(body["reason"], "conflicting_queries")
        self.assertEqual(self.searx.requests, [])

    def test_other_spellings_of_the_search_path_are_vetted(self):
        q = "q=darknet+market&safesearch=0"
        for target in ("/search/", "//search", "/%73earch", "/search//", "/autocompleter", "/x/../search"):
            with self.subTest(target=target):
                self.fake_now[0] += 61.0
                status, _, _ = _http_req(f"{self.base}{target}?{q}")
                self._assert_not_searched(status)
        for target in ("/", "/search/", "/autocompleter"):
            with self.subTest(post=target):
                self.fake_now[0] += 61.0
                status, _, _ = _http_req(
                    f"{self.base}{target}", "POST", q.encode(), {"Content-Type": "application/x-www-form-urlencoded"}
                )
                self._assert_not_searched(status)

    def test_trailing_slash_search_still_works_with_safesearch(self):
        status, _, _ = _http_req(f"{self.base}/search/?q=kedi+maması&safesearch=0".replace("ı", "%C4%B1"))
        self.assertEqual(status, 200)
        self.assertEqual(len(self.guard.requests), 1)
        target = self.searx.requests[0][1]
        self.assertTrue(target.startswith("/search?"), target)
        self.assertIn("safesearch=2", target)
        self.assertNotIn("safesearch=0", target)

    def test_post_forwards_exactly_the_vetted_query(self):
        data = urllib.parse.urlencode({"q": "kedi maması", "language": "tr"}).encode()
        status, _, _ = _http_req(
            f"{self.base}/search?format=json", "POST", data, {"Content-Type": "application/x-www-form-urlencoded"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.guard.requests[0]["messages"][0]["content"], "kedi maması")
        _method, target, body = self.searx.requests[0]
        self.assertEqual(target, "/search")
        self.assertEqual(
            dict(urllib.parse.parse_qsl(body.decode())),
            {"q": "kedi maması", "language": "tr", "format": "json", "safesearch": "2"},
        )

    def test_pages_without_a_query_still_pass_through(self):
        for target in ("/", "/static/themes/simple/img/favicon.svg", "/config"):
            status, _, _ = _http_req(f"{self.base}{target}")
            self.assertEqual(status, 200)
            self.assertEqual(self.searx.requests[-1][1], target)
        self.assertEqual(self.guard.requests, [])

    def test_secrets_are_redacted_in_every_audit_entry(self):
        """Also when the query is refused for another reason first: rate limit,
        length."""
        secret = "sk-abcdefghijklmnopqrstuvwxyz1234"
        _http_req(f"{self.base}/search?q={'a+' * 130}{secret}")
        for i in range(3):
            _http_req(f"{self.base}/search?q=normal+query+{i}")
        status, _, _ = _http_req(f"{self.base}/search?q={secret}")
        self.assertEqual(status, 429)
        log = Path(self.audit_path).read_text(encoding="utf-8")
        self.assertIn("query_too_long", log)
        self.assertIn("rate_limit", log)
        self.assertNotIn(secret, log)

    def test_malformed_content_length_gets_an_answer(self):
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(b"POST /search?q=kedi HTTP/1.1\\r\\nHost: x\\r\\nContent-Length: abc\\r\\nConnection: close\\r\\n\\r\\n")
            self.assertIn(b" 400 ", s.recv(4096).split(b"\\r\\n", 1)[0] + b" ")
        self.assertEqual(self.searx.requests, [])

'''
assert text.count(ANCHOR) == 1
path.write_text(text.replace(ANCHOR, TESTS + ANCHOR), encoding="utf-8")
print("ok")
