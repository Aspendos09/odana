"""ocak: /audit answers only the Pi itself. usage: ocak_audit_local.py test|code"""

import sys
from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/ocak")


def edit(name: str, pairs: list[tuple[str, str]]) -> None:
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:70]!r}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


if sys.argv[1] == "test":
    edit(
        "test_safe_search.py",
        [
            (
                "class _MockSearXNG:\n",
                'def _lan_ip() -> str:\n'
                '    """Bu makinenin loopback olmayan adresi (paket göndermez); yoksa boş."""\n'
                "    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:\n"
                "        try:\n"
                '            s.connect(("192.0.2.1", 9))\n'
                "        except OSError:\n"
                '            return ""\n'
                "        ip = s.getsockname()[0]\n"
                '    return "" if ip.startswith("127.") else ip\n\n\n'
                "class _MockSearXNG:\n",
            ),
            (
                '        self.assertEqual(len(audit["entries"]), 1)\n\n\n',
                '        self.assertEqual(len(audit["entries"]), 1)\n\n'
                "    def test_audit_is_only_shown_to_the_machine_itself(self):\n"
                '        """Geçmişte ev halkının aramaları var: ağdaki başka cihaz göremez."""\n'
                "        lan = _lan_ip()\n"
                "        if not lan:\n"
                '            self.skipTest("loopback dışında adres yok")\n'
                "        srv = safe_search_proxy.create_server(\n"
                '            host="0.0.0.0",\n'
                "            port=0,\n"
                "            searxng_url=self.searx_url,\n"
                "            guard_url=self.guard_url,\n"
                "            audit_log=self.audit_path,\n"
                "        )\n"
                "        threading.Thread(target=srv.serve_forever, daemon=True).start()\n"
                "        try:\n"
                "            port = srv.server_address[1]\n"
                '            _http_req(f"http://127.0.0.1:{port}/search?q=hediye+fikirleri")\n'
                '            for path in ("/audit", "/audit/", "/%61udit", "//audit", "/audit?limit=10"):\n'
                "                with self.subTest(path=path):\n"
                '                    status, _, body = _http_req(f"http://{lan}:{port}{path}")\n'
                "                    self.assertEqual(status, 403)\n"
                '                    self.assertNotIn("hediye", json.dumps(body))\n'
                '            self.assertEqual(_http_req(f"http://{lan}:{port}/health")[0], 200)\n'
                '            status, _, own = _http_req(f"http://127.0.0.1:{port}/audit")\n'
                "            self.assertEqual(status, 200)\n"
                '            self.assertEqual(own["entries"][-1]["query"], "hediye fikirleri")\n'
                "        finally:\n"
                "            srv.shutdown()\n"
                "            srv.server_close()\n\n\n",
            ),
        ],
    )
else:
    edit(
        "safe_search_proxy.py",
        [
            (
                "yeniden kurulan istek gider.\n",
                "yeniden kurulan istek gider.\n\n"
                "Gizlilik: /audit ev halkının aramalarını gösterir; yalnız bu makineden\n"
                "(loopback) istenirse cevaplanır. /health sorgu içermez, ağa açıktır.\n",
            ),
            ("import datetime\nimport json\n", "import datetime\nimport ipaddress\nimport json\n"),
            (
                "def tcp_reachable(",
                "def _is_loopback(address: str) -> bool:\n"
                '    """İstek bu makineden mi geldi (127.0.0.0/8, ::1, ::ffff:127.x)?"""\n'
                "    try:\n"
                '        ip = ipaddress.ip_address(address.split("%", 1)[0])\n'
                "    except ValueError:\n"
                "        return False\n"
                '    mapped = getattr(ip, "ipv4_mapped", None)\n'
                "    return (mapped or ip).is_loopback\n\n\n"
                "def tcp_reachable(",
            ),
            (
                '            if clean == "/audit":\n',
                '            if clean == "/audit":\n'
                '                if not _is_loopback(self.client_address[0] if self.client_address else ""):\n'
                '                    self._send_json(403, {"error": "Arama geçmişi yalnızca Pi üzerinden görülebilir."})\n'
                "                    return\n",
            ),
        ],
    )
    edit(
        "EV_LLM_KURULUM_DOKUMANTASYONU.md",
        [
            (
                "özel IP, prompt injection işaretleri) engellenir ve hassas veriler logda `[REDACTED]` olarak maskelenir.\n",
                "özel IP, prompt injection işaretleri) engellenir ve hassas veriler logda `[REDACTED]` olarak maskelenir.\n"
                "  - **Arama geçmişi (`/audit`):** ev halkının aramalarını içerir, yalnız Pi'nin kendisinden açılır. PC'den bakmak için: `ssh aspendos@192.168.1.193 curl -s http://127.0.0.1:8890/audit`.\n",
            )
        ],
    )
print("ok", sys.argv[1])
