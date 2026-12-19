"""ocak: OpenCode card on the Home Hub; docs for page reading, engines, model menu."""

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


edit(
    "home_hub.html",
    [
        (
            '      {\n        id: "llama-swap-pc",\n',
            '      {\n        // PC\'deki WSL\'de çalışır ve yalnız o bilgisayardan açılır: ajan dosya\n'
            "        // değiştirip komut çalıştırabildiği için ağa açık değildir (opencode_ac.ps1).\n"
            '        id: "opencode",\n'
            '        name: "Kodlama Ajanı (OpenCode)",\n'
            '        iconKey: "terminal",\n'
            '        desc: "Projelerinde kod yazar ve inceler (Inkling, PC GPU). Yalnız bu iş için kurulu PC\'den açılır.",\n'
            '        section: "tools",\n'
            '        urlTemplate: "http://127.0.0.1:49374",\n'
            '        mode: "tab",\n'
            "        builtin: true\n"
            "      },\n"
            '      {\n        id: "llama-swap-pc",\n',
        )
    ],
)
doc = ROOT / "EV_LLM_KURULUM_DOKUMANTASYONU.md"
text = doc.read_text(encoding="utf-8")
mark = "  - **Arama geçmişi (`/audit`):**"
assert text.count(mark) == 1
text = text.replace(
    mark,
    "  - **Sayfa okuma (`page_reader.py`, `--read-pages 3`):** arama motorunun kısa metni cevabı çoğu zaman içermez, bazen eskidir (denemede Aralık'ta \"27°C\"). İzin verilen aramada ilk 3 sayfa Playwright ile, `egress_proxy` üzerinden açılır; soruyla ilgili ~1000 token seçilip modele verilir (kelime eşleşmesi, model kullanmaz). Sayfa okunduysa okunamayan sitelerin özeti verilmez. Pi'de ölçüm: sayfalar 2-4 s, cevap 28-44 s. `--with-playwright` kurulu değilse kapalıdır.\n"
    "  - **Evin IP'si engellenmesin:** 2026-12-12'de art arda ~30 deneme araması DuckDuckGo'nun doğrulama istemesine yol açtı. Aynı arama 10 dakika bellekten cevaplanır, Bing ikinci motordur. Toplu deneme yapma; `127.0.0.1:8888`'e doğrudan sorma (dakika sınırını atlar).\n"
    + mark,
)
doc.write_text(text, encoding="utf-8")
edit(
    "README.md",
    [
        (
            "| `agent_review.sh` |",
            "| `opencode_ac.ps1` | OpenCode'un tarayıcı arayüzünü açar (yalnız bu PC) |\n"
            "| `page_reader.py` | Arama sonuçlarının sayfalarını okuyup ilgili parçaları seçer (`safe_search_proxy.py` kullanır) |\n"
            "| `agent_review.sh` |",
        )
    ],
)
print("ok")
