"""A home evening on the PC's llama-swap: two people chat in turn, Open WebUI
summarizes one chat in the background, game mode empties the GPU, both go on.

Prints each step's wall time and cached tokens. Thinking is off and replies are
short, so the times show loading and prompt processing.
Usage (Windows Python): py home_scenario.py BASE_URL LABEL
"""

import json
import sys
import time
import urllib.request

BASE, LABEL = sys.argv[1].rstrip("/"), sys.argv[2]


def document(name: str, words: int) -> str:
    items = [f"{name} notu {i}: raf {i % 89}, kutu {i % 37}, durum tamam." for i in range(words // 9)]
    return " ".join(items)


def ask(model: str, messages: list[dict]) -> tuple[str, dict, float]:
    body = {
        "model": model, "messages": messages, "max_tokens": 48, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(request, timeout=900) as r:
        reply = json.loads(r.read())
    return reply["choices"][0]["message"]["content"], reply["usage"], time.monotonic() - t0


def unload() -> None:
    urllib.request.urlopen(BASE + "/unload", timeout=60).read()
    time.sleep(3)


chats = {
    "A": [{"role": "system", "content": "Kısa ve Türkçe yanıt ver."}, {"role": "user", "content": document("Ayşe", 3500) + " Kaç not var, kısaca?"}],
    "B": [{"role": "system", "content": "Kısa ve Türkçe yanıt ver."}, {"role": "user", "content": document("Baran", 3000) + " Son not hangisi?"}],
}
total = 0.0


def turn(who: str, title: str, question: str = "") -> None:
    global total
    if question:
        chats[who].append({"role": "user", "content": question})
    text, usage, seconds = ask("qwen3.5-9b", chats[who])
    chats[who].append({"role": "assistant", "content": text})
    total += seconds
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    print(f"{LABEL}  {title:44s} {seconds:6.1f} s  prompt={usage['prompt_tokens']:6d} cached={cached:6d}")


unload()
ask("qwen3.5-9b", [{"role": "user", "content": "Selam"}])  # model load, not counted
turn("A", "A: uzun belge, ilk soru")
turn("B", "B: uzun belge, ilk soru")
turn("A", "A: ikinci soru", "Peki ilk not hangisi?")
turn("B", "B: ikinci soru", "Peki ilk not hangisi?")
_, usage, seconds = ask("qwen3.5-9b-fast", chats["A"] + [{"role": "user", "content": "Bu sohbeti bir cümleyle özetle."}])
total += seconds
print(f"{LABEL}  {'arka plan özeti (A)':44s} {seconds:6.1f} s  prompt={usage['prompt_tokens']:6d} cached={usage['prompt_tokens_details']['cached_tokens']:6d}")
turn("B", "B: üçüncü soru", "Kaç raf geçiyor?")
time.sleep(6)  # people pause; the disk save runs when the server is idle
unload()
turn("A", "A: model boşaltıldıktan sonra", "Teşekkürler, bir soru daha: kutu 5 hangi notlarda?")
turn("B", "B: model boşaltıldıktan sonra", "Teşekkürler, raf 3 hangi notlarda?")
print(f"{LABEL}  TOPLAM {total:.1f} s")
