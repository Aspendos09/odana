"""Server: stop working for a client that has gone. usage: abort_patch.py doc_test|code"""

import sys
from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")


def edit(name, pairs):
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:90]!r}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


if sys.argv[1] == "doc_test":
    edit("docs/ARCHITECTURE.md", [(
        "#### 4.7.1 Anthropic Messages:",
        "- **Giden istemci (2026-12-12):** bağlantı kapanınca (sohbette \"durdur\", kapatılan sekme, ölen ajan) iş bırakılır.\n"
        "  Önce cevap sonuna kadar üretiliyordu: 12.000 token'lık bir düşünme kartı 3,5 dakika tuttu, sıradaki istek bekledi.\n"
        "  Bağlantı her token'dan önce ve prompt okunurken her `kAbortCheckTokens` (2048) token'da yoklanır (veri beklemeden\n"
        "  okuma: kapalı bağlantı 0 bayt verir). Okunan kısım `consumed_`'da kalır; aynı istem yeniden gelirse oradan sürer.\n"
        "  Yazma yönünü kapatıp cevabı bekleyen (half-close) istemci gitmiş sayılır; bilinen istemciler bunu yapmıyor.\n\n"
        "#### 4.7.1 Anthropic Messages:")])
    edit("tests/test_server_http.py", [(
        "def test_loop_guard_stops_repeating_generation(native, tmp_path):\n",
        '''def _send_and_hang_up(url: str, body: dict) -> None:
    """Sends a whole request and closes the connection without reading the reply."""
    host, port = url.split("/")[2].split(":")
    data = json.dumps(body).encode()
    with socket.create_connection((host, int(port)), timeout=10) as s:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\\r\\nHost: x\\r\\nContent-Type: application/json\\r\\n"
                  + f"Content-Length: {len(data)}\\r\\n\\r\\n".encode() + data)


@pytest.mark.parametrize("stream", [False, True])
def test_generation_stops_when_the_client_has_gone(native, model, stream):
    """A stopped chat must not keep the GPU busy (2026-12-12: 3.5 minutes for nobody)."""
    proc, url = _start_server(native, model)
    try:
        _send_and_hang_up(url, _request(stream=stream, max_tokens=MAX_TOKENS))
        status, raw = _post(url, _request())  # the next client is served as usual
        assert status == 200, raw
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
    requests = [_fields(line) for line in out.splitlines() if _LOG_LINE.match(line)]
    assert [r["finish"] == "abort" for r in requests] == [True, False], out
    assert int(requests[0]["gen"]) <= 1, out


def test_long_prompt_stops_when_the_client_has_gone_and_goes_on_later(native, model):
    """The part already read is kept: the same prompt continues from there and its
    reply equals a server's that never saw the aborted request."""
    chat = _request(messages=[{"role": "user", "content": "long prompt " * 500}])
    replies = []
    for hang_up in (False, True):
        proc, url = _start_server(native, model, "--ctx", "8192")
        try:
            if hang_up:
                _send_and_hang_up(url, chat)
            status, raw = _post(url, chat)
            assert status == 200, raw
            replies.append(json.loads(raw))
        finally:
            proc.terminate()
            out, _ = proc.communicate(timeout=10)
    assert _message_fields(replies[0]["choices"][0]["message"]) == _message_fields(replies[1]["choices"][0]["message"])
    aborted = [_fields(line) for line in out.splitlines() if line.startswith("abort ")]
    assert len(aborted) == 1, out
    assert 0 < int(aborted[0]["fed"]) < int(aborted[0]["prompt"])
    assert _cached(replies[1]) >= int(aborted[0]["fed"]) and _cached(replies[0]) == 0


def test_loop_guard_stops_repeating_generation(native, tmp_path):
''')])
else:
    edit("native/server/http.h", [
        ('''  /// False after a write failed (client disconnected).
  [[nodiscard]] bool alive() const { return alive_; }
''', '''  /// False once the client has closed the connection (asked of the socket
  /// without waiting, a few microseconds) or a write failed. A client that
  /// closes only its sending side counts as gone.
  [[nodiscard]] bool alive() const;
'''),
        ("  bool alive_ = true;\n", "  mutable bool alive_ = true;  // alive() finds out\n"),
        ("  bool EndStream() {}\n", "") if False else ("  void EndStream() {}\n", "  void EndStream() {}\n"),
    ])
    edit("native/server/http.cpp", [
        ('''/// Whether a connection is waiting on the listening socket s, waiting up to
/// timeout_ms for one.
bool ConnectionWaiting(''', '''/// Whether socket s has something to read (a connection on the listening
/// socket; data or the end of the stream on a client's), waiting up to
/// timeout_ms for it.
bool Readable('''),
        ('''bool Responder::Write(std::string_view bytes) {
''', '''bool Responder::alive() const {
  if (alive_ && Readable(socket_, 0)) {
    // Readable with nothing to read: the client closed (0) or reset (< 0).
    char byte;
#ifdef _WIN32
    alive_ = recv(SockHandle(socket_), &byte, 1, MSG_PEEK) > 0;
#else
    alive_ = recv(int(socket_), &byte, 1, MSG_PEEK | MSG_DONTWAIT) > 0;
#endif
  }
  return alive_;
}

bool Responder::Write(std::string_view bytes) {
'''),
    ])
    path = ROOT / "native/server/http.cpp"
    path.write_text(path.read_text(encoding="utf-8").replace("ConnectionWaiting(", "Readable("), encoding="utf-8")

    cpp = (ROOT / "native/server/chat_api.cpp").read_text(encoding="utf-8")
    edit("native/server/chat_api.cpp", [
        ('''bool ChatApi::Prefill(const std::vector<int32_t>& prompt,
                      size_t sticky_prefix_tokens, size_t history_tokens) {
''', '''bool ChatApi::Prefill(const std::vector<int32_t>& prompt,
                      size_t sticky_prefix_tokens, size_t history_tokens,
                      const std::function<bool()>& wanted) {
'''),
        ('''  // Feeds prompt[start, end) and records it; false (consumed_ cleared: the
  // KV rows are then unknown) on failure.
  const auto feed_to = [&](size_t end) {
    {
      const ScopedMs timed(&phase_.forward_ms);
      next_greedy_ = FeedRange(prompt, start, end);
    }
    if (next_greedy_ < 0) {
      consumed_.clear();
      return false;
    }
    consumed_.assign(prompt.begin(), prompt.begin() + ptrdiff_t(end));
    start = end;
    return true;
  };
''', '''  // Feeds prompt[start, end) and records it; false on failure (consumed_
  // cleared: the KV rows are then unknown) or when the reply is no longer
  // wanted (consumed_ holds what was fed: the same prompt can go on there).
  const auto feed_to = [&](size_t end) {
    while (start < end) {
      size_t stop = std::min(end, start + kAbortCheckTokens);
      // Never split an image (a run of one negative pseudo id).
      while (stop < end && prompt[stop] < 0 && prompt[stop] == prompt[stop - 1])
        ++stop;
      {
        const ScopedMs timed(&phase_.forward_ms);
        next_greedy_ = FeedRange(prompt, start, stop);
      }
      if (next_greedy_ < 0) {
        consumed_.clear();
        return false;
      }
      consumed_.assign(prompt.begin(), prompt.begin() + ptrdiff_t(stop));
      start = stop;
      if (start < end && !wanted()) return false;
    }
    return true;
  };
'''),
        ('''  if (!Prefill(prompt, prepared.sticky_tokens, prepared.history_tokens)) {
    writer.Fail(''', '''  if (!Prefill(prompt, prepared.sticky_tokens, prepared.history_tokens,
               [&writer] { return writer.alive(); })) {
    if (!writer.alive()) {
      LogLine("abort id=%s prompt=%zu fed=%zu ms=%.0f", writer.id().c_str(),
              prompt.size(), consumed_.size(),
              MsBetween(prefill_start, Clock::now()));
      return;
    }
    writer.Fail('''),
        ('''  while (generated < budget) {
    const int32_t token =
''', '''  while (generated < budget) {
    if (!writer.alive()) {  // stopped by the user, or the program died
      finish = "abort";
      break;
    }
    const int32_t token =
'''),
        ('''  if (const Value* calls = message.Find("tool_calls");
      calls && calls->IsArray()) {
    finish = "tool_calls";''', '''  if (const Value* calls = message.Find("tool_calls");
      calls && calls->IsArray() && finish != "abort") {
    finish = "tool_calls";'''),
    ])
    head = ROOT / "native/server/chat_api.h"
    text = head.read_text(encoding="utf-8")
    at = text.index("bool Prefill(")
    end = text.index(");", at)
    print("header was:", text[max(0, at - 420) : end + 2])
    text = text[:end] + ",\n               const std::function<bool()>& wanted" + text[end:]
    if "#include <functional>" not in text:
        text = text.replace("#include <cstdint>\n", "#include <cstdint>\n#include <functional>\n", 1)
    head.write_text(text, encoding="utf-8")
print("ok", sys.argv[1])
