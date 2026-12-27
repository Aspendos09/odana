"""The neural debugger's server and client (ARCHITECTURE 19.3), over real HTTP
with the made-up engine of tools/neural_debugger/fake_session.py: no GPU, no
model.

What it checks: commands reach the engine and are published to the event
stream; takeover holds the agent back (also in the middle of a run) and lets
the user through; the A/B comparison is zero without rules, positive with one,
and leaves position and rules as they were; an engine without dbg_* commands is
reported, not guessed around; an agent cannot write a GGUF without the user;
requests from other web pages are refused.

Extending: a new endpoint gets its case here first.
"""

import http.client
import json
import threading
import time

import pytest

from tests import tiny_inkling
from tests.test_vk_inkling import evaluator  # noqa: F401
from tools import prune_gguf as pg
from tools.neural_debugger import fake_session as fake
from tools.neural_debugger.client import Client, ServerError
from tools.neural_debugger.server import Debugger, local_path, make_server

WAIT_S = 5  # upper bound for something that should happen at once
HELD_S = 0.3  # long enough to see that a call does not return


def _start(session, **options):
    debugger = Debugger(session, **options)
    server = make_server(debugger, port=0)
    # A short poll: shutdown() waits for the current one.
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    return debugger, server, f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture
def setup():
    """(engine, agent client, user client, base url)."""
    session = fake.FakeSession()
    _, server, url = _start(session)
    yield session, Client(url), Client(url, role="user"), url
    server.shutdown()
    server.server_close()


def _until(condition) -> None:
    end = time.monotonic() + WAIT_S
    while not condition():
        assert time.monotonic() < end, "did not happen in time"
        time.sleep(0.01)


def _background(call):
    """Runs call in a thread; (thread, list that receives its result)."""
    result = []
    thread = threading.Thread(target=lambda: result.append(call()), daemon=True)
    thread.start()
    return thread, result


def _raw(url, method, path, body=b"", headers=None):
    host = url.split("//")[1]
    connection = http.client.HTTPConnection(host, timeout=WAIT_S)
    connection.request(method, path, body, headers or {})
    reply = connection.getresponse()
    return reply.status, reply.read()


def _events(url, count):
    """The next `count` events of the stream."""
    connection = http.client.HTTPConnection(url.split("//")[1], timeout=WAIT_S)
    connection.request("GET", "/events")
    reply, events = connection.getresponse(), []
    while len(events) < count:
        line = reply.readline().decode("utf-8")
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    connection.close()
    return events


def test_page_and_state(setup):
    _, agent, _, url = setup
    status, page = _raw(url, "GET", "/")
    assert status == 200 and b"<canvas" in page
    state = agent.state()
    assert state["debug"] is True
    assert state["topology"]["n_loops"] == fake.N_LOOPS
    assert (state["position"], state["rules"], state["takeover"]) == (0, [], False)


def test_the_demo_shows_a_guess_that_forms_layer_by_layer(setup):
    """The page is explained with the demo: words, and a lens that ends at the
    word the model then says."""
    session, agent, _, _ = setup
    agent.watch(logit_lens=True)
    agent.feed(text="Küçük kedi")
    entries = agent.history()[-1]["entries"]
    guesses = [e["lens"]["top"][0]["text"] for e in entries]
    assert guesses[-1] == " sabah" == agent.run(1)["text"]
    assert len(set(guesses)) > 2


def test_feed_and_steps_move_the_position(setup):
    _, agent, _, _ = setup
    assert agent.feed(text="a b c d e")["position"] == 5
    out = agent.run(4)
    assert len(out["ids"]) == 4 and out["finish"] == "max"
    assert agent.state()["position"] == 9
    agent.mark(within=4)
    agent.run(2)
    assert agent.rewind()["position"] == 9


def test_a_run_stops_at_the_end_token(setup):
    session, agent, _, _ = setup
    agent.feed(text="a b c d e")
    session.topk_logits = lambda k=16: {"ids": [fake.EOS], "probs": [1.0]}
    out = agent.run(5)
    assert (out["ids"], out["finish"]) == ([], "stop")


def test_commands_are_published(setup):
    _, agent, _, url = setup
    thread, events = _background(lambda: _events(url, 6))
    _until(lambda: agent.state()["watchers"] == 1)
    agent.note("pass-2 L8 FFN bypass")
    agent.watch(logit_lens=True)
    agent.feed(text="a b c")
    thread.join(WAIT_S)
    kinds = [e["type"] for e in events[0]]
    assert kinds[:2] == ["log", "log"] and "step" in kinds
    assert events[0][0]["text"] == "pass-2 L8 FFN bypass"
    assert events[0][0]["role"] == "agent"
    step = next(e for e in events[0] if e["type"] == "step")
    # Every application of every layer, lens included.
    visits = fake.LAYERS + (fake.N_LOOPS - 1) * (fake.LOOP[1] - fake.LOOP[0])
    assert len(step["entries"]) == visits
    assert len(step["entries"][0]["lens"]["top"]) == 5


def test_takeover_holds_the_agent_and_not_the_user(setup):
    _, agent, user, _ = setup
    agent.feed(text="a b c")
    user.takeover(True)
    thread, result = _background(lambda: agent.feed(text="d"))
    time.sleep(HELD_S)
    assert not result
    assert user.feed(text="x y")["position"] == 5
    user.takeover(False)
    thread.join(WAIT_S)
    assert result[0]["position"] == 6


def test_takeover_interrupts_a_run_between_tokens():
    session = fake.FakeSession(token_seconds=0.02)
    _, server, url = _start(session)
    agent, user = Client(url), Client(url, role="user")
    agent.feed(text="a b c")
    thread, result = _background(lambda: agent.run(20))
    _until(lambda: agent.state()["position"] > 5)
    user.takeover(True)
    held = user.state()["position"]
    time.sleep(HELD_S)
    assert user.state()["position"] <= held + 1 and not result
    user.takeover(False)
    thread.join(WAIT_S)
    assert len(result[0]["ids"]) + (result[0]["finish"] == "stop") > 0
    server.shutdown()
    server.server_close()


def test_only_the_user_takes_over(setup):
    _, agent, _, _ = setup
    with pytest.raises(ServerError, match="user"):
        agent.takeover(True)


def test_rules_replace_each_other_and_one_removes(setup):
    session, agent, _, _ = setup
    agent.set_rule(layer=3, sub="ffn", alpha=0)
    agent.set_rule(layer=3, sub="ffn", alpha=0.5)
    assert [r["alpha"] for r in agent.state()["rules"]] == [0.5]
    assert [r["alpha"] for r in session._rules] == [0.5]
    agent.set_rule(layer=3, sub="ffn", alpha=1)
    assert agent.state()["rules"] == [] == session._rules
    agent.set_rule(layer=1, sub="attn", alpha=0)
    agent.clear_rules()
    assert agent.state()["rules"] == [] == session._rules


@pytest.mark.parametrize(
    "rule",
    [
        {"layer": 99, "sub": "ffn", "alpha": 0},
        {"layer": 3, "sub": "nope", "alpha": 0},
        {"layer": 3, "sub": "ffn", "alpha": "x"},
        {"layer": 3, "sub": "ffn", "alpha": 0, "pass_": 7},
    ],
)
def test_bad_rules_are_refused(setup, rule):
    session, agent, _, _ = setup
    with pytest.raises(ServerError):
        agent.set_rule(**rule)
    assert session._rules == []


def test_a_rule_the_engine_refuses_is_not_kept(setup):
    session, agent, _, _ = setup
    agent.set_rule(layer=1, sub="ffn", alpha=0)

    def refuse(**_):
        raise fake.SessionError("too many rules")

    session._dbg_rule = refuse
    with pytest.raises(ServerError, match="too many"):
        agent.set_rule(layer=2, sub="ffn", alpha=0)
    assert [r["layer"] for r in agent.state()["rules"]] == [1]


def test_ab_compare_measures_the_rules_and_restores_everything(setup):
    session, agent, _, _ = setup
    agent.feed(text="a b c d e")
    same = agent.ab_compare(tokens=6)
    assert same["kl_mean"] == pytest.approx(0, abs=1e-9)
    assert same["top1_agreement"] == 1 and same["ids_a"] == same["ids_b"]
    agent.set_rule(layer=3, sub="ffn", alpha=0)
    changed = agent.ab_compare(tokens=6)
    assert changed["kl_mean"] > 1e-3 and len(changed["kl"]) == 6
    assert changed["ids_a"] == same["ids_a"]  # A runs without the rules
    assert "".join(changed["words_b"]) == changed["text_b"]
    assert len(changed["words_b"]) == 6  # one text per token, to mark the split
    assert agent.state()["position"] == 5
    assert [r["layer"] for r in session._rules] == [3]


def test_ab_compare_restores_the_rules_after_a_failure(setup):
    session, agent, _, _ = setup
    agent.feed(text="a b c d e")
    agent.set_rule(layer=3, sub="ffn", alpha=0)

    def fail(_):
        raise fake.SessionError("forward failed")

    session.choice_probs = fail
    with pytest.raises(ServerError, match="forward failed"):
        agent.ab_compare(tokens=3)
    assert [r["layer"] for r in session._rules] == [3]
    assert agent.state()["position"] == 5


def test_engine_without_debug_commands_says_so():
    _, server, url = _start(fake.FakeSession(debug=False))
    agent = Client(url)
    assert agent.state()["debug"] is False
    assert agent.feed(text="a b c")["position"] == 3
    assert len(agent.run(2)["ids"]) == 2
    with pytest.raises(ServerError, match="dbg_"):
        agent.set_rule(layer=1, sub="ffn", alpha=0)
    server.shutdown()
    server.server_close()


def test_mask_lowest_masks_what_pruning_would_remove(setup):
    session, agent, _, _ = setup
    agent.mask_lowest(keep=96)
    scores = session._dbg_saliency()["scores"]
    masks = [r for r in session._rules if r["kind"] == "mask_experts"]
    assert len(masks) == fake.LAYERS
    for rule in masks:
        kept = pg.select_experts(scores[rule["layer"]], 0, fake.EXPERTS, 96)
        assert sorted([*rule["off"], *kept]) == list(range(fake.EXPERTS))
    agent.mask_lowest(keep=fake.EXPERTS)  # everything kept: no masks
    assert session._rules == []


@pytest.fixture
def exporting(tmp_path):
    """Clients of a server whose saliency fits the tiny Inkling file."""
    model = tiny_inkling.write(tmp_path / "tiny.gguf").path
    session = fake.FakeSession()
    scores = [list(range(tiny_inkling.EXPERTS))] * tiny_inkling.LAYERS
    session._dbg_saliency = lambda: {
        "expert_count": tiny_inkling.EXPERTS,
        "scores": scores,
    }
    _, server, url = _start(session, model=model)
    yield Client(url), Client(url, role="user"), tmp_path
    server.shutdown()
    server.server_close()


def test_the_agents_export_waits_for_the_user(exporting):
    agent, user, tmp_path = exporting
    preview = agent.export_preview(keep=10)
    out = tmp_path / "chosen" / "small.gguf"
    request = agent.export_pruned(keep=10, out=str(out))
    assert request["pending"] and not out.exists()
    assert [p["id"] for p in user.state()["pending_exports"]] == [request["id"]]
    with pytest.raises(ServerError, match="user"):
        agent.confirm_export(request["id"], True)
    user.confirm_export(request["id"], True)
    _until(out.exists)  # it appears only when complete
    assert out.stat().st_size == preview["out_bytes"]
    assert user.state()["pending_exports"] == []


def test_a_refused_export_writes_nothing(exporting):
    agent, user, tmp_path = exporting
    request = agent.export_pruned(keep=10, out=str(tmp_path / "no.gguf"))
    user.confirm_export(request["id"], False)
    assert user.state()["pending_exports"] == []
    assert not (tmp_path / "no.gguf").exists()


@pytest.mark.parametrize(
    "headers",
    [
        {"Content-Type": "application/json", "Host": "evil.example"},
        {"Content-Type": "application/json", "Origin": "https://evil.example"},
        {"Content-Type": "text/plain"},
    ],
    ids=["rebinding", "cross-origin", "form"],
)
def test_other_web_pages_cannot_drive_the_engine(setup, headers):
    session, _, _, url = setup
    status, _ = _raw(url, "POST", "/api/feed", b'{"ids": [1]}', headers)
    assert status == 403 and "feed" not in session.calls


def test_bad_requests_get_an_answer(setup):
    _, agent, _, url = setup
    kind = {"Content-Type": "application/json"}
    assert _raw(url, "POST", "/api/feed", b"{", kind)[0] == 400
    assert _raw(url, "POST", "/api/feed", b"[]", kind)[0] == 400
    assert _raw(url, "POST", "/api/nope", b"{}", kind)[0] == 404
    assert _raw(url, "GET", "/../server.py")[0] == 404
    with pytest.raises(ServerError, match="bad ids"):
        agent.feed(ids=[99999])
    with pytest.raises(ServerError, match="tokens"):
        agent.run(0)


@pytest.mark.parametrize(
    "text, wsl, expected",
    [
        (r"C:\models\out", True, "/mnt/c/models/out"),
        ("D:/x y/z.gguf", True, "/mnt/d/x y/z.gguf"),
        ("/home/me/out", True, "/home/me/out"),
        (r"C:\models\out", False, r"C:\models\out"),
    ],
)
def test_windows_paths_work_from_wsl(text, wsl, expected):
    assert local_path(text, wsl) == expected


def test_ab_compare_anchor_aligned_and_disables_watches(setup):
    session, agent, _, _ = setup
    # Cannot run A/B before any text is fed.
    with pytest.raises(ServerError):
        agent.ab_compare(tokens=4)

    agent.watch(logit_lens=True, experts=True)
    agent.feed(text="Küçük kedi sabah")
    same = agent.ab_compare(tokens=6)
    assert same["kl_mean"] == pytest.approx(0, abs=1e-9)
    assert same["top1_agreement"] == 1
    assert "anchor_id" in same and "anchor_text" in same

    # Strong rule must be able to change the very first generated token (no stale logits).
    agent.set_rule(layer=0, sub="ffn", alpha=-2.0)
    session.calls.clear()
    changed = agent.ab_compare(tokens=6)
    assert changed["ids_a"] == same["ids_a"]
    assert changed["ids_b"][0] != changed["ids_a"][0] or changed["kl"][0] > 1e-3
    # Watches are disabled during A/B timing so dbg_report is not called while branching.
    assert "dbg_report" not in session.calls
    assert len(agent.state()["watches"]) == 1

    # EOS stops A/B cleanly instead of feeding past EOS.
    agent.clear_rules()
    session.topk_logits = lambda k=16: {"ids": [fake.EOS], "probs": [1.0]}
    stopped = agent.ab_compare(tokens=6)
    assert len(stopped["ids_a"]) == 1 and stopped["ids_a"][0] == fake.EOS


def test_run_interrupted_when_user_restarts_during_takeover():
    session = fake.FakeSession(token_seconds=0.02)
    _, server, url = _start(session)
    agent, user = Client(url), Client(url, role="user")
    agent.feed(text="a b c")
    thread, result = _background(lambda: agent.run(20))
    _until(lambda: agent.state()["position"] > 4)
    user.takeover(True)
    user.feed(text="yeni metin", restart=True)
    user.takeover(False)
    thread.join(WAIT_S)
    assert result[0]["finish"] == "interrupted"
    assert user.state()["position"] == 2
    server.shutdown()
    server.server_close()


def test_empty_feed_multiple_watches_and_new_ops(setup):
    _, agent, _, _ = setup
    with pytest.raises(ServerError):
        agent.feed(text="")
    with pytest.raises(ServerError):
        agent.feed(ids=[])

    # Multiple watches accumulate with replace=False; unwatch clears all.
    agent.watch(layer=0, logit_lens=True, replace=True)
    agent.watch(layer=2, experts=True, replace=False)
    assert len(agent.state()["watches"]) == 2
    agent.unwatch()
    assert agent.state()["watches"] == []

    # Individual layer expert mask.
    agent.mask_experts(layer=0, off=[0, 1, 2])
    assert any(
        r["kind"] == "mask_experts" and r["layer"] == 0 and r["off"] == [0, 1, 2]
        for r in agent.state()["rules"]
    )
    agent.mask_experts(layer=0, off=[])
    assert not any(r["kind"] == "mask_experts" for r in agent.state()["rules"])

    # per_token feed produces one step per token tagged as prompt; step tags generated.
    agent.feed(text="Küçük kedi sabah", restart=True, per_token=True)
    hist = agent.history()
    assert len(hist) == 3 and all(s["source"] == "prompt" for s in hist)
    agent.run(1)
    assert agent.history()[-1]["source"] == "generated"

    # LoopCD contrast, token_stats, and save/restore/forget snapshots.
    c = agent.contrast("aitken", omega=0.5, sure=0.8)
    assert c["mode"] == "aitken"
    assert agent.state()["contrast"]["mode"] == "aitken"
    stats = agent.token_stats(text="Küçük kedi sabah", restart=True)
    assert len(stats["lp"]) == 2 and len(stats["ent"]) == 2
    agent.save("snap1")
    assert "snap1" in agent.state()["snapshots"]
    agent.run(2)
    assert agent.restore("snap1")["position"] == 3
    agent.forget("snap1")
    assert "snap1" not in agent.state()["snapshots"]


def test_real_engine_debugger_roundtrip(request, tmp_path):
    import os
    from tools.thinking_notes.session import Session

    prebuilt = os.environ.get("ODANA_TEST_EVAL")
    if prebuilt:
        command, convert, env = [prebuilt], str, {"ODANA_VK_DEVICE": "cpu"}
    else:
        command, convert, env = request.getfixturevalue("evaluator")
    model = tiny_inkling.write(tmp_path / "tiny.gguf").path
    with Session(
        [*command, convert(model), "--session", "--vulkan"],
        env=dict(env),
        convert=convert,
    ) as session:
        _, server, url = _start(session, model=model)
        try:
            agent = Client(url)
            state = agent.state()
            assert state["debug"] is True
            assert state["topology"]["experts"] == tiny_inkling.EXPERTS
            agent.watch(logit_lens=True, experts=True)
            agent.feed(ids=[3, 17, 40, 9], restart=True)
            out = agent.run(1)
            assert len(out["ids"]) == 1
            last = agent.history()[-1]
            assert last["entries"] and last["entries"][-1]["lens"]["top"]
            agent.set_rule(layer=0, sub="ffn", alpha=0.0)
            ab = agent.ab_compare(tokens=3)
            assert ab["kl_mean"] > 0.0 and len(ab["ids_a"]) == 3
            sal = agent.saliency()
            assert sal["expert_count"] == tiny_inkling.EXPERTS
            agent.mask_lowest(keep=10)
            assert any(r["kind"] == "mask_experts" for r in agent.state()["rules"])
        finally:
            server.shutdown()
            server.server_close()


def test_ui_playwright_smoke(setup):
    pw = pytest.importorskip("playwright.sync_api")
    _, _, _, url = setup
    errors = []
    try:
        with pw.sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on(
                "console",
                lambda m: errors.append(m.text) if m.type == "error" else None,
            )
            page.goto(url, wait_until="networkidle")
            assert page.locator("#tower").count() == 0
            assert page.locator("#circuit").count() == 1
            page.fill("#prompt", "Küçük kedi sabah")
            page.click("#feed")
            page.wait_for_selector("#circuit .sub-btn")
            page.locator("#circuit .sub-btn").first.click()
            page.wait_for_selector("#rules button")
            assert page.locator("#dumpSlot").count() == 1
            assert page.locator("#ab").is_enabled()
            browser.close()
    except Exception as exc:
        if "Executable doesn't exist" in str(exc):
            pytest.skip("Playwright Chromium not installed")
        raise
    assert not errors, f"Browser errors: {errors}"
