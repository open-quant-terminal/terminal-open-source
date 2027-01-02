"""Assistants against fake programs and a fake server on this computer. Nothing leaves it and no real key is used."""
import json
import os
import shutil
import stat
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from openterminal import ai, ollama, openrouter, translate

GOOD = {"market": "gold", "tf": "4h", "explanation": "Deux phrases.", "strategy": {
    "name": "Test", "long": [{"a": {"ind": "RSI", "p": {"timeperiod": 14}}, "op": "<", "b": "30"}], "short": [], "exit_long": [], "sl_atr": 2, "tp_atr": 3, "comment": "x"}}


@pytest.fixture
def program(tmp_path, monkeypatch):
    def install(name, script):
        f = tmp_path / "bin" / name
        f.parent.mkdir(exist_ok=True)
        f.write_text("#!/bin/sh\n" + script, "utf-8", newline="\n")
        f.chmod(f.stat().st_mode | stat.S_IXUSR)
        if os.name == "nt":  # installed as npm does it: a .cmd that starts the real program
            sh = shutil.which("sh") or pytest.skip("no sh here")
            (f.parent / f"{name}.cmd").write_text(f'@"{sh}" "{f.as_posix()}" %*\n', "utf-8")
            monkeypatch.setenv("PATH", os.pathsep.join([str(f.parent), str(Path(sh).parent), str(Path(sh).parents[1] / "usr" / "bin"), os.environ["PATH"]]))
        else:
            monkeypatch.setenv("PATH", f"{f.parent}{os.pathsep}/bin:/usr/bin")
        return f.parent
    return install


@pytest.fixture
def server():
    class H(BaseHTTPRequestHandler):
        answers, seen = [], []

        def reply(self, body, code=200):
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.reply({"data": [{"id": "nomic-embed"}, {"id": "small"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            self.seen.append((self.path, dict(self.headers), body))
            self.reply(*self.answers.pop(0))

        def log_message(self, *a):
            pass
    H.answers, H.seen = [], []
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    H.url = f"http://127.0.0.1:{s.server_port}"
    yield H
    s.shutdown()


def chat(text):
    return ({"choices": [{"message": {"content": text}}]},)


def test_built_in_needs_nothing():
    r = ai.create("MACD et moyenne mobile 50 sur le nasdaq en 5 minutes")
    assert (r["by"], r["market"], r["tf"]) == ("builtin", "nasdaq", "5m")


def test_claude_code(program):
    d = program("claude", f'pwd > "$(dirname "$0")/where"; echo "$@" > "$(dirname "$0")/args"; cat > "$(dirname "$0")/in"; cat <<\\X\nVoici :\n```json\n{json.dumps(GOOD)}\n```\nX\n')
    r = ai.create("RSI sous 30 sur l'or", "claude")
    assert r["spec"]["long"][0]["b"] == 30.0 and "comment" not in r["spec"] and (r["market"], r["tf"]) == ("gold", "4h") and r["notes"] == ["Deux phrases."]
    assert "RSI sous 30" in (d / "in").read_text("utf-8") and "--strict-mcp-config" in (d / "args").read_text("utf-8")
    assert "terminal-open-source" not in (d / "where").read_text("utf-8")


def test_codex(program):
    program("codex", f'''while [ "$1" != "-o" ]; do shift; done; cat > /dev/null; cat > "$2" <<\\X\n{json.dumps(GOOD)}\nX\n''')
    assert ai.create("RSI", "codex")["spec"]["sl_atr"] == 2


def test_a_program_that_fails_says_why(program):
    program("claude", 'echo "Invalid API key · Please run /login" >&2; exit 1\n')
    with pytest.raises(ai.AIError, match="login"):
        ai.create("RSI", "claude")


def test_custom_server_corrects_itself(server, monkeypatch):
    monkeypatch.setenv("AI_API_KEY", "k")
    bad = json.loads(json.dumps(GOOD))
    bad["strategy"]["long"][0]["a"]["p"] = {"period": 14}
    server.answers += [chat(json.dumps(bad)), chat(json.dumps(GOOD))]
    ai.save_settings("custom", "", server.url)
    r = ai.create("rsi sous 30 sur eurusd en 1h")
    assert (r["market"], r["tf"]) == ("eurusd", "1h")  # the sentence wins over the assistant's guess
    path, head, body = server.seen[0]
    assert path == "/chat/completions" and head["Authorization"] == "Bearer k" and body["model"] == "small"
    assert "timeperiod" in server.seen[1][2]["messages"][1]["content"]


def test_code_or_nonsense_is_refused(server):
    ai.save_settings("custom", "m", server.url)
    for text in ("import os", json.dumps({"strategy": {"long": [{"a": "__import__('os')", "op": ">", "b": 1}]}}), json.dumps({"strategy": "x"})):
        server.answers += [chat(text)] * 3
        r = ai.create("rsi")  # refused three times: the built-in engine answers, and says so
        assert r["by"] == "builtin" and r["failed"] == "custom" and r["spec"]["long"][0]["a"]["ind"] == "RSI"
        server.answers += [chat(text)] * 3
        with pytest.raises(ValueError):
            ai.create("change it", current=r["spec"])
    server.answers += [({"error": "no"}, 401)]
    with pytest.raises(ai.AIError, match="refused the key"):
        ai.create("rsi")


def test_claude_api_through_its_own_sdk(server, monkeypatch):
    pytest.importorskip("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)

    def message(reason, text):
        return ({"id": "m", "type": "message", "role": "assistant", "model": ai.CLAUDE, "content": [{"type": "text", "text": text}], "stop_reason": reason, "stop_sequence": None,
                 "usage": {"input_tokens": 1, "output_tokens": 1}},)
    server.answers += [message("end_turn", json.dumps(GOOD)), message("refusal", "")]
    assert ai.create("rsi", "anthropic")["spec"]["name"] == "Test"
    path, head, body = server.seen[0]
    assert path.startswith("/v1/messages") and body["model"] == "claude-opus-5-6" and body["fallbacks"] == "default" and "server-side-fallback" in str(head)
    with pytest.raises(ai.AIError, match="declined"):
        ai.create("rsi", "anthropic")


def test_change_an_existing_strategy(server):
    ai.save_settings("custom", "m", server.url)
    server.answers += [chat(json.dumps(GOOD))]
    r = ai.create("mets un stop plus large", current=ai.create("macd", "builtin")["spec"])
    assert r["market"] is None and "MACD" in server.seen[0][2]["messages"][1]["content"]


def test_settings_refuse_a_clear_address():
    for url in ("ftp://x", "http://example.com/v1", "nothing"):
        with pytest.raises(ValueError):
            ai.save_settings("custom", "", url)
    assert ai.save_settings("custom", "", "https://example.com/v1/")["url"] == "https://example.com/v1"


def test_api_create_and_keep(monkeypatch):
    import time

    from fastapi.testclient import TestClient

    from openterminal.api import app
    web = TestClient(app)
    j = web.post("/api/jobs/create", json={"text": "macd ema 50 btc 1h"}).json()["id"]
    for _ in range(100):
        r = web.get(f"/api/jobs/{j}").json()
        if r["state"] == "done":
            break
        time.sleep(0.02)
    spec = r["result"]["spec"]
    assert web.post("/api/mine", json={"specs": [spec, spec]}).status_code == 200
    web.post("/api/mine", json={"specs": [spec]})
    assert len(web.get("/api/mine").json()) == 1
    web.post(f"/api/mine/{spec['id']}/remove")
    assert web.get("/api/mine").json() == []
    assert web.post("/api/mine", json={"specs": [{"long": []}]}).status_code == 400
    assert {"kinds", "markets", "styles"} <= set(web.get("/api/markets").json())


# ---------------------------------------------------------------- scripts, report, discussion

PINE = """//@version=5
strategy("x", overlay=true)
fast = input.int(21, "Fast", minval=3, maxval=77)
slow = ta.sma(close, 100)
if ta.crossover(ta.ema(close, fast), slow) and ta.rsi(close, 14) > 55
    strategy.entry("L", strategy.long)
strategy.exit("X", "L", trail_points=300, trail_offset=150)
plot(slow, color=color.new(color.blue, 37))
"""


def answer(**more):
    s = {"name": "x", "sl_atr": 0, "long": [{"a": {"ind": "EMA", "p": {"timeperiod": 21}},
                                            "op": "cross_up", "b": {"ind": "SMA", "p": {"timeperiod": 100}}}, {"a": {"ind": "RSI"}, "op": ">", "b": 55}], **more}
    return {"market": None, "tf": None, "strategy": s, "explanation": "ok", "kept": ["a"], "changed": [{"what": "b", "why": "c"}], "missing": ["d"]}


def test_a_script_without_an_assistant_is_refused_not_misread():
    with pytest.raises(ValueError, match="this is a script"):
        ai.create(PINE, "builtin")
    for text in (PINE, "void OnTick(){\n}", "def next(self):\n  pass", "#property strict"):
        assert translate.is_code(text)
    for text in ("RSI sous 30 sur l'or en 1h, stop 2 ATR (large)", "Buy the crossover of EMA 20 and 50; stop 2%"):
        assert not translate.is_code(text)


def test_a_script_is_read_again_when_something_is_absent(server):
    ai.save_settings("custom", "m", server.url)
    good = answer(exits={"trail": {"kind": "points", "v": 150, "start": 300}})
    server.answers += [chat(json.dumps(answer())), chat(json.dumps(good))]
    r = ai.create(PINE)
    again = server.seen[1][2]["messages"][1]["content"]
    assert "trail" in again and "300" in again and "77" not in again.split("Compared with")[1]
    assert r["spec"]["exits"]["trail"] == {"kind": "points", "v": 150, "start": 300} and r["audit"] == {"numbers": [], "parts": []}
    assert r["report"] == {"kept": ["a"], "changed": [{"what": "b", "why": "c"}], "missing": [{"what": "d", "why": ""}]}
    assert PINE.strip() in server.seen[0][2]["messages"][1]["content"]
    server.answers += [chat(json.dumps(answer())), chat("no idea")]  # still absent: kept, and said
    assert ai.create(PINE)["audit"]["parts"] == ["trail"]


def test_what_the_script_holds_is_counted_without_an_assistant():
    spec = ai.tidy(answer(short=[{"a": "close", "op": "<", "b": 5}]))["spec"]
    found = translate.audit(PINE, spec)
    assert found["numbers"] == [300, 150] and found["parts"] == ["trail", "only_buys"]
    assert translate.numbers("x = input.float(defval=2.5, title='a 9')\n// 7\nplot(x, 8)\ny = high[3] + 0.33 * 12") == [2.5, .33, 12]
    more = "strategy('a', pyramiding=3)\nx = request.security(s, '240', close)\nstrategy.entry('a', strategy.long, limit=3)\nstrategy.exit('b', qty_percent=50)"
    assert set(translate.audit(more, spec)["parts"]) == {"partial", "other_timeframe", "pending", "pyramiding", "only_buys"}


def test_discussion_keeps_the_strategy_when_nothing_is_asked(server):
    ai.save_settings("custom", "m", server.url)
    spec = ai.tidy(answer())["spec"]
    server.answers += [chat(json.dumps({"strategy": None, "explanation": "Parce que."}))]
    r = ai.create("pourquoi 55 ?", current=spec, before=["stop plus large"])
    assert r["same"] and r["spec"] == spec and r["notes"] == ["Parce que."] and "stop plus large" in server.seen[0][2]["messages"][1]["content"]


def test_answers_are_tidied():
    x = ai.tidy(answer(sl_atr=2, exits={"stop": {"kind": "level", "long": {"price": "low", "lag": 0}, "v": None}, "trail": None}, hours=None,
                       exit_long=[{"any": [{"a": {"price": "close", "tf": None}, "op": "<", "b": "30"},
                                          {"not": {"a": "close", "op": ">", "b": {"calc": "sma", "x": "close", "n": 5}}}], "within": 1}]))["spec"]
    assert x["exits"] == {"stop": {"kind": "level", "long": "low"}} and x["sl_atr"] == 0 and "hours" not in x
    assert x["exit_long"] == [{"any": [{"a": "close", "op": "<", "b": 30.0}, {"not": {"a": "close", "op": ">", "b": {"calc": "sma", "x": ["close"], "n": 5}}}]}]
    with pytest.raises(ValueError):
        ai.tidy(answer(long=[{"a": {"calc": "sma", "x": [{"eval": "1"}], "n": 3}, "op": ">", "b": 1}]))


def test_the_longest_script(server):
    ai.save_settings("custom", "m", server.url)
    with pytest.raises(ValueError, match="too long"):
        ai.create(PINE + "x" * ai.LONGEST)


# ---------------------------------------------------------------- OpenRouter and Ollama, against the same fake server

MODELS = {"data": [{"id": i, "name": f"Who: {i}", "context_length": c, "created": n, "architecture": {"output_modalities": out}, "pricing": {"prompt": p, "completion": p}}
                   for n, (i, c, out, p) in enumerate([
    ("a/other:free", 64000, ["text"], "0"), ("z-ai/glm-9:free", 128000, ["text"], "0"), ("x/image:free", 64000, ["image"], "0"), ("b/tiny:free", 4000, ["text"], "0"),
    ("deepseek/v9", 128000, ["text"], "0.0000002"), ("deepseek/dear", 128000, ["text"], "0.00002"), ("~z-ai/glm-latest", 128000, ["text"], "0.0000002")])]}


@pytest.fixture
def router(server, monkeypatch):
    server.do_GET = lambda self: self.reply(MODELS)
    monkeypatch.setattr(openrouter, "URL", server.url)
    monkeypatch.setattr(openrouter, "_list", (0.0, []))
    monkeypatch.setattr(openrouter, "_waiting", {})
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    ai.save_settings("openrouter")
    return server


def test_free_models_are_ranked_from_the_list_of_the_day(router):
    assert [m["id"] for m in openrouter.models()] == ["z-ai/glm-9:free", "a/other:free", "deepseek/v9"]
    assert openrouter.chain("") == ["z-ai/glm-9:free", "a/other:free", "openrouter/free"] and openrouter.chain("deepseek/v9") == ["deepseek/v9"]


def test_a_busy_free_model_gives_way(router):
    router.answers += [({"error": {"message": "rate"}}, 429), ({**chat(json.dumps(GOOD))[0], "model": "a/other:free"},)]
    r = ai.create("rsi")
    assert r["model"] == "a/other:free" and [s[2]["model"] for s in router.seen] == ["z-ai/glm-9:free", "a/other:free"] and router.seen[0][1]["Authorization"] == "Bearer k"


@pytest.mark.parametrize("code, error, said", [(401, {"message": "no"}, "connect it again"), (402, {"message": "credits"}, "no credit"), (429, {"message": "free-models-per-day"}, "tomorrow")])
def test_openrouter_says_why(router, code, error, said):
    router.answers += [({"error": error}, code)]
    with pytest.raises(ai.AIError, match=said):
        ai.create("rsi")
    assert len(router.seen) == 1


def test_sign_in_without_copying_a_key(router, monkeypatch):
    import base64
    import hashlib
    from urllib.parse import parse_qs, urlsplit

    from fastapi.testclient import TestClient

    from openterminal import api
    opened, kept = [], {}
    monkeypatch.setattr(api.webbrowser, "open", lambda u: opened.append(u) or True)
    monkeypatch.setattr(openrouter, "set_key", kept.__setitem__)
    c = TestClient(api.app, base_url="http://localhost:8765")
    ai.save_settings("builtin")
    assert c.post("/api/ai/openrouter/login").json()["opened"]
    q = {k: v[0] for k, v in parse_qs(urlsplit(opened[0]).query).items()}
    assert opened[0].startswith("https://openrouter.ai/auth?") and q["callback_url"] == "http://localhost:8765/api/ai/openrouter/back" and q["code_challenge_method"] == "S256"
    cross = {"sec-fetch-site": "cross-site"}
    back = f"/api/ai/openrouter/back?code=abc&state={q['state']}"
    assert c.get("/api/ai/openrouter/back?code=abc&state=guess", headers=cross).status_code == 403  # a page that guesses opens nothing
    assert c.get("/api/ai?state=" + q["state"], headers=cross).status_code == 403
    router.answers += [({"key": "sk-test"},)]
    page = c.get(back, headers=cross)
    assert page.status_code == 200 and "sk-test" not in page.text and kept == {"OPENROUTER_API_KEY": "sk-test"} and ai.settings()["provider"] == "openrouter"
    sent = router.seen[-1][2]
    assert sent["code"] == "abc" and base64.urlsafe_b64encode(hashlib.sha256(sent["code_verifier"].encode()).digest()).rstrip(b"=").decode() == q["code_challenge"]
    assert c.get(back, headers=cross).status_code == 403 and c.get(back).status_code == 400  # one use only


def test_a_key_does_not_follow_to_another_address(monkeypatch):
    kept = []
    monkeypatch.setenv("AI_API_KEY", "k")
    monkeypatch.setattr(ai, "set_key", lambda *a: kept.append(a))
    ai.save_settings("custom", "", "https://one.example/v1")
    kept.clear()
    ai.save_settings("custom", "m", "https://one.example/v2")
    assert not kept
    ai.save_settings("custom", "", "https://two.example/v1")
    assert kept == [("AI_API_KEY", "")]


def test_ollama_by_its_own_route(server, monkeypatch):
    monkeypatch.setattr(ollama, "URL", server.url)
    server.do_GET = lambda self: self.reply({"models": [{"name": "small", "size": 1}, {"name": "big", "size": 9}, {"name": "nomic-embed-text", "size": 20}]})
    server.answers += [({"message": {"content": json.dumps(GOOD)}},)]
    assert ai.create("rsi", "ollama")["spec"]["name"] == "Test"
    path, _, body = server.seen[0]
    assert path == "/api/chat" and body["model"] == "big" and body["options"]["num_ctx"] >= 8192 and body["format"] == "json"
    s = ollama.status()
    assert s["running"] and s["models"] == ["big", "small"] and s["advised"] in [c["id"] for c in s["choices"]]


def test_ollama_download_tells_where_it_is(server, monkeypatch):
    monkeypatch.setattr(ollama, "URL", server.url)
    lines = [{"status": "pulling"}, {"digest": "a", "total": 100, "completed": 50}, {"digest": "a", "total": 100, "completed": 100}, {"status": "success"}]

    def post(self):
        self.rfile.read(int(self.headers["content-length"]))
        raw = "\n".join(map(json.dumps, lines)).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    server.do_POST, told = post, []
    assert ollama.pull("qwen3.5:9b", told.append) == {"model": "qwen3.5:9b"} and told == [0, 50, 100, 100]
    lines[:] = [{"error": "no such model"}]
    with pytest.raises(ValueError, match="no such model"):
        ollama.pull("x", told.append)
    with pytest.raises(ValueError, match="unknown model"):
        ollama.pull("../x y", told.append)


def test_ticks_percents_and_one_timeframe_are_not_false_alarms():
    spec = ai.tidy(answer(exits={"stop": {"kind": "points", "v": 0.003}, "target": {"kind": "percent", "v": 1.5}}, short=[{"a": "close", "op": "<", "b": 55}]))["spec"]
    one = "input int SL = 300;\nh = iMA(_Symbol, PERIOD_H1, 21);\nk = iRSI(_Symbol, PERIOD_H1, 14);\nx = close * 1.015;"
    assert translate.audit(one, spec) == {"numbers": [], "parts": []}
    assert translate.audit(one + "\nz = iMA(_Symbol, PERIOD_H4, 21);", spec)["parts"] == ["other_timeframe"]


def test_a_condition_that_is_never_true_goes_back_to_the_assistant():
    top, low = {"calc": "highest", "x": ["high"], "n": 20}, {"calc": "lowest", "x": ["low"], "n": 20}
    for bad in ({"a": "close", "op": ">", "b": top}, {"a": low, "op": ">", "b": "close"}, {"a": "close", "op": "cross_down", "b": low}, {"any": [{"a": "low", "op": "<", "b": low}]}):
        with pytest.raises(ai.AIError, match="lag"):
            ai.tidy(answer(long=[bad]))
    for good in ({"a": "close", "op": ">", "b": {**top, "lag": 1}}, {"a": "close", "op": ">", "b": low}, {"a": "close", "op": "<", "b": top}, {"a": "high", "op": ">=", "b": top}):
        ai.tidy(answer(long=[good]))


def test_a_trailing_stop_read_backwards_is_named():
    put = lambda v, start: ai.tidy(answer(exits={"trail": {"kind": "points", "v": v, "start": start}}))["spec"]  # noqa: E731
    assert translate.audit(PINE, put(300, 150))["parts"] == ["trail_order"] and translate.audit(PINE, put(150, 300))["parts"] == []
