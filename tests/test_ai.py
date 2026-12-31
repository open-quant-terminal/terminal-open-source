"""Assistants against fake programs and a fake server on this computer. Nothing leaves it and no real key is used."""
import json
import os
import shutil
import stat
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from openterminal import ai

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
        server.answers += [chat(text), chat(text)]
        r = ai.create("rsi")  # refused twice: the built-in engine answers, and says so
        assert r["by"] == "builtin" and r["failed"] == "custom" and r["spec"]["long"][0]["a"]["ind"] == "RSI"
        server.answers += [chat(text), chat(text)]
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
