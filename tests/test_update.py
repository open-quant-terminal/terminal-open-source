"""New versions: nothing of the user is lost, nothing is installed that was not published, and a bad version leaves the good one in place."""
import hashlib
import json
import subprocess
import sys
import threading
import zipfile
from types import SimpleNamespace

import pytest

from openterminal import data, update


@pytest.fixture
def app(tmp_path, monkeypatch):
    """A terminal put there by the installer, and a release on disk."""
    root, feed = tmp_path / "app", tmp_path / "feed"
    for d in (root / "versions/0.1.0", root / "bin", feed):
        d.mkdir(parents=True)
    (root / "current.txt").write_text("0.1.0")
    monkeypatch.setattr(sys, "prefix", str(root / "versions/0.1.0"))
    monkeypatch.setattr(update, "__version__", "0.1.0")
    monkeypatch.setenv("OPENTERMINAL_FILES", f"file://{feed}")
    monkeypatch.setenv("OPENTERMINAL_HOME", str(tmp_path / "home"))
    files = {"terminal_open_source-0.2.0-py3-none-any.whl": b"wheel", "requirements.lock": b"numpy==2"}
    for n, b in files.items():
        (feed / n).write_bytes(b)
    (feed / "VERSION").write_text("0.2.0\n")
    (feed / "NOTES.md").write_text("Nouveau")
    (feed / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n, b in files.items()))
    ran = []

    def fake(*command, **env):
        ran.append([str(c) for c in command])
        if "venv" in ran[-1]:
            (root / "versions/0.2.0").mkdir()
    monkeypatch.setattr(update, "_run", fake)
    return root, feed, ran


def test_the_source_code_never_asks_the_network(monkeypatch):
    monkeypatch.delenv("OPENTERMINAL_FILES", raising=False)
    monkeypatch.setattr(update, "_get", lambda *a: pytest.fail("network"))
    assert update.REPO == "" and update.check(force=True)["mode"] == "off"
    with pytest.raises(ValueError, match="git pull"):
        update.install()


def test_a_new_version_sits_beside_the_old_one(app):
    root, _, ran = app
    assert update.check()["available"] and update.check()["notes"] == "Nouveau"
    got = update.install()
    assert got["version"] == "0.2.0" and (root / "current.txt").read_text("utf-8") == "0.2.0" and (root / "previous.txt").read_text("utf-8") == "0.1.0"
    assert (root / "versions/0.1.0").exists() and any("--check" in c for c in ran)
    assert (data.home() / "backups" / got["backup"]).exists()


def test_a_file_that_was_changed_on_the_way_is_refused(app):
    root, feed, ran = app
    (feed / "requirements.lock").write_text("evil==1")
    with pytest.raises(ValueError, match="not the one published"):
        update.install()
    assert (root / "current.txt").read_text("utf-8") == "0.1.0" and not ran


def test_a_version_that_does_not_work_changes_nothing(app, monkeypatch):
    root, _, _ = app
    before = update._run

    def broken(*command, **env):
        before(*command, **env)
        if "--check" in command:
            raise RuntimeError("broken")
    monkeypatch.setattr(update, "_run", broken)
    with pytest.raises(RuntimeError):
        update.install()
    assert (root / "current.txt").read_text("utf-8") == "0.1.0" and not (root / "versions/0.2.0").exists() and not (root / "pending.txt").exists()


def test_old_versions_go_once_the_new_one_answers(app, monkeypatch):
    root, _, _ = app
    (root / "versions/0.0.9").mkdir()
    update.install()
    monkeypatch.setattr(sys, "prefix", str(root / "versions/0.2.0"))
    monkeypatch.setattr(update, "__version__", "0.2.0")
    update.started()
    assert sorted(v.name for v in (root / "versions").iterdir()) == ["0.1.0", "0.2.0"] and not (root / "pending.txt").exists()


def test_the_copy_holds_the_work_and_no_secret():
    home = data.home()
    (home / "journal").mkdir()
    (home / "journal/a.json").write_text("1")
    (home / "strategies.json").write_text("[]")
    (home / "keys.json").write_text("secret")
    (home / "datasets").mkdir(exist_ok=True)
    (home / "datasets/x.parquet").write_text("prices")
    names = zipfile.ZipFile(update.backup("essai")).namelist()
    assert {"journal/a.json", "strategies.json"} <= set(names) and not any("keys" in n or "datasets" in n for n in names)


def test_the_format_moves_forward_after_a_copy_and_never_backward(monkeypatch):
    home = data.home()
    update.open_home()
    assert json.loads((home / "format.json").read_text("utf-8")) == {"format": 1}
    monkeypatch.setattr(update, "FORMAT", 2)
    monkeypatch.setitem(update.MIGRATIONS, 1, lambda h: (h / "moved").write_text("yes"))
    update.open_home()
    assert (home / "moved").exists() and len(list((home / "backups").glob("*.zip"))) == 1
    monkeypatch.setattr(update, "FORMAT", 1)
    with pytest.raises(SystemExit, match="plus récente"):
        update.open_home()


@pytest.mark.parametrize("bad", ["../../x", "1.0", "1.0.0; rm", ""])
def test_a_strange_version_is_refused(bad):
    with pytest.raises(ValueError):
        update.number(bad)


def test_a_damaged_keys_file_does_not_stop_the_terminal(tmp_path, monkeypatch):
    from openterminal import common, connectors
    monkeypatch.setenv("OPENTERMINAL_HOME", str(tmp_path))
    (tmp_path / "keys.json").write_text("{half")
    assert not common.has_key("FRED_API_KEY")
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    connectors.set_key("FRED_API_KEY", "new")
    assert common.get_key("FRED_API_KEY") == "new" and (tmp_path / "keys.damaged").read_text("utf-8") == "{half"


def test_a_restart_does_not_wait_for_a_download():
    """The first day, hundreds of files are queued: the new version must open at once."""
    code = """
import time
from concurrent.futures import ThreadPoolExecutor
from openterminal import api, update
def work(tell):
    with ThreadPoolExecutor(2) as pool:
        for i in range(40):
            pool.submit(time.sleep, 2)
api.submit("gather", 1, work, apart=True)
time.sleep(0.3)
print("left", flush=True)
api._leave(update.RESTART, [], wait=1)
"""
    with subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) as p:
        assert p.stdout.readline().strip() == "left"
        assert p.wait(timeout=15) == update.RESTART


def test_the_watch_on_the_start_ends_with_the_program():
    """A server that never started: the watch must not go on for ever beside the rest."""
    from openterminal import api
    server, stop = SimpleNamespace(started=False, should_exit=False), threading.Event()
    t = threading.Thread(target=api._proven, args=(server, stop), daemon=True)
    t.start()
    t.join(0.3)
    assert t.is_alive()
    stop.set()
    t.join(5)
    assert not t.is_alive()
