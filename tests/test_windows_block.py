"""Windows 11 refuses compiled files it does not know (Smart App Control)."""
import builtins
import os
import sys

import pytest

import openterminal
from openterminal import __main__ as start


def refuse(monkeypatch, said):
    real = builtins.__import__

    def fake(name, glob=None, loc=None, items=(), level=0):
        if level and name == "api":
            raise ImportError(said)
        return real(name, glob, loc, items, level)
    monkeypatch.setattr(builtins, "__import__", fake)


@pytest.mark.parametrize("said", ["DLL load failed while importing lib: Une stratégie de contrôle d\u2019application a bloqué ce fichier.",
                                  "DLL load failed while importing lib: An Application Control policy has blocked this file."])
def test_a_blocked_file_is_explained(monkeypatch, said):
    refuse(monkeypatch, said)
    with pytest.raises(SystemExit) as e:
        start.main()
    assert "Ne désactive pas cette protection" in str(e.value) and said in str(e.value)


def test_another_failure_keeps_its_own_message(monkeypatch):
    refuse(monkeypatch, "No module named 'numba'")
    with pytest.raises(ImportError, match="numba"):
        start.main()


def test_the_number_is_enough():
    e = OSError("refused")
    e.winerror = 4551
    outer = ImportError("lib")
    outer.__cause__ = e
    assert start.blocked(outer) and not start.blocked(ImportError("lib"))


def test_the_microsoft_files_come_with_the_terminal(tmp_path):
    assert openterminal.microsoft_files(str(tmp_path)) == []  # absent: no failure, Windows may have its own
    if os.name == "nt" and sys.version_info < (3, 14):
        assert openterminal.microsoft_files() == ["msvcp140.dll", "vcomp140.dll"]


def test_the_assistant_command_uses_python_itself():
    from fastapi.testclient import TestClient

    from openterminal.api import app
    assert TestClient(app).get("/api/status").json()["mcp"] == sys.executable
