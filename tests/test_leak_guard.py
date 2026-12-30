import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("guard", Path(__file__).parents[1] / "scripts/leak_guard.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def test_blocks_what_must_never_be_published():
    words = ["secretname"]
    bad = {
        "a.py": "path = '/" + "Users/someone/x'",
        "b.py": "# SecretName engine",
        "SECRETNAME.md": "",
        "c.py": "api_" + "key = 'abcdefghijklmnop1234'",
        ".env": "X=1",
        "ui/.env.local": "",
        "bars.csv": "1,2",
    }
    for name, text in bad.items():
        assert guard.scan(name, text.encode(), words), name
    for name in (".env.example", "engine.py", "ui/src/api.ts"):
        assert guard.scan(name, b"key = get_key('LSE_API_KEY')", words) == []
