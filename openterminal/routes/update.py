"""The version in use, the latest one, and the button that installs it."""
from __future__ import annotations

from fastapi import APIRouter

from .. import update
from ..api import app, submit

router = APIRouter()


@router.get("/api/update")
def state(force: bool = False):
    return update.check(force)


@router.post("/api/jobs/update")
def job_update():
    if not update.folder():
        raise ValueError("this terminal runs from its source code: update it with git pull")
    return submit("update", 100, lambda tell: update.install(tell), apart=True)


@router.post("/api/update/restart")
def restart():
    """Stops this version; the starter opens the one written in current.txt."""
    server = getattr(app.state, "server", None)
    if not update.folder() or server is None:
        raise ValueError("this terminal was not started by its installer: close it and open it again")
    app.state.restart = True
    server.should_exit = True
    return {"ok": True}


@router.post("/api/backup")
def save():
    path = update.backup("a-la-main")
    return {"file": path.name, "folder": str(path.parent)}
