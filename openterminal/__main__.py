"""python -m openterminal"""
import sys

BLOCKED = """
Windows a bloqué un fichier du terminal (Contrôle intelligent des applications).
Ne désactive pas cette protection. Installe la dernière version du terminal, qui utilise des fichiers que Windows connaît.
Si le blocage continue, copie ce message sur le Discord.

Windows blocked a file of the terminal (Smart App Control).
Do not turn this protection off. Install the latest version of the terminal, which uses files known to Windows.
If it is still blocked, copy this message on Discord.
"""


def blocked(e: BaseException | None) -> bool:
    """A file refused by Windows: error 4551, kept as a number or lost in the text of the import error, in the language of the computer."""
    while e:
        said = str(e).lower()
        if getattr(e, "winerror", 0) == 4551 or "application control policy" in said or "contrôle d'application" in said.replace("’", "'"):
            return True
        e = e.__cause__ or e.__context__
    return False


def main() -> None:
    try:
        from .api import main as start
    except (ImportError, OSError) as e:
        if not blocked(e):
            raise
        sys.stderr.reconfigure(errors="replace")
        sys.exit(f"{BLOCKED}\n{e}")
    start()


if __name__ == "__main__":
    main()
