"""Terminal Open Source: local quantitative research terminal."""
import ctypes
import os
import sys

__version__ = "0.1.6"
REPO = ""  # "owner/name" on GitHub, written by the release: empty, the terminal never looks for a new version


def microsoft_files(folder: str = sys.prefix) -> list[str]:
    """Windows only: numba and scikit-learn look for these two by name, and a PC without Visual C++ has none. Once loaded here, they are found."""
    found = []
    for name in ("msvcp140.dll", "vcomp140.dll"):
        try:
            ctypes.CDLL(os.path.join(folder, name))
            found.append(name)
        except OSError:
            pass  # not installed with us: the copy of Windows is used, if there is one
    return found


if os.name == "nt":
    microsoft_files()
