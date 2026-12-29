"""Standalone entry script for direct launch and PyInstaller bundling."""

from __future__ import annotations

import sys
from pathlib import Path

# Support running directly via `python run_pet.py` without installing package first
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from gauss_pet.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
