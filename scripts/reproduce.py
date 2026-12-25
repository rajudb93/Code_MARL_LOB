"""Thin wrapper so the Milestone 6 harness runs from a plain path: python scripts/reproduce.py --help

Same as `python -m src.experiments.reproduce`; see that module for the options.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.experiments.reproduce import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
