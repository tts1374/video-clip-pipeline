#!/usr/bin/env python3
"""Compatibility entrypoint installed as `poll_worker.py` in the Pi worker directory."""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

main = import_module("clip_pipeline.pi_worker").main

if __name__ == "__main__":
    sys.exit(main(base_dir=BASE_DIR))
