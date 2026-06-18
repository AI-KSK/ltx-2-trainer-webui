#!/usr/bin/env python
from __future__ import annotations

import os
import sys
from pathlib import Path

THIS = Path(__file__).resolve()
ROOT = THIS.parents[2]
sys.path.insert(0, str(THIS.parent))
sys.path.insert(0, str(THIS.parent / "src"))

from webui.app import run_server  # noqa: E402


def main() -> None:
    host = os.environ.get("LTX_UI_HOST", "0.0.0.0")
    port = int(os.environ.get("LTX_UI_PORT", "7860"))
    run_server(host, port)


if __name__ == "__main__":
    main()
