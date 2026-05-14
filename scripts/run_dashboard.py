"""Convenience launcher: `python scripts/run_dashboard.py`."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    app = ROOT / "dashboard" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.headless", "true"]
    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
