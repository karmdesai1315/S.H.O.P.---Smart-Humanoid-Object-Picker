"""Compatibility launcher for the SHOP contact-aware apple runner."""

from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    runner = Path(__file__).resolve().parents[1] / "unitree_rl_lab" / "scripts" / "rsl_rl" / "play_yolo_contact.py"
    sys.path.insert(0, str(runner.parent))
    runpy.run_path(str(runner), run_name="__main__")
