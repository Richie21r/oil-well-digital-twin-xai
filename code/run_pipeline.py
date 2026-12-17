"""Run benchmark, offline inference and alert generation in order."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run(script: str, args: list[str] | None = None):
    cmd = [PYTHON, str(ROOT / "src" / script)] + (args or [])
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--dashboard", action="store_true", help="Launch Streamlit after training/inference/alerts.")
    parser.add_argument("--epochs", type=int, default=14)
    args = parser.parse_args()
    if not args.skip_training:
        run("train_and_benchmark.py", ["--epochs", str(args.epochs)])
    run("inference_engine.py")
    run("alert_engine.py")
    if args.dashboard:
        cmd = [PYTHON, "-m", "streamlit", "run", str(ROOT / "src" / "dashboard.py")]
        print("\n>>>", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
