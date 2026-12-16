"""Securely launch the local dashboard with opt-in conversational AI enabled."""

from __future__ import annotations

from getpass import getpass
import os
from pathlib import Path
import subprocess
import sys

from chat_interface import LOCAL_AI_ENABLEMENT_FLAG


PROJECT_DIR = Path(__file__).resolve().parent
APP_FILE = PROJECT_DIR / "app.py"


def main() -> int:
    api_key = getpass("Enter your OpenAI API key for this local session: ")
    if not api_key.strip():
        print("No API key was entered; Streamlit was not started.")
        return 1

    child_environment = os.environ.copy()
    child_environment["OPENAI_API_KEY"] = api_key.strip()
    child_environment[LOCAL_AI_ENABLEMENT_FLAG] = "1"
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_FILE),
        "--server.address=127.0.0.1",
    ]
    try:
        return subprocess.run(
            command,
            cwd=PROJECT_DIR,
            env=child_environment,
            check=False,
        ).returncode
    finally:
        api_key = ""


if __name__ == "__main__":
    raise SystemExit(main())
