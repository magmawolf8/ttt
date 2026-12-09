"""Create .venv with the simulator dependencies (Windows, Linux or macOS; Python 3.10-3.12)."""
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent


def main():
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        raise SystemExit("Run with Python 3.10-3.12 (numpy 1.26 and robosuite 1.4.1 do not support newer versions)")
    destination = ROOT / ".venv"
    python = destination / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(destination)
    for command in [[python, "-m", "pip", "install", "-r", ROOT / "requirements.txt"],
                    [python, ROOT / "tools/patch_robosuite_windows.py"],
                    [python, "-c", "import hybrid_env; print('Simulator ready')"]]:
        subprocess.run([str(part) for part in command], cwd=ROOT, check=True)
    print(f"Run: {python} check_sim.py")


if __name__ == "__main__":
    main()
