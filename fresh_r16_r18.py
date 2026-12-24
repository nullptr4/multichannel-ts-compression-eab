"""Fresh clean-tree launcher for R16->R17->R18 offline regeneration (relative-path packable)."""
from pathlib import Path
import subprocess
import sys


def main() -> None:
    base = Path(__file__).resolve().parent
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        str(base / "regenerate_r16_r18.py"),
        *sys.argv[1:],
    ]
    subprocess.run(cmd, cwd=base, check=True)


if __name__ == "__main__":
    main()
