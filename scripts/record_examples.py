"""Run the README's example questions against your model and save the real traces.

Usage (after filling in .env):  python scripts/record_examples.py
"""

import subprocess
import sys
from pathlib import Path

EXAMPLES = {
    "1-single-tool-guide": "Do I need a visa for Barcelona? I have an Indian passport.",
    "2-single-tool-weather": "How hot is Bangkok in April?",
    "3-multi-tool-packing": "What should I pack for Tokyo in December?",
    "4-out-of-scope": "Can you book my flight to Reykjavik?",
    "5-uncovered-city": "What should I pack for Rome in May?",
}

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    folder = ROOT / "examples"
    folder.mkdir(exist_ok=True)
    for name, query in EXAMPLES.items():
        run = subprocess.run(
            [sys.executable, "-m", "tripmate", query],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
        )
        (folder / f"{name}.txt").write_text(f'$ tripmate "{query}"\n{run.stdout}', encoding="utf-8")
        print(f"{name}: {'ok' if run.returncode == 0 else 'FAILED, open the file'}")


if __name__ == "__main__":
    main()
