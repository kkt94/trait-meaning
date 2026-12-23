"""Run every analysis on the stored data and write results/*.json (about a minute)."""

import subprocess
import sys


def main():
    subprocess.run([sys.executable, "-m", "analysis.balances"], check=True)
    rest = [
        subprocess.Popen([sys.executable, "-m", f"analysis.{m}"])
        for m in ("animals", "concepts", "categories", "network", "formats")
    ]
    if any([p.wait() for p in rest]):
        sys.exit(1)


if __name__ == "__main__":
    main()
