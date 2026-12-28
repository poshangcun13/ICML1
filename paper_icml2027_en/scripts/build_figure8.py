"""Compatibility entry point for the four-way ORHA trade-off figure."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gs", default=None)
    args = parser.parse_args()
    command = [sys.executable, "-B", str(Path(__file__).with_name("build_appendix_figures.py")),
               "--results", str(args.project / "research/rsvp_benchmark/results"),
               "--only", "8", "--output", str(args.output)]
    if args.gs:
        command.extend(["--gs", args.gs])
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
