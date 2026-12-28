"""Print or execute checked, ordered experiment commands from the release root."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = json.loads((ROOT / "configs/workflow.json").read_text(encoding="utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="*", metavar="STAGE")
    parser.add_argument("--execute", action="store_true", help="Actually run the selected stages.")
    parser.add_argument("--start", type=int, default=1, help="First command (1-based, one stage).")
    parser.add_argument("--stop", type=int, help="Last command (inclusive, one stage).")
    parser.add_argument("--fonts", type=Path, help="Times New Roman font directory for Figure 1.")
    parser.add_argument("--gs", help="Ghostscript executable for Figures 4-11 and 13.")
    args = parser.parse_args()
    if not args.stages:
        if args.execute:
            parser.error("Name the stages to execute.")
        for name, jobs in STAGES.items():
            print(f"{name:16} {len(jobs):3} commands")
        return
    if len(args.stages) != 1 and (args.start != 1 or args.stop is not None):
        parser.error("Use one stage when selecting individual commands.")
    for name in args.stages:
        if name not in STAGES:
            parser.error(f"Unknown stage: {name}")
        end = len(STAGES[name]) if args.stop is None else args.stop
        if not 1 <= args.start <= end <= len(STAGES[name]):
            parser.error(f"Invalid range for {name}")
        for number in range(args.start, end+1):
            job = STAGES[name][number-1].copy()
            if job[0].endswith("build_framework_vector.py") and args.fonts:
                job[-1] = str(args.fonts.resolve())
            if name == "figures" and job[0].startswith("paper_icml2027_en/") and args.gs:
                job.extend(["--gs", args.gs])
            if not (ROOT / job[0]).is_file():
                raise FileNotFoundError(job[0])
            print(f"[{name} {number}] {shlex.join(['python', *job])}", flush=True)
            if args.execute:
                env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
                subprocess.run([sys.executable, "-B", *job], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
