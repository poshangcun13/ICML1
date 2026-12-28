"""Validate the registered command lines without executing experiments."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class Parsed(BaseException):
    pass


def check():
    stages = json.loads((ROOT / "configs/workflow.json").read_text(encoding="utf8"))
    parser = argparse.ArgumentParser.parse_args
    def capture(obj, *args, **kwargs):
        parser(obj, *args, **kwargs)
        raise Parsed

    total = 0
    errors = []
    sys.path[:0] = [str(ROOT / "research/rsvp_benchmark"), str(ROOT / "paper_icml/scripts")]
    for phase, commands in stages.items():
        for number, command in enumerate(commands, 1):
            script = ROOT / command[0]
            assert script.is_file() and ROOT in script.resolve().parents
            if "parse_args(" not in script.read_text(encoding="utf8"):
                assert not command[1:]
                continue
            total += 1
            stderr = io.StringIO()
            try:
                with patch.object(sys, "argv", command), patch.object(argparse.ArgumentParser, "parse_args", capture), contextlib.redirect_stderr(stderr):
                    runpy.run_path(str(script), run_name="__main__")
            except Parsed:
                continue
            except (Exception, SystemExit) as exc:
                message = stderr.getvalue().strip().splitlines()
                errors.append(f"{phase}/{number} {script.name} {exc!r} {message[-1:]}")
            else:
                errors.append(f"{phase}/{number} did not reach parse_args")
    for error in errors:
        print(error)
    print(f"Parsed {total-len(errors)}/{total} commands with arguments.")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    check()
