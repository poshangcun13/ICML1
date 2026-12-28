"""Check the frozen distribution and local environment without downloading anything."""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path, PureWindowsPath
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


# Match local account paths and credentials, without excluding upstream source URLs.
PRIVATE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:[a-z]:[\\/]+(?![\\/])|/(?:Users|home|mnt|Volumes)/)"
    r"|(?<![\w.])[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}(?![\w.])"
    r"|(?:hf_|ghp_|sk-)[a-zA-Z0-9]{20,}"
)


def check_source(path, key):
    if key == "README.pdf":
        data = path.read_bytes()
        assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF"), key
        return
    if key not in (".gitignore", ".gitattributes"):
        assert path.suffix in {".py", ".tex", ".txt", ".sha256", ".json", ".csv", ".md"}, key
    content = path.read_text(encoding="utf-8-sig")
    if "\x00" in content:
        raise ValueError(f"Binary content in {key}")
    for number, line in enumerate(content.splitlines(), 1):
        if PRIVATE.search(line):
            raise ValueError(f"Check a possible local path, email or credential at {key}:{number}")
    if key.endswith(".py"):
        compile(content, key, "exec")
    elif key.endswith(".json"):
        json.loads(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", action="store_true")
    parser.add_argument("--pristine", action="store_true", help="Also report unlisted files before distribution.")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    lock = ROOT / "SHA256SUMS"
    expected = {}
    for entry in lock.read_text(encoding="utf8").splitlines():
        digest, key = entry.split("  ", 1)
        assert not PureWindowsPath(key).drive and ".." not in Path(key).parts
        p = ROOT / key
        assert not p.is_symlink() and p.resolve() == p and p.is_relative_to(ROOT), key
        assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == digest, key
        assert key not in expected
        expected[key] = p
    if args.pristine:
        extra = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
                 if p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction()) or (p.is_file() and p != lock and ".git" not in p.relative_to(ROOT).parts
                 and p.relative_to(ROOT).as_posix() not in expected)]
        assert not extra, extra[:20]
    scripts = 0
    for name, p in expected.items():
        check_source(p, name)
        if name.endswith(".py"):
            scripts += 1
    stages = json.loads(expected["configs/workflow.json"].read_text(encoding="utf8"))
    jobs = [job for commands in stages.values() for job in commands]
    for job in jobs:
        assert job[0] in expected and job[0].endswith(".py")
        for arg in job:
            assert not PureWindowsPath(arg).drive and not Path(arg).is_absolute() and ".." not in Path(arg).parts and "\\" not in arg, arg
    print(f"Verified {len(expected)} hashes, {scripts} Python files and {len(jobs)} commands.")
    if args.environment:
        observed = json.loads(expected["configs/observed_environment.json"].read_text(encoding="utf8"))
        print("Python", sys.version.split()[0], "recorded", observed["python"])
        for line in (ROOT / "requirements.txt").read_text(encoding="utf8").splitlines():
            if "==" in line and not line.startswith("#"):
                name, version = line.split("==", 1)
                observed["packages"].setdefault(name.strip(), version.strip())
        missing = []
        for key, version in observed["packages"].items():
            try:
                found = metadata.version(key)
            except metadata.PackageNotFoundError:
                missing.append(key)
                continue
            if version != found:
                print(f"{key}: recorded {version}, installed {found}")
        if missing:
            raise SystemExit("Missing packages: " + ", ".join(missing))
        print(f"Found all {len(observed['packages'])} recorded distributions.")


if __name__ == "__main__":
    main()
