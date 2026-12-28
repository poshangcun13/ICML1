"""Fetch Alljoined-1.6M training recordings and annotations used for photo retrieval."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json

import requests

from fetch_alljoined import EXTERNAL_CACHE, RELEASE
from fetch_data import download


def manifest():
    path = EXTERNAL_CACHE/"public_manifest.json"
    if not path.is_file():
        response = requests.get(RELEASE+"manifest.json", timeout=35)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump(response.json(), handle, separators=(",", ":"))
    return {item["path"]: item for item in json.loads(path.read_text(encoding="utf-8"))}


def recording_stem(subject, session, run):
    person, visit = f"sub-{subject:02}", f"ses-{session:02}"
    return f"{person}/{visit}/eeg/{person}_{visit}_task-images_run-{run:02}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--events-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.subjects)) != len(args.subjects) or any(not 1 <= s <= 20 for s in args.subjects):
        parser.error("Invalid Alljoined subject numbers")
    release = manifest()
    names = [recording_stem(s, v, r) for s in args.subjects for v in range(1, 5) for r in range(5, 20)]
    suffixes = ("events.tsv",) if args.events_only else ("events.tsv", "eeg.edf")
    items = [release[f"{stem}_{suffix}"] for suffix in suffixes for stem in names]
    print(f"Selected {len(items)} files, {sum(x['size'] for x in items)/1024**3:.2f} GiB", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # Reading the map results propagates failed checksums and transfers.
        for _ in pool.map(partial(download, cache=EXTERNAL_CACHE), items):
            pass


if __name__ == "__main__":
    main()
