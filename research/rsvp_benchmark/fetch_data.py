"""Fetch a bounded, checksum-verified subset of the public NEMAR release."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import time
from urllib.parse import urljoin

import requests

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "datasets" / "THINGS-EEG2_NEMAR_v1.1.1"
RELEASE = "https://data.nemar.org/nm000232/v1.1.1/"
CHUNK_BYTES = 8 * 2**20


def verified(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    if item["checksum_algorithm"] == "git":
        digest = hashlib.sha1(f"blob {item['size']}\0".encode())
    elif item["checksum_algorithm"] == "sha256":
        digest = hashlib.sha256()
    else:
        raise ValueError(f"Unknown checksum for {item['path']}")
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest() == item["checksum"]


def download(item, cache=CACHE, *, chunk_bytes=CHUNK_BYTES, resolve_redirect=True):
    target = cache / item["path"]
    if verified(target, item):
        print(f"verified existing {item['path']}", flush=True)
        return
    if target.exists():
        raise ValueError(f"Existing file fails the official manifest: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(3):
        if verified(partial, item):
            partial.replace(target)
            print(f"verified {item['path']} ({item['size']} bytes)", flush=True)
            return
        try:
            offset = partial.stat().st_size if partial.is_file() else 0
            if offset >= item["size"]:
                raise ValueError(f"Completed download fails checksum: {partial}")
            with requests.Session() as session:
                source = item["bytes_url"]
                if resolve_redirect and item["size"] > chunk_bytes:
                    with session.get(source, allow_redirects=False, stream=True, timeout=(15, 30)) as response:
                        response.raise_for_status()
                        if response.is_redirect:
                            source = urljoin(source, response.headers["Location"])
                with partial.open("ab") as output:
                    while offset < item["size"]:
                        stop = min(offset + chunk_bytes, item["size"]) - 1
                        headers = {"Range": f"bytes={offset}-{stop}"} if offset or item["size"] > chunk_bytes else {}
                        with session.get(source, headers=headers, stream=True, timeout=(15, 35)) as response:
                            response.raise_for_status()
                            if headers and (
                                response.status_code != 206 or response.headers.get("Content-Range")
                                != f"bytes {offset}-{stop}/{item['size']}"
                            ):
                                raise ValueError(f"Unexpected range for {item['path']}")
                            received = 0
                            for chunk in response.iter_content(2**20):
                                output.write(chunk)
                                received += len(chunk)
                            if received != stop - offset + 1:
                                raise requests.ConnectionError(f"Short response for {item['path']}")
                        offset += received
                        if offset == item["size"] or offset // chunk_bytes % 8 == 0:
                            print(f"received {item['path']}: {offset}/{item['size']}", flush=True)
            if verified(partial, item):
                partial.replace(target)
                print(f"verified {item['path']} ({item['size']} bytes)", flush=True)
                return
        except requests.RequestException as error:
            status = error.response.status_code if error.response is not None else ""
            print(f"retry {attempt + 1} {item['path']}: {type(error).__name__} {status}", flush=True)
            time.sleep(attempt + 1)
    raise RuntimeError(f"Could not obtain a verified {item['path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--train-runs", type=int, nargs="*", default=[1])
    parser.add_argument("--test-session", type=int, default=1)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--images-only", action="store_true")
    args = parser.parse_args()
    items = {"stimuli/image_metadata.npy"}
    if args.images_only:
        items.update(f"stimuli/{name}" for name in ("training_images.zip", "test_images.zip", "LICENSE.txt"))
    else:
        for subject in args.subjects:
            person = f"sub-{subject:02}"
            runs = [(1, f"train_run-{run:02}") for run in args.train_runs]
            runs.append((args.test_session, "test"))
            for session, task in runs:
                visit = f"ses-{session:02}"
                stem = f"{person}/{visit}/eeg/{person}_{visit}_task-{task}"
                items.update(stem + suffix for suffix in ("_eeg.bdf", "_events.tsv"))
    response = requests.get(RELEASE + "manifest.json", timeout=20)
    response.raise_for_status()
    manifest = {row["path"]: row for row in response.json()}
    selected = [manifest[item] for item in sorted(items, key=lambda path: (path.endswith(".bdf"), path))]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(download, selected))


if __name__ == "__main__":
    main()
