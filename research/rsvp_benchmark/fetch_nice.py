"""Fetch the author's NICE retrieval code and image assets at a pinned commit."""

from concurrent.futures import ThreadPoolExecutor
import hashlib

import requests

from fetch_data import ROOT, download

REVISION = "a7709d81af9c4971c711b03fbee4e09e01477c4b"
REPOSITORY = "eeyhsong/NICE-EEG"
ASSETS = ROOT / "datasets" / "NICE_ICLR2024_a7709d81"
FILES = ("nice_stand.py", "LICENSE", "dnn_feature/center_clip.npy",
         "dnn_feature/clip_feature_maps_test.npy", "dnn_feature/clip_feature_maps_training.npy")


def fetch_nice():
    base = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{REVISION}"
    response = requests.get(base, params={"recursive": 1}, timeout=20)
    response.raise_for_status()
    tree = {entry["path"]: entry for entry in response.json()["tree"]}

    def acquire(path):
        entry = tree[path]
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{path}"
        download(dict(path=path, bytes_url=url, size=entry["size"], checksum=entry["sha"],
                      checksum_algorithm="git"), cache=ASSETS, chunk_bytes=2**21,
                 resolve_redirect=False)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(acquire, FILES))
    with (ASSETS / "nice_stand.py").open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


if __name__ == "__main__":
    print("Verified author code SHA-256", fetch_nice(), flush=True)
