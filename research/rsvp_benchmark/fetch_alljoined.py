"""Fetch the first four test blocks for an independent Alljoined-1.6M check."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import argparse
import hashlib
import json
from zipfile import ZipFile

import numpy as np
import requests

from fetch_data import CACHE, RELEASE as THINGS_RELEASE, ROOT, download

EXTERNAL_CACHE = ROOT / "datasets" / "Alljoined_NEMAR_v1.0.2"
RELEASE = "https://data.nemar.org/nm000134/v1.0.2/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if len(set(args.subjects)) != len(args.subjects) or any(s < 1 or s > 20 for s in args.subjects):
        raise ValueError("Alljoined subject IDs must be unique and between 1 and 20")
    response = requests.get(RELEASE + "manifest.json", timeout=20)
    response.raise_for_status()
    manifest = {row["path"]: row for row in response.json()}
    stems = [f"sub-{subject:02d}/ses-01/eeg/sub-{subject:02d}_ses-01_task-images_run-{run:02d}"
             for subject in args.subjects for run in range(1, 5)]
    items = [manifest[f"{stem}_{suffix}"] for stem in stems for suffix in ("events.tsv", "eeg.edf")]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(partial(download, cache=EXTERNAL_CACHE), items))
    crosswalk(manifest)


def crosswalk(external):
    response = requests.get(THINGS_RELEASE + "manifest.json", timeout=20)
    response.raise_for_status()
    original = {row["path"]: row for row in response.json()}
    download(original["stimuli/test_images.zip"])
    download(original["stimuli/image_metadata.npy"])
    stimulus = np.load(CACHE / "stimuli/image_metadata.npy", allow_pickle=True).item()
    ids_by_hash = {
        item["checksum"]: int(path.rsplit("/", 1)[1].split(".")[0])
        for path, item in external.items()
        if path.startswith("stimuli/") and path.endswith(".jpg")
        and item["checksum_algorithm"] == "md5" and 16540 <= int(path.rsplit("/", 1)[1].split(".")[0]) < 16740
    }
    if len(ids_by_hash) != 200:
        raise ValueError("Unexpected or duplicate candidate content hashes")
    with ZipFile(CACHE / "stimuli/test_images.zip") as archive:
        paths = {name.rsplit("/", 1)[-1]: name for name in archive.namelist() if name.endswith(".jpg")}
        match = {str(ids_by_hash[hashlib.md5(archive.read(paths[name])).hexdigest()]): k
                 for k, name in enumerate(stimulus["test_img_files"])}
    if len(match) != 200 or set(match.values()) != set(range(200)):
        raise ValueError("External images did not map one-to-one to THINGS-EEG2")
    receipt = {"map": match, "matched": len(match), "verification": "image-byte MD5 equality",
               "alljoined_manifest": RELEASE + "manifest.json",
               "things_image_archive_sha256": original["stimuli/test_images.zip"]["checksum"]}
    (EXTERNAL_CACHE / "verified_test_image_map.json").write_text(json.dumps(receipt, indent=2)+"\n",
                                                                 encoding="utf-8")
    print("Verified a one-to-one cross-dataset match for all 200 candidate images.", flush=True)


if __name__ == "__main__":
    main()
