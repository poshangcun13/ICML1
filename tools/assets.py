"""Acquire public release inputs on request. Keep data and upstream worktrees untracked."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
BENCH = ROOT / "research/rsvp_benchmark"
PILOT = ROOT / "experiments/visual_eeg_pilot/assets"
HASHES = {p: h for h, p in (s.split("  ", 1) for s in
          (ROOT / "configs/assets.sha256").read_text(encoding="utf8").splitlines())}
SOURCES = json.loads((ROOT / "configs/sources.json").read_text(encoding="utf8"))
HF = {
    "CrossModalAudit/models/clip_b32": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"),
    "CrossModalAudit/models/clip_b16": ("openai/clip-vit-base-patch16", "main"),
    "CrossModalAudit/models/whisper": ("openai/whisper-tiny.en", "87c7102498dcde7456f24cfd30239ca606ed9063"),
    "CrossModalAudit/models/siglip": ("google/siglip-base-patch16-224", "main"),
    "CrossModalAudit/models/mobileclip2": ("timm/MobileCLIP2-S0-OpenCLIP", "main"),
    "ExternalRetrievalAudit/DINOv2": ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415"),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def receive(url, path, expected):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".part")
        with requests.get(url, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            with temp.open("wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
        if sha(temp) != expected:
            raise ValueError(f"Checksum mismatch for {path.name}, leaving staged download separate")
        temp.replace(path)
    if sha(path) != expected:
        raise ValueError(f"Existing file differs from expected hash: {path.name}")
    print("Verified", path.relative_to(ROOT))


def sources():
    for folder, (repo, commit) in SOURCES.items():
        here = DATA / folder
        def git(*args):
            return subprocess.check_output(["git", "-c", "core.autocrlf=false", *args], cwd=here, text=True).strip()
        if not here.exists():
            here.mkdir(parents=True)
            git("init", "-q")
            git("remote", "add", "origin", f"https://github.com/{repo}.git")
            git("fetch", "-q", "--depth=1", "origin", commit)
            git("checkout", "-q", "--detach", commit)
        if not (here / ".git").exists() or git("rev-parse", "HEAD") != commit:
            raise ValueError(f"Verify the revision in {folder}. Existing folders are never replaced.")
        print("Pinned", repo, commit)


def base():
    for item in json.loads((PILOT / "manifest.json").read_text(encoding="utf8")):
        receive(item["source"], PILOT / item["file"], item["sha256"])
    source = "https://osf.io/download/3mwje/"
    key = "ORHA_Stimuli_OSF/stimuli.zip"
    archive = DATA / key
    receive(source, archive, HASHES[key])
    manifest = archive.with_name("manifest.json")
    if not manifest.exists():
        manifest.write_text(json.dumps(dict(source=source, size=archive.stat().st_size,
                            sha256=HASHES[key], osf_sha256=HASHES[key])), encoding="utf8")


def models():
    for path, digest in HASHES.items():
        folder = Path(path).parent.as_posix()
        if folder in HF:
            repo, rev = HF[folder]
            receive(f"https://huggingface.co/{repo}/resolve/{rev}/{Path(path).name}", DATA / path, digest)
    for key, url in {
        "NeuroDisc_public_weights/dino_vitbase16_pretrain.pth": "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth",
        "Visual_EEG_frontier_lite/dinov2_vits14_pretrain.pth": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
        "Visual_EEG_frontier_lite/RN50.pt": "https://openaipublic.azureedge.net/clip/models/" + HASHES["Visual_EEG_frontier_lite/RN50.pt"] + "/RN50.pt",
    }.items():
        receive(url, DATA / key, HASHES[key])


def flickr():
    for name, digest in HASHES.items():
        if name.endswith(".parquet"):
            remote = "https://huggingface.co/datasets/lmms-lab-encoder/flickr30k/resolve/765d117f3eec816f2bfdc2d73ebb50a6f77b86a4/data/"
        elif name.endswith(("Flickr8k_Dataset.zip", "Flickr8k_text.zip")):
            remote = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/"
        else:
            continue
        receive(remote + Path(name).name, DATA / name, digest)


def evd():
    sys.path.insert(0, str(BENCH))
    from fetch_data import RELEASE, download
    reply = requests.get(RELEASE + "manifest.json", timeout=60)
    reply.raise_for_status()
    manifest = {row["path"]: row for row in reply.json()}
    items = []
    for participant in range(1, 4):
        for visit in range(1, 5):
            person, day = f"sub-{participant:02d}", f"ses-{visit:02d}"
            for task in ["test"] + [f"train_run-{i:02d}" for i in range(1, 6)]:
                base = f"{person}/{day}/eeg/{person}_{day}_task-{task}"
                for suffix in ("_events.tsv", "_eeg.bdf"):
                    items.append(manifest[base + suffix])
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, items))


def verify():
    errors = []
    for key, digest in HASHES.items():
        p = DATA / key
        if not p.is_file() or sha(p) != digest:
            errors.append(key)
    for item in json.loads((PILOT / "manifest.json").read_text(encoding="utf8")):
        p = PILOT / item["file"]
        if not p.is_file() or sha(p) != item["sha256"]:
            errors.append(item["file"])
    if errors:
        raise SystemExit("Missing or changed inputs:\n" + "\n".join(errors))
    print(f"Verified {len(HASHES)} static files and two image-feature archives.")


if __name__ == "__main__":
    tasks = {func.__name__: func for func in (base, sources, models, flickr, evd, verify)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=tasks)
    for task in parser.parse_args().tasks:
        tasks[task]()
