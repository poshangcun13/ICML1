"""Extend the fixed DINO-base bank to the existing Alljoined held-out photo lists."""
import argparse
from pathlib import Path

import numpy as np

from neurodisc_dreamsim import CACHE, TRAIN_ZIP_SHA, digest, extract, load_cls_model, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    root = args.results
    lists = sorted((root / "alljoined_photo_data_v2").glob("sub-*_epochs.npz"))
    assert len(lists) == 10
    required = np.unique(np.concatenate([np.load(p, allow_pickle=False)["fine_ids"] for p in lists]))
    bank = root / "neurodisc_dreamsim_features_v1/dreamsim_base/gallery.npz"
    with np.load(bank, allow_pickle=False) as data:
        cached_ids = data["train_ids"]
        cached_features = data["train"]
    missing = np.setdiff1d(required, cached_ids)
    overlap = np.flatnonzero(np.isin(cached_ids, required))
    probe = overlap[:48]
    archive = CACHE / "stimuli/training_images.zip"
    source_hash = digest(archive, TRAIN_ZIP_SHA)
    metadata = np.load(CACHE / "stimuli/image_metadata.npy", allow_pickle=True).item()
    backbone = args.assets / "dino_vitbase16_pretrain.pth"
    adapter = args.assets / "dreamsim_official/dino_vitb16_single_lora"
    model, preprocessing = load_cls_model(backbone, adapter)
    extracted = extract(archive, "train", np.r_[cached_ids[probe], missing],
                        metadata, model, preprocessing)["dreamsim_base"]
    np.testing.assert_allclose(extracted[:len(probe)], cached_features[probe], atol=1e-6, rtol=0)
    ids = np.r_[cached_ids[overlap], missing]
    feature = np.concatenate((cached_features[overlap], extracted[len(probe):]))
    order = np.argsort(ids)
    np.testing.assert_array_equal(ids[order], required)
    path = args.out / "dino_base.npz"
    np.savez_compressed(path, train_ids=ids[order], train=feature[order])
    write_json(args.out / "manifest.json", dict(stimulus_sha256=source_hash,
               weights_sha256=sha256(backbone), original_bank_sha256=sha256(bank),
               checked_overlap=len(probe), computed=len(missing), reused=len(overlap),
               bank_sha256=sha256(path)))


if __name__ == "__main__":
    main()
