"""Read a subject from the 17-channel THINGS release."""
from pathlib import Path
import shutil, tempfile, time
from zipfile import BadZipFile, ZipFile
import numpy as np
HERE = Path(__file__).resolve().parent


def load_eeg(subject, split, *, archive=None):
    code = f"sub-{subject:02d}"
    if archive is None:
        archive = HERE.parents[1] / "datasets" / "THINGS-EEG2_17ch_100Hz" / f"{code}.zip"
    member = f"{code}/preprocessed_eeg_{split}.npy"
    for attempt in range(3):
        try:
            with ZipFile(archive) as zip_file, tempfile.TemporaryFile() as stream:
                with zip_file.open(member) as source:
                    shutil.copyfileobj(source, stream, length=1024 * 1024)
                stream.seek(0)
                data = np.load(stream, allow_pickle=True).item()
            if not np.allclose(data["times"], np.arange(-20, 80) / 100):
                raise ValueError(f"Unexpected time grid in {member}")
            values = data["preprocessed_eeg_data"]
            expected = (16540, 4, 17, 100) if split == "training" else (200, 80, 17, 100)
            if values.shape != expected or not np.isfinite(values).all():
                raise ValueError(f"Invalid EEG array in {member}")
            return values.astype(np.float32, copy=False)
        except BadZipFile:
            if attempt == 2:
                raise
            print(f"Retrying release ZIP member {member}", flush=True)
