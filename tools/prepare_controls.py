"""Materialize the three archived control-arm descriptors required by calibration."""
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    metadata = json.loads((root / "configs/control_arms.json").read_text(encoding="utf8"))
    for relative, config in metadata.items():
        folder = root / relative
        if not folder.is_dir() or not any(folder.glob("*.pt")):
            raise FileNotFoundError(f"Run the intervention and repeat controls first: {relative}")
        path = folder / "config.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf8")) != config:
                raise ValueError(f"Different configuration already exists in {relative}")
            continue
        with path.open("x", encoding="utf8") as stream:
            json.dump(config, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
