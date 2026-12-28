"""Write figures using Matplotlib, with no external styling package."""
from pathlib import Path
import json
from PIL import Image
from pypdf import PdfReader


def export_figure(fig, target, *, formats, dpi, write_manifest, provenance):
    for ext in formats:
        options = {"metadata": {"CreationDate": None, "ModDate": None}} if ext == "pdf" else {}
        fig.savefig(target.with_suffix("." + ext), dpi=dpi, facecolor="white", **options)
    if write_manifest:
        target.with_suffix(".export.json").write_text(json.dumps(provenance, indent=2), encoding="utf8")


def verify(path, width, dpi):
    p = PdfReader(path.with_suffix(".pdf")).pages[0]
    assert not p.images and abs(float(p.mediabox.width) * 25.4 / 72 - width) < .03
    with Image.open(path.with_suffix(".png")) as image:
        assert abs(image.info["dpi"][0] - dpi) < .2
        return {"width_mm": width, "pixels": list(image.size), "dpi": dpi}
