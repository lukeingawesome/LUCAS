"""Convert chest radiograph DICOMs to the PNGs the models were trained on.

VOI LUT, MONOCHROME1 inversion, min-max scaling to 8 bit, zero padding to a square, 600 px bicubic.

    python dicom_to_png.py --src dicoms/ --dst pngs/ [--workers 8]

Writes <dst>/png/<index>.png and <dst>/index.csv (index, source path, status). No DICOM header field is copied.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
SIZE = 600


def render(path):
    import pydicom
    from pydicom.pixels import apply_voi_lut
    ds = pydicom.dcmread(path)
    if "SamplesPerPixel" not in ds:
        ds.SamplesPerPixel = 1
    if "PhotometricInterpretation" not in ds:
        ds.PhotometricInterpretation = "MONOCHROME2"
    arr = ds.pixel_array
    if arr.ndim == 3:
        arr = arr.mean(-1) if ds.SamplesPerPixel == 3 else arr[0]
    a = apply_voi_lut(arr, ds).astype(np.float32)
    if str(ds.PhotometricInterpretation) == "MONOCHROME1":
        a = a.max() - a
    lo, hi = float(a.min()), float(a.max())
    return (np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)


def to_square(a, size=SIZE):
    h, w = a.shape
    s = max(h, w)
    a = np.pad(a, (((s - h) // 2, s - h - (s - h) // 2), ((s - w) // 2, s - w - (s - w) // 2)), constant_values=0)
    return np.asarray(Image.fromarray(a).resize((size, size), Image.BICUBIC))


def convert(job):
    i, src, dst = job
    try:
        Image.fromarray(to_square(render(src))).save(Path(dst) / "png" / f"{i:07d}.png", compress_level=1)
        return {"index": i, "source": str(src), "status": "ok"}
    except Exception as e:  # noqa: BLE001
        return {"index": i, "source": str(src), "status": f"failed: {type(e).__name__}: {e}"[:200]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--any-extension", action="store_true", help="also read files without a .dcm extension")
    a = p.parse_args()
    files = sorted(f for f in Path(a.src).rglob("*") if f.is_file() and (f.suffix.lower() == ".dcm" or (a.any_extension and not f.suffix)))
    (Path(a.dst) / "png").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        records = list(ex.map(convert, [(i, f, a.dst) for i, f in enumerate(files)], chunksize=16))
    with open(Path(a.dst) / "index.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, ["index", "source", "status"])
        writer.writeheader()
        writer.writerows(records)
    print(f"{sum(r['status'] == 'ok' for r in records)} / {len(records)} converted")


if __name__ == "__main__":
    main()
