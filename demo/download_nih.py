"""Download the first ChestX-ray14 archive from the NIH and confirm that the bundled demo images are unmodified.

The archive (about 2 GB, 4,999 images) is public and needs no account. The full dataset and its labels are at
https://nihcc.app.box.com/v/ChestXray-NIHCC.

    python demo/download_nih.py --out nih/
"""
import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SHA256 = "fd8e3542db6351ae9377779033f5d5c5f32fe50eb0830b519fbf1a7e791354b1"
URL = "https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz"   # images_001.tar.gz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="nih")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "images_001.tar.gz"
    if not archive.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, archive)
    digest = hashlib.sha256()
    with open(archive, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise SystemExit(f"{archive} does not match the expected checksum; delete it and run again")
    with tarfile.open(archive) as t:
        if hasattr(tarfile, "data_filter"):
            t.extractall(out, filter="data")
        else:
            t.extractall(out, members=[m for m in t.getmembers() if m.isfile() and m.name.startswith("images/") and ".." not in m.name])
    manifest = pd.read_csv(HERE / "images" / "manifest.csv")
    bad = [f for f, h in zip(manifest.image, manifest.sha256)
           if hashlib.sha256((out / "images" / f).read_bytes()).hexdigest() != h]
    print("all demo images match the NIH originals" if not bad else f"mismatch: {bad}")


if __name__ == "__main__":
    main()
