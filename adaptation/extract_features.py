"""Frozen image features (CLS and mean patch token, L2-normalised, 1,536-d) for every image in a CSV.

    python extract_features.py --data data.csv --models LUCAS-Tri LUCAS-CT --out features/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lucas import extract_features, load_encoder


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="CSV with an image_path column")
    p.add_argument("--models", nargs="+", required=True, help="names in lucas.MODELS, Hugging Face repo ids or local folders")
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    paths = pd.read_csv(a.data).image_path.tolist()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.models:
        tag = Path(name).name
        target = out / f"{tag}.npy"
        if target.exists() and len(np.load(target, mmap_mode="r")) == len(paths):
            print(f"{tag}: already extracted")
            continue
        X = extract_features(load_encoder(name, a.device), paths, a.device, a.batch_size, a.workers)
        np.save(target, X.astype(np.float32))
        (out / f"{tag}.json").write_text(json.dumps({"model": name, "rows": len(X), "dim": int(X.shape[1])}))
        print(f"{tag}: {X.shape}")


if __name__ == "__main__":
    main()
