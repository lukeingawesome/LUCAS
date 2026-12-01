"""Run the LUCAS demo on the bundled ChestX-ray14 radiographs.

Each image is encoded by each LUCAS encoder into the feature used in the paper (CLS token joined with the mean patch
token, 1,536 values, L2-normalised). With --check, the features are compared with demo/expected_features.npz, computed
by the authors on CPU in float32; every image must reach a cosine similarity of at least 0.9999.

    python demo/run_demo.py                 # all three encoders, writes demo/output_features.npz
    python demo/run_demo.py --check         # also compares with demo/expected_features.npz
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lucas import MODELS, extract_features, load_encoder

HERE = Path(__file__).resolve().parent
MIN_COSINE = 0.9999


def run(models, device="cpu"):
    images = pd.read_csv(HERE / "images" / "manifest.csv")
    paths = [str(HERE / "images" / f) for f in images.image]
    out = {}
    for name in models:
        start = time.time()
        encoder = load_encoder(name, device)
        out[name] = extract_features(encoder, paths, device=device, batch_size=4, num_workers=0, bf16=False)
        print(f"{name}: {len(paths)} images -> {out[name].shape} in {time.time() - start:.0f} s")
    return out


def compare(out, expected):
    worst = 1.0
    for name, X in out.items():
        E = expected[name]
        if X.shape != E.shape:
            raise SystemExit(f"{name}: shape {X.shape} does not match expected {E.shape}")
        cos = (X * E).sum(1) / (np.linalg.norm(X, axis=1) * np.linalg.norm(E, axis=1))
        print(f"{name}: lowest cosine similarity to the expected features {cos.min():.6f}")
        worst = min(worst, float(cos.min()))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(HERE / "output_features.npz"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    out = run(a.models, a.device)
    np.savez(a.out, **out)
    print(f"wrote {a.out}")
    if a.check:
        if compare(out, np.load(HERE / "expected_features.npz")) < MIN_COSINE:
            raise SystemExit("FAILED")
        print("PASSED")


if __name__ == "__main__":
    main()
