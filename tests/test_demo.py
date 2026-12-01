"""Checks that the released LUCAS-Tri weights reproduce demo/expected_features.npz on CPU."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
import run_demo  # noqa: E402


def test_demo_matches_expected_features():
    out = run_demo.run(["LUCAS-Tri"], device="cpu")
    expected = np.load(run_demo.HERE / "expected_features.npz")
    assert run_demo.compare(out, expected) >= run_demo.MIN_COSINE
