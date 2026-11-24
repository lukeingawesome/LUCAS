"""Few-label adaptation: logistic heads fitted from scratch on frozen features with growing label budgets.

    python adapt.py --data data.csv --features features/ --models LUCAS-Tri LUCAS-CT --out results/

data.csv: image_path, patient_id, label (0/1) and optionally split (train/test). Rows must be in the order used for
extract_features.py. Without a split column, patients are split once 50/50 (stratified by label) into a label pool
and a held-out test half. At each budget the same label draws are used for every model; each draw keeps the pool's
prevalence. Performance is measured on the test half with a patient bootstrap shared by all models.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lucas.metrics import auprc, auroc, bootstrap_indices, ci, fit_logistic, p_two_sided, score

BUDGETS = [25, 50, 100, 250, 500, 1000, 2500, 5000, "all"]
SPLIT_SEED = 20260929


def draw(y, pool, n, rng):
    pos, neg = pool[y[pool] == 1], pool[y[pool] == 0]
    k = min(max(int(round(n * len(pos) / len(pool))), 3), len(pos))
    return np.r_[rng.choice(pos, k, replace=False), rng.choice(neg, min(n - k, len(neg)), replace=False)]


def split_pool(d, y, rng):
    if "split" in d.columns and {"train", "test"} <= set(d.split.str.lower()):
        s = d.split.str.lower().to_numpy()
        return np.flatnonzero(s == "train"), np.flatnonzero(s == "test")
    test = np.zeros(len(d), bool)
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        test[rng.choice(idx, len(idx) // 2, replace=False)] = True
    return np.flatnonzero(~test), np.flatnonzero(test)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--reference", default=None, help="model whose difference to the others is reported (default: first)")
    p.add_argument("--out", required=True)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--draws", type=int, default=10, help="label draws per budget up to 250 labels (half above)")
    a = p.parse_args()
    d = pd.read_csv(a.data)
    y, pid = d.label.to_numpy(int), d.patient_id.to_numpy()
    rng = np.random.default_rng(SPLIT_SEED)
    pool, test = split_pool(d, y, rng)
    X = {Path(m).name: np.load(Path(a.features) / f"{Path(m).name}.npy").astype(np.float32) for m in a.models}
    ref = Path(a.reference or a.models[0]).name
    boot = bootstrap_indices(pid[test], a.boot)
    yt = y[test]
    print(f"pool {len(pool)} ({y[pool].sum()} positive), test {len(test)} ({yt.sum()} positive)")
    rows = []
    for budget in [b for b in BUDGETS if b == "all" or b < len(pool)]:
        draws = [pool] if budget == "all" else [draw(y, pool, budget, rng) for _ in range(a.draws if budget <= 250 else max(1, a.draws // 2))]
        scores = {m: [score(x[test], fit_logistic(x[i], y[i])) for i in draws] for m, x in X.items()}
        for metric, fn in (("AUROC", auroc), ("AUPRC", auprc)):
            reps = {m: np.array([np.mean([fn(yt[b], s[b]) for s in ss]) for b in boot]) for m, ss in scores.items()}
            for m, ss in scores.items():
                r = {"budget": budget, "metric": metric, "model": m, "estimate": np.mean([fn(yt, s) for s in ss]),
                     "n_test": len(test), "positives_test": int(yt.sum())}
                r["lo"], r["hi"] = ci(reps[m])
                if m != ref:
                    delta = reps[ref] - reps[m]
                    r[f"{ref}_minus_model"] = np.mean([fn(yt, s) for s in scores[ref]]) - r["estimate"]
                    r["delta_lo"], r["delta_hi"] = ci(delta)
                    r["p"] = p_two_sided(delta)
                rows.append(r)
        print(f"budget {budget} done", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "adaptation.csv", index=False)
    print(table.pivot_table(index="budget", columns=["metric", "model"], values="estimate", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
