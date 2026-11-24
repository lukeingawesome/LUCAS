import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auroc(y, s):
    return float(roc_auc_score(y, s)) if 0 < np.sum(y) < len(y) else np.nan


def auprc(y, s):
    return float(average_precision_score(y, s)) if 0 < np.sum(y) < len(y) else np.nan


def bootstrap_indices(groups, n_boot=1000, seed=0):
    """Resample patients (not films); each draw returns the row indices of the sampled patients."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq, inverse = np.unique(groups, return_inverse=True)
    rows = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    return [np.concatenate([rows[g] for g in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n_boot)]


def ci(values, level=0.95):
    values = np.asarray(values, float)
    lo, hi = np.nanpercentile(values, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def p_two_sided(deltas):
    deltas = np.asarray(deltas, float)
    deltas = deltas[np.isfinite(deltas)]
    if not len(deltas):
        return np.nan
    tail = min((deltas <= 0).mean(), (deltas >= 0).mean())
    return float(min(1.0, max(2 * tail, 1 / (len(deltas) + 1))))


def fit_logistic(X, y, C=1.0, device="cpu"):
    """L2-regularised, class-weighted logistic regression (LBFGS). Returns weights with the bias last."""
    import torch
    X = torch.from_numpy(np.asarray(X, np.float32)).to(device)
    y = torch.from_numpy(np.asarray(y, np.float32)).to(device)
    w = torch.zeros(X.shape[1] + 1, device=device, requires_grad=True)
    pos_weight = (1 - y).sum() / y.sum()
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X @ w[:-1] + w[-1]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y, pos_weight=pos_weight) + (w[:-1] ** 2).sum() / (2 * C * len(y))
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().cpu().numpy()


def score(X, w):
    return X @ w[:-1] + w[-1]
