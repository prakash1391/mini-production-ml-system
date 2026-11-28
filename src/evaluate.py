"""Metrics, cost-sensitive threshold search and bootstrap uncertainty."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, recall_score

# Illustrative business cost assumptions (INR). Re-run the sensitivity table if they change.
COST_FN = 18_500.0   # missed fraud: chargeback / dispute liability
COST_FP = 250.0      # false alert: step-up OTP friction / analyst review

# Dense log-spaced low end (cost-optimal thresholds under extreme asymmetry sit well below 0.05)
THRESHOLD_GRID = np.unique(np.concatenate([np.geomspace(0.001, 0.05, 30), np.linspace(0.05, 0.98, 187)]))


def confusion_counts(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return tn, fp, fn, tp


def expected_financial_loss(y_true, y_pred, c_fn: float = COST_FN, c_fp: float = COST_FP) -> float:
    _, fp, fn, _ = confusion_counts(y_true, y_pred)
    return float(fn * c_fn + fp * c_fp)


def no_model_loss(y_true, c_fn: float = COST_FN) -> float:
    """Loss if every transaction is approved (all fraud missed)."""
    return float(np.asarray(y_true).sum() * c_fn)


def recall_at_precision(y_true, y_prob, min_prec: float = 0.80) -> float:
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    valid = rec[prec >= min_prec]
    return float(valid.max()) if len(valid) else 0.0


def sweep_thresholds(y_true, probs, grid=THRESHOLD_GRID, c_fn: float = COST_FN, c_fp: float = COST_FP) -> np.ndarray:
    """Expected loss at every threshold in `grid` (vectorised)."""
    y = np.asarray(y_true).astype(bool)
    probs = np.asarray(probs)
    preds = probs[:, None] >= grid[None, :]
    fn = (y[:, None] & ~preds).sum(axis=0)
    fp = (~y[:, None] & preds).sum(axis=0)
    return fn * c_fn + fp * c_fp


def select_threshold(losses: np.ndarray, grid=THRESHOLD_GRID) -> float:
    """Cost-minimising threshold; ties (a flat plateau) resolve to the middle of the plateau for stability."""
    idx = np.flatnonzero(losses == losses.min())
    return float(grid[idx[len(idx) // 2]])


def bootstrap_ci(y_true, probs, tau: float, n_boot: int = 500, seed: int = 42,
                 c_fn: float = COST_FN, c_fp: float = COST_FP) -> dict:
    """95% percentile bootstrap CIs on the holdout set (rows resampled with replacement)."""
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    ap, rec, saved = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb = y_true[idx], probs[idx]
        if yb.sum() == 0:
            continue
        pred = (pb >= tau).astype(int)
        base = no_model_loss(yb, c_fn)
        ap.append(average_precision_score(yb, pb))
        rec.append(recall_score(yb, pred, zero_division=0))
        saved.append((base - expected_financial_loss(yb, pred, c_fn, c_fp)) / base * 100.0)
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return {"pr_auc": q(ap), "recall": q(rec), "loss_saved_pct": q(saved), "n_valid_resamples": len(ap)}
