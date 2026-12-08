"""Metrics (implemented from their formulas, checked against hand calculations in the tests),
cluster bootstrap over test bearings and calibration helpers."""
import numpy as np
from scipy.optimize import minimize_scalar

N_CLASSES = 3


def confusion(y, yhat, c=N_CLASSES):
    """cm[i, j] = number of windows with true class i predicted as class j."""
    cm = np.zeros((c, c), dtype=np.int64)
    np.add.at(cm, (np.asarray(y), np.asarray(yhat)), 1)
    return cm


def per_class(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return prec, rec, f1


def macro_f1(y, yhat):
    return float(per_class(confusion(y, yhat))[2].mean())


def balanced_accuracy(y, yhat):
    cm = confusion(y, yhat)
    present = cm.sum(axis=1) > 0
    return float(per_class(cm)[1][present].mean())


def accuracy(y, yhat):
    return float(np.mean(np.asarray(y) == np.asarray(yhat)))


def missed_fault_rate(y, yhat):
    """faulty windows (class 1 or 2) predicted Healthy / faulty windows."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    f = y > 0
    return float(np.mean(yhat[f] == 0)) if f.any() else float("nan")


def false_alarm_rate(y, yhat):
    """healthy windows predicted faulty / healthy windows."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    h = y == 0
    return float(np.mean(yhat[h] > 0)) if h.any() else float("nan")


def cross_entropy(y, p, eps=1e-12):
    """L_CE = -(1/N) sum_i ln p_{i, y_i}."""
    p = np.clip(np.asarray(p, float), eps, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y)), np.asarray(y)])))


def ece(y, p, n_bins=10):
    """Expected calibration error with equal-width bins on the maximum predicted probability."""
    p = np.asarray(p, float)
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    corr = (pred == np.asarray(y)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    tot = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            tot += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(tot)


def imbalance_ratio(y, c=N_CLASSES):
    n = np.bincount(np.asarray(y), minlength=c)
    return float(n.max() / n.min())


def all_metrics(y, p):
    yhat = np.asarray(p).argmax(axis=1)
    cm = confusion(y, yhat)
    prec, rec, f1 = per_class(cm)
    return dict(macro_f1=float(f1.mean()), balanced_accuracy=balanced_accuracy(y, yhat), accuracy=accuracy(y, yhat),
                mfr=missed_fault_rate(y, yhat), far=false_alarm_rate(y, yhat), ece=ece(y, p),
                cross_entropy=cross_entropy(y, p), precision=prec.tolist(), recall=rec.tolist(), f1=f1.tolist(),
                cm=cm.tolist())


def mean_sd(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


# ------------------------------------------------------------------ stratified cluster bootstrap
def bootstrap_resamples(codes, y, B, seed=0):
    """Draw B resamples of test bearings with replacement *within each class*; returns list of index arrays
    (all windows of every drawn bearing, duplicates kept)."""
    rng = np.random.default_rng(seed)
    codes = np.asarray(codes)
    by_bearing = {b: np.flatnonzero(codes == b) for b in np.unique(codes)}
    cls = {b: int(y[ix[0]]) for b, ix in by_bearing.items()}
    groups = [[b for b in by_bearing if cls[b] == c] for c in sorted(set(cls.values()))]
    out = []
    for _ in range(B):
        draw = []
        for g in groups:
            for b in rng.choice(g, size=len(g), replace=True):
                draw.append(by_bearing[b])
        out.append(np.concatenate(draw))
    return out


def bootstrap_ci(y, yhat_list, resamples, metric=macro_f1, paired_with=None):
    """95 % percentile interval of metric(y, yhat) over bearing resamples. yhat_list: predictions of the
    seeds (the metric is averaged over seeds inside each resample). With paired_with, the interval of the
    difference metric(model) - metric(other) on identical resamples."""
    vals = []
    for ix in resamples:
        a = np.mean([metric(y[ix], yh[ix]) for yh in yhat_list])
        if paired_with is not None:
            a -= np.mean([metric(y[ix], yh[ix]) for yh in paired_with])
        vals.append(a)
    vals = np.sort(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), vals


# ------------------------------------------------------------------ temperature scaling
def temperature_scale(p, T, eps=1e-6):
    lp = np.log(np.clip(p, eps, 1.0)) / T
    lp -= lp.max(axis=1, keepdims=True)
    q = np.exp(lp)
    return q / q.sum(axis=1, keepdims=True)


def fit_temperature(y, p):
    """T minimising the cross-entropy of temperature-scaled probabilities (fitted on validation data only)."""
    r = minimize_scalar(lambda t: cross_entropy(y, temperature_scale(p, t)), bounds=(0.05, 20), method="bounded")
    return float(r.x)
