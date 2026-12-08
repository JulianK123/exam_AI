"""Compared solutions, feature assembly and the Gaussian-process Bayesian optimiser.

  REF   : L2 Logistic Regression on 8 basic time-domain statistics (simple reference)
  A     : Lessmeier et al. (2016): 23 features, max-separation-distance selection, majority-vote ensemble
  B     : Aburakhia et al. (2022): WPT(db4, k) + FFT, m dominant peaks (A*f), Random Forest tuned by GP-BO
  B+ORD, B+RMS, PROP, PROP-N : proposed improvement (colloquium Algorithm 2) and its ablations
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.features.signal_features import ENV_BANDS, ORDER_TOLS

N_CLASSES = 3
VARIANTS = ["B", "B+ORD", "B+RMS", "PROP", "PROP-N"]


# ------------------------------------------------------------------ feature assembly
class RegimeContext:
    """Standardised log(RMS): mean and std fitted on the training rows only (Algorithm 2, line 11)."""

    def fit(self, rms):
        lr = np.log(rms)
        self.mu, self.sd = float(lr.mean()), float(lr.std() + 1e-12)
        return self

    def transform(self, rms):
        return ((np.log(rms) - self.mu) / self.sd)[:, None]


def order_cols(band, tol):
    nb, nt = ENV_BANDS.index(band), ORDER_TOLS.index(tol)
    start = (nb * len(ORDER_TOLS) + nt) * 6
    return slice(start, start + 6)


def assemble(F, idx, variant, p, ctx=None):
    """Feature matrix of rows idx for a Solution B variant. p holds k, m (and band, tol for order features).
    ctx: fitted RegimeContext (fitted on training rows by the caller)."""
    wpt = F[f"wpt{p['k']}"][idx][:, :, :p["m"]].reshape(len(idx), -1)
    rms = F["rms"][idx]
    if variant == "B":
        return wpt
    ordf = F["ord"][idx][:, order_cols(p.get("band", "bp"), p.get("tol", 0.3))]
    st = F["stats"][idx]
    kurt, cf = st[:, 5:6], st[:, 6:7]
    if variant == "B+ORD":                      # order envelope peaks, no amplitude normalisation
        return np.hstack([wpt, ordf])
    if variant == "B+RMS":                      # amplitude normalisation only
        return np.hstack([wpt / rms[:, None], ctx.transform(rms)])
    if variant == "PROP":                       # Algorithm 2 as planned: B(x) + order peaks of x/RMS(x) + context
        return np.hstack([wpt, ordf / rms[:, None], kurt, cf, ctx.transform(rms)])
    if variant == "PROP-N":                     # fully normalised variant: B(x/RMS) + order peaks of x/RMS + context
        return np.hstack([wpt / rms[:, None], ordf / rms[:, None], kurt, cf, ctx.transform(rms)])
    raise ValueError(variant)


# ------------------------------------------------------------------ models
def make_rf(p, seed):
    return RandomForestClassifier(n_estimators=int(p["n_estimators"]),
                                  max_depth=None if p["max_depth"] >= 45 else int(p["max_depth"]),
                                  max_features=float(p["max_features"]), min_samples_leaf=int(p["min_samples_leaf"]),
                                  max_samples=0.5, class_weight="balanced", n_jobs=-1, random_state=seed)


def make_ref(C_reg, seed):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_reg, class_weight="balanced", max_iter=5000,
                                                              random_state=seed))


def separation_distance(Xn, y):
    """Lessmeier et al. (2016), Sec. 7.1: d_j = 1/(n Nc^2) sum_k sum_c sum_i (x_ijk - m_jc)^2 on features
    normalised to [0, 1]; returns d_j / max(d). n = samples per class (classes are averaged)."""
    cls = np.unique(y)
    means = np.stack([Xn[y == c].mean(axis=0) for c in cls])         # (Nc, Q)
    d = np.zeros(Xn.shape[1])
    for k in cls:
        Xk = Xn[y == k]
        for mc in means:
            d += np.mean((Xk - mc) ** 2, axis=0)
    d /= len(cls) ** 2
    return d / d.max()


class LessmeierEnsemble:
    """Min-max normalisation -> feature selection (d_j >= threshold) -> 6 classifiers -> majority vote.
    Members: CART, RF, boosted trees, MLP, SVM (RBF), kNN. ELM and the PSO tuning of the SVM of the original
    paper are not available in scikit-learn; the SVM uses default C and gamma (documented approximation).
    SVM, kNN and MLP are trained on a stratified random subset of at most `sub` windows (compute budget)."""

    def __init__(self, threshold=0.7, seed=42, sub=10000):
        self.threshold, self.seed, self.sub = threshold, seed, sub

    def fit(self, X, y):
        self.lo, self.hi = X.min(axis=0), X.max(axis=0)
        Xn = self._norm(X)
        self.d = separation_distance(Xn, y)
        self.sel = np.flatnonzero(self.d >= self.threshold)
        Xs = Xn[:, self.sel]
        rng = np.random.default_rng(self.seed)
        sub = rng.choice(len(y), size=min(self.sub, len(y)), replace=False)
        s = self.seed
        self.members = [
            (DecisionTreeClassifier(class_weight="balanced", random_state=s), False),
            (RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=s), False),
            (HistGradientBoostingClassifier(class_weight="balanced", random_state=s), False),
            (MLPClassifier(hidden_layer_sizes=(50,), max_iter=300, early_stopping=True, random_state=s), True),
            (SVC(class_weight="balanced", random_state=s), True),
            (KNeighborsClassifier(n_neighbors=5, n_jobs=-1), True),
        ]
        for mdl, use_sub in self.members:
            if use_sub:
                mdl.fit(Xs[sub], y[sub])
            else:
                mdl.fit(Xs, y)
        return self

    def _norm(self, X):
        return np.clip((X - self.lo) / np.where(self.hi > self.lo, self.hi - self.lo, 1.0), -0.5, 1.5)

    def predict_proba(self, X):
        """Vote shares of the six members; a tiny RF probability term only breaks voting ties."""
        Xs = self._norm(X)[:, self.sel]
        votes = np.zeros((len(X), N_CLASSES))
        for mdl, _ in self.members:
            votes[np.arange(len(X)), mdl.predict(Xs)] += 1
        p = votes / len(self.members)
        rf = self.members[1][0].predict_proba(Xs)
        return (p + 1e-3 * rf) / (1 + 1e-3)                 # tie-break only; rows sum to 1
