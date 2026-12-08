"""Small Bayesian optimiser: Gaussian-process surrogate (Matern 5/2 + noise) and expected improvement.

Solution B was tuned with "Bayesian Optimization with Gaussian Processes" by Aburakhia et al. (2022) without
giving the search space or budget; here the space and the budget (30 trials) are fixed in advance and every
trial is logged. Parameters are encoded on [0, 1]; integer / categorical parameters are decoded by rounding.
"""
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def decode(u, space):
    p = {}
    for ui, (name, kind, vals) in zip(u, space):
        if kind == "cat":
            p[name] = vals[min(int(ui * len(vals)), len(vals) - 1)]
        elif kind == "int":
            p[name] = int(round(vals[0] + ui * (vals[1] - vals[0])))
        elif kind == "log":
            p[name] = float(np.exp(np.log(vals[0]) + ui * (np.log(vals[1]) - np.log(vals[0]))))
        else:
            p[name] = float(vals[0] + ui * (vals[1] - vals[0]))
    return p


def expected_improvement(mu, sd, best, xi=0.01):
    sd = np.maximum(sd, 1e-9)
    z = (mu - best - xi) / sd
    return (mu - best - xi) * norm.cdf(z) + sd * norm.pdf(z)


def optimise(objective, space, n_trials=30, n_init=8, seed=0, log=print):
    """Maximise objective(params) -> float. Returns list of trials (params, score, extra)."""
    rng = np.random.default_rng(seed)
    U, scores, trials = [], [], []
    for t in range(n_trials):
        if t < n_init:
            u = rng.random(len(space))
        else:
            gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=np.full(len(space), 0.3), nu=2.5)
                                          + WhiteKernel(1e-4), normalize_y=True, n_restarts_optimizer=3,
                                          random_state=seed)
            gp.fit(np.array(U), np.array(scores))
            cand = rng.random((4000, len(space)))
            mu, sd = gp.predict(cand, return_std=True)
            u = cand[np.argmax(expected_improvement(mu, sd, max(scores)))]
        p = decode(u, space)
        s, extra = objective(p)
        U.append(u)
        scores.append(s)
        trials.append(dict(trial=t, params=p, score=s, **extra))
        log(f"  trial {t:2d}  score {s:.4f}  best {max(scores):.4f}  {p}")
    return trials
