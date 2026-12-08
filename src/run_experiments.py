"""All experiments. Stages (run in this order; reproduce_all.py calls them):

  python -m src.run_experiments tune       inner CV tuning of every method (no test row is ever indexed)
  python -m src.run_experiments final      locked configs -> 5 seeds on the isolated test set (+ within-regime, KB*)
  python -m src.run_experiments secondary  locked configs -> secondary manifest (N15_M01_F10, other bearings)
  python -m src.run_experiments extra      window-length ablation, random-split leakage test, permutation gate
"""
import json
import os
import sys
import time

import numpy as np

from src import config as C
from src.data import splits as S
from src.eval import metrics_and_diagnostics as M
from src.models import bayes_opt
from src.models.baselines_and_candidate import (LessmeierEnsemble, RegimeContext, assemble, make_ref, make_rf)

OUT = os.path.join(C.RESULTS_DIR, "experiments")
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def load(L=C.WIN):
    z = np.load(os.path.join(C.CACHE_DIR, f"features_L{L}.npz"))
    F = {k: z[k] for k in z.files}
    meta = {k: F[k] for k in ("code", "regime", "rep", "win")}
    return F, meta, S.labels(meta)


def jdump(obj, name):
    with open(os.path.join(OUT, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def jload(name):
    with open(os.path.join(OUT, name)) as fh:
        return json.load(fh)


# ------------------------------------------------------------------ generic fit / predict for every method
def fit_predict(method, p, F, y, tr, ev_list, seed):
    """Fits `method` with params p on rows tr; returns list of probability arrays for each index set in ev_list
    and the training-set probabilities (for the training diagnostics)."""
    if method == "REF":
        mdl = make_ref(p["C"], seed).fit(F["stats"][tr], y[tr])
        return [mdl.predict_proba(F["stats"][ev]) for ev in ev_list], mdl.predict_proba(F["stats"][tr])
    if method == "A":
        mdl = LessmeierEnsemble(p["threshold"], seed).fit(F["less"][tr], y[tr])
        return [mdl.predict_proba(F["less"][ev]) for ev in ev_list], None
    variant = "B" if method in ("B", "B*") else method
    ctx = RegimeContext().fit(F["rms"][tr])                       # fitted on training rows only (Gate 3)
    Xtr = assemble(F, tr, variant, p, ctx)
    assert np.isfinite(Xtr).all()
    mdl = make_rf(p, seed).fit(Xtr, y[tr])
    outs = []
    for ev in ev_list:
        Xe = assemble(F, ev, variant, p, ctx)
        assert np.isfinite(Xe).all()
        outs.append(mdl.predict_proba(Xe))
    return outs, mdl.predict_proba(Xtr[::7])


def cv_evaluate(method, p, F, y, folds, seed=42):
    """Mean validation Macro-F1 over the regime-and-bearing-disjoint folds + per-fold diagnostics + OOF probs."""
    res, oof_y, oof_p = [], [], []
    for f in folds:
        t = time.time()
        (pv,), ptr = fit_predict(method, p, F, y, f["train"], [f["val"]], seed)
        r = dict(val_regime=f["val_regime"], val_macro_f1=M.macro_f1(y[f["val"]], pv.argmax(1)),
                 val_ce=M.cross_entropy(y[f["val"]], pv), sec=time.time() - t)
        if ptr is not None:
            ytr = y[f["train"]] if method in ("REF",) else y[f["train"]][::7]
            r.update(train_macro_f1=M.macro_f1(ytr, ptr.argmax(1)), train_ce=M.cross_entropy(ytr, ptr))
        res.append(r)
        oof_y.append(y[f["val"]])
        oof_p.append(pv)
    score = float(np.mean([r["val_macro_f1"] for r in res]))
    return score, dict(folds=res, worst=float(min(r["val_macro_f1"] for r in res))), np.concatenate(oof_y), np.concatenate(oof_p)


SPACE_B = [("k", "cat", [3, 5]), ("m", "cat", [3, 5, 7]), ("n_estimators", "int", [50, 300]),
           ("max_depth", "int", [5, 50]), ("max_features", "float", [0.02, 0.3]),
           ("min_samples_leaf", "int", [1, 50])]
SPACE_PROP = SPACE_B + [("band", "cat", ["full", "bp"]), ("tol", "cat", [0.15, 0.30, 0.50])]


def stage_tune():
    F, meta, y = load()
    S.check_all(meta)                                              # Gate 1
    folds = S.cv_folds(meta)
    dev = set(S.rows(meta, C.DEV_BEARINGS, C.DEV_REGIMES))
    assert all(set(f["train"]) <= dev and set(f["val"]) <= dev for f in folds), "tuning touches non-dev rows"
    for f in folds:
        log(f"fold val={f['val_regime']}: train {len(f['train'])} rows, val {len(f['val'])} rows, "
            f"val bearings {f['val_bearings']}")
    tuning = {}

    def run_grid(method, grid):
        trials = []
        for p in grid:
            s, ex, oy, op = cv_evaluate(method, p, F, y, folds)
            trials.append(dict(params=p, score=s, **ex))
            log(f"{method} {p} CV Macro-F1 {s:.4f}  folds {[round(r['val_macro_f1'], 3) for r in ex['folds']]}")
        return trials

    def run_bo(method, space):
        def obj(p):
            s, ex, _, _ = cv_evaluate(method, p, F, y, folds)
            return s, ex
        return bayes_opt.optimise(obj, space, n_trials=30, n_init=8, seed=0, log=log)

    t0 = time.time()
    tuning["REF"] = run_grid("REF", [dict(C=c) for c in (0.01, 0.1, 1.0, 10.0)])
    log(f"REF done {time.time() - t0:.0f}s")
    tuning["A"] = run_grid("A", [dict(threshold=t) for t in (0.3, 0.5, 0.7)])
    log(f"A done {time.time() - t0:.0f}s")
    log("Bayesian optimisation, Solution B (30 trials)")
    tuning["B"] = run_bo("B", SPACE_B)
    log(f"B done {time.time() - t0:.0f}s")
    log("Bayesian optimisation, proposed PROP (30 trials, same budget)")
    tuning["PROP"] = run_bo("PROP", SPACE_PROP)
    log(f"PROP done {time.time() - t0:.0f}s")
    best = {m: max(t, key=lambda r: r["score"])["params"] for m, t in tuning.items()}
    # ablations reuse the locked PROP hyper-parameters (no extra tuning); B* = Solution B with PROP's settings
    for m in ("B*", "B+ORD", "B+RMS", "PROP-N"):
        best[m] = dict(best["PROP"])
    # out-of-fold predictions of every locked configuration -> temperature for calibration + CV summary
    cv_summary, temps = {}, {}
    for m, p in best.items():
        s, ex, oy, op = cv_evaluate(m, p, F, y, folds)
        cv_summary[m] = dict(score=s, **ex)
        temps[m] = M.fit_temperature(oy, op)
        log(f"locked {m}: {p}  CV Macro-F1 {s:.4f} worst {ex['worst']:.4f}  T={temps[m]:.3f}")
    jdump(dict(trials=tuning, best=best, cv=cv_summary, temperature=temps), "tuning.json")


# ------------------------------------------------------------------ final evaluation (test set used once)
METHODS = ["REF", "A", "B", "B*", "B+ORD", "B+RMS", "PROP", "PROP-N"]


def run_locked(F, y, tr, ev_sets, tag):
    tun = jload("tuning.json")
    preds = {}
    for m in METHODS:
        for seed in C.SEEDS:
            t = time.time()
            outs, _ = fit_predict(m, tun["best"][m], F, y, tr, list(ev_sets.values()), seed)
            for name, pr in zip(ev_sets, outs):
                preds[f"{m}|{seed}|{name}"] = pr.astype(np.float32)
            main = list(ev_sets)[0]
            log(f"{tag} {m} seed {seed}: {main} Macro-F1 "
                f"{M.macro_f1(y[ev_sets[main]], outs[0].argmax(1)):.4f} ({time.time() - t:.0f}s)")
    return preds


def stage_final():
    F, meta, y = load()
    S.check_all(meta)
    P = S.primary(meta)
    log(f"FINAL: train {len(P['train'])}, test {len(P['test'])}, within {len(P['within'])}, KB {len(P['compound'])}")
    preds = run_locked(F, y, P["train"], dict(test=P["test"], within=P["within"], compound=P["compound"]), "final")
    np.savez(os.path.join(OUT, "pred_primary.npz"), **preds, **{f"idx_{k}": v for k, v in P.items()})


def stage_secondary():
    F, meta, y = load()
    Sd = S.secondary(meta)
    S.assert_disjoint(meta, Sd["train"], Sd["test"])
    log(f"SECONDARY: train {len(Sd['train'])}, test {len(Sd['test'])}")
    preds = run_locked(F, y, Sd["train"], dict(test=Sd["test"]), "secondary")
    np.savez(os.path.join(OUT, "pred_secondary.npz"), **preds, idx_test=Sd["test"])


def stage_extra():
    tun = jload("tuning.json")
    out = {}
    # (1) window-length ablation: 16384-sample windows, same locked parameters
    F, meta, y = load(C.WIN_LONG)
    P = S.primary(meta)
    S.assert_disjoint(meta, P["train"], P["test"])
    for m in ("B", "PROP"):
        vals = []
        for seed in C.SEEDS:
            (pt,), _ = fit_predict(m, tun["best"][m], F, y, P["train"], [P["test"]], seed)
            vals.append(M.all_metrics(y[P["test"]], pt))
        out[f"L16384_{m}"] = vals
        log(f"L=16384 {m}: Macro-F1 {[round(v['macro_f1'], 4) for v in vals]}")
    # (2) leakage demonstration: random window-level 80/20 split (overlapping windows, all bearings/regimes)
    F, meta, y = load()
    allrows = S.rows(meta, C.SINGLE, C.REGIMES)
    rng = np.random.default_rng(42)
    perm = rng.permutation(allrows)
    cut = int(0.8 * len(perm))
    tr, te = perm[:cut], perm[cut:]
    for m in ("REF", "B", "PROP"):
        (pt,), _ = fit_predict(m, tun["best"][m], F, y, tr, [te], 42)
        out[f"random_split_{m}"] = M.all_metrics(y[te], pt)
        log(f"random window split {m}: Macro-F1 {out[f'random_split_{m}']['macro_f1']:.4f}")
    # (3) Gate 4: label-permutation test on the primary split
    P = S.primary(meta)
    yp = y.copy()
    yp[P["train"]] = np.random.default_rng(C.PERMUTATION_SEED).permutation(y[P["train"]])
    for m in ("B", "PROP"):
        (pt,), _ = fit_predict(m, tun["best"][m], F, yp, P["train"], [P["test"]], 42)
        out[f"permutation_{m}"] = M.all_metrics(y[P["test"]], pt)
        log(f"Gate 4 permutation {m}: test Macro-F1 {out[f'permutation_{m}']['macro_f1']:.4f}")
    jdump(out, "extra.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    stage = sys.argv[1]
    log(f"===== stage {stage} {time.strftime('%Y-%m-%d %H:%M:%S')}")
    dict(tune=stage_tune, final=stage_final, secondary=stage_secondary, extra=stage_extra)[stage]()
    log(f"===== stage {stage} finished {time.strftime('%Y-%m-%d %H:%M:%S')}")
