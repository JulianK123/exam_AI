"""Turns saved predictions into the summary tables, the H1 decision and the figures of the report.
Usage:  python -m src.eval.analyse      (writes results/analysis/summary.json and results/analysis/*.png)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src.data import splits as S
from src.eval import metrics_and_diagnostics as M
from src.features import signal_features as SF

EXP = os.path.join(C.RESULTS_DIR, "experiments")
OUT = os.path.join(C.RESULTS_DIR, "analysis")
os.makedirs(OUT, exist_ok=True)
METHODS = ["REF", "A", "B", "B*", "B+ORD", "B+RMS", "PROP", "PROP-N"]
MAIN = ["REF", "A", "B", "PROP"]
LABEL = {"REF": "REF (LogReg)", "A": "A (Lessmeier)", "B": "B (Aburakhia)", "B*": "B*",
         "B+ORD": "B+ORD", "B+RMS": "B+RMS", "PROP": "PROP (improved B)", "PROP-N": "PROP-N"}
COL = {"REF": "#9aa5b1", "A": "#e07b39", "B": "#2a6fbb", "PROP": "#2e9e5b", "B*": "#6b8fc7",
       "B+ORD": "#7fb3d5", "B+RMS": "#a9cce3", "PROP-N": "#82c99c"}


def jload(p):
    with open(p) as fh:
        return json.load(fh)


def per_seed(preds, y, idx, method, name, T=None):
    rows = []
    for seed in C.SEEDS:
        p = preds[f"{method}|{seed}|{name}"].astype(float)
        m = M.all_metrics(y[idx], p)
        if T is not None:
            m["ece_cal"] = M.ece(y[idx], M.temperature_scale(p, T))
            m["cross_entropy_cal"] = M.cross_entropy(y[idx], M.temperature_scale(p, T))
        rows.append(m)
    return rows


def summarise(rows):
    keys = ["macro_f1", "balanced_accuracy", "accuracy", "mfr", "far", "ece", "cross_entropy", "ece_cal",
            "cross_entropy_cal"]
    out = {}
    for k in keys:
        if k in rows[0]:
            out[k] = M.mean_sd([r[k] for r in rows])
    out["recall_mean"] = np.mean([r["recall"] for r in rows], axis=0).tolist()
    out["precision_mean"] = np.mean([r["precision"] for r in rows], axis=0).tolist()
    out["cm_sum"] = np.sum([r["cm"] for r in rows], axis=0).tolist()
    out["per_seed_macro_f1"] = [r["macro_f1"] for r in rows]
    return out


def main():
    z = np.load(os.path.join(C.CACHE_DIR, f"features_L{C.WIN}.npz"))
    meta = {k: z[k] for k in ("code", "regime", "rep", "win")}
    y = S.labels(meta)
    tun = jload(os.path.join(EXP, "tuning.json"))
    T = tun["temperature"]
    pp = np.load(os.path.join(EXP, "pred_primary.npz"))
    ps = np.load(os.path.join(EXP, "pred_secondary.npz"))
    ex = jload(os.path.join(EXP, "extra.json"))
    P = {k: pp[f"idx_{k}"] for k in ("train", "test", "within", "compound")}
    stest = ps["idx_test"]
    res = dict(sets={}, methods={})

    # ---------------- data set description
    audit = pd.read_csv(os.path.join(C.RESULTS_DIR, "audit", "file_audit.csv"))
    res["audit"] = dict(files=int(len(audit)), usable=int(audit.ok.sum()),
                        excluded=audit.loc[~audit.ok, ["file", "error"]].to_dict("records"),
                        per_regime=audit[audit.ok].groupby("regime")[["speed_mean", "torque_mean", "force_mean",
                                                                     "vib_rms", "vib_kurt"]].mean().round(3)
                        .to_dict("index"))
    for name, idx in [("train", P["train"]), ("test", P["test"]), ("within", P["within"]),
                      ("compound", P["compound"]), ("secondary_test", stest)]:
        cnt = np.bincount(y[idx], minlength=3)
        res["sets"][name] = dict(n=int(len(idx)), counts=cnt.tolist(), bearings=sorted(set(meta["code"][idx])),
                                 regimes=sorted(set(meta["regime"][idx])),
                                 ir=float(cnt.max() / cnt.min()) if cnt.min() > 0 else None)
    # per-regime imbalance of the training data
    res["sets"]["train_ir_per_regime"] = {r: M.imbalance_ratio(y[P["train"]][meta["regime"][P["train"]] == r])
                                          for r in C.DEV_REGIMES}

    # ---------------- per-method metrics
    yhat_by = {}
    for m in METHODS:
        d = {}
        for name, idx in [("test", P["test"]), ("within", P["within"])]:
            rows = per_seed(pp, y, idx, m, name, T[m])
            d[name] = summarise(rows)
        d["secondary"] = summarise(per_seed(ps, y, stest, m, "test", T[m]))
        d["cv"] = tun["cv"][m]
        d["params"] = tun["best"][m]
        d["temperature"] = T[m]
        # per test bearing accuracy (mean over seeds)
        pb = {}
        for b in C.TEST_BEARINGS:
            ix = meta["code"][P["test"]] == b
            pb[b] = float(np.mean([np.mean(pp[f"{m}|{s}|test"].argmax(1)[ix] == y[P["test"]][ix]) for s in C.SEEDS]))
        d["per_bearing_test"] = pb
        pbs = {}
        for b in C.SEC_TEST_BEARINGS:
            ix = meta["code"][stest] == b
            pbs[b] = float(np.mean([np.mean(ps[f"{m}|{s}|test"].argmax(1)[ix] == y[stest][ix]) for s in C.SEEDS]))
        d["per_bearing_secondary"] = pbs
        kb = {}
        for b in C.COMPOUND:
            ix = meta["code"][P["compound"]] == b
            preds = np.concatenate([pp[f"{m}|{s}|compound"].argmax(1)[ix] for s in C.SEEDS])
            kb[b] = dict(dominant_label_recall=float(np.mean(preds == C.BEARINGS[b][0])),
                         predicted_healthy=float(np.mean(preds == 0)),
                         share=[float(np.mean(preds == c)) for c in range(3)])
        d["compound"] = kb
        d["worst_case_macro_f1"] = float(min([f["val_macro_f1"] for f in tun["cv"][m]["folds"]]
                                             + [d["test"]["macro_f1"][0], d["secondary"]["macro_f1"][0]]))
        res["methods"][m] = d
        yhat_by[m] = dict(test=[pp[f"{m}|{s}|test"].argmax(1) for s in C.SEEDS],
                          within=[pp[f"{m}|{s}|within"].argmax(1) for s in C.SEEDS],
                          secondary=[ps[f"{m}|{s}|test"].argmax(1) for s in C.SEEDS])

    # ---------------- stratified cluster bootstrap over bearings (identical resamples for all methods)
    boot = {}
    for setname, idx in (("test", P["test"]), ("secondary", stest), ("within", P["within"])):
        rs = M.bootstrap_resamples(meta["code"][idx], y[idx], C.BOOTSTRAP_B, seed=2026)
        yy = y[idx]
        b = {}
        for m in METHODS:
            lo, hi, _ = M.bootstrap_ci(yy, yhat_by[m][setname], rs)
            b[m] = [lo, hi]
        for a, c in (("PROP", "B"), ("PROP", "B*"), ("PROP", "REF"), ("PROP", "A"), ("B", "REF"), ("B", "A"),
                     ("PROP-N", "B"), ("B+ORD", "B*"), ("B+RMS", "B*")):
            lo, hi, vals = M.bootstrap_ci(yy, yhat_by[a][setname], rs, paired_with=yhat_by[c][setname])
            b[f"{a}-{c}"] = [lo, hi, float(np.mean(vals > 0))]
        boot[setname] = b
    res["bootstrap"] = boot

    # ---------------- H1 decision (criteria fixed in the colloquium plan)
    mp, mb = res["methods"]["PROP"], res["methods"]["B"]
    d_f1 = mp["test"]["macro_f1"][0] - mb["test"]["macro_f1"][0]
    d_ba = mp["test"]["balanced_accuracy"][0] - mb["test"]["balanced_accuracy"][0]
    d_within = mp["within"]["macro_f1"][0] - mb["within"]["macro_f1"][0]
    ci = boot["test"]["PROP-B"]
    a_ok = d_f1 >= 0.05 and d_ba > 0
    b_ok = ci[0] > 0
    c_ok = d_within >= -0.01
    res["H1"] = dict(delta_macro_f1=d_f1, delta_ba=d_ba, delta_within=d_within, ci_delta=ci[:2],
                     a_gain_ge_005_and_ba=a_ok, b_ci_excludes_zero=b_ok, c_within_drop_le_001=c_ok,
                     accepted=bool(a_ok and b_ok and c_ok),
                     partial=bool((0 < d_f1 < 0.05)),
                     beats_ref=mp["test"]["macro_f1"][0] > res["methods"]["REF"]["test"]["macro_f1"][0])
    res["extra"] = ex

    # ---------------- confident errors of PROP (seed 42) on the test set
    pr = pp["PROP|42|test"].astype(float)
    yt = y[P["test"]]
    wrong = np.flatnonzero(pr.argmax(1) != yt)
    order = wrong[np.argsort(-pr[wrong].max(1))][:10]
    res["top_errors_PROP"] = [dict(code=str(meta["code"][P["test"]][i]), rep=int(meta["rep"][P["test"]][i]),
                                   win=int(meta["win"][P["test"]][i]), true=int(yt[i]), pred=int(pr[i].argmax()),
                                   conf=float(pr[i].max())) for i in order]
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    figures(res, tun, meta, y, P, pp, z)
    print(json.dumps(res["H1"], indent=1))


# ====================================================================== figures
def figures(res, tun, meta, y, P, pp, z):
    plt.rcParams.update({"font.size": 9})
    # 1. audit: window RMS and kurtosis per regime and class (non-overlapping windows, all single-fault bearings)
    idx = S.rows(meta, C.SINGLE, C.REGIMES, nonoverlap=True)
    st = z["stats"][idx]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    regs = ["N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
    for ax, (col, name, logy) in zip(axes, [(0, "RMS, m/s²", True), (5, "Kurtosis", True)]):
        data, pos, colors = [], [], []
        for i, r in enumerate(regs):
            for c in range(3):
                m = (meta["regime"][idx] == r) & (y[idx] == c)
                data.append(st[m, col])
                pos.append(i * 4 + c)
                colors.append(["#2e9e5b", "#2a6fbb", "#e07b39"][c])
        bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False)
        for patch, cc in zip(bp["boxes"], colors):
            patch.set_facecolor(cc)
            patch.set_alpha(0.7)
        ax.set_xticks([i * 4 + 1 for i in range(4)], regs)
        if logy:
            ax.set_yscale("log")
        ax.set_ylabel(name)
        ax.grid(axis="y", alpha=.3)
    axes[0].legend([plt.Rectangle((0, 0), 1, 1, fc=c, alpha=.7) for c in ["#2e9e5b", "#2a6fbb", "#e07b39"]],
                   C.CLASS_NAMES, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_audit_boxplots.png"), dpi=150)
    plt.close(fig)

    # 2. order alignment on real data: KA04 (real outer-ring pitting), first recording, 1500 vs 900 rpm
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for reg, cc in (("N15_M07_F10", "#2a6fbb"), ("N09_M07_F10", "#e07b39")):
        d = np.load(os.path.join(C.CACHE_DIR, "vib", "KA04", f"{reg}_KA04_1.npz"))
        x = d["vib"].astype(float)[: 16384 * 15][None]
        fr = float(d["speed"]) / 60
        xc = SF.bandpass_fft(x - x.mean())
        from scipy.signal import hilbert
        e = np.abs(hilbert(xc, axis=1))
        e -= e.mean()
        w = np.hanning(e.shape[1])
        Eh = 2 * np.abs(np.fft.rfft(e * w, axis=1))[0] / w.sum()
        fh = np.fft.rfftfreq(e.shape[1], 1 / C.FS)
        sel = fh < 400
        axes[0].plot(fh[sel], Eh[sel], color=cc, lw=0.8, label=f"{reg} ({fr * 60:.0f} rpm)")
        E, orders = SF.order_envelope_spectrum(x, fr, "bp", nfft=1 << 16)
        sel = orders < 16
        axes[1].plot(orders[sel], E[0, sel], color=cc, lw=0.8, label=reg)
    for h in (1, 2, 3):
        axes[1].axvline(h * C.BPFO_ORDER, color="k", ls=":", lw=0.8)
    axes[0].set_xlabel("Envelope frequency, Hz")
    axes[1].set_xlabel("Shaft order (dotted lines: 1, 2, 3 × BPFO = 3.05 orders)")
    for ax in axes:
        ax.set_ylabel("Envelope amplitude")
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_order_alignment.png"), dpi=150)
    plt.close(fig)

    # 3. Bayesian optimisation traces
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for m, cc in (("B", COL["B"]), ("PROP", COL["PROP"])):
        sc = [t["score"] for t in tun["trials"][m]]
        ax.plot(range(1, len(sc) + 1), sc, "o", color=cc, ms=4, alpha=.6, label=f"{m}: trial CV Macro-F1")
        ax.plot(range(1, len(sc) + 1), np.maximum.accumulate(sc), "-", color=cc, label=f"{m}: best so far")
    ax.axvline(8.5, color="grey", ls=":", lw=0.8)
    ax.text(8.7, ax.get_ylim()[0] + 0.01, "GP-guided trials →", fontsize=8, color="grey")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Mean CV Macro-F1 (3 folds)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_bo_traces.png"), dpi=150)
    plt.close(fig)

    # 4. main comparison
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (setname, key, title) in zip(axes, [("test", "test", "Primary test: N09_M07_F10, 6 unseen bearings"),
                                                 ("secondary", "secondary", "Secondary test: N15_M01_F10"),
                                                 ("within", "within", "Same 6 bearings, training regimes")]):
        x = np.arange(len(METHODS))
        mu = [res["methods"][m][key]["macro_f1"][0] for m in METHODS]
        sd = [res["methods"][m][key]["macro_f1"][1] for m in METHODS]
        ci = np.array([res["bootstrap"][setname][m] for m in METHODS])
        ax.bar(x, mu, color=[COL[m] for m in METHODS], yerr=sd, capsize=3)
        ax.errorbar(x + 0.25, mu, yerr=[np.array(mu) - ci[:, 0], ci[:, 1] - np.array(mu)], fmt="none",
                    ecolor="k", elinewidth=0.8, capsize=2)
        for xi, v in zip(x, mu):
            ax.text(xi, 0.02, f"{v:.3f}", ha="center", fontsize=7, rotation=90, color="white")
        ax.set_xticks(x, METHODS, rotation=45, ha="right")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("Macro-F1 (bar: mean ± SD over 5 seeds; black: 95 % bearing bootstrap)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_main_comparison.png"), dpi=150)
    plt.close(fig)

    # 5. confusion matrices (summed over seeds, row-normalised)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, m in zip(axes, MAIN):
        cm = np.array(res["methods"][m]["test"]["cm_sum"], float)
        cmn = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(3), ["H", "OR", "IR"])
        ax.set_yticks(range(3), ["H", "OR", "IR"])
        ax.set_xlabel("Predicted")
        ax.set_title(LABEL[m], fontsize=9)
    axes[0].set_ylabel("True")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_confusion.png"), dpi=150)
    plt.close(fig)

    # 6. per-bearing accuracy on the primary test set
    fig, ax = plt.subplots(figsize=(11, 3.6))
    w = 0.2
    x = np.arange(len(C.TEST_BEARINGS))
    for i, m in enumerate(MAIN):
        v = [res["methods"][m]["per_bearing_test"][b] for b in C.TEST_BEARINGS]
        ax.bar(x + (i - 1.5) * w, v, w, color=COL[m], label=LABEL[m])
    ax.set_xticks(x, [f"{b}\n({C.BEARINGS[b][1]})" for b in C.TEST_BEARINGS])
    ax.set_ylabel("Window accuracy (= recall of the bearing's class)")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=.3)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_per_bearing.png"), dpi=150)
    plt.close(fig)

    # 7. leakage: random window split vs bearing-and-regime-disjoint test
    ex = res["extra"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ms = ["REF", "B", "PROP"]
    x = np.arange(len(ms))
    ax.bar(x - 0.2, [ex[f"random_split_{m}"]["macro_f1"] for m in ms], 0.4, color="#c0392b",
           label="random 80/20 window split")
    ax.bar(x + 0.2, [res["methods"][m]["test"]["macro_f1"][0] for m in ms], 0.4, color="#2a6fbb",
           label="disjoint bearings + unseen regime")
    for xi, m in zip(x, ms):
        ax.text(xi - 0.2, ex[f"random_split_{m}"]["macro_f1"] + 0.01, f"{ex[f'random_split_{m}']['macro_f1']:.3f}",
                ha="center", fontsize=8)
        ax.text(xi + 0.2, res["methods"][m]["test"]["macro_f1"][0] + 0.01,
                f"{res['methods'][m]['test']['macro_f1'][0]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, ms)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Macro-F1")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_leakage.png"), dpi=150)
    plt.close(fig)

    # 8. two most confident PROP errors: order envelope spectrum of the window
    errs = res["top_errors_PROP"][:2]
    if errs:
        fig, axes = plt.subplots(1, len(errs), figsize=(13, 3.4))
        axes = np.atleast_1d(axes)
        for ax, e in zip(axes, errs):
            d = np.load(os.path.join(C.CACHE_DIR, "vib", e["code"], f"{C.TEST_REGIME}_{e['code']}_{e['rep']}.npz"))
            s0 = e["win"] * C.WIN // 2
            x = d["vib"].astype(float)[s0:s0 + C.WIN][None]
            E, orders = SF.order_envelope_spectrum(x, float(d["speed"]) / 60, "bp")
            sel = orders < 16
            ax.plot(orders[sel], E[0, sel], color="k", lw=0.8)
            for h in (1, 2, 3):
                ax.axvline(h * C.BPFO_ORDER, color="#2a6fbb", ls=":", lw=0.8)
                ax.axvline(h * C.BPFI_ORDER, color="#e07b39", ls=":", lw=0.8)
            ax.set_title(f"{e['code']} file {e['rep']} window {e['win']}: true {C.CLASS_NAMES[e['true']]}, "
                         f"predicted {C.CLASS_NAMES[e['pred']]} (p = {e['conf']:.2f})", fontsize=8)
            ax.set_xlabel("Shaft order (blue: k×BPFO, orange: k×BPFI)")
            ax.set_ylabel("Envelope amplitude")
            ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_errors.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
