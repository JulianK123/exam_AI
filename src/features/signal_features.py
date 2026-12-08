"""Windowing and feature extraction for all compared solutions.

Families (all computed per window, rows = windows):
  stats    : 8 basic time-domain statistics               -> reference Logistic Regression
  less     : 23 time / frequency / wavelet features       -> Solution A (Lessmeier et al., 2016, Sec. 7.1)
  wpt{k}   : WPT(db4, level k) + FFT, m dominant peaks     -> Solution B (Aburakhia et al., 2022, Alg. 1, Eq. 9)
  ord      : order-domain envelope peaks (proposed improvement, colloquium Algorithm 2)
  rms      : window RMS (used for the per-window energy normalisation and the log-RMS regime context)

Usage:  python -m src.features.signal_features 4096      (or 16384)
"""
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import hilbert, resample

from src import config as C
from src.features.wpt import dwt_energies, wpt_reconstructed_waveforms

M_MAX = 7                      # largest m of Aburakhia et al. (2022) on Paderborn data (m = 3, 5, 7)
WPT_LEVELS = (3, 5)            # k used by Aburakhia et al. (2022) on Paderborn data
ORDER_TOLS = (0.15, 0.30, 0.50)
ENV_BANDS = ("full", "bp")     # envelope of the full-band signal, or after 1-30 kHz band-pass
N_REV = 64                     # samples per shaft revolution after angular resampling (max order 32)
NFFT_ORDER = 4096              # zero-padded length of the order spectrum
HARMONICS = (1, 2, 3)


def windows(x, L):
    """All windows of length L with 50 % overlap (step L/2). Even window indices do not overlap."""
    return sliding_window_view(x, L)[::L // 2]


# ------------------------------------------------------------------ basic statistics
def _moments(X):
    mu = X.mean(axis=1, keepdims=True)
    xc = X - mu
    m2 = np.mean(xc ** 2, axis=1)
    return mu[:, 0], xc, m2


def stats_features(X):
    """RMS, std, peak, peak-to-peak, skewness, kurtosis, crest factor, shape factor."""
    _, xc, m2 = _moments(X)
    rms = np.sqrt(np.mean(X ** 2, axis=1))
    std = np.sqrt(m2)
    peak = np.abs(X).max(axis=1)
    p2p = X.max(axis=1) - X.min(axis=1)
    skew = np.mean(xc ** 3, axis=1) / m2 ** 1.5
    kurt = np.mean(xc ** 4, axis=1) / m2 ** 2
    cf = peak / rms
    shape = rms / np.mean(np.abs(X), axis=1)
    return np.stack([rms, std, peak, p2p, skew, kurt, cf, shape], axis=1)


STATS_NAMES = ["rms", "std", "peak", "p2p", "skewness", "kurtosis", "crest_factor", "shape_factor"]


# ------------------------------------------------------------------ Solution A (23 features)
def lessmeier_features(X, fs=C.FS):
    """11 time-domain + 6 frequency-domain (FFT/PSD) + 6 wavelet energy features."""
    mu, xc, m2 = _moments(X)
    absx = np.abs(X)
    rms = np.sqrt(np.mean(X ** 2, axis=1))
    peak = absx.max(axis=1)
    t = [mu, np.sqrt(m2), rms, peak, X.max(axis=1) - X.min(axis=1),
         np.mean(xc ** 3, axis=1) / m2 ** 1.5, np.mean(xc ** 4, axis=1) / m2 ** 2,
         peak / rms, rms / absx.mean(axis=1), peak / absx.mean(axis=1),
         peak / np.mean(np.sqrt(absx), axis=1) ** 2]
    P = np.abs(np.fft.rfft(xc, axis=1)) ** 2
    f = np.fft.rfftfreq(X.shape[1], 1 / fs)
    P[:, 0] = 0.0
    Ps = P.sum(axis=1)
    p = P / Ps[:, None]
    fc = p @ f
    fstd = np.sqrt(np.maximum(p @ f ** 2 - fc ** 2, 0))
    frms = np.sqrt(p @ f ** 2)
    fpk = f[np.argmax(P, axis=1)]
    went = -np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0), axis=1) / np.log(P.shape[1] - 1)
    hi = P[:, f >= 5000].sum(axis=1) / Ps
    fr = [fc, fstd, frms, fpk, went, hi]
    w = dwt_energies(X, 3)
    return np.column_stack(t + fr + [w])


LESS_NAMES = (["mean", "std", "rms", "peak", "p2p", "skewness", "kurtosis", "crest_factor", "shape_factor",
               "impulse_factor", "margin_factor", "mean_freq", "freq_std", "rms_freq", "peak_freq",
               "spectral_entropy", "power_ratio_above_5kHz"] + ["wE_A1", "wE_D1", "wE_A2", "wE_D2", "wE_A3", "wE_D3"])


# ------------------------------------------------------------------ Solution B (WPT + FFT dominant peaks)
def wptfft_features(X, level, m_max=M_MAX, fs=C.FS):
    """For each of the 2**level reconstructed WPT waveforms: FFT amplitude spectrum, the m_max largest
    amplitudes A_j (descending) and their frequencies F_j; feature = A_j * F_j (Aburakhia et al., 2022, Eq. 9).
    Returns (n, 2**level, m_max); the features for a given m are [..., :m]."""
    W = wpt_reconstructed_waveforms(X, level)              # (nodes, n, L)
    n_s = X.shape[1]
    A = 2.0 * np.abs(np.fft.rfft(W, axis=-1)) / n_s        # single-sided amplitude spectrum
    f = np.fft.rfftfreq(n_s, 1 / fs)
    idx = np.argpartition(-A, m_max, axis=-1)[..., :m_max]
    a = np.take_along_axis(A, idx, axis=-1)
    order = np.argsort(-a, axis=-1)
    a = np.take_along_axis(a, order, axis=-1)
    fr_ = f[np.take_along_axis(idx, order, axis=-1)]
    return np.transpose(a * fr_, (1, 0, 2)).astype(np.float32)


# ------------------------------------------------------------------ proposed improvement (Algorithm 2)
def bandpass_fft(X, lo=1000.0, hi=30000.0, fs=C.FS):
    F = np.fft.rfft(X, axis=1)
    f = np.fft.rfftfreq(X.shape[1], 1 / fs)
    F[:, (f < lo) | (f > hi)] = 0
    return np.fft.irfft(F, n=X.shape[1], axis=1)


def order_envelope_spectrum(X, fr, band="full", fs=C.FS, n_rev=N_REV, nfft=NFFT_ORDER):
    """Hilbert envelope resampled onto a uniform shaft-angle grid (n_rev samples per revolution), then
    Hann-windowed, zero-padded amplitude spectrum over shaft orders. The shaft speed fr (Hz) is the measured
    mean speed of the recording (constant within a 4 s recording, std about 0.1-0.2 rpm; see audit).
    Band-limited FFT resampling is used for the time -> angle mapping so that the envelope is low-pass
    filtered before the sampling rate is reduced (no aliasing)."""
    Xc = X - X.mean(axis=1, keepdims=True)
    if band == "bp":
        Xc = bandpass_fft(Xc, fs=fs)
    e = np.abs(hilbert(Xc, axis=1))
    e = e - e.mean(axis=1, keepdims=True)
    n_a = int(round(X.shape[1] * n_rev * fr / fs))     # samples after resampling = revolutions * n_rev
    ea = resample(e, n_a, axis=1)
    w = np.hanning(n_a)
    E = 2.0 * np.abs(np.fft.rfft(ea * w, n=nfft, axis=1)) / w.sum()
    orders = np.fft.rfftfreq(nfft, d=1.0 / n_rev)
    return E, orders


def order_peak_features(E, orders, tols=ORDER_TOLS):
    """max amplitude within +-tol of h*BPFO and h*BPFI, h = 1, 2, 3 -> (n, len(tols)*6)."""
    out = []
    for tol in tols:
        for h in HARMONICS:
            for o in (C.BPFO_ORDER, C.BPFI_ORDER):
                sel = np.abs(orders - h * o) <= tol
                out.append(E[:, sel].max(axis=1))
    return np.stack(out, axis=1)


def order_features(X, fr):
    return np.concatenate([order_peak_features(*order_envelope_spectrum(X, fr, b)) for b in ENV_BANDS], axis=1)


ORD_NAMES = [f"{b}_tol{t}_{h}x{nm}" for b in ENV_BANDS for t in ORDER_TOLS for h in HARMONICS
             for nm in ("BPFO", "BPFI")]


# ------------------------------------------------------------------ per-file extraction
def file_features(path, L):
    z = np.load(path)
    x = z["vib"].astype(np.float64)
    fr = float(z["speed"]) / 60.0
    X = windows(x, L)
    out = dict(stats=stats_features(X), less=lessmeier_features(X), ord=order_features(X, fr),
               rms=np.sqrt(np.mean(X ** 2, axis=1)))
    for k in WPT_LEVELS:
        parts = [wptfft_features(X[i:i + 32], k) for i in range(0, len(X), 32)]   # batches limit memory
        out[f"wpt{k}"] = np.concatenate(parts)
    return {k: v.astype(np.float32) for k, v in out.items()}, len(X)


def build(L):
    audit = pd.read_csv(os.path.join(C.RESULTS_DIR, "audit", "file_audit.csv"))
    audit = audit[audit.ok].reset_index(drop=True)
    paths = [os.path.join(C.CACHE_DIR, "vib", r.code, r.file.replace(".mat", ".npz")) for r in audit.itertuples()]
    res = Parallel(n_jobs=14, verbose=5)(delayed(file_features)(p, L) for p in paths)
    meta = {k: [] for k in ("code", "regime", "rep", "win")}
    feats = {k: [] for k in res[0][0]}
    for r, (fd, n) in zip(audit.itertuples(), res):
        meta["code"] += [r.code] * n
        meta["regime"] += [r.regime] * n
        meta["rep"] += [r.rep] * n
        meta["win"] += list(range(n))
        for k, v in fd.items():
            feats[k].append(v)
    out = {k: np.concatenate(v) for k, v in feats.items()}
    out.update({k: np.array(v) for k, v in meta.items()})
    dst = os.path.join(C.CACHE_DIR, f"features_L{L}.npz")
    np.savez(dst, **out)
    print("saved", dst, {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build(int(sys.argv[1]) if len(sys.argv) > 1 else C.WIN)
