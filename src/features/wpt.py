"""Periodised orthogonal wavelet (packet) transform with the Daubechies-4 (db4, 8 taps) filters.

Implemented with NumPy only (no PyWavelets) and vectorised over a batch of windows (rows).
Analysis:  a[k] = sum_j h[j] x[(2k + j) mod N],  d[k] = sum_j g[j] x[(2k + j) mod N]
Synthesis (adjoint, exact for an orthonormal filter bank):  x[n] = sum_k a[k] h[(n - 2k) mod N] + d[k] g[(n - 2k) mod N]
Correctness is checked in tests/test_pipeline_gates.py (perfect reconstruction, energy preservation).
"""
import numpy as np

# db4 decomposition low-pass filter (same values as PyWavelets 'db4' dec_lo)
DB4_LO = np.array([-0.010597401784997278, 0.032883011666982945, 0.030841381835986965, -0.18703481171888114,
                   -0.02798376941698385, 0.6308807679295904, 0.7148465705525415, 0.23037781330885523])
DB4_HI = np.array([(-1) ** j * DB4_LO[len(DB4_LO) - 1 - j] for j in range(len(DB4_LO))])

_cache = {}


def _filt_fft(h, n):
    key = (id(h), n)
    if key not in _cache:
        hp = np.zeros(n)
        hp[:len(h)] = h
        _cache[key] = np.fft.rfft(hp)
    return _cache[key]


def analysis(x, h):
    """One periodised analysis step along the last axis (length must be even and >= len(h))."""
    n = x.shape[-1]
    y = np.fft.irfft(np.fft.rfft(x, axis=-1) * np.conj(_filt_fft(h, n)), n=n, axis=-1)  # circular cross-corr.
    return y[..., ::2]


def synthesis(c, h):
    """Adjoint of analysis(): upsample by 2 and circularly convolve with h."""
    n = 2 * c.shape[-1]
    u = np.zeros(c.shape[:-1] + (n,))
    u[..., ::2] = c
    return np.fft.irfft(np.fft.rfft(u, axis=-1) * _filt_fft(h, n), n=n, axis=-1)


def dwt_energies(x, levels=3):
    """Energy of the approximation and detail coefficients of levels 1..levels (plain DWT, not packet),
    divided by the window length N, so that A_j + D_j = A_(j-1) and A_0 = mean(x**2).
    Returns array (batch, 2*levels): [A1, D1, A2, D2, A3, D3]."""
    out, a, n = [], x, x.shape[-1]
    for _ in range(levels):
        d = analysis(a, DB4_HI)
        a = analysis(a, DB4_LO)
        out += [np.sum(a ** 2, axis=-1) / n, np.sum(d ** 2, axis=-1) / n]
    return np.stack(out, axis=-1)


def wpt_nodes(x, level):
    """Wavelet packet coefficients of all 2**level nodes at `level` (natural/Paley order)."""
    nodes = [x]
    for _ in range(level):
        nxt = []
        for c in nodes:
            nxt += [analysis(c, DB4_LO), analysis(c, DB4_HI)]
        nodes = nxt
    return nodes


def wpt_reconstructed_waveforms(x, level):
    """Time-domain waveform of every terminal node (all other nodes set to zero), each of the input length.
    The 2**level waveforms sum exactly to x. Returns array (2**level, batch, N)."""
    nodes = wpt_nodes(x, level)
    out = []
    for idx, c in enumerate(nodes):
        path = [(idx >> (level - 1 - i)) & 1 for i in range(level)]  # 0 = low-pass branch, 1 = high-pass
        for bit in reversed(path):
            c = synthesis(c, DB4_HI if bit else DB4_LO)
        out.append(c)
    return np.stack(out)
