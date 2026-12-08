"""Gate tests. Run:  python -m unittest discover -s tests -v

Gate 1  split disjointness (bearing, file, regime)            -> test_gate1_*
Gate 2  target mapping against file names and nominal speed   -> test_gate2_*
Gate 3  preprocessing fitted on training rows only, finite    -> test_gate3_*
Gate 5  metric formulas vs hand calculations, signal routines -> test_metric_*, test_wpt_*, test_order_*
(Gate 4, label permutation, is an experiment: src/run_experiments.py extra)
"""
import os
import unittest

import numpy as np

from src import config as C
from src.eval import metrics_and_diagnostics as M
from src.features import signal_features as SF
from src.features.wpt import DB4_HI, DB4_LO, analysis, dwt_energies, synthesis, wpt_reconstructed_waveforms

FEAT = os.path.join(C.CACHE_DIR, f"features_L{C.WIN}.npz")


class MetricHandCalculations(unittest.TestCase):
    """The worked examples of the metric reference section (report Section 3) computed by the code."""

    def cm_example(self):
        # class 0: TP 46, FP 4, FN 4; class 1: (85, 15, 15); class 2: (81, 19, 19)
        cm = np.array([[46, 0, 4], [0, 85, 15], [4, 15, 81]])
        y = np.concatenate([np.full(cm[i].sum(), i) for i in range(3)])
        yhat = np.concatenate([np.repeat(np.arange(3), cm[i]) for i in range(3)])
        return y, yhat

    def test_metric_macro_f1(self):
        y, yhat = self.cm_example()
        self.assertAlmostEqual(M.macro_f1(y, yhat), (0.92 + 0.85 + 0.81) / 3, places=12)

    def test_metric_balanced_accuracy(self):
        y = np.array([0] * 100 + [1] * 100 + [2] * 100)
        yhat = np.array([0] * 95 + [1] * 5 + [1] * 84 + [2] * 16 + [2] * 79 + [1] * 21)
        self.assertAlmostEqual(M.balanced_accuracy(y, yhat), (0.95 + 0.84 + 0.79) / 3, places=12)

    def test_metric_cross_entropy(self):
        p = np.array([[0.8, 0.1, 0.1], [0.25, 0.5, 0.25]])
        self.assertAlmostEqual(M.cross_entropy(np.array([0, 1]), p), -(np.log(0.8) + np.log(0.5)) / 2, places=12)
        self.assertAlmostEqual(M.cross_entropy(np.array([0, 1]), p), 0.4581453659, places=9)

    def test_metric_imbalance_ratio(self):
        self.assertAlmostEqual(M.imbalance_ratio(np.array([0] * 2400 + [1] * 3600 + [2] * 3000)), 1.5)

    def test_metric_mfr_far(self):
        y = np.array([1] * 200 + [0] * 100)
        yhat = np.array([0] * 10 + [1] * 190 + [1] * 5 + [0] * 95)
        self.assertAlmostEqual(M.missed_fault_rate(y, yhat), 0.05)
        self.assertAlmostEqual(M.false_alarm_rate(y, yhat), 0.05)

    def test_metric_ece(self):
        # bin 1: 6 windows, confidence 0.70, 3 correct; bin 2: 4 windows, confidence 0.95, 4 correct
        p = np.array([[0.70, 0.20, 0.10]] * 6 + [[0.95, 0.03, 0.02]] * 4)
        y = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0])
        self.assertAlmostEqual(M.ece(y, p), 0.6 * 0.20 + 0.4 * 0.05, places=12)

    def test_metric_signal_statistics(self):
        x = np.array([[1.0, -2.0, 2.0, -1.0]])
        st = SF.stats_features(x)[0]
        self.assertAlmostEqual(st[0], np.sqrt(10 / 4))               # RMS
        self.assertAlmostEqual(st[5], 8.5 / 6.25)                    # kurtosis
        self.assertAlmostEqual(st[6], 2 / np.sqrt(10 / 4))           # crest factor

    def test_metric_mean_sd(self):
        m, sd = M.mean_sd([0.84, 0.86, 0.88])
        self.assertAlmostEqual(m, 0.86)
        self.assertAlmostEqual(sd, 0.02)

    def test_metric_bootstrap_keeps_classes(self):
        codes = np.repeat(["H1", "H2", "O1", "O2", "I1", "I2"], 10)
        y = np.repeat([0, 0, 1, 1, 2, 2], 10)
        for ix in M.bootstrap_resamples(codes, y, 50, seed=1):
            self.assertEqual(sorted(set(y[ix])), [0, 1, 2])
            self.assertEqual(len(ix), 60)

    def test_metric_temperature(self):
        p = np.array([[0.6, 0.3, 0.1]])
        np.testing.assert_allclose(M.temperature_scale(p, 1.0), p, atol=1e-12)


class SignalRoutines(unittest.TestCase):
    def test_wpt_filters_orthonormal(self):
        self.assertAlmostEqual(DB4_LO.sum(), np.sqrt(2), places=10)
        self.assertAlmostEqual((DB4_LO ** 2).sum(), 1.0, places=10)
        self.assertAlmostEqual(np.dot(DB4_LO, DB4_HI), 0.0, places=12)

    def test_wpt_perfect_reconstruction(self):
        x = np.random.default_rng(0).standard_normal((4, 4096))
        xr = synthesis(analysis(x, DB4_LO), DB4_LO) + synthesis(analysis(x, DB4_HI), DB4_HI)
        self.assertLess(np.abs(xr - x).max(), 1e-9)
        for k in (3, 5):
            W = wpt_reconstructed_waveforms(x, k)
            self.assertEqual(W.shape, (2 ** k, 4, 4096))
            self.assertLess(np.abs(W.sum(axis=0) - x).max(), 1e-9)

    def test_wpt_energy_conservation(self):
        x = np.random.default_rng(1).standard_normal((2, 4096))
        e = dwt_energies(x, 3)
        np.testing.assert_allclose(e[:, 4] + e[:, 5] + e[:, 3] + e[:, 1], np.mean(x ** 2, axis=1), rtol=1e-9)

    def test_wptfft_feature_is_amplitude_times_frequency(self):
        fs, n = C.FS, 4096
        t = np.arange(n) / fs
        f0 = 128 * fs / n                                   # 2000 Hz: on an FFT bin, middle of WPT band 0-4 kHz
        x = (2.0 * np.sin(2 * np.pi * f0 * t))[None]
        feat = SF.wptfft_features(x, 3, m_max=3)[0]           # (8 nodes, 3)
        # db4 is not an ideal band-pass filter, so a small part of the tone leaks into the neighbouring node
        self.assertAlmostEqual(float(feat.max()), 2.0 * f0, delta=0.05 * 2.0 * f0)

    def synthetic_fault(self, fr, order, n=4096 * 4):
        """Impulses at order*fr exciting an 8 kHz resonance (amplitude-modulated carrier) + noise."""
        fs = C.FS
        t = np.arange(n) / fs
        rate = order * fr
        env = np.zeros(n)
        for t0 in np.arange(0, t[-1], 1 / rate):
            m = t >= t0
            env[m] += np.exp(-(t[m] - t0) * 800)
        x = env * np.sin(2 * np.pi * 8000 * t) + 0.05 * np.random.default_rng(0).standard_normal(n)
        return x[None]

    def test_order_peak_at_bpfo_for_two_speeds(self):
        """Gate 5: after angular resampling the BPFO peak appears at 3.05 orders at 25 Hz and at 15 Hz."""
        for fr in (25.0, 15.0):
            x = self.synthetic_fault(fr, C.BPFO_ORDER)
            for band in ("full", "bp"):
                E, orders = SF.order_envelope_spectrum(x, fr, band)
                sel = (orders > 1.5) & (orders < 8)
                peak = orders[sel][np.argmax(E[0, sel])]
                self.assertLess(abs(peak - C.BPFO_ORDER), 0.1, f"fr={fr}, band={band}, peak={peak}")

    def test_order_peak_at_bpfi(self):
        fr = 25.0
        x = self.synthetic_fault(fr, C.BPFI_ORDER)
        E, orders = SF.order_envelope_spectrum(x, fr, "bp")
        sel = (orders > 1.5) & (orders < 8)
        self.assertLess(abs(orders[sel][np.argmax(E[0, sel])] - C.BPFI_ORDER), 0.1)

    def test_order_features_scale_linearly(self):
        """Envelope order peaks are linear in amplitude, so ord(x / RMS) = ord(x) / RMS (used in assemble)."""
        x = self.synthetic_fault(25.0, C.BPFO_ORDER, n=4096)
        a = SF.order_features(x, 25.0)
        b = SF.order_features(3.7 * x, 25.0)
        np.testing.assert_allclose(b, 3.7 * a, rtol=1e-9)

    def test_characteristic_orders(self):
        self.assertAlmostEqual(C.BPFO_ORDER, 3.054, places=3)
        self.assertAlmostEqual(C.BPFI_ORDER, 4.946, places=3)


@unittest.skipUnless(os.path.exists(FEAT), "feature cache not built")
class DataGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.data import splits as S
        z = np.load(FEAT)
        cls.meta = {k: z[k] for k in ("code", "regime", "rep", "win")}
        cls.S = S
        cls.rms = z["rms"]

    def test_gate1_all_manifests_disjoint(self):
        self.assertTrue(self.S.check_all(self.meta))

    def test_gate1_detects_injected_leak(self):
        p = self.S.primary(self.meta)
        leaky = np.concatenate([p["train"], p["test"][:5]])
        with self.assertRaises(AssertionError):
            self.S.assert_disjoint(self.meta, leaky, p["test"])

    def test_gate1_test_rows_non_overlapping(self):
        p = self.S.primary(self.meta)
        self.assertTrue(np.all(self.meta["win"][p["test"]] % 2 == 0))

    def test_gate2_target_mapping(self):
        """20 random windows: label from the bearing table, code and regime from the original file name and
        the measured mean speed of that file within 2 % of the nominal speed of the regime."""
        import pandas as pd
        from src.data.audit_and_load import parse_name
        audit = pd.read_csv(os.path.join(C.RESULTS_DIR, "audit", "file_audit.csv")).set_index("file")
        y = self.S.labels(self.meta)
        rng = np.random.default_rng(7)
        for i in rng.choice(len(y), 20, replace=False):
            fname = f"{self.meta['regime'][i]}_{self.meta['code'][i]}_{self.meta['rep'][i]}.mat"
            reg, code, rep = parse_name(fname)
            self.assertTrue(os.path.exists(os.path.join(C.EXTRACT_DIR, code, fname)))
            expected = 0 if code.startswith("K0") else (1 if code.startswith("KA") else 2)
            if code in C.COMPOUND:
                expected = C.BEARINGS[code][0]
            self.assertEqual(y[i], expected)
            nominal = C.REGIMES[reg][0]
            self.assertLess(abs(audit.loc[fname, "speed_mean"] - nominal), 0.02 * nominal)

    def test_gate3_context_fitted_on_train_only(self):
        from src.models.baselines_and_candidate import RegimeContext
        p = self.S.primary(self.meta)
        ctx = RegimeContext().fit(self.rms[p["train"]])
        self.assertAlmostEqual(ctx.mu, float(np.log(self.rms[p["train"]]).mean()), places=5)
        self.assertNotAlmostEqual(ctx.mu, float(np.log(self.rms[p["test"]]).mean()), places=3)
        self.assertTrue(np.isfinite(ctx.transform(self.rms[p["test"]])).all())


if __name__ == "__main__":
    unittest.main()
