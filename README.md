# Bearing fault diagnosis under operating variation (Paderborn KAt data)

Final examination project, course *Intelligent Systems*, VILNIUS TECH, Julian Kruk (KTfmu-26).

Repository: https://github.com/JulianK123/exam_AI

Three-class diagnosis (healthy / outer-ring damage / inner-ring damage) from 64 ms vibration windows of the
Paderborn University Bearing Data Center, evaluated on **bearings and an operating regime that are never seen
during training or tuning**. Compared solutions:

| ID | Solution | Source |
|----|----------|--------|
| REF | L2 logistic regression on 8 time-domain statistics | simple reference |
| A | 23 time/frequency/wavelet features, max-separation feature selection, majority-vote ensemble | Lessmeier et al. (2016) |
| B | WPT (db4, level k) + FFT, m dominant peaks (amplitude × frequency), Random Forest tuned by GP Bayesian optimisation | Aburakhia et al. (2022) |
| PROP | B + order-domain envelope peaks of the RMS-normalised window + kurtosis, crest factor, standardised log-RMS | proposed improvement |
| B*, B+ORD, B+RMS, PROP-N | ablations of PROP (same locked hyper-parameters) | this work |

## Data acquisition (not included in the repository)

The data are licensed CC BY-NC 4.0 (Lessmeier et al., 2016) and are about 5.4 GB compressed, so they are not
committed. Download the 32 archives into `data/raw/`:

```
for c in K001 K002 K003 K004 K005 K006 KA01 KA03 KA04 KA05 KA06 KA07 KA08 KA09 KA15 KA16 KA22 KA30 \
         KB23 KB24 KB27 KI01 KI03 KI04 KI05 KI07 KI08 KI14 KI16 KI17 KI18 KI21; do
  curl -o data/raw/$c.rar https://groups.uni-paderborn.de/kat/BearingDataCenter/$c.rar
done
```

Archives used in this work were downloaded on 2026-12-08; their sizes and SHA-256 checksums are in
`results/audit/archives.csv`. Extraction needs 7-Zip (`SEVEN_ZIP` environment variable if not in the default path).

## Reproduce the main comparison

```
pip install -r requirements.txt          # Python 3.13.7 was used
python reproduce_all.py                  # about 3 h on an 8-core laptop CPU
```

`reproduce_all.py` runs, in order: extraction, file audit and cache (`src/data/audit_and_load.py`), feature
extraction for 4096- and 16384-sample windows (`src/features/signal_features.py`), split manifests and Gate 1
checks (`src/data/splits.py`), unit tests (`tests/`), inner-CV tuning, final test, secondary manifest, extra checks
(`src/run_experiments.py`) and the analysis and figures (`src/eval/analyse.py`). Seeds: 42–46 for the final models,
0 for the Bayesian optimiser, 999 for the label-permutation test, 2026 for the bootstrap.

## Layout

```
src/config.py                         fixed settings: bearing table, regimes, split manifests, seeds
src/data/audit_and_load.py            archive checksums, .mat parsing, file audit, exclusions, cache
src/data/splits.py                    regime-and-bearing-disjoint splits, Gate 1 assertions
src/features/wpt.py                   db4 wavelet / wavelet-packet transform (NumPy)
src/features/signal_features.py       feature families of all solutions
src/models/baselines_and_candidate.py REF, Solution A, Solution B and the improved variants
src/models/bayes_opt.py               Gaussian-process Bayesian optimiser (expected improvement)
src/eval/metrics_and_diagnostics.py   metrics, cluster bootstrap, temperature scaling
src/eval/analyse.py                   summary tables, H1 decision, figures
src/run_experiments.py                experiment stages
tests/test_pipeline_gates.py          verification gates (unittest)
manifests/                            exact file lists of every split
results/                              audit, experiment logs, tuning trials, analysis and figures
```
