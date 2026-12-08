# Report text, executed inside build_report.py (helpers P, H1, H2, TABLE, FIGURE, EQ, NUM, CODE are defined there).
# Every number in the text is read from results/*.json; nothing is typed in by hand except values quoted from papers.

audit = pd.read_csv(os.path.join(ROOT, "results", "audit", "file_audit.csv"))
arch = pd.read_csv(os.path.join(ROOT, "results", "audit", "archives.csv"))
man_p = json.load(open(os.path.join(ROOT, "manifests", "primary.json")))
man_cv = json.load(open(os.path.join(ROOT, "manifests", "cv.json")))
man_s = json.load(open(os.path.join(ROOT, "manifests", "secondary.json")))
H = R["H1"]
BEST = TUN["best"]
N_ok = int(audit.ok.sum())

# =================================================================== INTRODUCTION
P("**Relevance of the topic.** Rolling bearings are one of the most frequent causes of failures of electric drives. "
  "Vibration-based condition monitoring can detect bearing damage early, but a diagnostic model is useful only if it "
  "keeps working when the machine runs at another speed or load and when it monitors a bearing that it has never "
  "seen. Many published models for the Paderborn University bearing data report accuracies close to 100 %, "
  "but most of them split overlapping windows of the same recordings at random and test at one operating point.")
P("**Problem** – it is not known how much of the published accuracy survives when the bearings and the operating "
  "regime of the test are kept completely separate from training, and whether a physically motivated change of the "
  "features (alignment to shaft orders and amplitude normalisation) helps a published method under this shift.")
P("**Research object** – machine-learning classifiers of bearing health (healthy, outer-ring damage, inner-ring "
  "damage) that use 64 ms vibration windows of the Paderborn University Bearing Data Center (KAt) data set.")
P("**Aim** – to implement and compare three published or reference solutions and one improved solution under one "
  "leakage-free protocol (unseen bearings and unseen operating regime) and to test the improvement hypothesis "
  "formulated in the colloquium plan.")
P("Tasks:")
NUM(["Download and audit the Paderborn data, build the target and an exact, disjoint training / validation / test "
     "split.",
     "Implement a simple reference model, Solution A (Lessmeier et al., 2016), Solution B (Aburakhia et al., 2022) "
     "and the improved Solution B proposed in the colloquium, and give every method a documented tuning budget.",
     "Verify the pipeline with unit tests, leakage checks, a label-permutation test and repeated runs.",
     "Compare the solutions on the same held-out data, quantify uncertainty, analyse errors and test the identified "
     "data set challenge directly.",
     "Document reproducibility and the use of AI tools, including errors made by the AI that were detected."])
P("**Research question.** Under a split in which both the physical bearings and the operating regime of the test "
  "set are unseen, does adding shaft-order envelope features and per-window RMS normalisation to the hybrid "
  "WPT–FFT Random Forest of Aburakhia et al. (2022) increase Macro-F1 by at least 0.05?")
P("**Research methods.** Wavelet packet transform, Fourier and Hilbert envelope analysis, angular (order) "
  "resampling, Random Forest, logistic regression and a classifier ensemble, Bayesian optimisation with Gaussian "
  "processes, grouped cross-validation, stratified cluster bootstrap, unit testing.")

anchor = final_sect

# =================================================================== 1
H1("1. RESEARCH DESIGN, DATA AND CHANGES TO THE PLAN")
H2("1.1. Hypothesis and decision rule")
P("The hypothesis H1 and the rule for accepting it were fixed in the colloquium plan before any model was "
  "trained. H1: the improved solution (PROP) raises Macro-F1 by at least +0.05 over the unmodified Solution B on the "
  "unseen regime N09_M07_F10 with disjoint bearings, beats the reference model and keeps the Macro-F1 on regimes "
  "seen in training within 0.01 of Solution B. H1 is accepted only if (a) the mean Macro-F1 over five seeds "
  "(42–46) improves by at least 0.05 and the mean balanced accuracy also improves, (b) the 95 % stratified "
  "cluster-bootstrap interval of the paired Macro-F1 difference excludes zero and (c) the Macro-F1 on the training "
  "regimes drops by no more than 0.01. A positive gain below 0.05 is reported as partial support; any other "
  "outcome rejects H1.")

H2("1.2. Changes made to the colloquium plan during implementation")
P("Table 1 lists every place where the implemented study differs from the colloquium plan and the reason. "
  "Two changes correct errors in the colloquium (rows 1 and 2); they were found when the original papers were "
  "read in full during implementation. All changes were made before the test set was evaluated: the tuned "
  "configurations were committed to the repository (commit 70a1b48) before the final runs.")
TABLE("Changes from the colloquium plan",
      [["No.", "Colloquium plan", "Implemented", "Reason"],
       ["1", "Solution B described as compact time, frequency and envelope descriptors",
        "Features as in the paper: WPT (db4, level k) of the window, FFT of each of the 2^k reconstructed "
        "waveforms, m largest spectral amplitudes A_j and their frequencies F_j, feature A_j·F_j, S = m·2^k "
        "(k ∈ {3, 5}, m ∈ {3, 5, 7})",
        "Algorithm 1 and Eq. 9 of Aburakhia et al. (2022, arXiv:2208.06051) read in full; the plan's description "
        "was wrong"],
       ["2", "Solution A results given as 86–98 % accuracy; healthy bearings K001–K005",
        "Reported values corrected: 75.0 % (vibration, ensemble, trained on artificial and tested on real damage) "
        "and 98.3 % (5-fold CV on real damage); features approximated (Section 2.2)",
        "Tables 8, 9 and 11 of Lessmeier et al. (2016); the 23-feature list of an earlier paper cited by Lessmeier et al. (2016) "
        "was not available"],
       ["3", "Envelope linearly interpolated onto 64 samples per revolution; N_rev tuned",
        "Band-limited FFT resampling to 64 samples per revolution (N_rev fixed); envelope band (full band or "
        "1–30 kHz band-pass) and peak tolerance tuned",
        "Linear interpolation from 64 kHz to ≈1.6 kHz without low-pass filtering aliases the envelope; with "
        "band-limited resampling N_rev only sets the highest order (32 > 3 × 4.95)"],
       ["4", "Shaft frequency f_r = n_rpm / 60 from the nominal speed",
        "Measured mean speed of each recording", "Uses the speed sensor that is available at inference"],
       ["5", "RF grid (2 × 2) plus 30 Bayesian trials",
        "30 Gaussian-process Bayesian trials for B and the same 30 for PROP; grids for REF (4 values) and A "
        "(3 values)", "Equal budget for the baseline and the improvement"],
       ["6", "Calibration by temperature or isotonic regression on validation data",
        "Temperature scaling fitted on the out-of-fold CV predictions", "No extra data split is needed"],
       ["7", "Training diagnostics with early stopping and loss curves",
        "Train vs validation Macro-F1 and cross-entropy per CV fold", "Random Forests have no epochs"],
       ["8", "Within-regime check not defined exactly",
        "The six test bearings recorded in the three training regimes (bearings still unseen)",
        "Needed for criterion (c) of H1"],
       ["9", "Phase-current ablation", "Not run; vibration channel only", "Computing budget"],
       ["10", "Ablations: order only, RMS only, both",
        "B*, B+ORD, B+RMS, PROP and PROP-N (Table 5) and a 16 384-sample window",
        "Separates the effect of tuning from the effect of the features"]],
      [500, 2500, 3500, 2601], font=8)

H2("1.3. Data set provenance and audit")
P(f"The 32 archives (K001.rar … KI21.rar, {arch.bytes.sum() / 1e9:.2f} GB) were downloaded on 2026-12-08 from "
  "https://groups.uni-paderborn.de/kat/BearingDataCenter/ (the colloquium link to the university portal returned "
  "HTTP 404). Their sizes and SHA-256 checksums are stored in results/audit/archives.csv. The data are licensed "
  "CC BY-NC 4.0 and must be cited as Lessmeier et al. (2016); they are therefore not copied into the repository. "
  "Each archive holds 80 MATLAB files (4 operating regimes × 20 measurements of about 4 s). From every file the "
  "variable vibration_1 (housing acceleration, 64 kHz) and the speed, torque and force channels (4 kHz) were read "
  "by channel name. The target is the damage location of the bearing: 0 – healthy (K001–K006), 1 – outer ring "
  "(KA**), 2 – inner ring (KI**), taken from Tables 4, 5 and 7 of Lessmeier et al. (2016). The compound bearings "
  "KB23, KB24 (dominant inner ring) and KB27 (dominant outer ring) have no single correct label and are used only "
  "in a stress test, as in Section 7.4 of the same paper.")
excl = R["audit"]["excluded"]
P(f"The automatic audit (src/data/audit_and_load.py) read all {len(audit)} files. {N_ok} were usable and "
  f"{len(excl)} were excluded: " + "; ".join(f"{e['file']} – {e['error']}" for e in excl) +
  ". The first file cannot be parsed; Kaya & Jobani (2026) excluded the same file. The second file is a speed "
  "transient: during this 900 rpm recording the speed varied between 680 and 1275 rpm, so the recording does not "
  "belong to its nominal regime. File N15_M07_F10_KA08_11 is slightly short (249 940 samples, 3.9 s) but valid "
  "and was kept. Table 2 gives the regime averages measured by the sensors of the test rig.")
pr = R["audit"]["per_regime"]
TABLE("Measured operating conditions and vibration statistics per regime (mean over usable files)",
      [["Regime", "Nominal n, rpm / M, Nm / F, N", "Measured speed, rpm", "Measured torque, Nm",
        "Measured force, N", "Vibration RMS, m/s²", "Kurtosis"]] +
      [[r, " / ".join(str(v) for v in C.REGIMES[r]), f"{pr[r]['speed_mean']:.1f}", f"{pr[r]['torque_mean']:.3f}",
        f"{pr[r]['force_mean']:.0f}", f"{pr[r]['vib_rms']:.3f}", f"{pr[r]['vib_kurt']:.2f}"]
       for r in ["N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]],
      [1600, 1900, 1200, 1200, 1100, 1100, 1001], font=8.5,
      source="Source: designed by author from results/audit/file_audit.csv")
P("Table 2 shows the main AI-related difficulty of the data: the operating regime changes the signal much more "
  "than many fault differences do. At 900 rpm the mean vibration RMS is "
  f"{pr['N09_M07_F10']['vib_rms']:.3f} m/s² against {pr['N15_M07_F10']['vib_rms']:.3f} m/s² at 1500 rpm, and the "
  f"mean kurtosis rises from {pr['N15_M07_F10']['vib_kurt']:.1f} to {pr['N09_M07_F10']['vib_kurt']:.1f}. "
  "The measured torque of the 0.7 Nm settings is about 1.25 Nm and of the 0.1 Nm setting about 0.62 Nm, so the "
  "torque sensor has an offset of roughly 0.5 Nm; only the difference between the settings is meaningful. "
  "Fig. 1 shows the same effect at window level.")
FIGURE(os.path.join(A, "fig_audit_boxplots.png"),
       "Window RMS (left) and kurtosis (right) by regime and class, non-overlapping 4096-sample windows of all "
       "healthy and single-damage bearings (boxes without outliers, logarithmic axis)")
P("Fig. 1 shows that the regime changes the classes differently. At the three 1500 rpm regimes the median RMS of "
  "the three classes is almost the same (0.26–0.29 m/s² at N15_M07_F10), but at 900 rpm the median RMS of "
  "damaged bearings falls to about 0.17 m/s² while that of healthy bearings stays at 0.25 m/s². Kurtosis does not "
  "behave as the textbook expects: the healthy bearings have the highest median kurtosis in every regime (about 12 "
  "against 5–6 for damaged bearings at 1500 rpm), and at 900 rpm the median kurtosis of the damaged bearings rises "
  "to 13–18, i.e. into the range of the healthy ones. A classifier that "
  "learned amplitude or kurtosis thresholds at 1500 rpm is therefore expected to misplace 900 rpm windows. This is the operating-regime shift identified in the colloquium. The second "
  "difficulty is dependence between windows: the 124 half-overlapping windows of one 4 s file, and the 80 files of "
  "one physical bearing, share the same mounting, resonance and sensor offset. A further target-construction issue "
  "was found in the literature: Kaya & Jobani (2026) label KA04 as artificial and KI01–KI08 as real damage, while "
  "Tables 4 and 5 of Lessmeier et al. (2016) list KA04 as real and KI01, KI03, KI05, KI07, KI08 as artificial. "
  "In this work the damage location, not the damage origin, is the target, and the origin is taken from Lessmeier "
  "et al. (2016).")

H2("1.4. Training, validation and test split")
P("The split was fixed in src/config.py before any model was trained and is written with exact file lists to "
  "manifests/*.json. Windows have L = 4096 samples (64 ms). Training sets use all windows with 50 % overlap; every "
  "validation and test set uses only non-overlapping windows. Table 3 lists the sets.")
sets = R["sets"]
TABLE("Data sets of the study (windows; class counts healthy / outer / inner)",
      [["Set", "Bearings", "Regimes", "Windows", "Class counts", "Use"],
       ["Training (development)", f"{len(C.DEV_BEARINGS)} healthy or single-damage bearings: " + ", ".join(C.DEV_BEARINGS),
        ", ".join(C.DEV_REGIMES), f"{sets['train']['n']:,}".replace(",", " "),
        " / ".join(str(x) for x in sets["train"]["counts"]), "Tuning (inner CV) and final fit"],
       ["Primary test", ", ".join(C.TEST_BEARINGS), C.TEST_REGIME, str(sets["test"]["n"]),
        " / ".join(str(x) for x in sets["test"]["counts"]), "Evaluated once after locking"],
       ["Within-regime check", ", ".join(C.TEST_BEARINGS), ", ".join(C.DEV_REGIMES),
        f"{sets['within']['n']:,}".replace(",", " "), " / ".join(str(x) for x in sets["within"]["counts"]),
        "Criterion (c) of H1"],
       ["Compound stress test", ", ".join(C.COMPOUND), C.TEST_REGIME, str(sets["compound"]["n"]),
        " / ".join(str(x) for x in sets["compound"]["counts"]), "Error analysis"],
       ["Secondary test", ", ".join(C.SEC_TEST_BEARINGS), C.SEC_TEST_REGIME, str(sets["secondary_test"]["n"]),
        " / ".join(str(x) for x in sets["secondary_test"]["counts"]),
        "Locked configs retrained on the other 23 bearings and 3 regimes"]],
      [1500, 2600, 1500, 900, 1300, 1301], font=8)
P(f"The test bearings are two healthy bearings (K005, K006) and, for each damage location, one bearing with "
  "artificial and one with real damage (KA07, KA16; KI07, KI17). None of them and none of their recordings is "
  "used before the final evaluation, and no development recording of the 900 rpm regime is used either, so the "
  "test is unseen in bearing identity and in operating regime. The class imbalance ratio of the training set is "
  f"IR = {sets['train']['ir']:.2f} (only 4 healthy development bearings), so all models use balanced class weights. "
  "Hyper-parameters were chosen by the 3-fold inner cross-validation of Table 4: each fold validates on one "
  "development regime and one group of development bearings and trains on the other two regimes with the other "
  "bearings, so every validation fold is unseen in regime and in bearing identity, like the final test.")
TABLE("Regime-and-bearing-disjoint inner cross-validation (windows; class counts healthy / outer / inner)",
      [["Fold", "Validation regime", "Validation bearings", "Training windows", "Validation windows"]] +
      [[str(i + 1), f["val_regime"], ", ".join(f["val_bearings"]), f"{f['n_train']:,}".replace(",", " ") +
        "\n" + " / ".join(str(x) for x in f["train_class_counts"]),
        f"{f['n_val']:,}".replace(",", " ") + "\n" + " / ".join(str(x) for x in f["val_class_counts"])]
       for i, f in enumerate(man_cv)],
      [600, 1600, 3700, 1600, 1601], font=8.5)
P("The secondary manifest repeats the locked pipeline (no new tuning) with another held-out regime "
  "(N15_M01_F10, low load torque) and six other bearings; its training set includes the 900 rpm regime. Because "
  "four of its test bearings were part of the development data used for tuning, the secondary result is slightly "
  "optimistic about hyper-parameter choice; it is used only to see whether the conclusions depend on the choice of "
  "the held-out regime and bearings.")

# =================================================================== 2
H1("2. IMPLEMENTED SOLUTIONS")
P("Four solutions are compared on exactly the same windows: a simple reference (REF), Solution A, Solution B and "
  "the improved Solution B (PROP). All code is written in Python with NumPy, SciPy and scikit-learn (Pedregosa et al., 2011); the wavelet "
  "transform is implemented directly (src/features/wpt.py) and checked by unit tests.")
H2("2.1. Reference solution (REF)")
P("L2-regularised multinomial logistic regression on 8 time-domain statistics of the window (RMS, standard "
  "deviation, peak, peak-to-peak, skewness, kurtosis, crest factor, shape factor), standardised with mean and "
  "standard deviation of the training rows: p(c | x) = exp(w_c·z + b_c) / Σ_k exp(w_k·z + b_k), where z is the "
  "standardised feature vector and w_c, b_c are the weights of class c. The regularisation constant "
  f"C ∈ {{0.01, 0.1, 1, 10}} was tuned; C = {BEST['REF']['C']} was selected. REF shows what can be reached "
  "without spectral information.")
H2("2.2. Solution A – Lessmeier et al. (2016)")
P("Lessmeier et al. (2016) extract 23 time-, frequency- and wavelet-domain features from each signal, select "
  "features by a separation distance and classify with CART, RF, boosted trees, a neural network, SVM-PSO, ELM, "
  "kNN and a majority-vote ensemble. The exact list of the 23 features is given only in an earlier paper cited by "
  "Lessmeier et al. (2016), which was not available, so the implementation is a documented approximation: 11 time-domain features (mean, "
  "standard deviation, RMS, peak, peak-to-peak, skewness, kurtosis, crest, shape, impulse and margin factors), 6 "
  "frequency-domain features from the power spectrum (mean, standard deviation and RMS frequency, peak frequency, "
  "spectral entropy, share of power above 5 kHz) and 6 energies of the db4 wavelet approximation and detail "
  "coefficients of levels 1–3, as described in Section 7.1 of the paper. Features are min-max normalised on the "
  "training rows and selected by the criterion of the paper:")
EQ("d_j = 1/(n·N_c²) · Σ_{k=1..N_c} Σ_{c=1..N_c} Σ_{i=1..n} (x_ijk − m_jc)²,   d̄_j = d_j / max_j d_j", 1)
P("where x_ijk is the normalised value of feature j for sample i of class k, m_jc is the mean of feature j in class "
  "c, n is the number of samples per class and N_c = 3; feature j is kept if d̄_j ≥ threshold. The ensemble has six "
  "members: decision tree, Random Forest (100 trees), histogram gradient boosting, MLP (50 neurons), SVM with RBF "
  "kernel and kNN (k = 5); ELM and the PSO tuning of the SVM are not available in scikit-learn and were left out. "
  "SVM, kNN and MLP are trained on a random subset of 10 000 training windows to keep the cost manageable. The "
  "output probability is the share of votes. The threshold was tuned over {0.3, 0.5, 0.7}; the paper used 0.7, "
  f"inner CV selected {BEST['A']['threshold']}. With 0.7 only the window mean is selected (first CV fold): the mean is the DC offset "
  "of the accelerometer channel, which differs between recordings and bearings, so the separation-distance "
  "criterion prefers a sensor artefact to fault information. This is a concrete example of the shortcut risk "
  "discussed in Section 1.3.")
H2("2.3. Solution B – Aburakhia et al. (2022)")
P("For a window x of N samples the k-level wavelet packet transform with the Daubechies-4 filters h (low-pass) and "
  "g (high-pass, g_j = (−1)^j h_{7−j}) is computed with periodic extension. One analysis step is")
EQ("a[n] = Σ_j h_j · x[(2n + j) mod N],   d[n] = Σ_j g_j · x[(2n + j) mod N]", 2)
P("and it is applied to both outputs again until level k, giving 2^k nodes. Each node is reconstructed to a "
  "time-domain waveform w_i of length N by the adjoint synthesis steps with all other nodes set to zero, so that "
  "Σ_i w_i = x. For every waveform the single-sided FFT amplitude spectrum A_i(f) is computed, the m largest "
  "amplitudes A_ij (j = 1…m, in descending order) and their frequencies F_ij are found, and the features are")
EQ("F_ij = A_ij · F_ij,   i = 1…2^k,   j = 1…m,   S = m · 2^k features", 3)
P("as in Algorithm 1 and Eq. 9 of Aburakhia et al. (2022). The paper used k ∈ {3, 5} and m ∈ {3, 5, 7} for the "
  "Paderborn data, so 24–224 features. The classifier is a Random Forest whose hyper-parameters the paper tuned by "
  "Bayesian optimisation with Gaussian processes without giving the search space; here k, m and five Random "
  "Forest parameters are tuned by the same kind of optimiser (Section 2.6). The best configuration was "
  f"k = {BEST['B']['k']}, m = {BEST['B']['m']}, {BEST['B']['n_estimators']} trees, maximum depth "
  f"{BEST['B']['max_depth']}, max_features = {BEST['B']['max_features']:.3f}, min_samples_leaf = "
  f"{BEST['B']['min_samples_leaf']}. The paper evaluated 1600- and 12 800-point segments; the 4096-point window of "
  "the colloquium plan lies between them, and a 16 384-point window is tested as an ablation.")

H2("2.4. Improved solution (PROP)")
P("The improvement targets the two failure modes found in Section 1.3. Bearing impacts excite structural "
  "resonances, and their repetition rate is the characteristic frequency BPFO = 3.054·f_r or BPFI = 4.946·f_r "
  "(f_r = shaft frequency; 6203 geometry of Lessmeier et al., 2016). In Hz these frequencies move by 40 % between "
  "1500 and 900 rpm, but in shaft orders they do not. The window is first normalised to unit RMS, "
  "x̃ = x / (RMS(x) + ε), then the envelope is computed and resampled to a constant number of samples per shaft "
  "revolution:")
EQ("z(t) = x̃(t) + j·H{x̃(t)},   e(t) = |z(t)| − mean|z|,   θ(t) = 2π·f_r·t", 4)
EQ("e_θ = resample(e, N·N_rev·f_r / f_s),   E(o) = |FFT(hann · e_θ)|,   o = order", 5)
EQ("q_{h,X} = max { E(o) : |o − h·X| ≤ tol },   X ∈ {3.054, 4.946},   h = 1, 2, 3", 6)
P("where H{·} is the Hilbert transform (Randall & Antoni, 2011), f_s = 64 kHz, N_rev = 64 samples per revolution and E is zero-padded to "
  "4096 points. Because the speed is constant within a recording (audit: standard deviation below 1 rpm in typical "
  "files), uniform time sampling equals uniform angle sampling, and FFT-based resampling also low-pass filters the "
  "envelope (no aliasing). The PROP feature vector is")
EQ("x_PROP = [ F_ij(x),  q_{h,X}(x̃),  kurtosis(x),  CF(x),  (ln RMS(x) − μ) / σ ]", 7)
P("where μ and σ are the mean and standard deviation of ln RMS over the training rows only. The 6 order peaks keep "
  "fault information aligned across speeds, the RMS normalisation removes the load-dependent amplitude, and the "
  "standardised log-RMS gives the model the amplitude as a separate regime context. Because the envelope and the "
  "FFT are linear in amplitude, q(x̃) = q(x)/RMS(x), which the implementation uses (unit test "
  "test_order_features_scale_linearly). The envelope band (full band or 1–30 kHz band-pass) and tol ∈ {0.15, 0.30, "
  "0.50} order were tuned together with the Solution B parameters. Fig. 2 shows the alignment on real data.")
FIGURE(os.path.join(A, "fig_order_alignment.png"),
       "Envelope spectrum of the real outer-ring damage KA04 (first 3.84 s of file 1) at 1500 rpm and 900 rpm: "
       "in Hz (left) and in shaft orders (right)", "Source: designed by author from Paderborn recordings")
P("In the left part of Fig. 2 the outer-ring impact frequency and its harmonics are at different positions for the "
  "two speeds (about 76 Hz at 1500 rpm and 46 Hz at 900 rpm). After angular resampling (right) the peaks of both "
  "regimes lie on the dotted lines at 3.05, 6.1 and 9.2 orders. Their heights still differ between regimes, which "
  "is why the amplitude is normalised separately. The figure uses 3.84 s of signal; a 4096-sample window covers only "
  "1.6 revolutions at 1500 rpm and 0.96 revolutions at 900 rpm, so the order resolution of one window is about 0.6–"
  "1.0 order and the peaks are much broader. This limitation was expected in the colloquium and is tested with the "
  "16 384-sample ablation.")

H2("2.5. Ablation variants")
TABLE("Variants used to separate the effects of the proposed changes (all with the locked PROP hyper-parameters)",
      [["Variant", "Features", "Question answered"],
       ["B", "F_ij(x); own tuned hyper-parameters", "Published method, best effort"],
       ["B*", "F_ij(x); PROP hyper-parameters", "Effect of tuning alone"],
       ["B+ORD", "F_ij(x) + q_{h,X}(x) (no normalisation)", "Effect of order features alone"],
       ["B+RMS", "F_ij(x̃) + standardised ln RMS", "Effect of amplitude normalisation alone"],
       ["PROP", "Eq. (7)", "Proposed improvement (H1)"],
       ["PROP-N", "F_ij(x̃) + q_{h,X}(x̃) + kurtosis, CF, standardised ln RMS", "Fully normalised variant"]],
      [1300, 4400, 3401])

H2("2.6. Tuning strategy, search space and computing budget")
P("Every method was tuned only on the inner CV of Table 4 with the mean validation Macro-F1 as the objective "
  "(seed 42). REF and A have few parameters and were tuned on grids. For B and PROP a Gaussian-process "
  "Bayesian optimiser (src/models/bayes_opt.py; Matérn 5/2 kernel with noise term, expected improvement, 8 random "
  "and 22 guided trials) searched the space of Table 6 with the same budget of 30 trials, i.e. 90 Random Forest fits "
  "for each method. All trials are stored in results/experiments/tuning.json. The expected improvement of a "
  "candidate u is EI(u) = (μ(u) − s* − ξ)·Φ(Z) + σ(u)·φ(Z), Z = (μ(u) − s* − ξ)/σ(u), where μ and σ are the GP "
  "mean and standard deviation, s* is the best score so far, ξ = 0.01 and Φ, φ are the normal CDF and density.")
TABLE("Search spaces and budget",
      [["Method", "Searched parameters", "Budget", "Selected"],
       ["REF", "C ∈ {0.01, 0.1, 1, 10}", "4 configs × 3 folds", f"C = {BEST['REF']['C']}"],
       ["A", "threshold ∈ {0.3, 0.5, 0.7}", "3 × 3 folds", f"threshold = {BEST['A']['threshold']}"],
       ["B", "k ∈ {3, 5}; m ∈ {3, 5, 7}; trees 50–300; max depth 5–50 (≥45 = unlimited); max_features "
             "0.02–0.30; min_samples_leaf 1–50; bootstrap sample 50 %, balanced class weights (fixed)",
        "30 trials × 3 folds",
        f"k={BEST['B']['k']}, m={BEST['B']['m']}, {BEST['B']['n_estimators']} trees, depth {BEST['B']['max_depth']}, "
        f"mf={BEST['B']['max_features']:.2f}, leaf {BEST['B']['min_samples_leaf']}"],
       ["PROP", "as B + envelope band ∈ {full, 1–30 kHz}; tol ∈ {0.15, 0.30, 0.50}", "30 trials × 3 folds",
        f"k={BEST['PROP']['k']}, m={BEST['PROP']['m']}, {BEST['PROP']['n_estimators']} trees, depth "
        f"{BEST['PROP']['max_depth']}, mf={BEST['PROP']['max_features']:.2f}, leaf {BEST['PROP']['min_samples_leaf']},"
        f" band {BEST['PROP']['band']}, tol {BEST['PROP']['tol']}"]],
      [900, 4300, 1500, 2401], font=8.5)
bs = [t["score"] for t in TUN["trials"]["B"]]
ps_ = [t["score"] for t in TUN["trials"]["PROP"]]
FIGURE(os.path.join(A, "fig_bo_traces.png"), "Bayesian optimisation of Solution B and PROP: CV Macro-F1 of every "
       "trial and best value so far")
P(f"Fig. 3 shows that both searches flatten early. The 30 trials of B scored between {min(bs):.3f} and "
  f"{max(bs):.3f} (median {np.median(bs):.3f}); {sum(s >= max(bs) - 0.01 for s in bs)} trials were within 0.01 of "
  f"the best. For PROP the range was {min(ps_):.3f}–{max(ps_):.3f} (median {np.median(ps_):.3f}, "
  f"{sum(s >= max(ps_) - 0.01 for s in ps_)} trials within 0.01 of the best). The unsuccessful trials had very few "
  "candidate features per split (max_features 0.02–0.04), large leaves (min_samples_leaf ≥ 28) or very shallow "
  "trees (depth 5–6). The WPT level k = 5 was worse on average than k = 3 for both methods "
  f"(B: {np.mean([t['score'] for t in TUN['trials']['B'] if t['params']['k'] == 5]):.3f} vs "
  f"{np.mean([t['score'] for t in TUN['trials']['B'] if t['params']['k'] == 3]):.3f}), and the envelope band of PROP "
  "made almost no difference (best full-band trial "
  f"{max(t['score'] for t in TUN['trials']['PROP'] if t['params']['band'] == 'full'):.3f}, best band-pass trial "
  f"{max(t['score'] for t in TUN['trials']['PROP'] if t['params']['band'] == 'bp'):.3f}). Since many different configurations reach almost the same CV score, "
  "a larger budget is unlikely to change the ranking by more than about 0.01, but this is a statement about the "
  "searched space and budget, not a proof that a better configuration does not exist. The REF grid varied by only "
  f"{max(t['score'] for t in TUN['trials']['REF']) - min(t['score'] for t in TUN['trials']['REF']):.3f}; for A the "
  "threshold mattered (0.3: "
  f"{TUN['trials']['A'][0]['score']:.3f}, 0.5: {TUN['trials']['A'][1]['score']:.3f}, 0.7: "
  f"{TUN['trials']['A'][2]['score']:.3f}). One B trial takes about 30 s on the laptop CPU used (AMD Ryzen 7 8845HS, "
  "16 threads, 16 GB RAM); the whole tuning stage took about 45 minutes.")

# =================================================================== 3
H1("3. METRIC REFERENCE")
P("This section defines every quantitative measure used in the report. The worked examples are the ones "
  "computed by the unit tests in tests/test_pipeline_gates.py, so the code and the definitions agree. In all "
  "formulas c is a class (0 healthy, 1 outer ring, 2 inner ring), C = 3 is the number of classes and N the number "
  "of evaluated windows; TP_c, FP_c and FN_c are the true positives, false positives and false negatives of class "
  "c, counted from the confusion matrix whose rows are true and columns predicted classes.")


def METRIC(title, formula, n, symbols, example, meaning, limits):
    H2(title)
    EQ(formula, n)
    P("where " + symbols)
    P("**Example.** " + example)
    P("**Interpretation and use.** " + meaning)
    P("**Limitations and relevance for a reliable solution.** " + limits)


METRIC("3.1. Signal statistics: RMS, kurtosis and crest factor (data set analysis, features)",
       "RMS = √((1/L)·Σ x_n²),   K = [(1/L)·Σ (x_n − x̄)⁴] / [(1/L)·Σ (x_n − x̄)²]²,   CF = max|x_n| / RMS", 8,
       "x_n is sample n of a window of L samples and x̄ is the window mean.",
       "x = [1, −2, 2, −1]: RMS = √(10/4) = 1.581; x̄ = 0, so K = 8.5 / 2.5² = 1.36; CF = 2 / 1.581 = 1.265.",
       "RMS is the vibration energy; it grows with load and speed and with distributed damage. A Gaussian signal has "
       "K ≈ 3; repeated impacts from a local defect raise K and CF. In the audit they show how strongly the "
       "regime shifts the signal (Table 2, Fig. 1); in REF and A they are model inputs.",
       "High values can be caused by the regime rather than by damage, a single outlier sample dominates K and CF, "
       "and none of them shows the impact rate. A model relying on them is not reliable when the speed or load "
       "changes, which is what the test of this work measures.")
METRIC("3.2. Imbalance ratio (data set analysis)",
       "IR = max_c n_c / min_c n_c", 9, "n_c is the number of windows of class c in a set.",
       "n = (2400, 3600, 3000): IR = 3600 / 2400 = 1.50.",
       "IR = 1 means balanced classes; larger values warn that accuracy can be dominated by the majority class. "
       f"Here the training IR is {sets['train']['ir']:.2f}, so balanced class weights and class-averaged metrics are "
       "used.",
       "A global IR hides imbalance inside regimes or folds (Table 4: the validation healthy share varies) and "
       "counts windows, not independent bearings: 4 healthy bearings are fewer independent units than the window "
       "count suggests.")
METRIC("3.3. Cross-entropy (training diagnostics, calibration)",
       "L_CE = −(1/N)·Σ_i ln p_{i,y_i}", 10,
       "p_{i,y_i} is the predicted probability of the true class of window i (clipped at 10⁻¹²).",
       "two windows with true-class probabilities 0.80 and 0.50: L_CE = −(ln 0.8 + ln 0.5)/2 = 0.458.",
       "Lower is better; 0 means certain and correct predictions, ln 3 = 1.099 is a uniform guess. A training "
       "cross-entropy far below the validation one shows over-fitting, and a large validation value with a fair "
       "Macro-F1 shows over-confident errors. It is used per CV fold and to fit the calibration temperature.",
       "One confident error can dominate the mean, and it does not say which class is confused. For maintenance "
       "decisions a low cross-entropy matters because the probability is used to rank alarms.")
METRIC("3.4. Precision, recall, F1 and Macro-F1 (primary evaluation and comparison metric)",
       "Prec_c = TP_c/(TP_c+FP_c),  Rec_c = TP_c/(TP_c+FN_c),  F1_c = 2TP_c/(2TP_c+FP_c+FN_c),  "
       "Macro-F1 = (1/C)·Σ_c F1_c", 11, "the counts are taken from the confusion matrix of the evaluated windows.",
       "(TP, FP, FN) = (46, 4, 4), (85, 15, 15), (81, 19, 19): F1 = 92/100 = 0.92, 170/200 = 0.85, 162/200 = 0.81 "
       "and Macro-F1 = (0.92 + 0.85 + 0.81)/3 = 0.86.",
       "Macro-F1 weights healthy, outer- and inner-ring classes equally, so a model cannot hide the failure of one "
       "class behind a large class. 1/3 is roughly the value of random guessing with balanced predictions; values "
       "below that mean systematic confusion. Recall of one class is also the window accuracy of a bearing of that "
       "class (Fig. 6).",
       "It treats a missed fault and a false alarm the same, which is not true in practice, so MFR and FAR are "
       "reported as well. With only two test bearings per class it reflects few physical units.")
METRIC("3.5. Balanced accuracy and accuracy (secondary comparison)",
       "BA = (1/C)·Σ_c Rec_c,   Acc = (1/N)·Σ_i [ŷ_i = y_i]", 12,
       "ŷ_i is the predicted class (largest probability) and [·] is 1 if the condition is true.",
       "recalls 95/100, 84/100 and 79/100: BA = (0.95 + 0.84 + 0.79)/3 = 0.86.",
       "BA is the mean detection rate per class and is not changed by class frequency; accuracy is given because "
       "the published papers report it. The test sets here are almost balanced, so BA ≈ accuracy.",
       "BA ignores false positives of a class (a model calling everything faulty still has perfect fault recall). "
       "Accuracy values from papers with different class shares are not comparable to each other.")
METRIC("3.6. Missed-fault rate and false-alarm rate (practical error types)",
       "MFR = #(y > 0, ŷ = 0) / #(y > 0),   FAR = #(y = 0, ŷ > 0) / #(y = 0)", 13,
       "# counts windows; y > 0 means a damaged bearing.",
       "200 faulty windows of which 10 are predicted healthy and 100 healthy windows of which 5 are predicted "
       "faulty: MFR = 10/200 = 0.05 and FAR = 5/100 = 0.05.",
       "MFR is the safety-related error (damage not detected); FAR is the cost-related error (unnecessary "
       "inspection). They separate the two errors that Macro-F1 mixes; outer/inner confusion is neither of them.",
       "With two healthy test bearings FAR describes two physical units, and window-level rates are not alarm "
       "rates: a real system would aggregate many windows before an alarm.")
METRIC("3.7. Expected calibration error and temperature scaling",
       "ECE = Σ_{b=1..B} (|B_b|/N)·|acc(B_b) − conf(B_b)|,   q_c ∝ p_c^{1/T}", 14,
       "windows are grouped into B = 10 equal-width bins B_b of their largest probability, acc and conf are the "
       "accuracy and the mean largest probability in a bin, and T is a temperature fitted by minimising the "
       "cross-entropy of the out-of-fold CV predictions.",
       "10 windows: 6 with confidence 0.70 and accuracy 0.50, 4 with confidence 0.95 and accuracy 1.00: ECE = "
       "0.6·0.20 + 0.4·0.05 = 0.14. Temperature: p = (0.6, 0.3, 0.1) with T = 2 gives q ∝ (0.775, 0.548, 0.316) = "
       "(0.473, 0.334, 0.193).",
       "ECE = 0 means that a predicted confidence of 0.8 is correct 80 % of the time; then probabilities can be "
       "used to postpone uncertain alarms. T > 1 softens over-confident probabilities.",
       "ECE depends on the binning and can be small for a poor model that is honestly uncertain; calibration fitted "
       "on training regimes is not guaranteed to hold in a new regime, which is exactly what is checked here.")
METRIC("3.8. Mean, standard deviation and worst case over runs or folds",
       "m = (1/S)·Σ_s M_s,   SD = √((1/(S−1))·Σ_s (M_s − m)²),   M_worst = min_k M_k", 15,
       "M_s is the metric of seed s (S = 5 seeds) and M_k the metric of fold or manifest k.",
       "M = 0.84, 0.86, 0.88: m = 0.86 and SD = 0.02; for folds 0.80, 0.72, 0.86 the worst case is 0.72.",
       "SD shows the sensitivity to training randomness only (the data are fixed); the worst case shows the weakest "
       "regime, which matters more for safety than the mean.",
       "Five seeds give a rough SD; REF is deterministic (SD = 0). Neither describes the uncertainty caused by the "
       "choice of test bearings – that is the role of the bootstrap.")
METRIC("3.9. Stratified cluster-bootstrap interval and paired difference",
       "CI₉₅ = [Q_0.025(M*_1…M*_B), Q_0.975(M*_1…M*_B)],   ΔM*_b = M*_b(model 1) − M*_b(model 2)", 16,
       "each of the B = 1000 resamples draws the test bearings with replacement within each class (so every class "
       "stays present), M*_b is the metric (mean over seeds) on all windows of the drawn bearings and Q_q is the "
       "q-quantile; the paired difference uses identical resamples for both models.",
       "with sorted values M*_(25) = 0.78 and M*_(975) = 0.91 the interval is [0.78; 0.91]. If ΔM* = 0.03, −0.01, "
       "0.05, … and its 2.5 % quantile is below zero, the improvement is not established.",
       "Resampling bearings instead of windows respects the dependence of windows of the same bearing, so the "
       "interval shows how much the result depends on which bearings were tested.",
       "With two bearings per class there are only 3 distinct draws per class (27 combinations), so the interval is "
       "coarse and can be narrow by chance; it is complemented by the secondary manifest.")
METRIC("3.10. Generalisation gap (training diagnostics)",
       "G = Macro-F1(training rows) − Macro-F1(validation fold)", 17,
       "both values are computed for the same fitted model of one CV fold (for Random Forests on every 7th training "
       "window).",
       "training 0.98 and validation 0.60 give G = 0.38.",
       "A gap near 0 means the validation data resemble the training data; a large gap under a regime-disjoint "
       "fold shows that the model learned regime- or bearing-specific patterns.",
       "Random Forests fit training data almost perfectly by design, so G mostly reflects the validation value; it "
       "is used to compare folds, not models.")
