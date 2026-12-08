# Sections 4-5 and conclusions (executed after report_text.py, before report_tail.py)

ex = EXTRA
L16 = {m: M_ for m, M_ in ((m, [v["macro_f1"] for v in ex[f"L16384_{m}"]]) for m in ("B", "PROP"))}


def msd(v):
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"


def pc(m, i, setname="test"):
    return M[m][setname]["recall_mean"][i]


# =================================================================== 4
H1("4. VERIFICATION OF THE DATA PIPELINE AND IMPLEMENTATION")
P(f"Before any result was interpreted, the checks of Table {TAB[0] + 1} were executed. Gates 1–3 and 5 are unit tests in "
  "tests/test_pipeline_gates.py (23 tests, all passed on the final code; command `python -m unittest discover -s "
  "tests -v`); Gate 1 is in addition asserted inside every experiment stage, and Gate 4 is an experiment.")
TABLE("Verification gates and their outcome",
      [["Gate", "Check", "Executed evidence", "Result"],
       ["1", "Training and evaluation sets share no bearing, no file and (except the within-regime check) no "
             "regime", "assert_disjoint() on all CV folds, primary, KB and secondary sets; a test injects 5 test "
             "windows into the training set and expects the assertion to fire", "Passed; injected leak detected"],
       ["2", "Target and metadata", "20 random windows: file exists, label equals the bearing-table label, "
             "measured mean speed within 2 % of the regime's nominal speed", "Passed (20/20)"],
       ["3", "Preprocessing fitted on training rows only; no NaN/Inf",
        "Log-RMS context statistics equal those of the training rows and differ from the test rows; finite-value "
        "assertions on every feature matrix", "Passed"],
       ["4", "Label permutation (seed 999): training labels shuffled, full pipeline rerun",
        f"Test Macro-F1 B = {ex['permutation_B']['macro_f1']:.3f}, PROP = {ex['permutation_PROP']['macro_f1']:.3f}",
        "Passed (< 0.38, chance level)"],
       ["5", "Signal and metric code", "Metric functions reproduce the hand examples of Section 3 to 10⁻¹²; db4 WPT "
             "reconstructs the input to 10⁻⁹ and conserves energy; synthetic impulse trains at 15 and 25 Hz give "
             "the BPFO peak within 0.1 order of 3.054 (full band and band-pass) and the BPFI peak at 4.946; order "
             "features scale linearly with amplitude", "Passed"]],
      [600, 2700, 4300, 1501], font=8.5)
P("Further checks were made on the data and the behaviour of the models. The audit removed one unreadable file "
  "and one file with a speed transient (Section 1.3). The CV training Macro-F1 of the Random Forests was 0.97–1.00 "
  "while the validation Macro-F1 was 0.36–0.77 (the low-torque fold N15_M01_F10 was the weakest for every method), "
  "so the models fit the training regimes almost perfectly and the difficulty is the shift, not under-fitting. "
  "Repeated runs with five seeds changed Macro-F1 by at most a few thousandths for the Random Forest models, so "
  "training randomness does not affect the conclusions. Finally, the published behaviour was reproduced in "
  "the leakage test of Section 5.5: with a random window split the same code reaches Macro-F1 "
  f"{ex['random_split_B']['macro_f1']:.3f} (B) and {ex['random_split_PROP']['macro_f1']:.3f} (PROP), close to the "
  "near-perfect values of the papers, which indicates that the low values under the strict protocol are not "
  "caused by a broken feature extraction.")

# =================================================================== 5
H1("5. RESULTS")
H2("5.1. Comparison on the primary test set")
rows = [["Method", "Macro-F1 mean ± SD", "95 % bearing CI", "BA", "Acc.", "MFR", "FAR", "ECE raw / cal.",
         "Worst case"]]
for m in ALL:
    t = M[m]["test"]
    rows.append([m, ms(m, "macro_f1"), ci(m), f3(t["balanced_accuracy"][0]), f3(t["accuracy"][0]), f3(t["mfr"][0]),
                 f3(t["far"][0]), f"{t['ece'][0]:.3f} / {t['ece_cal'][0]:.3f}", f3(M[m]["worst_case_macro_f1"])])
TABLE("Results on the primary test set (N09_M07_F10, bearings K005, K006, KA07, KA16, KI07, KI17; 7470 windows; "
      "mean over seeds 42–46)", rows, [900, 1250, 1250, 800, 800, 800, 800, 1300, 1201], font=8,
      source="Source: designed by author from results/analysis/summary.json")
MAIN_TAB = TAB[0]
P(f"Table {MAIN_TAB} and Fig. 4 give the main comparison. All values are far below the accuracies reported in the "
  f"papers. PROP has the highest Macro-F1 ({ms('PROP', 'macro_f1')}), followed by Solution B ({ms('B', 'macro_f1')}),"
  f" Solution A ({ms('A', 'macro_f1')}) and REF ({ms('REF', 'macro_f1')}). REF is below the chance level of about "
  f"1/3: it labels almost every 900 rpm window as healthy (recall healthy {pc('REF', 0):.2f}, outer ring "
  f"{pc('REF', 1):.2f}, inner ring {pc('REF', 2):.2f}; missed-fault rate {M['REF']['test']['mfr'][0]:.2f}). This "
  "is the expected failure of amplitude statistics under the shift of Fig. 1: at 900 rpm damaged bearings have "
  "lower RMS and higher kurtosis, which the 1500 rpm training data associate with healthy bearings. The seed "
  "standard deviations are small (about 0.01 or less for the Random Forests; REF is deterministic), but the bearing-bootstrap "
  "intervals are wide, e.g. "
  f"{ci('B')} for B and {ci('PROP')} for PROP: which six bearings are tested matters much more than the training "
  "seed. The worst-case column (minimum over the three CV folds and the two test manifests) is 0.26–0.38 for every "
  "method, so no method is reliable in its weakest regime.")
FIGURE(os.path.join(A, "fig_main_comparison.png"),
       "Macro-F1 of all methods on the primary test, the secondary test and the training regimes of the six test "
       "bearings (bars: mean ± SD over 5 seeds; black whiskers: 95 % stratified bearing bootstrap)")
P("Fig. 4 also shows the role of the operating regime. On the same six test bearings recorded in the training "
  f"regimes (right panel) B and PROP reach {f3(M['B']['within']['macro_f1'][0])} and "
  f"{f3(M['PROP']['within']['macro_f1'][0])}, i.e. about 0.15–0.20 more than in the unseen 900 rpm regime, and the "
  f"ranking of the Random Forest variants is different. The secondary test (middle) changes the ranking again: "
  f"REF ({f3(M['REF']['secondary']['macro_f1'][0])}), A ({f3(M['A']['secondary']['macro_f1'][0])}), B+RMS "
  f"({f3(M['B+RMS']['secondary']['macro_f1'][0])}) and PROP-N ({f3(M['PROP-N']['secondary']['macro_f1'][0])}) are "
  f"better than B ({f3(M['B']['secondary']['macro_f1'][0])}) and PROP ({f3(M['PROP']['secondary']['macro_f1'][0])})."
  " A ranking obtained on one held-out regime therefore does not transfer to another one.")

H2("5.2. Test of the hypothesis H1")
lo, hi, pos = dci("PROP-B")
lo2, hi2, pos2 = dci("PROP-B", "secondary")
lo3, hi3, pos3 = dci("PROP-B*")
TABLE("Decision on H1 (criteria fixed in the colloquium plan)",
      [["Criterion", "Required", "Observed", "Met"],
       ["(a) mean Macro-F1 gain over B and BA gain", "ΔMacro-F1 ≥ 0.05 and ΔBA > 0",
        f"ΔMacro-F1 = {H['delta_macro_f1']:+.3f}; ΔBA = {H['delta_ba']:+.3f}", "Yes" if H["a_gain_ge_005_and_ba"] else "No"],
       ["(b) paired 95 % bearing-bootstrap CI of ΔMacro-F1", "lower bound > 0",
        f"[{lo:.3f}; {hi:.3f}]; Δ > 0 in {pos * 100:.1f} % of resamples", "Yes" if H["b_ci_excludes_zero"] else "No"],
       ["(c) Macro-F1 on training regimes (same 6 bearings)", "drop ≤ 0.01", f"Δ = {H['delta_within']:+.3f}",
        "Yes" if H["c_within_drop_le_001"] else "No"],
       ["Beats the reference REF", "PROP > REF", f"{f3(M['PROP']['test']['macro_f1'][0])} > "
                                                 f"{f3(M['REF']['test']['macro_f1'][0])}", "Yes" if H["beats_ref"] else "No"],
       ["Decision", "", "", "H1 accepted" if H["accepted"] else "H1 rejected"]],
      [3000, 1900, 3000, 1201], font=8.5)
P(f"Table {TAB[0]} shows a negative result. The improved solution is better than Solution B on average "
  f"(+{H['delta_macro_f1']:.3f} Macro-F1, +{H['delta_ba']:.3f} balanced accuracy, no loss on the training regimes),"
  f" so criteria (a) and (c) are met, but the bootstrap interval of the paired difference [{lo:.3f}; {hi:.3f}] "
  "contains zero, so criterion (b) fails and H1 is rejected by the rule fixed in advance. The difference is "
  f"positive in {pos * 100:.0f} % of the bearing resamples, and it is also positive but small on the secondary "
  f"manifest (+{M['PROP']['secondary']['macro_f1'][0] - M['B']['secondary']['macro_f1'][0]:.3f}, CI [{lo2:.3f}; "
  f"{hi2:.3f}]). What can still be concluded: (1) the change does not make the solution worse in any of the three "
  "evaluated settings; (2) the gain is caused by the features and not by the tuning, because Solution B with the "
  f"hyper-parameters of PROP (B*) is worse than B ({ms('B*', 'macro_f1')}), and PROP − B* is "
  f"+{M['PROP']['test']['macro_f1'][0] - M['B*']['test']['macro_f1'][0]:.3f} (CI [{lo3:.3f}; {hi3:.3f}]); (3) with "
  "only two test bearings per class, the study cannot show a gain of this size with 95 % confidence. The most "
  "likely reasons are discussed with the ablations and errors below: the 4096-sample window resolves shaft orders "
  "only to about one order at 900 rpm, and the main errors come from two bearings whose damage the order features "
  "do not reveal.")

H2("5.3. Ablations and window length")
rows = [["Variant", "Primary test (N09)", "Secondary test (N15_M01)", "Training regimes",
         "Paired CI of Δ vs B*, primary"]]
for m in ["B*", "B+ORD", "B+RMS", "PROP", "PROP-N"]:
    key = f"{m}-B*"
    dd = (f"[{R['bootstrap']['test'][key][0]:+.3f}; {R['bootstrap']['test'][key][1]:+.3f}]"
          if key in R["bootstrap"]["test"] else "—")
    rows.append([m, ms(m, "macro_f1"), ms(m, "macro_f1", "secondary"), ms(m, "macro_f1", "within"), dd])
rows.append(["B, L = 16 384", msd(L16["B"]), "not run", "not run", "—"])
rows.append(["PROP, L = 16 384", msd(L16["PROP"]), "not run", "not run", "—"])
TABLE("Ablations (Macro-F1, mean ± SD over 5 seeds; all with the locked PROP hyper-parameters except B)",
      rows, [1700, 1800, 1900, 1800, 1901], font=8.5)
P(f"Table {TAB[0]} separates the two proposed changes. On the 900 rpm test neither change helps alone: order "
  f"features without normalisation (B+ORD, {ms('B+ORD', 'macro_f1')}) and RMS normalisation without order features "
  f"(B+RMS, {ms('B+RMS', 'macro_f1')}) are both below B* ({ms('B*', 'macro_f1')}); only the combination in PROP is "
  "better. B+ORD raised the false-alarm rate to "
  f"{M['B+ORD']['test']['far'][0]:.2f} (K006 was called faulty), and B+RMS raised it to "
  f"{M['B+RMS']['test']['far'][0]:.2f}: once the amplitude is removed, healthy 900 rpm windows look like damaged "
  "ones. On the low-torque secondary test the picture is reversed: amplitude normalisation clearly helps (B+RMS "
  f"{ms('B+RMS', 'macro_f1', 'secondary')}, PROP-N {ms('PROP-N', 'macro_f1', 'secondary')} against B* "
  f"{ms('B*', 'macro_f1', 'secondary')}; the paired CI of B+RMS − B* is "
  f"[{R['bootstrap']['secondary']['B+RMS-B*'][0]:.3f}; {R['bootstrap']['secondary']['B+RMS-B*'][1]:.3f}]). This "
  "agrees with the physics behind the plan: a load change mainly scales the amplitude, which normalisation "
  "removes, while a speed change moves the fault frequencies and changes the amplitude ratio between classes "
  "(Fig. 1). The fully normalised PROP-N is the best variant on the training regimes "
  f"({ms('PROP-N', 'macro_f1', 'within')}). No single variant is best in all three settings.")
P(f"The window-length ablation gave an unexpected result. With 16 384-sample windows (same split, locked "
  f"parameters, not retuned) Solution B improved from {ms('B', 'macro_f1')} to {msd(L16['B'])}, while PROP stayed at "
  f"{msd(L16['PROP'])}. A longer window should help the order features most, because it improves the order "
  "resolution about four times. Possible explanations are that the locked PROP settings (peak tolerance 0.15 "
  "order, full-band envelope) were chosen for the coarse 4096-sample spectra, and that the training set has four "
  "times fewer windows. The same split assertions passed for this run, so leakage is not the explanation, but the "
  "result shows that the advantage of PROP depends on the window length and that the comparison at L = 4096 is "
  "not the best possible configuration of Solution B. This is reported as a limitation, not used to change the "
  "pre-registered comparison.")

H2("5.4. Error analysis")
FIGURE(os.path.join(A, "fig_confusion.png"), "Row-normalised confusion matrices on the primary test set "
       "(windows of all five seeds)")
P("Fig. 5 shows the error structure. All methods recognise healthy windows well (PROP "
  f"{pc('PROP', 0):.2f}, B {pc('B', 0):.2f}), so the false-alarm rate is low, but damaged windows are confused: for "
  f"PROP {M['PROP']['test']['cm_sum'][1][2] / sum(M['PROP']['test']['cm_sum'][1]):.2f} of the outer-ring windows "
  f"are called inner ring and {M['PROP']['test']['cm_sum'][2][0] / sum(M['PROP']['test']['cm_sum'][2]):.2f} of the "
  "inner-ring windows are called healthy. Solution A spreads its errors more evenly and has the highest false-alarm "
  f"rate ({M['A']['test']['far'][0]:.2f}). Fig. 6 shows that the errors are concentrated in particular bearings.")
FIGURE(os.path.join(A, "fig_per_bearing.png"), "Window accuracy per test bearing (mean over 5 seeds)")
pbp = M["PROP"]["per_bearing_test"]
P(f"In Fig. 6 two bearings are never recognised by any method: KA07 (artificial drilled outer-ring hole, extent "
  f"level 1; PROP {pbp['KA07']:.2f}) and KI17 (real repetitive inner-ring pitting, level 1; PROP {pbp['KI17']:.2f}). "
  f"Among the four main methods KI07 is recognised best by PROP ({pbp['KI07']:.2f}) and KA16 partly ({pbp['KA16']:.2f}). There is no consistent "
  "difference between artificial and real damage: one artificial and one real bearing fail completely. The level-1 "
  "damages are the smallest in the data set, and Lessmeier et al. (2016) also found their misclassifications in "
  "level-1 bearings (KA04, KA22, KI21). All ten most confident PROP errors are inner-ring windows predicted healthy "
  f"(nine from KI17, confidence {R['top_errors_PROP'][-1]['conf']:.2f}–{R['top_errors_PROP'][0]['conf']:.2f}); "
  "Fig. 7 shows the order envelope spectra of the two most confident ones.")
FIGURE(os.path.join(A, "fig_errors.png"), "Order envelope spectra (full band, as selected for PROP) of the two most "
       "confident PROP errors on the primary test set")
P("In Fig. 7 there is no peak at the inner-ring order 4.95 or its harmonics: the spectra of single 4096-sample "
  "windows at 900 rpm (0.96 revolution) consist of a few broad lobes, and the largest lobes are near 4 and 7 orders. "
  "For these windows the order features therefore carry no fault information, and the model falls back to the "
  "amplitude-related features, which point to a healthy bearing. This is a property of the data and the window, not "
  "a coding error: the same routine finds the expected peaks in long recordings (Fig. 2) and synthetic signals "
  "(Gate 5).")
kbp, kba = M["PROP"]["compound"], M["A"]["compound"]
P(f"Compound damage (stress test, not used in training): PROP predicts the dominant label for KB23 in "
  f"{kbp['KB23']['dominant_label_recall']:.2f} of the windows (mostly outer ring), for KB24 in "
  f"{kbp['KB24']['dominant_label_recall']:.2f} and for KB27 in {kbp['KB27']['dominant_label_recall']:.2f} (KB27 is "
  f"called healthy in {kbp['KB27']['share'][0]:.2f} of the windows). Solution A, which is weak on the main test, "
  f"assigns the dominant label much more often (KB23 {kba['KB23']['dominant_label_recall']:.2f}, KB24 "
  f"{kba['KB24']['dominant_label_recall']:.2f}, KB27 {kba['KB27']['dominant_label_recall']:.2f}). Compound and "
  "distributed damage therefore remains a separate risk; a three-class model cannot be trusted on it.")
P("Calibration. The CV temperatures were "
  f"{', '.join(f'{m} {M[m]['temperature']:.1f}' for m in MAIN)} (> 1 means over-confident predictions). Temperature "
  f"scaling lowered the test cross-entropy of all methods (e.g. B {M['B']['test']['cross_entropy'][0]:.2f} → "
  f"{M['B']['test']['cross_entropy_cal'][0]:.2f}) and the ECE of B ({M['B']['test']['ece'][0]:.3f} → "
  f"{M['B']['test']['ece_cal'][0]:.3f}), but it increased the ECE of PROP ({M['PROP']['test']['ece'][0]:.3f} → "
  f"{M['PROP']['test']['ece_cal'][0]:.3f}). A calibration fitted on training regimes does not reliably transfer "
  "to a new regime, so the probabilities should not be used as confidence for maintenance decisions without "
  "regime-specific validation. From the practical point of view the most important number is the missed-fault rate:"
  f" {M['PROP']['test']['mfr'][0]:.2f} for PROP and {M['B']['test']['mfr'][0]:.2f} for B, i.e. more than a third "
  "of the damaged windows are called healthy in the unseen regime.")

H2("5.5. Focused test of the data set challenge: leakage and dependence between windows")
FIGURE(os.path.join(A, "fig_leakage.png"), "Macro-F1 with a random 80/20 split of overlapping windows and with the "
       "bearing-and-regime-disjoint test")
gap_b = ex["random_split_B"]["macro_f1"] - M["B"]["test"]["macro_f1"][0]
P(f"Fig. 8 tests the challenge identified in the colloquium directly. The same code and locked parameters were "
  "trained on a random 80 % of all windows (all single-damage bearings and regimes, 50 % overlap) and tested on the "
  f"other 20 %. Macro-F1 rises to {ex['random_split_REF']['macro_f1']:.3f} (REF), "
  f"{ex['random_split_B']['macro_f1']:.3f} (B) and {ex['random_split_PROP']['macro_f1']:.3f} (PROP), i.e. "
  f"{gap_b:.2f} above the strict result for B. Neighbouring windows share half of their samples and all windows of "
  "a bearing share its mounting and sensor offset, so a random split measures recognition of known recordings, not "
  "diagnosis of a new bearing. Combining the three evaluations of B gives a rough decomposition: random split "
  f"{ex['random_split_B']['macro_f1']:.2f} → unseen bearings in known regimes "
  f"{M['B']['within']['macro_f1'][0]:.2f} → unseen bearings in an unseen regime {M['B']['test']['macro_f1'][0]:.2f}. "
  "Unseen bearing identity costs more than the regime change, which agrees with Kaya & Jobani (2026), whose Macro-F1 "
  "fell to about 0.55 for unseen bearing codes but only to 0.86 for unseen operating conditions.")

H2("5.6. Comparison with the published results")
TABLE("Published results on Paderborn data and the results of this work (scores are not directly comparable)",
      [["Study / solution", "Subset and target", "Protocol", "Reported result"],
       ["Lessmeier et al. (2016), Solution A", "Vibration, setting N15_M07_F10; healthy / OR / IR",
        "Train artificial, test real damage; 5-fold CV over real-damage bearings",
        "Accuracy 75.0 % (ensemble); 98.3 % (CART, RF, ensemble)"],
       ["Aburakhia et al. (2022), Solution B", "Real damage, 1500 rpm; 4 classes incl. combined IR+OR",
        "Random 80/20 split of segments", "Accuracy 91.91 % (1600 points), 99.56–100 % (12 800 points)"],
       ["Kaya & Jobani (2026)", "22 bearings, 4 regimes; healthy / artificial / real damage",
        "Measurement-wise; condition holdout; bearing-code-disjoint",
        "Macro-F1 0.925; mean 0.863, worst 0.716; ≈ 0.55"],
       ["This work, B / PROP", "29 bearings, 4 regimes; healthy / OR / IR", "Random window split",
        f"Macro-F1 {ex['random_split_B']['macro_f1']:.3f} / {ex['random_split_PROP']['macro_f1']:.3f}"],
       ["This work, B / PROP", "same", "Unseen bearings, training regimes",
        f"Macro-F1 {M['B']['within']['macro_f1'][0]:.3f} / {M['PROP']['within']['macro_f1'][0]:.3f}"],
       ["This work, A / B / PROP", "same", "Unseen bearings and unseen regime N09_M07_F10",
        f"Macro-F1 {M['A']['test']['macro_f1'][0]:.3f} / {M['B']['test']['macro_f1'][0]:.3f} / "
        f"{M['PROP']['test']['macro_f1'][0]:.3f}"]],
      [2100, 2300, 2400, 2301], font=8.5,
      source="Source: designed by author based on Lessmeier et al. (2016), Aburakhia et al. (2022), Kaya & Jobani "
             "(2026) and own results")
PUB_TABLE = TAB[0]
P(f"Table {PUB_TABLE} must be read row by row, not as a ranking. The near-perfect accuracy of Aburakhia et al. "
  "(2022) was obtained with a random split at one operating point; under a random split the re-implementation also "
  "reaches high values, so the published behaviour is consistent with this implementation. The 98.3 % of "
  "Lessmeier et al. (2016) uses bearing-wise CV but one regime and a different feature set, and their 75 % "
  "(artificial → real) is closer to the difficulty measured here. Kaya & Jobani (2026) use a different target "
  "(damage origin instead of location) and deep networks; their bearing-disjoint value of about 0.55 is the closest "
  "published analogue of the right panel of Fig. 4. The results of this work add the combination of unseen bearings "
  "and an unseen speed, which none of the papers tested and which is the hardest case.")

H2("5.7. Limits of generalisation")
P("The conclusions are limited to the Paderborn test rig: one bearing type (6203), one motor, one accelerometer "
  "position and four operating points, three of them at 1500 rpm. Only six bearings form the primary test and two "
  "of each class, so the bootstrap intervals are wide and one bearing (KI17, KA07) can decide a comparison. "
  "Window-level metrics are not alarm rates; a practical system would aggregate many windows per decision, which "
  "would help for bearings that are partly recognised (KA16, KI07) but not for bearings that are never recognised. "
  "The statement that no better result was found applies to the searched spaces and budgets of Table 6 and to the "
  "4096-sample window; the 16 384-sample result shows that Solution B can do better with another window. The "
  "results do not estimate remaining useful life or damage size, and they do not transfer to other machines without "
  "new validation.")

# =================================================================== CONCLUSIONS
H1("CONCLUSIONS")
NUM([f"When both the physical bearings and the operating regime of the test are unseen, all evaluated solutions "
     f"perform poorly: Macro-F1 {M['REF']['test']['macro_f1'][0]:.2f} (REF), {M['A']['test']['macro_f1'][0]:.2f} (A), "
     f"{M['B']['test']['macro_f1'][0]:.2f} (B) and {M['PROP']['test']['macro_f1'][0]:.2f} (PROP), against "
     f"{ex['random_split_B']['macro_f1']:.2f}–{ex['random_split_PROP']['macro_f1']:.2f} for B and PROP with a random "
     "window split. Dependence between windows of the same bearing is the largest source of optimistic results, "
     "and the speed change is the second.",
     f"The improved solution had the highest mean Macro-F1 on the primary test (+{H['delta_macro_f1']:.3f} over "
     f"Solution B, +{H['delta_ba']:.3f} balanced accuracy, unchanged on training regimes), but the paired bearing "
     f"bootstrap interval [{H['ci_delta'][0]:.3f}; {H['ci_delta'][1]:.3f}] contains zero, so H1 is rejected by the "
     "pre-registered rule. The gain comes from the features, not from tuning, and is small but positive on the "
     "secondary manifest as well.",
     "The two proposed changes act on different shifts: amplitude normalisation alone helps when the load torque "
     f"changes (secondary test {M['B+RMS']['secondary']['macro_f1'][0]:.2f} vs {M['B*']['secondary']['macro_f1'][0]:.2f})"
     " but hurts when the speed changes, and order features need longer windows than 64 ms to resolve shaft orders "
     "at 900 rpm. A longer window improved Solution B more than PROP, which is an open question for further work.",
     f"For practical use the missed-fault rate of {M['PROP']['test']['mfr'][0]:.2f}–{M['B']['test']['mfr'][0]:.2f} "
     "is not acceptable; two small level-1 damages (KA07, KI17) were never detected and compound damage was mostly "
     "mislabelled. The probability calibration learned in the training regimes did not transfer reliably.",
     "The pipeline passed all verification gates (disjointness, target mapping, preprocessing boundaries, label "
     "permutation at chance level, 23 unit tests), and seven errors or unsupported assumptions made with AI "
     "assistance were found by tests and by reading the sources; the published near-perfect accuracies were "
     "reproduced only under a random split."], "23_Conclusions numbered")
