# Sections 6, references and appendices (executed after report_results.py)

H1("6. REPRODUCIBILITY AND AI USE RECORD")
H2("6.1. Repository and reproduction")
P(f"Repository: {REPO_URL}. The code in Appendix 1 corresponds to commit {COMMIT}; the repository is the "
  "authoritative executable version. Dependencies are pinned in requirements.txt (Python 3.13.7, NumPy 2.3.2, "
  "SciPy 1.18.1, pandas 2.3.2, scikit-learn 1.9.1, joblib 1.6.0, matplotlib 3.11.2). Data acquisition: the 32 "
  "archives are downloaded from https://groups.uni-paderborn.de/kat/BearingDataCenter/<code>.rar into data/raw/ "
  "(command in README.md) and checked against results/audit/archives.csv. The whole study is reproduced by one "
  "command, `python reproduce_all.py` (about 2 hours on the laptop used). Seeds are fixed: 42–46 for the final "
  "models, 42 for tuning, 0 for the Bayesian optimiser, 999 for the label-permutation test, 2026 for the bootstrap "
  "and 42 for the random-split leakage test. Every stage appends to results/experiments/log.txt; tuning trials, "
  "locked configurations, predictions summary and figures are stored under results/. The tuned configurations "
  "were committed (70a1b48) before the test set was evaluated.")
H2("6.2. Use of AI tools")
P("The AI coding assistant Claude Code (Anthropic, model Claude Opus 5.5) was used as a development assistant: it "
  "read the assignment and the colloquium plan, searched and read the papers, downloaded the data after my "
  "approval, wrote the code, ran the experiments and drafted this report from the saved results. A generated "
  "implementation was not taken as evidence: the claims were checked by executed unit tests (Section 4), by "
  "re-reading the original papers and by checking every DOI against doi.org metadata. "
  f"Table {TAB[0] + 1} lists the most important requests and decisions, and Table {TAB[0] + 2} the AI errors and "
  "unsupported assumptions that were detected.")
TABLE("Main requests to the AI assistant and decisions",
      [["Request", "AI proposal", "Decision"],
       ["Make the final examination assignment from the assignment file and colloquium plan",
        "Follow the colloquium design; implement REF, A, B and PROP; leakage-free split", "Accepted"],
       ["Find the data and the exact methods of the papers",
        "Read arXiv:2208.06051 (Aburakhia), the PHM paper (Lessmeier) and the MDPI paper (Kaya & Jobani)",
        "Accepted after DOI check; led to changes 1 and 2 of Table 1"],
       ["Implement Solution B", "PyWavelets-free db4 WPT written with NumPy",
        "Accepted after perfect-reconstruction and energy tests"],
       ["Tune all methods", "Grids for REF and A; 30-trial GP Bayesian search for B and for PROP",
        "Accepted: equal budget for baseline and improvement"],
       ["Solution A", "SVM, kNN and MLP on 30 000 windows", "Changed to 10 000 after a 527 s fit (budget)"],
       ["Interpretation", "Draft text of Sections 4–5", "Numbers inserted from the result files by the build "
                                                       "script, not typed by hand"]],
      [3000, 3600, 2501], font=8.5)
TABLE("AI-generated errors, unsupported assumptions and their detection",
      [["No.", "Error or assumption", "How it was detected", "Correction"],
       ["1", "Colloquium (AI-assisted) described Solution B as statistical time/frequency/envelope descriptors",
        "Full text of Aburakhia et al. (2022) read: features are WPT–FFT peak products (Alg. 1, Eq. 9)",
        "Re-implemented as published (Table 1, row 1)"],
       ["2", "Colloquium table gave Lessmeier et al. (2016) accuracies of 86–98 %",
        "Tables 9 and 11 of the paper: 75.0 % and 98.3 %", f"Corrected in Table {PUB_TABLE}"],
       ["3", "AI lookup used arXiv:2209.00753 for the Aburakhia paper", "That record is an unrelated mathematics "
        "paper", "Correct record arXiv:2208.06051, checked against DOI 10.1109/TIM.2022.3198477"],
       ["4", "Colloquium Algorithm 2: linear interpolation of the envelope to 64 samples/rev",
        "Signal-processing review: no anti-alias filter before 40× down-sampling",
        "Band-limited FFT resampling; synthetic tests at 15 and 25 Hz pass"],
       ["5", "AI-written test placed a 3906 Hz tone for the WPT–FFT feature check", "Test failed: the tone is at "
        "the edge of a db4 band and splits between two nodes", "Test tone moved to 2000 Hz (mid-band)"],
       ["6", "AI audit rule excluded files shorter than 250 000 samples", "Rule was arbitrary; it excluded a "
        "valid 3.9 s file", "Minimum 3.5 s; added a speed-stationarity rule, which found the KA04 transient"],
       ["7", "Vote probabilities of the Solution A ensemble summed to more than 1", "Code review before running",
        "Normalisation fixed"]],
      [500, 3000, 3000, 2601], font=8.5)
P("Results in Sections 4–5 come from executed experiments; Sections 1.1 and 2.4 restate the plan and "
  "expectations. Numbers in the text are inserted from the result files by the build script.")

# =================================================================== REFERENCES
H1("REFERENCES")
for ref in [
    "Aburakhia, S. A., Myers, R., & Shami, A. (2022). A hybrid method for condition monitoring and fault diagnosis "
    "of rolling bearings with low system delay. IEEE Transactions on Instrumentation and Measurement, 71, 1–13. "
    "https://doi.org/10.1109/TIM.2022.3198477 (preprint arXiv:2208.06051)",
    "Kaya, Ş. M., & Jobani, A. E. (2026). IoT-driven robust bearing fault diagnosis for induction motors under "
    "operating-condition shift. Sensors, 26(12), 3829. https://doi.org/10.3390/s26123829",
    "Lessmeier, C., Kimotho, J. K., Zimmer, D., & Sextro, W. (2016). Condition monitoring of bearing damage in "
    "electromechanical drive systems by using motor current signals of electric motors: A benchmark data set for "
    "data-driven classification. PHM Society European Conference, 3(1). "
    "https://doi.org/10.36001/phme.2016.v3i1.1577",
    "Lessmeier, C., et al. KAt-DataCenter: Bearing Data Center, Chair of Design and Drive Technology, Paderborn "
    "University. https://groups.uni-paderborn.de/kat/BearingDataCenter/ (accessed 2026-12-08)",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … Duchesnay, É. (2011). "
    "Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "Randall, R. B., & Antoni, J. (2011). Rolling element bearing diagnostics – A tutorial. Mechanical Systems and "
    "Signal Processing, 25(2), 485–520. https://doi.org/10.1016/j.ymssp.2010.07.017",
]:
    P(ref, "24_References")

# =================================================================== APPENDICES
P("APPENDICES", "10_List")
P("APPENDIX 1. Program source code", "25_Appendix title")
P(f"Repository {REPO_URL}, commit {COMMIT}. The files below are all Python files of the repository except the "
  "report builder (report/*.py).")
files = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True).stdout.split()
for f in files:
    if f.startswith("report/"):
        continue
    P(f"File {f}", "14_Main text").runs[0].bold = True
    CODE(open(os.path.join(ROOT, f), encoding="utf-8").read().rstrip())
