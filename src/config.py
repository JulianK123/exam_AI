"""Fixed settings of the study: paths, bearing metadata, operating regimes, split manifests and seeds.

Bearing metadata follows Lessmeier et al. (2016), Tables 4, 5 and 7.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")              # downloaded .rar archives (not in git)
EXTRACT_DIR = os.path.join(ROOT, "data", "extracted")    # extracted .mat files (not in git)
CACHE_DIR = os.path.join(ROOT, "data", "cache")          # float32 vibration + features (not in git)
RESULTS_DIR = os.path.join(ROOT, "results")
MANIFEST_DIR = os.path.join(ROOT, "manifests")

DOWNLOAD_URL = "https://groups.uni-paderborn.de/kat/BearingDataCenter/{code}.rar"

FS = 64000                     # vibration sampling rate, Hz
FS_MECH = 4000                 # speed / torque / force sampling rate, Hz
N_BALLS, BALL_D, PITCH_D = 8, 6.75, 28.55      # bearing 6203 geometry (Lessmeier et al., 2016, Table 1)
BPFO_ORDER = N_BALLS / 2 * (1 - BALL_D / PITCH_D)   # = 3.0543 shaft orders
BPFI_ORDER = N_BALLS / 2 * (1 + BALL_D / PITCH_D)   # = 4.9457 shaft orders

REGIMES = {  # name: (speed rpm, load torque Nm, radial force N)
    "N15_M07_F10": (1500, 0.7, 1000),
    "N09_M07_F10": (900, 0.7, 1000),
    "N15_M01_F10": (1500, 0.1, 1000),
    "N15_M07_F04": (1500, 0.7, 400),
}

CLASS_NAMES = ["Healthy", "Outer ring", "Inner ring"]

# code: (class id, damage origin, extent level, note)
BEARINGS = {
    "K001": (0, "healthy", 0, "run-in >50 h"), "K002": (0, "healthy", 0, "run-in 19 h"),
    "K003": (0, "healthy", 0, "run-in 1 h"), "K004": (0, "healthy", 0, "run-in 5 h"),
    "K005": (0, "healthy", 0, "run-in 10 h"), "K006": (0, "healthy", 0, "run-in 16 h"),
    "KA01": (1, "artificial", 1, "EDM"), "KA03": (1, "artificial", 2, "electric engraver"),
    "KA05": (1, "artificial", 1, "electric engraver"), "KA06": (1, "artificial", 2, "electric engraver"),
    "KA07": (1, "artificial", 1, "drilling"), "KA08": (1, "artificial", 2, "drilling"),
    "KA09": (1, "artificial", 2, "drilling"),
    "KI01": (2, "artificial", 1, "EDM"), "KI03": (2, "artificial", 1, "electric engraver"),
    "KI05": (2, "artificial", 1, "electric engraver"), "KI07": (2, "artificial", 2, "electric engraver"),
    "KI08": (2, "artificial", 2, "electric engraver"),
    "KA04": (1, "real", 1, "fatigue pitting, single"), "KA15": (1, "real", 1, "indentations, single"),
    "KA16": (1, "real", 2, "fatigue pitting, repetitive"), "KA22": (1, "real", 1, "fatigue pitting, single"),
    "KA30": (1, "real", 1, "indentations, repetitive, distributed"),
    "KI04": (2, "real", 1, "fatigue pitting, multiple"), "KI14": (2, "real", 1, "fatigue pitting, multiple"),
    "KI16": (2, "real", 3, "fatigue pitting, single"), "KI17": (2, "real", 1, "fatigue pitting, repetitive"),
    "KI18": (2, "real", 2, "fatigue pitting, single"), "KI21": (2, "real", 1, "fatigue pitting, single"),
    # compound damage (IR+OR), excluded from training; dominant damage as in Lessmeier et al. (2016), 7.4
    "KB23": (2, "real-compound", 2, "IR(+OR), dominant IR"), "KB24": (2, "real-compound", 3, "IR(+OR), dominant IR"),
    "KB27": (1, "real-compound", 1, "OR+IR indentations, dominant OR"),
}
COMPOUND = ["KB23", "KB24", "KB27"]
SINGLE = [b for b in BEARINGS if b not in COMPOUND]

# ---------------------------------------------------------------- split manifests (fixed before any modelling)
TEST_REGIME = "N09_M07_F10"
TEST_BEARINGS = ["K005", "K006", "KA07", "KI07", "KA16", "KI17"]
DEV_REGIMES = ["N15_M07_F10", "N15_M01_F10", "N15_M07_F04"]
DEV_BEARINGS = [b for b in SINGLE if b not in TEST_BEARINGS]
# three class- and origin-balanced bearing groups for the regime-and-bearing-disjoint inner CV
CV_GROUPS = [
    ["K001", "KA01", "KA06", "KA04", "KA30", "KI01", "KI04", "KI18"],
    ["K002", "KA03", "KA08", "KA15", "KI03", "KI08", "KI14"],
    ["K003", "K004", "KA05", "KA09", "KA22", "KI05", "KI16", "KI21"],
]
CV_FOLDS = [  # (validation regime, validation bearing group index)
    ("N15_M07_F10", 0), ("N15_M01_F10", 1), ("N15_M07_F04", 2),
]
# secondary manifest: other held-out regime and another disjoint bearing set (locked pipeline, no retuning)
SEC_TEST_REGIME = "N15_M01_F10"
SEC_TEST_BEARINGS = ["K003", "K004", "KA03", "KA22", "KI05", "KI21"]

SEEDS = [42, 43, 44, 45, 46]
PERMUTATION_SEED = 999
BOOTSTRAP_B = 1000
WIN = 4096
WIN_LONG = 16384
