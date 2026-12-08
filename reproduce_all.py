"""One command that reproduces the main comparison from the downloaded archives.

    python reproduce_all.py            (expects data/raw/*.rar, see README.md)

Steps: extract -> audit + cache -> features (4096 and 16384) -> manifests -> unit tests
       -> tuning (inner CV) -> final test -> secondary manifest -> extra checks -> analysis / figures
"""
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SEVEN_ZIP = os.environ.get("SEVEN_ZIP", r"C:\Program Files\7-Zip\7z.exe")


def run(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    raw = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "*.rar")))
    assert len(raw) == 32, f"expected 32 archives in data/raw, found {len(raw)} (see README.md)"
    out = os.path.join(ROOT, "data", "extracted")
    if len(glob.glob(os.path.join(out, "*", "*.mat"))) < 2560:
        for r in raw:
            subprocess.run([SEVEN_ZIP, "x", "-y", f"-o{out}", r], check=True, stdout=subprocess.DEVNULL)
    run("-m", "src.data.audit_and_load")
    run("-m", "src.features.signal_features", "4096")
    run("-m", "src.features.signal_features", "16384")
    run("-m", "src.data.splits")
    run("-m", "unittest", "discover", "-s", "tests", "-v")
    for stage in ("tune", "final", "secondary", "extra"):
        run("-m", "src.run_experiments", stage)
    run("-m", "src.eval.analyse")


if __name__ == "__main__":
    main()
