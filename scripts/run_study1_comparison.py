"""Step 2 of the pipeline: Rashomon comparison + synthetic profiles for Study 1.

Usage (from repo root):  python scripts/run_study1_comparison.py
Needs data/study1/data_clean.csv and data/study1/rfe_features.txt (both included).
Writes models/study1/ and outputs/study1/. The app also runs this automatically
the first time it starts on a new computer.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rashomon.build import build_all  # noqa: E402

t0 = time.time()
build_all()
print("Done in %.0f s" % (time.time() - t0))
