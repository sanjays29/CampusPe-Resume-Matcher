"""Cross-platform reproduction script (Windows / macOS / Linux):  python run_all.py"""
import subprocess
import sys
import time

STEPS = [
    ("1 dataset generation", ["-m", "src.data_generation"]),
    ("2 feature extraction + training + model comparison", ["-m", "src.train"]),
    ("3 EDA", ["-m", "src.eda"]),
    ("4 feature experiments", ["-m", "src.experiments"]),
    ("5 evaluation", ["-m", "src.evaluation"]),
    ("6 error analysis", ["-m", "src.error_analysis"]),
    ("7 sanity checks", ["-m", "src.sanity_checks"]),
    ("8 unit tests", ["-m", "unittest", "discover", "-s", "tests", "-v"]),
]
for name, args in STEPS:
    print(f"\n===== {name} =====", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable] + args)
    if r.returncode != 0:
        sys.exit(f"STEP FAILED: {name}")
    print(f"----- done in {time.time() - t:.0f}s", flush=True)
print("\nALL STEPS COMPLETED")
