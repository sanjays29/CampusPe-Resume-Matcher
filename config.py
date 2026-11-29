"""Central configuration: paths, random seed, label names."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
VIS_DIR = REPORTS_DIR / "visualizations"
EXP_DIR = REPORTS_DIR / "experiment_results"

SEED = 42
LABELS = ["Unsuitable", "Partially Suitable", "Suitable"]  # ordinal: index = class id
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
REF_YEAR = 2026  # reference "today" used when the dataset was generated

for _d in (DATASET_DIR, MODELS_DIR, VIS_DIR, EXP_DIR):
    _d.mkdir(parents=True, exist_ok=True)
