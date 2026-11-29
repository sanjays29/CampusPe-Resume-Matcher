"""Loading / rebuilding the trained model bundle in a version-safe way.

Pickled scikit-learn / NumPy objects are only guaranteed to load with the library versions that wrote them.
So `load_bundle()` checks the versions recorded at training time; if loading fails or the versions differ it
*rebuilds* the bundle deterministically from `dataset/resume_jd_pairs.csv` using the selected model and
hyper-parameters stored in `models/model_info.json` (about 20-40 s, no grid search). The bundle contains only plain
Python / NumPy / scikit-learn objects (no pandas objects), because pandas pickles are not portable across 2.x / 3.x.
"""
import json
import warnings

import joblib
import numpy as np
import sklearn

from .config import MODELS_DIR

BUNDLE_PATH = MODELS_DIR / "matcher_bundle.joblib"
INFO_PATH = MODELS_DIR / "model_info.json"


def runtime_versions() -> dict:
    return {"sklearn": sklearn.__version__, "numpy": np.__version__}


def _compatible(meta: dict) -> bool:
    cur = runtime_versions()
    return (meta.get("sklearn") == cur["sklearn"]
            and str(meta.get("numpy", "")).split(".")[0] == cur["numpy"].split(".")[0])


def rebuild_bundle(save_path=BUNDLE_PATH, verbose=True):
    """Re-fit the SELECTED model with its stored best hyper-parameters on the TRAIN split (deterministic, seed 42)."""
    from sklearn.base import clone
    from .config import LABELS, SEED
    from .feature_extraction import FEATURE_NAMES, FeatureExtractor
    from .train import candidate_models, load_or_make_data
    info = json.load(open(INFO_PATH))
    if verbose:
        print(f"[model_io] rebuilding '{info['selected']}' with {info['best_params']} for sklearn {sklearn.__version__} ...")
    df = load_or_make_data()
    tr = df[df.split == "train"]
    fe = FeatureExtractor().fit(list(tr.resume_text.unique()) + list(tr.jd_text.unique()))
    X = fe.transform(tr.resume_text, tr.jd_text)
    est = clone(candidate_models()[info["selected"]][0]).set_params(**info["best_params"]).fit(X, tr.label_id.values)
    bundle = {"feature_extractor": fe, "model": est, "model_name": info["selected"], "feature_names": FEATURE_NAMES,
              "labels": LABELS, "baseline_thresholds": tuple(info["baseline_thresholds"]),
              "feature_reference": {k: float(v) for k, v in X.median().items()},
              "meta": {**info["meta"], **runtime_versions(), "rebuilt_at_runtime": True, "seed": SEED}}
    if save_path is not None:
        try:
            joblib.dump(bundle, save_path, compress=3)
        except OSError:
            pass  # read-only location: keep the in-memory bundle
    return bundle


def load_bundle(path=None, allow_rebuild=True):
    path = path or BUNDLE_PATH
    bundle, reason = None, None
    try:
        bundle = joblib.load(path)
        if not _compatible(bundle.get("meta", {})):
            reason = f"saved with {bundle['meta'].get('sklearn')}/numpy {bundle['meta'].get('numpy')}, running {runtime_versions()}"
            bundle = None
    except Exception as e:  # pickle written by another library version, missing file, ...
        reason = f"{type(e).__name__}: {e}"
    if bundle is None:
        if not allow_rebuild:
            raise RuntimeError(f"Model bundle not loadable ({reason}) and rebuilding is disabled.")
        warnings.warn(f"Saved model not loadable here ({reason}); rebuilding it from dataset/ (deterministic, ~30 s).")
        bundle = rebuild_bundle(save_path=path)
    return bundle
