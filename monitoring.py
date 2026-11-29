"""Lightweight drift monitoring: Population Stability Index (PSI) per feature + simple health rates.
PSI < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift (common rule of thumb)."""
import numpy as np
import pandas as pd


def psi(reference, current, bins=10) -> float:
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant / binary feature
        edges = np.unique(np.concatenate([ref, cur]))
        edges = np.append(edges, edges[-1] + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-4
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(ref_features: pd.DataFrame, new_features: pd.DataFrame) -> pd.DataFrame:
    rows = [{"feature": c, "psi": round(psi(ref_features[c], new_features[c]), 4)} for c in ref_features.columns]
    out = pd.DataFrame(rows).sort_values("psi", ascending=False)
    out["status"] = np.where(out.psi > 0.25, "MAJOR", np.where(out.psi > 0.1, "moderate", "ok"))
    return out


def health_rates(features: pd.DataFrame) -> dict:
    """Operational signals to log on every batch of live predictions."""
    return {"resume_experience_missing_rate": float(1 - features.exp_known.mean()),
            "resume_education_missing_rate": float(1 - features.edu_known.mean()),
            "jd_without_mandatory_skills_rate": float((features.mand_n == 0).mean()),
            "unseen_requirement_rate": float((features.unk_mand_n > 0).mean()),
            "resume_without_recognised_skills_rate": float((features.n_resume_skills == 0).mean())}
