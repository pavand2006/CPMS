"""Safe local model bundle validation, threshold loading, promotion, and rollback.

CLI usage:
    python -m src.models.promote
    python -m src.models.promote --rollback runtime_artifacts/backups/<timestamp>
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import pandas as pd

from src.models.artifacts import PROJECT_ROOT, sha256_file
from src.models.explain import build_explainer, top_contributing_factors

DEFAULT_CMAPSS_CANDIDATE = PROJECT_ROOT / "runtime_artifacts" / "candidates" / "stage05b" / "models"
DEFAULT_AI4I_CANDIDATE = PROJECT_ROOT / "runtime_artifacts" / "candidates" / "stage05b" / "models_ai4i"
DEFAULT_CMAPSS_SERVING = PROJECT_ROOT / "runtime_artifacts" / "models"
DEFAULT_AI4I_SERVING = PROJECT_ROOT / "runtime_artifacts" / "models_ai4i"
DEFAULT_BACKUP_ROOT = PROJECT_ROOT / "runtime_artifacts" / "backups"


def load_threshold_config(model_dir: Path) -> dict[str, Any]:
    """Load and validate `threshold_config.json` from `model_dir`.

    - Legacy bundles (without `freeze_manifest.json` / `independent_test_report.json`)
      may omit `threshold_config.json` and use compatibility default 0.50.
    - Stage 05B+ frozen bundles MUST have a valid `threshold_config.json`.
    """
    model_dir = Path(model_dir)
    thr_path = model_dir / "threshold_config.json"
    is_frozen_bundle = (model_dir / "freeze_manifest.json").exists() or (
        model_dir / "independent_test_report.json"
    ).exists()

    if not thr_path.exists():
        if is_frozen_bundle:
            raise FileNotFoundError(
                f"Required threshold_config.json missing in frozen bundle: {model_dir.name}"
            )
        return {
            "selected_threshold": 0.5,
            "default_threshold": 0.5,
            "source": "legacy_compatibility_default",
            "reason": "threshold_config.json absent in legacy serving bundle; using 0.50.",
        }

    data = json.loads(thr_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "selected_threshold" not in data:
        raise ValueError("threshold_config.json must contain 'selected_threshold'.")
    raw_thr = data["selected_threshold"]
    if isinstance(raw_thr, bool) or not isinstance(raw_thr, (int, float)):
        raise ValueError(f"Invalid threshold type: {type(raw_thr).__name__}")
    thr = float(raw_thr)
    if not math.isfinite(thr) or not (0.0 < thr < 1.0):
        raise ValueError(f"Classification threshold must be finite and in (0, 1), got {thr}.")

    return {
        "selected_threshold": thr,
        "default_threshold": float(data.get("default_threshold", 0.5)),
        "source": "threshold_config.json",
        "selected_model": data.get("selected_model"),
        "selection_criterion": data.get("selection_criterion"),
        "reason": data.get("reason"),
    }


def verify_bundle_integrity(model_dir: Path, *, require_freeze_manifest: bool = False) -> dict[str, Any]:
    """Verify artifact checksums against `freeze_manifest.json` or `training_metadata.json`."""
    model_dir = Path(model_dir)
    manifest_path = model_dir / "freeze_manifest.json"
    meta_path = model_dir / "training_metadata.json"

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for fname, info in manifest.get("frozen_artifacts", {}).items():
            fpath = model_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Missing frozen artifact: {fname}")
            if sha256_file(fpath) != info["sha256"]:
                raise ValueError(f"Checksum mismatch for frozen artifact: {fname}")
        clf_hash = manifest["frozen_artifacts"]["failure_classifier.joblib"]["sha256"][:8]
        return {
            "verified": True,
            "source": "freeze_manifest.json",
            "model_version": f"stage05b-{clf_hash}",
            "frozen_at_utc": manifest.get("frozen_at_utc"),
            "selection_summary": manifest.get("selection_summary"),
        }

    if require_freeze_manifest:
        raise FileNotFoundError(f"freeze_manifest.json is required for promotion in {model_dir}")

    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for fname, info in meta.get("artifacts", {}).items():
            fpath = model_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Missing metadata artifact: {fname}")
            if sha256_file(fpath) != info["sha256"]:
                raise ValueError(f"Checksum mismatch for artifact: {fname}")
        clf_hash = meta["artifacts"]["failure_classifier.joblib"]["sha256"][:8]
        return {
            "verified": True,
            "source": "training_metadata.json",
            "model_version": f"baseline-{clf_hash}",
        }

    return {"verified": False, "source": "none", "model_version": "untracked-legacy"}


def load_public_bundle_metadata(model_dir: Path) -> dict[str, Any]:
    """Load non-sensitive metadata/metrics for `/models/info` (no local paths)."""
    model_dir = Path(model_dir)
    out: dict[str, Any] = {}

    for key, fname in [
        ("validation_comparison", "validation_comparison.json"),
        ("independent_test_metrics", "independent_test_report.json"),
    ]:
        p = model_dir / fname
        if p.exists():
            out[key] = json.loads(p.read_text(encoding="utf-8"))

    meta_p = model_dir / "training_metadata.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        out["training_metadata"] = {
            "dataset_name": meta.get("dataset_name"),
            "trained_at_utc": meta.get("trained_at_utc"),
            "python_version": meta.get("python_version"),
            "dependencies": meta.get("dependencies"),
            "split_methodology": meta.get("split_methodology"),
            "selected_classifier": meta.get("selected_classifier"),
            "training_duration_seconds": meta.get("training_duration_seconds"),
            "test_evaluation_status": meta.get("test_evaluation_status"),
            "git_commit": meta.get("git_commit"),
            "evaluation_notes": meta.get("evaluation_notes"),
        }
    return out


def validate_candidate_bundle(candidate_dir: Path, *, expect_rul: bool) -> dict[str, Any]:
    """Validate checksums, threshold config, and smoke-load all artifacts in `candidate_dir`."""
    candidate_dir = Path(candidate_dir).resolve()
    integrity = verify_bundle_integrity(candidate_dir, require_freeze_manifest=True)
    thr_cfg = load_threshold_config(candidate_dir)

    clf = joblib.load(candidate_dir / "failure_classifier.joblib")
    feats = joblib.load(candidate_dir / "failure_classifier_features.joblib")
    iso = joblib.load(candidate_dir / "anomaly_detector.joblib")
    scaler = joblib.load(candidate_dir / "anomaly_scaler.joblib")
    iso_feats = joblib.load(candidate_dir / "anomaly_features.joblib")
    if feats != iso_feats:
        raise ValueError("Classifier and anomaly feature schemas do not match.")

    if expect_rul:
        rul = joblib.load(candidate_dir / "rul_regressor.joblib")
        rul_feats = joblib.load(candidate_dir / "rul_regressor_features.joblib")
        if feats != rul_feats:
            raise ValueError("Classifier and RUL feature schemas do not match.")
    else:
        rul = None

    exp = build_explainer(candidate_dir / "failure_classifier.joblib")
    X = pd.DataFrame([{f: 1.0 for f in feats}])
    _ = float(clf.predict_proba(X)[0, 1])
    _ = float(iso.decision_function(scaler.transform(X[iso_feats]))[0])
    if rul is not None:
        _ = float(rul.predict(X)[0])
    _ = top_contributing_factors(exp, X, top_n=4)

    return {"integrity": integrity, "threshold": thr_cfg, "classifier_type": type(clf).__name__}


def _copy_dir_contents(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def rollback_serving_bundles(
    backup_dir: Path,
    serving_cmapss: Path = DEFAULT_CMAPSS_SERVING,
    serving_ai4i: Path = DEFAULT_AI4I_SERVING,
) -> None:
    """Restore both serving directories from a versioned rollback backup."""
    backup_dir = Path(backup_dir).resolve()
    bak_cm = backup_dir / "models"
    bak_ai = backup_dir / "models_ai4i"
    if not bak_cm.exists() or not bak_ai.exists():
        raise FileNotFoundError(f"Incomplete rollback backup at {backup_dir}")
    _copy_dir_contents(bak_cm, Path(serving_cmapss).resolve())
    _copy_dir_contents(bak_ai, Path(serving_ai4i).resolve())


def promote_candidate_bundles(
    *,
    cmapss_candidate: Path = DEFAULT_CMAPSS_CANDIDATE,
    ai4i_candidate: Path = DEFAULT_AI4I_CANDIDATE,
    serving_cmapss: Path = DEFAULT_CMAPSS_SERVING,
    serving_ai4i: Path = DEFAULT_AI4I_SERVING,
    backup_root: Path = DEFAULT_BACKUP_ROOT,
    simulate_failure_after_first: bool = False,
) -> dict[str, Any]:
    """Validate, back up, stage, and atomically promote both model families."""
    cmapss_candidate = Path(cmapss_candidate).resolve()
    ai4i_candidate = Path(ai4i_candidate).resolve()
    serving_cmapss = Path(serving_cmapss).resolve()
    serving_ai4i = Path(serving_ai4i).resolve()
    backup_root = Path(backup_root).resolve()

    # 1. Validate both candidates
    cm_val = validate_candidate_bundle(cmapss_candidate, expect_rul=True)
    ai_val = validate_candidate_bundle(ai4i_candidate, expect_rul=False)

    # 2. Versioned backup of current serving directories
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = backup_root / ts
    backup_dir.mkdir(parents=True, exist_ok=True)
    if serving_cmapss.exists():
        _copy_dir_contents(serving_cmapss, backup_dir / "models")
    if serving_ai4i.exists():
        _copy_dir_contents(serving_ai4i, backup_dir / "models_ai4i")

    # 3. Stage in temporary directories and verify staged checksums
    staging_dir = backup_root / f".staging_{ts}"
    try:
        staged_cm = staging_dir / "models"
        staged_ai = staging_dir / "models_ai4i"
        _copy_dir_contents(cmapss_candidate, staged_cm)
        _copy_dir_contents(ai4i_candidate, staged_ai)
        verify_bundle_integrity(staged_cm, require_freeze_manifest=True)
        verify_bundle_integrity(staged_ai, require_freeze_manifest=True)

        # 4. Coordinated replacement with automatic rollback on failure
        _copy_dir_contents(staged_cm, serving_cmapss)
        if simulate_failure_after_first:
            raise RuntimeError("Simulated promotion failure after first model family.")
        _copy_dir_contents(staged_ai, serving_ai4i)
    except Exception:
        rollback_serving_bundles(backup_dir, serving_cmapss, serving_ai4i)
        raise
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return {
        "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
        "backup_dir": str(backup_dir),
        "cmapss": cm_val,
        "ai4i": ai_val,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote or rollback CPMS serving models.")
    parser.add_argument("--rollback", type=str, default=None, help="Backup directory to restore.")
    args = parser.parse_args()

    if args.rollback:
        rollback_serving_bundles(Path(args.rollback))
        print(f"Rolled back serving models from {args.rollback}")
        return

    res = promote_candidate_bundles()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
