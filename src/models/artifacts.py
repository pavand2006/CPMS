"""Shared helpers for model output directory resolution, overwrite safety,
and reproducible training provenance metadata.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_model_dir(
    default_rel: str,
    env_var: str,
    cli_dir: Optional[str | Path] = None,
) -> Path:
    """Resolve a model directory from CLI arg > env var > default relative path."""
    raw = str(cli_dir) if cli_dir is not None else os.environ.get(env_var, default_rel)
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def ensure_writable_model_dir(
    target_dir: Path,
    *,
    allow_overwrite: bool = False,
    expected_files: Optional[list[str]] = None,
) -> Path:
    """Create `target_dir` and refuse to overwrite populated artifacts unless authorized."""
    target_dir = Path(target_dir).resolve()
    if target_dir.exists() and not allow_overwrite:
        if expected_files:
            existing = [name for name in expected_files if (target_dir / name).exists()]
        else:
            existing = [
                p.name
                for p in target_dir.iterdir()
                if p.is_file() and (p.suffix == ".joblib" or p.name in {"classifier_leaderboard.csv", "training_metadata.json"})
            ]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing artifacts in {target_dir}: {existing}. "
                "Specify an isolated --output-dir or pass --overwrite / allow_overwrite=True."
            )
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_provenance(repo_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Return current Git commit hash and dirty state without modifying anything."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return {"git_commit": commit, "git_dirty": bool(status)}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": None}


def get_library_versions() -> dict[str, Optional[str]]:
    """Collect installed versions of ML and serialization libraries."""
    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "xgboost",
        "lightgbm",
        "shap",
        "joblib",
    ]
    versions: dict[str, Optional[str]] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def write_training_metadata(
    output_dir: Path,
    *,
    dataset_name: str,
    dataset_paths: list[Path],
    training_parameters: dict[str, Any],
    random_seeds: dict[str, int],
    feature_names: list[str],
    split_methodology: str,
    selected_classifier: str,
    evaluation_metrics: dict[str, Any],
    evaluation_notes: list[str],
    training_duration_seconds: Optional[float] = None,
    split_info: Optional[dict[str, Any]] = None,
    test_evaluation_status: str = "reserved",
) -> Path:
    """Write machine-readable `training_metadata.json` with artifact SHA-256 checksums."""
    output_dir = Path(output_dir).resolve()
    dataset_info = []
    for dp in dataset_paths:
        dp_resolved = Path(dp).resolve()
        dataset_info.append({
            "path": str(dp_resolved.relative_to(PROJECT_ROOT))
            if dp_resolved.is_relative_to(PROJECT_ROOT)
            else str(dp_resolved),
            "size_bytes": dp_resolved.stat().st_size,
            "sha256": sha256_file(dp_resolved),
        })

    artifact_info = {}
    for art in sorted(output_dir.iterdir()):
        if art.is_file() and art.name != "training_metadata.json":
            artifact_info[art.name] = {
                "size_bytes": art.stat().st_size,
                "sha256": sha256_file(art),
            }

    git_info = get_git_provenance()
    payload = {
        "dataset_name": dataset_name,
        "dataset_files": dataset_info,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "dependencies": get_library_versions(),
        "training_parameters": training_parameters,
        "random_seeds": random_seeds,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "split_methodology": split_methodology,
        "split_info": split_info,
        "selected_classifier": selected_classifier,
        "training_duration_seconds": training_duration_seconds,
        "test_evaluation_status": test_evaluation_status,
        "evaluation_metrics": evaluation_metrics,
        "evaluation_notes": evaluation_notes,
        "git_commit": git_info["git_commit"],
        "git_dirty": git_info["git_dirty"],
        "artifacts": artifact_info,
    }

    meta_path = output_dir / "training_metadata.json"
    meta_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return meta_path
