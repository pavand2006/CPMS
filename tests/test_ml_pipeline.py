"""Unit and regression tests for leakage-safe ML splitting, feature causality,
preprocessing isolation, metric calculation, and candidate directory safety.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.load import COLS, add_failure_label, load_test
from src.features.engineer import engineer_features as engineer_cmapss
from src.features.engineer import get_feature_columns as get_cmapss_features
from src.features.engineer_ai4i import engineer_features as engineer_ai4i
from src.features.engineer_ai4i import get_feature_columns as get_ai4i_features
from src.models.artifacts import ensure_writable_model_dir, resolve_model_dir, sha256_file
from src.models.evaluation import (
    compute_classification_metrics,
    compute_rul_metrics,
    evaluate_cmapss_test,
    nasa_asymmetric_score,
    split_ai4i_stratified,
    split_cmapss_by_unit,
)
from src.models.train_anomaly import train_isolation_forest as train_cmapss_iso
from src.models.train_anomaly_ai4i import train_isolation_forest as train_ai4i_iso
from src.models.optimize import (
    bootstrap_ci,
    compute_class_pos_weight,
    optimize_threshold_on_validation,
    write_freeze_manifest,
)
from src.models.explain import FallbackTreeExplainer, explainer_method, top_contributing_factors
from src.models.promote import (
    load_threshold_config,
    promote_candidate_bundles,
    verify_bundle_integrity,
)


def _synthetic_cmapss(n_units: int = 10, cycles_per_unit: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for uid in range(1, n_units + 1):
        for cyc in range(1, cycles_per_unit + 1):
            row = [uid, cyc, 0.0, 0.0, 100.0] + list(rng.normal(500.0 + cyc * 0.5, 1.0, 21))
            rows.append(row)
    df = pd.DataFrame(rows, columns=COLS)
    df["RUL"] = cycles_per_unit - df["time_in_cycles"]
    return add_failure_label(df, horizon=5)


def _synthetic_ai4i(n_rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    failures = np.zeros(n_rows, dtype=int)
    failures[:20] = 1
    rng.shuffle(failures)
    return pd.DataFrame({
        "UDI": np.arange(1, n_rows + 1),
        "Product ID": [f"M{i:05d}" for i in range(n_rows)],
        "Type": rng.choice(["L", "M", "H"], size=n_rows),
        "type": rng.choice(["L", "M", "H"], size=n_rows),
        "air_temp_k": rng.normal(300.0, 2.0, n_rows),
        "process_temp_k": rng.normal(310.0, 2.0, n_rows),
        "rotational_speed_rpm": rng.normal(1500.0, 100.0, n_rows),
        "torque_nm": rng.normal(40.0, 10.0, n_rows),
        "tool_wear_min": rng.uniform(0.0, 220.0, n_rows),
        "machine_failure": failures,
        "TWF": failures,
        "HDF": np.zeros(n_rows, dtype=int),
        "PWF": np.zeros(n_rows, dtype=int),
        "OSF": np.zeros(n_rows, dtype=int),
        "RNF": np.zeros(n_rows, dtype=int),
    })


def test_cmapss_engine_group_split_isolation_and_determinism():
    df = _synthetic_cmapss(n_units=10, cycles_per_unit=15)
    tr1, va1, info1 = split_cmapss_by_unit(df, test_size=0.2, seed=42)
    tr2, va2, info2 = split_cmapss_by_unit(df, test_size=0.2, seed=42)

    assert set(tr1["unit_number"]).isdisjoint(set(va1["unit_number"]))
    assert info1["train_units"] == info2["train_units"]
    assert info1["val_units"] == info2["val_units"]
    assert len(tr1) + len(va1) == len(df)


def test_ai4i_stratified_split_disjoint_and_deterministic():
    df = engineer_ai4i(_synthetic_ai4i(200))
    tr1, va1, te1, info1 = split_ai4i_stratified(df, seed=42)
    tr2, va2, te2, _ = split_ai4i_stratified(df, seed=42)

    assert set(tr1["UDI"]).isdisjoint(set(va1["UDI"]))
    assert set(tr1["UDI"]).isdisjoint(set(te1["UDI"]))
    assert set(va1["UDI"]).isdisjoint(set(te1["UDI"]))
    assert list(tr1["UDI"]) == list(tr2["UDI"])
    assert list(va1["UDI"]) == list(va2["UDI"])
    assert list(te1["UDI"]) == list(te2["UDI"])
    assert info1["train_positives"] > 0
    assert info1["val_positives"] > 0
    assert info1["test_positives"] > 0


def test_ai4i_target_leakage_prevention():
    df = engineer_ai4i(_synthetic_ai4i(40))
    cols = get_ai4i_features(df)
    forbidden = {"UDI", "Product ID", "Type", "machine_failure", "TWF", "HDF", "PWF", "OSF", "RNF"}
    assert forbidden.isdisjoint(set(cols))
    assert cols == [
        "air_temp_k",
        "process_temp_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
        "temp_diff_k",
        "power_w",
        "wear_torque_interaction",
        "type_H",
        "type_L",
        "type_M",
    ]


def test_cmapss_feature_ordering_and_causal_rolling():
    df_base = _synthetic_cmapss(n_units=2, cycles_per_unit=12)
    df_perturbed = df_base.copy()
    # Perturb future cycles (> 5) for unit 1; cycles <= 5 must remain identical
    mask = (df_perturbed["unit_number"] == 1) & (df_perturbed["time_in_cycles"] > 5)
    df_perturbed.loc[mask, "sensor_2"] += 999.0

    feat_base = engineer_cmapss(df_base, window=5)
    feat_pert = engineer_cmapss(df_perturbed, window=5)
    cols_base = get_cmapss_features(feat_base)
    cols_pert = get_cmapss_features(feat_pert)
    assert cols_base == cols_pert

    early_base = feat_base[(feat_base["unit_number"] == 1) & (feat_base["time_in_cycles"] <= 5)][cols_base]
    early_pert = feat_pert[(feat_pert["unit_number"] == 1) & (feat_pert["time_in_cycles"] <= 5)][cols_pert]
    pd.testing.assert_frame_equal(early_base.reset_index(drop=True), early_pert.reset_index(drop=True))


def test_healthy_training_only_anomaly_fitting(tmp_path):
    df = _synthetic_cmapss(n_units=6, cycles_per_unit=12)
    feat_df = engineer_cmapss(df, window=4)
    fcols = get_cmapss_features(feat_df)
    train_df, val_df, _ = split_cmapss_by_unit(feat_df, test_size=0.33, seed=42)

    # Inject extreme values into val_df; scaler & IsoForest must ignore val_df during fit
    val_extreme = val_df.copy()
    val_extreme[fcols] = val_extreme[fcols] + 1e6

    _, scaler_clean, out_clean = train_cmapss_iso(
        train_df, fcols, model_dir=tmp_path / "clean", val_df=val_df
    )
    _, scaler_ext, out_ext = train_cmapss_iso(
        train_df, fcols, model_dir=tmp_path / "ext", val_df=val_extreme
    )

    np.testing.assert_allclose(scaler_clean.mean_, scaler_ext.mean_)
    assert out_clean.attrs["eval_metrics"]["healthy_train_rows"] == out_ext.attrs["eval_metrics"]["healthy_train_rows"]
    assert out_clean.attrs["eval_metrics"]["eval_split"] == "validation"

    ai = engineer_ai4i(_synthetic_ai4i(120))
    ai_cols = get_ai4i_features(ai)
    tr_ai, va_ai, _, _ = split_ai4i_stratified(ai, seed=42)
    _, _, ai_out = train_ai4i_iso(tr_ai, ai_cols, model_dir=tmp_path / "ai", val_df=va_ai)
    expected_healthy = int((tr_ai["machine_failure"] == 0).sum())
    assert ai_out.attrs["eval_metrics"]["healthy_train_rows"] == expected_healthy
    assert ai_out.attrs["eval_metrics"]["eval_rows"] == len(va_ai)


def test_nasa_test_rul_alignment_and_evaluate_cmapss_test(tmp_path):
    raw = _synthetic_cmapss(n_units=3, cycles_per_unit=10)[COLS]
    test_path = tmp_path / "test_FD001.txt"
    rul_path = tmp_path / "RUL_FD001.txt"
    raw.to_csv(test_path, sep=" ", header=False, index=False)
    pd.Series([15, 25, 140]).to_csv(rul_path, header=False, index=False)

    loaded = add_failure_label(load_test(test_path, rul_path), horizon=30)
    term_ruls = loaded.groupby("unit_number")["RUL"].last().to_dict()
    assert term_ruls == {1: 15, 2: 25, 3: 140}

    feat = engineer_cmapss(loaded, window=4)
    fcols = get_cmapss_features(feat)

    class _DummyClf:
        def predict(self, X):
            return np.ones(len(X), dtype=int)

        def predict_proba(self, X):
            return np.column_stack([np.full(len(X), 0.1), np.full(len(X), 0.9)])

    class _DummyRul:
        def predict(self, X):
            return np.full(len(X), 20.0)

    class _DummyScaler:
        def transform(self, X):
            return X.to_numpy()

    class _DummyIso:
        def predict(self, X):
            return np.ones(len(X), dtype=int)

        def decision_function(self, X):
            return np.full(len(X), 0.1)

    res = evaluate_cmapss_test(
        _DummyClf(), _DummyRul(), _DummyIso(), _DummyScaler(), fcols, feat, rul_cap=130
    )
    assert res["test_units"] == 3
    # Terminal true RULs: uncapped [15, 25, 140] vs capped [15, 25, 130], pred 20 -> MAE differs
    assert res["rul_terminal_uncapped"]["mae"] != res["rul_terminal_capped_130"]["mae"]


def test_metric_calculation_correctness():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.6, 0.4, 0.9])
    m = compute_classification_metrics(y_true, y_pred, y_prob)
    assert m["confusion_matrix"] == [[1, 1], [1, 1]]
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5
    assert m["false_positive_rate"] == 0.5

    # Late prediction (+5) must be penalized more than early prediction (-5)
    early = nasa_asymmetric_score(np.array([50.0]), np.array([45.0]))
    late = nasa_asymmetric_score(np.array([50.0]), np.array([55.0]))
    assert late > early
    rul_m = compute_rul_metrics(np.array([50.0, 60.0]), np.array([45.0, 65.0]))
    assert rul_m["mae"] == 5.0


def test_candidate_artifact_dir_isolation_and_overwrite_guard(tmp_path):
    cand_cm = resolve_model_dir("runtime_artifacts/candidates/stage05a/models", "NONEXISTENT_VAR")
    orig_cm = resolve_model_dir("models", "NONEXISTENT_VAR")
    assert cand_cm != orig_cm

    pop_dir = tmp_path / "populated"
    pop_dir.mkdir()
    (pop_dir / "failure_classifier.joblib").write_bytes(b"stub")
    with pytest.raises(FileExistsError):
        ensure_writable_model_dir(pop_dir, allow_overwrite=False)


def test_stage05a_candidate_artifacts_checksum_verified_if_present():
    cand_dirs = [
        Path("runtime_artifacts/candidates/stage05a/models"),
        Path("runtime_artifacts/candidates/stage05a/models_ai4i"),
    ]
    for d in cand_dirs:
        meta_file = d / "training_metadata.json"
        if not meta_file.exists():
            pytest.skip(f"Candidate artifacts not generated at {d}")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        for fname, info in meta["artifacts"].items():
            assert sha256_file(d / fname) == info["sha256"]
            if fname.endswith(".joblib"):
                joblib.load(d / fname)


def test_training_only_class_weight_and_threshold_selection():
    y_tr = np.array([0, 0, 0, 0, 1])
    assert compute_class_pos_weight(y_tr) == pytest.approx(4.0)

    y_val = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probs = np.array([0.1, 0.2, 0.6, 0.65, 0.72, 0.75, 0.8, 0.9])
    res = optimize_threshold_on_validation(y_val, probs, min_f1_gain=0.005)
    assert res["selected_threshold"] == 0.7
    assert res["selected_metrics"]["f1"] == 1.0

    # When no threshold beats default by min_f1_gain, retain 0.50
    probs_tie = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    res_tie = optimize_threshold_on_validation(y_val, probs_tie, min_f1_gain=0.005)
    assert res_tie["selected_threshold"] == 0.5


def test_freeze_manifest_and_bootstrap_ci(tmp_path):
    (tmp_path / "dummy.joblib").write_bytes(b"artifact")
    manifest_path = write_freeze_manifest(
        tmp_path,
        dataset_name="test",
        selection_summary={"selected_classifier": "baseline_xgboost"},
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "dummy.joblib" in manifest["frozen_artifacts"]
    assert manifest["frozen_artifacts"]["dummy.joblib"]["sha256"] == sha256_file(tmp_path / "dummy.joblib")

    df = pd.DataFrame({"unit_number": [1, 1, 2, 2, 3, 3], "val": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    ci = bootstrap_ci(df, lambda d: float(d["val"].mean()), group_col="unit_number", n_bootstrap=50, seed=42)
    assert ci["ci_95_low"] <= ci["mean"] <= ci["ci_95_high"]
    assert ci["resampling_unit"] == "unit_number"


def test_stage05b_frozen_candidates_checksum_verified_if_present():
    cand_dirs = [
        Path("runtime_artifacts/candidates/stage05b/models"),
        Path("runtime_artifacts/candidates/stage05b/models_ai4i"),
    ]
    for d in cand_dirs:
        manifest_file = d / "freeze_manifest.json"
        if not manifest_file.exists():
            pytest.skip(f"Stage 05B artifacts not generated at {d}")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        for fname, info in manifest["frozen_artifacts"].items():
            assert sha256_file(d / fname) == info["sha256"]
            if fname.endswith(".joblib"):
                joblib.load(d / fname)


def test_threshold_config_validation_and_legacy_fallback(tmp_path):
    # Legacy dir without freeze_manifest uses 0.50 compatibility default
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    res = load_threshold_config(legacy)
    assert res["selected_threshold"] == 0.5
    assert res["source"] == "legacy_compatibility_default"

    # Frozen dir without threshold_config.json must fail
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "freeze_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_threshold_config(frozen)

    # Invalid threshold values must fail
    for bad in [{"selected_threshold": 1.5}, {"selected_threshold": True}, {"selected_threshold": "0.5"}]:
        (frozen / "threshold_config.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            load_threshold_config(frozen)

    (frozen / "threshold_config.json").write_text(json.dumps({"selected_threshold": 0.7}), encoding="utf-8")
    assert load_threshold_config(frozen)["selected_threshold"] == 0.7


def test_shap_output_formats_and_fallback_distinction():
    X = pd.DataFrame([{"a": 1.0, "b": 2.0, "c": 3.0}])

    class _ListExp:
        def shap_values(self, _x):
            return [np.array([[-0.1, -0.2, -0.3]]), np.array([[0.1, 0.5, -0.3]])]

    class _3DExp:
        def shap_values(self, _x):
            return np.array([[[0.0, 0.2], [0.0, -0.9], [0.0, 0.1]]])

    f_list = top_contributing_factors(_ListExp(), X, top_n=3)
    assert f_list[0]["feature"] == "b" and f_list[0]["shap_value"] == 0.5
    assert f_list[0]["method"] == "shap_tree_explainer"

    f_3d = top_contributing_factors(_3DExp(), X, top_n=3)
    assert f_3d[0]["feature"] == "b" and f_3d[0]["shap_value"] == -0.9

    class _DummyModel:
        classes_ = np.array([0, 1])
        feature_importances_ = np.array([0.1, 0.7, 0.2])

        def predict_proba(self, _x):
            return np.array([[0.2, 0.8]])

    fb = FallbackTreeExplainer(_DummyModel())
    assert explainer_method(fb) == "fallback_feature_importance"
    f_fb = top_contributing_factors(fb, X, top_n=3)
    assert f_fb[0]["method"] == "fallback_feature_importance"


def test_local_promotion_and_rollback_on_failure(tmp_path):
    cm_cand = Path("runtime_artifacts/candidates/stage05b/models")
    ai_cand = Path("runtime_artifacts/candidates/stage05b/models_ai4i")
    if not (cm_cand / "freeze_manifest.json").exists() or not (ai_cand / "freeze_manifest.json").exists():
        pytest.skip("Stage 05B candidates required for promotion/rollback test")

    srv_cm = tmp_path / "srv_cm"
    srv_ai = tmp_path / "srv_ai"
    srv_cm.mkdir()
    srv_ai.mkdir()
    (srv_cm / "sentinel.txt").write_text("old_cm", encoding="utf-8")
    (srv_ai / "sentinel.txt").write_text("old_ai", encoding="utf-8")
    bak_root = tmp_path / "backups"

    # Simulated failure must roll back both directories to sentinel state
    with pytest.raises(RuntimeError):
        promote_candidate_bundles(
            cmapss_candidate=cm_cand,
            ai4i_candidate=ai_cand,
            serving_cmapss=srv_cm,
            serving_ai4i=srv_ai,
            backup_root=bak_root,
            simulate_failure_after_first=True,
        )
    assert (srv_cm / "sentinel.txt").read_text() == "old_cm"
    assert (srv_ai / "sentinel.txt").read_text() == "old_ai"

    # Successful promotion must verify checksums and preserve backup
    res = promote_candidate_bundles(
        cmapss_candidate=cm_cand,
        ai4i_candidate=ai_cand,
        serving_cmapss=srv_cm,
        serving_ai4i=srv_ai,
        backup_root=bak_root,
    )
    assert verify_bundle_integrity(srv_cm, require_freeze_manifest=True)["verified"] is True
    assert verify_bundle_integrity(srv_ai, require_freeze_manifest=True)["verified"] is True
    assert Path(res["backup_dir"]).exists()
