"""Lightweight, low-memory model bundle rebuilder for production environments.

Used automatically when the prebuilt model_bundle.joblib is missing or was
serialized under an incompatible NumPy / scikit-learn version. Uses the tuned
hyperparameters already recorded in models/metrics.json (no CV grid search and
no plotting imports) so it runs in a few seconds within 512 MB RAM limits.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

from calibrator import _IsotonicCalibrator
from training.artifacts import build_model_bundle
from utils.clinical import ClinicalFeatureSanitizer
from utils.feature_contract import CATEGORICAL_FEATURES, FEATURE_ORDER, NUMERIC_FEATURES
from utils.modeling import PreprocessedProbabilityModel

RANDOM_STATE = 42
OPERATING_POINT = "balanced"
RECALL_FLOOR = 0.85
TARGET = "target"
FINALISTS = ("Logistic Regression", "Random Forest", "XGBoost", "Extra Trees")

DEFAULT_BEST_PARAMS: dict[str, dict[str, Any]] = {
    "Logistic Regression": {"C": 0.5, "penalty": "l1"},
    "Random Forest": {
        "n_estimators": 150,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "max_depth": 8,
    },
    "XGBoost": {
        "subsample": 0.7,
        "scale_pos_weight": 1.0,
        "reg_lambda": 5.0,
        "reg_alpha": 1.0,
        "n_estimators": 200,
        "min_child_weight": 20,
        "max_depth": 4,
        "learning_rate": 0.08,
        "colsample_bytree": 0.5,
    },
    "Extra Trees": {
        "n_estimators": 150,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "max_depth": 8,
    },
}


def _build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, NUMERIC_FEATURES),
            ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
        ]
    )


def _load_source_dataframe(base_dir: str) -> pd.DataFrame:
    excel_candidates = (
        os.path.join(base_dir, "cleaned_heart_dataset.xlsx"),
        os.path.join(base_dir, "patient_data_modified_below_95.xlsx"),
        os.path.join(base_dir, "data", "cleaned_data.xlsx"),
    )
    for path in excel_candidates:
        if os.path.exists(path):
            df = pd.read_excel(path)
            break
    else:
        csv_path = os.path.join(base_dir, "data", "cleaned_data.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                "No training dataset found to rebuild the model bundle."
            )
        df = pd.read_csv(csv_path)

    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]
    if "heart_rate_level" in df.columns:
        df = df.drop(columns=["heart_rate_level"])
    df = df.drop_duplicates().reset_index(drop=True)
    df = df[df[TARGET].isin([0, 1])].reset_index(drop=True)
    return df[FEATURE_ORDER + [TARGET]].copy()


def _load_saved_metrics_meta(model_dir: str) -> dict[str, Any]:
    metrics_path = os.path.join(model_dir, "metrics.json")
    if not os.path.exists(metrics_path):
        return {}
    try:
        with open(metrics_path, encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


def _evaluate(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    roc_auc: float | None = None,
    brier: float | None = None,
) -> dict[str, Any]:
    preds = probabilities >= threshold
    positives = y_true == 1
    tp = int(np.sum(preds & positives))
    fp = int(np.sum(preds & ~positives))
    fn = int(np.sum(~preds & positives))
    tn = int(np.sum(~preds & ~positives))

    total = tp + fp + fn + tn
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = sensitivity
    accuracy = (tp + tn) / total if total else 0.0
    balanced_accuracy = 0.5 * (sensitivity + specificity)
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
    if roc_auc is None:
        roc_auc = float(roc_auc_score(y_true, probabilities))
    if brier is None:
        brier = float(brier_score_loss(y_true, probabilities))

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy), 4),
        "balanced_accuracy": round(float(balanced_accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "brier_score": round(float(brier), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def _tune_threshold(probabilities: np.ndarray, y_true: np.ndarray) -> tuple[float, dict[str, Any], list[dict[str, Any]]]:
    roc_auc = float(roc_auc_score(y_true, probabilities))
    brier = float(brier_score_loss(y_true, probabilities))
    report: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    for threshold in np.linspace(0.05, 0.95, 181):
        entry = _evaluate(y_true, probabilities, float(threshold), roc_auc=roc_auc, brier=brier)
        p, r = entry["precision"], entry["recall"]
        entry["f2_score"] = round(float((5 * p * r) / (4 * p + r + 1e-9)), 4)
        report.append(entry)
        if r < RECALL_FLOOR:
            continue
        if best_entry is None or (entry["f2_score"], entry["specificity"], entry["recall"]) > (
            best_entry["f2_score"],
            best_entry["specificity"],
            best_entry["recall"],
        ):
            best_entry = entry

    if best_entry is None:
        best_entry = max(report, key=lambda item: (item["recall"], item.get("f2_score", 0)))
    return float(best_entry["threshold"]), best_entry, report


def _base_estimators() -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=4000, solver="liblinear", class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            random_state=RANDOM_STATE, class_weight="balanced", n_jobs=1
        ),
        "XGBoost": xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            tree_method="hist",
            n_jobs=1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            random_state=RANDOM_STATE, class_weight="balanced", n_jobs=1
        ),
    }


def rebuild_model_bundle(bundle_path: str) -> dict[str, Any]:
    """Rebuild model_bundle.joblib using the active runtime's libraries."""
    model_dir = os.path.dirname(bundle_path)
    base_dir = os.path.dirname(model_dir)
    os.makedirs(model_dir, exist_ok=True)

    df = _load_source_dataframe(base_dir)
    X = df[FEATURE_ORDER]
    y = df[TARGET]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    sanitizer = ClinicalFeatureSanitizer()
    train_clean = sanitizer.transform(X_train)
    val_clean = sanitizer.transform(X_val)
    test_clean = sanitizer.transform(X_test)

    train_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    saved_meta = _load_saved_metrics_meta(model_dir)
    saved_candidates = saved_meta.get("candidate_results", {})

    all_results: dict[str, dict[str, Any]] = {}
    for name, base_est in _base_estimators().items():
        preprocessor = _build_preprocessor()
        train_matrix = preprocessor.fit_transform(train_clean)
        val_matrix = preprocessor.transform(val_clean)
        test_matrix = preprocessor.transform(test_clean)

        raw_params = saved_candidates.get(name, {}).get("best_params") or {}
        params = {k.replace("clf__", ""): v for k, v in raw_params.items()}
        if not params:
            params = dict(DEFAULT_BEST_PARAMS[name])

        est = clone(base_est).set_params(**params)
        if name == "XGBoost":
            est.set_params(early_stopping_rounds=20)
            est.fit(
                train_matrix,
                y_train,
                sample_weight=train_weights,
                eval_set=[(val_matrix, y_val)],
                verbose=False,
            )
        else:
            est.fit(train_matrix, y_train, sample_weight=train_weights)

        cal_method = "isotonic"
        calibrator = _IsotonicCalibrator(estimator=est, method=cal_method)
        try:
            calibrator.fit(val_matrix, y_val)
        except ValueError:
            cal_method = "sigmoid"
            calibrator = _IsotonicCalibrator(estimator=est, method=cal_method)
            calibrator.fit(val_matrix, y_val)

        wrapped = PreprocessedProbabilityModel(preprocessor=preprocessor, calibrated_estimator=calibrator)
        val_probs = calibrator.predict_proba(val_matrix)[:, 1]
        test_probs = calibrator.predict_proba(test_matrix)[:, 1]
        threshold, val_metrics, threshold_report = _tune_threshold(val_probs, y_val.to_numpy())
        test_metrics = _evaluate(y_test.to_numpy(), test_probs, threshold)

        cand_meta = saved_candidates.get(name, {})
        all_results[name] = {
            "name": name,
            "sanitizer": sanitizer,
            "preprocessor": preprocessor,
            "fitted_estimator": est,
            "calibrated_model": wrapped,
            "calibration_method": cal_method,
            "threshold": threshold,
            "validation_metrics": val_metrics,
            "threshold_report": threshold_report,
            "test_metrics": test_metrics,
            "cv_auc_mean": cand_meta.get("cv_auc_mean", 0.0),
            "cv_auc_std": cand_meta.get("cv_auc_std", 0.0),
            "best_params": {f"clf__{k}": v for k, v in params.items()},
        }

    finalists = [all_results[name] for name in FINALISTS if name in all_results]
    selected = max(
        finalists,
        key=lambda res: (
            res["validation_metrics"].get("f2_score", res["validation_metrics"]["balanced_accuracy"]),
            res["validation_metrics"]["recall"],
            -res["validation_metrics"]["brier_score"],
        ),
    )

    model_version = saved_meta.get("model_version") or datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    bundle = build_model_bundle(
        selected_model_name=selected["name"],
        model_version=model_version,
        operating_point=OPERATING_POINT,
        recall_floor=RECALL_FLOOR,
        threshold=selected["threshold"],
        sanitizer=selected["sanitizer"],
        preprocessor=selected["preprocessor"],
        calibrated_model=selected["calibrated_model"],
        best_search_estimator=selected["fitted_estimator"],
        validation_metrics=selected["validation_metrics"],
        test_metrics=selected["test_metrics"],
        thresholds=selected["threshold_report"],
        candidates={
            name: {
                "cv_auc_mean": res["cv_auc_mean"],
                "cv_auc_std": res["cv_auc_std"],
                "best_params": res["best_params"],
                "calibration_method": res["calibration_method"],
                "threshold": res["threshold"],
                "validation_metrics": res["validation_metrics"],
                "test_metrics": res["test_metrics"],
                "calibrated_model": res["calibrated_model"],
            }
            for name, res in all_results.items()
        },
    )

    fd, tmp_path = tempfile.mkstemp(dir=model_dir, prefix=".bundle_", suffix=".joblib.tmp")
    os.close(fd)
    try:
        joblib.dump(bundle, tmp_path)
        os.replace(tmp_path, bundle_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return bundle
