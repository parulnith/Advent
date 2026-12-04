"""Unified model wrappers for TabPFN-4, TabPFN-3.5, XGBoost, and LightGBM."""

from __future__ import annotations

import os
import platform
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import RANDOM_SEED
from .cost import ensure_tabpfn_auth


@dataclass
class RunOutput:
    y_pred: np.ndarray
    y_proba: np.ndarray
    fit_time_s: float
    predict_time_s: float
    total_time_s: float
    hardware: str
    extra: dict[str, Any]


MODEL_MAX_ROWS: dict[str, int] = {
    "tabpfn_4": 10_000_000,
    "tabpfn_4_weighted": 10_000_000,
    "tabpfn_3_5": 1_000_000,
    "xgboost_default": 10_000_000,
    "xgboost_tuned": 10_000_000,
    "lightgbm_default": 10_000_000,
}

LOCAL_MODELS = ("xgboost_default", "xgboost_tuned", "lightgbm_default")
TABPFN_MODELS = ("tabpfn_4", "tabpfn_4_weighted", "tabpfn_3_5")
ALL_MODELS = LOCAL_MODELS + TABPFN_MODELS


def local_hardware_str() -> str:
    cpu = platform.processor() or platform.machine()
    cores = os.cpu_count() or 1
    return f"Local CPU ({cores} cores, {cpu})"


def _scatter_proba(
    proba_mapped: np.ndarray, present_classes: np.ndarray, n_total_classes: int
) -> np.ndarray:
    """Expand model probabilities over `present_classes` into full [N, n_total_classes] matrix."""
    proba_mapped = np.asarray(proba_mapped, dtype=np.float32)
    if proba_mapped.ndim == 1:
        # Edge case: binary/single-col output
        proba_mapped = np.column_stack([1.0 - proba_mapped, proba_mapped])
    full = np.zeros((proba_mapped.shape[0], n_total_classes), dtype=np.float32)
    full[:, present_classes] = proba_mapped
    return full


def _smooth_rare_weights(y_mapped: np.ndarray, max_weight: float = 25.0) -> np.ndarray:
    """Inverse-sqrt class weights clipped to [1, max_weight] to lift ultra-rare attacks safely."""
    counts = np.bincount(y_mapped)
    median_cnt = float(np.median(counts[counts > 0]))
    cls_w = np.ones(len(counts), dtype=np.float32)
    for c, cnt in enumerate(counts):
        if cnt > 0:
            cls_w[c] = float(np.clip(np.sqrt(median_cnt / cnt), 1.0, max_weight))
    return cls_w[y_mapped]


def fit_and_predict(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_total_classes: int,
    n_estimators_tabpfn: int | None = None,
) -> RunOutput:
    """Fit `model_name` on (X_train, y_train) and predict probabilities on X_test."""
    if model_name not in MODEL_MAX_ROWS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {ALL_MODELS}")

    present_classes, y_mapped = np.unique(y_train, return_inverse=True)
    y_mapped = y_mapped.astype(np.int32)
    n_present = len(present_classes)

    extra: dict[str, Any] = {"n_present_classes_in_train": int(n_present)}

    if model_name in ("xgboost_default", "xgboost_tuned"):
        from xgboost import XGBClassifier

        if model_name == "xgboost_default":
            clf = XGBClassifier(
                objective="multi:softprob",
                num_class=n_present,
                tree_method="hist",
                n_jobs=-1,
                random_state=RANDOM_SEED,
                eval_metric="mlogloss",
            )
        else:
            clf = XGBClassifier(
                objective="multi:softprob",
                num_class=n_present,
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                max_delta_step=1,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=2,
                tree_method="hist",
                n_jobs=-1,
                random_state=RANDOM_SEED,
                eval_metric="mlogloss",
            )

        t0 = time.perf_counter()
        clf.fit(X_train, y_mapped)
        t1 = time.perf_counter()
        proba_mapped = clf.predict_proba(X_test)
        t2 = time.perf_counter()

        y_proba = _scatter_proba(proba_mapped, present_classes, n_total_classes)
        y_pred = np.argmax(y_proba, axis=1).astype(np.int32)
        return RunOutput(
            y_pred=y_pred,
            y_proba=y_proba,
            fit_time_s=t1 - t0,
            predict_time_s=t2 - t1,
            total_time_s=t2 - t0,
            hardware=local_hardware_str(),
            extra=extra,
        )

    if model_name == "lightgbm_default":
        from lightgbm import LGBMClassifier

        clf = LGBMClassifier(
            objective="multiclass",
            num_class=n_present,
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=5,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=RANDOM_SEED,
            verbose=-1,
        )
        t0 = time.perf_counter()
        clf.fit(X_train, y_mapped)
        t1 = time.perf_counter()
        proba_mapped = clf.predict_proba(X_test)
        t2 = time.perf_counter()

        y_proba = _scatter_proba(proba_mapped, present_classes, n_total_classes)
        y_pred = np.argmax(y_proba, axis=1).astype(np.int32)
        return RunOutput(
            y_pred=y_pred,
            y_proba=y_proba,
            fit_time_s=t1 - t0,
            predict_time_s=t2 - t1,
            total_time_s=t2 - t0,
            hardware=local_hardware_str(),
            extra=extra,
        )

    # TabPFN hosted API models (TabPFN-4, TabPFN-4 weighted, TabPFN-3.5)
    import json
    import tabpfn_client
    from .config import RESULTS_DIR

    ensure_tabpfn_auth()

    if model_name == "tabpfn_3_5":
        model_path = "v3.5_default"
        model_ver_est = "v3.5"
        use_weights = False
    elif model_name == "tabpfn_4_weighted":
        model_path = "v4_default"
        model_ver_est = "v4"
        use_weights = True
    else:
        model_path = "v4_default"
        model_ver_est = "v4"
        use_weights = False

    ckpt_dir = RESULTS_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    est_tag = f"_est{n_estimators_tabpfn}" if n_estimators_tabpfn is not None else ""
    ckpt_path = ckpt_dir / f"{model_name}_{len(X_train)}{est_tag}.json"
    meta_ckpt_path = ckpt_dir / f"{model_name}_{len(X_train)}{est_tag}.meta.json"

    # Record dry-run estimated token cost before fitting
    try:
        est = tabpfn_client.estimate_cost(
            X_train,
            X_test,
            model_version=model_ver_est,
            operation="predict",
            n_estimators=n_estimators_tabpfn,
        )
        extra["estimated_tokens"] = int(est.estimated_cost)
        extra["pricing_version"] = str(est.pricing_version)
    except Exception as exc:
        extra["estimated_tokens_error"] = str(exc)

    resumed_pending = False
    if ckpt_path.exists() and meta_ckpt_path.exists():
        print(f"            [checkpoint] Resuming server-side job from {ckpt_path.name}...")
        clf = tabpfn_client.TabPFNClassifier.load_model(ckpt_path)
        with meta_ckpt_path.open() as f:
            ckpt_meta = json.load(f)
        fit_time_s = float(ckpt_meta["fit_time_s"])
        t_pred_start = float(ckpt_meta["pred_start_wall"])
        resumed_pending = True
    else:
        kwargs: dict[str, Any] = {
            "model_path": model_path,
            "random_state": RANDOM_SEED,
        }
        if n_estimators_tabpfn is not None:
            kwargs["n_estimators"] = n_estimators_tabpfn

        clf = tabpfn_client.TabPFNClassifier(**kwargs)
        sample_weight = _smooth_rare_weights(y_mapped) if use_weights else None

        t0 = time.perf_counter()
        if sample_weight is not None:
            clf.fit(
                X_train,
                y_mapped,
                sample_weight=sample_weight,
                description=f"advent-day1-{model_name}-{len(X_train)}",
            )
        else:
            clf.fit(
                X_train,
                y_mapped,
                description=f"advent-day1-{model_name}-{len(X_train)}",
            )
        fit_time_s = time.perf_counter() - t0
        print(f"            [tabpfn] fit/upload complete in {fit_time_s:.1f}s; submitting predict job...")

        t_pred_start = time.time()
        clf.submit_predict(X_test, output_type="probas")
        clf.save_model(ckpt_path)
        with meta_ckpt_path.open("w") as f:
            json.dump({"fit_time_s": fit_time_s, "pred_start_wall": t_pred_start}, f)
        print(f"            [tabpfn] predict job checkpointed to {ckpt_path.name}; polling...")

    proba_mapped = clf.wait_for_predict()
    predict_time_s = max(0.0, time.time() - t_pred_start)
    if resumed_pending:
        extra["resumed_from_checkpoint"] = True

    timings = getattr(clf, "last_predict_timings", None)
    if timings is not None:
        extra["server_predict_timings"] = str(timings)

    # Align clf.classes_ back to original integer class indices
    returned_mapped_classes = np.asarray(clf.classes_, dtype=np.int32)
    orig_classes = present_classes[returned_mapped_classes]
    y_proba = _scatter_proba(proba_mapped, orig_classes, n_total_classes)
    y_pred = np.argmax(y_proba, axis=1).astype(np.int32)

    return RunOutput(
        y_pred=y_pred,
        y_proba=y_proba,
        fit_time_s=fit_time_s,
        predict_time_s=predict_time_s,
        total_time_s=fit_time_s + predict_time_s,
        hardware=f"Prior Labs Hosted API ({model_path})",
        extra=extra,
    )
