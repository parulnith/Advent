"""Dry-run API token cost estimator for TabPFN-4 and TabPFN-3.5 (zero quota consumed)."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from .config import DEFAULT_SCALES, RESULTS_DIR


def ensure_tabpfn_auth() -> None:
    """Authenticate tabpfn_client from PRIORLABS_API_KEY or TABPFN_TOKEN."""
    import tabpfn_client

    fresh = os.environ.get("PRIORLABS_API_KEY", "").strip()
    if fresh:
        os.environ["TABPFN_TOKEN"] = fresh
    tabpfn_client.init(use_server=True)


def _zero_copy_shape_array(n_rows: int, n_cols: int) -> np.ndarray:
    """Create a 2D ndarray with arbitrary shape using ~1 byte of RAM for estimate_cost()."""
    return np.broadcast_to(np.zeros((1, 1), dtype=np.int8), (n_rows, n_cols))


def run_cost_estimation(
    n_features: int,
    n_test: int,
    scales: tuple[int, ...] = DEFAULT_SCALES,
    include_v35: bool = True,
    n_estimators: int | None = None,
) -> dict[str, Any]:
    """Query Prior Labs API estimate_cost() for all planned scale points without spending quota."""
    import tabpfn_client

    ensure_tabpfn_auth()

    usage_summary = ""
    try:
        usage_summary = str(tabpfn_client.get_api_usage())
    except Exception as exc:
        usage_summary = f"(could not fetch usage: {exc})"

    X_test_dummy = _zero_copy_shape_array(n_test, n_features)
    rows: list[dict[str, Any]] = []

    models_to_price = [("v4", 10_000_000)]
    if include_v35:
        models_to_price.append(("v3.5", 1_000_000))

    for model_ver, max_rows in models_to_price:
        for n_train in scales:
            if n_train > max_rows:
                continue
            X_train_dummy = _zero_copy_shape_array(n_train, n_features)
            resp = tabpfn_client.estimate_cost(
                X_train_dummy,
                X_test_dummy,
                model_version=model_ver,
                operation="predict",
                n_estimators=n_estimators,
            )
            rows.append(
                {
                    "model_version": model_ver,
                    "n_train": int(n_train),
                    "n_test": int(n_test),
                    "n_features": int(n_features),
                    "n_estimators": getattr(resp.inputs, "n_estimators", n_estimators),
                    "estimated_tokens": int(resp.estimated_cost),
                    "pricing_version": str(resp.pricing_version),
                }
            )

    total_v4 = sum(r["estimated_tokens"] for r in rows if r["model_version"] == "v4")
    total_v35 = sum(r["estimated_tokens"] for r in rows if r["model_version"] == "v3.5")

    payload = {
        "usage_summary": usage_summary,
        "estimates": rows,
        "totals": {
            "v4_tokens": total_v4,
            "v3_5_tokens": total_v35,
            "combined_tokens": total_v4 + total_v35,
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "cost_estimates.json"
    with out_path.open("w") as f:
        json.dump(payload, f, indent=2)

    return payload
