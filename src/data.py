"""Public AWS S3 downloader and low-RAM DuckDB data preparation for CSE-CIC-IDS2018."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from tqdm import tqdm

from .config import (
    BENIGN_LABEL,
    CANONICAL_FEATURES,
    DATASET_FILES,
    DEFAULT_SCALES,
    LABEL_COL,
    PROCESSED_DIR,
    RANDOM_SEED,
    RAW_DIR,
    S3_BASE_URL,
)


def _selected_files(include_tuesday: bool) -> list:
    return [f for f in DATASET_FILES if include_tuesday or not f.large]


def download_dataset(include_tuesday: bool = True, force: bool = False) -> list[Path]:
    """Download official CSE-CIC-IDS2018 CSVs from public AWS Open Data S3 (no auth)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    files = _selected_files(include_tuesday)
    paths: list[Path] = []

    for ds in files:
        url = f"{S3_BASE_URL}/{ds.filename}"
        dst = RAW_DIR / ds.filename
        part = RAW_DIR / f"{ds.filename}.part"

        head = requests.head(url, timeout=30)
        head.raise_for_status()
        expected_bytes = int(head.headers.get("Content-Length", 0))

        if not force and dst.exists() and (expected_bytes == 0 or dst.stat().st_size == expected_bytes):
            print(f"[download] Already present ({dst.stat().st_size / 1e6:.1f} MB): {ds.filename}")
            paths.append(dst)
            continue

        print(f"[download] Fetching {ds.filename} ({expected_bytes / 1e6:.1f} MB)...")
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with part.open("wb") as fout, tqdm(
                total=expected_bytes,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=ds.filename[:28],
            ) as pbar:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fout.write(chunk)
                        pbar.update(len(chunk))

        part.replace(dst)
        paths.append(dst)

    return paths


def _connect_duckdb() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA memory_limit='4GB'")
    con.execute(f"PRAGMA threads={max(1, min(4, os.cpu_count() or 2))}")
    tmp_dir = PROCESSED_DIR / "_duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"PRAGMA temp_directory='{tmp_dir.as_posix()}'")
    return con


def _clean_single_csv(con: duckdb.DuckDBPyConnection, csv_path: Path, out_parquet: Path, day_idx: int) -> int:
    """Stream-clean one raw CICFlowMeter CSV into a compact float32 Parquet file."""
    # Inspect header directly from file to handle slight whitespace differences safely
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        header_line = f.readline().strip()
    raw_cols = [c.strip() for c in header_line.split(",")]

    # Map stripped header name -> exact column name DuckDB will see
    # Read header via DuckDB to get exact quoted column names
    raw_path_sql = csv_path.as_posix().replace("'", "''")
    schema_df = con.execute(
        f"SELECT * FROM read_csv('{raw_path_sql}', all_varchar=true, header=true, ignore_errors=true, strict_mode=false) LIMIT 0"
    ).fetchdf()
    col_map = {c.strip(): c for c in schema_df.columns}

    if LABEL_COL not in col_map:
        raise ValueError(f"Expected '{LABEL_COL}' column in {csv_path.name}; found {raw_cols[:10]}...")

    select_exprs = [f"{day_idx}::SMALLINT AS _day_idx", "row_number() OVER () AS _row_in_day"]
    for feat in CANONICAL_FEATURES:
        if feat not in col_map:
            select_exprs.append(f"CAST(NULL AS FLOAT) AS \"{feat}\"")
            continue
        raw_c = col_map[feat].replace('"', '""')
        expr = (
            f"CASE "
            f"WHEN \"{raw_c}\" IS NULL THEN NULL "
            f"WHEN lower(trim(\"{raw_c}\")) IN ('', 'nan', 'inf', '-inf', 'infinity', '-infinity') THEN NULL "
            f"ELSE TRY_CAST(trim(\"{raw_c}\") AS FLOAT) "
            f"END AS \"{feat}\""
        )
        select_exprs.append(expr)

    raw_label = col_map[LABEL_COL].replace('"', '""')
    select_exprs.append(f"trim(\"{raw_label}\") AS \"{LABEL_COL}\"")

    out_sql = out_parquet.as_posix().replace("'", "''")
    query = f"""
    COPY (
        SELECT {', '.join(select_exprs)}
        FROM read_csv('{raw_path_sql}', all_varchar=true, header=true, ignore_errors=true, strict_mode=false)
        WHERE "{raw_label}" IS NOT NULL
          AND trim("{raw_label}") != ''
          AND trim("{raw_label}") != 'Label'
    ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """
    con.execute(query)
    count = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_sql}')").fetchone()[0]
    return int(count)


def prepare_dataset(
    include_tuesday: bool = True,
    test_fraction: float = 0.20,
    uniform_test_rows: int = 40_000,
    min_per_class_test: int = 1_000,
    max_train_pool: int = 10_000_000,
    force: bool = False,
) -> dict[str, Any]:
    """Clean raw CSVs, drop zero-variance columns, and write deterministic train/test Parquet splits."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    days_dir = PROCESSED_DIR / "days"
    days_dir.mkdir(parents=True, exist_ok=True)

    meta_path = PROCESSED_DIR / "metadata.json"
    train_pool_path = PROCESSED_DIR / "train_pool.parquet"
    test_path = PROCESSED_DIR / "test.parquet"

    if not force and meta_path.exists() and train_pool_path.exists() and test_path.exists():
        with meta_path.open() as f:
            meta = json.load(f)
        if meta.get("include_tuesday") == include_tuesday:
            print(
                f"[prepare] Using cached splits: train_pool={meta['train_pool_rows']:,}, "
                f"test={meta['test_rows']:,}, features={len(meta['features'])}"
            )
            return meta

    files = _selected_files(include_tuesday)
    con = _connect_duckdb()

    day_parquets: list[Path] = []
    total_raw_rows = 0
    for idx, ds in enumerate(files):
        raw_csv = RAW_DIR / ds.filename
        if not raw_csv.exists():
            raise FileNotFoundError(
                f"Missing {raw_csv}. Run `python run.py download` first."
            )
        day_pq = days_dir / f"{raw_csv.stem}.parquet"
        if force or not day_pq.exists():
            print(f"[prepare] Cleaning {ds.filename} -> {day_pq.name}...")
            n = _clean_single_csv(con, raw_csv, day_pq, day_idx=idx)
            print(f"          cleaned rows: {n:,}")
        else:
            n = con.execute(
                f"SELECT COUNT(*) FROM read_parquet('{day_pq.as_posix()}')"
            ).fetchone()[0]
            print(f"[prepare] Reusing {day_pq.name} ({n:,} rows)")
        total_raw_rows += int(n)
        day_parquets.append(day_pq)

    pq_list_sql = "[" + ", ".join(f"'{p.as_posix()}'" for p in day_parquets) + "]"

    # 1. Inspect class counts and identify constant / all-null features
    print(f"[prepare] Scanning {total_raw_rows:,} cleaned rows for class counts & constant features...")
    class_df = con.execute(
        f"""
        SELECT "{LABEL_COL}" AS label, COUNT(*) AS cnt
        FROM read_parquet({pq_list_sql})
        GROUP BY 1
        ORDER BY cnt ASC
        """
    ).fetchdf()
    full_class_counts = {str(r["label"]): int(r["cnt"]) for _, r in class_df.iterrows()}

    # Order classes: attack classes rarest -> commonest, then Benign last
    attack_classes = [c for c in full_class_counts.keys() if c != BENIGN_LABEL]
    class_names = attack_classes + ([BENIGN_LABEL] if BENIGN_LABEL in full_class_counts else [])

    # Check feature min/max in a single scan
    minmax_exprs = []
    for i, feat in enumerate(CANONICAL_FEATURES):
        minmax_exprs.append(f'MIN("{feat}") AS min_{i}, MAX("{feat}") AS max_{i}')
    mm_row = con.execute(
        f"SELECT {', '.join(minmax_exprs)} FROM read_parquet({pq_list_sql})"
    ).fetchone()

    kept_features: list[str] = []
    dropped_constant_features: list[str] = []
    for i, feat in enumerate(CANONICAL_FEATURES):
        mn, mx = mm_row[2 * i], mm_row[2 * i + 1]
        if mn is None or mx is None or mn == mx:
            dropped_constant_features.append(feat)
        else:
            kept_features.append(feat)

    print(
        f"[prepare] Kept {len(kept_features)}/{len(CANONICAL_FEATURES)} features "
        f"(dropped {len(dropped_constant_features)} constant/all-null cols)."
    )

    feat_select = ", ".join(f'"{f}"' for f in kept_features)
    label_case = (
        "CASE "
        + " ".join(
            f"WHEN \"{LABEL_COL}\" = '{c.replace(chr(39), chr(39)*2)}' THEN {idx}"
            for idx, c in enumerate(class_names)
        )
        + " END::SMALLINT AS label_idx"
    )

    # 2. Deterministic 80/20 stratified split using uint64 hash of (filename, row_in_day, seed)
    # Assign per-class rank by deterministic hash so rare classes get exact 20% held out
    print("[prepare] Creating deterministic stratified 80/20 split (streaming to Parquet)...")
    heldout_pool_path = PROCESSED_DIR / "_heldout_pool.parquet"
    train_full_path = PROCESSED_DIR / "_train_full.parquet"

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW tagged AS
        SELECT
            {feat_select},
            "{LABEL_COL}",
            {label_case},
            hash(filename, _row_in_day, {RANDOM_SEED}) AS split_hash,
            (
                row_number() OVER (
                    PARTITION BY "{LABEL_COL}"
                    ORDER BY hash(filename, _row_in_day, {RANDOM_SEED})
                ) - 1
            )::DOUBLE / NULLIF(COUNT(*) OVER (PARTITION BY "{LABEL_COL}"), 0) AS cls_frac
        FROM read_parquet({pq_list_sql}, filename=true)
        """
    )

    # Write held-out 20% pool
    con.execute(
        f"""
        COPY (
            SELECT {feat_select}, "{LABEL_COL}", label_idx, split_hash
            FROM tagged
            WHERE cls_frac < {test_fraction}
        ) TO '{heldout_pool_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # Build compact evaluation test.parquet:
    # - 40,000 uniform random rows from held-out pool (in_uniform_test = TRUE)
    # - Plus up to `min_per_class_test` held-out rows from every class (so ALL rare classes keep 100% of their held-out rows!)
    con.execute(
        f"""
        COPY (
            WITH ho AS (
                SELECT
                    {feat_select},
                    "{LABEL_COL}",
                    label_idx,
                    split_hash,
                    row_number() OVER (ORDER BY hash(split_hash, 101)) AS global_rn,
                    row_number() OVER (PARTITION BY label_idx ORDER BY hash(split_hash, 202)) AS cls_rn
                FROM read_parquet('{heldout_pool_path.as_posix()}')
            )
            SELECT
                {feat_select},
                "{LABEL_COL}",
                label_idx,
                (global_rn <= {uniform_test_rows}) AS in_uniform_test
            FROM ho
            WHERE global_rn <= {uniform_test_rows} OR cls_rn <= {min_per_class_test}
            ORDER BY global_rn
        ) TO '{test_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # Write globally shuffled training pool (strictly nested uniform stream for 50k -> 10M slices)
    print(f"[prepare] Writing shuffled train_pool.parquet (up to {max_train_pool:,} rows)...")
    con.execute(
        f"""
        COPY (
            SELECT {feat_select}, "{LABEL_COL}", label_idx
            FROM tagged
            WHERE cls_frac >= {test_fraction}
            ORDER BY hash(split_hash, 303)
            LIMIT {max_train_pool}
        ) TO '{train_pool_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # Clean up temp held-out pool file
    if heldout_pool_path.exists():
        heldout_pool_path.unlink()
    if train_full_path.exists():
        train_full_path.unlink()

    train_pool_rows = int(
        con.execute(f"SELECT COUNT(*) FROM read_parquet('{train_pool_path.as_posix()}')").fetchone()[0]
    )
    test_rows = int(
        con.execute(f"SELECT COUNT(*) FROM read_parquet('{test_path.as_posix()}')").fetchone()[0]
    )

    # Compute exact class counts in train slices at each default scale (super informative for README!)
    scale_class_counts: dict[str, dict[str, int]] = {}
    for n in DEFAULT_SCALES:
        if n > train_pool_rows:
            continue
        sdf = con.execute(
            f"""
            SELECT "{LABEL_COL}" AS label, COUNT(*) AS cnt
            FROM (
                SELECT "{LABEL_COL}" FROM read_parquet('{train_pool_path.as_posix()}') LIMIT {n}
            )
            GROUP BY 1
            """
        ).fetchdf()
        cnt_map = {str(r["label"]): int(r["cnt"]) for _, r in sdf.iterrows()}
        scale_class_counts[str(n)] = {c: cnt_map.get(c, 0) for c in class_names}

    test_cnt_df = con.execute(
        f"""
        SELECT "{LABEL_COL}" AS label, COUNT(*) AS cnt
        FROM read_parquet('{test_path.as_posix()}')
        GROUP BY 1
        """
    ).fetchdf()
    test_class_counts = {str(r["label"]): int(r["cnt"]) for _, r in test_cnt_df.iterrows()}

    meta = {
        "include_tuesday": include_tuesday,
        "random_seed": RANDOM_SEED,
        "total_cleaned_rows": total_raw_rows,
        "train_pool_rows": train_pool_rows,
        "test_rows": test_rows,
        "uniform_test_rows": uniform_test_rows,
        "features": kept_features,
        "dropped_constant_features": dropped_constant_features,
        "class_names": class_names,
        "full_class_counts": full_class_counts,
        "test_class_counts": {c: test_class_counts.get(c, 0) for c in class_names},
        "scale_class_counts": scale_class_counts,
    }
    with meta_path.open("w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[prepare] Done! train_pool={train_pool_rows:,} rows, test={test_rows:,} rows, "
        f"{len(kept_features)} features, {len(class_names)} classes."
    )
    return meta


def load_metadata() -> dict[str, Any]:
    meta_path = PROCESSED_DIR / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata not found at {meta_path}. Run `python run.py prepare` first."
        )
    with meta_path.open() as f:
        return json.load(f)


def load_test_set(meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the fixed held-out test set as float32 features, int32 labels, and uniform mask."""
    df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    X = df[meta["features"]].to_numpy(dtype=np.float32, copy=False)
    y = df["label_idx"].to_numpy(dtype=np.int32, copy=False)
    in_uniform = df["in_uniform_test"].to_numpy(dtype=bool, copy=False)
    return X, y, in_uniform


def load_train_slice(meta: dict[str, Any], n_rows: int) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Stream the first `n_rows` rows into a pre-allocated float32 matrix (low RAM at 10M rows)."""
    path = PROCESSED_DIR / "train_pool.parquet"
    pf = pq.ParquetFile(path)
    features = list(meta["features"])
    cols = features + ["label_idx"]
    actual_rows = min(n_rows, pf.metadata.num_rows)

    X = np.empty((actual_rows, len(features)), dtype=np.float32)
    y = np.empty(actual_rows, dtype=np.int32)

    offset = 0
    for batch in pf.iter_batches(batch_size=250_000, columns=cols):
        if offset >= actual_rows:
            break
        take = min(batch.num_rows, actual_rows - offset)
        if take < batch.num_rows:
            batch = batch.slice(0, take)
        for j in range(len(features)):
            X[offset : offset + take, j] = batch.column(j).to_numpy(zero_copy_only=False)
        y[offset : offset + take] = batch.column(len(features)).to_numpy(zero_copy_only=False)
        offset += take

    counts = np.bincount(y, minlength=len(meta["class_names"]))
    train_class_counts = {
        meta["class_names"][i]: int(counts[i]) for i in range(len(meta["class_names"]))
    }
    return X, y, train_class_counts
