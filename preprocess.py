#!/usr/bin/env python3
"""Standalone preprocessing script for CSE-CIC-IDS2018 (AWS Open Data -> cleaned Parquet splits).

What this script does:
1. Downloads the 10 public CSE-CIC-IDS2018 CSV files from AWS Open Data (no login needed).
2. Cleans each CSV with DuckDB so it stays within low RAM:
   - Drops repeated mid-file header rows (`Label == 'Label'`).
   - Replaces text 'Infinity' / '-Infinity' / 'NaN' entries with NULL.
   - Drops Flow ID, IP addresses, Src Port, and Timestamp to prevent leakage.
   - Drops 8 columns that are always zero across the dataset (leaving 70 numeric features).
3. Creates a reproducible stratified 80/20 split (seed=42) and writes:
   - `data/processed/train_pool.parquet` (10,000,000 shuffled training flows)
   - `data/processed/test.parquet` (51,529 fixed held-out test flows)
   - `data/processed/metadata.json` (feature names, class counts, split stats)

Usage:
    python preprocess.py            # full 10-day dataset (16.2M raw -> 10M train pool)
    python preprocess.py --fast     # 9 core days without the 4GB Tuesday file (~6.6M train pool)
"""

from __future__ import annotations

import argparse

from src.data import download_dataset, prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and preprocess CSE-CIC-IDS2018 into Parquet splits.")
    parser.add_argument("--fast", action="store_true", help="Skip the 4 GB Tuesday CSV.")
    parser.add_argument("--force", action="store_true", help="Re-download and re-clean existing files.")
    args = parser.parse_args()

    include_tuesday = not args.fast
    download_dataset(include_tuesday=include_tuesday, force=args.force)
    meta = prepare_dataset(include_tuesday=include_tuesday, force=args.force)

    print(
        f"\nPreprocessing complete: {meta['total_cleaned_rows']:,} cleaned rows -> "
        f"{meta['train_pool_rows']:,} train pool rows, {meta['test_rows']:,} test rows, "
        f"{len(meta['features'])} features, {len(meta['class_names'])} classes."
    )


if __name__ == "__main__":
    main()
