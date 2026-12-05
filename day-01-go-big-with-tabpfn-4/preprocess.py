"""Download and clean CSE-CIC-IDS2018 CSVs from public AWS Open Data into Parquet splits."""

import json
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from tqdm import tqdm

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
SEED = 42

S3_BASE = (
    "https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/"
    "Processed%20Traffic%20Data%20for%20ML%20Algorithms"
)

CSV_FILES = [
    "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",
    "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv",
    "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv",
    "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv",
    "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv",
    "Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv",
    "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv",
    "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv",
    "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",
    "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",
]

# 78 flow features shared across all 10 days (excludes Flow ID, IPs, Src Port, and Timestamp)
FEATURES = [
    "Dst Port", "Protocol", "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts",
    "TotLen Fwd Pkts", "TotLen Bwd Pkts", "Fwd Pkt Len Max", "Fwd Pkt Len Min",
    "Fwd Pkt Len Mean", "Fwd Pkt Len Std", "Bwd Pkt Len Max", "Bwd Pkt Len Min",
    "Bwd Pkt Len Mean", "Bwd Pkt Len Std", "Flow Byts/s", "Flow Pkts/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Tot", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Tot", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Len", "Bwd Header Len", "Fwd Pkts/s", "Bwd Pkts/s",
    "Pkt Len Min", "Pkt Len Max", "Pkt Len Mean", "Pkt Len Std", "Pkt Len Var",
    "FIN Flag Cnt", "SYN Flag Cnt", "RST Flag Cnt", "PSH Flag Cnt",
    "ACK Flag Cnt", "URG Flag Cnt", "CWE Flag Count", "ECE Flag Cnt",
    "Down/Up Ratio", "Pkt Size Avg", "Fwd Seg Size Avg", "Bwd Seg Size Avg",
    "Fwd Byts/b Avg", "Fwd Pkts/b Avg", "Fwd Blk Rate Avg", "Bwd Byts/b Avg",
    "Bwd Pkts/b Avg", "Bwd Blk Rate Avg", "Subflow Fwd Pkts", "Subflow Fwd Byts",
    "Subflow Bwd Pkts", "Subflow Bwd Byts", "Init Fwd Win Byts", "Init Bwd Win Byts",
    "Fwd Act Data Pkts", "Fwd Seg Size Min", "Active Mean", "Active Std",
    "Active Max", "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]


def download_all():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in CSV_FILES:
        url = f"{S3_BASE}/{name}"
        dst = RAW_DIR / name
        size = int(requests.head(url, timeout=30).headers.get("Content-Length", 0))
        if dst.exists() and (size == 0 or dst.stat().st_size == size):
            print(f"Already downloaded: {name}")
            continue
        print(f"Downloading {name} ({size / 1e6:.0f} MB)...")
        part = RAW_DIR / f"{name}.part"
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with part.open("wb") as fout, tqdm(total=size, unit="B", unit_scale=True) as bar:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk:
                        fout.write(chunk)
                        bar.update(len(chunk))
        part.replace(dst)


def clean_csv(con, csv_path, out_pq):
    path_sql = csv_path.as_posix().replace("'", "''")
    cols = con.execute(
        f"SELECT * FROM read_csv('{path_sql}', all_varchar=true, header=true, ignore_errors=true, strict_mode=false) LIMIT 0"
    ).fetchdf().columns
    col_map = {c.strip(): c for c in cols}

    exprs = ["row_number() OVER () AS _row_in_day"]
    for feat in FEATURES:
        if feat not in col_map:
            exprs.append(f'CAST(NULL AS FLOAT) AS "{feat}"')
            continue
        c = col_map[feat].replace('"', '""')
        exprs.append(
            f'CASE WHEN "{c}" IS NULL OR lower(trim("{c}")) IN (\'\', \'nan\', \'inf\', \'-inf\', \'infinity\', \'-infinity\') '
            f'THEN NULL ELSE TRY_CAST(trim("{c}") AS FLOAT) END AS "{feat}"'
        )
    lbl = col_map["Label"].replace('"', '""')
    exprs.append(f'trim("{lbl}") AS "Label"')

    con.execute(f"""
        COPY (
            SELECT {', '.join(exprs)}
            FROM read_csv('{path_sql}', all_varchar=true, header=true, ignore_errors=true, strict_mode=false)
            WHERE "{lbl}" IS NOT NULL AND trim("{lbl}") NOT IN ('', 'Label')
        ) TO '{out_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)


def prepare_splits(force=False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    days_dir = OUT_DIR / "days"
    days_dir.mkdir(exist_ok=True)
    meta_path = OUT_DIR / "metadata.json"

    if not force and meta_path.exists() and (OUT_DIR / "train_pool.parquet").exists() and (OUT_DIR / "test.parquet").exists():
        meta = json.loads(meta_path.read_text())
        print(f"Using cached splits ({meta['train_pool_rows']:,} train pool, {meta['test_rows']:,} test).")
        return meta

    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='4GB'")
    con.execute(f"PRAGMA threads={min(4, os.cpu_count() or 2)}")

    day_pqs = []
    for name in CSV_FILES:
        csv_path = RAW_DIR / name
        out_pq = days_dir / f"{csv_path.stem}.parquet"
        if force or not out_pq.exists():
            print(f"Cleaning {name}...")
            clean_csv(con, csv_path, out_pq)
        day_pqs.append(out_pq)

    pq_list = "[" + ", ".join(f"'{p.as_posix()}'" for p in day_pqs) + "]"

    # Class counts and constant-column check
    counts_df = con.execute(
        f'SELECT "Label", COUNT(*) AS cnt FROM read_parquet({pq_list}) GROUP BY 1 ORDER BY cnt ASC'
    ).fetchdf()
    full_counts = dict(zip(counts_df["Label"], counts_df["cnt"].astype(int)))
    class_names = [c for c in full_counts if c != "Benign"] + ["Benign"]

    mm = con.execute(
        "SELECT " + ", ".join(f'MIN("{f}"), MAX("{f}")' for f in FEATURES) + f" FROM read_parquet({pq_list})"
    ).fetchone()
    kept = [f for i, f in enumerate(FEATURES) if mm[2 * i] is not None and mm[2 * i] != mm[2 * i + 1]]
    dropped = [f for f in FEATURES if f not in kept]

    feat_sql = ", ".join(f'"{f}"' for f in kept)
    label_case = "CASE " + " ".join(f"WHEN \"Label\" = '{c}' THEN {i}" for i, c in enumerate(class_names)) + " END::SMALLINT AS label_idx"

    # Stratified 80/20 split using a deterministic hash of (filename, row_in_day, seed)
    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW tagged AS
        SELECT {feat_sql}, "Label", {label_case},
               hash(filename, _row_in_day, {SEED}) AS h,
               (row_number() OVER (PARTITION BY "Label" ORDER BY hash(filename, _row_in_day, {SEED})) - 1)::DOUBLE
                   / COUNT(*) OVER (PARTITION BY "Label") AS frac
        FROM read_parquet({pq_list}, filename=true)
    """)

    ho_tmp = OUT_DIR / "_heldout.parquet"
    con.execute(f"COPY (SELECT {feat_sql}, \"Label\", label_idx, h FROM tagged WHERE frac < 0.20) TO '{ho_tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")

    # Test set: 40k uniform flows + up to 1,000 held-out flows per class so rare attacks have full test support
    con.execute(f"""
        COPY (
            WITH ho AS (
                SELECT {feat_sql}, "Label", label_idx,
                       row_number() OVER (ORDER BY hash(h, 101)) AS grn,
                       row_number() OVER (PARTITION BY label_idx ORDER BY hash(h, 202)) AS crn
                FROM read_parquet('{ho_tmp.as_posix()}')
            )
            SELECT {feat_sql}, "Label", label_idx, (grn <= 40000) AS in_uniform_test
            FROM ho WHERE grn <= 40000 OR crn <= 1000 ORDER BY grn
        ) TO '{(OUT_DIR / 'test.parquet').as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    ho_tmp.unlink()

    # Shuffled 10M training pool so prefixes [:100k], [:500k], [:10M] are nested uniform slices
    con.execute(f"""
        COPY (
            SELECT {feat_sql}, "Label", label_idx
            FROM tagged WHERE frac >= 0.20
            ORDER BY hash(h, 303)
            LIMIT 10000000
        ) TO '{(OUT_DIR / 'train_pool.parquet').as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    train_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{(OUT_DIR / 'train_pool.parquet').as_posix()}')").fetchone()[0]
    test_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{(OUT_DIR / 'test.parquet').as_posix()}')").fetchone()[0]

    meta = {
        "total_cleaned_rows": int(sum(full_counts.values())),
        "train_pool_rows": int(train_rows),
        "test_rows": int(test_rows),
        "features": kept,
        "dropped_constant_features": dropped,
        "class_names": class_names,
        "full_class_counts": full_counts,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Done: {train_rows:,} train pool rows, {test_rows:,} test rows, {len(kept)} features.")
    return meta


def load_test(meta):
    df = pd.read_parquet(OUT_DIR / "test.parquet")
    return (
        df[meta["features"]].to_numpy(dtype=np.float32, copy=False),
        df["label_idx"].to_numpy(dtype=np.int32, copy=False),
        df["in_uniform_test"].to_numpy(dtype=bool, copy=False),
    )


def load_train_slice(meta, n_rows):
    """Stream n_rows into a pre-allocated float32 array to keep RAM under ~3 GB at 10M rows."""
    pf = pq.ParquetFile(OUT_DIR / "train_pool.parquet")
    feats = meta["features"]
    n = min(n_rows, pf.metadata.num_rows)
    X = np.empty((n, len(feats)), dtype=np.float32)
    y = np.empty(n, dtype=np.int32)

    offset = 0
    for batch in pf.iter_batches(batch_size=250_000, columns=feats + ["label_idx"]):
        if offset >= n:
            break
        k = min(batch.num_rows, n - offset)
        if k < batch.num_rows:
            batch = batch.slice(0, k)
        for j in range(len(feats)):
            X[offset : offset + k, j] = batch.column(j).to_numpy(zero_copy_only=False)
        y[offset : offset + k] = batch.column(len(feats)).to_numpy(zero_copy_only=False)
        offset += k

    counts = np.bincount(y, minlength=len(meta["class_names"]))
    class_counts = {meta["class_names"][i]: int(counts[i]) for i in range(len(meta["class_names"]))}
    return X, y, class_counts


if __name__ == "__main__":
    download_all()
    prepare_splits()
