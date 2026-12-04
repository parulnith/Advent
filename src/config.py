"""Configuration, dataset catalog, and experiment defaults for CSE-CIC-IDS2018."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

RANDOM_SEED = 42

S3_BASE_URL = (
    "https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/"
    "Processed%20Traffic%20Data%20for%20ML%20Algorithms"
)


@dataclass(frozen=True)
class DatasetFile:
    filename: str
    approx_mb: int
    large: bool = False
    attacks: str = ""


# All 10 official CSE-CIC-IDS2018 ML-processed CSVs on AWS Open Data (public, no auth).
DATASET_FILES: tuple[DatasetFile, ...] = (
    DatasetFile(
        "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",
        358,
        large=False,
        attacks="FTP-BruteForce, SSH-Bruteforce",
    ),
    DatasetFile(
        "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv",
        376,
        large=False,
        attacks="DoS attacks-GoldenEye, DoS attacks-Slowloris",
    ),
    DatasetFile(
        "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv",
        334,
        large=False,
        attacks="DoS attacks-SlowHTTPTest, DoS attacks-Hulk",
    ),
    DatasetFile(
        "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv",
        4055,
        large=True,
        attacks="DDoS attacks-LOIC-HTTP (~7.9M rows; adds 4 extra ID cols stripped during prep)",
    ),
    DatasetFile(
        "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv",
        329,
        large=False,
        attacks="DDOS attack-LOIC-UDP, DDOS attack-HOIC",
    ),
    DatasetFile(
        "Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv",
        383,
        large=False,
        attacks="Brute Force -Web, Brute Force -XSS, SQL Injection (ultra-rare)",
    ),
    DatasetFile(
        "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv",
        383,
        large=False,
        attacks="Brute Force -Web, Brute Force -XSS, SQL Injection (ultra-rare)",
    ),
    DatasetFile(
        "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv",
        209,
        large=False,
        attacks="Infilteration",
    ),
    DatasetFile(
        "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",
        108,
        large=False,
        attacks="Infilteration",
    ),
    DatasetFile(
        "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",
        352,
        large=False,
        attacks="Bot",
    ),
)

# Canonical 78 flow feature columns shared across all 10 days (excluding IP/FlowID/Timestamp to prevent leakage).
CANONICAL_FEATURES: tuple[str, ...] = (
    "Dst Port",
    "Protocol",
    "Flow Duration",
    "Tot Fwd Pkts",
    "Tot Bwd Pkts",
    "TotLen Fwd Pkts",
    "TotLen Bwd Pkts",
    "Fwd Pkt Len Max",
    "Fwd Pkt Len Min",
    "Fwd Pkt Len Mean",
    "Fwd Pkt Len Std",
    "Bwd Pkt Len Max",
    "Bwd Pkt Len Min",
    "Bwd Pkt Len Mean",
    "Bwd Pkt Len Std",
    "Flow Byts/s",
    "Flow Pkts/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Tot",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Tot",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Fwd Header Len",
    "Bwd Header Len",
    "Fwd Pkts/s",
    "Bwd Pkts/s",
    "Pkt Len Min",
    "Pkt Len Max",
    "Pkt Len Mean",
    "Pkt Len Std",
    "Pkt Len Var",
    "FIN Flag Cnt",
    "SYN Flag Cnt",
    "RST Flag Cnt",
    "PSH Flag Cnt",
    "ACK Flag Cnt",
    "URG Flag Cnt",
    "CWE Flag Count",
    "ECE Flag Cnt",
    "Down/Up Ratio",
    "Pkt Size Avg",
    "Fwd Seg Size Avg",
    "Bwd Seg Size Avg",
    "Fwd Byts/b Avg",
    "Fwd Pkts/b Avg",
    "Fwd Blk Rate Avg",
    "Bwd Byts/b Avg",
    "Bwd Pkts/b Avg",
    "Bwd Blk Rate Avg",
    "Subflow Fwd Pkts",
    "Subflow Fwd Byts",
    "Subflow Bwd Pkts",
    "Subflow Bwd Byts",
    "Init Fwd Win Byts",
    "Init Bwd Win Byts",
    "Fwd Act Data Pkts",
    "Fwd Seg Size Min",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
)

LABEL_COL = "Label"
BENIGN_LABEL = "Benign"

# Default scaling curve sizes (nested uniform random subsets of the realistic SOC traffic stream).
DEFAULT_SCALES: tuple[int, ...] = (
    50_000,
    100_000,
    500_000,
    1_000_000,
    5_000_000,
    10_000_000,
)

# Ultra-rare attack classes highlighted in the headline storytelling metrics.
RARE_ATTACK_CLASSES: tuple[str, ...] = (
    "SQL Injection",
    "Brute Force -XSS",
    "Brute Force -Web",
    "DDOS attack-LOIC-UDP",
    "DoS attacks-Slowloris",
)
