"""
data_pipeline.py
----------------
Loads raw data from SQLite + CSV lookups, engineers features,
creates the binary MRL-exceedance target, and returns a
train/test split ready for modelling.
"""

import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (samples, results, tolerance) DataFrames."""
    conn = sqlite3.connect(DATA_DIR / "database.sqlite")
    samples = pd.read_sql("SELECT * FROM sampledata15", conn)
    results = pd.read_sql("SELECT * FROM resultsdata15", conn)
    conn.close()

    tolerance = pd.read_csv(DATA_DIR / "tolerance_codes.csv")
    tolerance.columns = ["pestcode", "commod", "tolerance", "unit", "note", "comment"]
    tolerance["pestcode"] = tolerance["pestcode"].astype(str)
    tolerance["tolerance"] = pd.to_numeric(tolerance["tolerance"], errors="coerce")
    tolerance = tolerance.dropna(subset=["tolerance"])

    return samples, results, tolerance


def build_dataset() -> pd.DataFrame:
    """
    Merge tables, engineer features, create binary label.

    Returns a clean DataFrame with:
      - numeric & encoded categorical features
      - 'exceed_mrl' target column (0 / 1)
    """
    samples, results, tolerance = load_raw()

    # ── Numeric concentration ───────────────────────────────────────────────
    results["concen_num"] = pd.to_numeric(results["concen"], errors="coerce")
    results = results[results["concen_num"].notna()].copy()

    # ── Join results ↔ tolerance (need pestcode + commod match) ────────────
    merged = results.merge(tolerance, on=["pestcode", "commod"], how="inner")

    # ── Target variable ─────────────────────────────────────────────────────
    merged["exceed_mrl"] = (merged["concen_num"] > merged["tolerance"]).astype(int)

    # ── Join with sample metadata ───────────────────────────────────────────
    samples["quantity"] = pd.to_numeric(samples["quantity"], errors="coerce")
    full = merged.merge(
        samples[["sample_pk", "state", "origin", "disttype", "claim",
                 "commtype", "month", "quantity"]],
        on="sample_pk",
        how="left",
    )

    # ── Feature engineering ─────────────────────────────────────────────────
    # Ratio: how close is the detected concentration to the tolerance?
    full["concen_to_tol_ratio"] = full["concen_num"] / full["tolerance"]
    full["log_concen"] = np.log1p(full["concen_num"])
    full["log_tolerance"] = np.log1p(full["tolerance"])
    full["log_lod"] = np.log1p(full["lod"])
    full["lod_to_tol_ratio"] = full["lod"] / full["tolerance"]

    # Month as cyclical features
    full["month_num"] = pd.to_numeric(full["month"], errors="coerce").fillna(6)
    full["month_sin"] = np.sin(2 * np.pi * full["month_num"] / 12)
    full["month_cos"] = np.cos(2 * np.pi * full["month_num"] / 12)

    # Categorical → ordinal / label encoded
    origin_map = {"1": 0, "2": 1, "3": 2}
    full["origin_enc"] = full["origin"].map(origin_map).fillna(2)

    disttype_map = {"D": 0, "H": 1, "L": 2, "R": 3, "T": 4}
    full["disttype_enc"] = full["disttype"].map(disttype_map).fillna(3)

    claim_map = {"NC": 0, "OT": 1, "PO": 2, "PP": 3}
    full["claim_enc"] = full["claim"].map(claim_map).fillna(0)

    # testclass binary: A=0 (analytic/standard), E=1 (enforcement/suspect)
    full["is_enforcement"] = (full["testclass"] == "E").astype(int)

    # Top-N state encoding (one-hot for top 10 states, rest → "OTHER")
    top_states = full["state"].value_counts().nlargest(10).index.tolist()
    for s in top_states:
        full[f"state_{s}"] = (full["state"] == s).astype(int)

    # Pesticide frequency (log-encoded)
    pest_freq = full["pestcode"].value_counts().to_dict()
    full["pest_freq"] = full["pestcode"].map(pest_freq).fillna(0)
    full["log_pest_freq"] = np.log1p(full["pest_freq"])

    # Commodity frequency
    commod_freq = full["commod"].value_counts().to_dict()
    full["commod_freq"] = full["commod"].map(commod_freq).fillna(0)
    full["log_commod_freq"] = np.log1p(full["commod_freq"])

    # ── Select final feature set ────────────────────────────────────────────
    state_cols = [f"state_{s}" for s in top_states]
    feature_cols = [
        "concen_to_tol_ratio", "log_concen", "log_tolerance", "log_lod",
        "lod_to_tol_ratio", "month_sin", "month_cos", "origin_enc",
        "disttype_enc", "claim_enc", "is_enforcement",
        "log_pest_freq", "log_commod_freq",
    ] + state_cols

    df = full[feature_cols + ["exceed_mrl"]].dropna(subset=feature_cols)
    return df, feature_cols


if __name__ == "__main__":
    df, features = build_dataset()
    print(f"Dataset shape : {df.shape}")
    print(f"Exceedance    : {df['exceed_mrl'].sum()} / {len(df)}")
    print(f"Features ({len(features)}):\n  " + "\n  ".join(features))
