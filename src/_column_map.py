import re
import pandas as pd
import numpy as np

STANDARD = {
    "policy_id":        ["policy_id","id","policy_number","policynumber","policyno","policyid"],
    "policy_start_date":["policy_start_date","effective_date","inception_date","start_date"],
    "exposure":         ["exposure","policy_term","duration","term"],
    "driver_age":       ["driver_age","age_of_driver","age"],
    "region":           ["region","territory","state","area","zone"],
    "premium":          ["premium","premium_amount","annual_premium","policy_premium","base_premium"],
    "claim_count":      ["claim_count","num_claims","claims_count","frequency"],
    "claim_occurred":   ["claim_occurred","has_claim","claim_flag","claim"],
    "claim_amount":     ["claim_amount","total_claim_amount","paid_amount","loss_amount","severity"],
}

def canonicalize(name: str) -> str:
    return re.sub(r"[^a-z0-9_]+","", name.strip().lower())

def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    # 1) rename obvious matches
    cols = {canonicalize(c): c for c in df.columns}
    colmap = {}
    for std, cands in STANDARD.items():
        for cand in cands:
            k = canonicalize(cand)
            if k in cols:
                colmap[cols[k]] = std
                break
    df = df.rename(columns=colmap)

    # 2) dataset-specific renames
    if "driver_age" not in df.columns and "Age" in df.columns:
        df = df.rename(columns={"Age": "driver_age"})
    if "region" not in df.columns and "Region" in df.columns:
        df = df.rename(columns={"Region": "region"})
    if "premium" not in df.columns and "Premium_Amount" in df.columns:
        df = df.rename(columns={"Premium_Amount": "premium"})

    # 3) numeric coercions for common fields
    for c in ["driver_age","premium"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # 4) ---- DERIVE TARGETS (fixed) ----
    # raw synthetic drivers
    f = pd.to_numeric(df.get("Claims_Frequency", 0), errors="coerce").fillna(0.0)
    a = pd.to_numeric(df.get("Claims_Adjustment", 1), errors="coerce").fillna(1.0)

    # map categorical severity to a numeric base severity
    sev_map = {"Low": 1000.0, "Medium": 5000.0, "High": 15000.0}
    s = df.get("Claims_Severity")
    if s is None:
        sev_base = 0.0
    else:
        sev_base = df["Claims_Severity"].map(sev_map).fillna(0.0)

    # claim_count from frequency (rounded, non-negative)
    if "claim_count" not in df.columns:
        df["claim_count"] = np.clip(np.round(f), 0, None).astype(int)

    # expected claim_amount per policy term = frequency * base_severity * adjustment
    if "claim_amount" not in df.columns:
        df["claim_amount"] = np.maximum(0.0, f * sev_base * a)

    # claim_occurred: frequency>0 (fallback: amount>0)
    if "claim_occurred" not in df.columns:
        df["claim_occurred"] = (f > 0).astype(int)
        if df["claim_occurred"].sum() == 0:
            df["claim_occurred"] = (df["claim_amount"] > 0).astype(int)

    # exposure default
    if "exposure" not in df.columns:
        df["exposure"] = 1.0

    # age band
    if "driver_age" in df.columns and "driver_age_band" not in df.columns:
        def band(a):
            try:
                a = float(a)
            except Exception:
                return "unknown"
            if a < 25: return "u25"
            if a <= 35: return "25_35"
            if a <= 50: return "36_50"
            if a <= 65: return "51_65"
            return "66_plus"
        df["driver_age_band"] = df["driver_age"].apply(band)

    return df
