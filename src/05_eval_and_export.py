import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, mean_squared_error, confusion_matrix

# Load test split and create a stable row_id for alignment
test = pd.read_csv("data/processed/test.csv").reset_index().rename(columns={"index": "row_id"})

def merge_pred(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Merge a prediction CSV by row order using a synthetic row_id."""
    path = f"data/processed/{name}.csv"
    if not os.path.exists(path):
        print(f"[warn] missing {path}; skipping.")
        return df
    pred = pd.read_csv(path).reset_index().rename(columns={"index": "row_id"})
    return df.merge(pred, on="row_id", how="left")

# Bring in whatever predictions exist
for predfile in ["freq_logit_preds", "freq_glm_preds", "sev_glm_preds", "sev_gbr_preds", "pp_tweedie"]:
    test = merge_pred(test, predfile)

# Combine into pure premium variants (only if both ingredients exist)
def safe_mul(df, a, b, out):
    if a in df.columns and b in df.columns:
        df[out] = df[a] * df[b]
    return df

test = safe_mul(test, "p_claim_logit", "sev_hat_glm", "pp_logit_x_sev_glm")
test = safe_mul(test, "p_claim_logit", "sev_hat_gbr", "pp_logit_x_sev_gbr")
test = safe_mul(test, "pred_freq_glm", "sev_hat_glm", "pp_glm_x_sev_glm")
test = safe_mul(test, "pred_freq_glm", "sev_hat_gbr", "pp_glm_x_sev_gbr")

# Metrics
if "p_claim_logit" in test.columns:
    auc = roc_auc_score(test["claim_occurred"], test["p_claim_logit"])
    cm  = confusion_matrix(test["claim_occurred"], (test["p_claim_logit"] > 0.5).astype(int))
    print("AUC (logit):", round(auc, 4), "\nConfusion:\n", cm)

def RMSE(y_true, y_pred):
    """Version-agnostic RMSE (sqrt of MSE), skipping NaNs."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return np.nan
    return np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))

y = test["claim_amount"].astype(float)

for col in ["pp_logit_x_sev_gbr","pp_logit_x_sev_glm","pp_glm_x_sev_gbr","pp_glm_x_sev_glm","pp_tweedie"]:
    if col in test.columns:
        print(f"{col} RMSE:", f"{RMSE(y, test[col]):,.2f}")

# Risk deciles + export
pred_for_deciles = next((c for c in
                         ["pp_logit_x_sev_gbr","pp_logit_x_sev_glm","pp_glm_x_sev_gbr","pp_glm_x_sev_glm","pp_tweedie"]
                         if c in test.columns), None)

if pred_for_deciles:
    test["risk_decile"] = pd.qcut(
        test[pred_for_deciles].rank(method="first"),
        10, labels=False
    ) + 1

# Choose existing columns only
cols = [c for c in [
    "row_id","region","driver_age","exposure",
    "claim_occurred","claim_amount",
    "p_claim_logit","pred_freq_glm",
    "sev_hat_glm","sev_hat_gbr",
    "pp_logit_x_sev_glm","pp_logit_x_sev_gbr",
    "pp_glm_x_sev_glm","pp_glm_x_sev_gbr",
    "pp_tweedie","risk_decile"
] if c in test.columns]

out_path = "data/processed/test_scored.csv"
test[cols].to_csv(out_path, index=False)
print(f"Wrote {out_path}")
