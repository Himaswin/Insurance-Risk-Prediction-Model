import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor

trainval = pd.read_csv("data/processed/trainval.csv")
test = pd.read_csv("data/processed/test.csv")

BASE_EXCLUDE = {"policy_id","claim_occurred","claim_count","claim_amount","exposure"}
LEAKY_SUBSTR = ("Claims_", "Discount", "Adjustment")

candidates = [c for c in trainval.columns if c not in BASE_EXCLUDE]
safe = [c for c in candidates if not any(sub in c for sub in LEAKY_SUBSTR)]

NUM = [c for c in safe if trainval[c].dtype.kind in "if"]
CAT = [c for c in safe if trainval[c].dtype.kind not in "if"]

print("Severity NUM features:", NUM)
print("Severity CAT features:", CAT)

sev_tr = trainval[trainval["claim_amount"] > 0].copy()
if sev_tr.empty:
    raise SystemExit("No positive claim_amount rows for severity training.")

# Gamma GLM (log link)
terms = [*NUM, *[f"C({c})" for c in CAT]]
formula = "claim_amount ~ " + " + ".join(terms) if terms else "claim_amount ~ 1"

sev_glm = smf.glm(
    formula=formula, data=sev_tr,
    family=sm.families.Gamma(sm.families.links.log())
).fit()

test["sev_hat_glm"] = sev_glm.predict(test)
test[["sev_hat_glm"]].to_csv("data/processed/sev_glm_preds.csv", index=False)

# Gradient Boosting on log(cost)
pre = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ],
    remainder="drop",
)

gbr = Pipeline([
    ("pre", pre),
    ("gbr", GradientBoostingRegressor(
        n_estimators=600, learning_rate=0.03, max_depth=3,
        subsample=0.8, random_state=42
    )),
])
gbr.fit(sev_tr[NUM + CAT], np.log1p(sev_tr["claim_amount"]))
test["sev_hat_gbr"] = np.expm1(gbr.predict(test[NUM + CAT]))
test[["sev_hat_gbr"]].to_csv("data/processed/sev_gbr_preds.csv", index=False)
