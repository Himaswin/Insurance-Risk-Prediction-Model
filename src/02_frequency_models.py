import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
import statsmodels.api as sm
import statsmodels.formula.api as smf

trainval = pd.read_csv("data/processed/trainval.csv")
test = pd.read_csv("data/processed/test.csv")

# Exclude targets/IDs and any synthetic generator columns
BASE_EXCLUDE = {"policy_id","claim_occurred","claim_count","claim_amount","exposure"}
LEAKY_SUBSTR = ("Claims_", "Discount", "Adjustment")

candidates = [c for c in trainval.columns if c not in BASE_EXCLUDE]
safe = [c for c in candidates if not any(sub in c for sub in LEAKY_SUBSTR)]

NUM = [c for c in safe if trainval[c].dtype.kind in "if"]
CAT = [c for c in safe if trainval[c].dtype.kind not in "if"]

print("Frequency NUM features:", NUM)
print("Frequency CAT features:", CAT)

if not NUM and not CAT:
    raise SystemExit("No usable features found after exclusions.")

# Logistic Regression (probability of claim)
pre = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ],
    remainder="drop",
)

logit = Pipeline([
    ("pre", pre),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
])
logit.fit(trainval[NUM + CAT], trainval["claim_occurred"])
test["p_claim_logit"] = logit.predict_proba(test[NUM + CAT])[:, 1]

auc = roc_auc_score(test["claim_occurred"], test["p_claim_logit"])
cm = confusion_matrix(test["claim_occurred"], (test["p_claim_logit"]>0.5).astype(int))
print("AUC (logit):", round(auc, 4))
print("Confusion matrix @0.5 threshold:\n", cm)

test[["p_claim_logit"]].to_csv("data/processed/freq_logit_preds.csv", index=False)

# Poisson GLM (expected count) with exposure offset
terms = [*NUM, *[f"C({c})" for c in CAT]]
formula = "claim_count ~ " + " + ".join(terms) if terms else "claim_count ~ 1"

freq_glm = smf.glm(
    formula=formula, data=trainval,
    family=sm.families.Poisson(),
    offset=np.log(trainval["exposure"])
).fit()

test["pred_freq_glm"] = freq_glm.predict(test, offset=np.log(test["exposure"]))
test[["pred_freq_glm"]].to_csv("data/processed/freq_glm_preds.csv", index=False)
