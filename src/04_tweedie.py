import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import TweedieRegressor

trainval = pd.read_csv("data/processed/trainval.csv")
test = pd.read_csv("data/processed/test.csv")

EXCLUDE = {"policy_id","claim_occurred","claim_count","claim_amount","exposure"}
NUM = [c for c in trainval.columns if trainval[c].dtype.kind in "if" and c not in EXCLUDE]
CAT = [c for c in trainval.columns if trainval[c].dtype.kind not in "if" and c not in EXCLUDE]

pre = ColumnTransformer([
    ("num", StandardScaler(), NUM),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)
], remainder="drop")

tw = Pipeline([
    ("pre", pre),
    ("tw", TweedieRegressor(power=1.5, alpha=1e-4, link="log", max_iter=2000))
])

tw.fit(trainval[NUM+CAT], trainval["claim_amount"])
test["pp_tweedie"] = tw.predict(test[NUM+CAT])
test[["pp_tweedie"]].to_csv("data/processed/pp_tweedie.csv", index=False)
