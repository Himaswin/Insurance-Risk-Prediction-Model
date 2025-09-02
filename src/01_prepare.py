import pandas as pd
from sklearn.model_selection import train_test_split
from _column_map import map_columns

RAW = "data/raw/insurance_auto.csv"

def main():
    df = pd.read_csv(RAW)
    df.columns = [c.strip() for c in df.columns]
    df = map_columns(df)

    # numeric coercions (if present)
    for c in ["exposure","driver_age","premium","claim_count","claim_amount"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["claim_occurred"] = df["claim_occurred"].fillna(0).astype(int)

    # no policy_start_date in this dataset -> stratified split
    trainval, test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["claim_occurred"]
    )

    trainval.to_csv("data/processed/trainval.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    print("Saved:", trainval.shape, test.shape)
    print("Columns:", sorted(df.columns.tolist()))

if __name__ == "__main__":
    main()
