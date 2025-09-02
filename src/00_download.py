import kagglehub, shutil, os, glob

TARGET = "data/raw/insurance_auto.csv"

def main():
    path = kagglehub.dataset_download("samialyasin/insurance-data-personal-auto-line-of-business")
    os.makedirs("data/raw", exist_ok=True)

    # find the first CSV (or the largest if multiple)
    csvs = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
    if not csvs:
        raise SystemExit("No CSV files found in Kaggle dataset.")
    # pick the largest csv (safer)
    csv = max(csvs, key=lambda p: os.path.getsize(p))

    shutil.copyfile(csv, TARGET)
    print(f"Copied {csv} -> {TARGET}")

if __name__ == "__main__":
    main()
