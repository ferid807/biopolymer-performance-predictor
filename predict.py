from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import joblib

from src.bpp.features import featurize_smiles, drop_invalid_rows

def parse_args():
    p = argparse.ArgumentParser(description="Predict biopolymer properties from SMILES.")
    p.add_argument("--model_dir", required=True, help="Path to trained model directory (contains model.joblib).")
    p.add_argument("--smiles", nargs="+", required=True, help="One or more SMILES strings.")
    p.add_argument("--out", default="", help="Optional output CSV path.")
    return p.parse_args()

def main():
    args = parse_args()
    model_path = Path(args.model_dir) / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at: {model_path}")

    pipe = joblib.load(model_path)

    df = pd.DataFrame({"smiles": args.smiles})
    X_feat = featurize_smiles(df)
    X_feat = drop_invalid_rows(X_feat)
    X = X_feat.drop(columns=["smiles"])

    preds = pipe.predict(X)

    out_df = pd.DataFrame({"smiles": X_feat["smiles"], "prediction": preds})
    print(out_df.to_string(index=False))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(args.out, index=False)
        print(f"Saved predictions -> {args.out}")

if __name__ == "__main__":
    main()
