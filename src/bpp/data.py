from __future__ import annotations
import pandas as pd
from typing import List, Tuple

def load_dataset(csv_path: str, targets: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(csv_path)

    if 'smiles' not in df.columns:
        raise ValueError("Dataset must contain a 'smiles' column.")

    missing = [t for t in targets if t not in df.columns]
    if missing:
        raise ValueError(f"Missing target columns: {missing}")

    X = df[['smiles']].copy()
    y = df[targets].copy()

    # drop rows where target missing
    mask = y.notna().all(axis=1) & X['smiles'].notna()
    X = X.loc[mask].reset_index(drop=True)
    y = y.loc[mask].reset_index(drop=True)
    return X, y
