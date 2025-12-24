from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Iterable, List, Tuple, Optional

# RDKit imports
from rdkit import Chem
from rdkit.Chem import Descriptors

# A curated descriptor set: relatively stable, numeric, and widely used.
# You can add/remove descriptors here.
DESCRIPTOR_FUNCS = [
    ("MolWt", Descriptors.MolWt),
    ("MolLogP", Descriptors.MolLogP),
    ("TPSA", Descriptors.TPSA),
    ("NumHDonors", Descriptors.NumHDonors),
    ("NumHAcceptors", Descriptors.NumHAcceptors),
    ("NumRotatableBonds", Descriptors.NumRotatableBonds),
    ("RingCount", Descriptors.RingCount),
    ("HeavyAtomCount", Descriptors.HeavyAtomCount),
    ("NHOHCount", Descriptors.NHOHCount),
    ("NOCount", Descriptors.NOCount),
    ("FractionCSP3", Descriptors.FractionCSP3),
    ("MolMR", Descriptors.MolMR),
]

def smiles_to_mol(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    return mol

def compute_descriptors(smiles_list: Iterable[str]) -> pd.DataFrame:
    rows = []
    bad = 0
    for s in smiles_list:
        mol = smiles_to_mol(str(s))
        if mol is None:
            bad += 1
            rows.append([np.nan] * len(DESCRIPTOR_FUNCS))
            continue
        rows.append([float(fn(mol)) for _, fn in DESCRIPTOR_FUNCS])

    df = pd.DataFrame(rows, columns=[n for n, _ in DESCRIPTOR_FUNCS])
    if bad > 0:
        # keep as NaN; the pipeline will drop or impute (we drop by default)
        pass
    return df

def featurize_smiles(df_smiles: pd.DataFrame) -> pd.DataFrame:
    if 'smiles' not in df_smiles.columns:
        raise ValueError("Input must have a 'smiles' column.")
    feats = compute_descriptors(df_smiles['smiles'].tolist())
    out = pd.concat([df_smiles[['smiles']].reset_index(drop=True), feats], axis=1)
    return out

def drop_invalid_rows(X_feat: pd.DataFrame, y: Optional[pd.DataFrame] = None):
    mask = X_feat.drop(columns=['smiles']).notna().all(axis=1)
    Xc = X_feat.loc[mask].reset_index(drop=True)
    if y is None:
        return Xc
    yc = y.loc[mask].reset_index(drop=True)
    return Xc, yc
