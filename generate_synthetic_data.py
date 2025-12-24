import os
import random
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

# Ensure output directory exists
os.makedirs("data/raw", exist_ok=True)

BASE_SMILES = [
    "CCO",
    "CC(=O)O",
    "O=C(O)C(O)O",
    "CCN",
    "CCOC",
    "C1CCCCC1",
    "c1ccccc1",
    "CC(C)O",
    "CC(C)=O",
    "COC",
]

def generate_sample(smiles):
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    ring = Descriptors.RingCount(mol)
    hbond = Descriptors.NumHDonors(mol) + Descriptors.NumHAcceptors(mol)

    tg = 0.4 * mw + 15 * ring + 10 * hbond + random.gauss(0, 20)
    tm = tg + random.uniform(50, 150)
    td = tm + random.uniform(80, 250)

    return {
        "smiles": smiles,
        "tg_c": round(tg, 1),
        "tm_c": round(tm, 1),
        "td_c": round(td, 1),
    }

def main(n_samples=400):
    data = []
    for _ in range(n_samples):
        smi = random.choice(BASE_SMILES)
        data.append(generate_sample(smi))

    df = pd.DataFrame(data)
    df.to_csv("data/raw/synthetic_biopolymer_data.csv", index=False)
    print(f"Generated {len(df)} samples → data/raw/synthetic_biopolymer_data.csv")

if __name__ == "__main__":
    main()
