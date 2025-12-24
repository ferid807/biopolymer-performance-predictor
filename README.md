# Biopolymer Performance Predictor

Predict **mechanical** and **thermal** properties of (bio)polymers from **molecular descriptors** computed from SMILES using **RDKit**, then train classical ML regressors (Random Forest / Gradient Boosting / ElasticNet).

This repo is designed to be **fully runnable** on your laptop (VS Code) with a clean, “official” structure:
- reproducible training (`train.py`)
- evaluation reports + plots
- saved models
- one-command inference (`predict.py`)
- example dataset template

> ⚠️ You must provide your own dataset (CSV). A template is included.

---

## Project structure

```
biopolymer-performance-predictor/
  data/
    raw/
      example_template.csv
  models/                # saved models + scalers
  reports/
    metrics/             # JSON metrics
    figures/             # plots
  src/
    bpp/
      __init__.py
      config.py
      data.py
      features.py
      model.py
      evaluate.py
      utils.py
  train.py
  predict.py
  requirements.txt
  .gitignore
  LICENSE
```

---

## Dataset format (CSV)

Create a CSV with at least:

- `smiles` : SMILES string for each repeating unit / representative molecule
- one or more **target** columns, e.g.:
  - `tensile_strength_mpa`
  - `youngs_modulus_gpa`
  - `tg_c` (glass transition)
  - `tm_c` (melting temperature)
  - `td_5pct_c` (decomposition temperature at 5% mass loss)

Example: `data/raw/my_dataset.csv`

> Tip: if you don’t have SMILES for polymers, use representative monomers / oligomers / repeat-unit fragments consistently.

---

## Quickstart

### 1) Create environment + install

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS/Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If RDKit fails to install via `pip`, use **conda**:
```bash
conda create -n bpp python=3.11 -y
conda activate bpp
conda install -c conda-forge rdkit scikit-learn pandas numpy matplotlib -y
pip install joblib pyyaml tqdm
```

### 2) Train models

```bash
python train.py --data data/raw/my_dataset.csv --targets tg_c tm_c --model random_forest
```

Artifacts will be created in:
- `models/`
- `reports/metrics/`
- `reports/figures/`

### 3) Predict with a trained model

```bash
python predict.py --model_dir models/random_forest__tg_c --smiles "CC(=O)O" "O=C(O)C(O)(O)O"
```

---

## VS Code run steps

1. Open VS Code → **File → Open Folder…** → choose this repo folder.
2. Install the **Python** extension (Microsoft).
3. Select interpreter:
   - `Ctrl+Shift+P` → “Python: Select Interpreter” → pick `.venv` (or `bpp` conda env).
4. In the VS Code terminal, run:
   - `pip install -r requirements.txt`
   - `python train.py ...`

---

## GitHub upload (CLI)

```bash
git init
git add .
git commit -m "Initial commit: Biopolymer Performance Predictor"
git branch -M main
git remote add origin https://github.com/<your-username>/biopolymer-performance-predictor.git
git push -u origin main
```

---

## Notes

- The pipeline uses **RDKit descriptors** (a curated list) + optional preprocessing.
- Supports **multi-target** training by training one model per target (simpler and more reliable).
- You can add new models in `src/bpp/model.py`.

---

## License

MIT (see LICENSE).
