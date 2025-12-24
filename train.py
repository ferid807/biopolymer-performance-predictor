from __future__ import annotations
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.bpp.config import TrainConfig
from src.bpp.data import load_dataset
from src.bpp.features import featurize_smiles, drop_invalid_rows
from src.bpp.model import build_model
from src.bpp.evaluate import regression_metrics
from src.bpp.utils import ensure_dir, save_json

import joblib
import matplotlib.pyplot as plt

def parse_args():
    p = argparse.ArgumentParser(description="Train ML models for biopolymer property prediction.")
    p.add_argument("--data", required=True, help="Path to CSV dataset with 'smiles' and target columns.")
    p.add_argument("--targets", nargs="+", required=True, help="Target column(s) to train, e.g. tg_c tm_c")
    p.add_argument("--model", default="random_forest", help="Model type: random_forest | gbrt | elasticnet")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--random_state", type=int, default=42)
    p.add_argument("--no_scale", action="store_true", help="Disable feature scaling.")
    return p.parse_args()

def parity_plot(y_true, y_pred, title: str, outpath: Path):
    plt.figure()
    plt.scatter(y_true, y_pred)
    mn = min(float(min(y_true)), float(min(y_pred)))
    mx = max(float(max(y_true)), float(max(y_pred)))
    plt.plot([mn, mx], [mn, mx])
    plt.xlabel("True")
    plt.ylabel("Predicted")
    plt.title(title)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def main():
    args = parse_args()
    cfg = TrainConfig(
        random_state=args.random_state,
        test_size=args.test_size,
        model=args.model,
        scale_features=not args.no_scale,
    )

    X_smiles, y = load_dataset(args.data, args.targets)
    X_feat = featurize_smiles(X_smiles)
    X_feat, y = drop_invalid_rows(X_feat, y)

    # descriptors only
    X = X_feat.drop(columns=["smiles"])

    reports_dir = ensure_dir("reports")
    metrics_dir = ensure_dir(reports_dir / "metrics")
    figs_dir = ensure_dir(reports_dir / "figures")
    models_dir = ensure_dir("models")

    for target in args.targets:
        y_target = y[target].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_target, test_size=cfg.test_size, random_state=cfg.random_state
        )

        pipe = build_model(cfg.model, cfg.scale_features, cfg.random_state)
        pipe.fit(X_train, y_train)

        pred_train = pipe.predict(X_train)
        pred_test = pipe.predict(X_test)

        m_train = regression_metrics(y_train, pred_train)
        m_test = regression_metrics(y_test, pred_test)

        out_name = f"{cfg.model}__{target}"
        model_out_dir = models_dir / out_name
        model_out_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(pipe, model_out_dir / "model.joblib")

        # save metadata
        meta = {
            "model": cfg.model,
            "target": target,
            "n_samples": int(len(X)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "features": list(X.columns),
            "train_metrics": m_train,
            "test_metrics": m_test,
        }
        save_json(meta, metrics_dir / f"{out_name}.json")

        parity_plot(y_test, pipe.predict(X_test), f"Parity plot: {out_name}", figs_dir / f"parity__{out_name}.png")

        print(f"\nTarget: {target}")
        print(f"Saved model -> {model_out_dir / 'model.joblib'}")
        print(f"Test metrics: {m_test}")

if __name__ == "__main__":
    main()
