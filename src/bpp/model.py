from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Tuple, Optional

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import ElasticNet

def build_model(name: str, scale_features: bool, random_state: int) -> Pipeline:
    name = name.lower().strip()

    steps = []
    # impute missing descriptors (if any remain)
    steps.append(("imputer", SimpleImputer(strategy="median")))

    if scale_features:
        steps.append(("scaler", StandardScaler()))

    if name == "random_forest":
        reg = RandomForestRegressor(
            n_estimators=600,
            random_state=random_state,
            n_jobs=-1
        )
    elif name in ("gbrt", "gradient_boosting", "gb"):
        reg = GradientBoostingRegressor(random_state=random_state)
    elif name in ("elasticnet", "enet"):
        reg = ElasticNet(random_state=random_state, alpha=0.2, l1_ratio=0.4, max_iter=5000)
    else:
        raise ValueError(f"Unknown model '{name}'. Use: random_forest | gbrt | elasticnet")

    steps.append(("regressor", reg))
    return Pipeline(steps)
