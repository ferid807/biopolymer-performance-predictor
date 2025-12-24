from dataclasses import dataclass
from typing import List, Optional

@dataclass
class TrainConfig:
    random_state: int = 42
    test_size: float = 0.2
    cv_folds: int = 5

    # model options: 'random_forest', 'gbrt', 'elasticnet'
    model: str = "random_forest"

    # RDKit descriptor list is defined in features.py
    scale_features: bool = True  # helpful for linear models
