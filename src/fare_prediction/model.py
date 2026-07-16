from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fare_prediction.features import normalize_model_frame


class FareModel:
    def __init__(self, artifact_path: Path):
        self.artifact_path = Path(artifact_path)
        self._bundle: dict[str, Any] | None = None
        self._lock = Lock()

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    @property
    def model_name(self) -> str | None:
        if not self._bundle:
            return None
        return self._bundle["config"]["model"]

    def load(self) -> None:
        if not self.artifact_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {self.artifact_path}")
        with self._lock:
            if self._bundle is None:
                self._bundle = joblib.load(self.artifact_path)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        self.load()
        assert self._bundle is not None
        config = self._bundle["config"]
        categorical = config["categorical_features"]
        numeric = config["numeric_features"]
        features = categorical + numeric
        model_input = normalize_model_frame(frame[features], categorical)
        encoder = self._bundle.get("encoder")
        if encoder is not None:
            model_input = encoder.transform(model_input)
        predictions = self._bundle["model"].predict(model_input)
        return np.clip(np.asarray(predictions, dtype=float), 0, None)
