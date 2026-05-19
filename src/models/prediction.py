from dataclasses import dataclass, field
from typing import Any, Optional, Union, List, Dict
import numpy as np
import pandas as pd

from .utils import load_model, predict as _model_predict


@dataclass
class PredictionResult:
    predictions: np.ndarray
    probabilities: Optional[np.ndarray] = None
    model_type: str = ""
    feature_names: List[str] = field(default_factory=list)
    chapter: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self, X: Optional[Union[np.ndarray, pd.DataFrame]] = None) -> pd.DataFrame:
        data = {"prediction": self.predictions}
        if self.probabilities is not None:
            for i in range(self.probabilities.shape[1]):
                data[f"prob_class_{i}"] = self.probabilities[:, i]
        if X is not None:
            if isinstance(X, pd.DataFrame):
                for col in X.columns:
                    data[col] = X[col].values
            else:
                for i in range(X.shape[1]):
                    data[f"feature_{i}"] = X[:, i]
        return pd.DataFrame(data)


def predict(
    model_path: str,
    X: Union[np.ndarray, pd.DataFrame],
    return_probs: bool = False,
    check_version: bool = True,
) -> PredictionResult:
    model, metadata = load_model(model_path, check_version=check_version)

    predictions, probabilities = _model_predict(
        model, X, metadata=metadata, return_probs=return_probs
    )

    return PredictionResult(
        predictions=predictions,
        probabilities=probabilities,
        model_type=metadata.get("model_type", ""),
        feature_names=metadata.get("feature_names", []),
        chapter=metadata.get("chapter", ""),
        metadata=metadata,
    )
