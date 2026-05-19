import os
import json
import pickle
import warnings
from typing import Any, Dict, Tuple, Optional, Union
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 42


def _get_metadata_path(model_path: str) -> str:
    path = Path(model_path)
    return str(path.with_name(f"{path.stem}_metadata.json"))


def _validate_features(X: Any, metadata: Dict) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        feature_names = metadata.get("feature_names")
        if feature_names:
            missing = set(feature_names) - set(X.columns)
            if missing:
                raise ValueError(f"Missing required features: {missing}")
            X = X[feature_names].values
        else:
            X = X.values
    elif isinstance(X, list):
        X = np.array(X)
    elif not isinstance(X, np.ndarray):
        raise TypeError(f"Unsupported input type: {type(X)}. Expected DataFrame, list, or ndarray.")

    expected_n_features = metadata.get("n_features")
    if expected_n_features and X.shape[1] != expected_n_features:
        raise ValueError(
            f"Feature count mismatch: expected {expected_n_features}, got {X.shape[1]}"
        )
    return X


def load_model(model_path: str) -> Tuple[Any, Dict]:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    metadata_path = _get_metadata_path(model_path)
    if not os.path.exists(metadata_path):
        warnings.warn(f"Metadata file not found: {metadata_path}. Proceeding without validation.")
        metadata = {}
    else:
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

    with open(model_path, "rb") as f:
        if model_path.endswith(".joblib"):
            import joblib
            model = joblib.load(f)
        else:
            model = pickle.load(f)

    return model, metadata


def predict(
    model: Any,
    X: Any,
    metadata: Optional[Dict] = None,
    return_probs: bool = False,
) -> Union[np.ndarray, Dict]:
    if metadata is not None:
        X = _validate_features(X, metadata)

    predictions = model.predict(X)

    if return_probs and hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        return {
            "predictions": predictions,
            "probabilities": probabilities,
            "class_names": metadata.get("target_classes", []) if metadata else [],
        }

    return predictions


def load_and_predict(
    model_path: str,
    X: Any,
    return_probs: bool = False,
) -> Dict:
    model, metadata = load_model(model_path)
    result = predict(model, X, metadata, return_probs=return_probs)

    if isinstance(result, dict):
        return {
            "model_path": model_path,
            "model_type": metadata.get("model_info", {}).get("model_type", "unknown"),
            "chapter": metadata.get("chapter", "unknown"),
            **result,
        }
    return {
        "model_path": model_path,
        "model_type": metadata.get("model_info", {}).get("model_type", "unknown"),
        "chapter": metadata.get("chapter", "unknown"),
        "predictions": result,
    }


def train_and_save_model(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    save_path: str,
    X_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
    feature_names: Optional[list] = None,
    target_name: Optional[str] = None,
    additional_metadata: Optional[Dict] = None,
    method: str = "pickle",
) -> Tuple[Any, Dict, Dict]:
    model.fit(X_train, y_train)

    scores = {}
    if X_test is not None and y_test is not None:
        scores["test_score"] = model.score(X_test, y_test)
    scores["train_score"] = model.score(X_train, y_train)

    import sklearn
    metadata = {
        "sklearn_version": sklearn.__version__,
        "python_version": os.sys.version.split()[0],
        "saved_at": pd.Timestamp.now().isoformat(),
        "model_info": {
            "model_type": type(model).__name__,
            "module": type(model).__module__,
            "params": model.get_params(),
        },
        "feature_names": feature_names,
        "n_features": X_train.shape[1],
        "target_name": target_name,
        "target_dtype": str(y_train.dtype),
        "target_classes": sorted(list(map(str, np.unique(y_train)))),
    }
    if additional_metadata:
        metadata.update(additional_metadata)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, "wb") as f:
        if method == "joblib":
            import joblib
            joblib.dump(model, f)
        else:
            pickle.dump(model, f)

    metadata_path = _get_metadata_path(save_path)
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    return model, metadata, scores
