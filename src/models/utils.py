import os
import json
import pickle
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

from ..config import (
    get_model_read_path,
    get_write_path_for_model,
    get_write_path_for_metadata,
    MODELS_DIR,
    MODELS_METADATA_DIR,
    RANDOM_STATE,
)


def _get_metadata_path(model_path: Union[str, Path]) -> Path:
    model_path = Path(model_path)
    return get_write_path_for_metadata(f"{model_path.stem}_metadata.json")


def train_and_save_model(
    model: Any,
    X_train: Union[np.ndarray, pd.DataFrame],
    y_train: Union[np.ndarray, pd.Series],
    save_path: Optional[Union[str, Path]] = None,
    X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    y_test: Optional[Union[np.ndarray, pd.Series]] = None,
    feature_names: Optional[list] = None,
    target_name: Optional[str] = None,
    additional_metadata: Optional[Dict] = None,
    method: str = "pickle",
) -> Tuple[Any, Dict, Dict]:
    model.fit(X_train, y_train)

    scores: Dict[str, float] = {}
    y_pred_train = model.predict(X_train)
    scores["train_score"] = float(accuracy_score(y_train, y_pred_train)) if hasattr(model, "predict_proba") else float(r2_score(y_train, y_pred_train))

    if X_test is not None and y_test is not None:
        y_pred_test = model.predict(X_test)
        scores["test_score"] = float(accuracy_score(y_test, y_pred_test)) if hasattr(model, "predict_proba") else float(r2_score(y_test, y_pred_test))

    if feature_names is None:
        if isinstance(X_train, pd.DataFrame):
            feature_names = list(X_train.columns)
        else:
            feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]

    metadata: Dict[str, Any] = {
        "model_type": type(model).__name__,
        "sklearn_version": sklearn.__version__,
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "target_name": target_name,
        "scores": scores,
        "saved_at": datetime.now().isoformat(),
        "random_state": RANDOM_STATE,
    }

    if additional_metadata:
        metadata.update(additional_metadata)

    if save_path is None:
        save_path = get_write_path_for_model(f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl")
    else:
        save_path = Path(save_path)
        save_path = get_write_path_for_model(save_path.name)

    save_path.parent.mkdir(parents=True, exist_ok=True)

    if method == "pickle":
        with open(save_path, "wb") as f:
            pickle.dump(model, f)
    elif method == "joblib":
        import joblib
        joblib.dump(model, save_path)
    else:
        raise ValueError(f"Unknown save method: {method}. Use 'pickle' or 'joblib'.")

    metadata["path"] = str(save_path)
    metadata["save_method"] = method

    metadata_path = _get_metadata_path(save_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"✅ Model saved to: {save_path}")
    print(f"📝 Metadata saved to: {metadata_path}")

    return model, metadata, scores


def load_model(
    model_path: Union[str, Path],
    check_version: bool = True,
) -> Tuple[Any, Dict]:
    model_path = Path(model_path)

    if not model_path.exists():
        alt_path = get_model_read_path(str(model_path))
        if alt_path.exists() and alt_path != model_path:
            model_path = alt_path

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    suffix = model_path.suffix.lower()
    if suffix in (".pkl", ".pickle"):
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    elif suffix == ".joblib":
        import joblib
        model = joblib.load(model_path)
    else:
        raise ValueError(f"Unknown model format: {suffix}")

    metadata_path = _get_metadata_path(model_path)
    metadata: Dict[str, Any] = {}
    if metadata_path.exists():
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

    if check_version and metadata.get("sklearn_version"):
        saved_version = metadata["sklearn_version"]
        current_version = sklearn.__version__
        if saved_version != current_version:
            warnings.warn(
                f"Model was saved with scikit-learn {saved_version}, "
                f"but current version is {current_version}. "
                f"This may cause compatibility issues."
            )

    return model, metadata


def predict(
    model: Any,
    X: Union[np.ndarray, pd.DataFrame],
    metadata: Optional[Dict] = None,
    return_probs: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
    if metadata and metadata.get("feature_names"):
        expected_features = metadata["feature_names"]
        if isinstance(X, pd.DataFrame):
            actual_features = list(X.columns)
            if actual_features != expected_features:
                if set(actual_features) == set(expected_features):
                    X = X[expected_features]
                else:
                    warnings.warn(
                        f"Feature mismatch. Expected: {expected_features}, Got: {actual_features}"
                    )
        elif X.shape[1] != len(expected_features):
            warnings.warn(
                f"Feature count mismatch. Expected {len(expected_features)} features, got {X.shape[1]}"
            )

    predictions = model.predict(X)
    probabilities = None

    if return_probs and hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)

    if return_probs:
        return predictions, probabilities
    return predictions


def list_models(models_dir: Optional[Union[str, Path]] = None) -> list:
    if models_dir is None:
        models_dir = MODELS_DIR
    models_dir = Path(models_dir)

    models = []
    for model_file in models_dir.glob("*.pkl"):
        metadata_path = _get_metadata_path(model_file)
        metadata = {}
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
        models.append({
            "path": str(model_file),
            "name": model_file.stem,
            **metadata,
        })

    for model_file in models_dir.glob("*.joblib"):
        metadata_path = _get_metadata_path(model_file)
        metadata = {}
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
        models.append({
            "path": str(model_file),
            "name": model_file.stem,
            **metadata,
        })

    return models
