import os
import json
import pickle
import joblib
import warnings
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator


RANDOM_STATE = 42


class ModelCompatibilityError(Exception):
    pass


class FeatureMismatchError(Exception):
    pass


def _get_model_info(model: BaseEstimator) -> Dict[str, Any]:
    info = {
        "model_type": type(model).__name__,
        "module": type(model).__module__,
    }
    if hasattr(model, "get_params"):
        try:
            info["params"] = model.get_params()
        except Exception:
            info["params"] = {}
    return info


def _get_feature_names(X: Any) -> Optional[List[str]]:
    if hasattr(X, "columns"):
        return list(X.columns)
    if hasattr(X, "feature_names"):
        return list(X.feature_names)
    return None


def _get_feature_count(X: Any) -> int:
    if hasattr(X, "shape"):
        return X.shape[1] if len(X.shape) > 1 else 1
    if isinstance(X, (list, tuple)):
        return len(X[0]) if X and isinstance(X[0], (list, tuple, np.ndarray)) else 1
    return 1


def save_model(
    model: BaseEstimator,
    filepath: str,
    X: Optional[Any] = None,
    y: Optional[Any] = None,
    feature_names: Optional[List[str]] = None,
    target_name: Optional[str] = None,
    additional_metadata: Optional[Dict[str, Any]] = None,
    method: str = "joblib",
) -> Dict[str, Any]:
    metadata = {
        "sklearn_version": sklearn.__version__,
        "python_version": os.sys.version.split()[0],
        "saved_at": datetime.now().isoformat(),
        "model_info": _get_model_info(model),
    }

    if feature_names is not None:
        metadata["feature_names"] = feature_names
    elif X is not None:
        names = _get_feature_names(X)
        if names is not None:
            metadata["feature_names"] = names

    if X is not None:
        metadata["n_features"] = _get_feature_count(X)

    if target_name is not None:
        metadata["target_name"] = target_name

    if y is not None:
        if hasattr(y, "name"):
            metadata["target_name"] = y.name
        if hasattr(y, "dtype"):
            metadata["target_dtype"] = str(y.dtype)
        if hasattr(y, "unique"):
            try:
                unique_vals = y.unique() if hasattr(y, "unique") else np.unique(y)
                if len(unique_vals) <= 20:
                    metadata["target_classes"] = sorted([str(v) for v in unique_vals])
            except Exception:
                pass

    if additional_metadata:
        metadata.update(additional_metadata)

    metadata_path = filepath.rsplit(".", 1)[0] + "_metadata.json"

    if method == "joblib":
        joblib.dump(model, filepath)
    elif method == "pickle":
        with open(filepath, "wb") as f:
            pickle.dump(model, f)
    else:
        raise ValueError(f"Unknown save method: {method}. Use 'joblib' or 'pickle'.")

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"Model saved to: {filepath}")
    print(f"Metadata saved to: {metadata_path}")

    return metadata


def load_model(
    filepath: str,
    check_version: bool = True,
    verbose: bool = True,
) -> tuple[BaseEstimator, Dict[str, Any]]:
    metadata_path = filepath.rsplit(".", 1)[0] + "_metadata.json"
    metadata = {}

    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        if verbose:
            print(f"Loaded metadata from: {metadata_path}")
    else:
        warnings.warn(
            f"No metadata file found at {metadata_path}. "
            "Model may not be compatible with current environment.",
            UserWarning,
        )

    if filepath.endswith(".joblib"):
        model = joblib.load(filepath)
    else:
        with open(filepath, "rb") as f:
            model = pickle.load(f)

    if verbose:
        model_type = type(model).__name__
        print(f"Loaded {model_type} from: {filepath}")

    if check_version and metadata.get("sklearn_version"):
        saved_version = metadata["sklearn_version"]
        current_version = sklearn.__version__
        if saved_version != current_version:
            warnings.warn(
                f"Model was saved with scikit-learn {saved_version}, "
                f"but current version is {current_version}. "
                "This may cause compatibility issues.",
                UserWarning,
            )

    return model, metadata


def _validate_features(X: Any, metadata: Dict[str, Any]) -> None:
    if not metadata:
        return

    expected_n_features = metadata.get("n_features")
    if expected_n_features is not None:
        actual_n_features = _get_feature_count(X)
        if actual_n_features != expected_n_features:
            raise FeatureMismatchError(
                f"Feature count mismatch. Expected {expected_n_features} features, "
                f"but got {actual_n_features} features."
            )

    expected_feature_names = metadata.get("feature_names")
    if expected_feature_names:
        actual_feature_names = _get_feature_names(X)
        if actual_feature_names:
            if list(actual_feature_names) != list(expected_feature_names):
                warnings.warn(
                    f"Feature names mismatch.\n"
                    f"Expected: {expected_feature_names}\n"
                    f"Got: {actual_feature_names}",
                    UserWarning,
                )


def predict(
    model: BaseEstimator,
    X: Any,
    metadata: Optional[Dict[str, Any]] = None,
    validate: bool = True,
) -> np.ndarray:
    if validate and metadata:
        _validate_features(X, metadata)
    return model.predict(X)


def predict_proba(
    model: BaseEstimator,
    X: Any,
    metadata: Optional[Dict[str, Any]] = None,
    validate: bool = True,
) -> np.ndarray:
    if validate and metadata:
        _validate_features(X, metadata)
    if not hasattr(model, "predict_proba"):
        raise AttributeError(f"{type(model).__name__} does not support predict_proba")
    return model.predict_proba(X)


def train_and_save_model(
    model: BaseEstimator,
    X_train: Any,
    y_train: Any,
    save_path: str,
    X_test: Optional[Any] = None,
    y_test: Optional[Any] = None,
    feature_names: Optional[List[str]] = None,
    target_name: Optional[str] = None,
    additional_metadata: Optional[Dict[str, Any]] = None,
    method: str = "joblib",
) -> tuple[BaseEstimator, Dict[str, Any], Dict[str, float]]:
    model.fit(X_train, y_train)

    train_score = model.score(X_train, y_train)
    scores = {"train_score": train_score}

    if X_test is not None and y_test is not None:
        test_score = model.score(X_test, y_test)
        scores["test_score"] = test_score

    if additional_metadata is None:
        additional_metadata = {}
    additional_metadata["scores"] = scores

    metadata = save_model(
        model=model,
        filepath=save_path,
        X=X_train,
        y=y_train,
        feature_names=feature_names,
        target_name=target_name,
        additional_metadata=additional_metadata,
        method=method,
    )

    return model, metadata, scores


def load_and_predict(
    model_path: str,
    X: Any,
    predict_method: str = "predict",
    check_version: bool = True,
    validate_features: bool = True,
) -> np.ndarray:
    model, metadata = load_model(model_path, check_version=check_version)

    if predict_method == "predict":
        return predict(model, X, metadata, validate=validate_features)
    elif predict_method == "predict_proba":
        return predict_proba(model, X, metadata, validate=validate_features)
    else:
        raise ValueError(f"Unknown predict method: {predict_method}")
