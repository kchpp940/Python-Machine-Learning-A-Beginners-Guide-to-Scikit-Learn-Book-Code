import json
import pickle
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union, List
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

from .config import (
    get_model_read_path,
    get_write_path_for_model,
    get_write_path_for_metadata,
    MODELS_DIR,
    MODELS_METADATA_DIR,
    RANDOM_STATE,
)
from .prediction_service import PredictionResult


def _get_metadata_path(model_path: Union[str, Path]) -> Path:
    model_path = Path(model_path)
    return get_write_path_for_metadata(f"{model_path.stem}_metadata.json")


class ModelService:
    def __init__(self, models_dir: Optional[Union[str, Path]] = None):
        if models_dir is None:
            self.models_dir = MODELS_DIR
        else:
            self.models_dir = Path(models_dir)
        self.metadata_dir = MODELS_METADATA_DIR

    def save_run(
        self,
        model: Any,
        run_id: str,
        X_train: Union[np.ndarray, pd.DataFrame],
        y_train: Union[np.ndarray, pd.Series],
        X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_test: Optional[Union[np.ndarray, pd.Series]] = None,
        feature_names: Optional[List[str]] = None,
        target_name: Optional[str] = None,
        tags: Optional[Dict[str, Any]] = None,
        method: str = "pickle",
    ) -> Dict[str, Any]:
        model.fit(X_train, y_train)

        scores: Dict[str, float] = {}
        is_classification = hasattr(model, "predict_proba")
        y_pred_train = model.predict(X_train)

        if is_classification:
            scores["train_score"] = float(accuracy_score(y_train, y_pred_train))
        else:
            scores["train_score"] = float(r2_score(y_train, y_pred_train))
            scores["train_mse"] = float(mean_squared_error(y_train, y_pred_train))

        if X_test is not None and y_test is not None:
            y_pred_test = model.predict(X_test)
            if is_classification:
                scores["test_score"] = float(accuracy_score(y_test, y_pred_test))
            else:
                scores["test_score"] = float(r2_score(y_test, y_pred_test))
                scores["test_mse"] = float(mean_squared_error(y_test, y_pred_test))

        if feature_names is None:
            if isinstance(X_train, pd.DataFrame):
                feature_names = list(X_train.columns)
            else:
                feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]

        metadata: Dict[str, Any] = {
            "run_id": run_id,
            "model_type": type(model).__name__,
            "sklearn_version": sklearn.__version__,
            "feature_names": feature_names,
            "n_features": len(feature_names),
            "target_name": target_name,
            "scores": scores,
            "saved_at": datetime.now().isoformat(),
            "random_state": RANDOM_STATE,
            "is_classification": is_classification,
        }

        if tags:
            metadata.update(tags)

        if run_id.endswith((".pkl", ".joblib")):
            model_path = get_write_path_for_model(Path(run_id).name)
        else:
            suffix = ".pkl" if method == "pickle" else ".joblib"
            model_path = get_write_path_for_model(f"{run_id}{suffix}")

        model_path.parent.mkdir(parents=True, exist_ok=True)

        if method == "pickle":
            with open(model_path, "wb") as f:
                pickle.dump(model, f)
        elif method == "joblib":
            import joblib
            joblib.dump(model, model_path)
        else:
            raise ValueError(f"Unknown method: {method}")

        metadata["path"] = str(model_path)
        metadata["save_method"] = method

        metadata_path = _get_metadata_path(model_path)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        print(f"✅ Run saved: {run_id}")
        print(f"   Model: {model_path}")
        print(f"   Metadata: {metadata_path}")

        return metadata

    def load_run(self, run_id: str, check_version: bool = True):
        if run_id.endswith((".pkl", ".joblib")):
            model_path = get_model_read_path(run_id)
        else:
            model_path = get_model_read_path(run_id)

        if not model_path.exists():
            raise FileNotFoundError(f"Run not found: {run_id}")

        suffix = model_path.suffix.lower()
        if suffix in (".pkl", ".pickle"):
            with open(model_path, "rb") as f:
                model = pickle.load(f)
        elif suffix == ".joblib":
            import joblib
            model = joblib.load(model_path)
        else:
            raise ValueError(f"Unknown format: {suffix}")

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
                    f"Model saved with sklearn {saved_version}, current is {current_version}"
                )

        return model, metadata

    def predict_from_run(
        self,
        run_id: str,
        X: Union[np.ndarray, pd.DataFrame],
        return_probs: bool = False,
    ) -> PredictionResult:
        model, metadata = self.load_run(run_id)

        predictions = model.predict(X)
        probabilities = None

        if return_probs and hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X)

        return PredictionResult(
            predictions=predictions,
            probabilities=probabilities,
            model_type=metadata.get("model_type", ""),
            feature_names=metadata.get("feature_names", []),
            chapter=metadata.get("chapter", ""),
            metadata=metadata,
        )

    def list_runs(self) -> List[Dict[str, Any]]:
        runs = []
        for model_file in sorted(self.models_dir.glob("*.pkl")):
            metadata_path = _get_metadata_path(model_file)
            metadata = {}
            if metadata_path.exists():
                with open(metadata_path, "r") as f:
                    metadata = json.load(f)
            runs.append({
                "run_id": model_file.name,
                "path": str(model_file),
                **metadata,
            })
        for model_file in sorted(self.models_dir.glob("*.joblib")):
            metadata_path = _get_metadata_path(model_file)
            metadata = {}
            if metadata_path.exists():
                with open(metadata_path, "r") as f:
                    metadata = json.load(f)
            runs.append({
                "run_id": model_file.name,
                "path": str(model_file),
                **metadata,
            })
        return runs


def list_runs() -> List[Dict[str, Any]]:
    return ModelService().list_runs()
