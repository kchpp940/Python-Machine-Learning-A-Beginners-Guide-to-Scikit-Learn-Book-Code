from __future__ import annotations

import os
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union, Tuple
from pathlib import Path

import numpy as np
import pandas as pd

from model_utils import load_model, predict as _predict, RANDOM_STATE


@dataclass
class PredictionInput:
    data: Union[List[List[float]], np.ndarray, pd.DataFrame]
    feature_names: Optional[List[str]] = None

    def to_numpy(self, expected_features: Optional[List[str]] = None) -> np.ndarray:
        if isinstance(self.data, pd.DataFrame):
            if expected_features:
                missing = set(expected_features) - set(self.data.columns)
                if missing:
                    raise ValueError(f"Missing required features: {missing}")
                extra = set(self.data.columns) - set(expected_features)
                if extra:
                    pass
                return self.data[expected_features].values
            return self.data.values
        elif isinstance(self.data, list):
            arr = np.array(self.data, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return arr
        elif isinstance(self.data, np.ndarray):
            arr = self.data.astype(np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return arr
        else:
            raise TypeError(f"Unsupported input type: {type(self.data)}")


@dataclass
class PredictionResult:
    model_path: str
    model_type: str
    chapter: str
    predictions: np.ndarray
    probabilities: Optional[np.ndarray] = None
    class_names: List[str] = field(default_factory=list)
    feature_names: List[str] = field(default_factory=list)
    confidence: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "model_path": self.model_path,
            "model_type": self.model_type,
            "chapter": self.chapter,
            "feature_names": self.feature_names,
            "predictions": self.predictions.tolist(),
        }
        if self.probabilities is not None:
            result["probabilities"] = self.probabilities.tolist()
            result["class_names"] = self.class_names
        if self.confidence is not None:
            result["confidence"] = self.confidence.tolist()
        return result

    def to_dataframe(self) -> pd.DataFrame:
        df = pd.DataFrame({
            "prediction": self.predictions,
        })
        if self.probabilities is not None and self.class_names:
            for i, class_name in enumerate(self.class_names):
                df[f"prob_{class_name}"] = self.probabilities[:, i]
        if self.confidence is not None:
            df["confidence"] = self.confidence
        return df

    def __str__(self) -> str:
        lines = [
            f"PredictionResult(model={self.model_type}, chapter={self.chapter})",
            f"  Samples: {len(self.predictions)}",
            f"  Predictions: {self.predictions[:5]}...",
        ]
        if self.confidence is not None:
            lines.append(f"  Confidence range: [{self.confidence.min():.4f}, {self.confidence.max():.4f}]")
        return "\n".join(lines)


class PredictionService:
    """
    Unified prediction service.

    The ONLY public entry point for prediction is predict_from_run().
    ALL internal logic (metadata loading, field alignment, confidence
    calculation, output formatting) is encapsulated here.
    """

    def __init__(self, models_dir: Optional[str] = None):
        self.models_dir = models_dir or os.getcwd()
        self._model_cache: Dict[str, Tuple[Any, Dict]] = {}

    def list_models(self) -> List[Dict[str, Any]]:
        model_files = []
        for ext in (".pkl", ".joblib"):
            for path in Path(self.models_dir).rglob(f"*{ext}"):
                metadata_path = path.with_name(f"{path.stem}_metadata.json")
                metadata = {}
                if metadata_path.exists():
                    with open(metadata_path, "r") as f:
                        metadata = json.load(f)
                model_files.append({
                    "path": str(path),
                    "chapter": metadata.get("chapter", "unknown"),
                    "model_type": metadata.get("model_info", {}).get("model_type", "unknown"),
                    "n_features": metadata.get("n_features", 0),
                    "feature_names": metadata.get("feature_names", []),
                    "task": metadata.get("task", "unknown"),
                })
        return sorted(model_files, key=lambda m: m["chapter"])

    def predict_from_run(
        self,
        model_path: str,
        input_data: Union[List[List[float]], np.ndarray, pd.DataFrame, str],
        output_format: str = "text",
    ) -> Union[str, pd.DataFrame, Dict[str, Any], PredictionResult]:
        """
        THE UNIFIED PREDICTION ENTRY POINT.

        Complete flow:
            1. Load model and metadata from run artifacts
            2. Validate and align input fields using metadata.feature_names
            3. Call model predict + predict_proba
            4. Compute confidence from probabilities
            5. Format output as requested

        Callers ONLY need to pass: model_path, input_data, output_format.
        """

        # Step 1: Load model + metadata
        if model_path in self._model_cache:
            model, metadata = self._model_cache[model_path]
        else:
            model, metadata = load_model(model_path)
            self._model_cache[model_path] = (model, metadata)

        # Step 2: Load input data and align fields
        if isinstance(input_data, str):
            input_data = pd.read_csv(input_data)

        input_obj = PredictionInput(data=input_data)
        expected_features = metadata.get("feature_names")
        X = input_obj.to_numpy(expected_features)

        expected_n = metadata.get("n_features")
        if expected_n and X.shape[1] != expected_n:
            raise ValueError(
                f"Feature count mismatch: model expects {expected_n}, got {X.shape[1]}. "
                f"Expected features: {expected_features}"
            )

        # Step 3: Call model
        raw_result = _predict(model, X, metadata, return_probs=True)

        if isinstance(raw_result, dict):
            predictions = raw_result["predictions"]
            probabilities = raw_result["probabilities"]
            class_names = raw_result["class_names"]
        else:
            predictions = raw_result
            probabilities = None
            class_names = []

        # Step 4: Compute confidence
        confidence = None
        if probabilities is not None:
            confidence = probabilities.max(axis=1)

        # Build unified result object
        result = PredictionResult(
            model_path=model_path,
            model_type=metadata.get("model_info", {}).get("model_type", "unknown"),
            chapter=metadata.get("chapter", "unknown"),
            predictions=predictions,
            probabilities=probabilities,
            class_names=class_names,
            feature_names=expected_features or [],
            confidence=confidence,
        )

        # Step 5: Format output
        if output_format == "text":
            return str(result)
        elif output_format == "dataframe":
            return result.to_dataframe()
        elif output_format == "json":
            return result.to_dict()
        elif output_format == "object":
            return result
        elif output_format == "csv":
            return result.to_dataframe().to_csv(index=False)
        else:
            raise ValueError(
                f"Unsupported output_format: {output_format}. "
                f"Use 'text', 'dataframe', 'json', 'object', or 'csv'."
            )


_default_service: Optional[PredictionService] = None


def get_service(models_dir: Optional[str] = None) -> PredictionService:
    global _default_service
    if _default_service is None:
        _default_service = PredictionService(models_dir)
    return _default_service


def predict_from_run(
    model_path: str,
    input_data: Union[List[List[float]], np.ndarray, pd.DataFrame, str],
    output_format: str = "text",
) -> Union[str, pd.DataFrame, Dict[str, Any], PredictionResult]:
    """Module-level convenience wrapper for PredictionService.predict_from_run."""
    service = get_service()
    return service.predict_from_run(model_path, input_data, output_format=output_format)


def list_models() -> List[Dict[str, Any]]:
    return get_service().list_models()
