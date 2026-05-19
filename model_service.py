import os
import glob
import json
import pickle
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import sklearn


@dataclass
class PredictionResult:
    predictions: np.ndarray
    probabilities: Optional[np.ndarray] = None
    feature_names: List[str] = field(default_factory=list)
    model_type: str = ""
    model_path: str = ""
    run_id: str = ""
    chapter: str = ""
    target_name: str = ""
    target_classes: Optional[List[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def confidence(self) -> np.ndarray:
        if self.probabilities is not None:
            return np.max(self.probabilities, axis=1)
        return np.ones(len(self.predictions))

    def to_dataframe(self, include_probabilities: bool = True) -> pd.DataFrame:
        df = pd.DataFrame({"prediction": self.predictions})
        
        if self.target_classes and all(isinstance(c, str) for c in self.target_classes):
            try:
                pred_labels = [
                    self.target_classes[int(p)] 
                    if isinstance(p, (int, float)) and int(p) < len(self.target_classes) 
                    else str(p) 
                    for p in self.predictions
                ]
                df["prediction_label"] = pred_labels
            except (ValueError, IndexError):
                pass
        
        if self.probabilities is not None and include_probabilities:
            if self.target_classes and len(self.target_classes) == self.probabilities.shape[1]:
                for i, cls in enumerate(self.target_classes):
                    df[f"prob_{cls}"] = self.probabilities[:, i]
            else:
                for i in range(self.probabilities.shape[1]):
                    df[f"prob_class_{i}"] = self.probabilities[:, i]
        
        df["confidence"] = self.confidence
        return df

    def to_dict(self) -> Dict[str, Any]:
        return {
            "predictions": self.predictions.tolist(),
            "probabilities": self.probabilities.tolist() if self.probabilities is not None else None,
            "confidence": self.confidence.tolist(),
            "model_type": self.model_type,
            "model_path": self.model_path,
            "run_id": self.run_id,
            "chapter": self.chapter,
            "feature_names": self.feature_names,
        }

    def __repr__(self) -> str:
        n = len(self.predictions)
        avg_conf = float(np.mean(self.confidence))
        return (
            f"PredictionResult(n={n}, model={self.model_type}, "
            f"avg_confidence={avg_conf:.4f}, chapter={self.chapter})"
        )


class ModelService:
    METADATA_VERSION = "1.0"

    def __init__(self, model_dir: Optional[str] = None):
        self.model_dir = model_dir or os.getcwd()
        self._model_cache: Dict[str, Tuple[Any, Dict[str, Any]]] = {}

    def _resolve_path(self, path: str) -> str:
        if os.path.isabs(path) or os.path.exists(path):
            return path
        return os.path.join(self.model_dir, path)

    @staticmethod
    def _get_serialization_method(filepath: str) -> str:
        ext = os.path.splitext(filepath)[1].lower()
        if ext in ('.joblib', '.jbl'):
            return 'joblib'
        elif ext in ('.pkl', '.pickle'):
            return 'pickle'
        raise ValueError(f"Unsupported file extension: {ext}. Use .pkl or .joblib")

    def _save_model_file(self, model: Any, filepath: str, method: str) -> None:
        if method == 'joblib':
            import joblib
            joblib.dump(model, filepath)
        elif method == 'pickle':
            with open(filepath, 'wb') as f:
                pickle.dump(model, f)
        else:
            raise ValueError(f"Unsupported serialization method: {method}")

    def _load_model_file(self, filepath: str, method: str) -> Any:
        if method == 'joblib':
            import joblib
            return joblib.load(filepath)
        elif method == 'pickle':
            with open(filepath, 'rb') as f:
                return pickle.load(f)
        else:
            raise ValueError(f"Unsupported serialization method: {method}")

    @staticmethod
    def _get_metadata_path(model_path: str) -> str:
        base, _ = os.path.splitext(model_path)
        return f"{base}_metadata.json"

    def _extract_feature_names(self, X: Any, provided_names: Optional[list] = None) -> list:
        if provided_names is not None:
            return list(provided_names)
        if isinstance(X, pd.DataFrame):
            return list(X.columns)
        if hasattr(X, 'feature_names'):
            return list(X.feature_names)
        n_features = X.shape[1] if hasattr(X, 'shape') else len(X[0]) if hasattr(X, '__len__') else 0
        return [f"feature_{i}" for i in range(n_features)]

    def _extract_target_info(self, y: Any, provided_name: Optional[str] = None) -> Dict[str, Any]:
        info = {}
        if provided_name is not None:
            info['target_name'] = provided_name
        elif isinstance(y, pd.Series):
            info['target_name'] = y.name or 'target'
        else:
            info['target_name'] = 'target'
        if hasattr(y, 'dtype'):
            info['target_dtype'] = str(y.dtype)
        else:
            info['target_dtype'] = type(y).__name__
        if hasattr(y, 'nunique'):
            unique_vals = y.nunique()
        else:
            unique_vals = len(np.unique(y)) if hasattr(y, '__len__') else None
        if unique_vals is not None and unique_vals <= 20:
            classes = np.unique(y).tolist()
            info['target_classes'] = [str(c) for c in classes]
        return info

    def _get_model_info(self, model: Any) -> Dict[str, Any]:
        info = {
            'model_type': type(model).__name__,
            'module': type(model).__module__,
        }
        if hasattr(model, 'get_params'):
            try:
                params = model.get_params()
                info['params'] = {}
                for k, v in params.items():
                    if isinstance(v, (int, float, str, bool, type(None))):
                        info['params'][k] = v
            except Exception:
                pass
        return info

    def _validate_and_align_input(
        self,
        X: Any,
        feature_names: List[str],
    ) -> np.ndarray:
        expected_n = len(feature_names)
        if isinstance(X, pd.DataFrame):
            missing = set(feature_names) - set(X.columns)
            if missing:
                raise ValueError(
                    f"Missing required features: {missing}. "
                    f"Expected features: {feature_names}"
                )
            extra = set(X.columns) - set(feature_names)
            if extra:
                warnings.warn(
                    f"Unexpected features will be ignored: {extra}. "
                    f"Using only: {feature_names}"
                )
            X_aligned = X[feature_names].values
        elif isinstance(X, np.ndarray):
            if X.ndim == 1:
                if len(X) != expected_n:
                    raise ValueError(
                        f"Expected {expected_n} features, got {len(X)}. "
                        f"Input must have shape (n_samples, {expected_n}) or ({expected_n},)"
                    )
                X_aligned = X.reshape(1, -1)
            else:
                if X.shape[1] != expected_n:
                    raise ValueError(
                        f"Expected {expected_n} features, got {X.shape[1]}. "
                        f"Input must have shape (n_samples, {expected_n})"
                    )
                X_aligned = X
        elif isinstance(X, (list, tuple)):
            X_arr = np.array(X)
            return self._validate_and_align_input(X_arr, feature_names)
        else:
            raise ValueError(
                f"Unsupported input type: {type(X)}. "
                f"Use pandas DataFrame, numpy array, or list."
            )
        return X_aligned

    def save_run(
        self,
        model: Any,
        run_id: str,
        X_train: Any,
        y_train: Any,
        X_test: Optional[Any] = None,
        y_test: Optional[Any] = None,
        feature_names: Optional[List[str]] = None,
        target_name: Optional[str] = None,
        tags: Optional[Dict[str, Any]] = None,
        method: Optional[str] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        model_path = self._resolve_path(run_id)
        if method is None:
            method = self._get_serialization_method(model_path)

        if not hasattr(model, 'fit'):
            raise ValueError("Model must have a fit method")
        
        if not hasattr(model, 'n_features_in_'):
            model.fit(X_train, y_train)

        self._save_model_file(model, model_path, method)

        metadata = {
            'metadata_version': self.METADATA_VERSION,
            'run_id': run_id,
            'sklearn_version': sklearn.__version__,
            'python_version': os.sys.version.split()[0],
            'saved_at': datetime.now().isoformat(),
            'model_info': self._get_model_info(model),
        }

        feature_names = self._extract_feature_names(X_train, feature_names)
        metadata['feature_names'] = feature_names
        metadata['n_features'] = len(feature_names)

        target_info = self._extract_target_info(y_train, target_name)
        metadata.update(target_info)

        scores = {}
        if hasattr(model, 'score'):
            try:
                scores['train_score'] = float(model.score(X_train, y_train))
            except Exception as e:
                if verbose:
                    warnings.warn(f"Could not compute train score: {e}")
            if X_test is not None and y_test is not None:
                try:
                    scores['test_score'] = float(model.score(X_test, y_test))
                except Exception as e:
                    if verbose:
                        warnings.warn(f"Could not compute test score: {e}")
        if scores:
            metadata['scores'] = scores

        if tags:
            metadata['tags'] = tags

        metadata_path = self._get_metadata_path(model_path)
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

        if verbose:
            print(f"Model saved to {model_path}")
            print(f"  Metadata: {metadata_path}")
            print(f"  Features: {metadata['feature_names']}")
            if 'scores' in metadata:
                if 'test_score' in metadata['scores']:
                    print(f"  Test score: {metadata['scores']['test_score']:.4f}")

        return metadata

    def load_run(
        self,
        run_id: str,
        verbose: bool = True,
        check_version: bool = True,
        use_cache: bool = True,
    ) -> Tuple[Any, Dict[str, Any]]:
        model_path = self._resolve_path(run_id)
        if use_cache and model_path in self._model_cache:
            return self._model_cache[model_path]

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {run_id}")

        method = self._get_serialization_method(model_path)
        model = self._load_model_file(model_path, method)

        metadata_path = self._get_metadata_path(model_path)
        metadata = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            if check_version and 'sklearn_version' in metadata:
                saved_version = metadata['sklearn_version']
                current_version = sklearn.__version__
                if saved_version != current_version:
                    warnings.warn(
                        f"Version mismatch: model saved with sklearn {saved_version}, "
                        f"current version is {current_version}. "
                        f"This may cause unexpected behavior."
                    )
        else:
            if verbose:
                warnings.warn(f"No metadata found for {run_id}")

        if use_cache:
            self._model_cache[model_path] = (model, metadata)

        if verbose:
            model_type = metadata.get('model_info', {}).get('model_type', type(model).__name__)
            print(f"Loaded {model_type} from {model_path}")

        return model, metadata

    def predict_from_run(
        self,
        run_id: str,
        X: Any,
        return_probs: bool = False,
        output_format: str = "result",
        use_cache: bool = True,
    ) -> Union[PredictionResult, pd.DataFrame, Dict[str, Any], str]:
        model, metadata = self.load_run(run_id, verbose=False, use_cache=use_cache)

        feature_names = metadata.get('feature_names', [])
        if not feature_names:
            warnings.warn("No feature names in metadata. Skipping feature validation.")
            X_aligned = X.values if isinstance(X, pd.DataFrame) else np.array(X)
        else:
            X_aligned = self._validate_and_align_input(X, feature_names)

        predictions = model.predict(X_aligned)

        probabilities = None
        if return_probs and hasattr(model, 'predict_proba'):
            try:
                probabilities = model.predict_proba(X_aligned)
            except Exception as e:
                warnings.warn(f"Could not get probabilities: {e}")

        result = PredictionResult(
            predictions=predictions,
            probabilities=probabilities,
            feature_names=feature_names,
            model_type=metadata.get('model_info', {}).get('model_type', type(model).__name__),
            model_path=self._resolve_path(run_id),
            run_id=run_id,
            chapter=metadata.get('tags', {}).get('chapter', metadata.get('chapter', '')),
            target_name=metadata.get('target_name', 'target'),
            target_classes=metadata.get('target_classes'),
            metadata=metadata,
        )

        if output_format == "dataframe":
            return result.to_dataframe()
        elif output_format == "json":
            return result.to_dict()
        elif output_format == "text":
            lines = [
                f"Model: {result.model_type}",
                f"Run ID: {run_id}",
                f"Chapter: {result.chapter}",
                f"Features: {result.feature_names}",
                f"Predictions: {result.predictions}",
            ]
            if result.probabilities is not None:
                lines.append(f"Confidence: {result.confidence}")
            return "\n".join(lines)
        return result

    def list_runs(
        self,
        filter_by: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        runs = []
        for ext in ('*.pkl', '*.joblib', '*.jbl'):
            for path in glob.glob(os.path.join(self.model_dir, ext)):
                try:
                    metadata_path = self._get_metadata_path(path)
                    if not os.path.exists(metadata_path):
                        continue
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    run_info = {
                        'run_id': os.path.basename(path),
                        'path': path,
                        'model_type': metadata.get('model_info', {}).get('model_type', 'Unknown'),
                        'chapter': metadata.get('tags', {}).get('chapter', metadata.get('chapter', 'Unknown')),
                        'section': metadata.get('tags', {}).get('section', metadata.get('section', '')),
                        'n_features': metadata.get('n_features', 0),
                        'feature_names': metadata.get('feature_names', []),
                        'task': metadata.get('tags', {}).get('task', metadata.get('task', '')),
                        'sklearn_version': metadata.get('sklearn_version', ''),
                        'saved_at': metadata.get('saved_at', ''),
                        'description': metadata.get('tags', {}).get('description', metadata.get('description', '')),
                    }
                    if filter_by:
                        match = True
                        for k, v in filter_by.items():
                            if isinstance(v, str) and v.lower() in str(run_info.get(k, '')).lower():
                                continue
                            if run_info.get(k) != v:
                                match = False
                                break
                        if not match:
                            continue
                    runs.append(run_info)
                except Exception as e:
                    warnings.warn(f"Could not read metadata for {path}: {e}")
        return runs

    def clear_cache(self):
        self._model_cache.clear()


_default_service = ModelService()


def save_run(**kwargs) -> Dict[str, Any]:
    return _default_service.save_run(**kwargs)


def load_run(**kwargs) -> Tuple[Any, Dict[str, Any]]:
    return _default_service.load_run(**kwargs)


def predict_from_run(**kwargs) -> Union[PredictionResult, pd.DataFrame, Dict[str, Any], str]:
    return _default_service.predict_from_run(**kwargs)


def list_runs(**kwargs) -> List[Dict[str, Any]]:
    return _default_service.list_runs(**kwargs)
