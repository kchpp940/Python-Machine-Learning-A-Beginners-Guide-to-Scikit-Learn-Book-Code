"""
Compatibility layer - forwards all calls to ModelService.
New code should import directly from model_service.
This module exists for backward compatibility with existing notebooks/scripts.
"""
import warnings
from typing import Any, Dict, Optional, Tuple, Union

from model_service import ModelService as _ModelService
from model_service import PredictionResult


_default_service = _ModelService()


def _warn_deprecated(old_name: str, new_name: str) -> None:
    warnings.warn(
        f"{old_name} is deprecated, use {new_name} from model_service instead.",
        DeprecationWarning,
        stacklevel=3
    )


def save_model(
    model: Any,
    filepath: str,
    X: Any = None,
    y: Any = None,
    feature_names: Optional[list] = None,
    target_name: Optional[str] = None,
    additional_metadata: Optional[Dict[str, Any]] = None,
    method: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    _warn_deprecated("save_model", "ModelService.save_run")
    return _default_service.save_run(
        model=model,
        run_id=filepath,
        X_train=X,
        y_train=y,
        feature_names=feature_names,
        target_name=target_name,
        tags=additional_metadata,
        method=method,
        verbose=verbose
    )


def train_and_save_model(
    model: Any,
    X_train: Any,
    y_train: Any,
    save_path: str,
    X_test: Optional[Any] = None,
    y_test: Optional[Any] = None,
    feature_names: Optional[list] = None,
    target_name: Optional[str] = None,
    additional_metadata: Optional[Dict[str, Any]] = None,
    method: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[Any, Dict[str, Any], Dict[str, float]]:
    _warn_deprecated("train_and_save_model", "ModelService.save_run")
    metadata = _default_service.save_run(
        model=model,
        run_id=save_path,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        target_name=target_name,
        tags=additional_metadata,
        method=method,
        verbose=verbose
    )
    model_loaded, _ = _default_service.load_run(save_path, verbose=False)
    scores = metadata.get('scores', {})
    return model_loaded, metadata, scores


def load_model(
    filepath: str,
    verbose: bool = True,
    check_version: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    _warn_deprecated("load_model", "ModelService.load_run")
    return _default_service.load_run(
        filepath,
        verbose=verbose,
        check_version=check_version
    )


def load_metadata(filepath: str) -> Dict[str, Any]:
    _warn_deprecated("load_metadata", "ModelService.load_run")
    _, metadata = _default_service.load_run(filepath, verbose=False)
    return metadata


__all__ = [
    'save_model',
    'train_and_save_model',
    'load_model',
    'load_metadata',
    'PredictionResult',
]
