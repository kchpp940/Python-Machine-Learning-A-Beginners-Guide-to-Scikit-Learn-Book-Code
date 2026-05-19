"""
Compatibility layer - forwards all calls to ModelService.
New code should import directly from model_service.
This module exists for backward compatibility with existing notebooks/scripts.
"""
import warnings
from typing import Any, Dict, List, Optional, Union

from model_service import ModelService as _ModelService
from model_service import PredictionResult


_default_service = _ModelService()


def _warn_deprecated(old_name: str, new_name: str) -> None:
    warnings.warn(
        f"{old_name} is deprecated, use {new_name} from model_service instead.",
        DeprecationWarning,
        stacklevel=3
    )


class PredictionService(_ModelService):
    def __init__(self, model_dir: Optional[str] = None):
        _warn_deprecated("PredictionService", "ModelService")
        super().__init__(model_dir=model_dir)
    
    def predict(self, model_path: str, X: Any, return_probs: bool = False, use_cache: bool = True) -> PredictionResult:
        _warn_deprecated("PredictionService.predict", "ModelService.predict_from_run")
        return self.predict_from_run(
            run_id=model_path,
            X=X,
            return_probs=return_probs,
            use_cache=use_cache
        )
    
    def predict_batch(self, model_path: str, X: Any, chunk_size: int = 1000, return_probs: bool = False) -> PredictionResult:
        _warn_deprecated("PredictionService.predict_batch", "ModelService.predict_from_run")
        return self.predict_from_run(
            run_id=model_path,
            X=X,
            return_probs=return_probs
        )
    
    def list_models(self, model_dir: Optional[str] = None) -> List[Dict[str, Any]]:
        _warn_deprecated("PredictionService.list_models", "ModelService.list_runs")
        if model_dir is not None:
            self.model_dir = model_dir
        return self.list_runs()


def predict(
    model_path: str,
    X: Any,
    return_probs: bool = False,
    use_cache: bool = True,
) -> PredictionResult:
    _warn_deprecated("predict", "predict_from_run")
    return _default_service.predict_from_run(
        run_id=model_path,
        X=X,
        return_probs=return_probs,
        use_cache=use_cache
    )


def predict_batch(
    model_path: str,
    X: Any,
    chunk_size: int = 1000,
    return_probs: bool = False,
) -> PredictionResult:
    _warn_deprecated("predict_batch", "predict_from_run")
    return _default_service.predict_from_run(
        run_id=model_path,
        X=X,
        return_probs=return_probs
    )


def list_models(model_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    _warn_deprecated("list_models", "list_runs")
    if model_dir is not None:
        service = _ModelService(model_dir=model_dir)
        return service.list_runs()
    return _default_service.list_runs()


def predict_from_run(
    model_path: str,
    X: Any,
    return_probs: bool = False,
) -> PredictionResult:
    _warn_deprecated("predict_from_run (in prediction_service)", "predict_from_run from model_service")
    return _default_service.predict_from_run(
        run_id=model_path,
        X=X,
        return_probs=return_probs
    )


__all__ = [
    'PredictionService',
    'PredictionResult',
    'predict',
    'predict_batch',
    'list_models',
    'predict_from_run',
]
