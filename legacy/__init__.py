"""
Legacy compatibility modules for backward compatibility.

These modules exist solely to support existing user code that uses the old import
paths. All new code and notebooks should use the new package structure:

- Use `from src import data` instead of `import chapter3_data` or `from legacy.chapter3_data import`
- Use `from src import models` instead of `from legacy.model_workflow import` or `from legacy.model_service import`
- Use `from src import clustering` instead of `from legacy.clustering_utils import`
- Use `from src import deep_learning` instead of `from legacy.deep_learning_utils import`

These legacy modules may be removed in a future version.
"""

from . import chapter3_data
from . import clustering_utils
from . import model_workflow
from . import model_service
from . import data_loader
from . import model_utils
from . import prediction_service
from . import deep_learning_utils
from . import model_split

__all__ = [
    "chapter3_data",
    "clustering_utils",
    "model_workflow",
    "model_service",
    "data_loader",
    "model_utils",
    "prediction_service",
    "deep_learning_utils",
    "model_split",
]
