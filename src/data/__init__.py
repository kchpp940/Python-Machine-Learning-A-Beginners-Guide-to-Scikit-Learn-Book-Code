from .loader import (
    TaskType,
    Dataset,
    load,
    list_datasets,
    SYNTHETIC_DATASETS,
    CSV_DATASETS,
)
from .chapter3 import (
    list_available_datasets,
    load_example_data,
    load_missing_data,
    load_house_prices,
    load_dataset,
    create_synthetic_regression,
    create_synthetic_classification,
)

__all__ = [
    "TaskType",
    "Dataset",
    "load",
    "list_datasets",
    "SYNTHETIC_DATASETS",
    "CSV_DATASETS",
    "list_available_datasets",
    "load_example_data",
    "load_missing_data",
    "load_house_prices",
    "load_dataset",
    "create_synthetic_regression",
    "create_synthetic_classification",
]
