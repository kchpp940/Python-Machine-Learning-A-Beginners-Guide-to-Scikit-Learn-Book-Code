"""Legacy compatibility module for model_split."""
from src.models.split import (
    RANDOM_STATE,
    split_data,
    cross_validation,
    accuracy,
    mse,
    precision,
    recall,
    f,
    learning_curve_data,
    stratified_kfold,
    stratified_shuffle_split,
)

__all__ = [
    'RANDOM_STATE',
    'split_data',
    'cross_validation',
    'accuracy',
    'mse',
    'precision',
    'recall',
    'f',
    'learning_curve_data',
    'stratified_kfold',
    'stratified_shuffle_split',
]
