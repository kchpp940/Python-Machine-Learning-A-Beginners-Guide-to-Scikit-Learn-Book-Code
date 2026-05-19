"""
Setup utilities for checking optional dependencies.

This module provides a unified way to check for optional dependencies
across all chapters, with consistent error messages and installation
instructions.

Usage in notebooks:
    from setup_utils import require_optional
    require_optional('chapter6')  # Checks all deps for Chapter 6
"""

from __future__ import annotations

import importlib
from typing import Dict, List, Optional

CHAPTER_DEPENDENCIES: Dict[str, List[Dict[str, str]]] = {
    'chapter5': [
        {
            'module': 'tensorflow',
            'imports': ['tensorflow', 'keras'],
            'req_file': 'requirements-chapter6.txt',
            'description': 'Deep learning framework for autoencoders',
        },
    ],
    'chapter6': [
        {
            'module': 'tensorflow',
            'imports': ['tensorflow', 'keras'],
            'req_file': 'requirements-chapter6.txt',
            'description': 'Deep learning framework',
        },
    ],
    'chapter7': [
        {
            'module': 'bayes_opt',
            'imports': ['bayes_opt'],
            'req_file': 'requirements-chapter7.txt',
            'description': 'Bayesian optimization library',
        },
        {
            'module': 'shap',
            'imports': ['shap'],
            'req_file': 'requirements-chapter7.txt',
            'description': 'SHAP (SHapley Additive exPlanations)',
        },
        {
            'module': 'lime',
            'imports': ['lime'],
            'req_file': 'requirements-chapter7.txt',
            'description': 'LIME (Local Interpretable Model-agnostic Explanations)',
        },
        {
            'module': 'eli5',
            'imports': ['eli5'],
            'req_file': 'requirements-chapter7.txt',
            'description': 'ELI5 (Explain Like I\'m 5) model inspection',
        },
        {
            'module': 'tensorflow',
            'imports': ['tensorflow', 'keras'],
            'req_file': 'requirements-chapter6.txt',
            'description': 'Deep learning framework (for LRP explanations)',
        },
        {
            'module': 'lrp',
            'imports': ['lrp'],
            'req_file': 'requirements-chapter7.txt',
            'description': 'Layer-wise Relevance Propagation',
        },
        {
            'module': 'mlflow',
            'imports': ['mlflow'],
            'req_file': 'requirements-chapter7.txt',
            'description': 'MLflow experiment tracking',
        },
    ],
    'chapter8': [
        {
            'module': 'xgboost',
            'imports': ['xgboost'],
            'req_file': 'requirements-chapter8.txt',
            'description': 'XGBoost gradient boosting library',
        },
        {
            'module': 'lightgbm',
            'imports': ['lightgbm'],
            'req_file': 'requirements-chapter8.txt',
            'description': 'LightGBM gradient boosting library',
        },
        {
            'module': 'tensorflow',
            'imports': ['tensorflow'],
            'req_file': 'requirements-chapter6.txt',
            'description': 'Deep learning framework (for adversarial attacks)',
        },
        {
            'module': 'cleverhans',
            'imports': ['cleverhans'],
            'req_file': 'requirements-chapter8.txt',
            'description': 'CleverHans adversarial machine learning library',
        },
    ],
}

SEPARATOR = '=' * 60


def _check_module(module_name: str) -> bool:
    """Check if a module can be imported."""
    try:
        importlib.import_module(module_name)
        return True
    except ImportError:
        return False


def require_optional(chapter: str, error_on_failure: bool = True) -> bool:
    """
    Check that all optional dependencies for a chapter are installed.
    
    Args:
        chapter: Chapter identifier (e.g., 'chapter5', 'chapter6', 'chapter7', 'chapter8')
        error_on_failure: If True, raise ImportError with helpful message;
                         if False, return False on failure
    
    Returns:
        True if all dependencies are available, False otherwise
        
    Raises:
        ImportError: If any dependency is missing and error_on_failure is True
        ValueError: If chapter is not recognized
    """
    chapter = chapter.lower()
    if chapter not in CHAPTER_DEPENDENCIES:
        raise ValueError(
            f"Unknown chapter '{chapter}'. "
            f"Valid options: {sorted(CHAPTER_DEPENDENCIES.keys())}"
        )
    
    missing: List[Dict[str, str]] = []
    for dep in CHAPTER_DEPENDENCIES[chapter]:
        if not _check_module(dep['module']):
            missing.append(dep)
    
    if not missing:
        return True
    
    # Build error message
    msg_parts = [
        f"\n{SEPARATOR}",
        f"MISSING OPTIONAL DEPENDENCIES FOR {chapter.upper()}",
        f"{SEPARATOR}",
        f"The following packages are required:",
        "",
    ]
    
    for dep in missing:
        imports = ', '.join(f'`{i}`' for i in dep['imports'])
        msg_parts.append(f"  • {imports} - {dep['description']}")
        msg_parts.append(f"    Install: pip install -r {dep['req_file']}")
        msg_parts.append("")
    
    msg_parts.extend([
        "Install all missing dependencies with:",
        "",
        f"  pip install -r {missing[0]['req_file']}",
        f"{SEPARATOR}\n",
    ])
    
    error_msg = '\n'.join(msg_parts)
    
    if error_on_failure:
        raise ImportError(error_msg)
    
    return False


def check_optional(chapter: str) -> bool:
    """
    Alias for require_optional(chapter, error_on_failure=False).
    Returns True if all deps are available, False otherwise (no exception).
    """
    return require_optional(chapter, error_on_failure=False)


__all__ = ['require_optional', 'check_optional', 'CHAPTER_DEPENDENCIES']
