#!/usr/bin/env python3
"""
Lightweight validation script to ensure:
1. Notebook code cells don't contain legacy imports
2. src/__init__.py doesn't export legacy aliases
3. legacy/ references only appear in compatibility sections
"""
import json
import os
import re
import sys
from pathlib import Path

# Old module names that should NOT appear in code imports
# Note: model_workflow is a FUNCTION in src.models, not a legacy module
LEGACY_MODULES = [
    'chapter3_data',
    'clustering_utils',
    'model_service',
    'data_loader',
    'model_utils',
    'prediction_service',
    'deep_learning_utils',
    'model_split',
]

# Legacy import patterns to check for (importing from old module files)
LEGACY_IMPORT_PATTERNS = [
    # from src.xxx import ... (old module files in src/)
    re.compile(r'from\s+src\.(' + '|'.join(LEGACY_MODULES) + r')\s+import'),
    # import xxx (top-level old modules)
    re.compile(r'import\s+(' + '|'.join(LEGACY_MODULES) + r')(\s+as|\s*$)'),
    # from xxx import ... (old modules)
    re.compile(r'from\s+(' + '|'.join(LEGACY_MODULES) + r')\s+import'),
    # from legacy.xxx import ... should be allowed, but we check for other patterns
]

NOTEBOOKS = [
    "CHAPTER 3 DATA PREPARATION .ipynb",
    "CHAPTER 4 SUPERVISED LEARNING .ipynb",
    "CHAPTER 5 UNSUPERVISED LEARNING.ipynb",
    "CHAPTER 6 DEEP LEARNING.ipynb",
    "CHAPTER 7 MODEL SELECTION AND EVALUATION .ipynb",
    "CHAPTER 8 THE POWER OF COMBINING ENSEMBLE LEARNING METHODS.ipynb",
]

def check_notebook_code_cells():
    """Check that notebook code cells don't contain legacy imports."""
    print("Checking notebook code cells for legacy imports...")
    errors = []

    for nb_path in NOTEBOOKS:
        if not os.path.exists(nb_path):
            continue

        with open(nb_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)

        for cell_idx, cell in enumerate(nb['cells']):
            if cell['cell_type'] != 'code':
                continue

            for line_idx, line in enumerate(cell['source']):
                for pattern in LEGACY_IMPORT_PATTERNS:
                    if pattern.search(line):
                        errors.append(
                            f"  ✗ {nb_path}: Cell {cell_idx}, Line {line_idx}: Legacy import found: {line.strip()}"
                        )

    if errors:
        for e in errors:
            print(e)
        return False
    else:
        print("  ✓ No legacy imports found in notebook code cells")
        return True

def check_src_init():
    """Check that src/__init__.py doesn't export legacy aliases."""
    print("\nChecking src/__init__.py for legacy alias exports...")
    errors = []

    init_path = Path('src/__init__.py')
    if not init_path.exists():
        print("  ⚠️  src/__init__.py not found")
        return False

    content = init_path.read_text(encoding='utf-8')

    for module in LEGACY_MODULES:
        # Check for legacy module names in __all__ or as exports
        if re.search(r'[\'"]' + re.escape(module) + r'[\'"]', content):
            errors.append(f"  ✗ Legacy module '{module}' found in src/__init__.py")

    # Also check for legacy imports in src/__init__.py
    for pattern in LEGACY_IMPORT_PATTERNS:
        if pattern.search(content):
            errors.append(f"  ✗ Legacy import pattern found in src/__init__.py")

    if errors:
        for e in errors:
            print(e)
        return False
    else:
        print("  ✓ No legacy aliases exported from src/__init__.py")
        return True

def check_readme():
    """Check that legacy/ references only appear in the compatibility section."""
    print("\nChecking README.md for legacy references outside compatibility section...")
    errors = []

    readme_path = Path('README.md')
    if not readme_path.exists():
        print("  ⚠️  README.md not found")
        return False

    content = readme_path.read_text(encoding='utf-8')

    # Remove code blocks (```...```) before checking
    content_no_code = re.sub(r'```.*?```', '', content, flags=re.DOTALL)

    # Find the compatibility section
    compat_match = re.search(r'### Backward Compatibility(.+?)(?=\n---|\n## |\Z)', content_no_code, re.DOTALL)
    if not compat_match:
        print("  ⚠️  Backward Compatibility section not found in README.md")
        return False

    compat_section = compat_match.group(0)
    content_before_compat = content_no_code[:compat_match.start()]
    content_after_compat = content_no_code[compat_match.end():]

    # Check for legacy references outside the compatibility section
    for check_content, section in [(content_before_compat, "before"), (content_after_compat, "after")]:
        for module in LEGACY_MODULES:
            # Check for the module name as a word (not part of another word)
            if re.search(r'\b' + re.escape(module) + r'\b', check_content):
                errors.append(f"  ✗ Legacy module '{module}' referenced {section} compatibility section")

        if 'legacy/' in check_content or '`legacy`' in check_content:
            errors.append(f"  ✗ 'legacy/' referenced {section} compatibility section")

    if errors:
        for e in errors:
            print(e)
        return False
    else:
        print("  ✓ Legacy references only appear in compatibility section")
        return True

def check_src_directory_clean():
    """Check that src/ directory doesn't contain legacy module files."""
    print("\nChecking src/ directory is clean of legacy module files...")
    errors = []

    src_path = Path('src')
    if not src_path.exists():
        print("  ⚠️  src/ directory not found")
        return False

    for module in LEGACY_MODULES:
        module_file = src_path / f'{module}.py'
        if module_file.exists():
            errors.append(f"  ✗ Legacy module file found: src/{module}.py")

    if errors:
        for e in errors:
            print(e)
        return False
    else:
        print("  ✓ src/ directory is clean (no legacy module files)")
        return True

def check_legacy_directory():
    """Check that legacy/ directory exists and contains expected files."""
    print("\nChecking legacy/ directory structure...")
    errors = []

    legacy_path = Path('legacy')
    if not legacy_path.exists():
        print("  ⚠️  legacy/ directory not found")
        return False

    if not (legacy_path / '__init__.py').exists():
        errors.append("  ✗ legacy/__init__.py not found")

    for module in LEGACY_MODULES:
        module_file = legacy_path / f'{module}.py'
        if not module_file.exists():
            errors.append(f"  ✗ Expected legacy file missing: legacy/{module}.py")

    if errors:
        for e in errors:
            print(e)
        return False
    else:
        print(f"  ✓ legacy/ directory contains all expected modules")
        return True

def main():
    print("=" * 70)
    print("Package Structure Validation")
    print("=" * 70)
    print()

    checks = [
        ("Notebook code cells", check_notebook_code_cells),
        ("src/__init__.py exports", check_src_init),
        ("README.md legacy references", check_readme),
        ("src/ directory clean", check_src_directory_clean),
        ("legacy/ directory structure", check_legacy_directory),
    ]

    all_passed = True
    for name, check_func in checks:
        if not check_func():
            all_passed = False

    print()
    print("=" * 70)
    if all_passed:
        print("✅ All checks passed!")
        print("=" * 70)
        return 0
    else:
        print("❌ Some checks failed. Please review the issues above.")
        print("=" * 70)
        return 1

if __name__ == "__main__":
    sys.exit(main())
