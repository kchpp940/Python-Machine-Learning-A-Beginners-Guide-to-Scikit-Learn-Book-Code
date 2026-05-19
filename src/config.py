from pathlib import Path
from typing import Dict, Optional


BASE_DIR: Path = Path(__file__).resolve().parent.parent


DATA_DIR: Path = BASE_DIR / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"


MODELS_DIR: Path = BASE_DIR / "models"
MODELS_METADATA_DIR: Path = MODELS_DIR / "metadata"


OUTPUTS_DIR: Path = BASE_DIR / "outputs"
OUTPUTS_PREDICTIONS_DIR: Path = OUTPUTS_DIR / "predictions"
OUTPUTS_VISUALIZATIONS_DIR: Path = OUTPUTS_DIR / "visualizations"


ASSETS_DIR: Path = BASE_DIR / "assets"
ASSETS_IMAGES_DIR: Path = ASSETS_DIR / "images"


NOTEBOOKS_DIR: Path = BASE_DIR / "notebooks"


LEGACY_DATA_DIR: Path = BASE_DIR / "DATA"
LEGACY_ROOT_DIR: Path = BASE_DIR


DATA_FILES: Dict[str, Path] = {
    "example_data": DATA_RAW_DIR / "example_data.csv",
    "example_missing_data": DATA_RAW_DIR / "example_missing_data.csv",
    "house_prices": DATA_RAW_DIR / "house-prices.csv",
}


MODEL_FILES: Dict[str, Path] = {
    "chapter4_decision_tree": MODELS_DIR / "model.pkl",
    "chapter7_random_forest_pkl": MODELS_DIR / "ch7_random_forest.pkl",
    "chapter7_random_forest_joblib": MODELS_DIR / "ch7_random_forest.joblib",
    "chapter8_random_forest": MODELS_DIR / "random_forest.joblib",
}


METADATA_FILES: Dict[str, Path] = {
    "chapter4_decision_tree": MODELS_METADATA_DIR / "model_metadata.json",
    "chapter7_random_forest_pkl": MODELS_METADATA_DIR / "ch7_random_forest_metadata.json",
    "chapter7_random_forest_joblib": MODELS_METADATA_DIR / "ch7_random_forest_joblib_metadata.json",
    "chapter8_random_forest": MODELS_METADATA_DIR / "random_forest_metadata.json",
}


ASSET_FILES: Dict[str, Path] = {
    "book_cover": ASSETS_IMAGES_DIR / "book_1.png",
}


RANDOM_STATE: int = 42


def ensure_dirs() -> None:
    for dir_path in [
        DATA_DIR, DATA_RAW_DIR, DATA_PROCESSED_DIR,
        MODELS_DIR, MODELS_METADATA_DIR,
        OUTPUTS_DIR, OUTPUTS_PREDICTIONS_DIR, OUTPUTS_VISUALIZATIONS_DIR,
        ASSETS_DIR, ASSETS_IMAGES_DIR,
        NOTEBOOKS_DIR,
    ]:
        dir_path.mkdir(parents=True, exist_ok=True)


def get_data_path(name: str) -> Path:
    if name not in DATA_FILES:
        raise KeyError(f"Unknown data file: {name}. Available: {list(DATA_FILES.keys())}")
    return DATA_FILES[name]


def get_model_path(name: str) -> Path:
    if name not in MODEL_FILES:
        raise KeyError(f"Unknown model file: {name}. Available: {list(MODEL_FILES.keys())}")
    return MODEL_FILES[name]


def get_metadata_path(name: str) -> Path:
    if name not in METADATA_FILES:
        raise KeyError(f"Unknown metadata file: {name}. Available: {list(METADATA_FILES.keys())}")
    return METADATA_FILES[name]


def get_asset_path(name: str) -> Path:
    if name not in ASSET_FILES:
        raise KeyError(f"Unknown asset file: {name}. Available: {list(ASSET_FILES.keys())}")
    return ASSET_FILES[name]


def resolve_read_path(new_path: Path, legacy_path: Optional[Path] = None) -> Path:
    if new_path.exists():
        return new_path
    if legacy_path and legacy_path.exists():
        return legacy_path
    return new_path


def get_data_read_path(name: str) -> Path:
    new_path = get_data_path(name)
    filename = new_path.name
    legacy_path = LEGACY_DATA_DIR / filename
    return resolve_read_path(new_path, legacy_path)


def get_model_read_path(name: str) -> Path:
    if name in MODEL_FILES:
        new_path = get_model_path(name)
    else:
        if name.endswith(('.pkl', '.joblib')):
            new_path = MODELS_DIR / name
        else:
            for suffix in ['.pkl', '.joblib']:
                candidate = MODELS_DIR / f"{name}{suffix}"
                if candidate.exists():
                    new_path = candidate
                    break
            else:
                new_path = MODELS_DIR / f"{name}.pkl"
    filename = new_path.name
    legacy_path = LEGACY_ROOT_DIR / filename
    return resolve_read_path(new_path, legacy_path)


def get_metadata_read_path(name: str) -> Path:
    new_path = get_metadata_path(name)
    filename = new_path.name
    legacy_path = LEGACY_ROOT_DIR / filename
    return resolve_read_path(new_path, legacy_path)


def get_asset_read_path(name: str) -> Path:
    new_path = get_asset_path(name)
    filename = new_path.name
    legacy_path = LEGACY_DATA_DIR / filename
    return resolve_read_path(new_path, legacy_path)


def get_write_path_for_data(filename: str) -> Path:
    return DATA_RAW_DIR / filename


def get_write_path_for_model(filename: str) -> Path:
    return MODELS_DIR / filename


def get_write_path_for_metadata(filename: str) -> Path:
    return MODELS_METADATA_DIR / filename


def get_write_path_for_output(filename: str, subdir: str = "predictions") -> Path:
    if subdir == "predictions":
        return OUTPUTS_PREDICTIONS_DIR / filename
    elif subdir == "visualizations":
        return OUTPUTS_VISUALIZATIONS_DIR / filename
    else:
        return OUTPUTS_DIR / subdir / filename


ensure_dirs()
