import os
import pandas as pd
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple
from sklearn.impute import SimpleImputer


DATA_DIR = os.path.join(os.path.dirname(__file__), "DATA")


class RawEmployeeCols(str, Enum):
    EMPLOYEE_ID = "EMPLOYEE_ID"
    FIRST_NAME = "FIRST_NAME"
    LAST_NAME = "LAST_NAME"
    EMAIL = "EMAIL"
    PHONE_NUMBER = "PHONE_NUMBER"
    HIRE_DATE = "HIRE_DATE"
    JOB_ID = "JOB_ID"
    YEAR_OF_EXP = "YEAR_OF_EXP"
    EDUCATION_LEVEL = "EDUCATION_LEVEL"
    EDUCATION = "EDUCATION"
    CERTIFICATION = "CERTIFICATION"
    COMMISSION_PCT = "COMMISSION_PCT"
    MANAGER_ID = "MANAGER_ID"
    DEPARTMENT_ID = "DEPARTMENT_ID"
    AGE = "AGE"
    SALARY = "SALARY"


class MissingEmployeeCols(str, Enum):
    EMPLOYEE_ID = "EMPLOYEE_ID"
    MANAGER_ID = "MANAGER_ID"
    DEPARTMENT_ID = "DEPARTMENT_ID"
    AGE = "AGE"


class HousePriceCols(str, Enum):
    HOME = "Home"
    PRICE = "Price"
    SQFT = "SqFt"
    BEDROOMS = "Bedrooms"
    BATHROOMS = "Bathrooms"
    OFFERS = "Offers"
    BRICK = "Brick"
    NEIGHBORHOOD = "Neighborhood"


@dataclass
class DatasetInfo:
    name: str
    file_name: str
    description: str
    drop_columns: List[str] = field(default_factory=list)
    target_columns: List[str] = field(default_factory=list)
    numeric_columns: List[str] = field(default_factory=list)
    categorical_columns: List[str] = field(default_factory=list)


DATASETS = {
    "raw_employee": DatasetInfo(
        name="raw_employee",
        file_name="example_data.csv",
        description="Employee dataset with full information including salary prediction task",
        drop_columns=[
            RawEmployeeCols.FIRST_NAME.value,
            RawEmployeeCols.LAST_NAME.value,
            RawEmployeeCols.EMAIL.value,
            RawEmployeeCols.PHONE_NUMBER.value,
            RawEmployeeCols.HIRE_DATE.value,
            RawEmployeeCols.JOB_ID.value,
            RawEmployeeCols.COMMISSION_PCT.value,
        ],
        target_columns=[RawEmployeeCols.SALARY.value],
        numeric_columns=[
            RawEmployeeCols.EMPLOYEE_ID.value,
            RawEmployeeCols.YEAR_OF_EXP.value,
            RawEmployeeCols.EDUCATION.value,
            RawEmployeeCols.CERTIFICATION.value,
            RawEmployeeCols.MANAGER_ID.value,
            RawEmployeeCols.DEPARTMENT_ID.value,
            RawEmployeeCols.AGE.value,
            RawEmployeeCols.SALARY.value,
        ],
        categorical_columns=[RawEmployeeCols.EDUCATION_LEVEL.value],
    ),
    "missing_employee": DatasetInfo(
        name="missing_employee",
        file_name="example_missing_data.csv",
        description="Employee dataset with missing values for demonstration",
        drop_columns=[],
        target_columns=[MissingEmployeeCols.AGE.value],
        numeric_columns=[
            MissingEmployeeCols.EMPLOYEE_ID.value,
            MissingEmployeeCols.MANAGER_ID.value,
            MissingEmployeeCols.DEPARTMENT_ID.value,
            MissingEmployeeCols.AGE.value,
        ],
        categorical_columns=[],
    ),
    "house_prices": DatasetInfo(
        name="house_prices",
        file_name="house-prices.csv",
        description="House prices dataset for regression tasks",
        drop_columns=[HousePriceCols.HOME.value],
        target_columns=[HousePriceCols.PRICE.value],
        numeric_columns=[
            HousePriceCols.SQFT.value,
            HousePriceCols.BEDROOMS.value,
            HousePriceCols.BATHROOMS.value,
            HousePriceCols.OFFERS.value,
        ],
        categorical_columns=[
            HousePriceCols.BRICK.value,
            HousePriceCols.NEIGHBORHOOD.value,
        ],
    ),
}


def list_available_datasets() -> List[str]:
    return list(DATASETS.keys())


def get_dataset_info(dataset_name: str) -> DatasetInfo:
    if dataset_name not in DATASETS:
        raise ValueError(
            f"Dataset '{dataset_name}' not found. "
            f"Available datasets: {list_available_datasets()}"
        )
    return DATASETS[dataset_name]


def _load_csv(file_name: str) -> pd.DataFrame:
    file_path = os.path.join(DATA_DIR, file_name)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")
    return pd.read_csv(file_path)


def load_raw_employee_data() -> pd.DataFrame:
    info = get_dataset_info("raw_employee")
    df = _load_csv(info.file_name)
    df.columns = df.columns.str.strip()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip()
    return df


def load_missing_employee_data() -> pd.DataFrame:
    info = get_dataset_info("missing_employee")
    df = _load_csv(info.file_name)
    df.columns = df.columns.str.strip()
    return df


def load_house_prices_data() -> pd.DataFrame:
    info = get_dataset_info("house_prices")
    df = _load_csv(info.file_name)
    df.columns = df.columns.str.strip()
    return df


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


def replace_missing_with_mean(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    df = df.copy()
    if columns is None:
        columns = df.select_dtypes(include="number").columns
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].mean())
    return df


def replace_missing_with_median(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    df = df.copy()
    if columns is None:
        columns = df.select_dtypes(include="number").columns
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())
    return df


def drop_missing_rows(df: pd.DataFrame, subset: Optional[List[str]] = None) -> pd.DataFrame:
    df = df.copy()
    return df.dropna(subset=subset)


def encode_categorical(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    df = df.copy()
    return pd.get_dummies(df, columns=columns)


def remove_duplicates(df: pd.DataFrame, subset: Optional[List[str]] = None) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates(subset=subset)
    df = df.loc[:, ~df.columns.duplicated()]
    return df


def convert_to_datetime(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        df[col] = pd.to_datetime(df[col])
    return df


def get_features_and_target(df: pd.DataFrame, dataset_name: str):
    info = get_dataset_info(dataset_name)
    X = df.drop(columns=info.drop_columns + info.target_columns)
    y = df[info.target_columns[0]] if len(info.target_columns) else None
    return X, y


def impute_with_simple_imputer(
    df: pd.DataFrame,
    dataset_name: str,
    strategy: str = "mean",
) -> Tuple[pd.DataFrame, SimpleImputer]:
    info = get_dataset_info(dataset_name)
    X = df.drop(columns=info.drop_columns + info.target_columns)
    numeric_cols = X.select_dtypes(include="number").columns
    X_numeric = X[numeric_cols]
    imputer = SimpleImputer(strategy=strategy)
    imputer.fit(X_numeric)
    X_imputed = imputer.transform(X_numeric)
    return X_imputed, imputer


def rename_column(df: pd.DataFrame, old_name: str, new_name: str) -> pd.DataFrame:
    df = df.copy()
    df.rename(columns={old_name: new_name}, inplace=True)
    return df


def convert_column_type(df: pd.DataFrame, columns: List[str], dtype: str) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        df[col] = df[[col]].astype(dtype)
    return df


def fill_missing_with_mean_pd(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    return df.fillna(df.mean(numeric_only=True))


def drop_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    df = df.copy()
    return df.drop(columns=columns)


def clean_raw_employee_data() -> pd.DataFrame:
    df = load_raw_employee_data()
    df = remove_duplicates(df)
    df = convert_column_type(df, [RawEmployeeCols.AGE.value], "int")
    df = convert_to_datetime(df, [RawEmployeeCols.HIRE_DATE.value])
    df = encode_categorical(df, [RawEmployeeCols.EDUCATION_LEVEL.value])
    df = rename_column(df, RawEmployeeCols.EMAIL.value, "EMAIL_ID")
    df = standardize_column_names(df)
    return df


def demo_missing_value_handling() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = load_missing_employee_data()
    df_dropped = drop_missing_rows(df)
    df_filled = fill_missing_with_mean_pd(df)
    return df, df_dropped, df_filled


def prepare_house_price_data(
    encode_neighborhood: bool = True,
    drop_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    df = load_house_prices_data()
    if encode_neighborhood:
        df = encode_categorical(df, [HousePriceCols.NEIGHBORHOOD.value])
    if drop_columns:
        df = df.drop(columns=drop_columns)
    X, y = get_features_and_target(df, "house_prices")
    return X, y


def run_imputation_pipeline(strategy: str = "mean") -> Tuple[pd.DataFrame, SimpleImputer]:
    df = load_raw_employee_data()
    return impute_with_simple_imputer(df, "raw_employee", strategy=strategy)


def demo_duplicate_removal() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = load_raw_employee_data()
    info = get_dataset_info("raw_employee")
    df_dedup = remove_duplicates(df)
    df_dedup_subset = remove_duplicates(df, subset=info.drop_columns[:3])
    return df, df_dedup, df_dedup_subset


def demo_one_hot_encoding() -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = load_house_prices_data()
    df_encoded = encode_categorical(df, [HousePriceCols.NEIGHBORHOOD.value])
    return df, df_encoded


def demo_duplicate_removal_v2() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = load_raw_employee_data()
    df_dedup = remove_duplicates(df)
    subset_cols = [
        RawEmployeeCols.EMPLOYEE_ID.value,
        RawEmployeeCols.EMAIL.value,
        RawEmployeeCols.PHONE_NUMBER.value,
    ]
    df_dedup_subset = remove_duplicates(df, subset=subset_cols)
    return df, df_dedup, df_dedup_subset


