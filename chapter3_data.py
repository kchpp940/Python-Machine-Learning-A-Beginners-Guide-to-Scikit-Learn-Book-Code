"""Chapter 3 Data Preparation - Unified Data Loading Module.

This module provides a single entry point for all data loading and
standardization operations used in Chapter 3. All notebooks should
import data exclusively through this module to ensure consistent
column naming, data types, and missing value handling.
"""

import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DATA")

# ==============================================================================
# Raw Employee Data Columns (uppercase, original CSV schema)
# ==============================================================================

class RawEmployeeCols:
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

RAW_COLUMNS = [
    RawEmployeeCols.EMPLOYEE_ID, RawEmployeeCols.FIRST_NAME, RawEmployeeCols.LAST_NAME,
    RawEmployeeCols.EMAIL, RawEmployeeCols.PHONE_NUMBER, RawEmployeeCols.HIRE_DATE,
    RawEmployeeCols.JOB_ID, RawEmployeeCols.YEAR_OF_EXP, RawEmployeeCols.EDUCATION_LEVEL,
    RawEmployeeCols.EDUCATION, RawEmployeeCols.CERTIFICATION, RawEmployeeCols.COMMISSION_PCT,
    RawEmployeeCols.MANAGER_ID, RawEmployeeCols.DEPARTMENT_ID, RawEmployeeCols.AGE,
    RawEmployeeCols.SALARY
]

NUMERIC_COLUMNS_RAW = [
    RawEmployeeCols.EMPLOYEE_ID, RawEmployeeCols.YEAR_OF_EXP, RawEmployeeCols.EDUCATION,
    RawEmployeeCols.CERTIFICATION, RawEmployeeCols.MANAGER_ID, RawEmployeeCols.DEPARTMENT_ID,
    RawEmployeeCols.AGE, RawEmployeeCols.SALARY
]

DATETIME_COLUMNS_RAW = [RawEmployeeCols.HIRE_DATE]

CATEGORICAL_COLUMNS_RAW = [
    RawEmployeeCols.FIRST_NAME, RawEmployeeCols.LAST_NAME, RawEmployeeCols.EMAIL,
    RawEmployeeCols.PHONE_NUMBER, RawEmployeeCols.JOB_ID, RawEmployeeCols.EDUCATION_LEVEL,
    RawEmployeeCols.COMMISSION_PCT
]

COLUMNS_TO_DROP_FOR_IMPUTATION = [
    RawEmployeeCols.EMPLOYEE_ID, RawEmployeeCols.FIRST_NAME, RawEmployeeCols.LAST_NAME,
    RawEmployeeCols.EMAIL, RawEmployeeCols.PHONE_NUMBER, RawEmployeeCols.HIRE_DATE,
    RawEmployeeCols.JOB_ID, RawEmployeeCols.COMMISSION_PCT, RawEmployeeCols.MANAGER_ID,
    RawEmployeeCols.DEPARTMENT_ID, RawEmployeeCols.SALARY, RawEmployeeCols.EDUCATION_LEVEL
]

# ==============================================================================
# Missing Employee Data Columns (subset with NaN values)
# ==============================================================================

class MissingEmployeeCols:
    EMPLOYEE_ID = "EMPLOYEE_ID"
    MANAGER_ID = "MANAGER_ID"
    DEPARTMENT_ID = "DEPARTMENT_ID"
    AGE = "AGE"

MISSING_COLUMNS = [
    MissingEmployeeCols.EMPLOYEE_ID, MissingEmployeeCols.MANAGER_ID,
    MissingEmployeeCols.DEPARTMENT_ID, MissingEmployeeCols.AGE
]

# ==============================================================================
# Standardized Employee Data Columns (lowercase, after preprocessing)
# ==============================================================================

class StdEmployeeCols:
    EMPLOYEE_ID = "employee_id"
    FIRST_NAME = "first_name"
    LAST_NAME = "last_name"
    EMAIL_ID = "email_id"
    PHONE_NUMBER = "phone_number"
    HIRE_DATE = "hire_date"
    JOB_ID = "job_id"
    YEAR_OF_EXP = "year_of_exp"
    EDUCATION = "education"
    CERTIFICATION = "certification"
    COMMISSION_PCT = "commission_pct"
    MANAGER_ID = "manager_id"
    DEPARTMENT_ID = "department_id"
    AGE = "age"
    SALARY = "salary"
    EDUCATION_LEVEL_BACHELOR = "education_level_bachelor"
    EDUCATION_LEVEL_HIGH_SCHOOL = "education_level_high_school"
    EDUCATION_LEVEL_MASTER = "education_level_master"
    EDUCATION_LEVEL_PHD = "education_level_phd"

STANDARDIZED_COLUMNS_LOWER = [
    StdEmployeeCols.EMPLOYEE_ID, StdEmployeeCols.FIRST_NAME, StdEmployeeCols.LAST_NAME,
    StdEmployeeCols.EMAIL_ID, StdEmployeeCols.PHONE_NUMBER, StdEmployeeCols.HIRE_DATE,
    StdEmployeeCols.JOB_ID, StdEmployeeCols.YEAR_OF_EXP, StdEmployeeCols.EDUCATION,
    StdEmployeeCols.CERTIFICATION, StdEmployeeCols.COMMISSION_PCT, StdEmployeeCols.MANAGER_ID,
    StdEmployeeCols.DEPARTMENT_ID, StdEmployeeCols.AGE, StdEmployeeCols.SALARY,
    StdEmployeeCols.EDUCATION_LEVEL_BACHELOR, StdEmployeeCols.EDUCATION_LEVEL_HIGH_SCHOOL,
    StdEmployeeCols.EDUCATION_LEVEL_MASTER, StdEmployeeCols.EDUCATION_LEVEL_PHD
]

# ==============================================================================
# House Prices Data Columns
# ==============================================================================

class HousePriceCols:
    HOME = "Home"
    PRICE = "Price"
    SQFT = "SqFt"
    BEDROOMS = "Bedrooms"
    BATHROOMS = "Bathrooms"
    OFFERS = "Offers"
    BRICK = "Brick"
    NEIGHBORHOOD = "Neighborhood"

HOUSE_PRICE_COLUMNS = [
    HousePriceCols.HOME, HousePriceCols.PRICE, HousePriceCols.SQFT,
    HousePriceCols.BEDROOMS, HousePriceCols.BATHROOMS, HousePriceCols.OFFERS,
    HousePriceCols.BRICK, HousePriceCols.NEIGHBORHOOD
]


def _resolve_path(filename: str) -> str:
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Data file not found: {path}\n"
            f"Expected location: {DATA_DIR}\n"
            f"Available files: {os.listdir(DATA_DIR) if os.path.isdir(DATA_DIR) else 'DATA_DIR not found'}"
        )
    return path


def load_raw_employee_data() -> pd.DataFrame:
    """Load the raw employee dataset with original column names.

    Returns:
        pd.DataFrame: DataFrame with uppercase column names matching
            the original CSV schema.
    """
    path = _resolve_path("example_data.csv")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def load_missing_employee_data() -> pd.DataFrame:
    """Load the employee dataset with intentional missing values.

    This dataset is used for demonstrating missing value handling
    techniques (imputation, deletion).

    Returns:
        pd.DataFrame: DataFrame containing EMPLOYEE_ID, MANAGER_ID,
            DEPARTMENT_ID, AGE columns with NaN values.
    """
    path = _resolve_path("example_missing_data.csv")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def load_house_prices_data() -> pd.DataFrame:
    """Load the house prices regression dataset.

    Returns:
        pd.DataFrame: DataFrame with columns: Home, Price, SqFt,
            Bedrooms, Bathrooms, Offers, Brick, Neighborhood.
    """
    path = _resolve_path("house-prices.csv")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def load_standardized_employee_data() -> pd.DataFrame:
    """Load and fully standardize the employee dataset.

    Applies the complete preprocessing pipeline:
    - Type conversion (AGE to int, HIRE_DATE to datetime)
    - One-hot encoding of EDUCATION_LEVEL
    - Email column rename to EMAIL_ID
    - Lowercase column names with underscore spaces

    Returns:
        pd.DataFrame: Fully standardized DataFrame ready for ML.
    """
    df = load_raw_employee_data()
    df[RawEmployeeCols.AGE] = df[[RawEmployeeCols.AGE]].astype(int)
    df[RawEmployeeCols.HIRE_DATE] = pd.to_datetime(
        df[RawEmployeeCols.HIRE_DATE], format='mixed', dayfirst=False
    )
    df = pd.get_dummies(df, columns=[RawEmployeeCols.EDUCATION_LEVEL])
    df = df.rename(columns={RawEmployeeCols.EMAIL: 'EMAIL_ID'})
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    return df


def get_column_mapping() -> dict:
    """Return the mapping from raw to standardized column names.

    Note: EDUCATION_LEVEL is expanded via get_dummies into multiple columns,
    so it maps to a list of output column names.

    Returns:
        dict: {raw_column_name: standardized_column_name(s)}
    """
    mapping = {}
    for col in RAW_COLUMNS:
        if col == RawEmployeeCols.EMAIL:
            mapping[col] = StdEmployeeCols.EMAIL_ID
        elif col == RawEmployeeCols.EDUCATION_LEVEL:
            mapping[col] = [
                StdEmployeeCols.EDUCATION_LEVEL_BACHELOR,
                StdEmployeeCols.EDUCATION_LEVEL_HIGH_SCHOOL,
                StdEmployeeCols.EDUCATION_LEVEL_MASTER,
                StdEmployeeCols.EDUCATION_LEVEL_PHD,
            ]
        else:
            mapping[col] = col.lower()
    return mapping


def get_simple_column_mapping() -> dict:
    """Return 1:1 mapping for columns that are directly renamed (not expanded).

    Returns:
        dict: {raw_column_name: standardized_column_name}
    """
    return {
        RawEmployeeCols.EMPLOYEE_ID: StdEmployeeCols.EMPLOYEE_ID,
        RawEmployeeCols.FIRST_NAME: StdEmployeeCols.FIRST_NAME,
        RawEmployeeCols.LAST_NAME: StdEmployeeCols.LAST_NAME,
        RawEmployeeCols.EMAIL: StdEmployeeCols.EMAIL_ID,
        RawEmployeeCols.PHONE_NUMBER: StdEmployeeCols.PHONE_NUMBER,
        RawEmployeeCols.HIRE_DATE: StdEmployeeCols.HIRE_DATE,
        RawEmployeeCols.JOB_ID: StdEmployeeCols.JOB_ID,
        RawEmployeeCols.YEAR_OF_EXP: StdEmployeeCols.YEAR_OF_EXP,
        RawEmployeeCols.EDUCATION: StdEmployeeCols.EDUCATION,
        RawEmployeeCols.CERTIFICATION: StdEmployeeCols.CERTIFICATION,
        RawEmployeeCols.COMMISSION_PCT: StdEmployeeCols.COMMISSION_PCT,
        RawEmployeeCols.MANAGER_ID: StdEmployeeCols.MANAGER_ID,
        RawEmployeeCols.DEPARTMENT_ID: StdEmployeeCols.DEPARTMENT_ID,
        RawEmployeeCols.AGE: StdEmployeeCols.AGE,
        RawEmployeeCols.SALARY: StdEmployeeCols.SALARY,
    }


def list_available_datasets() -> list:
    """List all dataset files available in the DATA directory.

    Returns:
        list: Filenames of available CSV datasets.
    """
    if not os.path.isdir(DATA_DIR):
        return []
    return [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
