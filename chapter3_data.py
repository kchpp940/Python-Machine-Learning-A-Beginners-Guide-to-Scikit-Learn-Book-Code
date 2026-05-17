import pandas as pd
import numpy as np

DATA_PATH = "DATA"


def list_available_datasets():
    return ["example_data", "example_missing_data", "house_prices"]


def load_raw_employee_data():
    return pd.read_csv(f"{DATA_PATH}/example_data.csv")


def load_missing_data_example():
    return pd.read_csv(f"{DATA_PATH}/example_missing_data.csv")


def load_house_prices():
    return pd.read_csv(f"{DATA_PATH}/house-prices.csv")


def generate_synthetic_data(n_samples=100, n_features=5, random_state=42):
    np.random.seed(random_state)
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, 2, size=n_samples)
    return X, y
