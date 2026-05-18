"""统一数据集加载与特征说明模块。

所有数据集通过注册表集中管理，每个数据集定义包含：
- name: 稳定的数据集标识
- source: 数据源类型 (local_csv / synthetic / sklearn_builtin)
- feature_names: 特征列名列表
- target_name: 目标列名
- task_type: 任务类型 (regression / classification / clustering / data_preparation)
- loader: 数据加载函数，返回 (X, y) 或 (X, None)

所有 notebook 统一通过 load(name) 获取 DatasetResult，不要拆散元信息。
"""

import os
import re
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional, Dict, Tuple, Union, Any


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "DATA")
RANDOM_STATE = 42


class TaskType(str, Enum):
    REGRESSION = "regression"
    CLASSIFICATION = "classification"
    CLUSTERING = "clustering"
    DATA_PREPARATION = "data_preparation"


class DatasetSource(str, Enum):
    LOCAL_CSV = "local_csv"
    SYNTHETIC = "synthetic"
    SKLEARN_BUILTIN = "sklearn_builtin"


@dataclass
class DatasetResult:
    """统一的数据集返回对象。notebook 应该始终使用这个对象，不要拆散。"""
    dataset_name: str
    source: DatasetSource
    task_type: TaskType
    X: Union[np.ndarray, pd.DataFrame]
    y: Union[np.ndarray, pd.Series, pd.DataFrame, None]
    feature_names: List[str]
    target_name: Optional[str]
    raw_df: Optional[pd.DataFrame] = None

    @property
    def num_samples(self) -> int:
        return len(self.X)

    @property
    def num_features(self) -> int:
        return len(self.feature_names)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "source": self.source.value,
            "task_type": self.task_type.value,
            "num_samples": self.num_samples,
            "num_features": self.num_features,
            "feature_names": self.feature_names,
            "target_name": self.target_name,
        }

    def __repr__(self) -> str:
        return (
            f"DatasetResult(name={self.dataset_name!r}, "
            f"task={self.task_type.value!r}, "
            f"samples={self.num_samples}, "
            f"features={self.num_features})"
        )


@dataclass
class DatasetEntry:
    """数据集注册表条目。只保留稳定的核心字段。"""
    name: str
    source: DatasetSource
    feature_names: List[str]
    target_name: Optional[str]
    task_type: TaskType
    loader: Callable[[], Tuple[Union[np.ndarray, pd.DataFrame], Union[np.ndarray, pd.Series, None]]]
    description: str = ""
    raw_df_loader: Optional[Callable[[], pd.DataFrame]] = None


# ---------------------------------------------------------------------------
# 数据加载函数
# ---------------------------------------------------------------------------

def _resolve_path(filename: str) -> str:
    """智能解析数据文件路径。"""
    candidates = [
        os.path.join(DATA_DIR, filename),
        os.path.join(os.getcwd(), filename),
        os.path.join(os.getcwd(), "DATA", filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return os.path.join(DATA_DIR, filename)


def _load_csv_df(filename: str) -> pd.DataFrame:
    return pd.read_csv(_resolve_path(filename))


def _make_classification(**kwargs) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import make_classification
    params = {"random_state": RANDOM_STATE, **kwargs}
    return make_classification(**params)


def _make_regression(**kwargs) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import make_regression
    params = {"random_state": RANDOM_STATE, **kwargs}
    return make_regression(**params)


def _make_blobs(**kwargs) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import make_blobs
    params = {"random_state": RANDOM_STATE, **kwargs}
    return make_blobs(**params)


def _make_moons(**kwargs) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import make_moons
    params = {"random_state": RANDOM_STATE, **kwargs}
    return make_moons(**params)


# ---------------------------------------------------------------------------
# 具体数据集加载器
# ---------------------------------------------------------------------------

def _load_house_prices() -> Tuple[pd.DataFrame, pd.Series]:
    df = _load_csv_df("house-prices.csv")
    feature_cols = ["SqFt", "Bedrooms", "Bathrooms", "Offers"]
    target_col = "Price"
    return df[feature_cols].copy(), df[target_col].copy()


def _load_house_prices_raw() -> pd.DataFrame:
    return _load_csv_df("house-prices.csv")


def _load_raw_employee() -> Tuple[pd.DataFrame, pd.Series]:
    df = _load_csv_df("example_data.csv")
    feature_cols = ["YEAR_OF_EXP", "EDUCATION", "CERTIFICATION", "AGE"]
    target_col = "SALARY"
    return df[feature_cols].copy(), df[target_col].copy()


def _load_raw_employee_raw() -> pd.DataFrame:
    return _load_csv_df("example_data.csv")


def _load_missing_employee() -> Tuple[pd.DataFrame, pd.Series]:
    df = _load_csv_df("example_missing_data.csv")
    feature_cols = ["MANAGER_ID", "DEPARTMENT_ID"]
    target_col = "AGE"
    return df[feature_cols].copy(), df[target_col].copy()


def _load_missing_employee_raw() -> pd.DataFrame:
    return _load_csv_df("example_missing_data.csv")


def _make_synth_classification() -> Tuple[np.ndarray, np.ndarray]:
    return _make_classification(n_samples=1000, n_features=10, n_informative=5, n_redundant=2)


def _make_synth_classification_small() -> Tuple[np.ndarray, np.ndarray]:
    return _make_classification(n_samples=1000, n_features=5)


def _make_synth_classification_multiclass() -> Tuple[np.ndarray, np.ndarray]:
    return _make_classification(n_samples=1000, n_features=10, n_informative=5, n_classes=4)


def _make_synth_regression() -> Tuple[np.ndarray, np.ndarray]:
    return _make_regression(n_samples=1000, n_features=10, n_informative=5)


def _make_synth_regression_small() -> Tuple[np.ndarray, np.ndarray]:
    return _make_regression(n_samples=100, n_features=5)


def _make_synth_regression_noise10() -> Tuple[np.ndarray, np.ndarray]:
    return _make_regression(n_samples=50, n_features=1, noise=10)


def _make_synth_regression_noise20() -> Tuple[np.ndarray, np.ndarray]:
    return _make_regression(n_samples=50, n_features=1, noise=20)


def _make_synth_blobs() -> Tuple[np.ndarray, np.ndarray]:
    return _make_blobs(n_samples=150, n_features=2, centers=3)


def _make_synth_blobs_rs0() -> Tuple[np.ndarray, np.ndarray]:
    return _make_blobs(n_samples=150, n_features=2, centers=3, random_state=0)


def _make_synth_moons() -> Tuple[np.ndarray, np.ndarray]:
    return _make_moons(n_samples=100, noise=0.1)


def _make_synth_moons_noise05() -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import make_moons
    return make_moons(n_samples=100, noise=0.1)


def _make_synth_health() -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(123)
    n_samples = 1000
    height = np.random.normal(175, 10, n_samples)
    weight = np.random.normal(70, 5, n_samples)
    age = np.random.normal(35, 5, n_samples)
    gender = np.random.choice([0, 1], n_samples, p=[0.4, 0.6])
    health_condition = np.where((height - weight + age + gender * 10 + np.random.normal(0, 10, n_samples)) > 350, 1, 0)
    X = np.column_stack([height, weight, age, gender])
    y = health_condition
    return X, y


def _make_synth_gender() -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(RANDOM_STATE)
    n_samples = 1000
    height = np.random.normal(loc=170, scale=5, size=n_samples)
    weight = np.random.normal(loc=70, scale=10, size=n_samples)
    age = np.random.normal(loc=30, scale=5, size=n_samples)
    gender = np.random.randint(low=0, high=2, size=n_samples)
    X = np.column_stack([height, weight, age])
    y = gender
    return X, y


def _make_synth_savings() -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(123)
    n_samples = 100
    x1 = np.random.normal(10, 2, n_samples)
    x2 = np.random.normal(5, 1, n_samples)
    y = 2 * x1 + 3 * x2 + np.random.normal(0, 1, n_samples)
    X = np.column_stack([x1, x2])
    return X, y


def _make_synth_simple_reg() -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(123)
    n_samples = 1000
    X = np.random.rand(n_samples, 2)
    y = 3 * X[:, 0] + 5 * X[:, 1] + np.random.randn(n_samples) * 0.2
    return X, y


# ---------------------------------------------------------------------------
# 数据集注册表
# ---------------------------------------------------------------------------

REGISTRY: Dict[str, DatasetEntry] = {
    # --- CSV 数据集 ---
    "house_prices": DatasetEntry(
        name="house_prices",
        source=DatasetSource.LOCAL_CSV,
        feature_names=["SqFt", "Bedrooms", "Bathrooms", "Offers"],
        target_name="Price",
        task_type=TaskType.REGRESSION,
        loader=_load_house_prices,
        raw_df_loader=_load_house_prices_raw,
        description="房价预测数据集，包含房屋面积、卧室数量、浴室数量、报价次数等特征。",
    ),
    "raw_employee": DatasetEntry(
        name="raw_employee",
        source=DatasetSource.LOCAL_CSV,
        feature_names=["YEAR_OF_EXP", "EDUCATION", "CERTIFICATION", "AGE"],
        target_name="SALARY",
        task_type=TaskType.DATA_PREPARATION,
        loader=_load_raw_employee,
        raw_df_loader=_load_raw_employee_raw,
        description="员工基本信息数据集，用于数据准备、清洗和预处理练习。",
    ),
    "missing_employee": DatasetEntry(
        name="missing_employee",
        source=DatasetSource.LOCAL_CSV,
        feature_names=["MANAGER_ID", "DEPARTMENT_ID"],
        target_name="AGE",
        task_type=TaskType.DATA_PREPARATION,
        loader=_load_missing_employee,
        raw_df_loader=_load_missing_employee_raw,
        description="包含缺失值的员工数据集，用于缺失值处理练习。",
    ),
    # --- 合成分类数据集 ---
    "synth_classification": DatasetEntry(
        name="synth_classification",
        source=DatasetSource.SYNTHETIC,
        feature_names=[f"feature_{i}" for i in range(10)],
        target_name="target",
        task_type=TaskType.CLASSIFICATION,
        loader=_make_synth_classification,
        description="合成二分类数据集，10个特征（5个有效，2个冗余），1000个样本。",
    ),
    "synth_classification_small": DatasetEntry(
        name="synth_classification_small",
        source=DatasetSource.SYNTHETIC,
        feature_names=[f"feature_{i}" for i in range(5)],
        target_name="target",
        task_type=TaskType.CLASSIFICATION,
        loader=_make_synth_classification_small,
        description="合成二分类数据集（小），5个特征，1000个样本。",
    ),
    "synth_classification_multiclass": DatasetEntry(
        name="synth_classification_multiclass",
        source=DatasetSource.SYNTHETIC,
        feature_names=[f"feature_{i}" for i in range(10)],
        target_name="target",
        task_type=TaskType.CLASSIFICATION,
        loader=_make_synth_classification_multiclass,
        description="合成多分类数据集，10个特征（5个有效），4个类别，1000个样本。",
    ),
    "synth_health": DatasetEntry(
        name="synth_health",
        source=DatasetSource.SYNTHETIC,
        feature_names=["Height", "Weight", "Age", "Gender"],
        target_name="Health Condition",
        task_type=TaskType.CLASSIFICATION,
        loader=_make_synth_health,
        description="合成健康数据集，4个特征（身高、体重、年龄、性别），1000个样本。",
    ),
    "synth_gender": DatasetEntry(
        name="synth_gender",
        source=DatasetSource.SYNTHETIC,
        feature_names=["height", "weight", "age"],
        target_name="gender",
        task_type=TaskType.CLASSIFICATION,
        loader=_make_synth_gender,
        description="合成性别预测数据集，3个特征（身高、体重、年龄），1000个样本。",
    ),
    # --- 合成回归数据集 ---
    "synth_regression": DatasetEntry(
        name="synth_regression",
        source=DatasetSource.SYNTHETIC,
        feature_names=[f"feature_{i}" for i in range(10)],
        target_name="target",
        task_type=TaskType.REGRESSION,
        loader=_make_synth_regression,
        description="合成回归数据集，10个特征（5个有效），1000个样本。",
    ),
    "synth_regression_small": DatasetEntry(
        name="synth_regression_small",
        source=DatasetSource.SYNTHETIC,
        feature_names=[f"feature_{i}" for i in range(5)],
        target_name="target",
        task_type=TaskType.REGRESSION,
        loader=_make_synth_regression_small,
        description="合成回归数据集（小），5个特征，100个样本。",
    ),
    "synth_regression_noise10": DatasetEntry(
        name="synth_regression_noise10",
        source=DatasetSource.SYNTHETIC,
        feature_names=["x"],
        target_name="y",
        task_type=TaskType.REGRESSION,
        loader=_make_synth_regression_noise10,
        description="合成回归数据集（噪声10），1个特征，50个样本。",
    ),
    "synth_regression_noise20": DatasetEntry(
        name="synth_regression_noise20",
        source=DatasetSource.SYNTHETIC,
        feature_names=["x"],
        target_name="y",
        task_type=TaskType.REGRESSION,
        loader=_make_synth_regression_noise20,
        description="合成回归数据集（噪声20），1个特征，50个样本。",
    ),
    "synth_savings": DatasetEntry(
        name="synth_savings",
        source=DatasetSource.SYNTHETIC,
        feature_names=["age", "income"],
        target_name="savings",
        task_type=TaskType.REGRESSION,
        loader=_make_synth_savings,
        description="合成储蓄预测数据集，2个特征（年龄、收入），100个样本。",
    ),
    "synth_simple_reg": DatasetEntry(
        name="synth_simple_reg",
        source=DatasetSource.SYNTHETIC,
        feature_names=["x1", "x2"],
        target_name="y",
        task_type=TaskType.REGRESSION,
        loader=_make_synth_simple_reg,
        description="合成简单回归数据集，2个特征，1000个样本。",
    ),
    # --- 合成聚类/流形数据集 ---
    "synth_blobs": DatasetEntry(
        name="synth_blobs",
        source=DatasetSource.SYNTHETIC,
        feature_names=["x", "y"],
        target_name="cluster",
        task_type=TaskType.CLUSTERING,
        loader=_make_synth_blobs,
        description="合成聚类数据集，2个特征，3个簇，150个样本。",
    ),
    "synth_blobs_rs0": DatasetEntry(
        name="synth_blobs_rs0",
        source=DatasetSource.SYNTHETIC,
        feature_names=["x", "y"],
        target_name="cluster",
        task_type=TaskType.CLUSTERING,
        loader=_make_synth_blobs_rs0,
        description="合成聚类数据集（random_state=0），2个特征，3个簇，150个样本。",
    ),
    "synth_moons": DatasetEntry(
        name="synth_moons",
        source=DatasetSource.SYNTHETIC,
        feature_names=["x", "y"],
        target_name="target",
        task_type=TaskType.CLASSIFICATION,
        loader=_make_synth_moons,
        description="合成半月形数据集，2个特征，100个样本。",
    ),
    "synth_moons_noise05": DatasetEntry(
        name="synth_moons_noise05",
        source=DatasetSource.SYNTHETIC,
        feature_names=["x", "y"],
        target_name="target",
        task_type=TaskType.CLASSIFICATION,
        loader=_make_synth_moons_noise05,
        description="合成半月形数据集（无随机种子），2个特征，100个样本。",
    ),
}


# ---------------------------------------------------------------------------
# 公共 API
# ---------------------------------------------------------------------------

def list_datasets() -> List[str]:
    """返回所有可用数据集名称。"""
    return sorted(REGISTRY.keys())


def get_entry(name: str) -> DatasetEntry:
    """获取数据集注册条目。"""
    if name not in REGISTRY:
        available = ", ".join(list_datasets())
        raise ValueError(f"Dataset '{name}' not found. Available: {available}")
    return REGISTRY[name]


def load(name: str, as_dataframe: bool = False) -> DatasetResult:
    """加载数据集，返回统一的 DatasetResult 对象。

    Args:
        name: 数据集名称
        as_dataframe: 是否将 X/y 转为 DataFrame/Series（默认返回 numpy 数组或 DataFrame）

    Returns:
        DatasetResult: 包含 X, y, feature_names, target_name, task_type 等

    Examples:
        >>> ds = dl.load("house_prices")
        >>> print(ds)
        DatasetResult(name='house_prices', task='regression', samples=128, features=4)
        >>> X, y = ds.X, ds.y
        >>> print(ds.feature_names)
        ['SqFt', 'Bedrooms', 'Bathrooms', 'Offers']
    """
    entry = get_entry(name)
    X, y = entry.loader()

    raw_df = None
    if entry.raw_df_loader is not None:
        try:
            raw_df = entry.raw_df_loader()
        except Exception:
            pass

    if as_dataframe and not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X, columns=entry.feature_names)
        if y is not None and not isinstance(y, (pd.Series, pd.DataFrame)):
            y = pd.Series(y, name=entry.target_name)

    return DatasetResult(
        dataset_name=name,
        source=entry.source,
        task_type=entry.task_type,
        X=X,
        y=y,
        feature_names=entry.feature_names,
        target_name=entry.target_name,
        raw_df=raw_df,
    )


def load_raw(name: str) -> pd.DataFrame:
    """加载原始 CSV DataFrame（仅适用于 LOCAL_CSV 数据源）。"""
    entry = get_entry(name)
    if entry.source != DatasetSource.LOCAL_CSV or entry.raw_df_loader is None:
        raise ValueError(f"Dataset '{name}' does not support raw DataFrame loading")
    return entry.raw_df_loader()


def describe(name: Optional[str] = None) -> None:
    """打印数据集信息。"""
    if name:
        entries = {name: get_entry(name)}
    else:
        entries = REGISTRY

    for n, entry in entries.items():
        print(f"\n=== {n} ===")
        print(f"  Source:      {entry.source.value}")
        print(f"  Task:        {entry.task_type.value}")
        print(f"  Features:    {entry.feature_names}")
        print(f"  Target:      {entry.target_name}")
        if entry.description:
            print(f"  Description: {entry.description}")


# ---------------------------------------------------------------------------
# 兼容层（供已有 notebook 过渡使用，新代码请使用 load()）
# ---------------------------------------------------------------------------

def load_dataset(name: str) -> pd.DataFrame:
    """兼容旧接口：返回原始 DataFrame。新代码请用 load_raw(name)。"""
    return load_raw(name)


def load_xy(name: str, return_X_y: bool = True, return_meta: bool = False):
    """兼容旧接口。新代码请直接使用 load(name) 获取 DatasetResult。"""
    ds = load(name)
    if return_meta:
        return ds
    if return_X_y:
        return ds.X, ds.y
    return ds.X


def make_dataset(name: str, return_X_y: bool = True, as_dataframe: bool = False):
    """兼容旧接口。新代码请直接使用 load(name, as_dataframe=...)。"""
    ds = load(name, as_dataframe=as_dataframe)
    if return_X_y:
        return ds.X, ds.y
    return ds


def get_dataset_info(name: str) -> DatasetEntry:
    """兼容旧接口：获取数据集信息。新代码请用 get_entry(name)。"""
    return get_entry(name)


def load_house_prices_data() -> pd.DataFrame:
    return load_raw("house_prices")


def load_raw_employee_data() -> pd.DataFrame:
    return load_raw("raw_employee")


def load_missing_employee_data() -> pd.DataFrame:
    return load_raw("missing_employee")


class HousePriceCols(str, Enum):
    HOME = "Home"
    PRICE = "Price"
    SQFT = "SqFt"
    BEDROOMS = "Bedrooms"
    BATHROOMS = "Bathrooms"
    OFFERS = "Offers"
    BRICK = "Brick"
    NEIGHBORHOOD = "Neighborhood"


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


# 兼容旧模块 chapter3_data 的导出别名
list_available_datasets = list_datasets
print_dataset_info = describe
