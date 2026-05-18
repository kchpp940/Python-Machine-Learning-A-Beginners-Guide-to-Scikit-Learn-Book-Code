from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Union
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV


class BaseOptimizer(ABC):
    task_type: str = None

    @property
    @abstractmethod
    def scoring(self) -> str:
        pass

    def grid_search(
        self,
        estimator: Any,
        param_grid: Dict[str, List[Any]],
        X: np.ndarray,
        y: np.ndarray,
        cv: int = 5,
        n_jobs: int = -1,
        verbose: int = 0,
    ) -> GridSearchCV:
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            scoring=self.scoring,
            cv=cv,
            n_jobs=n_jobs,
            verbose=verbose,
            return_train_score=True,
        )
        search.fit(X, y)
        return search

    def random_search(
        self,
        estimator: Any,
        param_distributions: Dict[str, Any],
        X: np.ndarray,
        y: np.ndarray,
        cv: int = 5,
        n_iter: int = 10,
        random_state: int = 42,
        n_jobs: int = -1,
        verbose: int = 0,
    ) -> RandomizedSearchCV:
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring=self.scoring,
            cv=cv,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
            return_train_score=True,
        )
        search.fit(X, y)
        return search

    def bayesian_search(
        self,
        estimator_factory: callable,
        param_bounds: Dict[str, tuple],
        X: np.ndarray,
        y: np.ndarray,
        cv: int = 5,
        init_points: int = 5,
        n_iter: int = 10,
        random_state: int = 42,
    ):
        from bayes_opt import BayesianOptimization
        from sklearn.model_selection import cross_val_score

        def objective(**params):
            estimator = estimator_factory(**params)
            scores = cross_val_score(estimator, X, y, cv=cv, scoring=self.scoring)
            return scores.mean()

        optimizer = BayesianOptimization(
            f=objective,
            pbounds=param_bounds,
            random_state=random_state,
        )
        optimizer.maximize(init_points=init_points, n_iter=n_iter, verbose=0)
        return optimizer

    def extract_best(self, search: Any) -> Dict[str, Any]:
        if hasattr(search, 'best_params_'):
            return {
                "best_params": search.best_params_,
                "best_score": search.best_score_,
                "best_index": getattr(search, 'best_index_', None),
                "best_estimator": getattr(search, 'best_estimator_', None),
            }
        elif hasattr(search, 'max'):
            return {
                "best_params": search.max['params'],
                "best_score": search.max['target'],
                "best_index": None,
                "best_estimator": None,
            }
        raise ValueError(f"Unsupported search object type: {type(search)}")

    def organize_results(self, search: Any) -> List[Dict[str, Any]]:
        if hasattr(search, 'cv_results_'):
            cv_results = search.cv_results_
            results = []
            for i in range(len(cv_results["params"])):
                results.append({
                    "rank": cv_results["rank_test_score"][i],
                    "params": cv_results["params"][i],
                    "mean_test_score": cv_results["mean_test_score"][i],
                    "std_test_score": cv_results["std_test_score"][i],
                    "mean_train_score": cv_results.get("mean_train_score", [None])[i],
                    "std_train_score": cv_results.get("std_train_score", [None])[i],
                    "mean_fit_time": cv_results["mean_fit_time"][i],
                    "mean_score_time": cv_results["mean_score_time"][i],
                })
            results.sort(key=lambda x: x["rank"])
            return results
        elif hasattr(search, 'res'):
            results = []
            for i, res in enumerate(search.res):
                results.append({
                    "rank": i + 1,
                    "params": res['params'],
                    "mean_test_score": res['target'],
                    "std_test_score": None,
                    "mean_train_score": None,
                    "std_train_score": None,
                    "mean_fit_time": None,
                    "mean_score_time": None,
                })
            results.sort(key=lambda x: x["mean_test_score"], reverse=True)
            for i, r in enumerate(results):
                r["rank"] = i + 1
            return results
        raise ValueError(f"Unsupported search object type: {type(search)}")

    def summarize_metrics(
        self,
        search: Any,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        best = self.extract_best(search)
        summary = {"best_cv_score": best["best_score"]}
        if hasattr(search, 'cv_results_') and best["best_index"] is not None:
            summary["cv_score_std"] = search.cv_results_["std_test_score"][best["best_index"]]
        if X_test is not None and y_test is not None and best["best_estimator"] is not None:
            y_pred = best["best_estimator"].predict(X_test)
            summary.update(self._calculate_test_metrics(y_test, y_pred))
        return summary

    def build_report(
        self,
        search: Any,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        best = self.extract_best(search)
        results = self.organize_results(search)
        if hasattr(search, 'max'):
            search_method = "BayesianOptimization"
        else:
            search_method = type(search).__name__
        return {
            "task_type": self.task_type,
            "search_method": search_method,
            "scoring_metric": self.scoring,
            "total_candidates": len(results),
            "best_params": best["best_params"],
            "best_cv_score": best["best_score"],
            "metrics_summary": self.summarize_metrics(search, X_test, y_test),
            "top_candidates": results[:top_k],
        }

    def print_report(self, report: Dict[str, Any]) -> None:
        print(f"\n=== {report['task_type'].capitalize()} Optimization Report ===")
        print(f"Search: {report['search_method']} | Scoring: {report['scoring_metric']}")
        print(f"Total candidates: {report['total_candidates']}")
        print(f"\nBest parameters: {report['best_params']}")
        print(f"Best CV score: {report['best_cv_score']:.4f}")
        print(f"\nMetrics summary:")
        for k, v in report["metrics_summary"].items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
        print(f"\nTop {len(report['top_candidates'])} candidates:")
        for i, cand in enumerate(report["top_candidates"], 1):
            std = cand['std_test_score']
            std_str = f" (±{std:.4f})" if std is not None else ""
            print(f"  {i}. {cand['mean_test_score']:.4f}{std_str} | {cand['params']}")

    @abstractmethod
    def _calculate_test_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        pass


class ClassificationOptimizer(BaseOptimizer):
    task_type = "classification"
    scoring = "accuracy"

    def _calculate_test_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        return {
            "test_accuracy": accuracy_score(y_true, y_pred),
            "test_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "test_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "test_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        }


class RegressionOptimizer(BaseOptimizer):
    task_type = "regression"
    scoring = "neg_mean_squared_error"

    def _calculate_test_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
        return {
            "test_mse": mean_squared_error(y_true, y_pred),
            "test_rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "test_r2": r2_score(y_true, y_pred),
            "test_mae": mean_absolute_error(y_true, y_pred),
        }


def get_optimizer(task: Optional[str] = None, y: Optional[np.ndarray] = None) -> BaseOptimizer:
    if task is None and y is None:
        raise ValueError("Either task or y must be provided")
    if task is None:
        task = _infer_task(y)
    if task == "classification":
        return ClassificationOptimizer()
    if task == "regression":
        return RegressionOptimizer()
    raise ValueError(f"Unknown task: {task}")


def _infer_task(y: np.ndarray) -> str:
    if hasattr(y, 'dtype'):
        if y.dtype.kind in ('i', 'u'):
            return "classification"
        if y.dtype.kind == 'f':
            vals = np.unique(y)
            if len(vals) < 20 and all(float(v).is_integer() for v in vals):
                return "classification"
    return "regression"
