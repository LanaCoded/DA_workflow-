"""
AutoML Hyperparameter Optimization Module
GridSearchCV, RandomizedSearchCV, Optuna, and Bayesian Optimization nodes.
Includes search space builder, trial tracking, parameter importance, and convergence analysis.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Callable, Tuple, Union
import time
import logging
import warnings

from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold, KFold, cross_val_score
)

from automl_core import logger, TaskType

warnings.filterwarnings('ignore')

# ─── Optional library guards ────────────────────────────────────────────────
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

try:
    from skopt import BayesSearchCV
    from skopt.space import Real, Integer, Categorical
    HAS_SKOPT = True
except ImportError:
    HAS_SKOPT = False

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False


# ==================== SEARCH SPACE BUILDER ====================

class SearchSpaceBuilder:
    """Automatically generates hyperparameter search spaces for known model types."""

    GRID_SPACES: Dict[str, Dict[str, List]] = {
        'random_forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 5, 10, 20],
            'min_samples_split': [2, 5, 10],
            'max_features': ['sqrt', 'log2'],
        },
        'gradient_boosting': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'max_depth': [3, 5, 7],
            'subsample': [0.8, 1.0],
        },
        'xgboost': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7, 10],
            'subsample': [0.6, 0.8, 1.0],
            'colsample_bytree': [0.6, 0.8, 1.0],
        },
        'lightgbm': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.05, 0.1],
            'num_leaves': [15, 31, 63],
            'max_depth': [-1, 5, 10],
        },
        'logistic_regression': {
            'C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
            'penalty': ['l2'],
            'solver': ['lbfgs', 'saga'],
        },
        'ridge_regression': {
            'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        },
        'lasso_regression': {
            'alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
        },
        'svm': {
            'C': [0.1, 1.0, 10.0, 100.0],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto'],
        },
        'knn': {
            'n_neighbors': [3, 5, 7, 11, 15],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan'],
        },
        'decision_tree': {
            'max_depth': [None, 5, 10, 20],
            'min_samples_split': [2, 5, 10],
            'criterion': ['gini', 'entropy'],
        },
        'catboost': {
            'iterations': [50, 100, 200],
            'learning_rate': [0.01, 0.05, 0.1],
            'depth': [4, 6, 8],
        },
        'hist_gradient_boosting': {
            'max_iter': [50, 100, 200],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [None, 5, 10],
        },
    }

    OPTUNA_SPACES: Dict[str, Callable] = {}  # populated below

    @classmethod
    def get_grid_space(cls, model_name: str) -> Dict[str, List]:
        """Get grid search space for a known model."""
        return cls.GRID_SPACES.get(model_name, {})

    @classmethod
    def get_random_space(cls, model_name: str, n_iter: int = 50) -> Dict[str, Any]:
        """Get random search space (wider distributions)."""
        from scipy.stats import loguniform, randint, uniform
        RANDOM_SPACES: Dict[str, Dict[str, Any]] = {
            'random_forest': {
                'n_estimators': randint(50, 500),
                'max_depth': randint(3, 30),
                'min_samples_split': randint(2, 20),
            },
            'gradient_boosting': {
                'n_estimators': randint(50, 500),
                'learning_rate': loguniform(1e-4, 0.5),
                'max_depth': randint(2, 10),
                'subsample': uniform(0.5, 0.5),
            },
            'xgboost': {
                'n_estimators': randint(50, 500),
                'learning_rate': loguniform(1e-4, 0.5),
                'max_depth': randint(3, 12),
                'subsample': uniform(0.5, 0.5),
                'colsample_bytree': uniform(0.5, 0.5),
                'gamma': loguniform(1e-8, 1.0),
            },
            'lightgbm': {
                'n_estimators': randint(50, 500),
                'learning_rate': loguniform(1e-4, 0.5),
                'num_leaves': randint(10, 300),
                'subsample': uniform(0.5, 0.5),
            },
            'logistic_regression': {
                'C': loguniform(1e-4, 100),
            },
            'ridge_regression': {
                'alpha': loguniform(1e-4, 100),
            },
            'svm': {
                'C': loguniform(0.01, 100),
                'gamma': loguniform(1e-6, 1.0),
            },
        }
        return RANDOM_SPACES.get(model_name, {})

    @classmethod
    def get_optuna_space(cls, trial, model_name: str) -> Dict[str, Any]:
        """Define Optuna trial suggest space for a model."""
        spaces: Dict[str, Callable] = {
            'random_forest': lambda t: {
                'n_estimators': t.suggest_int('n_estimators', 50, 500),
                'max_depth': t.suggest_int('max_depth', 2, 30),
                'min_samples_split': t.suggest_int('min_samples_split', 2, 20),
                'max_features': t.suggest_categorical('max_features', ['sqrt', 'log2']),
            },
            'gradient_boosting': lambda t: {
                'n_estimators': t.suggest_int('n_estimators', 50, 500),
                'learning_rate': t.suggest_float('learning_rate', 1e-4, 0.5, log=True),
                'max_depth': t.suggest_int('max_depth', 2, 10),
                'subsample': t.suggest_float('subsample', 0.5, 1.0),
            },
            'xgboost': lambda t: {
                'n_estimators': t.suggest_int('n_estimators', 50, 500),
                'learning_rate': t.suggest_float('learning_rate', 1e-4, 0.5, log=True),
                'max_depth': t.suggest_int('max_depth', 3, 12),
                'subsample': t.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': t.suggest_float('colsample_bytree', 0.5, 1.0),
                'gamma': t.suggest_float('gamma', 1e-8, 1.0, log=True),
            },
            'lightgbm': lambda t: {
                'n_estimators': t.suggest_int('n_estimators', 50, 500),
                'learning_rate': t.suggest_float('learning_rate', 1e-4, 0.5, log=True),
                'num_leaves': t.suggest_int('num_leaves', 10, 300),
                'subsample': t.suggest_float('subsample', 0.5, 1.0),
            },
            'logistic_regression': lambda t: {
                'C': t.suggest_float('C', 1e-4, 100, log=True),
            },
            'ridge_regression': lambda t: {
                'alpha': t.suggest_float('alpha', 1e-4, 100, log=True),
            },
            'lasso_regression': lambda t: {
                'alpha': t.suggest_float('alpha', 1e-4, 100, log=True),
            },
            'svm': lambda t: {
                'C': t.suggest_float('C', 0.01, 100, log=True),
                'gamma': t.suggest_float('gamma', 1e-6, 1.0, log=True),
            },
            'svr': lambda t: {
                'C': t.suggest_float('C', 0.01, 100, log=True),
                'epsilon': t.suggest_float('epsilon', 1e-4, 1.0, log=True),
                'kernel': t.suggest_categorical('kernel', ['rbf', 'linear']),
            },
            'knn': lambda t: {
                'n_neighbors': t.suggest_int('n_neighbors', 3, 20),
                'weights': t.suggest_categorical('weights', ['uniform', 'distance']),
                'metric': t.suggest_categorical('metric', ['euclidean', 'manhattan']),
            },
            'decision_tree': lambda t: {
                'max_depth': t.suggest_int('max_depth', 2, 30),
                'min_samples_split': t.suggest_int('min_samples_split', 2, 20),
            },
            'catboost': lambda t: {
                'iterations': t.suggest_int('iterations', 50, 300),
                'learning_rate': t.suggest_float('learning_rate', 1e-4, 0.5, log=True),
                'depth': t.suggest_int('depth', 4, 10),
            },
            'hist_gradient_boosting': lambda t: {
                'max_iter': t.suggest_int('max_iter', 50, 300),
                'learning_rate': t.suggest_float('learning_rate', 1e-4, 0.5, log=True),
                'max_depth': t.suggest_int('max_depth', 2, 15),
            },
        }
        if model_name in spaces:
            return spaces[model_name](trial)
        return {}


# ==================== HPO NODES ====================

class HPOResult:
    """Container for HPO results."""
    def __init__(self, best_params: Dict[str, Any], best_score: float,
                 model_name: str, n_trials: int, history: List[Dict[str, Any]],
                 method: str):
        self.best_params = best_params
        self.best_score = best_score
        self.model_name = model_name
        self.n_trials = n_trials
        self.history = history
        self.method = method
        self.optimization_time: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'method': self.method,
            'model_name': self.model_name,
            'best_params': self.best_params,
            'best_score': self.best_score,
            'n_trials': self.n_trials,
            'optimization_time': self.optimization_time,
        }

    def __repr__(self):
        return (f"HPOResult(method={self.method}, model={self.model_name}, "
                f"best_score={self.best_score:.4f}, trials={self.n_trials})")


class GridSearchNode:
    """Grid Search CV node."""

    def __init__(self, cv: int = 5, scoring: Optional[str] = None,
                 n_jobs: int = -1, verbose: int = 0):
        self.cv = cv
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.logger = logger

    def optimize(self, model: Any, model_name: str,
                 X: np.ndarray, y: np.ndarray,
                 param_grid: Optional[Dict[str, List]] = None) -> HPOResult:
        """Run grid search."""
        if param_grid is None:
            param_grid = SearchSpaceBuilder.get_grid_space(model_name)

        if not param_grid:
            self.logger.warning(f"No grid space found for '{model_name}', using default params")
            score = float(cross_val_score(model, X, y, cv=self.cv,
                                          scoring=self.scoring, n_jobs=self.n_jobs).mean())
            return HPOResult(model.get_params() if hasattr(model, 'get_params') else {},
                            score, model_name, 1, [], 'grid_search')

        self.logger.info(f"[GridSearch] Starting on {model_name} — {len(list(self._grid_size(param_grid)))} combinations")
        start = time.time()

        gs = GridSearchCV(model, param_grid, cv=self.cv, scoring=self.scoring,
                          n_jobs=self.n_jobs, verbose=self.verbose, refit=True)
        gs.fit(X, y)

        history = [
            {'params': gs.cv_results_['params'][i], 'mean_score': gs.cv_results_['mean_test_score'][i]}
            for i in range(len(gs.cv_results_['params']))
        ]

        result = HPOResult(
            best_params=gs.best_params_,
            best_score=float(gs.best_score_),
            model_name=model_name,
            n_trials=len(history),
            history=history,
            method='grid_search'
        )
        result.optimization_time = time.time() - start
        self.logger.info(f"[GridSearch] Done — Best score: {result.best_score:.4f} in {result.optimization_time:.1f}s")
        return result

    @staticmethod
    def _grid_size(param_grid: Dict[str, List]) -> range:
        size = 1
        for v in param_grid.values():
            size *= len(v)
        return range(size)


class RandomSearchNode:
    """Randomized Search CV node."""

    def __init__(self, n_iter: int = 50, cv: int = 5,
                 scoring: Optional[str] = None, n_jobs: int = -1):
        self.n_iter = n_iter
        self.cv = cv
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.logger = logger

    def optimize(self, model: Any, model_name: str,
                 X: np.ndarray, y: np.ndarray,
                 param_distributions: Optional[Dict[str, Any]] = None) -> HPOResult:
        """Run randomized search."""
        if param_distributions is None:
            param_distributions = SearchSpaceBuilder.get_random_space(model_name, self.n_iter)

        if not param_distributions:
            self.logger.warning(f"No random space found for '{model_name}'")
            score = float(cross_val_score(model, X, y, cv=self.cv,
                                          scoring=self.scoring, n_jobs=self.n_jobs).mean())
            return HPOResult({}, score, model_name, 1, [], 'random_search')

        self.logger.info(f"[RandomSearch] Starting on {model_name} — {self.n_iter} iterations")
        start = time.time()

        rs = RandomizedSearchCV(model, param_distributions, n_iter=self.n_iter,
                                cv=self.cv, scoring=self.scoring, n_jobs=self.n_jobs,
                                random_state=42, verbose=0, refit=True)
        rs.fit(X, y)

        history = [
            {'params': rs.cv_results_['params'][i], 'mean_score': rs.cv_results_['mean_test_score'][i]}
            for i in range(len(rs.cv_results_['params']))
        ]

        result = HPOResult(
            best_params=rs.best_params_,
            best_score=float(rs.best_score_),
            model_name=model_name,
            n_trials=len(history),
            history=history,
            method='random_search'
        )
        result.optimization_time = time.time() - start
        self.logger.info(f"[RandomSearch] Done — Best score: {result.best_score:.4f} in {result.optimization_time:.1f}s")
        return result


class OptunaSearchNode:
    """Optuna-based Bayesian hyperparameter optimization node."""

    def __init__(self, n_trials: int = 100, cv: int = 5,
                 scoring: Optional[str] = None, direction: str = 'maximize',
                 timeout: Optional[float] = None, n_jobs: int = 1,
                 sampler_name: str = 'tpe'):
        if not HAS_OPTUNA:
            raise ImportError("optuna not installed. Run: pip install optuna")
        self.n_trials = n_trials
        self.cv = cv
        self.scoring = scoring
        self.direction = direction
        self.timeout = timeout
        self.n_jobs = n_jobs
        self.sampler_name = sampler_name
        self.logger = logger
        self._study = None

    def _get_sampler(self):
        if self.sampler_name == 'tpe':
            return optuna.samplers.TPESampler(seed=42)
        elif self.sampler_name == 'cmaes':
            return optuna.samplers.CmaEsSampler(seed=42)
        elif self.sampler_name == 'random':
            return optuna.samplers.RandomSampler(seed=42)
        return optuna.samplers.TPESampler(seed=42)

    def optimize(self, model_class: Any, model_name: str,
                 model_fixed_params: Dict[str, Any],
                 X: np.ndarray, y: np.ndarray) -> HPOResult:
        """Run Optuna study with parallel trials and fold pruning."""
        self.logger.info(f"[Optuna] Starting on {model_name} — {self.n_trials} trials (n_jobs={self.n_jobs})")
        start = time.time()
        trial_history: List[Dict[str, Any]] = []

        import inspect
        import threading
        from sklearn.base import clone
        from sklearn.metrics import get_scorer
        
        history_lock = threading.Lock()
        sig = inspect.signature(model_class)
        has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

        # If running trials in parallel, limit the inner model's CPU cores to prevent thrashing
        fixed_params = model_fixed_params.copy()
        if self.n_jobs > 1 and 'n_jobs' in fixed_params:
            fixed_params['n_jobs'] = 1

        def objective(trial):
            search_params = SearchSpaceBuilder.get_optuna_space(trial, model_name)
            params = {**fixed_params, **search_params}
            if not has_kwargs:
                params = {k: v for k, v in params.items() if k in sig.parameters}

            try:
                model = model_class(**params)
                cv_obj = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=42) \
                    if self.scoring and 'accuracy' in (self.scoring or '') else \
                    KFold(n_splits=self.cv, shuffle=True, random_state=42)
                
                scorer = get_scorer(self.scoring) if self.scoring else None
                fold_scores = []

                # Manual CV loop to support early trial pruning
                for fold_idx, (train_idx, val_idx) in enumerate(cv_obj.split(X, y)):
                    X_train_cv, X_val_cv = X[train_idx], X[val_idx]
                    y_train_cv, y_val_cv = y[train_idx], y[val_idx]
                    
                    model_fold = clone(model)
                    model_fold.fit(X_train_cv, y_train_cv)
                    
                    if scorer:
                        fold_score = float(scorer(model_fold, X_val_cv, y_val_cv))
                    else:
                        fold_score = float(model_fold.score(X_val_cv, y_val_cv))
                    
                    fold_scores.append(fold_score)
                    current_avg = float(np.mean(fold_scores))
                    
                    # Report intermediate fold average to Optuna
                    trial.report(current_avg, step=fold_idx)
                    
                    # Raise TrialPruned if performance is suboptimal
                    if trial.should_prune():
                        with history_lock:
                            trial_history.append({
                                'trial': trial.number, 
                                'params': search_params, 
                                'score': current_avg, 
                                'pruned': True
                            })
                        raise optuna.TrialPruned()

                score = float(np.mean(fold_scores))
            except optuna.TrialPruned as tp:
                raise tp
            except Exception as e:
                self.logger.debug(f"Trial failed: {e}")
                return float('-inf') if self.direction == 'maximize' else float('inf')

            with history_lock:
                trial_history.append({
                    'trial': trial.number, 
                    'params': search_params, 
                    'score': score, 
                    'pruned': False
                })
            return score

        # MedianPruner will stop trials performing below median at equivalent folds
        pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1)
        self._study = optuna.create_study(direction=self.direction, sampler=self._get_sampler(), pruner=pruner)
        
        # Run optimize in parallel using n_jobs
        self._study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout,
                             n_jobs=self.n_jobs, show_progress_bar=False)

        result = HPOResult(
            best_params={**model_fixed_params, **self._study.best_params},
            best_score=float(self._study.best_value),
            model_name=model_name,
            n_trials=len(self._study.trials),
            history=trial_history,
            method='optuna'
        )
        result.optimization_time = time.time() - start
        self.logger.info(f"[Optuna] Done — Best score: {result.best_score:.4f} in {result.optimization_time:.1f}s")
        return result

    def get_param_importance(self) -> Optional[Dict[str, float]]:
        """Get parameter importance from completed study."""
        if self._study is None:
            return None
        try:
            importance = optuna.importance.get_param_importances(self._study)
            return dict(importance)
        except Exception:
            return None

    def get_convergence_data(self) -> pd.DataFrame:
        """Return trial history as DataFrame for convergence plotting."""
        if self._study is None:
            return pd.DataFrame()
        records = [
            {'trial': t.number, 'value': t.value, 'state': str(t.state)}
            for t in self._study.trials if t.value is not None
        ]
        return pd.DataFrame(records)


class BayesianSearchNode:
    """Scikit-optimize based Bayesian search node."""

    def __init__(self, n_iter: int = 50, cv: int = 5, scoring: Optional[str] = None, n_jobs: int = -1):
        if not HAS_SKOPT:
            raise ImportError("scikit-optimize not installed. Run: pip install scikit-optimize")
        self.n_iter = n_iter
        self.cv = cv
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.logger = logger

    def optimize(self, model: Any, model_name: str,
                 X: np.ndarray, y: np.ndarray,
                 search_space: Optional[Dict] = None) -> HPOResult:
        """Run Bayesian optimization via skopt."""
        if search_space is None:
            search_space = SearchSpaceBuilder.get_grid_space(model_name)
            # Convert lists to Categorical
            search_space = {k: Categorical(v) for k, v in search_space.items()}

        self.logger.info(f"[BayesSearch] Starting on {model_name} — {self.n_iter} iterations")
        start = time.time()

        bs = BayesSearchCV(model, search_space, n_iter=self.n_iter, cv=self.cv,
                           scoring=self.scoring, n_jobs=self.n_jobs, random_state=42)
        bs.fit(X, y)

        result = HPOResult(
            best_params=dict(bs.best_params_),
            best_score=float(bs.best_score_),
            model_name=model_name,
            n_trials=self.n_iter,
            history=[],
            method='bayesian'
        )
        result.optimization_time = time.time() - start
        self.logger.info(f"[BayesSearch] Done — Best score: {result.best_score:.4f}")
        return result


# ==================== HPO MONITOR ====================

class HPOMonitor:
    """Logs and displays hyperparameter optimization progress."""

    def __init__(self, output_dir: str = './hpo_logs'):
        from pathlib import Path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        self._history: List[Dict[str, Any]] = []

    def update(self, trial_num: int, params: Dict[str, Any],
               score: float, best_score: float):
        """Log a single trial."""
        record = {
            'trial': trial_num, 'score': score, 'best_score': best_score,
            **params
        }
        self._history.append(record)
        marker = ' * BEST' if score >= best_score else ''
        self.logger.info(
            f"  [HPO Trial {trial_num:03d}] Score: {score:.4f} | Best: {best_score:.4f}{marker}"
        )

    def print_summary(self, result: HPOResult):
        """Print HPO result summary."""
        print("\n" + "=" * 60)
        print(f"  HPO Summary — {result.method.upper()} on {result.model_name}")
        print("=" * 60)
        print(f"  Trials: {result.n_trials}")
        print(f"  Best Score: {result.best_score:.6f}")
        print(f"  Time: {result.optimization_time:.1f}s")
        print(f"  Best Params:")
        for k, v in result.best_params.items():
            print(f"    {k}: {v}")
        print("=" * 60 + "\n")

    def save_history(self, result: HPOResult):
        """Save trial history to CSV."""
        if result.history:
            df = pd.DataFrame(result.history)
            path = self.output_dir / f"hpo_{result.model_name}_{result.method}.csv"
            df.to_csv(path, index=False)
            self.logger.info(f"[HPO Monitor] History saved to {path}")


# ==================== CAPABILITY SUMMARY ====================

def get_hpo_capabilities() -> Dict[str, bool]:
    return {
        'grid_search': True,
        'random_search': True,
        'optuna': HAS_OPTUNA,
        'bayesian_skopt': HAS_SKOPT,
    }
