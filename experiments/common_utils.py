from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight


# Paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Disease_and_symptoms_with_groups.csv"

RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
PLOTS_DIR = RESULTS_DIR / "plots"
TRAINED_MODELS_DIR = PROJECT_ROOT / "trained_models"

for folder in [RESULTS_DIR, TABLES_DIR, PLOTS_DIR, TRAINED_MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# Data loading


def load_full_dataset(csv_path: str | Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(csv_path)



def get_group_level_data(
    df: pd.DataFrame,
    target_col: str = "disease_group",
    drop_cols: list[str] | None = None,
    drop_zero_only_features: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    X = all symptoms
    y = disease_group
    Optionally remove features that are globally zero.
    """
    drop_cols = drop_cols or []
    feature_drop = [target_col, "diseases"] + [c for c in drop_cols if c in df.columns]
    feature_drop = [c for c in feature_drop if c in df.columns]

    X = df.drop(columns=feature_drop).copy()
    y = df[target_col].copy()

    if drop_zero_only_features:
        non_zero_cols = X.columns[(X.sum(axis=0) > 0)]
        X = X[non_zero_cols].copy()

    return X, y



def get_disease_level_data(
    df: pd.DataFrame,
    group_name: str,
    group_col: str = "disease_group",
    disease_col: str = "diseases",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Filter one disease_group.
    Remove symptoms that are always zero inside that group.
    """
    group_df = df[df[group_col] == group_name].copy()

    X = group_df.drop(columns=[c for c in [group_col, disease_col] if c in group_df.columns])
    y = group_df[disease_col].copy()

    non_zero_cols = X.columns[(X.sum(axis=0) > 0)]
    X = X[non_zero_cols].copy()

    return X, y



def list_all_groups(df: pd.DataFrame, group_col: str = "disease_group") -> list[str]:
    return sorted(df[group_col].dropna().unique().tolist())


# Metrics


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


# Class-weight helpers


def build_class_weight_dict(y_encoded: np.ndarray | pd.Series) -> dict[int, float]:
    y_array = np.asarray(y_encoded)
    classes = np.unique(y_array)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_array)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}



def build_sample_weight(
    y_encoded: np.ndarray | pd.Series,
    class_weight_dict: dict[int, float] | None = None,
) -> np.ndarray | None:
    if class_weight_dict is None:
        return None
    y_array = np.asarray(y_encoded)
    return np.array([class_weight_dict[int(label)] for label in y_array], dtype=float)



def set_estimator_class_weight(
    model: Any,
    class_weight_value: dict[int, float] | str,
    candidate_param_names: tuple[str, ...] = ("class_weight",),
) -> Any:
    """
    Try to inject class_weight into estimators that expose it via set_params.
    Returns the same model object.
    """
    params = model.get_params(deep=True)
    for param_name in candidate_param_names:
        if param_name in params:
            model.set_params(**{param_name: class_weight_value})
            break
    return model


# EDA plots


def plot_class_distribution(
    y: pd.Series,
    title: str,
    save_path: str | Path,
    top_n: int | None = 30,
) -> None:
    vc = y.value_counts()
    if top_n is not None:
        vc = vc.head(top_n)

    plt.figure(figsize=(12, 6))
    vc.plot(kind="bar")
    plt.title(title)
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.xticks(rotation=75, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()



def plot_active_symptoms_histogram(
    X: pd.DataFrame,
    title: str,
    save_path: str | Path,
) -> None:
    active_counts = X.sum(axis=1)

    plt.figure(figsize=(10, 6))
    plt.hist(active_counts, bins=30)
    plt.title(title)
    plt.xlabel("Number of active symptoms")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# CV core


def run_cv_experiment(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    experiment_name: str,
    mode_name: str,
    n_splits: int = 5,
    random_state: int = 42,
    use_class_weight: bool = False,
    estimator_weight_setter: Callable[[Any, dict[int, float]], Any] | None = None,
    fit_fn: Callable[[Any, pd.DataFrame, np.ndarray, dict[str, Any]], Any] | None = None,
    predict_fn: Callable[[Any, pd.DataFrame], np.ndarray] | None = None,
    save_fold_table: bool = True,
    update_summary_file: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generic 5-fold CV for two modes:
    - no_classweight
    - classweight

    You can handle class imbalance in two ways:
    1) estimator_weight_setter(model, class_weight_dict)
       for estimators that support class_weight in constructor/params.
    2) fit_fn(..., fit_context) using fit_context['sample_weight']
       for estimators that accept sample weights in fit().
    """
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    fold_rows: list[dict[str, Any]] = []

    experiment_table_dir = TABLES_DIR / experiment_name
    experiment_table_dir.mkdir(parents=True, exist_ok=True)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y_encoded), start=1):
        fold_start = time.perf_counter()

        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()
        y_train = y_encoded[train_idx]
        y_val = y_encoded[val_idx]

        class_weight_dict = build_class_weight_dict(y_train) if use_class_weight else None
        sample_weight = build_sample_weight(y_train, class_weight_dict)

        if verbose:
            print(f"[{model_name} | {mode_name}] Fold {fold_idx}/{n_splits} started")
            print(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}")
            print(f"Number of classes in train fold: {len(np.unique(y_train))}")
            print(f"Class weighting enabled: {use_class_weight}")

        model_fold = clone(model)

        if use_class_weight and estimator_weight_setter is not None:
            model_fold = estimator_weight_setter(model_fold, class_weight_dict)

        fit_context = {
            "sample_weight": sample_weight,
            "class_weight_dict": class_weight_dict,
            "use_class_weight": use_class_weight,
            "mode_name": mode_name,
            "fold_idx": fold_idx,
        }

        fit_start = time.perf_counter()
        if fit_fn is None:
            if use_class_weight and sample_weight is not None:
                try:
                    model_fold.fit(X_train, y_train, sample_weight=sample_weight)
                except TypeError:
                    model_fold.fit(X_train, y_train)
            else:
                model_fold.fit(X_train, y_train)
        else:
            model_fold = fit_fn(model_fold, X_train, y_train, fit_context)
        fit_time_sec = time.perf_counter() - fit_start

        predict_start = time.perf_counter()
        if predict_fn is None:
            y_pred = model_fold.predict(X_val)
        else:
            y_pred = predict_fn(model_fold, X_val)
        predict_time_sec = time.perf_counter() - predict_start

        metrics = compute_metrics(y_val, y_pred)
        total_time_sec = time.perf_counter() - fold_start

        row = {
            "experiment": experiment_name,
            "model": model_name,
            "mode": mode_name,
            "fold": fold_idx,
            "class_weight_enabled": use_class_weight,
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_features": int(X_train.shape[1]),
            "n_classes_train": int(len(np.unique(y_train))),
            "fit_time_sec": fit_time_sec,
            "predict_time_sec": predict_time_sec,
            "total_time_sec": total_time_sec,
            **metrics,
        }
        fold_rows.append(row)

        if verbose:
            print(f"Fit time: {fit_time_sec:.2f} sec")
            print(f"Predict time: {predict_time_sec:.2f} sec")
            print(
                "Metrics: "
                f"accuracy={metrics['accuracy']:.4f}, "
                f"precision_macro={metrics['precision_macro']:.4f}, "
                f"recall_macro={metrics['recall_macro']:.4f}, "
                f"f1_macro={metrics['f1_macro']:.4f}"
            )
            print(f"Total fold time: {total_time_sec:.2f} sec")
            print("-" * 80)

    fold_df = pd.DataFrame(fold_rows)

    summary_df = pd.DataFrame(
        {
            "experiment": [experiment_name],
            "model": [model_name],
            "mode": [mode_name],
            "class_weight_enabled": [use_class_weight],
            "accuracy_mean": [fold_df["accuracy"].mean()],
            "accuracy_std": [fold_df["accuracy"].std()],
            "precision_macro_mean": [fold_df["precision_macro"].mean()],
            "precision_macro_std": [fold_df["precision_macro"].std()],
            "recall_macro_mean": [fold_df["recall_macro"].mean()],
            "recall_macro_std": [fold_df["recall_macro"].std()],
            "f1_macro_mean": [fold_df["f1_macro"].mean()],
            "f1_macro_std": [fold_df["f1_macro"].std()],
            "fit_time_sec_mean": [fold_df["fit_time_sec"].mean()],
            "predict_time_sec_mean": [fold_df["predict_time_sec"].mean()],
            "total_time_sec_mean": [fold_df["total_time_sec"].mean()],
        }
    )

    if save_fold_table:
        fold_df.to_csv(
            experiment_table_dir / f"{model_name}_{mode_name}_fold_metrics.csv",
            index=False,
        )

    if update_summary_file:
        summary_path = experiment_table_dir / "summary_results.csv"
        if summary_path.exists():
            old = pd.read_csv(summary_path)
            merged = pd.concat([old, summary_df], ignore_index=True)
            merged = merged.drop_duplicates(subset=["experiment", "model", "mode"], keep="last")
        else:
            merged = summary_df.copy()
        merged.to_csv(summary_path, index=False)

    return fold_df, summary_df


# Final training + save


def train_and_save_final_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    save_dir: str | Path,
    use_class_weight: bool = False,
    estimator_weight_setter: Callable[[Any, dict[int, float]], Any] | None = None,
    fit_fn: Callable[[Any, pd.DataFrame, np.ndarray, dict[str, Any]], Any] | None = None,
) -> tuple[Any, LabelEncoder]:
    """
    Train on full data and save model + encoder + features.
    Supports the same class-weight pattern as run_cv_experiment.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    class_weight_dict = build_class_weight_dict(y_encoded) if use_class_weight else None
    sample_weight = build_sample_weight(y_encoded, class_weight_dict)

    model_final = clone(model)

    if use_class_weight and estimator_weight_setter is not None:
        model_final = estimator_weight_setter(model_final, class_weight_dict)

    fit_context = {
        "sample_weight": sample_weight,
        "class_weight_dict": class_weight_dict,
        "use_class_weight": use_class_weight,
        "mode_name": "final_train",
        "fold_idx": None,
    }

    if fit_fn is None:
        if use_class_weight and sample_weight is not None:
            try:
                model_final.fit(X, y_encoded, sample_weight=sample_weight)
            except TypeError:
                model_final.fit(X, y_encoded)
        else:
            model_final.fit(X, y_encoded)
    else:
        model_final = fit_fn(model_final, X, y_encoded, fit_context)

    joblib.dump(model_final, save_dir / f"{model_name}_model.pkl")
    joblib.dump(le, save_dir / f"{model_name}_label_encoder.pkl")

    with open(save_dir / f"{model_name}_features.json", "w", encoding="utf-8") as f:
        json.dump(list(X.columns), f, ensure_ascii=False, indent=2)

    return model_final, le


# Model-specific helpers


def tabnet_fit_fn(model: Any, X_train: pd.DataFrame, y_train: np.ndarray, fit_context: dict[str, Any]) -> Any:
    fit_kwargs: dict[str, Any] = {
        "X_train": X_train.values,
        "y_train": y_train,
        "max_epochs": 100,
        "patience": 15,
        "batch_size": 1024,
        "virtual_batch_size": 128,
        "num_workers": 0,
        "drop_last": False,
    }

    sample_weight = fit_context.get("sample_weight")
    if fit_context.get("use_class_weight") and sample_weight is not None:
        fit_kwargs["weights"] = sample_weight

    model.fit(**fit_kwargs)
    return model



def tabnet_predict_fn(model: Any, X_val: pd.DataFrame) -> np.ndarray:
    return model.predict(X_val.values)
