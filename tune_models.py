import time
import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from test_train_split import split_my_data

# Load data and isolate train/test speakers (never touch X_test during tuning)
X = np.load("X_data.npy")
y = np.load("y_data.npy")
actors = np.load("actors_data.npy")

X_train, X_test, y_train, y_test, train_actors = split_my_data(X, y, actors)

# Encode labels & weights for XGBoost
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
sample_weights = compute_sample_weight("balanced", y_train_enc)

# 5-fold speaker-grouped CV for fast, leak-free tuning
gkf = GroupKFold(n_splits=5)
N_TRIALS = 30
SEED = 42


def tune_rf(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 500, step=100),
        "max_depth": trial.suggest_categorical("max_depth", [None, 10, 20, 30]),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5]),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 4),
        "random_state": SEED,
        "n_jobs": -1,
    }
    model = RandomForestClassifier(**params)
    scores = cross_val_score(
        model, X_train, y_train, groups=train_actors, cv=gkf, scoring="f1_macro", n_jobs=-1
    )
    return scores.mean()


def tune_svm(trial):
    c = trial.suggest_float("C", 0.5, 50.0, log=True)
    gamma = trial.suggest_float("gamma", 1e-4, 0.1, log=True)
    model = make_pipeline(
        StandardScaler(),
        SVC(C=c, gamma=gamma, kernel="rbf", random_state=SEED),
    )
    scores = cross_val_score(
        model, X_train, y_train, groups=train_actors, cv=gkf, scoring="f1_macro", n_jobs=-1
    )
    return scores.mean()


def tune_xgb(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 500, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.1, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 5),
        "random_state": SEED,
        "n_jobs": -1,
    }
    model = XGBClassifier(**params)
    scores = cross_val_score(
        model,
        X_train,
        y_train_enc,
        groups=train_actors,
        cv=gkf,
        scoring="f1_macro",
        params={"sample_weight": sample_weights},
        n_jobs=-1,
    )
    return scores.mean()


def run_study(name, objective):
    print(f"\n--- Tuning {name} ({N_TRIALS} trials) ---")
    start = time.perf_counter()
    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=N_TRIALS)
    elapsed = time.perf_counter() - start
    print(f"{name} Best Macro F1 (5-fold GroupKFold): {study.best_value:.4f}")
    print(f"{name} Best Params: {study.best_params}")
    print(f"{name} Tuning Time: {elapsed:.2f} s")


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_study("RF", tune_rf)
    run_study("SVM", tune_svm)
    run_study("XGB", tune_xgb)