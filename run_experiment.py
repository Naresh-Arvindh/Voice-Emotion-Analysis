import argparse
import time
import numpy as np
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from cross_validation import run_kfold
from evaluate_matrix import show_performance_metrics
from test_train_split import split_my_data


def build_model(model_name):
    if model_name == "RF":
        return RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            max_features=0.3,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            oob_score=True,
            random_state=42,
            n_jobs=-1,
        )
    elif model_name == "SVM":
        return make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                C=4.407598130454288,
                gamma=0.007078062990324057,
                class_weight="balanced",
                random_state=42,
            ),
        )
    elif model_name == "XGB":
        return XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.03146801630925113,
            subsample=0.7266733668977456,
            colsample_bytree=0.7610804663138315,
            min_child_weight=4,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
        )


def main():
    parser = argparse.ArgumentParser(description="Run tuned emotion analysis models.")
    parser.add_argument("--rf", action="store_true", help="Run Random Forest")
    parser.add_argument("--svm", action="store_true", help="Run SVM")
    parser.add_argument("--xgb", action="store_true", help="Run XGBoost")
    args = parser.parse_args()

    selected = []
    if args.rf:
        selected.append("RF")
    if args.svm:
        selected.append("SVM")
    if args.xgb:
        selected.append("XGB")
    if not selected:
        selected = ["RF", "SVM", "XGB"]

    X = np.load("X_data.npy")
    y = np.load("y_data.npy")
    actors = np.load("actors_data.npy")

    le = LabelEncoder()
    process = psutil.Process()

    X_train, X_test, y_train, y_test, train_actors = split_my_data(X, y, actors)
    y_train_enc = le.fit_transform(y_train)
    sample_weight = compute_sample_weight("balanced", y_train_enc)

    for model_name in selected:
        print(f"\n\t {model_name} ")
        model = build_model(model_name)

        mem_before = process.memory_info().rss / (1024 ** 2)
        start_time = time.perf_counter()

        if model_name == "XGB":
            run_kfold(model, X_train, y_train_enc, groups=train_actors)
            model.fit(X_train, y_train_enc, sample_weight=sample_weight)
            predictions = le.inverse_transform(model.predict(X_test))
        else:
            run_kfold(model, X_train, y_train, groups=train_actors)
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

        elapsed_time = time.perf_counter() - start_time
        mem_info = process.memory_info()
        mem_after = mem_info.rss / (1024 ** 2)
        mem_delta = mem_after - mem_before
        peak_wset = mem_info.peak_wset / (1024 ** 2)

        print(f"Net RSS memory for {model_name}: {mem_delta:.2f} MB")
        print(f"Peak Working Set (peak_wset) for {model_name}: {peak_wset:.2f} MB")
        print(f"TIME TAKEN for {model_name}: {elapsed_time:.2f} s")
        show_performance_metrics(y_test, predictions)


if __name__ == "__main__":
    main()