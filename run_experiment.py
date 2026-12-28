import numpy as np
import time
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from test_train_split import split_my_data
from cross_validation import run_kfold
from evaluate_matrix import show_performance_metrics

def main():
    X = np.load("X_data.npy")
    y = np.load("y_data.npy")
    actors = np.load("actors_data.npy")
    
    le = LabelEncoder()
    process = psutil.Process()

    X_train, X_test, y_train, y_test, train_actors = split_my_data(X, y, actors)
    
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)
    
    model1 = RandomForestClassifier(n_estimators = 300, class_weight = "balanced" ,oob_score = True, random_state = 42, n_jobs=-1)
    model2 = make_pipeline(StandardScaler(), SVC(kernel = "rbf",class_weight = "balanced",random_state = 42))
    model3 = XGBClassifier(n_estimators = 300,max_depth = 4,learning_rate = 0.1,eval_metric = "mlogloss", random_state = 42,n_jobs = -1)
    sample_weight = compute_sample_weight("balanced",y_train_enc)
    models = {"RF":model1,
    "SVM":model2,
    "XGB":model3}
    for model_name,model in models.items():
        print(f"\t {model_name} ")
        mem_before = process.memory_info().rss / (1024 ** 2)
        start_time = time.perf_counter()
        if model_name == "XGB":
            cv_scores = run_kfold(model, X_train, y_train_enc, groups=train_actors)
            model.fit(X_train,y_train_enc,sample_weight = sample_weight)
            predictions = model.predict(X_test)
            predictions = le.inverse_transform(predictions)
            
        else:
            cv_scores = run_kfold(model, X_train, y_train, groups=train_actors)
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
        elapsed_time = time.perf_counter() - start_time
        mem_after = process.memory_info().rss / (1024 ** 2)
        mem_delta = mem_after - mem_before
        print(f"memory consumed for {model_name}: {mem_delta:.2f} MB")
        print(f"TIME TAKEN for {model_name}: {elapsed_time:.2f}")
        show_performance_metrics(y_test, predictions)
        

if __name__ == "__main__":
    main()
