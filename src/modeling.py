"""Cấu hình 3 model chính thức (RF, LR, KNN) và đo thời gian dự đoán."""
from __future__ import annotations

import statistics
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.feature_extraction import extract_features_df

MODEL_NAMES = ["Random Forest", "Logistic Regression", "KNN"]


def build_model(name: str) -> Pipeline:
    """Tạo pipeline chưa huấn luyện cho một trong ba model."""
    imputer = ("imputer", SimpleImputer(strategy="median"))
    if name == "Random Forest":
        clf = RandomForestClassifier(
            n_estimators=250, max_features="sqrt", min_samples_leaf=1,
            min_samples_split=2, bootstrap=True, class_weight="balanced_subsample",
            random_state=42, n_jobs=-1)
        return Pipeline([imputer, ("clf", clf)])
    if name == "Logistic Regression":
        clf = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)
        return Pipeline([imputer, ("scaler", StandardScaler()), ("clf", clf)])
    if name == "KNN":
        return Pipeline([imputer, ("scaler", StandardScaler()),
                         ("clf", KNeighborsClassifier(n_neighbors=5))])
    raise ValueError(f"Model không hợp lệ: {name}")


def median_predict_seconds(model, urls, repeats: int = 3) -> float:
    """Trung vị thời gian (giây) của ``repeats`` lần: trích feature + dự đoán."""
    urls = list(urls)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(extract_features_df(urls))
        times.append(time.perf_counter() - start)
    return statistics.median(times)
